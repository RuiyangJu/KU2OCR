from copy import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import torch

from replay_trainer import ReplayFinetuneTrainer
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, yaml_save
from ultralytics.utils.metrics import DetMetrics
from ultralytics.utils.torch_utils import EarlyStopping, de_parallel, strip_optimizer

FORMAT = 'detection-ndl-train-map-v2'
SELECTION_METRIC = 'mAP50-95 on NDL train'
AP_KEY = 'metrics/mAP50-95(B)'


class StrictFitnessEarlyStopping(EarlyStopping):
    """Retain the native stopper interface, but ties (including zero) do not improve."""
    def __init__(self, patience=100):
        super().__init__(patience)
        self.best_fitness = -math.inf

    def __call__(self, epoch, fitness):
        if fitness is None:
            return False
        if not math.isfinite(fitness) or not 0 <= fitness <= 1:
            raise ValueError('mAP50-95 must be finite and in [0, 1]')
        if fitness > self.best_fitness:
            self.best_fitness, self.best_epoch = fitness, epoch
        delta = epoch-self.best_epoch
        self.possible_stop = delta >= self.patience-1
        stop = delta >= self.patience
        if stop:
            LOGGER.info(f'EarlyStopping: NDL training mAP50-95 has not strictly improved for '
                        f'{self.patience:g} epochs; best={self.best_fitness:.10g} at epoch {self.best_epoch}.')
        return stop


class TrainAPValidator(DetectionValidator):
    def init_metrics(self, model):
        # This checkout skips metrics.process when there are no true positives.
        # A fresh container prevents the previous epoch's AP surviving that case.
        self.metrics = DetMetrics(save_dir=self.save_dir, on_plot=self.on_plot)
        super().init_metrics(model)


class TrainFitnessTrainer(ReplayFinetuneTrainer):
    def __init__(self, *args, **kwargs):
        self.fitness_best, self.fitness_best_epoch = -math.inf, 0
        self.fitness_improved = False
        self.best_ap_metrics = {}
        super().__init__(*args, **kwargs)
        self.fitness_best_path = self.best
        # Disable numbered checkpoints, including settings restored on resume.
        self.args.save_period = self.save_period = -1
        self.add_callback('on_pretrain_routine_end', self.install_ap)

    def get_dataset(self):
        training = self.write_replay_trainset()
        evaluation = Path(self.save_dir)/'ndl_train_ap.txt'
        evaluation.write_text('\n'.join(self.replay_plan['pseudo_files'])+'\n')
        self.ap_eval_fingerprint = hashlib.sha256(evaluation.read_bytes()).hexdigest()
        prepared = Path(self.save_dir)/'train_ap_data.yaml'
        data = {'path': str(Path(self.save_dir).resolve()), 'train': str(training), 'val': str(evaluation),
                'names': {0: 'text'}}
        yaml_save(prepared, data)
        self.data = check_det_dataset(str(prepared), autodownload=False)
        self.data.update(validation_enabled=False, evaluation_scope='NDL training images with pseudo labels')
        return self.data['train'], self.data['val']

    def get_validator(self):
        self.loss_names = 'box_loss', 'cls_loss', 'dfl_loss'
        return TrainAPValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                _callbacks=self.callbacks)

    def resume_training(self, ckpt):
        super().resume_training(ckpt)
        self.stopper = StrictFitnessEarlyStopping(self.args.patience)
        if not self.resume:
            self.best_fitness = -math.inf
            return
        saved_model = ckpt.get('ema') if ckpt.get('ema') is not None else ckpt.get('model')
        marker = getattr(saved_model, 'train_fitness_monitor', None)
        if not marker or marker.get('format') != FORMAT:
            raise ValueError('mAP50-95 resume requires a matching mAP50-95 checkpoint; '
                             'old fitness checkpoints use a different selection metric. '
                             'Use --model <checkpoint> for a new run with mAP50-95 selection')
        if (marker['evaluation_fingerprint'] != self.ap_eval_fingerprint
                or marker['replay_fingerprint'] != self.replay_plan['fingerprint']
                or marker['patience'] != self.args.patience):
            raise ValueError('AP evaluation data or stopping configuration changed on resume')
        state = marker['state']
        if state['last_epoch'] != self.start_epoch or not 1 <= state['best_epoch'] <= self.start_epoch:
            raise ValueError('Fitness monitor and checkpoint epochs disagree')
        if not math.isfinite(state['best_fitness']) or not 0 <= state['best_fitness'] <= 1:
            raise ValueError('Invalid restored best fitness')
        self.fitness_best, self.fitness_best_epoch = state['best_fitness'], state['best_epoch']
        self.best_ap_metrics = dict(state['best_metrics'])
        self.best_fitness = self.fitness_best
        self.stopper.best_fitness, self.stopper.best_epoch = self.fitness_best, self.fitness_best_epoch
        self.stopper.possible_stop = self.start_epoch-self.fitness_best_epoch >= self.stopper.patience-1

    def install_ap(self, trainer):
        self.ap_history = Path(self.save_dir)/'train_ap_history.csv'
        for history in (self.ap_history, self.csv):
            if history.exists():
                with history.open(newline='') as stream:
                    reader = csv.DictReader(stream)
                    columns = reader.fieldnames
                    rows = [row for row in reader if int(row['epoch']) <= self.start_epoch]
                with history.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(rows)
        if self.resume:
            if self.fitness_best_epoch == self.start_epoch:
                source = Path(self.args.resume)
                if source.resolve() != self.fitness_best_path.resolve():
                    shutil.copy2(source, self.fitness_best_path)
            else:
                if not self.fitness_best_path.is_file():
                    raise FileNotFoundError('Resume requires the earlier weights/best.pt')
                checkpoint = torch.load(self.fitness_best_path, map_location='cpu', weights_only=False)
                saved = checkpoint.get('ema') if checkpoint.get('ema') is not None else checkpoint.get('model')
                marker = getattr(saved, 'train_fitness_monitor', {})
                state = marker.get('state', {})
                if state.get('last_epoch') != self.fitness_best_epoch or state.get('best_fitness') != self.fitness_best:
                    raise ValueError('Best fitness checkpoint does not match resumed history; restore its matching best.pt')
        LOGGER.info(f'AP evaluation: fixed {len(self.replay_plan["pseudo_files"])} NDL training images, '
                    f'without training augmentation; EMA weights; maximum {self.epochs} epochs; '
                    f'patience={self.args.patience}; metric=mAP50-95, strict improvement.')

    def validate(self):
        metrics = self.validator(self)
        # The native training validator rounds its return values to five decimals.
        # Reuse this evaluation's full-precision mAP50-95 for best/early stopping.
        # No second evaluation is needed.
        raw = self.validator.metrics.results_dict
        metrics.pop('fitness', None)
        metrics.update({key: float(raw[key]) for key in self.validator.metrics.keys})
        score = float(raw[AP_KEY])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('mAP50-95 must be finite and in [0, 1]')
        self.fitness_improved = score > self.fitness_best
        if self.fitness_improved:
            self.fitness_best, self.fitness_best_epoch = score, self.epoch+1
            self.best_ap_metrics = {'ap50': float(raw['metrics/mAP50(B)']), 'ap50_95': float(raw[AP_KEY])}
        self.best_fitness = self.fitness_best
        row = {'epoch': self.epoch+1, 'evaluation_images': len(self.replay_plan['pseudo_files']),
               'train_ap50': float(raw['metrics/mAP50(B)']), 'train_ap50_95': float(raw[AP_KEY]), 'train_fitness': score,
               'best_fitness': self.fitness_best, 'best_epoch': self.fitness_best_epoch,
               'epochs_without_improvement': self.epoch+1-self.fitness_best_epoch,
               'improved': self.fitness_improved}
        new = not self.ap_history.exists() or not self.ap_history.stat().st_size
        with self.ap_history.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        return metrics, score

    def save_model(self):
        marker = {'format': FORMAT, 'metric': SELECTION_METRIC, 'patience': self.args.patience,
                  'evaluation_fingerprint': self.ap_eval_fingerprint,
                  'replay_fingerprint': self.replay_plan['fingerprint'],
                  'state': {'last_epoch': self.epoch+1, 'best_fitness': self.fitness_best,
                            'best_epoch': self.fitness_best_epoch, 'best_metrics': self.best_ap_metrics}}
        de_parallel(self.model).train_fitness_monitor = marker
        self.ema.ema.train_fitness_monitor = marker
        (Path(self.save_dir)/'train_ap_state.json').write_text(json.dumps(marker, indent=2)+'\n')
        # Let the native serializer write last.pt, then update best.pt only on
        # strict improvement. Native best saving would also overwrite on ties.
        best_path = self.best
        self.best = self.last
        try:
            super().save_model()
        finally:
            self.best = best_path
        if self.fitness_improved:
            shutil.copy2(self.last, self.fitness_best_path)

    def final_eval(self):
        # The epoch AP pass already evaluated these training images. Finalize the
        # two checkpoints without exporting duplicate weight files.
        if not self.fitness_best_path.is_file():
            raise FileNotFoundError(f'Best fitness checkpoint is missing: {self.fitness_best_path}')
        metadata = {'selection_metric': SELECTION_METRIC, 'validation_enabled': False,
                    'evaluation_scope': 'NDL training images with pseudo labels'}
        for path in (self.last, self.fitness_best_path):
            if path.is_file():
                strip_optimizer(path, updates=metadata)
        summary = {'epochs_completed': self.epoch+1, 'max_epochs': self.epochs,
                   'patience': self.args.patience, 'stop_reason': 'early_stopping' if self.epoch+1 < self.epochs else 'max_epochs',
                   'metric': SELECTION_METRIC, 'best_fitness': self.fitness_best, 'best_epoch': self.fitness_best_epoch,
                   'best_metrics': self.best_ap_metrics,
                   'evaluation_images': len(self.replay_plan['pseudo_files']), 'validation_enabled': False,
                   'evaluation_scope': 'fixed NDL training images with pseudo labels, no augmentation',
                   'best_model': str(self.fitness_best_path), 'last_model': str(self.last)}
        (Path(self.save_dir)/'training_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
