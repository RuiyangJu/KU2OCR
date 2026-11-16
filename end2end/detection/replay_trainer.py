import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from replay_data import FORMAT, MANIFEST, ReplaySampler, plan_report
from ultralytics.data import dataset as dataset_module
from ultralytics.data.build import seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import de_parallel


class ReplayDataLoader(DataLoader):
    def reset(self):
        if self._iterator is not None:
            self._iterator._shutdown_workers()
            self._iterator = None


class ReplayMixin:
    def __init__(self, *args, replay_plan, **kwargs):
        self.replay_plan = replay_plan
        super().__init__(*args, **kwargs)
        self.add_callback('on_pretrain_routine_end', self.install_replay)
        self.add_callback('on_train_epoch_start', self.replay_epoch_start)

    def get_dataset(self):
        _, validation = super().get_dataset()
        training = self.write_replay_trainset()
        self.data['train'] = str(training)
        return str(training), validation

    def write_replay_trainset(self):
        plan = self.replay_plan
        manifest = Path(self.save_dir)/MANIFEST
        manifest.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        training = Path(self.save_dir)/'replay_train.txt'
        training.write_text('\n'.join(plan['pseudo_files']+plan['replay_files'])+'\n')
        return training

    def build_dataset(self, img_path, mode='train', batch=None):
        # Keep caches in this run, preserving the source datasets.
        cache = Path(self.save_dir)/('replay_labels.cache' if mode == 'train' else 'evaluation_labels.cache')
        load, save = dataset_module.load_dataset_cache_file, dataset_module.save_dataset_cache_file
        with (patch.object(dataset_module, 'load_dataset_cache_file', lambda path: load(cache)),
              patch.object(dataset_module, 'save_dataset_cache_file',
                           lambda prefix, path, data, version: save(prefix, cache, data, version))):
            return super().build_dataset(img_path, mode, batch)

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode='train'):
        if mode != 'train':
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise ValueError('Detection replay currently supports one GPU or CPU')
        if self.args.rect or self.args.fraction != 1 or self.args.close_mosaic:
            raise ValueError('Replay requires rect=False, fraction=1 and close_mosaic=0')
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        plan = self.replay_plan
        expected = set(plan['pseudo_files']+plan['replay_files'])
        if len(dataset.im_files) != len(expected) or set(dataset.im_files) != expected:
            raise ValueError('YOLO removed or changed training images; fix corrupt data before replay training')
        # YOLO sorts all file paths, so obtain indices by identity, not pool offsets.
        mapping = {filename: index for index, filename in enumerate(dataset.im_files)}
        sampler = ReplaySampler([mapping[p] for p in plan['pseudo_files']],
                                [mapping[p] for p in plan['replay_files']], plan['ratio'], plan['seed'])
        workers = min(self.args.workers, os.cpu_count() or 1)
        generator = torch.Generator().manual_seed(plan['seed'])
        return ReplayDataLoader(dataset, batch_size=min(batch_size, len(sampler)), sampler=sampler,
                                num_workers=workers, persistent_workers=workers > 0,
                                pin_memory=self.device.type == 'cuda', collate_fn=dataset.collate_fn,
                                worker_init_fn=seed_worker, generator=generator, drop_last=False)

    def replay_report(self):
        return plan_report(self.replay_plan)

    def install_replay(self, trainer):
        marker = {'format': FORMAT, 'fingerprint': self.replay_plan['fingerprint'], 'manifest': MANIFEST}
        de_parallel(self.model).detection_replay = dict(marker)
        self.ema.ema.detection_replay = dict(marker)
        report = self.replay_report()
        (Path(self.save_dir)/'replay_report.json').write_text(json.dumps(report, indent=2)+'\n')
        # Discard audit entries beyond the checkpoint being resumed.
        self.replay_history = Path(self.save_dir)/'replay_epochs.jsonl'
        if self.replay_history.exists():
            rows = [json.loads(row) for row in self.replay_history.read_text().splitlines()]
            self.replay_history.write_text(''.join(json.dumps(row)+'\n' for row in rows
                                                   if row['epoch'] <= self.start_epoch))
        print(f"Replay: NDL={report['pseudo_samples_per_epoch']}, "
              f"CODH={report['replay_samples_per_epoch']}/{report['replay_pool_size']} per epoch; "
              f"actual ratio={report['replay_ratio_actual']:.4%}", flush=True)

    def replay_epoch_start(self, trainer):
        sampler = self.train_loader.sampler
        sampler.set_epoch(self.epoch)
        selected = list(sampler)
        report = self.replay_report()
        record = {'epoch': self.epoch+1, 'pseudo_samples': report['pseudo_samples_per_epoch'],
                  'replay_samples': report['replay_samples_per_epoch'], 'total_samples': len(selected),
                  'sample_order_sha256': hashlib.sha256(json.dumps(selected).encode()).hexdigest()}
        with self.replay_history.open('a') as stream:
            stream.write(json.dumps(record)+'\n')


class ReplayFinetuneTrainer(ReplayMixin, DetectionTrainer):
    """Honor an explicit dataset path when resuming with this YOLO checkout."""

    def check_resume(self, overrides):
        super().check_resume(overrides)
        # Upstream ignores --data while the checkpoint's old YAML still exists.
        # Apply the requested path before get_dataset is called.
        if self.resume and overrides and overrides.get('data'):
            self.args.data = str(overrides['data'])
