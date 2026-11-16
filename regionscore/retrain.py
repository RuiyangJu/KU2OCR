import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def write_status(path, **value):
    value['updated_at'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=BASE/'runs/resnet50_codh_50k/last.pt')
    parser.add_argument('--ndl-root', type=Path, default=BASE.parents[1]/'dataset_ndl/train',
                        help='Prepared NDL root containing img/, labels/ and optional bbox/')
    parser.add_argument('--codh-dataset', type=Path, default=BASE.parent/'detection/dataset_codh',
                        help='CODH character annotations for replay; default ../detection/dataset_codh')
    parser.add_argument('--replay-ratio', type=float, default=0.25,
                        help='CODH fraction of sampled training tiles; default 0.25; 0 disables replay')
    parser.add_argument('--output', type=Path,
                        help='New round directory; default runs/ndl_finetuned_watershed for watershed, '
                             'runs/ndl_trusted_round1 for peaks')
    parser.add_argument('--box-decoder', choices=('peaks', 'watershed'),
                        help='Pseudo-label decoder; defaults to predict config/checkpoint, normally peaks')
    parser.add_argument('--predict-config', type=Path,
                        help='JSON with a predict object, including optional watershed parameters')
    parser.add_argument('--predict-only', action='store_true',
                        help='Export exact-count pseudo-labels without starting fine-tuning')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print resolved commands; do not run prediction/training or write files')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit-pages', type=int, help='Optional small end-to-end trial')
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--lr-decay-steps', type=int, default=5000,
                        help='Halve the learning rate after this many optimizer updates')
    args = parser.parse_args(argv)
    if (args.max_steps < 1 or args.batch_size < 1 or args.workers < 0
            or not math.isfinite(args.lr) or args.lr <= 0 or args.lr_decay_steps < 1):
        parser.error('Invalid training settings')
    if args.limit_pages is not None and args.limit_pages < 1:
        parser.error('--limit-pages must be positive')
    if not math.isfinite(args.replay_ratio) or not 0 <= args.replay_ratio < 1:
        parser.error('--replay-ratio must be finite and in [0, 1)')
    return args


def build_commands(args, checkpoint, root, output):
    predictions, training = output/'predictions', output/'finetune'
    commands = [
        ('predict', [sys.executable, '-u', str(BASE/'predict.py'),
                     '--checkpoint', str(checkpoint), '--ndl-root', str(root),
                     '--output', str(predictions), '--device', args.device, '--exact-count-lines']),
        ('finetune', [sys.executable, '-u', str(BASE/'finetune.py'),
                      '--dataset', str(predictions/'yolo_lines'),
                      '--valid-masks', str(predictions/'yolo_lines/valid_masks'),
                      '--output', str(training), '--device', args.device,
                      '--max-steps', str(args.max_steps), '--lr', str(args.lr),
                      '--lr-decay-steps', str(args.lr_decay_steps),
                      '--batch-size', str(args.batch_size), '--workers', str(args.workers),
                      '--replay-ratio', str(args.replay_ratio)]),
    ]
    if args.replay_ratio:
        commands[1][1].extend(['--codh-dataset', str(args.codh_dataset.resolve())])
    if args.box_decoder:
        commands[0][1].extend(['--box-decoder', args.box_decoder])
    if args.predict_config:
        commands[0][1].extend(['--config', str(args.predict_config.resolve())])
    if args.limit_pages:
        commands[0][1].extend(['--limit-pages', str(args.limit_pages)])
    last = training/'last.pt'
    commands[1][1].extend(['--resume', str(last)] if last.exists()
                          else ['--checkpoint', str(checkpoint)])
    return commands[:1] if args.predict_only else commands


def main(argv=None):
    args = parse_args(argv)
    checkpoint, root = args.checkpoint.resolve(), args.ndl_root.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.replay_ratio and not args.predict_only:
        for folder in ('images', 'labels'):
            path = args.codh_dataset.resolve()/folder
            if not path.is_dir():
                raise FileNotFoundError(f'CODH replay directory missing: {path}')
    prediction_config = {}
    if args.predict_config:
        prediction_config = json.loads(args.predict_config.read_text())
        if not isinstance(prediction_config, dict) or not isinstance(prediction_config.get('predict'), dict):
            raise ValueError('--predict-config must contain a predict object')
    decoder = args.box_decoder or prediction_config.get('predict', {}).get('box_decoder', 'peaks')
    default_name = ('ndl_finetuned_watershed' if decoder == 'watershed'
                    else 'ndl_trusted_round1')
    output = (args.output or BASE/'runs'/default_name).resolve()
    commands = build_commands(args, checkpoint, root, output)
    if args.dry_run:
        for phase, command in commands:
            print(f'{phase}:\n{shlex.join(command)}', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent prediction/export while fine-tuning reads the dataset.
    import fcntl
    with (output/'pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Pipeline already running: {output}') from None
        job = dict(checkpoint=str(checkpoint), ndl_root=str(root), output=str(output),
                   pipeline_version='trusted-pseudo-v2',
                   device=args.device, limit_pages=args.limit_pages, max_steps=args.max_steps,
                   batch_size=args.batch_size, workers=args.workers, lr=args.lr,
                   lr_decay_steps=args.lr_decay_steps,
                   codh_dataset=str(args.codh_dataset.resolve()) if args.replay_ratio else None,
                   replay_ratio=args.replay_ratio)
        if args.box_decoder:
            job['box_decoder'] = args.box_decoder
        if args.predict_config:
            job.update(predict_config=str(args.predict_config.resolve()),
                       predict_config_sha256=hashlib.sha256(args.predict_config.read_bytes()).hexdigest())
        job_path = output/'pipeline.json'
        if job_path.exists() and json.loads(job_path.read_text()) != job:
            raise ValueError('Pipeline settings changed; choose a new --output')
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2)+'\n')
        predictions, training = output/'predictions', output/'finetune'
        status = output/'status.json'
        env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        for phase, command in commands:
            log_path = output/f'{phase}.log'
            write_status(status, phase=phase, state='running', pid=os.getpid(),
                         command=command, log=str(log_path))
            print(f'{phase}: {log_path}\n{shlex.join(command)}', flush=True)
            try:
                with log_path.open('a') as log:
                    subprocess.run(command, cwd=BASE, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                if phase == 'predict':
                    summary = json.loads((predictions/'summary.json').read_text())
                    selected = summary['counts'].get('exact_count_lines', 0)
                    print(f'Exact-count lines: {selected}; labels: {predictions / "yolo_lines"}', flush=True)
                    if selected == 0:
                        raise RuntimeError('No exact-count lines; inspect predict.log and predictions/summary.json')
            except Exception as error:
                write_status(status, phase=phase, state='failed', pid=os.getpid(),
                             error=str(error), log=str(log_path))
                raise
        if args.predict_only:
            write_status(status, phase='predictions_complete', state='complete',
                         prediction_summary=str(predictions/'summary.json'))
            print(f'Prediction complete: {predictions / "yolo_lines"}', flush=True)
        else:
            last = training/'last.pt'
            write_status(status, phase='complete', state='complete', checkpoint=str(last),
                         prediction_summary=str(predictions/'summary.json'))
            print(f'Complete: {last}', flush=True)


if __name__ == '__main__':
    main()
