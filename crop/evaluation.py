"""Compare crop preprocessing latency and downstream classification accuracy."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

BASE_DIR = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('ku2_detection_latency', BASE_DIR / 'detection/latency.py')
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)
STAGES = ('input_transfer', 'crop', 'normalize_transfer', 'preprocess', 'latency')
LATENCY_SCOPE = 'decoded_document_to_classifier_input'
RESULT_SCHEMA_VERSION = 3
IMPLEMENTATION = 'batched_cpu_uint8_roi_fp32_v2'
METHODS = ('pil', 'opencv', 'roi_align')


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def append_fold_summary(path, row):
    """Keep earlier measurements identifiable when the CSV schema changes."""
    path = Path(path)
    if path.is_file() and path.stat().st_size:
        with path.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            needs_migration = not set(row).issubset(fields)
            previous = list(reader) if needs_migration else []
        if needs_migration:
            new_fields = fields + [key for key in row if key not in fields]
            for previous_row in previous:
                if not previous_row.get('latency_scope'):
                    previous_row['latency_scope'] = 'including_classification_legacy'
                if not previous_row.get('implementation'):
                    previous_row['implementation'] = 'baseline_v1'
            temporary = path.with_suffix(path.suffix + '.tmp')
            with temporary.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=new_fields)
                writer.writeheader()
                writer.writerows(previous)
            temporary.replace(path)
    reference.append_summary(path, row)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def book_for_image(path):
    prefix = Path(path).stem.split('_')[0]
    for alias in ('brsk', 'hnsd', 'umgy'):
        if prefix.startswith(alias):
            return alias + '00000'
    return prefix


def load_ground_truth(job, classes):
    """Load only the selected fold's books; never infer Unicode from YOLO IDs."""
    pages = {Path(path).stem: {'boxes': [], 'targets': [], 'unicode': []} for path in job['images']}
    if len(pages) != len(job['images']):
        raise ValueError('Duplicate document stems')
    annotation_hashes = {}
    for book in sorted(job['books']):
        path = Path(job['codh_root']) / book / f'{book}_coordinate.csv'
        annotation_hashes[str(path)] = file_hash(path)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if not {'Unicode', 'Image', 'X', 'Y', 'Width', 'Height'}.issubset(reader.fieldnames or []):
                raise ValueError(f'Invalid CODH coordinate header: {path}')
            for row in reader:
                page = pages.get(row['Image'])
                if page is None:
                    continue
                x, y, w, h = (int(row[key]) for key in ('X', 'Y', 'Width', 'Height'))
                if w <= 0 or h <= 0 or not row['Unicode']:
                    raise ValueError(f'Invalid CODH GT: {path}: {row}')
                page['boxes'].append([x, y, x + w, y + h])
                page['targets'].append(classes.get(row['Unicode'], -1))
                page['unicode'].append(row['Unicode'])
    if not sum(len(page['boxes']) for page in pages.values()):
        raise ValueError('No Unicode GT found for selected documents')
    return pages, annotation_hashes


def validate_boxes(raw_boxes, label_path, width, height):
    """Audit YOLO GT against the CODH source; allow only text-rounding error."""
    import numpy as np
    from pil import parse_yolo_line

    actual = []
    for number, line in enumerate(label_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        parsed = parse_yolo_line(line)
        if parsed is None or parsed[0] != 0:
            raise ValueError(f'Invalid text GT: {label_path}:{number}')
        _, xc, yc, w, h, _ = parsed
        actual.append([(xc-w/2)*width, (yc-h/2)*height,
                       (xc+w/2)*width, (yc+h/2)*height])
    if len(actual) != len(raw_boxes):
        raise ValueError(f'CODH/YOLO GT count differs: {label_path}: {len(raw_boxes)} vs {len(actual)}')
    expected = np.asarray(raw_boxes, dtype=np.int64).reshape(-1, 4)
    error = 0.
    if len(actual):
        actual = np.asarray(actual)
        error = float(np.abs(actual - expected).max())
        if error > .05:
            # Reordered label files are allowed, but duplicated/missing boxes are not.
            from scipy.spatial import cKDTree
            distances, indices = cKDTree(expected).query(actual, p=float('inf'))
            error = float(distances.max())
            if error > .05 or Counter(map(tuple, expected[indices])) != Counter(map(tuple, expected)):
                raise ValueError(f'CODH/YOLO GT geometry mismatch: {label_path}; error={error:.3f}px')
    clipped = expected.copy()
    clipped[:, 0::2] = clipped[:, 0::2].clip(0, width)
    clipped[:, 1::2] = clipped[:, 1::2].clip(0, height)
    if len(clipped) and not (clipped[:, 2:] > clipped[:, :2]).all():
        raise ValueError(f'Empty GT box after page clipping: {label_path}')
    return clipped, error, int((clipped != expected).any(axis=1).sum())


def benchmark_worker(job):
    import numpy as np
    import PIL
    from PIL import Image, ImageOps
    import torch
    import torchvision
    from pil import prepare_character, characters_to_tensor
    from roialigh import Preprocessing, resolve_device, roi_align_characters

    sys.path.insert(0, str(BASE_DIR / 'classification'))
    from test_kd import load_checkpoint
    from train_ce import build_model

    cv2 = None
    if job['method'] == 'opencv':
        import cv2
        from opencv import crop_character_batch
        cv2.setNumThreads(job['threads'])

    torch.set_num_threads(job['threads'])
    torch.manual_seed(job['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = resolve_device(job['device'], job['precision'])
    cuda = device.type == 'cuda'
    if job['method'] == 'roi_align' and not cuda:
        raise ValueError('roi_align comparison requires a CUDA device')
    if job['method'] == 'roi_align' and job['precision'] != 'fp32':
        raise ValueError('ROIAlign evaluation requires FP32 inputs and classifier weights')
    dtype = torch.float16 if job['precision'] == 'fp16' else torch.float32
    checkpoint = load_checkpoint(Path(job['checkpoint']), expected_method='kd')
    if checkpoint['model_name'] != 'resnet18' or checkpoint['fold'] != job['fold']:
        raise ValueError('Expected the matching validation-fold ResNet18-KD checkpoint')
    config = Preprocessing(image_size=checkpoint['args']['image_size'],
                           square_pad=not checkpoint['args'].get('stretch', False))
    classes = checkpoint['classes']
    splits = json.loads(Path(job['book_splits']).read_text(encoding='utf-8'))
    validation_books = set(splits[f"fold{job['fold']}"]['valid'])
    training_books = set(splits[f"fold{job['fold']}"]['train'])
    if not set(job['books']).issubset(validation_books) or set(job['books']) & training_books:
        raise ValueError('Document books overlap this fold\'s classifier training split')
    ground_truth, annotation_hashes = load_ground_truth(job, classes)
    model = build_model('resnet18', len(classes), pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device=device, dtype=dtype).eval()
    del checkpoint
    if any(parameter.dtype != dtype for parameter in model.parameters()):
        raise RuntimeError('Classifier precision differs from requested precision')
    cpu_mean = torch.tensor(config.mean, dtype=torch.float32)
    cpu_std = torch.tensor(config.std, dtype=torch.float32)
    gpu_mean = torch.tensor(config.mean, device=device)[None, :, None, None]
    gpu_std = torch.tensor(config.std, device=device)[None, :, None, None]
    prepared, audit_errors, clipped_counts = {}, {}, {}

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def timed(function):
        synchronize()
        start = time.perf_counter()
        value = function()
        synchronize()
        return value, (time.perf_counter() - start) * 1000

    def read_page(path):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        stem = Path(path).stem
        if stem not in prepared:
            boxes, error, clipped = validate_boxes(
                ground_truth[stem]['boxes'], Path(job['dataset_root']) / 'labels' / f'{stem}.txt', *image.size)
            prepared[stem] = (boxes, torch.tensor(ground_truth[stem]['targets'], dtype=torch.int64), image.size)
            audit_errors[stem], clipped_counts[stem] = error, clipped
        boxes, targets, size = prepared[stem]
        if image.size != size:
            raise ValueError(f'Document dimensions changed: {path}')
        return image, boxes, targets

    @torch.inference_mode()
    def predict(image, boxes):
        # Exactly one document per call; its characters may use several forwards.
        synchronize()
        start = time.perf_counter()
        input_ms = 0.
        if job['method'] in {'pil', 'opencv'}:
            if job['method'] == 'pil':
                def crop_pil():
                    crops = []
                    for bounds in boxes.tolist():
                        with image.crop(bounds) as patch:
                            crops.append(prepare_character(patch, config.image_size, config.square_pad, 'bilinear'))
                    return crops
                crops, crop_ms = timed(crop_pil)
            else:
                # Charge RGB page -> NumPy conversion to this method's latency.
                array, input_ms = timed(lambda: np.asarray(image))
                crops, crop_ms = timed(lambda: crop_character_batch(
                    array, boxes, config.image_size, config.square_pad))

            def tensorize():
                # CPU FP32 math matches per-character ToTensor/Normalize exactly.
                return characters_to_tensor(crops, config.image_size, cpu_mean, cpu_std).to(
                    device=device, dtype=dtype)
            pixels, normalize_ms = timed(tensorize)
            if job['method'] == 'pil':
                for crop in crops:
                    crop.close()
            else:
                del array
            del crops
        else:
            def upload():
                return torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).to(
                    device=device)
            page, input_ms = timed(upload)
            crops, crop_ms = timed(lambda: roi_align_characters(
                page, torch.from_numpy(boxes), config, precision='fp32',
                batch_size=job['roi_batch_size'], sampling_ratio=job['sampling_ratio'],
                max_canvas_pixels=job['max_canvas_pixels'], normalize=False))
            pixels, normalize_ms = timed(lambda: ((crops - gpu_mean) / gpu_std).to(dtype=dtype))
            del page, crops
        if pixels.shape != (len(boxes), 3, config.image_size, config.image_size) or pixels.dtype != dtype:
            raise RuntimeError('Unexpected classifier input shape/precision')

        # Stop the single document timer once the actual classifier input is ready.
        # CUDA work must finish before reading the clock. Classify this SAME tensor
        # only after the timer has stopped; no crop regeneration or disk roundtrip.
        synchronize()
        latency_ms = (time.perf_counter() - start) * 1000

        logits = [model(part) for part in pixels.split(job['batch_size']) if len(part)]
        if logits:
            predictions = torch.cat([
                values.topk(min(5, len(classes)), dim=1).indices for values in logits
            ]).cpu()
        else:
            predictions = torch.empty((0, min(5, len(classes))), dtype=torch.int64)
        # Classification, top-k selection and validation are outside latency.
        if any(not torch.isfinite(values).all().item() for values in logits):
            raise RuntimeError('Non-finite logits; retry with --precision fp32')
        del pixels, logits
        preprocess_ms = input_ms + crop_ms + normalize_ms
        return predictions, dict(input_transfer_ms=input_ms, crop_ms=crop_ms,
                                 normalize_transfer_ms=normalize_ms, preprocess_ms=preprocess_ms,
                                 latency_ms=latency_ms)

    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=True)
    runs, samples = [], []
    print(f"{job['method']} fold{job['fold']}: {len(job['images'])} documents, "
          f"{config.image_size}x{config.image_size}, {job['precision']}, device={device}", flush=True)
    for run in range(1, job['runs'] + 1):
        for index in range(job['warmup']):
            image, boxes, targets = read_page(job['images'][index % len(job['images'])])
            predict(image, boxes)
            image.close()
        synchronize()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        current = []
        for index, path in enumerate(job['images'], 1):
            # Disk reads, decoding and GT box/label preparation precede all timers.
            image, boxes, targets = read_page(path)
            predictions, metrics = predict(image, boxes)
            image.close()
            matches = predictions.eq(targets[:, None])
            total, known = len(targets), int((targets >= 0).sum())
            top1, top5 = int(matches[:, 0].sum()), int(matches.any(dim=1).sum())
            row = dict(run=run, fold=job['fold'], method=job['method'], image=path,
                       book_id=book_for_image(path), characters=total, known_characters=known,
                       unknown_characters=total-known, top1_correct=top1, top5_correct=top5,
                       top1=100*top1/total if total else None, top5=100*top5/total if total else None,
                       **metrics)
            current.append(row)
            del predictions, matches
            if index % 100 == 0:
                print(f"{job['method']} fold{job['fold']} run {run}: {index}/{len(job['images'])} documents", flush=True)
        synchronize()
        characters = sum(row['characters'] for row in current)
        metrics = dict(run=run, images=len(current), characters=characters,
                       known_characters=sum(row['known_characters'] for row in current),
                       top1_correct=sum(row['top1_correct'] for row in current),
                       top5_correct=sum(row['top5_correct'] for row in current))
        for stage in STAGES:
            metrics[f'{stage}_ms'] = statistics.mean(row[f'{stage}_ms'] for row in current)
        metrics['top1'] = 100*metrics['top1_correct']/characters
        metrics['top5'] = 100*metrics['top5_correct']/characters
        for kind in ('allocated', 'reserved'):
            metrics[f'peak_{kind}_mib'] = getattr(torch.cuda, f'max_memory_{kind}')(device)/2**20 if cuda else None
        runs.append(metrics)
        samples.extend(current)
        # Persist complete runs so interruption does not discard earlier run details.
        reference.write_csv(output / 'per_image.csv', samples)
        reference.write_csv(output / 'runs.csv', runs)
        print(f"{job['method']} fold{job['fold']} run {run}/{job['runs']}: "
              f"crop={metrics['crop_ms']:.3f}, latency={metrics['latency_ms']:.3f} ms/document; "
              f"Top-1={metrics['top1']:.4f}%, Top-5={metrics['top5']:.4f}%", flush=True)

    summary = dict(method=job['method'], model='resnet18', distillation='kd', fold=job['fold'],
                   checkpoint=job['checkpoint'], images=len(job['images']), characters=runs[0]['characters'],
                   known_characters=runs[0]['known_characters'],
                   unknown_characters=runs[0]['characters']-runs[0]['known_characters'],
                   runs=job['runs'], batch=1, character_batch_size=job['batch_size'],
                   image_size=config.image_size, square_pad=config.square_pad, precision=job['precision'],
                   device=str(device), smoke_test=job['smoke_test'], experiment_id=job['experiment_id'],
                   latency_scope=LATENCY_SCOPE, implementation=IMPLEMENTATION)
    for stage in STAGES:
        summary[f'{stage}_mean_ms'], summary[f'{stage}_std_ms'] = reference.mean_std([r[f'{stage}_ms'] for r in runs])
    for key in ('top1', 'top5'):
        summary[key], summary[f'{key}_std'] = reference.mean_std([r[key] for r in runs])
    for kind in ('allocated', 'reserved'):
        key = f'peak_{kind}_mib'
        summary[key] = max(r[key] for r in runs) if cuda else None
    metadata = {key: value for key, value in job.items() if key != 'images'}
    metadata.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        torch=str(torch.__version__), torchvision=torchvision.__version__, pillow=PIL.__version__,
        numpy=np.__version__, opencv=cv2.__version__ if cv2 is not None else None,
        opencv_threads=cv2.getNumThreads() if cv2 is not None else None,
        opencv_interpolation='INTER_LINEAR' if cv2 is not None else None,
        cuda_runtime=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(device) if cuda else None,
        cudnn_version=torch.backends.cudnn.version(), checkpoint_sha256=file_hash(job['checkpoint']),
        annotation_sha256=annotation_hashes, book_splits_sha256=file_hash(job['book_splits']),
        class_mapping_sha256=hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest(),
        image_list_sha256=hashlib.sha256('\n'.join(job['images']).encode()).hexdigest(),
        max_gt_rounding_error_pixels=max(audit_errors.values()), clipped_boxes=sum(clipped_counts.values()),
        result_schema_version=RESULT_SCHEMA_VERSION, latency_scope=LATENCY_SCOPE,
        implementation=IMPLEMENTATION,
        latency_definition='synchronized wall time from decoded RGB document to ready normalized classifier input; stops before classification; excludes disk I/O, decode, GT preparation, classification, top-k and result writing',
        preprocess_definition='sum of input_transfer + crop + normalize_transfer stage times; main latency additionally includes Python and synchronization overhead over the entire preparation call',
        input_transfer_definition='method input preparation: PIL-to-NumPy RGB conversion for OpenCV; uint8 page conversion/upload for ROIAlign; zero for PIL',
        crop_definition={
            'pil': 'PIL crop/white-pad/bilinear resize',
            'opencv': 'NumPy xyxy slice/OpenCV white-pad/INTER_LINEAR resize on CPU',
            'roi_align': 'size-grouped GPU uint8 gather/white-pad, canvas FP32 conversion and FP32 ROIAlign; original ROI order restored',
        }[job['method']] + '; excludes input preparation and tensor normalization',
        classification_definition='after stopping latency, evaluate the same prepared pixel tensor with ResNet18-KD for Top-1/Top-5',
        precision_definition='FP16 weights/inputs without autocast' if dtype == torch.float16 else 'FP32 weights/inputs',
        roi_precision_definition='uint8 page upload; FP32 canvas sampling, normalization, output and classifier weights',
        cpu_normalization_definition='batched CPU FP32 /255, subtract mean, divide std; cast/upload after normalization',
        accuracy_definition='micro over ALL GT characters per run; unknown Unicode counts as incorrect; repeated runs averaged',
        fold_definition='book-disjoint validation fold for each checkpoint; each document evaluated once per run',
        std_definition='sample standard deviation across complete-run means, not across images',
        memory_definition='PyTorch allocator peak across preprocessing and classifier evaluation after warm-up; includes resident classifier; MiB=2**20 bytes',
        bbox_definition='exact integer CODH GT boxes, clipped to image; YOLO GT audited within 0.05 pixel',
        image_size=config.image_size, square_pad=config.square_pad, mean=list(config.mean), std=list(config.std),
        aligned=True, spatial_scale=1., sampling_ratio=job['sampling_ratio'],
        cpu_script_sha256=file_hash(Path(__file__).parent / 'pil.py'),
        opencv_script_sha256=file_hash(Path(__file__).parent / 'opencv.py'),
        roi_script_sha256=file_hash(Path(__file__).parent / 'roialigh.py'))
    write_json(output / 'result.json', dict(summary=summary, runs=runs, metadata=metadata))
    return summary


def aggregate_results(results, output):
    """Out-of-fold micro accuracy and document-weighted latency, per method."""
    aggregates = []
    for method in dict.fromkeys(result['summary']['method'] for result in results):
        selected = [result for result in results if result['summary']['method'] == method]
        summaries = [result['summary'] for result in selected]
        total_images = sum(row['images'] for row in summaries)
        total_characters = sum(row['characters'] for row in summaries)
        combined_runs = []
        for index in range(summaries[0]['runs']):
            values = [result['runs'][index] for result in selected]
            row = {f'{stage}_ms': sum(r[f'{stage}_ms']*r['images'] for r in values)/total_images for stage in STAGES}
            for key in ('top1', 'top5'):
                row[key] = 100*sum(r[f'{key}_correct'] for r in values)/total_characters
            combined_runs.append(row)
        row = dict(method=method, folds=len(selected), images=total_images, characters=total_characters,
                   unknown_characters=sum(r['unknown_characters'] for r in summaries),
                   runs=summaries[0]['runs'], precision=summaries[0]['precision'],
                   smoke_test=any(r['smoke_test'] for r in summaries), experiment_id=summaries[0]['experiment_id'],
                   latency_scope=LATENCY_SCOPE, implementation=IMPLEMENTATION)
        for stage in STAGES:
            row[f'{stage}_mean_ms'], row[f'{stage}_std_ms'] = reference.mean_std([r[f'{stage}_ms'] for r in combined_runs])
        for key in ('top1', 'top5'):
            row[key], row[f'{key}_std'] = reference.mean_std([r[key] for r in combined_runs])
            row[f'{key}_fold_mean'] = statistics.mean(r[key] for r in summaries)
            row[f'{key}_fold_std'] = statistics.stdev(r[key] for r in summaries) if len(summaries) > 1 else 0.
        aggregates.append(row)
    comparison = {}
    by_method = {row['method']: row for row in aggregates}
    # Preserve PIL/ROI comparison keys while supporting all available pairs.
    for baseline, candidate in (('pil', 'opencv'), ('pil', 'roi_align'), ('opencv', 'roi_align')):
        if baseline not in by_method or candidate not in by_method:
            continue
        label = 'roi' if candidate == 'roi_align' else candidate
        for stage in ('crop', 'preprocess', 'latency'):
            comparison[f'{stage}_speedup_{baseline}_over_{label}'] = (
                by_method[baseline][f'{stage}_mean_ms']/by_method[candidate][f'{stage}_mean_ms'])
        for key in ('top1', 'top5'):
            comparison[f'{key}_change_percentage_points_{label}_minus_{baseline}'] = (
                by_method[candidate][key]-by_method[baseline][key])
    reference.write_csv(output / 'method_summary.csv', aggregates)
    write_json(output / 'comparison.json', dict(methods=aggregates, comparison=comparison,
               latency_scope=LATENCY_SCOPE, result_schema_version=RESULT_SCHEMA_VERSION, implementation=IMPLEMENTATION,
               aggregation='document-weighted preclassification wall time and character-micro accuracy over validation folds; no ensemble',
               folds=[result['summary'] for result in results]))
    for row in aggregates:
        print(f"{row['method']}: {row['images']} documents; latency={row['latency_mean_ms']:.3f} "
              f"+/- {row['latency_std_ms']:.3f} ms/document; Top-1={row['top1']:.4f}%, Top-5={row['top5']:.4f}%", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description='Compare PIL, NumPy+OpenCV and GPU ROIAlign preclassification latency and ResNet18-KD accuracy.', allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', '--method', choices=METHODS, nargs='+', default=list(METHODS))
    parser.add_argument('--folds', type=int, nargs='+', choices=range(5), default=list(range(5)))
    parser.add_argument('--dataset-root', '--dataset_root', type=Path, default=BASE_DIR / 'detection/dataset_codh')
    parser.add_argument('--codh-root', '--codh_root', type=Path, default=BASE_DIR.parent / 'codh_dataset')
    parser.add_argument('--book-splits', type=Path, default=BASE_DIR / 'classification/dataset_codh/book_splits.json')
    parser.add_argument('--checkpoint-root', '--checkpoint_root', type=Path, default=BASE_DIR / 'classification/outputs/kd_fivefold')
    parser.add_argument('--device', default='0', help='One CUDA index (0 or cuda:0); cpu supports PIL/OpenCV with FP32')
    parser.add_argument('--precision', choices=['fp16', 'fp32'], default='fp32',
                        help='Default FP32 for all methods; ROIAlign requires FP32; FP16 is only available for PIL/OpenCV')
    parser.add_argument('--batch', type=int, choices=[1], default=1, help='Documents per call, matching detection/latency.py')
    parser.add_argument('--batch-size', '--batch_size', type=int, default=512, help='Characters per ResNet18 forward; same for all selected methods')
    parser.add_argument('--roi-batch-size', type=int, default=256)
    parser.add_argument('--max-canvas-pixels', type=int, default=4_000_000)
    parser.add_argument('--sampling-ratio', type=int, default=-1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=20, help='Complete document predictions before EACH run')
    parser.add_argument('--threads', type=int, default=1, help='Fixed PyTorch/OpenCV CPU thread count')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-images', type=int, help='SMOKE TEST: only first N sorted documents per fold')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'outputs/evaluation_fp32',
                        help='Latest details per method/fold; completed fold summaries append to summary.csv')
    parser.add_argument('--dry-run', action='store_true', help='Resolve/check folds, paths and model configs, without loading models or writing results')
    parser.add_argument('--worker-job', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        return args
    args.device = args.device.removeprefix('cuda:')
    if args.device != 'cpu' and not args.device.isdigit():
        parser.error('--device must be one CUDA index or cpu')
    if 'roi_align' in args.methods and args.precision != 'fp32':
        parser.error('ROIAlign requires --precision fp32; use FP32 for the three-method comparison')
    if args.device == 'cpu' and (args.precision != 'fp32' or 'roi_align' in args.methods):
        parser.error('CPU requires --methods pil and/or opencv with --precision fp32; GPU ROIAlign requires CUDA')
    if len(set(args.methods)) != len(args.methods) or len(set(args.folds)) != len(args.folds):
        parser.error('Duplicate methods/folds')
    for key in ('runs', 'warmup', 'threads', 'batch_size', 'roi_batch_size', 'max_canvas_pixels', 'max_images'):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f'--{key.replace("_", "-")} must be positive')
    if args.sampling_ratio < -1:
        parser.error('--sampling-ratio must be >= -1')
    return args


def main():
    args = parse_args()
    if args.worker_job:
        benchmark_worker(json.loads(Path(args.worker_job).read_text(encoding='utf-8')))
        return
    root = args.dataset_root.resolve()
    splits = json.loads(args.book_splits.read_text(encoding='utf-8'))
    output = args.output.resolve()
    jobs, seen_images = [], set()
    experiment_id = datetime.now(timezone.utc).isoformat()
    mapping = None
    for fold in args.folds:
        images = reference.collect_images(root / f'folds/fold{fold}/data.yaml', 'val', root)
        if seen_images.intersection(images):
            raise ValueError('A document appears in more than one validation fold')
        seen_images.update(images)
        validation_books = set(splits[f'fold{fold}']['valid'])
        if {book_for_image(path) for path in images} != validation_books:
            raise ValueError(f'Detection/classification validation-book mismatch: fold{fold}')
        if validation_books & set(splits[f'fold{fold}']['train']):
            raise ValueError(f'Overlapping classifier train/validation books: fold{fold}')
        for book in validation_books:
            path = args.codh_root / book / f'{book}_coordinate.csv'
            if not path.is_file():
                raise FileNotFoundError(path)
        checkpoint = args.checkpoint_root / f'resnet18_fold{fold}_kd/best.pth'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        config = json.loads(checkpoint.with_name('config.json').read_text(encoding='utf-8'))
        if config.get('model') != 'resnet18' or config.get('method') != 'kd' or config.get('fold') != fold:
            raise ValueError(f'Expected matching ResNet18-KD config: {checkpoint.parent}')
        contract = (config['image_size'], config.get('stretch', False), config['classes'])
        if mapping is not None and mapping != contract:
            raise ValueError('Fold checkpoints have different preprocessing/class mappings')
        mapping = contract
        full_count = len(images)
        if args.max_images:
            images = images[:args.max_images]
        for path in images:
            label = root / 'labels' / f'{Path(path).stem}.txt'
            if not label.is_file():
                raise FileNotFoundError(label)
        for method in args.methods:
            job = {key: (str(value.resolve()) if isinstance(value, Path) else value)
                   for key, value in vars(args).items() if key not in {'methods', 'folds', 'worker_job', 'dry_run'}}
            job.update(method=method, fold=fold, images=images,
                       books=sorted({book_for_image(path) for path in images}), checkpoint=str(checkpoint.resolve()),
                       full_fold_images=full_count, smoke_test=len(images) != full_count,
                       output=str(output / method / f'fold{fold}'), experiment_id=experiment_id)
            jobs.append(job)
    # Complete each method's folds in sequence, with fresh worker processes.
    jobs.sort(key=lambda job: (args.methods.index(job['method']), args.folds.index(job['fold'])))
    if set(args.folds) == set(range(5)):
        all_images = {str(p.resolve()) for p in (root / 'images').iterdir() if p.suffix.lower() in reference.IMAGE_SUFFIXES}
        if seen_images != all_images:
            raise ValueError('Five validation folds do not partition the full detection image directory')
    print(f'Protocol: {len(jobs)} independent method/fold jobs, {args.runs} runs, '
          f'{args.warmup} warm-ups/run, document batch=1, {args.precision}; '
          f'latency ends when classifier input is ready; I/O/decode/classification excluded.', flush=True)
    for job in jobs:
        print(f"  {job['method']} fold{job['fold']}: {len(job['images'])}/{job['full_fold_images']} documents; {job['checkpoint']}")
    if args.max_images:
        print('SMOKE TEST: per-fold document limit; not full-dataset accuracy/latency.', flush=True)
    if args.dry_run:
        print(f'Output: {output}')
        return
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for job in jobs:
        with tempfile.TemporaryDirectory(prefix='crop-evaluation-') as temporary:
            job_file = Path(temporary) / 'job.json'
            job_file.write_text(json.dumps(job), encoding='utf-8')
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker-job', str(job_file)], check=True)
        result = json.loads((Path(job['output']) / 'result.json').read_text(encoding='utf-8'))
        results.append(result)
        append_fold_summary(output / 'summary.csv', result['summary'])
    aggregate_results(results, output)
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    main()
