import csv
import fcntl
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from packed_dataset import (FORMAT_VERSION, PackedKuzushijiDataset, atomic_json,
                            checked_relative_path, file_sha256, load_manifest,
                            preprocess_image, stage_local_cache)


def check_local_directory(path):
    """Reject network cache locations, even when source and destination share a device."""
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    mountinfo = Path('/proc/self/mountinfo')
    if mountinfo.is_file():
        selected = (0, '')
        for line in mountinfo.read_text().splitlines():
            left, right = line.split(' - ', 1)
            mount = Path(left.split()[4].replace('\\040', ' ').replace('\\134', '\\'))
            if path == mount or mount in path.parents:
                selected = max(selected, (len(str(mount)), right.split()[0]))
        if selected[1] in {'nfs', 'nfs4', 'cifs', 'smb3', 'ceph', 'lustre'}:
            raise ValueError(f'--cache_dir is on {selected[1]}; choose /dev/shm or a local disk.')
    return path


def seed_ood_cache(source, destination, show_progress=True):
    """Copy committed HI cache files to local storage without copying .part files.

    Source files remain intact. A complete manifest or partial build state is
    published only after the corresponding files have passed checksum checks.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not (source / 'build.lock').is_file():
        return
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'build.lock').open('a+b') as target_lock:
        fcntl.flock(target_lock, fcntl.LOCK_EX)
        if any((destination / name).is_file() for name in ('manifest.json', 'build_state.json')):
            return
        with (source / 'build.lock').open('rb') as source_lock:
            fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            manifest_path, state_path = source / 'manifest.json', source / 'build_state.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
            if manifest:
                state = dict(build_id=manifest['build_id'], shards=manifest['shards'])
                files = manifest['files']
            elif state_path.is_file():
                state = json.loads(state_path.read_text())
                files = {info['file']: info for info in state['shards']}
            else:
                return
            print(f'Reuse committed HI cache files: {source} -> {destination}', flush=True)
            with tqdm(total=sum(info['bytes'] for info in files.values()), desc='Reuse HI shards',
                      unit='B', unit_scale=True, mininterval=1., disable=not show_progress) as progress:
                for name, info in files.items():
                    relative = checked_relative_path(name)
                    src, dst = source / relative, destination / relative
                    if dst.is_file() and dst.stat().st_size == info['bytes'] and file_sha256(dst) == info['sha256']:
                        progress.update(info['bytes'])
                        continue
                    if src.stat().st_size != info['bytes']:
                        raise ValueError(f'Incomplete committed HI cache file: {src}')
                    temporary = dst.with_name(dst.name + '.seed.part')
                    digest = hashlib.sha256()
                    try:
                        with src.open('rb') as input_stream, temporary.open('wb') as output_stream:
                            for block in iter(lambda: input_stream.read(8 * 1024 * 1024), b''):
                                output_stream.write(block)
                                digest.update(block)
                                progress.update(len(block))
                            output_stream.flush()
                            os.fsync(output_stream.fileno())
                        if temporary.stat().st_size != info['bytes'] or digest.hexdigest() != info['sha256']:
                            raise ValueError(f'HI cache checksum mismatch: {src}')
                        os.replace(temporary, dst)
                    finally:
                        temporary.unlink(missing_ok=True)
            atomic_json(destination / 'build_state.json', state)
            if manifest:
                atomic_json(destination / 'manifest.json', manifest)


def build_ood_cache(root, training_csv, classes, output, image_size, square_pad,
                    resample, workers=16, shard_size=65536, show_progress=True, reserve_bytes=0):
    """Pack HI in merged-CSV order with the global (6781-class) label mapping.

    Only deterministic resize/padding is cached. KDViews still samples the
    original paired random affine independently on every training access.
    Shards are atomic and completed shards survive an interrupted build.
    """
    root, training_csv, output = map(lambda p: Path(p).resolve(), (root, training_csv, output))
    if (output == root or root in output.parents or output in root.parents
            or output == training_csv.parent or output in training_csv.parents):
        raise ValueError('HI cache must be a dedicated directory outside the original dataset.')
    if image_size < 1 or workers < 1 or shard_size < 1:
        raise ValueError('Cache sizes and workers must be positive.')
    sources = ['labels.csv'] + (['classes.json'] if (root / 'classes.json').is_file() else [])
    contract = dict(format_version=FORMAT_VERSION, image_size=image_size, square_pad=square_pad,
                    resample=resample, shard_size=shard_size,
                    preprocessing=f"RGB-{'white-pad' if square_pad else 'stretch'}-PIL-{resample}-uint8",
                    source_sha256={name: file_sha256(root / name) for name in sources},
                    training_csv_sha256=file_sha256(training_csv),
                    classes_sha256=hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest())
    build_id = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:24]
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'build.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final, state_path = output / 'manifest.json', output / 'build_state.json'
        if final.is_file():
            manifest = load_manifest(output, root, image_size, square_pad, resample)
            if manifest['build_id'] != build_id:
                raise ValueError(f'HI cache sources/mapping/settings changed; choose a new cache directory: {output}')
            print(f'HI packed cache already complete: {output}', flush=True)
            return manifest
        if not state_path.is_file() and any(p.name != 'build.lock' for p in output.iterdir()):
            raise ValueError(f'HI cache directory is not an existing cache or empty: {output}')
        state = json.loads(state_path.read_text()) if state_path.is_file() else dict(build_id=build_id, shards=[])
        if state['build_id'] != build_id:
            raise ValueError(f'Incomplete HI cache uses different sources/settings: {output}')
        samples, seen = [], set()
        with training_csv.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                name, label = row['image_path'], int(row['class_id'])
                checked_relative_path(name)
                if name in seen or classes.get(row['unicode']) != label:
                    raise ValueError(f'Duplicate HI image or inconsistent global class ID: {name}')
                seen.add(name)
                samples.append((name, label))
        if not samples:
            raise ValueError('Empty HI training CSV.')
        atomic_json(state_path, state)
        files = {}
        arrays = {'labels.npy': np.asarray([label for _, label in samples], dtype=np.int32),
                  'book_indices.npy': np.zeros(len(samples), dtype=np.int16),
                  'fold0_train.npy': np.arange(len(samples), dtype=np.int32)}
        for name, array in arrays.items():
            temporary = output / (name + '.part')
            with temporary.open('wb') as stream:
                np.save(stream, array, allow_pickle=False)
            os.replace(temporary, output / name)
            files[name] = dict(bytes=(output / name).stat().st_size, sha256=file_sha256(output / name))
        print(f'Packing HI: {len(samples):,} images, {image_size}x{image_size}, '
              f'{resample}, square_pad={square_pad}; '
              f'RGB payload {len(samples) * image_size ** 2 * 3 / 1024 ** 3:.2f} GiB', flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor, tqdm(
                total=len(samples), desc=f'Pack HI {image_size}', unit='image',
                mininterval=1., disable=not show_progress) as progress:
            for start in range(0, len(samples), shard_size):
                number = start // shard_size
                count = min(shard_size, len(samples) - start)
                name = f'images_{number:05d}.npy'
                shape = [count, image_size, image_size, 3]
                if number < len(state['shards']):
                    info = state['shards'][number]
                    if (info['file'] != name or info['shape'] != shape
                            or file_sha256(output / name) != info['sha256']):
                        raise ValueError(f'Completed HI shard failed verification: {output / name}')
                else:
                    required = count * image_size ** 2 * 3 + 1024 * 1024
                    if shutil.disk_usage(output).free < required + reserve_bytes:
                        raise OSError(f'Not enough space to pack HI shard: {output / name}')
                    temporary = output / (name + '.part')
                    array = None
                    try:
                        array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=tuple(shape))
                        for offset in range(0, count, 256):
                            paths = [root / row[0] for row in samples[start + offset:start + min(count, offset + 256)]]
                            pixels = list(executor.map(
                                lambda path: preprocess_image(path, image_size, square_pad, resample), paths))
                            array[offset:offset + len(pixels)] = np.stack(pixels)
                        array.flush()
                        del array
                        array = None
                        with temporary.open('rb') as stream:
                            os.fsync(stream.fileno())
                        os.replace(temporary, output / name)
                    except BaseException:
                        # Failed mmaps may consume a quota despite having no committed data.
                        temporary.unlink(missing_ok=True)
                        raise
                    finally:
                        del array
                    info = dict(file=name, shape=shape, bytes=(output / name).stat().st_size,
                                sha256=file_sha256(output / name))
                    state['shards'].append(info)
                    atomic_json(state_path, state)
                files[name] = {key: info[key] for key in ('bytes', 'sha256')}
                progress.update(count)
        if (file_sha256(training_csv) != contract['training_csv_sha256']
                or any(file_sha256(root / name) != digest for name, digest in contract['source_sha256'].items())):
            raise ValueError('HI metadata changed during packing; no completed manifest was published.')
        manifest = dict(**contract, build_id=build_id, num_samples=len(samples), num_classes=len(classes),
                        books=['HI'], shards=state['shards'], files=files)
        atomic_json(final, manifest)
        return manifest


def prepare_packed_data(args, classes, report, processor):
    """Build missing deterministic caches, then stage teacher-first locally."""
    import train_kd as kd
    from build_packed_dataset import build

    teacher_size = int(processor.size['height'])
    if processor.size['width'] != teacher_size or int(processor.resample) != 3:
        raise ValueError('Teacher cache requires square native inputs and bicubic preprocessing.')
    reserve = kd.loader_shm_reserve_bytes(args, teacher_size)
    kd.check_loader_shm_space(reserve)
    cache_root = None if args.no_local_cache else check_local_directory(args.cache_dir)
    on_shm = (cache_root is not None and Path('/dev/shm').is_dir()
              and cache_root.stat().st_dev == Path('/dev/shm').stat().st_dev)
    local_reserve = max(512 * 1024 ** 2, reserve) if on_shm else 512 * 1024 ** 2
    # HI is built directly on local storage, avoiding NFS user quotas and a second copy.
    hi_root = cache_root if cache_root is not None else args.output_dir
    student_variant = f'packed_{args.image_size}' + ('_stretch' if args.stretch else '')
    hi_student_name = student_variant.replace('packed_', 'packed_ood_', 1)
    hi_teacher_name = f'packed_ood_{teacher_size}_metom'
    definitions = [
        ('ID_student', args.packed_root or args.dataset_root / student_variant,
         args.dataset_root, args.image_size, not args.stretch, 'bilinear'),
        ('ID_teacher', args.teacher_packed_root or args.dataset_root / f'packed_{teacher_size}_metom',
         args.dataset_root, teacher_size, False, 'bicubic'),
        ('HI_student', args.ood_packed_root or hi_root / hi_student_name,
         args.ood_root, args.image_size, not args.stretch, 'bilinear'),
        ('HI_teacher', args.ood_teacher_packed_root or hi_root / hi_teacher_name,
         args.ood_root, teacher_size, False, 'bicubic'),
    ]
    paths = [Path(item[1]).resolve() for item in definitions]
    if len(set(paths)) != len(paths) or any(a in b.parents for a in paths for b in paths if a != b):
        raise ValueError('The four packed cache directories must be distinct and cannot contain one another.')
    if cache_root is not None:
        if any(cache_root == p or p in cache_root.parents for p in paths):
            raise ValueError('--cache_dir cannot equal or be inside a packed source directory.')
        # Budget the entire remaining HI build before copying/seeding any large files.
        pending = 0
        for role, path, _, size, _, _ in definitions:
            path = Path(path).resolve()
            if not role.startswith('HI') or cache_root not in path.parents:
                continue
            existing = 0
            if (path / 'manifest.json').is_file():
                existing = sum(info['bytes'] for info in json.loads((path / 'manifest.json').read_text())['files'].values())
            elif (path / 'build_state.json').is_file():
                existing = sum(info['bytes'] for info in json.loads((path / 'build_state.json').read_text())['shards'])
            payload = report['ood_samples'] * (size ** 2 * 3 + 10) + 1024 * 1024
            pending += max(0, payload - existing)
        free = shutil.disk_usage(cache_root).free
        if free < pending + local_reserve:
            raise OSError(f'Local HI caches need {pending / 1024 ** 3:.2f} GiB more plus '
                          f'{local_reserve / 1024 ** 3:.2f} GiB reserved; '
                          f'only {free / 1024 ** 3:.2f} GiB is free in {cache_root}. '
                          'Choose --cache_dir on a larger local disk.')
    manifests, originals = {}, {}
    for role, path, root, size, pad, interpolation in definitions:
        path = Path(path).resolve()
        if role.startswith('HI'):
            # Resume completed/partial caches made by the previous NFS-based version.
            explicit = args.ood_packed_root if role == 'HI_student' else args.ood_teacher_packed_root
            if cache_root is not None and not explicit:
                seed_ood_cache(args.output_dir / path.name, path, not args.no_progress)
            path.mkdir(parents=True, exist_ok=True)
            same_local_device = cache_root is not None and path.stat().st_dev == cache_root.stat().st_dev
            manifest = build_ood_cache(root, args.output_dir / 'ood_train_all.csv', classes, path,
                                       size, pad, interpolation, args.cache_workers,
                                       args.cache_shard_size, not args.no_progress,
                                       reserve_bytes=local_reserve if same_local_device else 0)
        else:
            if not (path / 'manifest.json').is_file():
                build(root, path, size, pad, args.cache_workers, args.cache_shard_size,
                      not args.no_progress, interpolation)
            manifest = load_manifest(path, root, size, pad, interpolation)
        expected = report['id_samples'] if role.startswith('ID') else report['ood_samples']
        expected_classes = report['original_num_classes'] if role.startswith('ID') else len(classes)
        if manifest['num_samples'] != expected or manifest['num_classes'] != expected_classes:
            raise ValueError(f'{role} cache sample/class count does not match the full dataset.')
        manifests[role], originals[role] = manifest, path
    for prefix in ('ID', 'HI'):
        left, right = manifests[f'{prefix}_student'], manifests[f'{prefix}_teacher']
        for key in ('source_sha256', 'num_samples', 'num_classes', 'books'):
            if left[key] != right[key]:
                raise ValueError(f'{prefix} student/teacher cache mismatch: {key}')
    packed_bytes = sum(info['bytes'] for manifest in manifests.values() for info in manifest['files'].values())
    print(f'Four packed caches total: {packed_bytes / 1024 ** 3:.2f} GiB; '
          f'DataLoader /dev/shm reserve: {reserve / 1024 ** 3:.2f} GiB', flush=True)
    local = originals.copy()
    if not args.no_local_cache:
        print(f'Local cache directory: {cache_root}; '
              f'free={shutil.disk_usage(cache_root).free / 1024 ** 3:.2f} GiB', flush=True)
        for role in ('ID_teacher', 'HI_teacher', 'ID_student', 'HI_student'):
            if originals[role].stat().st_dev == cache_root.stat().st_dev:
                print(f'{role} already resides on local storage; no second copy needed.', flush=True)
                continue
            try:
                local[role] = stage_local_cache(originals[role], manifests[role], cache_root,
                                                not args.no_progress, reserve_bytes=local_reserve)
            except OSError as error:
                print(f'{role} will be read in place (local staging unavailable): {error}', flush=True)
    kd.check_loader_shm_space(reserve)
    metadata = dict(data_backend_used='paired_packed_ID_and_paired_packed_OOD',
                    cache_dir=str(args.cache_dir.expanduser().resolve()),
                    packed_bytes=packed_bytes, loader_shm_reserve_bytes=reserve,
                    local_cache_enabled=not args.no_local_cache,
                    caches={role: dict(source=str(originals[role]), used=str(local[role]),
                                       staged_locally=local[role] != originals[role],
                                       on_local_storage=cache_root is not None and local[role].stat().st_dev == cache_root.stat().st_dev,
                                       build_id=manifest['build_id'], samples=manifest['num_samples'])
                            for role, manifest in manifests.items()})
    for role, info in metadata['caches'].items():
        print(f'Packed {role}: {info["used"]} ({info["samples"]:,} images; '
              f'{"local copy" if info["staged_locally"] else "local packed cache" if info["on_local_storage"] else "source directory"})', flush=True)
    return local, manifests, metadata


def full_packed_pair(student_path, student_manifest, teacher_path, teacher_manifest, transform, paired_class):
    """Keep every packed row, including the original CODH validation split."""
    datasets = []
    for path, manifest in ((student_path, student_manifest), (teacher_path, teacher_manifest)):
        dataset = PackedKuzushijiDataset(path, manifest, 0, 'train')
        dataset.indices = np.arange(manifest['num_samples'], dtype=np.int64)
        datasets.append(dataset)
    if not np.array_equal(datasets[0].labels, datasets[1].labels):
        raise ValueError('Student and teacher full-data cache labels differ.')
    return paired_class(*datasets, transform)
