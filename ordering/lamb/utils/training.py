from __future__ import annotations
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data import PageDataset, collate_pages, gt_ids, decode_page
from ..models.deep_ar import DeepAR, predict_batch
from ...evaluate import score_page, summarise


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)


def make_loader(path, args, train):
    ds = PageDataset(path, image_size=args.image_size, seed=args.seed, shuffle=train,
                     dataset_root=getattr(args, 'dataset_root', None))
    if not len(ds):
        raise ValueError('Training dataset is empty' if train else 'Validation dataset is empty')
    if train and args.image_size == 32:
        # EfficientNet reaches 1x1 at this resolution. BatchNorm needs more
        # than one value per channel, including in the final partial batch.
        if args.batch_size < 1:
            raise ValueError('batch size must be positive')
        last_batch = len(ds) % args.batch_size or min(args.batch_size, len(ds))
        if min(args.batch_size, len(ds)) == 1 or last_batch == 1:
            raise ValueError('32x32 training would produce a singleton BatchNorm batch; '
                             'use image size >= 33 (64 recommended for smoke tests) '
                             'or a batch size that leaves no singleton batch')
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.num_workers, collate_fn=collate_pages,
                      worker_init_fn=_worker_init, pin_memory=args.device.startswith('cuda'))


def _check_split_overlap(train_dataset, val_dataset):
    """A held-out page/image must not participate in the training set."""
    if val_dataset is None:
        return
    train_pages = {str(row['page_id']) for row in train_dataset.rows if row.get('page_id') is not None}
    val_pages = {str(row['page_id']) for row in val_dataset.rows if row.get('page_id') is not None}
    train_images = {Path(row['image_path']).resolve() for row in train_dataset.rows}
    val_images = {Path(row['image_path']).resolve() for row in val_dataset.rows}
    def image_inodes(paths):
        identities = set()
        for path in paths:
            if path.is_file():
                info = path.stat()
                identities.add((info.st_dev, info.st_ino))
        return identities
    aliases = image_inodes(train_images) & image_inodes(val_images)
    if train_pages & val_pages or train_images & val_images or aliases:
        raise ValueError('Training and validation inputs overlap by page_id or image_path')


def _prepare_output(path):
    output = Path(path)
    if any((output / name).exists() for name in ('history.jsonl', 'last.pt', 'best.pt')):
        raise ValueError('Output already contains training artifacts; choose a new output (resume is not implemented)')
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_epoch(model, loader, device, optimizer=None, grad_clip=0.0, *, progress_desc=None):
    if not math.isfinite(grad_clip) or grad_clip < 0:
        raise ValueError('grad clip must be finite and nonnegative')
    model.train(optimizer is not None)
    loss_sum, count = 0., 0
    with tqdm(loader, desc=progress_desc, unit='batch', dynamic_ncols=True,
              disable=progress_desc is None) as progress:
        for batch in progress:
            im = batch['images'].to(device); xy = batch['xy'].to(device)
            mask = batch['mask'].to(device); targets = batch['targets'].to(device)
            with torch.set_grad_enabled(optimizer is not None):
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                loss = model.teacher_forced_loss(im, xy, mask, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError('Deep-AR produced a nonfinite loss')
                if optimizer is not None:
                    loss.backward()
                    # A finite loss does not imply finite gradients. Refuse the
                    # update before SGD can corrupt parameters or momentum state.
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip if grad_clip > 0 else float('inf'),
                        error_if_nonfinite=True)
                    optimizer.step()
            # teacher_forced_loss averages valid character decisions plus one EOS
            # per page. Weight that same denominator across variable-length batches.
            decisions = int(mask.sum()) + len(mask)
            loss_sum += float(loss.detach()) * decisions
            count += decisions
            if progress_desc is not None:
                progress.set_postfix(loss=f'{loss_sum / max(1, count):.6f}', refresh=False)
    return loss_sum / max(1, count)


@torch.no_grad()
def evaluate_model(model, loader, device, *, progress_desc=None):
    """Use the same page-macro NED as the standalone evaluator for selection."""
    scores = []
    with tqdm(loader, desc=progress_desc, unit='batch', dynamic_ncols=True,
              disable=progress_desc is None) as progress:
        for batch in progress:
            pred = predict_batch(model, batch, device)
            for sample, seq in zip(batch['samples'], pred):
                gt = gt_ids(decode_page(sample['row'], labelled=True))
                scores.append(score_page(gt, seq))
            if progress_desc is not None:
                progress.set_postfix(pages=len(scores), refresh=False)
    if not scores:
        return 0.
    return summarise(scores, has_order_cer=False, has_e2e_cer=False)['macro_ned']


def train_main(args):
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32 or args.num_workers < 0:
        raise ValueError('epochs/batch size must be positive, image size >= 32, and workers nonnegative')
    if (not all(math.isfinite(value) for value in (args.lr, args.momentum, args.grad_clip))
            or args.lr <= 0 or not 0 <= args.momentum < 1 or args.grad_clip < 0):
        raise ValueError('learning rate must be finite and positive, momentum finite and in [0,1), '
                         'and grad clip finite and nonnegative')
    output = _prepare_output(args.output)
    set_seed(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    device = torch.device(args.device)
    train_loader = make_loader(args.train, args, True)
    val_loader = make_loader(args.val, args, False) if args.val else None
    _check_split_overlap(train_loader.dataset, val_loader.dataset if val_loader is not None else None)
    model = DeepAR(args.dim, args.hidden, args.heads).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    best = -float('inf')
    show_progress = not getattr(args, 'no_progress', False)
    for epoch in range(1, args.epochs+1):
        train_loader.dataset.set_epoch(epoch)
        tic = time.time()
        train_desc = f'Epoch {epoch}/{args.epochs} Train' if show_progress else None
        val_desc = f'Epoch {epoch}/{args.epochs} Validation' if show_progress else None
        train_loss = run_epoch(model, train_loader, device, opt, args.grad_clip, progress_desc=train_desc)
        val_acc = evaluate_model(model, val_loader, device, progress_desc=val_desc) if val_loader else None
        record = {'epoch':epoch, 'train_loss':train_loss, 'val_macro_accuracy':val_acc,
                  'duration_sec':time.time()-tic}
        print(json.dumps(record), flush=True)
        with (output/'history.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        cfg = {'dim':args.dim, 'hidden':args.hidden, 'heads':args.heads, 'image_size':args.image_size,
               'image_transform': 'stretch_full_page',
               'position_features': 'bbox_center_bilinear_border',
               'nearest_neighbor_coordinates': 'original_pixels',
               'attention_context': 'all_valid_positions', 'model_version': 2}
        ckpt = {'model':model.state_dict(), 'config':cfg, 'epoch':epoch, 'optimizer':opt.state_dict()}
        torch.save(ckpt, output/'last.pt')
        metric = val_acc if val_acc is not None else -train_loss
        if metric > best:
            best = metric
            torch.save(ckpt, output/'best.pt')
    return model


def add_train_args(p: argparse.ArgumentParser, *, default_train=None, default_val=None):
    p.add_argument('--train', required=default_train is None, default=default_train, help='GT-labelled fold TXT, manifest CSV, annotation JSON, or legacy JSONL')
    p.add_argument('--val', default=default_val, help='Optional labelled validation input in the same formats')
    p.add_argument('--dataset-root', default=None, help='Dataset root for canonical annotation/image relative paths')
    p.add_argument('--output', default='runs/deep_ar')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--image-size', type=int, default=672)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--grad-clip', type=float, default=0.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-progress', action='store_true', help='Hide training and validation progress bars')
