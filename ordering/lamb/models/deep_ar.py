"""Deep-AR network closely follows equations in section 3.4.

Faithful architectural motifs: EfficientNet U-Net dense encoder, per-point
image descriptors, permutation-equivariant attention over unordered points,
GRU autoregressive state, Wo state projection, dot-product pointer softmax,
teacher forcing, EOS, duplicate masking and greedy decoding.

Architecture sizes, BOS/EOS embeddings, coordinate sampling and decoder widths
were not specified in Lamb et al.; these are explicit reconstruction choices.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0


class ConvBlock(nn.Sequential):
    def __init__(self, inc, outc):
        super().__init__(nn.Conv2d(inc, outc, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outc), nn.ReLU(inplace=True),
                         nn.Conv2d(outc, outc, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outc), nn.ReLU(inplace=True))


class EfficientUNet(nn.Module):
    """EfficientNet-B0 encoder and 3 U-Net skip fusions, output stride 4."""
    def __init__(self, dim=128):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None).features
        self.up8 = ConvBlock(1280 + 112, 128)
        self.up4 = ConvBlock(128 + 40, 96)
        self.up2 = ConvBlock(96 + 24, dim)

    def forward(self, x):
        skips = {}
        for i, block in enumerate(self.backbone):
            x = block(x)
            if i in (2, 3, 5): skips[i] = x
        x = self.up8(torch.cat((F.interpolate(x, size=skips[5].shape[-2:], mode='bilinear', align_corners=False), skips[5]), 1))
        x = self.up4(torch.cat((F.interpolate(x, size=skips[3].shape[-2:], mode='bilinear', align_corners=False), skips[3]), 1))
        x = self.up2(torch.cat((F.interpolate(x, size=skips[2].shape[-2:], mode='bilinear', align_corners=False), skips[2]), 1))
        return x


class DeepAR(nn.Module):
    def __init__(self, dim=128, hidden=128, heads=4):
        super().__init__()
        if dim <= 0 or hidden <= 0 or heads <= 0 or dim % heads:
            raise ValueError('positive dimensions are required and dim must be divisible by heads')
        self.dim, self.hidden, self.heads = dim, hidden, heads
        self.encoder = EfficientUNet(dim)
        self.wq = nn.Linear(hidden, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gru = nn.GRUCell(2 * dim, hidden)
        self.wo = nn.Linear(hidden, dim)
        self.sos = nn.Parameter(torch.zeros(dim))
        self.eos = nn.Parameter(torch.randn(dim) * 0.02)
        self.s0 = nn.Parameter(torch.zeros(hidden))

    def point_features(self, images, xy):
        fmap = self.encoder(images)
        # Per-position feature vectors; grid_sample expects -1..1 coords.
        # Shape: B,N,2 -> B,N,1,2 -> B,C,N,1 -> B,N,C
        grid = 2 * xy.unsqueeze(2) - 1
        return F.grid_sample(fmap, grid, mode='bilinear', padding_mode='border', align_corners=False).squeeze(-1).transpose(1,2)

    @staticmethod
    def _check_inputs(images, xy, mask, targets=None):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('images must have shape B,3,H,W')
        if images.shape[0] == 0 or min(images.shape[-2:]) == 0:
            raise ValueError('images must contain a nonempty batch with positive spatial dimensions')
        if xy.ndim != 3 or xy.shape[-1] != 2 or xy.shape[0] != images.shape[0]:
            raise ValueError('xy must have shape B,N,2')
        if mask.shape != xy.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('mask must be a boolean B,N tensor (True means a valid candidate)')
        if images.device != xy.device or xy.device != mask.device:
            raise ValueError('images, xy and mask must be on the same device')
        if not torch.isfinite(xy[mask]).all():
            raise ValueError('valid candidate coordinates must be finite')
        if targets is not None:
            if targets.shape != mask.shape or targets.dtype != torch.long or targets.device != mask.device:
                raise ValueError('targets must be a long B,N tensor on the candidate device')
            for row_mask, row_target in zip(mask, targets):
                count = int(row_mask.sum())
                expected = row_mask.nonzero(as_tuple=True)[0]
                if not torch.equal(row_target[:count].sort().values, expected):
                    raise ValueError('each GT target must permute all valid candidate indices exactly once')
                if not torch.all(row_target[count:] == -1):
                    raise ValueError('target padding must be -1')

    def _step(self, state, previous, candidates, key_padding_mask, logit_mask=None):
        query = self.wq(state).unsqueeze(1)
        keys = self.wk(candidates)
        values = self.wv(candidates)
        context, _ = self.attention(query, keys, values, key_padding_mask=key_padding_mask, need_weights=False)
        state = self.gru(torch.cat((previous, context.squeeze(1)), dim=-1), state)
        out = self.wo(state)
        logits = torch.einsum('bd,bnd->bn', out, candidates)
        # Context can query all real positions, including already read ones.
        # Only the pointer distribution excludes visited candidates.
        if logit_mask is None:
            logit_mask = key_padding_mask
        logits = logits.masked_fill(logit_mask, float('-inf'))
        return logits, state

    def teacher_forced_loss(self, images, xy, mask, targets):
        """targets contains the input-array indices in GT ordering.

        A learned EOS candidate (index Nmax) is supervised after the final char.
        Completed sequences are kept out of subsequent loss/updates.
        """
        self._check_inputs(images, xy, mask, targets)
        # Padding has no geometric meaning. Avoid sending nonfinite padding
        # through grid_sample, whose backward can fail even when attention
        # subsequently masks those candidates.
        features = self.point_features(images, xy.masked_fill(~mask[..., None], 0))
        b, n, d = features.shape
        candidates = torch.cat((features, self.eos.view(1,1,d).expand(b,-1,-1)), 1)
        taken = ~mask.clone()
        state = self.s0.unsqueeze(0).expand(b,-1)
        previous = self.sos.unsqueeze(0).expand(b,-1)
        lens = mask.sum(dim=-1)
        padding_mask = torch.cat((~mask, torch.zeros((b, 1), dtype=torch.bool, device=mask.device)), 1)
        total_loss = images.new_zeros(())
        total_steps = 0
        for t in range(int(lens.max().item()) + 1):
            ongoing = lens >= t
            eos_or_target = torch.where(lens > t, targets[:, t] if t < n else torch.full_like(lens, -1),
                                        torch.full_like(lens, n))
            logit_mask = torch.cat((taken, torch.zeros((b, 1), dtype=torch.bool, device=mask.device)), 1)
            logits, new_state = self._step(state, previous, candidates, padding_mask, logit_mask)
            state = torch.where(ongoing[:, None], new_state, state)
            if ongoing.any():
                total_loss = total_loss + F.cross_entropy(logits[ongoing], eos_or_target[ongoing], reduction='sum')
                total_steps += int(ongoing.sum().item())
            if t < n:
                valid_char = lens > t
                idx = targets[:, t].clamp(min=0)
                # Do not mutate graph intermediate used by attention backward.
                taken = taken.scatter(1, idx[:,None], valid_char[:,None] | taken.gather(1, idx[:,None]))
                chosen = torch.gather(features, 1, idx[:,None,None].expand(-1,1,d)).squeeze(1)
                previous = torch.where(valid_char[:,None], chosen, previous)
        return total_loss / max(1, total_steps)

    @torch.no_grad()
    def greedy(self, images, xy, mask):
        """Returns list of predicted input-array indices per page (before reinsertion)."""
        self._check_inputs(images, xy, mask)
        features = self.point_features(images, xy.masked_fill(~mask[..., None], 0))
        b, n, d = features.shape
        candidates = torch.cat((features, self.eos.view(1,1,d).expand(b,-1,-1)), 1)
        taken = ~mask.clone()
        active = torch.ones(b, dtype=torch.bool, device=images.device)
        state = self.s0.unsqueeze(0).expand(b,-1)
        # Each row owns its history. expand alone aliases both the learned BOS
        # parameter and every batch row, so in-place updates would corrupt them.
        previous = self.sos.unsqueeze(0).expand(b,-1).clone()
        padding_mask = torch.cat((~mask, torch.zeros((b, 1), dtype=torch.bool, device=mask.device)), 1)
        sequences = [[] for _ in range(b)]
        for _ in range(n+1):
            if not active.any(): break
            logit_mask = torch.cat((taken, torch.zeros((b,1), dtype=torch.bool, device=images.device)), 1)
            logits, new_state = self._step(state, previous, candidates, padding_mask, logit_mask)
            state = torch.where(active[:, None], new_state, state)
            best_logits, pred = logits.max(dim=-1)
            if not torch.isfinite(best_logits[active]).all():
                raise RuntimeError('Deep-AR produced nonfinite prediction logits')
            for i in range(b):
                if active[i]:
                    j = int(pred[i].item())
                    if j == n: active[i] = False
                    else:
                        sequences[i].append(j)
                        taken[i, j] = True
                        previous[i] = features[i, j]
        return sequences


def reinsert_nearest(sequence: list[int], xy: torch.Tensor, n: int) -> list[int]:
    """Section 3.4 nearest predicted neighbor, above-before / below-after.
    
    xy uses original pixels (or one uniform scale), rather than independently
    normalizing x and y. Anchors are the originally predicted characters.
    Multiple omissions use y-order around each anchor; equal-y cases go after.
    No-anchor fallback and tie rules are implementation choices absent in the
    paper. Every result is a full permutation, including immediate EOS.
    """
    if n < 0 or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < n:
        raise ValueError('reinsertion requires n original-pixel coordinate pairs')
    points = xy[:n].detach().to(device='cpu', dtype=torch.float64)
    if not torch.isfinite(points).all():
        raise ValueError('reinsertion coordinates must be finite')
    seq = list(sequence)
    if any(type(i) is not int or i < 0 or i >= n for i in seq) or len(set(seq)) != len(seq):
        raise ValueError('greedy output contains an invalid or repeated candidate index')
    selected = set(seq)
    missing = [i for i in range(n) if i not in selected]
    spatial = lambda i: (float(points[i, 1]), -float(points[i, 0]), i)
    if not seq:
        # Immediate EOS supplies no predicted neighbor: use right-to-left,
        # then top-to-bottom as a deterministic geometry-only fallback.
        return sorted(missing, key=lambda i: (-float(points[i, 0]), float(points[i, 1]), i))
    before, after = {i: [] for i in seq}, {i: [] for i in seq}
    for i in missing:
        nearest = min(seq, key=lambda j: (float((points[i] - points[j]).square().sum()), spatial(j)))
        bucket = before if points[i, 1] < points[nearest, 1] else after
        bucket[nearest].append(i)
    result = []
    for anchor in seq:
        result.extend(sorted(before[anchor], key=spatial))
        result.append(anchor)
        result.extend(sorted(after[anchor], key=spatial))
    if sorted(result) != list(range(n)):
        raise RuntimeError('reinsertion did not produce the complete candidate permutation')
    return result


@torch.no_grad()
def predict_batch(model: DeepAR, batch: dict, device: torch.device) -> list[list[str]]:
    model.eval()
    ids = model.greedy(batch['images'].to(device), batch['xy'].to(device), batch['mask'].to(device))
    results = []
    for seq, sample in zip(ids, batch['samples']):
        if 'pixel_xy' not in sample:
            raise ValueError('prediction requires original-pixel candidate centers for nearest-neighbor reinsertion')
        indices = reinsert_nearest(seq, sample['pixel_xy'], len(sample['ids']))
        results.append([sample['ids'][i] for i in indices])
    return results
