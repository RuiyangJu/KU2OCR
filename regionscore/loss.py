import math
import torch
from torch import nn


class RegionLoss(nn.Module):
    def __init__(self, negative_ratio=3.0, empty_negative_pixels=500):
        super().__init__()
        self.negative_ratio = float(negative_ratio)
        self.empty_negative_pixels = int(empty_negative_pixels)
        if self.negative_ratio <= 0 or self.empty_negative_pixels < 1:
            raise ValueError("Invalid OHEM settings")

    def forward(self, prediction, target, valid):
        if prediction.shape != target.shape or target.shape != valid.shape:
            raise ValueError("Prediction, target and valid mask must have identical shapes")
        prediction, target = prediction.float(), target.float()
        errors = (prediction - target).square()
        total = prediction.sum() * 0.0
        used = 0
        for error, truth, mask in zip(errors, target, valid):
            mask = mask > 0.5
            positive = error[mask & (truth >= 0.1)]
            negative = error[mask & (truth < 0.1)]
            if positive.numel() + negative.numel() == 0:
                continue
            used += 1
            if positive.numel():
                total = total + positive.mean()
                count = math.ceil(self.negative_ratio * positive.numel())
            else:
                count = self.empty_negative_pixels
            count = min(count, negative.numel())
            if count:
                total = total + negative.topk(count, sorted=False).values.mean()
        return total / max(used, 1)
