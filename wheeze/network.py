"""Small convolutional detector. A score is evidence for a wheeze, not a probability."""

from copy import deepcopy
from dataclasses import dataclass
from math import ceil, log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 96


@dataclass(frozen=True)
class Recipe:
    seed: int
    learning_rate: float
    positive_weight: float


RECIPES = {
    "contrast": Recipe(123, 0.0025, 2.5),
    "compressed": Recipe(145, 0.002, 2.0),
}


def _block(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class WheezeNet(nn.Module):
    """A local classifier with smooth maximum pooling over frequency and time."""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            _block(channels, 16, 5, 2), _block(16, 16), nn.MaxPool2d(2),
            _block(16, 32), _block(32, 32), nn.MaxPool2d(2),
            _block(32, 64), _block(64, 64), nn.Dropout2d(0.15), nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        cells = self.layers(x)[:, 0]
        frames = torch.logsumexp(cells, dim=1) - log(cells.size(1))
        return torch.logsumexp(frames, dim=1) - log(frames.size(1))


def _augment(x, rng):
    if rng.random() < 0.5:
        x = x.flip(-1)
    gain = torch.rand((len(x), 1, 1, 1), device=x.device) * 0.45 + 0.78
    x = x * gain
    return x + torch.randn_like(x) * 0.13


def fit(images, labels, recipe, *, supplement=None):
    """Train on the supplied examples only and keep a fixed window of snapshots.

    With transfer training, draw 48 auxiliary examples with replacement per
    minibatch. The length of an epoch always comes from the primary dataset.
    """
    if len(images) != len(labels) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected matching inputs and labels from both classes")
    device = images.device
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    if supplement is not None:
        extra, extra_labels = supplement
        if (extra.shape[1:] != images.shape[1:] or np.shape(extra_labels) != (len(extra),)
                or not np.array_equal(np.unique(extra_labels), [0, 1])):
            raise ValueError("Expected compatible auxiliary examples with both classes")
        extra_y = torch.as_tensor(extra_labels, dtype=torch.float32, device=extra.device)
        n_extra = BATCH // 2
    weight = torch.tensor(recipe.positive_weight, device=device)
    rng = np.random.default_rng(recipe.seed)
    torch.manual_seed(recipe.seed)
    net = WheezeNet(images.shape[1]).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=recipe.learning_rate, weight_decay=0.02)
    # Stop at epoch 12 of the 14-epoch schedule. The averaging window is fixed
    # in advance and never changes in response to any validation or test score.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=recipe.learning_rate, epochs=14,
        steps_per_epoch=ceil(len(labels) / BATCH), pct_start=0.18,
    )
    indices = np.arange(len(labels))
    snapshots = []
    for epoch in range(1, 13):
        rng.shuffle(indices)
        if supplement is not None:
            draws = rng.choice(len(extra), size=(ceil(len(indices) / BATCH), n_extra))
        for step, start in enumerate(range(0, len(indices), BATCH)):
            batch = torch.as_tensor(indices[start:start + BATCH], device=device)
            x, target = images.index_select(0, batch).float(), y[batch]
            if supplement is not None:
                # Keep the full auxiliary corpus in host memory on smaller GPUs.
                take = torch.as_tensor(draws[step], device=extra.device)
                x = torch.cat([x, extra.index_select(0, take).to(device).float()])
                target = torch.cat([target, extra_y.index_select(0, take).to(device)])
            x = _augment(x, rng)
            opt.zero_grad(set_to_none=True)
            logits = net(x.contiguous(memory_format=torch.channels_last))
            # Preserve the reduction order of each reference training recipe.
            reduction = "mean" if supplement is None else "none"
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=weight, reduction=reduction
            )
            if supplement is not None:
                loss = loss.mean()
            loss.backward()
            opt.step()
            schedule.step()
        if epoch >= 6:
            snapshots.append(deepcopy(net).eval().requires_grad_(False))
    return snapshots


@torch.inference_mode()
def predict(snapshots, images):
    """Average the original and reversed views at every retained epoch."""
    predictions = []
    for net in snapshots:
        batches = []
        for start in range(0, len(images), BATCH):
            x = images[start:start + BATCH].float().contiguous(memory_format=torch.channels_last)
            batches.append((net(x) + net(x.flip(-1))) * 0.5)
        predictions.append(torch.cat(batches).cpu().numpy())
    return np.mean(predictions, axis=0)
