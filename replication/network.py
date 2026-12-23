"""Four-way acoustic classifier trained only on SPRSound 2022 training events."""

from copy import deepcopy
from math import ceil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .acoustics import BINS, SCALE, STEPS

EPOCHS = 18
BATCH = 96
KEEP = 5


def _block(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


class EventClassifier(nn.Module):
    """Learn local spectrogram shapes and pool both their strength and prevalence."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _block(6, 16, 5, 2), _block(16, 16), nn.MaxPool2d(2),
            _block(16, 32), _block(32, 32), nn.MaxPool2d(2),
            _block(32, 48), _block(48, 48), nn.Dropout2d(.1),
            _block(48, 64), nn.Dropout2d(.1),
        )
        self.classify = nn.Linear(128, 4)
        self.register_buffer("pitch", torch.linspace(-1.5, 1.5, BINS).reshape(1, 1, BINS, 1))

    def forward(self, x):
        pitch = self.pitch.expand(len(x), 1, BINS, x.shape[-1])
        x = self.encoder(torch.cat([x, pitch], dim=1))
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1)
        return self.classify(pooled)


def _augment(x, rng):
    if rng.random() < .5:
        x = x.flip(-1)
    x = x * (torch.rand((len(x), 1, 1, 1), device=x.device) * .32 + .84)
    x = x + torch.randn_like(x) * .08
    shift = int(rng.integers(-2, 3))
    if shift:
        x = torch.roll(x, shift, 2)
        if shift > 0:
            x[:, :, :shift] = 0
        else:
            x[:, :, shift:] = 0
    if rng.random() < .6:
        start = int(rng.integers(0, STEPS - 10))
        x[:, :, :, start:start + int(rng.integers(1, 11))] = 0
    if rng.random() < .35:
        start = int(rng.integers(0, BINS - 5))
        x[:, :, start:start + int(rng.integers(1, 6))] = 0
    return x


def fit(pixels, labels, device, seed):
    """Use all fitting rows once per epoch and oversample the two rare classes."""
    pixels, labels = np.asarray(pixels), np.asarray(labels)
    if (labels.ndim != 1 or pixels.shape != (len(labels), 5, BINS, STEPS)
            or pixels.dtype != np.int8 or not np.array_equal(np.unique(labels), np.arange(4))):
        raise ValueError("Expected aligned training images and all four sound categories")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EventClassifier().to(device=device, memory_format=torch.channels_last)
    order = np.arange(len(labels))
    wheeze, other = np.flatnonzero(labels == 3), np.flatnonzero(labels == 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=.0025, epochs=EPOCHS + 1,
        steps_per_epoch=ceil(len(order) / BATCH), pct_start=.15,
    )
    images = torch.as_tensor(np.require(pixels, requirements=["C", "W"]), device=device)
    y = torch.as_tensor(np.require(labels, requirements=["C", "W"]), dtype=torch.long, device=device)
    snapshots = []
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        model.train()
        for i in range(0, len(order), BATCH):
            indices = np.concatenate([order[i:i + BATCH], rng.choice(wheeze, 12), rng.choice(other, 4)])
            rows = torch.as_tensor(indices, device=device)
            batch = _augment(images.index_select(0, rows).float() / SCALE, rng)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits, y.index_select(0, rows), label_smoothing=.005)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch >= EPOCHS - KEEP:
            snapshots.append(deepcopy(model).eval().requires_grad_(False))
    return snapshots


@torch.inference_mode()
def predict(snapshots, pixels):
    """Pool logits over the last checkpoints and both time directions."""
    pixels = np.asarray(pixels)
    if (not snapshots or pixels.ndim != 4 or pixels.shape[1:] != (5, BINS, STEPS)
            or not len(pixels) or pixels.dtype != np.int8):
        raise ValueError("Expected trained snapshots and quantized event images")
    device = next(snapshots[0].parameters()).device
    output = []
    for i in range(0, len(pixels), 128):
        batch = np.require(pixels[i:i + 128], requirements=["C", "W"])
        x = torch.as_tensor(batch, device=device).float() / SCALE
        logits = [(m(x) + m(x.flip(-1))).cpu().numpy() / 2 for m in snapshots]
        output.append(np.mean(logits, axis=0))
    return np.concatenate(output)
