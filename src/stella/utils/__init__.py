"""Stella M1 utilities."""

from typing import Iterable

import torch


def count_parameters(model, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def parameter_table(model) -> str:
    lines = []
    total = 0
    for name, p in model.named_parameters():
        lines.append(f"{name}: {tuple(p.shape)} = {p.numel():,} ({'trainable' if p.requires_grad else 'frozen'})")
        total += p.numel()
    lines.append(f"Total parameters: {total:,}")
    return "\n".join(lines)


def get_device() -> torch.device:
    return torch.device("cpu")
