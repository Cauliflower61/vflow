import random
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    resolved = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"unsupported torch dtype: {dtype!r}")
    return resolved


def autocast_context(
    device: torch.device,
    dtype: str | torch.dtype | None,
) -> AbstractContextManager[Any]:
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=resolve_dtype(dtype))


@contextmanager
def track_step(device: torch.device) -> Iterator[dict[str, float]]:
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    metrics: dict[str, float] = {}
    start = time.perf_counter()
    yield metrics
    if is_cuda:
        torch.cuda.synchronize(device)
    metrics["step_time"] = time.perf_counter() - start
    if is_cuda:
        metrics["peak_memory"] = torch.cuda.max_memory_allocated(device) / (1024**3)


def shift_sigmas(progress: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply flow-matching time shift to normalized progress in ``[0, 1]``."""
    return (shift * progress) / (1.0 + (shift - 1.0) * progress)


__all__ = [
    "autocast_context",
    "resolve_dtype",
    "set_seed",
    "shift_sigmas",
    "track_step",
]
