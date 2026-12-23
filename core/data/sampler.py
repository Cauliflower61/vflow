from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class ResumableDistributedBatchSampler(Sampler[list[int]]):
    """Distributed batch sampler resumable from a consumed batch count."""

    def __init__(
        self,
        *,
        dataset_size: int,
        batch_size: int,
        dp_size: int,
        dp_rank: int,
        seed: int = 0,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if dp_size <= 0:
            raise ValueError("dp_size must be positive")
        if not 0 <= dp_rank < dp_size:
            raise ValueError("dp_rank must be between 0 and dp_size - 1")

        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last

        if drop_last:
            dp_batch_size = batch_size * dp_size
            self.num_batches_per_dp_rank = dataset_size // dp_batch_size
            self.num_samples_per_dp_rank = self.num_batches_per_dp_rank * batch_size
        else:
            self.num_samples_per_dp_rank = math.ceil(dataset_size / dp_size)
            self.num_batches_per_dp_rank = math.ceil(self.num_samples_per_dp_rank / batch_size)
        if self.num_batches_per_dp_rank == 0:
            raise ValueError(
                "dataset is too small to produce a distributed batch; "
                "reduce batch_size or disable drop_last"
            )

        self.total_num_samples = self.num_samples_per_dp_rank * dp_size
        self.step = 0

    def set_step(self, step: int) -> None:
        if step < 0:
            raise ValueError("step must be non-negative")
        self.step = step

    def _get_epoch_indices(self, epoch: int) -> list[int]:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + epoch)
            indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        else:
            indices = list(range(self.dataset_size))

        if self.drop_last:
            indices = indices[: self.total_num_samples]
        else:
            padding_size = self.total_num_samples - len(indices)
            if padding_size > 0:
                repeats = math.ceil(padding_size / len(indices))
                indices += (indices * repeats)[:padding_size]

        indices = indices[self.dp_rank : self.total_num_samples : self.dp_size]
        if len(indices) != self.num_samples_per_dp_rank:
            raise RuntimeError(
                f"dp_rank {self.dp_rank} received {len(indices)} samples, "
                f"expected {self.num_samples_per_dp_rank}"
            )
        return indices

    def __iter__(self) -> Iterator[list[int]]:
        step = self.step
        while True:
            epoch, batch_offset = divmod(step, self.num_batches_per_dp_rank)
            indices = self._get_epoch_indices(epoch)
            for batch_index in range(batch_offset, self.num_batches_per_dp_rank):
                start = batch_index * self.batch_size
                batch = indices[start : start + self.batch_size]
                step += 1
                self.step = step
                yield batch

    def __len__(self) -> int:
        return self.num_batches_per_dp_rank


class DistributedEvalSampler(Sampler[int]):
    """Finite rank-sharded evaluation sampler padded to equal length across DP ranks.

    Under FSDP2 every rank must execute the exact same number of forward passes. Tail slots
    beyond ``dataset_size`` are padded with index ``0`` and marked ``False`` in ``valid_mask``
    so metrics can ignore padded samples before ``all_reduce``.
    """

    def __init__(
        self,
        *,
        dataset_size: int,
        dp_size: int,
        dp_rank: int,
        max_samples_per_dp_rank: int | None = None,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if dp_size <= 0:
            raise ValueError("dp_size must be positive")
        if not 0 <= dp_rank < dp_size:
            raise ValueError("dp_rank must be between 0 and dp_size - 1")
        if max_samples_per_dp_rank is not None and max_samples_per_dp_rank <= 0:
            raise ValueError("max_samples_per_dp_rank must be positive")

        self.dataset_size = dataset_size
        self.dp_size = dp_size
        self.dp_rank = dp_rank

        self.num_samples_per_dp_rank = math.ceil(dataset_size / dp_size)
        self.total_num_samples = self.num_samples_per_dp_rank * dp_size

        padding_size = self.total_num_samples - dataset_size
        all_indices = list(range(dataset_size)) + [0] * padding_size
        all_valid = [True] * dataset_size + [False] * padding_size

        rank_indices = all_indices[self.dp_rank : self.total_num_samples : self.dp_size]
        rank_valid = all_valid[self.dp_rank : self.total_num_samples : self.dp_size]
        if max_samples_per_dp_rank is not None:
            rank_indices = rank_indices[:max_samples_per_dp_rank]
            rank_valid = rank_valid[:max_samples_per_dp_rank]

        self.indices: tuple[int, ...] = tuple(rank_indices)
        self.valid_mask: tuple[bool, ...] = tuple(rank_valid)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


__all__ = ["DistributedEvalSampler", "ResumableDistributedBatchSampler"]
