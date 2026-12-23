from __future__ import annotations

from torch.utils.data import DataLoader, Dataset, Sampler

from core.config import DataLoaderConfig
from core.data.sampler import DistributedEvalSampler, ResumableDistributedBatchSampler
from core.distributed import DistributedManager


class DataManager:
    """Context-bound factory for resumable training and FSDP2-aligned validation dataloaders."""

    def __init__(self, dist_mgr: DistributedManager, *, seed: int = 42) -> None:
        self.dist_mgr = dist_mgr
        self.seed = seed

    def build_train(
        self,
        dataset: Dataset,
        config: DataLoaderConfig,
        *,
        batch_sampler: Sampler[list[int]] | None = None,
    ) -> DataLoader:
        if batch_sampler is None:
            batch_sampler = ResumableDistributedBatchSampler(
                dataset_size=len(dataset),
                batch_size=config.batch_size,
                dp_size=self.dist_mgr.dp_size,
                dp_rank=self.dist_mgr.dp_rank,
                seed=self.seed,
                shuffle=config.shuffle,
                drop_last=config.drop_last,
            )
        return DataLoader(
            dataset=dataset,
            batch_sampler=batch_sampler,
            pin_memory=config.pin_memory,
            num_workers=config.num_workers,
            prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
        )

    def build_val(
        self,
        dataset: Dataset,
        *,
        max_batches: int | None = None,
        num_workers: int = 2,
        pin_memory: bool = True,
    ) -> tuple[DataLoader, tuple[bool, ...]]:
        """Build a rank-sharded validation DataLoader padded to equal step count across DP ranks."""
        sampler = DistributedEvalSampler(
            dataset_size=len(dataset),
            dp_size=self.dist_mgr.dp_size,
            dp_rank=self.dist_mgr.dp_rank,
            max_samples_per_dp_rank=max_batches,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=max(0, num_workers),
            pin_memory=pin_memory,
        )
        return loader, sampler.valid_mask


__all__ = ["DataManager"]
