import json
import logging
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from colorlog import ColoredFormatter
from torch.utils.tensorboard import SummaryWriter

from core.config import LoggingConfig
from core.distributed import DistributedManager


class TrainLogger:
    def __init__(self, config: LoggingConfig, dist_mgr: DistributedManager) -> None:
        self.dist_mgr = dist_mgr
        self.log_dir = Path(config.log_dir)
        self.log_file = self.log_dir / config.log_file
        self.use_tensorboard = config.use_tensorboard
        self.log_interval = config.log_interval
        self.writer = None
        self.logger = None
        self._handlers = []
        os.makedirs(self.log_dir, exist_ok=True)

        if self.dist_mgr.is_master:
            self._setup_logging()
        if self.use_tensorboard and self.dist_mgr.is_master:
            self.writer = SummaryWriter(log_dir=self.log_dir)

    def _setup_logging(self) -> None:
        self.logger = logging.getLogger("experiment_logger")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()
        console_formatter = ColoredFormatter(
            fmt=(
                f"[%(cyan)s%(asctime)s%(reset)s] %(log_color)s[%(levelname)s] "
                f"[%(filename)s:%(lineno)d] [r{self.dist_mgr.rank}] - %(message)s%(reset)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
            log_colors={
                "DEBUG": "purple",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "red",
            },
        )

        file_formatter = logging.Formatter(
            fmt=(
                f"[%(asctime)s][%(levelname)s] [%(filename)s:%(lineno)d] "
                f"[r{self.dist_mgr.rank}] - %(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(console_formatter)
        console_handler.setLevel(logging.INFO)
        self.logger.addHandler(console_handler)

        file_handler = logging.FileHandler(self.log_file)
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(logging.INFO)
        self.logger.addHandler(file_handler)
        self._handlers = [console_handler, file_handler]

    def debug(self, message: str) -> None:
        if self.dist_mgr.is_master:
            self.logger.debug(message, stacklevel=2)

    def info(self, message: str) -> None:
        if self.dist_mgr.is_master:
            self.logger.info(message, stacklevel=2)

    def warning(self, message: str) -> None:
        if self.dist_mgr.is_master:
            self.logger.warning(message, stacklevel=2)

    def error(self, message: str) -> None:
        if self.dist_mgr.is_master:
            self.logger.error(message, stacklevel=2)

    def log_config(self, config: Any) -> None:
        if not self.dist_mgr.is_master:
            return
        payload = asdict(config) if is_dataclass(config) else config
        payload = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
        content = yaml.safe_dump(
            payload,
            sort_keys=False,
            allow_unicode=True,
        )
        path = self.log_dir / "config.yaml"
        path.write_text(content, encoding="utf-8")
        self.info(f"config:\n{content.rstrip()}")
        self.info(f"config was saved to {path}")

    def log_data_info(self, dataloader: Any) -> None:
        if not self.dist_mgr.is_master:
            return
        dataset = dataloader.dataset
        self.info(
            f"dataset type is {type(dataset).__name__}, "
            f"with {len(dataset):,} samples and {len(dataloader):,} batches"
        )

    def log_distributed_info(self) -> None:
        if not self.dist_mgr.is_master:
            return
        mgr = self.dist_mgr
        self.info(
            f"world size is {mgr.world_size}, "
            f"PP size is {mgr.pp_size}, "
            f"DP replicate size is {mgr.dp_replicate_size}, "
            f"DP shard size is {mgr.dp_shard_size}, "
            f"CP size is {mgr.cp_size}, "
            f"TP size is {mgr.tp_size}, "
            f"EP size is {mgr.ep_size}, "
            f"DP size is {mgr.dp_size}, "
            f"FSDP size is {mgr.dp_shard_size * mgr.cp_size}"
        )

    def log_parameter_info(self, model: torch.nn.Module) -> None:
        if not self.dist_mgr.is_master:
            return
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        ratio = 100.0 * trainable / total if total else 0.0
        self.info(
            f"model has {total:,} parameters, {trainable:,} are trainable ({ratio:.4f}%)"
        )

    def log_metrics(
        self,
        metrics: dict[str, Any],
        *,
        step: int,
    ) -> None:
        if not self.dist_mgr.is_master or step % self.log_interval != 0:
            return

        scalar_metrics = {}
        for name, value in metrics.items():
            if hasattr(value, "item"):
                value = value.item()
            scalar_metrics[name] = float(value)

        message_parts = []
        for name, value in scalar_metrics.items():
            if name == "step_time":
                message_parts.append(f"step time is {value:.3f}s")
            elif name == "peak_memory":
                message_parts.append(f"peak memory is {value:.2f}GiB")
            else:
                message_parts.append(f"{name.replace('_', ' ')} is {value:.6g}")
        self.info(f"step {step}: {', '.join(message_parts)}")
        if self.writer is not None:
            for name, value in scalar_metrics.items():
                self.writer.add_scalar(name, value, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

        if self.logger is not None:
            for handler in self._handlers:
                handler.flush()
                self.logger.removeHandler(handler)
                handler.close()
        self._handlers.clear()
