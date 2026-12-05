"""Unified TensorBoard and Weights & Biases logging helper."""

import argparse
from datetime import datetime
import os
from typing import Dict, Optional


class RunLogger:
    """Logs scalar metrics to both TensorBoard and Weights & Biases."""

    def __init__(
        self,
        run_name: str,
        cfg: dict,
        log_dir: str = "logs",
        use_tensorboard: bool = True,
        use_wandb: bool = True,
        wandb_project: str = "flappy-decision-rl",
        wandb_mode: str = "online",
    ):
        self.tb_writer = None
        self.wandb_run = None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_name = f"{run_name}_{timestamp}"

        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = os.path.join(log_dir, full_name)
            os.makedirs(tb_dir, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=tb_dir)
            print(f"TensorBoard logging to {tb_dir}")

        effective_mode = os.environ.get("WANDB_MODE", wandb_mode)
        if use_wandb and effective_mode != "disabled":
            os.environ.setdefault("WANDB_DIR", os.path.abspath(log_dir))
            os.environ.setdefault("WANDB_CACHE_DIR", os.path.abspath(os.path.join(log_dir, ".wandb_cache")))
            os.environ.setdefault("WANDB_CONFIG_DIR", os.path.abspath(os.path.join(log_dir, ".wandb_config")))
            os.environ.setdefault("WANDB_DATA_DIR", os.path.abspath(os.path.join(log_dir, ".wandb_data")))
            import wandb

            try:
                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=full_name,
                    config=cfg,
                    mode=effective_mode,
                    dir=log_dir,
                )
            except Exception as exc:
                print(
                    f"W&B init failed in '{effective_mode}' mode ({exc}); "
                    "falling back to 'offline' mode."
                )
                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=full_name,
                    config=cfg,
                    mode="offline",
                    dir=log_dir,
                )

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Log a dictionary of scalar metrics at the given step."""
        if self.tb_writer is not None:
            for key, value in metrics.items():
                self.tb_writer.add_scalar(key, value, step)
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=step)

    def close(self) -> None:
        """Flush and close active logging backends."""
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()


def add_logging_args(parser: argparse.ArgumentParser) -> None:
    """Register shared TensorBoard/W&B CLI flags on an ArgumentParser."""
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Override W&B mode from config.yaml",
    )


def create_logger(run_name: str, cfg: dict, args: argparse.Namespace) -> RunLogger:
    """Construct a RunLogger from config.yaml and CLI overrides."""
    return RunLogger(
        run_name=run_name,
        cfg=cfg,
        log_dir=cfg.get("log_dir", "logs"),
        use_tensorboard=cfg.get("use_tensorboard", True) and not args.no_tb,
        use_wandb=cfg.get("use_wandb", True) and not args.no_wandb,
        wandb_project=cfg.get("wandb_project", "flappy-decision-rl"),
        wandb_mode=args.wandb_mode or cfg.get("wandb_mode", "online"),
    )
