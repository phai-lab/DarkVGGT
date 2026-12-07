# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os


# --- Environment Variable Setup for Performance and Debugging ---
# Helps with memory fragmentation in PyTorch's memory allocator.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# Specifies the threading layer for MKL, can prevent hangs in some environments.
os.environ["MKL_THREADING_LAYER"] = "GNU"
# Provides full Hydra stack traces on error for easier debugging.
os.environ["HYDRA_FULL_ERROR"] = "1"
# Enables asynchronous error handling for NCCL, which can prevent hangs.
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"


import contextlib
import fnmatch
import gc
import logging
import math
import time
from datetime import timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from iopath.common.file_io import g_pathmgr

from train_utils.checkpoint import DDPCheckpointSaver
from train_utils.distributed import get_machine_local_and_dist_rank
from train_utils.freeze import freeze_modules
from train_utils.general import *
from train_utils.logging import setup_logging
from train_utils.normalization import normalize_camera_extrinsics_and_points_batch
from train_utils.optimizer import construct_optimizers
from darkvggt.layers.lora import LoRALinear, lora_effective_delta_proxy_ratio, project_lora_effective_delta_proxy_
from darkvggt.models.darkvggt import DarkVGGT

LORA_RANK = 64
LORA_ALPHA = 128.0
TEACHER_IMG_SIZE = 518
# The thermal-only LoRA in the DINOv2 blocks is not part of the trust region
LORA_TRUST_REGION_EXCLUDE = ("patch_embed.blocks",)
MULTIMODAL_PARAMETER_NAMES = ("fusion_gates", "thermal_camera_token", "thermal_rope_offset")
# Parameter-name substrings saved to multimodal_weights_epoch{N}.pt
MULTIMODAL_CHECKPOINT_NAMES = (
    "thermal_camera_token",
    "thermal_rope_offset",
    "fusion_gates",
    "calibration_aligner",
    "camera_head",
    "depth_head",
    "lora_A",
    "lora_B",
)
def scene_name(seq_name: str) -> str:
    """Scene name of a sequence name, without the dataset prefix."""
    name = str(seq_name).rstrip("/").split("/")[-1]
    for prefix in ("vivid_", "sthereo_", "dark3r_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def thermal_dropout_probability(seq_names, scene_probabilities: Mapping[str, float], default: float) -> float:
    """
    Thermal-dropout probability of a batch.

    Each sequence takes the probability of the first scene pattern (fnmatch) in ``scene_probabilities`` that
    matches its scene, or ``default``. The batch takes the minimum, so thermal dropout only applies to batches
    whose clips all come from RGB-dominant scenes.
    """
    if isinstance(seq_names, str):
        seq_names = [seq_names]
    probabilities = []
    for seq_name in seq_names:
        name = scene_name(seq_name)
        probability = next(
            (value for pattern, value in scene_probabilities.items() if fnmatch.fnmatchcase(name, pattern)),
            default,
        )
        probabilities.append(max(0.0, min(1.0, probability)))
    return min(probabilities) if probabilities else 0.0


def cosine_ramp(step: int, start: int, end: int, initial: float, target: float) -> float:
    """Cosine interpolation from ``initial`` at step ``start`` to ``target`` at step ``end``."""
    if end <= start:
        return float(target)
    if step <= start:
        return float(initial)
    if step >= end:
        return float(target)
    progress = float(step - start) / float(end - start)
    ramp = 0.5 * (1.0 - math.cos(math.pi * progress))
    return float(initial + (target - initial) * ramp)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


class Trainer:
    """
    A generic trainer for DDP training. This should naturally support multi-node training.

    This class orchestrates the entire training and validation process, including:
    - Setting up the distributed environment (DDP).
    - Initializing the model, optimizers, loss functions, and data loaders.
    - Handling checkpointing for resuming training.
    - Executing the main training and validation loops.
    - Logging metrics and visualizations to TensorBoard.
    """

    EPSILON = 1e-8

    def __init__(
        self,
        *,
        data: Dict[str, Any],
        model: Dict[str, Any],
        logging: Dict[str, Any],
        checkpoint: Dict[str, Any],
        max_epochs: int,
        distillation: Dict[str, Any],
        device: str = "cuda",
        seed_value: int = 123,
        distributed: Dict[str, bool] = None,
        cuda: Dict[str, bool] = None,
        limit_train_batches: Optional[int] = None,
        optim: Optional[Dict[str, Any]] = None,
        loss: Optional[Dict[str, Any]] = None,
        env_variables: Optional[Dict[str, Any]] = None,
        accum_steps: int = 1,
        eval_at_epochs: Optional[List[int]] = None,
        evaluation: Optional[Dict[str, Any]] = None,
        fusion_schedule: Optional[Dict[str, Any]] = None,
        shared_rgb_thermal_normalization: bool = False,
        **kwargs,
    ):
        """
        Initializes the Trainer.

        Args:
            data: Hydra config for datasets and dataloaders.
            model: Hydra config for the model.
            logging: Hydra config for logging (TensorBoard, Weights & Biases, log frequencies).
            checkpoint: Hydra config for checkpointing.
            max_epochs: Total number of epochs to train.
            distillation: Config of thermal dropout, RGB-prior preservation against the frozen VGGT-1B (L_drop),
                the LoRA trust region and the modules to unfreeze.
            device: "cuda" or "cpu".
            seed_value: A random seed for reproducibility.
            distributed: Hydra config for DDP settings.
            cuda: Hydra config for CUDA-specific settings (e.g., cuDNN).
            limit_train_batches: Limit the number of training batches per epoch.
            optim: Hydra config for optimizers and schedulers.
            loss: Hydra config for the loss function.
            env_variables: Dictionary of environment variables to set.
            accum_steps: Number of steps to accumulate gradients before an optimizer step.
            eval_at_epochs: Epochs after which eval/evaluate.py runs on rank 0.
            evaluation: Benchmarks and data roots of that evaluation.
            fusion_schedule: GSTR warm-up: steps with a fixed open router value and a cosine ramp of the GSTR
                correction scale.
            shared_rgb_thermal_normalization: Normalize the thermal cameras, points and depths with the reference
                camera and scale of the RGB stream instead of their own.
        """
        self._setup_env_variables(env_variables)
        self._setup_timers()

        # Store Hydra configurations
        self.data_conf = data
        self.model_conf = model
        self.loss_conf = loss
        self.logging_conf = logging
        self.checkpoint_conf = checkpoint
        self.optim_conf = optim

        # Store hyperparameters
        self.accum_steps = accum_steps
        self.max_epochs = max_epochs
        self.limit_train_batches = limit_train_batches
        self.seed_value = seed_value

        # 'where' tracks training progress from 0.0 to 1.0 for schedulers
        self.where = 0.0

        self._setup_multimodal_options(fusion_schedule or {}, distillation, shared_rgb_thermal_normalization)
        self.eval_at_epochs = eval_at_epochs
        self.evaluation_conf = evaluation

        self._setup_device(device)
        self._setup_torch_dist_and_backend(cuda, distributed)

        # Setup logging directory and configure logger
        safe_makedirs(self.logging_conf.log_dir)
        setup_logging(
            __name__,
            output_dir=self.logging_conf.log_dir,
            rank=self.rank,
            log_level_primary=self.logging_conf.log_level_primary,
            log_level_secondary=self.logging_conf.log_level_secondary,
            all_ranks=self.logging_conf.all_ranks,
        )
        set_seeds(seed_value, self.max_epochs, self.distributed_rank)

        assert is_dist_avail_and_initialized(), "Torch distributed needs to be initialized before calling the trainer."

        # Instantiate components (model, loss, etc.)
        self._setup_components()
        self._setup_dataloaders()

        # Move model to the correct device
        self.model.to(self.device)
        self.time_elapsed_meter = DurationMeter("Time Elapsed", self.device, ":.4f")

        resume_ckpt_path = self.checkpoint_conf.resume_checkpoint_path
        if resume_ckpt_path is None:
            resume_ckpt_path = get_resume_checkpoint(self.checkpoint_conf.save_dir)
        training_resume_path = None
        if resume_ckpt_path is not None:
            if self._checkpoint_has_training_state(resume_ckpt_path):
                training_resume_path = resume_ckpt_path
            else:
                self._load_resuming_checkpoint(resume_ckpt_path)

        self.model.init_multimodal(lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA)
        self.model.to(self.device)
        self._unfreeze_multimodal_params()
        self._setup_base_teacher()

        # Construct optimizers (after moving model to device)
        self.optims = construct_optimizers(self.model, self.optim_conf)

        if training_resume_path is not None:
            self._load_resuming_checkpoint(training_resume_path, require_training_state=True)

        # Wrap the model with DDP
        self._setup_ddp_distributed_training(distributed, device)

        # Barrier to ensure all processes are synchronized before starting
        dist.barrier()

    def _setup_multimodal_options(self, fusion_schedule, distillation_conf, shared_rgb_thermal_normalization) -> None:
        """Reads the GSTR warm-up schedule and the thermal dropout, L_drop and LoRA trust-region options."""
        self.distillation_conf = distillation_conf
        self.shared_rgb_thermal_normalization = bool(shared_rgb_thermal_normalization)

        self.gstr_router_warmup_steps = int(fusion_schedule.get("gstr_router_warmup_steps", 0))
        self.gstr_router_warmup_value = float(fusion_schedule.get("gstr_router_warmup_value", 0.5))
        self.gstr_alpha_warmup = (
            int(fusion_schedule.get("gstr_alpha_warmup_start", 0)),
            int(fusion_schedule.get("gstr_alpha_warmup_end", 0)),
            float(fusion_schedule.get("gstr_alpha_warmup_init_scale", 1.0)),
            float(fusion_schedule.get("gstr_alpha_warmup_target_scale", 1.0)),
        )

        self.thermal_dropout_scene_probabilities = {
            str(pattern): float(probability)
            for pattern, probability in (distillation_conf.get("thermal_dropout_scene_probabilities") or {}).items()
        }
        self.thermal_dropout_scene_default = float(distillation_conf.get("thermal_dropout_scene_default", 0.0))

        self.base_distill_ckpt = distillation_conf.get("base_distill_ckpt", None)
        self.w_base_distill = float(distillation_conf.get("w_base_distill", 0.0))
        self.w_multimodal_day_distill = float(distillation_conf.get("w_multimodal_day_distill", 0.0))
        self.base_distill_depth_weight = float(distillation_conf.get("base_distill_depth_weight", 1.0))
        self.base_distill_pose_weight = float(distillation_conf.get("base_distill_pose_weight", 1.0))
        self.vggt_base_teacher = None

        self.weight_lora_trust_region = float(distillation_conf.get("weight_lora_trust_region", 0.0))
        self.lora_trust_region_budget = float(distillation_conf.get("lora_trust_region_budget", 0.06))
        self.lora_trust_region_warmup = (
            int(distillation_conf.get("lora_trust_region_warmup_start", 0)),
            int(distillation_conf.get("lora_trust_region_warmup_end", 0)),
        )
        self.lora_trust_region_huber_beta = float(distillation_conf.get("lora_trust_region_huber_beta", 0.1))
        self.lora_trust_region_project_after_step = bool(
            distillation_conf.get("lora_trust_region_project_after_step", False)
        )
        self.lora_trust_region_projection_budget = float(
            distillation_conf.get("lora_trust_region_projection_budget", self.lora_trust_region_budget)
        )
        self.homogeneous_sampler_global_epoch = bool(
            distillation_conf.get("homogeneous_sampler_global_epoch", False)
        )

    def _setup_timers(self):
        """Initializes timers for tracking total elapsed time."""
        self.start_time = time.time()
        self.ckpt_time_elapsed = 0

    def _setup_env_variables(self, env_variables_conf: Optional[Dict[str, Any]]) -> None:
        """Sets environment variables from the configuration."""
        if env_variables_conf:
            for variable_name, value in env_variables_conf.items():
                os.environ[variable_name] = value
        runtime_keys = ("CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "RANK", "WORLD_SIZE", "OMP_NUM_THREADS")
        logging.info(f"Environment: { {key: os.environ[key] for key in runtime_keys if key in os.environ} }")

    def _setup_torch_dist_and_backend(self, cuda_conf: Dict, distributed_conf: Dict) -> None:
        """Initializes the distributed process group and configures PyTorch backends."""
        if torch.cuda.is_available():
            # Configure CUDA backend settings for performance
            torch.backends.cudnn.deterministic = cuda_conf.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_conf.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = cuda_conf.allow_tf32
            torch.backends.cudnn.allow_tf32 = cuda_conf.allow_tf32

        # Initialize the DDP process group
        dist.init_process_group(
            backend=distributed_conf.backend,
            timeout=timedelta(minutes=distributed_conf.timeout_mins)
        )
        self.rank = dist.get_rank()

    @staticmethod
    def _checkpoint_has_training_state(ckpt_path: str) -> bool:
        """True if the checkpoint stores model, optimizer and progress (a training checkpoint, not bare weights)."""
        with g_pathmgr.open(ckpt_path, "rb") as f:
            checkpoint = torch.load(f, map_location="meta")
        return (
            isinstance(checkpoint, Mapping)
            and "model" in checkpoint
            and "optimizer" in checkpoint
            and any(key in checkpoint for key in ("prev_epoch", "epoch", "steps"))
        )

    def _load_resuming_checkpoint(self, ckpt_path: str, require_training_state: bool = False):
        """Loads a checkpoint from the given path to resume training."""
        logging.info(f"Resuming training from {ckpt_path} (rank {self.rank})")

        with g_pathmgr.open(ckpt_path, "rb") as f:
            checkpoint = torch.load(f, map_location="cpu")

        # Load model state
        model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        missing, unexpected = self.model.load_state_dict(
            model_state_dict, strict=self.checkpoint_conf.strict
        )
        if self.rank == 0:
            logging.info(f"Model state loaded. Missing keys: {missing or 'None'}. Unexpected keys: {unexpected or 'None'}.")
        if not require_training_state:
            return

        trainable = {name for name, param in self.model.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable or unexpected:
            raise RuntimeError(
                "Training checkpoint does not match the model: "
                f"missing trainable keys={missing_trainable or 'None'}, unexpected keys={sorted(unexpected) or 'None'}"
            )
        # Refresh the frozen-weight energy used by the LoRA trust region from the loaded weights
        for module in self.model.modules():
            if isinstance(module, LoRALinear):
                module._frozen_weight_energy.copy_(module.weight.detach().float().square().sum())

        # Load optimizer state if available and in training mode
        optimizer_states = checkpoint["optimizer"]
        if not isinstance(optimizer_states, (list, tuple)):
            optimizer_states = [optimizer_states]
        if len(optimizer_states) != len(self.optims):
            raise RuntimeError(f"Checkpoint has {len(optimizer_states)} optimizer states, trainer has {len(self.optims)}")
        logging.info(f"Loading optimizer state dict (rank {self.rank})")
        for optim, optimizer_state in zip(self.optims, optimizer_states):
            optim.optimizer.load_state_dict(optimizer_state)

        # Load training progress
        if "prev_epoch" in checkpoint:
            self.epoch = checkpoint["prev_epoch"] + 1
        elif "epoch" in checkpoint:
            self.epoch = checkpoint["epoch"] + 1
        self.steps = checkpoint["steps"] if "steps" in checkpoint else {"train": 0, "val": 0}
        self.ckpt_time_elapsed = checkpoint.get("time_elapsed", 0)

        # Load AMP scaler state if available
        if self.optim_conf.amp.enabled and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

    def _setup_device(self, device: str):
        """Sets up the device for training (CPU or CUDA)."""
        self.local_rank, self.distributed_rank = get_machine_local_and_dist_rank()
        if device == "cuda":
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.local_rank)
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device: {device}")

    def _setup_components(self):
        """Initializes all core training components using Hydra configs."""
        logging.info("Setting up components: Model, Loss, Logger, etc.")
        self.epoch = 0
        self.steps = {'train': 0, 'val': 0}

        # Instantiate components from configs
        self.tb_writer = instantiate(self.logging_conf.tensorboard_writer, _recursive_=False)
        wandb_conf = self.logging_conf.get("wandb_writer")
        self.wandb_writer = None
        if wandb_conf is not None:
            from train_utils.wandb_writer import WandbLogger
            self.wandb_writer = WandbLogger(**{k: v for k, v in wandb_conf.items() if k != "_target_"})
        self.model = instantiate(self.model_conf, _recursive_=False)
        self.loss = instantiate(self.loss_conf, _recursive_=False)
        self.gradient_clipper = instantiate(self.optim_conf.gradient_clip)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.optim_conf.amp.enabled)

        # Freeze specified model parameters if any
        if getattr(self.optim_conf, "frozen_module_names", None):
            logging.info(
                f"[Start] Freezing modules: {self.optim_conf.frozen_module_names} on rank {self.distributed_rank}"
            )
            self.model = freeze_modules(
                self.model,
                patterns=self.optim_conf.frozen_module_names,
            )
            logging.info(
                f"[Done] Freezing modules: {self.optim_conf.frozen_module_names} on rank {self.distributed_rank}"
            )

        # Log model summary on rank 0
        if self.rank == 0:
            model_summary_path = os.path.join(self.logging_conf.log_dir, "model.txt")
            model_summary(self.model, log_file=model_summary_path)
            logging.info(f"Model summary saved to {model_summary_path}")

        logging.info("Successfully initialized training components.")

    def _unfreeze_multimodal_params(self):
        """
        Make the RGB-T modules trainable on top of the frozen VGGT.

        Unfreezes the fusion gates (CTFF and GSTR), the thermal camera token and RoPE offset, the calibration
        aligner (calibration-aware fusion) and the modules in ``distillation.unfreeze_modules`` (LoRA adapters,
        GSTR heads), then re-freezes the parameters the fusion gates keep fixed (the thermal projection head of
        L_distill, unused router heads and GSTR parameters of blocks without GSTR).
        """
        aggregator = self.model.aggregator
        targets = list(MULTIMODAL_PARAMETER_NAMES)
        if aggregator.enable_calibration_aware_fusion:
            targets.append("calibration_aligner")
        targets += list(self.distillation_conf.get("unfreeze_modules", []) or [])
        for name, param in self.model.named_parameters():
            if not name.endswith(".weight_g") and any(target in name for target in targets):
                param.requires_grad_(True)

        aggregator.enforce_frozen_thermal_teacher_heads()
        aggregator.enforce_router_parameter_contracts()
        aggregator.enforce_inactive_gstr_parameters()

        # Undo the train-mode lock of freeze_modules so that these modules follow model.train()
        modules = [aggregator]
        for attr_name in ("frame_blocks", "global_blocks", "fusion_gates"):
            modules.extend(getattr(aggregator, attr_name).modules())
        for module in modules:
            module.__dict__.pop("train", None)
            module.training = True

        num_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        num_total = sum(p.numel() for p in self.model.parameters())
        logging.info(f"Trainable parameters: {num_trainable:,} / {num_total:,}")

    def _setup_base_teacher(self):
        """Loads the frozen VGGT-1B reference of L_drop from ``base_distill_ckpt`` if a distillation weight is set."""
        if self.w_base_distill <= 0 and self.w_multimodal_day_distill <= 0:
            return
        if not self.base_distill_ckpt or not os.path.exists(self.base_distill_ckpt):
            logging.warning(f"Base distillation checkpoint not found ({self.base_distill_ckpt}); distillation is disabled.")
            return
        self.vggt_base_teacher = DarkVGGT(enable_camera=True, enable_depth=True, enable_point=False)
        state = torch.load(self.base_distill_ckpt, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = self.vggt_base_teacher.load_state_dict(state, strict=False)
        logging.info(f"Base teacher loaded: missing={len(missing)}, unexpected={len(unexpected)}")
        self.vggt_base_teacher.eval()
        for param in self.vggt_base_teacher.parameters():
            param.requires_grad = False
        self.vggt_base_teacher.to(self.device)

    def _setup_dataloaders(self):
        """Initializes train and validation datasets and dataloaders."""
        self.train_dataset = instantiate(self.data_conf.train, _recursive_=False)
        self.train_dataset.seed = self.seed_value

    def _setup_ddp_distributed_training(self, distributed_conf: Dict, device: str):
        """Wraps the model with DistributedDataParallel (DDP)."""
        assert isinstance(self.model, torch.nn.Module)

        ddp_options = dict(
            find_unused_parameters=distributed_conf.find_unused_parameters,
            gradient_as_bucket_view=distributed_conf.gradient_as_bucket_view,
            bucket_cap_mb=distributed_conf.bucket_cap_mb,
            broadcast_buffers=distributed_conf.broadcast_buffers,
        )

        self.model = nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank] if device == "cuda" else [],
            **ddp_options,
        )

    def save_checkpoint(self, epoch: int, checkpoint_names: Optional[List[str]] = None):
        """
        Saves a training checkpoint.

        Args:
            epoch: The current epoch number.
            checkpoint_names: A list of names for the checkpoint file (e.g., "checkpoint_latest").
                              If None, saves "checkpoint" and "checkpoint_{epoch}" on frequency.
        """
        checkpoint_folder = self.checkpoint_conf.save_dir
        safe_makedirs(checkpoint_folder)
        if checkpoint_names is None:
            checkpoint_names = ["checkpoint"]
            if (
                self.checkpoint_conf.save_freq > 0
                and int(epoch) % self.checkpoint_conf.save_freq == 0
                and (int(epoch) > 0 or self.checkpoint_conf.save_freq == 1)
            ):
                checkpoint_names.append(f"checkpoint_{int(epoch)}")

        checkpoint_content = {
            "prev_epoch": epoch,
            "steps": self.steps,
            "time_elapsed": self.time_elapsed_meter.val,
            "optimizer": [optim.optimizer.state_dict() for optim in self.optims],
        }

        if len(self.optims) == 1:
            checkpoint_content["optimizer"] = checkpoint_content["optimizer"][0]
        if self.optim_conf.amp.enabled:
            checkpoint_content["scaler"] = self.scaler.state_dict()

        # Save the checkpoint for DDP only
        saver = DDPCheckpointSaver(
            checkpoint_folder,
            checkpoint_names=checkpoint_names,
            rank=self.distributed_rank,
            epoch=epoch,
        )

        model = unwrap_model(self.model)

        saver.save_checkpoint(
            model=model,
            ema_models = None,
            skip_saving_parameters=[],
            **checkpoint_content,
        )

        # Rank 0 also stores the RGB-T parameters (fusion, LoRA, heads) on their own
        if self.distributed_rank == 0:
            multimodal_state = {
                name: param.detach().cpu()
                for name, param in model.named_parameters()
                if any(target in name for target in MULTIMODAL_CHECKPOINT_NAMES)
            }
            multimodal_path = os.path.join(checkpoint_folder, f"multimodal_weights_epoch{int(epoch)}.pt")
            torch.save(multimodal_state, multimodal_path)
            logging.info(f"Saved multimodal weights to {multimodal_path}")

    def _get_scalar_log_keys(self, phase: str) -> List[str]:
        """Retrieves keys for scalar values to be logged for a given phase."""
        if self.logging_conf.scalar_keys_to_log:
            return self.logging_conf.scalar_keys_to_log[phase].keys_to_log
        return []

    def run(self):
        """Main entry point to start the training or validation process."""
        self.run_train()

    def run_train(self):
        """Runs the main training loop over all epochs."""
        while self.epoch < self.max_epochs:
            set_seeds(self.seed_value + self.epoch * 100, self.max_epochs, self.distributed_rank)

            sampler_epoch = self.epoch if self.homogeneous_sampler_global_epoch else self.epoch + self.distributed_rank
            dataloader = self.train_dataset.get_loader(epoch=int(sampler_epoch))
            self.train_epoch(dataloader)

            # Save checkpoint after each training epoch
            self.save_checkpoint(self.epoch)

            if self.eval_at_epochs is not None and self.epoch in self.eval_at_epochs:
                dist.barrier()
                self._run_external_eval(self.epoch)
                dist.barrier()

            # Clean up memory
            del dataloader
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            self.epoch += 1

        self.epoch -= 1

    def _run_external_eval(self, epoch: int):
        """
        Runs eval/evaluate.py with the current model on rank 0 and logs the per-dataset means.

        Raises if a ViViD evaluation scene is also a training scene.
        """
        if self.distributed_rank != 0 or not self.evaluation_conf:
            return
        from eval.datasets import VIVID_SCENES
        from eval.evaluate import evaluate

        train_scenes = set()
        for dataset_conf in self.data_conf.train.dataset.dataset_configs:
            for scene_dir in dataset_conf.get("VIVID_DIRS", None) or []:
                train_scenes.add(os.path.basename(os.path.normpath(str(scene_dir))))
        overlap = sorted(train_scenes & set(VIVID_SCENES))
        if overlap:
            raise RuntimeError(f"ViViD evaluation scenes are also training scenes: {overlap}")

        logging.info(f"Running evaluation at epoch {epoch}")
        summary = evaluate(
            self.model,
            benchmarks=list(self.evaluation_conf.benchmarks),
            roots=dict(self.evaluation_conf.roots),
            output_dir=os.path.join(self.logging_conf.log_dir, "eval"),
            tag=f"epoch_{epoch}",
        )
        for dataset, values in summary["datasets"].items():
            for metric, value in values.items():
                if isinstance(value, (int, float)):
                    self._log_scalar(f"Eval/{dataset}/{metric}", value, epoch)

    def train_epoch(self, train_loader):
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        data_times = []
        phase = 'train'

        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {
            name: AverageMeter(name, self.device, ":.4f") for name in loss_names
        }

        for config in self.gradient_clipper.configs:
            param_names = config["group_name"]
            loss_meters[f"Grad/{param_names}"] = AverageMeter(f"Grad/{param_names}", self.device, ":.4f")


        progress = ProgressMeter(
            num_batches=len(train_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        self.model.train()
        end = time.time()

        iters_per_epoch = len(train_loader)
        limit_train_batches = (
            iters_per_epoch
            if self.limit_train_batches is None
            else min(iters_per_epoch, int(self.limit_train_batches))
        )

        if self.gradient_clipper is not None:
            # setup gradient clipping at the beginning of training
            self.gradient_clipper.setup_clipping(self.model)

        for data_iter, batch in enumerate(train_loader):
            if data_iter >= limit_train_batches:
                break

            # measure data loading time
            data_time.update(time.time() - end)
            data_times.append(data_time.val)


            with torch.cuda.amp.autocast(enabled=False):
                batch = self._process_batch(batch)

            batch = copy_data_to_device(batch, self.device, non_blocking=True)

            accum_steps = self.accum_steps

            if accum_steps==1:
                chunked_batches = [batch]
            else:
                chunked_batches = chunk_batch_for_accum_steps(batch, accum_steps)

            update_ok = self._run_steps_on_batch_chunks(
                chunked_batches, phase, loss_meters
            )

            if update_ok:
                # compute gradient and do SGD step
                exact_epoch = self.epoch + float(data_iter + 1) / limit_train_batches
                self.where = float(exact_epoch) / self.max_epochs

                assert self.where <= 1 + self.EPSILON
                if self.where < 1.0:
                    for optim in self.optims:
                        optim.step_schedulers(self.where)
                else:
                    logging.warning(
                        f"Skipping scheduler update since the training is at the end, i.e, {self.where} of [0,1]."
                    )

                # Log schedulers
                if self.steps[phase] % self.logging_conf.log_freq == 0:
                    for i, optim in enumerate(self.optims):
                        for j, param_group in enumerate(optim.optimizer.param_groups):
                            for option in optim.schedulers[j]:
                                optim_prefix = (
                                    f"{i}_"
                                    if len(self.optims) > 1
                                    else (
                                        "" + f"{j}_"
                                        if len(optim.optimizer.param_groups) > 1
                                        else ""
                                    )
                                )
                                self._log_scalar(
                                    os.path.join("Optim", f"{optim_prefix}", option),
                                    param_group[option],
                                    self.steps[phase],
                                )
                    self._log_scalar(
                        os.path.join("Optim", "where"),
                        self.where,
                        self.steps[phase],
                    )

                # Clipping gradients and detecting diverging gradients
                if self.gradient_clipper is not None:
                    for optim in self.optims:
                        self.scaler.unscale_(optim.optimizer)

                    grad_norm_dict = self.gradient_clipper(model=self.model)

                    for key, grad_norm in grad_norm_dict.items():
                        loss_meters[f"Grad/{key}"].update(grad_norm)

                    # Skip the update on every rank if any rank has a non-finite gradient norm
                    gradients_finite = torch.tensor(
                        int(self.gradient_clipper.last_gradients_finite), device=self.device, dtype=torch.int32
                    )
                    dist.all_reduce(gradients_finite, op=dist.ReduceOp.MIN)
                    update_ok = bool(gradients_finite.item())
                    if not update_ok:
                        logging.error("Non-finite gradient norm; skipping this optimizer update on every rank")
                        for optim in self.optims:
                            optim.zero_grad(set_to_none=True)
                        self.scaler.update()

            if update_ok:
                # Optimizer step
                for optim in self.optims:
                    self.scaler.step(optim.optimizer)
                if self.lora_trust_region_project_after_step:
                    # Rescale the LoRA updates back into the trust region
                    project_lora_effective_delta_proxy_(
                        self.model,
                        max_ratio=self.lora_trust_region_projection_budget,
                        exclude_name_substrings=LORA_TRUST_REGION_EXCLUDE,
                    )
                self.scaler.update()

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            self.time_elapsed_meter.update(
                time.time() - self.start_time + self.ckpt_time_elapsed
            )
            mem.update(torch.cuda.max_memory_allocated() // 1e9)

            if update_ok and data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)

        return True

    def _run_steps_on_batch_chunks(
        self,
        chunked_batches: List[Any],
        phase: str,
        loss_meters: Dict[str, AverageMeter],
    ):
        """
        Run the forward / backward as many times as there are chunks in the batch,
        accumulating the gradients on each backward
        """

        for optim in self.optims:
            optim.zero_grad(set_to_none=True)

        accum_steps = len(chunked_batches)

        amp_type = self.optim_conf.amp.amp_dtype
        assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
        if amp_type == "bfloat16":
            amp_type = torch.bfloat16
        else:
            amp_type = torch.float16

        for i, chunked_batch in enumerate(chunked_batches):
            ddp_context = (
                self.model.no_sync()
                if i < accum_steps - 1
                else contextlib.nullcontext()
            )

            with ddp_context:
                with torch.cuda.amp.autocast(
                    enabled=self.optim_conf.amp.enabled,
                    dtype=amp_type,
                ):
                    loss_dict = self._step(
                        chunked_batch, self.model, phase, loss_meters
                    )


                loss = loss_dict["objective"]
                loss_key = f"Loss/{phase}_loss_objective"
                batch_size = chunked_batch["images"].shape[0]

                # Skip the batch on every rank if any rank has a non-finite loss
                loss_finite = torch.isfinite(loss.detach().float()).all().to(dtype=torch.int32)
                dist.all_reduce(loss_finite, op=dist.ReduceOp.MIN)
                if not bool(loss_finite.item()):
                    logging.error(f"Loss is {loss.item()}; skipping this batch on every rank")
                    for optim in self.optims:
                        optim.zero_grad(set_to_none=True)
                    return False

                loss /= accum_steps
                self.scaler.scale(loss).backward()
                loss_meters[loss_key].update(loss.item(), batch_size)

        return True

    def _process_batch(self, batch: Mapping):
        """
        Normalizes the RGB and thermal cameras, points and depths of a batch.

        The RGB stream is expressed in its first camera and scaled to unit mean point distance. The thermal stream
        uses its own first camera and scale, or the RGB ones with ``shared_rgb_thermal_normalization``. The metric
        RGB depth is kept as ``calibration_metric_depths`` for calibration_reprojection_loss.
        """
        batch["calibration_metric_depths"] = batch["depths"]
        rgb_reference_extrinsics = batch["extrinsics"]

        # Normalize camera extrinsics and points. The function returns new tensors.
        normalized_extrinsics, normalized_cam_points, normalized_world_points, normalized_depths, rgb_scale = \
            normalize_camera_extrinsics_and_points_batch(
                extrinsics=batch["extrinsics"],
                cam_points=batch["cam_points"],
                world_points=batch["world_points"],
                depths=batch["depths"],
                point_masks=batch["point_masks"],
                return_scale=True,
            )

        # Replace the original values in the batch with the normalized ones.
        batch["extrinsics"] = normalized_extrinsics
        batch["cam_points"] = normalized_cam_points
        batch["world_points"] = normalized_world_points
        batch["depths"] = normalized_depths
        batch["shared_rgb_thermal_normalization"] = torch.full(
            (normalized_extrinsics.shape[0],),
            float(self.shared_rgb_thermal_normalization),
            dtype=rgb_scale.dtype,
        )

        shared = self.shared_rgb_thermal_normalization
        (
            batch["thermal_extrinsics"],
            batch["thermal_cam_points"],
            batch["thermal_world_points"],
            batch["thermal_depths"],
        ) = normalize_camera_extrinsics_and_points_batch(
            extrinsics=batch["thermal_extrinsics"],
            cam_points=batch["thermal_cam_points"],
            world_points=batch["thermal_world_points"],
            depths=batch["thermal_depths"],
            point_masks=batch["thermal_point_masks"],
            reference_extrinsics=rgb_reference_extrinsics if shared else None,
            normalization_scale=rgb_scale if shared else None,
        )

        return batch

    def _step(self, batch, model: nn.Module, phase: str, loss_meters: dict):
        """
        Performs a single forward pass, computes loss, and logs results.

        Returns:
            A dictionary containing the computed losses.
        """
        runtime_model = unwrap_model(model)
        step = int(self.steps[phase])
        training = phase == "train"

        # Warm-up of the GSTR correction scale
        alpha_start, alpha_end, alpha_init, alpha_target = self.gstr_alpha_warmup
        runtime_model.set_gstr_alpha_runtime_scale(
            cosine_ramp(step, alpha_start, alpha_end, alpha_init, alpha_target) if training else alpha_target
        )

        drop_thermal, day_batch = self._sample_thermal_dropout(batch, training)

        forward_kwargs = {"images": batch["images"]}
        if not drop_thermal:
            forward_kwargs.update(
                thermal_images=batch["thermal_images"],
                rgb_intrinsics=batch["intrinsics"],
                thermal_intrinsics=batch["thermal_intrinsics"],
                thermal_to_rgb=batch["Tr_T2RGB"],
            )
            if self.gstr_router_warmup_steps > 0:
                forward_kwargs["gstr_router_force_open"] = training and step < self.gstr_router_warmup_steps
                forward_kwargs["gstr_router_open_value"] = self.gstr_router_warmup_value

        # Forward pass
        y_hat = model(**forward_kwargs)

        batch["global_step"] = step
        batch["gstr_day_batch"] = day_batch

        # Loss computation
        loss_dict = self.loss(y_hat, batch)

        # L_drop on thermal-dropout steps; on RGB-dominant batches that keep the thermal input, the same loss
        # applies to the RGB-T forward with weight w_multimodal_day_distill
        multimodal_day_distill = training and day_batch and not drop_thermal and self.w_multimodal_day_distill > 0
        distill_weight = self.w_base_distill if drop_thermal else self.w_multimodal_day_distill if multimodal_day_distill else 0.0
        if distill_weight > 0 and self.vggt_base_teacher is not None:
            self._add_base_distillation(loss_dict, y_hat, batch["images"], distill_weight)
        if training and self.weight_lora_trust_region > 0.0:
            self._add_lora_trust_region(loss_dict, runtime_model, step)
        loss_dict["dropout_active"] = float(drop_thermal)
        loss_dict["base_distill_multimodal_day_active"] = float(multimodal_day_distill)

        # Combine all data for logging
        log_data = {**y_hat, **batch, **loss_dict}

        self._update_and_log_scalars(log_data, phase, self.steps[phase], loss_meters)

        self.steps[phase] += 1
        return loss_dict

    def _sample_thermal_dropout(self, batch: Mapping, training: bool):
        """
        Draws thermal dropout for the batch, identically on every rank.

        Returns:
            Tuple (drop_thermal, rgb_dominant): rgb_dominant is True when the dropout probability of the batch is
            positive on every rank.
        """
        if not training:
            return False, False
        probability = torch.tensor(
            thermal_dropout_probability(
                batch["seq_name"], self.thermal_dropout_scene_probabilities, self.thermal_dropout_scene_default
            ),
            device=self.device,
        )
        dist.all_reduce(probability, op=dist.ReduceOp.MIN)
        probability = float(probability.item())
        if probability <= 0.0:
            return False, False
        draw = torch.zeros((), device=self.device, dtype=torch.float32)
        if dist.get_rank() == 0:
            draw = (torch.rand((), device=self.device) < probability).float()
        dist.broadcast(draw, src=0)
        return bool(draw.item()), True

    def _add_base_distillation(self, loss_dict: dict, y_hat: dict, images: torch.Tensor, weight: float) -> None:
        """
        Adds weight * L_drop, the RGB-prior preservation against the frozen VGGT-1B, to the objective.

        L_drop = base_distill_depth_weight * MSE(D_rgb, D0_rgb) + base_distill_pose_weight * MSE(P_rgb, P0_rgb),
        where D0_rgb and P0_rgb are the depth and pose encoding of the frozen reference on the same RGB frames,
        run at 518x518 with its depth resized to the student resolution.

        Args:
            loss_dict: Losses of the current step, updated in place.
            y_hat: Student predictions with ``depth`` [B, S, H, W, 1] and ``pose_enc`` [B, S, 9].
            images: RGB input [B, S, 3, H, W].
            weight: lambda_drop (``w_base_distill``) on thermal-dropout steps, else ``w_multimodal_day_distill``.
        """
        if tuple(images.shape[-2:]) != (TEACHER_IMG_SIZE, TEACHER_IMG_SIZE):
            batch_size, num_frames, channels = images.shape[:3]
            images = F.interpolate(
                images.flatten(0, 1),
                size=(TEACHER_IMG_SIZE, TEACHER_IMG_SIZE),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).reshape(batch_size, num_frames, channels, TEACHER_IMG_SIZE, TEACHER_IMG_SIZE)
        with torch.no_grad():
            teacher = self.vggt_base_teacher(images=images)

        terms = []
        if "depth" in y_hat and "depth" in teacher:
            teacher_depth = teacher["depth"].detach().float()
            student_depth = y_hat["depth"].float()
            if teacher_depth.shape != student_depth.shape:
                target_hw = student_depth.shape[-3:-1]
                source_shape = teacher_depth.shape
                teacher_depth = F.interpolate(
                    teacher_depth.permute(0, 1, 4, 2, 3).flatten(0, 1),
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                ).reshape(source_shape[0], source_shape[1], 1, *target_hw).permute(0, 1, 3, 4, 2)
            depth_distill = F.mse_loss(student_depth, teacher_depth)
            terms.append(self.base_distill_depth_weight * depth_distill)
            loss_dict["loss_base_distill_depth"] = depth_distill.detach()
        if "pose_enc" in y_hat and "pose_enc" in teacher:
            pose_distill = F.mse_loss(y_hat["pose_enc"].float(), teacher["pose_enc"].detach().float())
            terms.append(self.base_distill_pose_weight * pose_distill)
            loss_dict["loss_base_distill_pose"] = pose_distill.detach()
        if terms:
            distill_loss = sum(terms)
            loss_dict["loss_base_distill"] = distill_loss.detach()
            loss_dict["objective"] = loss_dict["objective"] + weight * distill_loss

    def _add_lora_trust_region(self, loss_dict: dict, runtime_model: nn.Module, step: int) -> None:
        """
        Adds the LoRA trust-region penalty to the objective.

        The proxy ratio sqrt(sum s^2 ||A||^2 ||B||^2 / sum ||W||^2) over the LoRA adapters of the AA blocks bounds
        ||dW||_F / ||W||_F. The penalty is a smooth L1 of its relative excess over ``lora_trust_region_budget``,
        with a cosine warm-up of its weight.
        """
        warmup_start, warmup_end = self.lora_trust_region_warmup
        weight = cosine_ramp(step, warmup_start, warmup_end, 0.0, self.weight_lora_trust_region)
        proxy = lora_effective_delta_proxy_ratio(runtime_model, exclude_name_substrings=LORA_TRUST_REGION_EXCLUDE)
        relative_excess = F.relu(proxy - self.lora_trust_region_budget) / self.lora_trust_region_budget
        trust_loss = F.smooth_l1_loss(
            relative_excess,
            torch.zeros_like(relative_excess),
            beta=self.lora_trust_region_huber_beta,
            reduction="mean",
        )
        loss_dict["objective"] = loss_dict["objective"] + weight * trust_loss
        loss_dict["loss_lora_trust_region"] = trust_loss.detach()
        loss_dict["loss_lora_trust_region_weighted"] = (weight * trust_loss).detach()
        loss_dict["lora_effective_delta_proxy_ratio"] = proxy.detach()

    def _update_and_log_scalars(self, data: Mapping, phase: str, step: int, loss_meters: dict):
        """Updates average meters and logs scalar values to TensorBoard."""
        keys_to_log = self._get_scalar_log_keys(phase)
        batch_size = data['extrinsics'].shape[0]

        for key in keys_to_log:
            if key in data:
                value = data[key]
                if torch.is_tensor(value):
                    if value.numel() != 1:
                        continue
                    value = value.item()
                loss_meters[f"Loss/{phase}_{key}"].update(value, batch_size)
                if step % self.logging_conf.log_freq == 0 and self.rank == 0:
                    self._log_scalar(f"Values/{phase}/{key}", value, step)

    def _log_scalar(self, name: str, value, step: int):
        self.tb_writer.log(name, value, step)
        if self.wandb_writer is not None:
            self.wandb_writer.log(name, value, step)




def chunk_batch_for_accum_steps(batch: Mapping, accum_steps: int) -> List[Mapping]:
    """Splits a batch into smaller chunks for gradient accumulation."""
    if accum_steps == 1:
        return [batch]
    batch_size = next((value.shape[0] for value in batch.values() if isinstance(value, torch.Tensor)), None)
    if batch_size is not None:
        accum_steps = max(1, min(accum_steps, batch_size))
    return [get_chunk_from_data(batch, i, accum_steps) for i in range(accum_steps)]

def is_sequence_of_primitives(data: Any) -> bool:
    """Checks if data is a sequence of primitive types (str, int, float, bool)."""
    return (
        isinstance(data, Sequence)
        and not isinstance(data, str)
        and len(data) > 0
        and isinstance(data[0], (str, int, float, bool))
    )

def get_chunk_from_data(data: Any, chunk_id: int, num_chunks: int) -> Any:
    """
    Recursively splits tensors and sequences within a data structure into chunks.

    Args:
        data: The data structure to split (e.g., a dictionary of tensors).
        chunk_id: The index of the chunk to retrieve.
        num_chunks: The total number of chunks to split the data into.

    Returns:
        A chunk of the original data structure.
    """
    if isinstance(data, torch.Tensor) or is_sequence_of_primitives(data):
        # either a tensor or a list of primitive objects
        # assert len(data) % num_chunks == 0
        start = (len(data) // num_chunks) * chunk_id
        end = (len(data) // num_chunks) * (chunk_id + 1)
        return data[start:end]
    elif isinstance(data, Mapping):
        return {
            key: get_chunk_from_data(value, chunk_id, num_chunks)
            for key, value in data.items()
        }
    elif isinstance(data, str):
        # NOTE: this is a hack to support string keys in the batch
        return data
    elif isinstance(data, Sequence):
        return [get_chunk_from_data(value, chunk_id, num_chunks) for value in data]
    else:
        return data
