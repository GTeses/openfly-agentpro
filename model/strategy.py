"""
base_strategy.py

Abstract class definition of a (distributed) training strategy, with full annotations of class methods, utility
functions, and initialization logic.

Training Strategies (DDP, FSDP-Grad, FSDP-Full) tend to have a lot of repeated components; this class does a lot of
heavy lifting.
"""
import math
import os
from collections import OrderedDict
from functools import partial
from abc import ABC
from pathlib import Path
import json
from functools import partial
from typing import Callable, Optional
from torch.optim import AdamW
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset
from tqdm import tqdm
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.optimization import get_constant_schedule, get_cosine_schedule_with_warmup

from model.prismatic import PrismaticVLM
from model.overwatch import initialize_overwatch
from model.metrics import Metrics, VLAMetrics
from datasets.data_utils import SplitModalitySampler
from datasets.data_utils import PaddedCollatorForActionPrediction, PaddedCollatorForLanguageModeling
from model.action_tokenizer import ActionTokenizer

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)

# === Abstract Base Class for an arbitrary Training Strategy ===
class TrainingStrategy(ABC):
    DEFAULT_EVENT_CLASS_COUNTS = (69474, 18538)
    DEFAULT_PHASE_CLASS_COUNTS = (2025, 8266, 2025)

    def __init__(
        self,
        vlm: PrismaticVLM,
        device_id: int,
        stage: str,
        epochs: int,
        max_steps: Optional[int],
        global_batch_size: int,
        per_device_batch_size: int,
        learning_rate: float,
        weight_decay: float,
        max_grad_norm: float,
        lr_scheduler_type: str,
        warmup_ratio: float,
        enable_gradient_checkpointing: bool = True,
        enable_mixed_precision_training: bool = True,
        reduce_in_full_precision: bool = False,
        mixed_precision_dtype: torch.dtype = torch.bfloat16,
        worker_init_fn: Optional[Callable[[int], None]] = None,
        sharding_strategy: str = "shard-grad-op",
        state_dict_type: StateDictType = StateDictType.FULL_STATE_DICT,
        **_: str,
    ) -> None:
        self.vlm, self.device_id, self.stage = vlm, device_id, stage

        # Get relevant VLM instance parameters before they get (potentially) wrapped
        self.all_module_keys, self.trainable_module_keys = self.vlm.all_module_keys, self.vlm.trainable_module_keys
        self.llm_transformer_layer_cls = self.vlm.llm_backbone.transformer_layer_cls

        # Optimization Parameters
        self.epochs, self.max_steps = epochs, max_steps
        self.global_batch_size, self.per_device_batch_size = global_batch_size, per_device_batch_size

        self.learning_rate, self.weight_decay, self.max_grad_norm = learning_rate, weight_decay, max_grad_norm
        self.lr_scheduler_type, self.warmup_ratio = lr_scheduler_type, warmup_ratio

        # Generic Strategy Parameters
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        self.enable_mixed_precision_training = enable_mixed_precision_training
        self.reduce_in_full_precision = reduce_in_full_precision
        self.mixed_precision_dtype = mixed_precision_dtype
        self.event_class_weights = None
        if getattr(self.vlm, "num_event_classes", None) == len(self.DEFAULT_EVENT_CLASS_COUNTS):
            class_counts = torch.tensor(self.DEFAULT_EVENT_CLASS_COUNTS, dtype=torch.float32)
            class_weights = class_counts.rsqrt()
            self.event_class_weights = class_weights / class_weights.mean()

        self.intent_class_weights = None
        if getattr(self.vlm, "num_intent_classes", None) == len(self.DEFAULT_PHASE_CLASS_COUNTS):
            class_counts = torch.tensor(self.DEFAULT_PHASE_CLASS_COUNTS, dtype=torch.float32)
            class_weights = class_counts.rsqrt()
            self.intent_class_weights = class_weights / class_weights.mean()

        # DataLoader Parameters
        self.worker_init_fn = worker_init_fn

        # Optimizers & Scheduler (initialized in `run_setup`)
        self.optimizer, self.lr_scheduler = None, None

        # Lightweight Validation
        assert (
            self.global_batch_size % self.per_device_batch_size == 0
        ), "Per-device batch size must evenly divide global batch size!"
        self.grad_accumulation_steps = self.global_batch_size // self.per_device_batch_size // overwatch.world_size()

        # FSDP-Specific Parameters
        if sharding_strategy == "shard-grad-op":
            self.fsdp_sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        elif sharding_strategy == "full-shard":
            self.fsdp_sharding_strategy = ShardingStrategy.HYBRID_SHARD
        else:
            raise ValueError(f"FSDP Sharding Strategy {sharding_strategy} is not supported!")

        assert state_dict_type == StateDictType.FULL_STATE_DICT, "Sharded state saving is not yet implemented!"
        self.fsdp_state_dict_type = state_dict_type
        self.fsdp_save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

    @staticmethod
    def _training_state_dir(run_dir: Path) -> Path:
        return run_dir / "training_state"

    def _move_optimizer_state_to_device(self) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)

    def save_training_state(self, run_dir: Path, global_step: int, epoch: int) -> None:
        if self.optimizer is None or self.lr_scheduler is None:
            return

        state_dir = self._training_state_dir(run_dir)
        state_dir.mkdir(parents=True, exist_ok=True)

        rank = overwatch.rank()
        state_path = state_dir / f"rank-{rank:02d}.pt"
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.lr_scheduler.state_dict(),
                "global_step": global_step,
                "epoch": epoch,
                "rank": rank,
                "world_size": overwatch.world_size(),
            },
            state_path,
        )

        if overwatch.is_rank_zero():
            trainer_state = {
                "global_step": global_step,
                "epoch": epoch,
                "world_size": overwatch.world_size(),
                "lr_scheduler_type": self.lr_scheduler_type,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
            }
            with open(state_dir / "trainer_state.json", "w") as f:
                json.dump(trainer_state, f, indent=2)

    def load_training_state(self, resume_run_dir: Path) -> Optional[dict]:
        if self.optimizer is None or self.lr_scheduler is None:
            raise RuntimeError("Training state can only be restored after `run_setup()` initializes optimizer/scheduler.")

        state_dir = self._training_state_dir(resume_run_dir)
        state_path = state_dir / f"rank-{overwatch.rank():02d}.pt"
        if not state_path.exists():
            if overwatch.is_rank_zero():
                overwatch.info(f"No distributed training state found at {state_dir}; continuing with weight-only resume.")
            return None

        payload = torch.load(state_path, map_location="cpu")
        saved_world_size = payload.get("world_size")
        if saved_world_size is not None and saved_world_size != overwatch.world_size():
            raise ValueError(
                f"Resume training state world_size mismatch: saved={saved_world_size}, current={overwatch.world_size()}."
            )

        self.optimizer.load_state_dict(payload["optimizer"])
        self.lr_scheduler.load_state_dict(payload["scheduler"])
        self._move_optimizer_state_to_device()

        restored_step = payload.get("global_step")
        restored_epoch = payload.get("epoch")
        overwatch.info(
            f"Resumed optimizer/scheduler state from {state_path} "
            f"(global_step={restored_step}, epoch={restored_epoch})."
        )
        return {"global_step": restored_step, "epoch": restored_epoch}

    @staticmethod
    def _unwrap_vlm(vlm):
        """Peel common wrappers (e.g. PEFT/FSDP) until the base OpenFly module is reached."""
        current = vlm
        visited = set()
        while True:
            obj_id = id(current)
            if obj_id in visited:
                return current
            visited.add(obj_id)

            if hasattr(current, "intent_head"):
                return current
            if hasattr(current, "module"):
                current = current.module
                continue
            if hasattr(current, "base_model"):
                current = current.base_model
                continue
            if hasattr(current, "model"):
                current = current.model
                continue
            return current

    @staticmethod
    def _grad_norm_for_named_params(module, predicate) -> float:
        grad_sq = 0.0
        for name, param in module.named_parameters():
            if not predicate(name, param):
                continue
            if param.grad is None:
                continue
            grad = param.grad.detach().float()
            grad_sq += float((grad * grad).sum().item())
        return grad_sq ** 0.5

    @staticmethod
    def _last_layer_lora_pattern(module) -> Optional[str]:
        import re

        max_idx = None
        for name, _ in module.named_parameters():
            if "lora_" not in name:
                continue
            match = re.search(r"layers\.(\d+)\.", name)
            if match is None:
                match = re.search(r"layers\[(\d+)\]", name)
            if match is None:
                continue
            idx = int(match.group(1))
            if max_idx is None or idx > max_idx:
                max_idx = idx
        if max_idx is None:
            return None
        return f"layers.{max_idx}."

    def run_training(
        self,
        dataset: Dataset,
        collator: PaddedCollatorForLanguageModeling,
        metrics: Metrics,
        stage: str = "finetune",
        batch_construction_strategy: str = "split-modality",
        seed: int = 7,
    ) -> None:
        """Run the training loop for the given `dataset` and `collator`; log losses, results to `metrics`"""
        if "finetune" in stage and batch_construction_strategy == "split-modality":
            # Instantiate the split-modality sampler; if you want to extend with other batch construction schemes,
            #   (e.g., grouping by length) =>> can easily add them here!
            modality_lengths = dataset.get_modality_lengths()
            sampler = SplitModalitySampler(
                dataset,
                modality_lengths,
                global_batch_size=self.global_batch_size,
                num_replicas=overwatch.world_size(),
                rank=overwatch.rank(),
                seed=seed,
                drop_last=False,
            )

        else:
            sampler = DistributedSampler(
                dataset,
                num_replicas=overwatch.world_size(),
                rank=overwatch.rank(),
                shuffle=True,
                seed=seed,
                drop_last=False,
            )

        # Create a DataLoader with the initialized sampler, per-device-bsz, and collator
        dataloader = DataLoader(
            dataset,
            batch_size=self.per_device_batch_size,
            sampler=sampler,
            collate_fn=collator,
            worker_init_fn=None,
        )

        # Max Steps vs. Epochs Computation
        steps_per_epoch = len(dataloader) // self.grad_accumulation_steps
        if self.max_steps is not None and steps_per_epoch < self.max_steps:
            # Just set `epochs` to some large number --> we'll short-circuit based on steps anyway
            self.epochs = 100

        # === Train ===
        status = metrics.get_status()
        with tqdm(
            total=(
                (self.epochs * (len(dataloader) // self.grad_accumulation_steps))
                if self.max_steps is None
                else self.max_steps
            ),
            desc=status,
            leave=False,
            disable=not overwatch.is_rank_zero(),
        ) as progress:
            for epoch in range(self.epochs):
                self.vlm.train()
                sampler.set_epoch(epoch)

                # Zero-Gradients (just in case)
                self.optimizer.zero_grad()

                # Note that we'll unpack batch (and let AMP/FSDP do its thing) in the VLM.forward() call
                #   => Basically, if we're using mixed precision (or not), autocast()/FSDP will move to device!
                for train_idx, batch in enumerate(dataloader):
                    # [Contract] self.vlm.forward() must automatically compute `loss` and return!
                    with torch.autocast(
                        "cuda",
                        dtype=self.mixed_precision_dtype,
                        enabled=self.enable_mixed_precision_training,
                    ):
                        output: CausalLMOutputWithPast = self.vlm(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            pixel_values=batch["pixel_values"],
                            labels=batch["labels"],
                            multimodal_indices=batch["multimodal_indices"],
                        )
                        loss = output.loss

                    # Commit Loss (Prior to Gradient Accumulation Normalization)
                    metrics.commit(loss=loss)

                    # Normalize Loss to account for Gradient Accumulation --> Backward!
                    # [IMPORTANT] Technically speaking, doing gradient accumulation in this way is "incorrect"; this is
                    #             because in general, each batch has a *different number of masked out tokens* (because
                    #             we're instruct-tuning). Taking the mean over two unbalanced means != the right thing!
                    #
                    #             HOWEVER -- at least at the 7B scale, the "naive" approach is just as performant as
                    #             the "correct" implementation, without adding extra complexity.
                    #
                    # That being said =>> at the 13B scale, *no matter what we tried, ANY gradient accumulation is just
                    #   really bad for downstream performance. Initial investigation shows that BF16 accumulation
                    #   just really tanks in precision... and don't have a good/clean way to fix this. Would love for
                    #   someone to PR and fix this (and I'd greatly appreciate it!!!)
                    normalized_loss = loss / self.grad_accumulation_steps
                    normalized_loss.backward()

                    # Step =>> Only if Done w/ Gradient Accumulation
                    if (train_idx + 1) % self.grad_accumulation_steps == 0:
                        metrics.commit(update_step_time=True)

                        # Clip Gradients --> this is custom, per-strategy because of DDP vs. FSDP locality-assumptions
                        self.clip_grad_norm()

                        # Optimizer & LR Scheduler Step
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()

                        # Push Metrics
                        metrics.commit(global_step=metrics.global_step + 1, lr=self.lr_scheduler.get_last_lr()[0])
                        status = metrics.push()

                        # Check for Termination & Save Final Checkpoint (in case `max_steps` is not None)
                        if self.max_steps is not None and metrics.global_step >= self.max_steps:
                            self.save_checkpoint(metrics.run_dir, metrics.global_step, epoch, loss.item())
                            dist.barrier()

                            return

                        # Update Progress Bar
                        progress.update()
                        progress.set_description(status)

            # Save checkpoint at end each epoch (if `self.max_steps` is None)
            if self.max_steps is None:
                self.save_checkpoint(metrics.run_dir, metrics.global_step, epoch, loss.item())
                dist.barrier()

    def save_checkpoint(
            self,
            run_dir: Path,
            global_step: int,
            epoch: int,
            train_loss: Optional[float] = None,
            only_trainable: bool = True,
        ) -> None:
            """Save a checkpoint to the `run_dir` only containing the state_dicts for trainable parameters by default."""
            assert isinstance(self.vlm, FSDP), "FSDPStrategy.save_checkpoint assumes VLM is already wrapped in FSDP!"

            # LoRA runs only need a compact checkpoint for trainable adapter/intent weights.
            # Building a FULL_STATE_DICT for the entire 7B model creates a large CPU-memory
            # spike and has repeatedly caused the long runs to be OOM-killed during save.
            if self.stage == "lora-train" and only_trainable:
                with FSDP.summon_full_params(self.vlm, writeback=False, rank0_only=True):
                    if overwatch.is_rank_zero():
                        base_vlm = self._unwrap_vlm(self.vlm)

                        compact_state = OrderedDict()
                        for key, param in base_vlm.named_parameters():
                            if (
                                "lora_A." in key
                                or "lora_B." in key
                                or "lora_embedding_A" in key
                                or "lora_embedding_B" in key
                                or key.startswith("event_head.")
                                or key.startswith("intent_head.")
                                or key.startswith("intent_visual_mlp.")
                            ):
                                compact_state[key] = param.detach().cpu().clone()

                        checkpoint_dir = run_dir / "checkpoints"
                        if train_loss is None:
                            checkpoint_path = checkpoint_dir / f"step-{global_step:06d}-epoch-{epoch:02d}-loss=inf.pt"
                        else:
                            checkpoint_path = (
                                checkpoint_dir / f"step-{global_step:06d}-epoch-{epoch:02d}-loss={train_loss:.4f}.pt"
                            )

                        torch.save({"model": {"trainable": compact_state}}, checkpoint_path)
                        checkpoint_debug_path = checkpoint_path.with_suffix(".debug.json")
                        checkpoint_debug = {
                            "global_step": global_step,
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "only_trainable": only_trainable,
                            "module_tensor_counts": {
                                "trainable": len(compact_state),
                            },
                            "module_numel_counts": {
                                "trainable": int(sum(param.numel() for param in compact_state.values())),
                            },
                            "full_state_dict_key_count": None,
                        }
                        with open(checkpoint_debug_path, "w") as f:
                            json.dump(checkpoint_debug, f, indent=2)
                self.save_training_state(run_dir, global_step, epoch)
                return

            # Summon Full State Dictionary =>> Reconstitute from Shards
            with FSDP.state_dict_type(self.vlm, self.fsdp_state_dict_type, self.fsdp_save_policy):
                full_vlm_state_dict = self.vlm.state_dict()
                model_state_dicts = {
                    mkey: OrderedDict() for mkey in (self.trainable_module_keys if only_trainable else self.all_module_keys)
                }

                # Iterate through `full_vlm_state_dict` and split `mkey.{full_dotted_path}` -> `mkey: {full_dotted_path}`
                for key, param in full_vlm_state_dict.items():
                    for mkey in model_state_dicts:
                        if key.startswith(mprefix := f"{mkey}."):
                            model_state_dicts[mkey][key.removeprefix(mprefix)] = param

                # Save on rank zero *only*
                if overwatch.is_rank_zero():
                    checkpoint_dir = run_dir / "checkpoints"
                    if train_loss is None:
                        checkpoint_path = checkpoint_dir / f"step-{global_step:06d}-epoch-{epoch:02d}-loss=inf.pt"
                    else:
                        checkpoint_path = (
                            checkpoint_dir / f"step-{global_step:06d}-epoch-{epoch:02d}-loss={train_loss:.4f}.pt"
                        )

                    # Save Checkpoint & Copy Latest to `latest-checkpoint.pt`
                    torch.save({"model": model_state_dicts}, checkpoint_path)
                    checkpoint_debug_path = checkpoint_path.with_suffix(".debug.json")
                    checkpoint_debug = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "only_trainable": only_trainable,
                        "module_tensor_counts": {mkey: len(sd) for mkey, sd in model_state_dicts.items()},
                        "module_numel_counts": {
                            mkey: int(sum(param.numel() for param in sd.values())) for mkey, sd in model_state_dicts.items()
                        },
                        "full_state_dict_key_count": len(full_vlm_state_dict),
                    }
                    with open(checkpoint_debug_path, "w") as f:
                        json.dump(checkpoint_debug, f, indent=2)

                    # TODO (siddk) :: This breaks w/ Sagemaker default permissions (root vs. <user>)... skip?
                    # shutil.copy(checkpoint_path, checkpoint_dir / "latest-checkpoint.pt")
            self.save_training_state(run_dir, global_step, epoch)

    def run_setup(self, run_dir: Path, n_train_examples: int) -> None:
        # Iteratively Assemble FSDP Wrapping Policy by fetching the wrapping policies for each backbone/constituent
        vlm_fsdp_wrapping_policy = self.vlm.get_fsdp_wrapping_policy()

        # Assemble the Default FSDP Mixed Precision Policy
        if self.enable_mixed_precision_training and self.mixed_precision_dtype == torch.bfloat16:
            # MixedPrecision `param_dtype` specifies *compute* dtype (for forward/backward only)
            #   => Reference: https://pytorch.org/docs/stable/fsdp.html#torch.distributed.fsdp.MixedPrecision
            reduce_buffer_dtype = torch.bfloat16 if not self.reduce_in_full_precision else torch.float32
            fsdp_precision_policy = MixedPrecision(
                param_dtype=torch.bfloat16, reduce_dtype=reduce_buffer_dtype, buffer_dtype=reduce_buffer_dtype
            )

            # When running FSDP with a frozen vision backbone --> move to half precision!
            if self.stage not in {"full-finetune", "vla-full-train", "vla-sandwich-train"}:
                overwatch.info("Casting Vision Backbone to *Half Precision* via `.to(dtype=...)`")
                self.vlm.vision_backbone.to(dtype=self.vlm.vision_backbone.half_precision_dtype)

        else:
            # If we're not using mixed precision, everything is in default full precision!
            fsdp_precision_policy = MixedPrecision(
                param_dtype=torch.float32, reduce_dtype=torch.float32, buffer_dtype=torch.float32
            )

        # <FSDP> => note that FSDP will automatically take care of device placement (similar to `autocast`)
        ignored_modules = None
        ignored_modules = []
        if hasattr(self.vlm, "event_head"):
            self.vlm.event_head.to(torch.cuda.current_device())
            ignored_modules.append(self.vlm.event_head)
        if hasattr(self.vlm, "intent_head"):
            # Keep the auxiliary heads unsharded, but place them on the local rank's device so
            # the external event/phase loss path can consume CUDA hidden states without device mismatches.
            self.vlm.intent_head.to(torch.cuda.current_device())
            ignored_modules.append(self.vlm.intent_head)
        if not ignored_modules:
            ignored_modules = None

        self.vlm = FSDP(
            self.vlm,
            auto_wrap_policy=vlm_fsdp_wrapping_policy,
            mixed_precision=fsdp_precision_policy,
            sharding_strategy=self.fsdp_sharding_strategy,
            device_id=torch.cuda.current_device(),
            limit_all_gathers=True,
            use_orig_params=True,
            ignored_modules=ignored_modules,
        )

        # Gradient Checkpoint Setup
        if self.enable_gradient_checkpointing:
            # For Gradient Checkpointing under FSDP --> we make the same assumption as in the DDP/other strategies; the
            #   bulk of activation memory is taken up by the LLM activations. However, unlike other strategies, we
            #   cannot rely on the HF Transformers default `gradient_checkpointing_enable()` --> FSDP breaks semantics!
            #
            # Instead, we need to write our own *NO-REENTRANT* wrapper, and apply it to the LLM's Transformer Layer.
            non_reentrant_wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

            def check_fn(submodule: nn.Module) -> bool:
                return isinstance(submodule, self.llm_transformer_layer_cls)

            # Note that the terms "activation checkpointing" and "gradient checkpointing" are synonymous!
            apply_activation_checkpointing(self.vlm, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=check_fn)

        # Barrier =>> Sharding takes a minute?
        dist.barrier()

        # Create Optimizer and LR Scheduler =>> note that most of the LR Schedulers we use require `max_steps/epochs`
        #   => Optimizer should only operate on parameters that are *unfrozen* / trainable!
        n_train_examples = math.ceil(n_train_examples / self.global_batch_size) * self.global_batch_size
        if self.max_steps is None:
            num_training_steps = (n_train_examples * self.epochs) // self.global_batch_size
        else:
            num_training_steps = self.max_steps

        if self.lr_scheduler_type == "linear-warmup+cosine-decay":
            # Set warmup steps (floor) based on `warmup_ratio` (should be 0.03 - 0.05)
            num_warmup_steps = int(num_training_steps * self.warmup_ratio)

            # Default AdamW w/ specified LR & Linear Warmup / Cosine Decay & Weight Decay
            #   => Create Parameter Groups --> bias terms, normalization layer parameters shouldn't be decayed!
            decay, no_decay = [], []
            for name, param in self.vlm.named_parameters():
                if not param.requires_grad:
                    continue

                # Check on any parameters with fewer than 2 dimensions or with "bias" in the name
                if param.ndim <= 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)

            # Build Parameter Groups
            groups = [{"params": decay, "weight_decay": self.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

            # Create Optimizer & LR Scheduler
            self.optimizer = AdamW(groups, lr=self.learning_rate)
            self.lr_scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps, num_training_steps)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = 0.0

        elif self.lr_scheduler_type == "constant":
            num_warmup_steps = 0

            # Default AdamW w/ specified LR & Linear Warmup / Cosine Decay & Weight Decay
            #   => Create Parameter Groups --> bias terms, normalization layer parameters shouldn't be decayed!
            decay, no_decay = [], []
            for name, param in self.vlm.named_parameters():
                if not param.requires_grad:
                    continue

                # Check on any parameters with fewer than 2 dimensions or with "bias" in the name
                if param.ndim <= 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)

            # Build Parameter Groups
            groups = [{"params": decay, "weight_decay": self.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

            # Create Optimizer & LR Scheduler
            self.optimizer = AdamW(groups, lr=self.learning_rate)
            self.lr_scheduler = get_constant_schedule(self.optimizer)

        else:
            raise ValueError(f"Learning Rate Schedule with type `{self.lr_scheduler_type}` is not supported!")

        # Finalize Setup =>> Log!
        overwatch.info(
            "FSDP Full-Shard Strategy =>> Finalized Training Setup:\n"
            f"         |-> Global (Effective) Batch Size = {self.global_batch_size}\n"
            f"         |-> Per-Device Batch Size = {self.per_device_batch_size}\n"
            f"         |-> Distributed World Size = {overwatch.world_size()}\n"
            f"         |-> Gradient Accumulation Steps = {self.grad_accumulation_steps}\n\n"
            f"         |-> LLM Backbone FSDP Gradient Checkpointing = {self.enable_gradient_checkpointing}\n"
            f"         |-> Use FSDP Mixed Precision = {self.enable_mixed_precision_training}\n"
            f"                 |-> Parameter Precision = {fsdp_precision_policy.param_dtype}\n"
            f"                 |-> Reduction Precision = {fsdp_precision_policy.reduce_dtype}\n"
            f"                 |-> Buffer Precision = {fsdp_precision_policy.buffer_dtype}\n\n"
            f"         |-> Default AdamW LR = {self.learning_rate}\n"
            f"         |-> AdamW Weight Decay = {self.weight_decay}\n"
            f"         |-> LR Scheduler Type = {self.lr_scheduler_type}\n"
            f"         |-> LR Scheduler Warmup Steps (Ratio) = {num_warmup_steps} ({self.warmup_ratio})\n"
            f"         |-> Dataset Size = {n_train_examples} Examples\n"
            f"         |-> Max Steps = {num_training_steps}\n"
        )

    def clip_grad_norm(self) -> None:
        # Note =>> FSDP uses a custom `clip_grad_norm_` function; requires *uniform grad dtype*
        self.vlm.clip_grad_norm_(max_norm=self.max_grad_norm)

    def run_vla_training(
        self,
        vla_dataset: IterableDataset,
        collator: PaddedCollatorForActionPrediction,
        action_tokenizer: ActionTokenizer,
        metrics: VLAMetrics,
        save_interval: int = 2500,
        save_full_model: bool = True,
        history_frames: int = 2,
        grid_size: int = 16
    ) -> None:
        """Run the VLA training loop for the given `dataset` and `collator`; log losses, action metrics to `metrics`."""
        assert isinstance(vla_dataset, IterableDataset), "VLA training expects an IterableDataset!"
        assert self.grad_accumulation_steps == 1, "VLA training does not support gradient accumulation!"

        # Create a DataLoader =>> Set `num_workers` to 0; RLDS loader handles parallelism!
        dataloader = DataLoader(
            vla_dataset,
            batch_size=self.per_device_batch_size,
            sampler=None,
            collate_fn=collator,
            worker_init_fn=None,
        )
        debug_trainable_intent = os.environ.get("OPENFLY_DEBUG_PURE_INTENT_BACKWARD", "0") == "1"
        debug_trainable_intent_done = False

        # === Train ===
        status = metrics.get_status()

        with tqdm(
            total=(self.epochs * len(dataloader)) if self.max_steps is None else self.max_steps,
            desc=status,
            leave=False,
            disable=not overwatch.is_rank_zero(),
        ) as progress:
            self.vlm.train()

            # Zero Gradients (just in case)
            self.optimizer.zero_grad()
            # [Contract] DataLoader wraps RLDS Loader (`.as_numpy_iterator() =>> implicit `.repeat()`)
            #   => This means looping over the DataLoader is basically "infinite" (so no outer loop over epochs).
            #      Slightly breaks default PyTorch semantics, which is why we adaptively compute `epoch` below.
            for batch in dataloader:
                # Note that we'll unpack batch (and let AMP/FSDP do its thing) in the VLM.forward() call
                #   => Basically, if we're using mixed precision (or not), autocast()/FSDP will move to device!
                with torch.autocast(
                    "cuda", dtype=self.mixed_precision_dtype, enabled=self.enable_mixed_precision_training
                ):
                    # [Contract] self.vlm.forward() must automatically compute `loss` and return!
                       
                    output: CausalLMOutputWithPast = self.vlm(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        pixel_values=batch["pixel_values"],
                        labels=batch["labels"],
                        intent_positions=batch.get("intent_positions"),
                        output_hidden_states=(
                            ("intent_labels" in batch)
                            or ("phase_labels" in batch)
                            or ("event_labels" in batch)
                        ),
                        return_dict=True,
                    )
                    loss = output.loss
                    has_event_labels = "event_labels" in batch
                    has_event_loss_mask = "event_loss_mask" in batch
                    has_phase_labels = "phase_labels" in batch or "intent_labels" in batch
                    has_phase_loss_mask = "phase_loss_mask" in batch or "intent_loss_mask" in batch
                    has_intent_labels = has_phase_labels
                    has_intent_loss_mask = has_phase_loss_mask
                    vlm_module = self._unwrap_vlm(self.vlm)
                    has_event_head = hasattr(vlm_module, "event_head")
                    has_intent_head = hasattr(vlm_module, "intent_head")
                    has_intent_hidden_states = hasattr(output, "hidden_states") and output.hidden_states is not None
                    event_logits = None
                    phase_logits = None
                    has_event_logits = False
                    has_intent_logits = False
                    did_intent_branch_run = False
                    event_accuracy = None
                    event_positive_ratio = None
                    event_precision = None
                    event_recall = None
                    phase_accuracy = None
                    intent_debug_payload = None
                    event_loss = None
                    intent_loss = None
                    label_mode = None
                    pred_mode = None
                    valid_event_count = 0
                    valid_intent_count = 0
                    if (
                        (has_event_labels and has_event_loss_mask and has_event_head)
                        or (has_phase_labels and has_phase_loss_mask and has_intent_head)
                    ) and has_intent_hidden_states:
                        # Important: we intentionally use the live hidden states from the shared backbone here
                        # without `.detach()`, so the auxiliary intent loss still backpropagates into the same
                        # representation that the action loss uses.
                        hidden_states = output.hidden_states[-1]
                        patch_tokens = hidden_states.shape[1] - batch["labels"].shape[1]
                        intent_positions = batch["intent_positions"].to(hidden_states.device)
                        intent_positions = torch.where(
                            intent_positions > 0, intent_positions + patch_tokens, intent_positions
                        )

                        seq_positions = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
                        prompt_mask = (seq_positions >= patch_tokens) & (seq_positions <= intent_positions.unsqueeze(1))

                        if "attention_mask" in batch:
                            fused_attention_mask = torch.cat(
                                [
                                    batch["attention_mask"][:, :1].to(hidden_states.device),
                                    torch.ones(
                                        batch["attention_mask"].shape[0],
                                        patch_tokens,
                                        dtype=batch["attention_mask"].dtype,
                                        device=hidden_states.device,
                                    ),
                                    batch["attention_mask"][:, 1:].to(hidden_states.device),
                                ],
                                dim=1,
                            )
                            prompt_mask = prompt_mask & fused_attention_mask.bool()

                        prompt_mask_f = prompt_mask.unsqueeze(-1).to(hidden_states.dtype)
                        pooled_states = (hidden_states * prompt_mask_f).sum(dim=1)
                        pooled_denominator = prompt_mask_f.sum(dim=1).clamp(min=1.0)
                        pooled_states = pooled_states / pooled_denominator
                        pooled_states = pooled_states.reshape(hidden_states.shape[0], -1)

                        # Intent branch v2:
                        # fuse prompt-span pooled language state with an intent-only visual summary
                        # built from current/history/delta over the 3 visual frames.
                        intent_visual_inputs = getattr(output, "_intent_visual_inputs", None)
                        if intent_visual_inputs is not None:
                            intent_visual_inputs = intent_visual_inputs.to(pooled_states.device, dtype=pooled_states.dtype)
                            intent_visual_repr = vlm_module.intent_visual_mlp(intent_visual_inputs)
                        else:
                            intent_visual_repr = torch.zeros_like(pooled_states)

                        intent_features = torch.cat([pooled_states, intent_visual_repr], dim=-1)
                        if has_event_labels and has_event_loss_mask and has_event_head:
                            event_logits = vlm_module.event_head(intent_features)
                            has_event_logits = True

                            event_labels = batch["event_labels"].to(intent_features.device)
                            event_loss_mask = batch["event_loss_mask"].to(intent_features.device).bool()
                            valid_event_count = int(event_loss_mask.sum().item())
                            if valid_event_count > 0:
                                masked_event_logits = event_logits[event_loss_mask]
                                masked_event_labels = event_labels[event_loss_mask]
                                event_loss = F.cross_entropy(
                                    masked_event_logits,
                                    masked_event_labels,
                                    weight=(
                                        self.event_class_weights.to(event_logits.device)
                                        if self.event_class_weights is not None
                                        else None
                                    ),
                                )
                                loss = loss + (vlm_module.event_loss_weight * event_loss)
                                event_preds = masked_event_logits.argmax(dim=-1)
                                event_accuracy = (event_preds == masked_event_labels).float().mean()
                                event_positive_ratio = masked_event_labels.float().mean()
                                true_positive = ((event_preds == 1) & (masked_event_labels == 1)).float().sum()
                                predicted_positive = (event_preds == 1).float().sum()
                                label_positive = (masked_event_labels == 1).float().sum()
                                event_precision = true_positive / predicted_positive.clamp(min=1.0)
                                event_recall = true_positive / label_positive.clamp(min=1.0)

                        invalid_phase_supervision_count = 0
                        if has_phase_labels and has_phase_loss_mask and has_intent_head:
                            phase_logits = vlm_module.intent_head(intent_features)
                            has_intent_logits = True

                            phase_labels = (
                                batch["phase_labels"] if "phase_labels" in batch else batch["intent_labels"]
                            ).to(intent_features.device)
                            phase_loss_mask = (
                                batch["phase_loss_mask"] if "phase_loss_mask" in batch else batch["intent_loss_mask"]
                            ).to(intent_features.device).bool()
                            raw_phase_loss_mask = phase_loss_mask
                            phase_loss_mask = phase_loss_mask & (phase_labels != -100)
                            invalid_phase_supervision_count = int(
                                (raw_phase_loss_mask & ~phase_loss_mask).sum().item()
                            )
                            valid_intent_count = int(phase_loss_mask.sum().item())
                            if valid_intent_count > 0:
                                did_intent_branch_run = True
                                masked_phase_logits = phase_logits[phase_loss_mask]
                                masked_phase_labels = phase_labels[phase_loss_mask]
                                intent_loss = F.cross_entropy(
                                    masked_phase_logits,
                                    masked_phase_labels,
                                    weight=(
                                        self.intent_class_weights.to(phase_logits.device)
                                        if self.intent_class_weights is not None
                                        else None
                                    ),
                                )
                                loss = loss + (vlm_module.intent_loss_weight * intent_loss)
                                intent_preds = masked_phase_logits.argmax(dim=-1)
                                phase_accuracy = (intent_preds == masked_phase_labels).float().mean()
                                # Histogram stats are only used for debug/monitoring. Keep them
                                # robust against any unexpected masked label shape/value issues so
                                # they never abort an otherwise valid training step.
                                hist_phase_labels = masked_phase_labels.detach().reshape(-1).cpu().long()
                                hist_phase_labels = hist_phase_labels[
                                    (hist_phase_labels >= 0) & (hist_phase_labels < vlm_module.num_intent_classes)
                                ]
                                hist_phase_preds = intent_preds.detach().reshape(-1).cpu().long()
                                hist_phase_preds = hist_phase_preds[
                                    (hist_phase_preds >= 0) & (hist_phase_preds < vlm_module.num_intent_classes)
                                ]

                                label_hist = torch.bincount(
                                    hist_phase_labels, minlength=vlm_module.num_intent_classes
                                )
                                pred_hist = torch.bincount(
                                    hist_phase_preds, minlength=vlm_module.num_intent_classes
                                )
                                label_mode = int(label_hist.argmax().item())
                                pred_mode = int(pred_hist.argmax().item())

                                if overwatch.is_rank_zero() and metrics.global_step < 20:
                                    intent_debug_payload = {
                                        "step": metrics.global_step + 1,
                                        "valid_event_count": valid_event_count,
                                        "valid_phase_count": valid_intent_count,
                                        "invalid_phase_supervision_count": invalid_phase_supervision_count,
                                        "event_loss": (
                                            round(float(event_loss.detach().item()), 6) if event_loss is not None else None
                                        ),
                                        "phase_loss": round(float(intent_loss.detach().item()), 6),
                                        "phase_accuracy": round(float(phase_accuracy.detach().item()), 6),
                                        "labels": masked_phase_labels.detach().cpu().tolist(),
                                        "preds": intent_preds.detach().cpu().tolist(),
                                        "label_hist": label_hist.tolist(),
                                        "pred_hist": pred_hist.tolist(),
                                        "logit_mean": round(float(masked_phase_logits.detach().mean().item()), 6),
                                        "logit_std": round(float(masked_phase_logits.detach().std().item()), 6),
                                        "class_weights": (
                                            [round(float(x), 6) for x in self.intent_class_weights.tolist()]
                                            if self.intent_class_weights is not None
                                            else None
                                        ),
                                    }
                # Commit Loss =>> Backward!
                metrics.commit(loss=loss)
                if (
                    debug_trainable_intent
                    and not debug_trainable_intent_done
                    and (intent_loss is not None or event_loss is not None)
                    and (valid_intent_count > 0 or valid_event_count > 0)
                ):
                    # Optional one-shot debug:
                    # run an auxiliary backward on *only* the scaled intent loss, record the gradient
                    # footprint, then clear grads before the real training backward. This keeps the
                    # standard update path unchanged unless the user explicitly enables this debug hook.
                    self.optimizer.zero_grad()
                    pure_intent_loss = 0.0
                    if event_loss is not None:
                        pure_intent_loss = pure_intent_loss + (vlm_module.event_loss_weight * event_loss)
                    if intent_loss is not None:
                        pure_intent_loss = pure_intent_loss + (vlm_module.intent_loss_weight * intent_loss)
                    pure_intent_loss.backward(retain_graph=True)

                    last_layer_lora_pattern = self._last_layer_lora_pattern(vlm_module)
                    pure_intent_grad_report = {
                        "step": metrics.global_step + 1,
                        "intent_loss": float(intent_loss.detach().item()) if intent_loss is not None else None,
                        "event_loss": float(event_loss.detach().item()) if event_loss is not None else None,
                        "event_loss_weight": float(vlm_module.event_loss_weight),
                        "intent_loss_weight": float(vlm_module.intent_loss_weight),
                        "scaled_intent_loss": float(pure_intent_loss.detach().item()),
                        "valid_event_count": valid_event_count,
                        "valid_intent_count": valid_intent_count,
                        "grad_norms": {
                            "event_head": self._grad_norm_for_named_params(
                                vlm_module, lambda name, param: name.startswith("event_head.")
                            ),
                            "intent_head": self._grad_norm_for_named_params(
                                vlm_module, lambda name, param: name.startswith("intent_head.")
                            ),
                            "intent_visual_mlp": self._grad_norm_for_named_params(
                                vlm_module, lambda name, param: name.startswith("intent_visual_mlp.")
                            ),
                            "projector": self._grad_norm_for_named_params(
                                vlm_module, lambda name, param: "projector." in name
                            ),
                            "all_lora": self._grad_norm_for_named_params(
                                vlm_module,
                                lambda name, param: (
                                    "lora_A." in name
                                    or "lora_B." in name
                                    or "lora_embedding_A" in name
                                    or "lora_embedding_B" in name
                                ),
                            ),
                            "llm_last_layer_lora": self._grad_norm_for_named_params(
                                vlm_module,
                                lambda name, param: (
                                    last_layer_lora_pattern is not None
                                    and last_layer_lora_pattern in name
                                    and "lora_" in name
                                ),
                            ),
                            "vision_backbone": self._grad_norm_for_named_params(
                                vlm_module, lambda name, param: "vision_backbone." in name
                            ),
                        },
                    }

                    if overwatch.is_rank_zero():
                        with open(metrics.run_dir / "intent_pure_grad_debug.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(pure_intent_grad_report, ensure_ascii=False) + "\n")
                    self.optimizer.zero_grad()
                    debug_trainable_intent_done = True
                loss.backward()

                event_grad_norm = None
                intent_grad_norm = None
                if event_accuracy is not None:
                    vlm_module = self._unwrap_vlm(self.vlm)
                    event_grad_sq = 0.0
                    for param in vlm_module.event_head.parameters():
                        if param.grad is not None:
                            grad = param.grad.detach().float()
                            event_grad_sq += float((grad * grad).sum().item())
                    event_grad_norm = event_grad_sq ** 0.5

                if phase_accuracy is not None:
                    vlm_module = self._unwrap_vlm(self.vlm)
                    intent_grad_sq = 0.0
                    for param in vlm_module.intent_head.parameters():
                        if param.grad is not None:
                            grad = param.grad.detach().float()
                            intent_grad_sq += float((grad * grad).sum().item())
                    intent_grad_norm = intent_grad_sq ** 0.5

                if intent_debug_payload is not None and overwatch.is_rank_zero():
                    vlm_module = self._unwrap_vlm(self.vlm)
                    intent_debug_payload["event_grad_norm"] = event_grad_norm
                    intent_debug_payload["intent_grad_norm"] = intent_grad_norm
                    intent_debug_payload["event_weight_norm"] = float(
                        vlm_module.event_head.weight.detach().float().norm().item()
                    )
                    intent_debug_payload["intent_weight_norm"] = float(
                        vlm_module.intent_head.weight.detach().float().norm().item()
                    )
                    with open(metrics.run_dir / "intent_debug.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(intent_debug_payload, ensure_ascii=False) + "\n")

                # === Compute Action Token Accuracy & L1 Loss ===

                # To compute action token accuracy, we need to identify the locations of the action tokens
                # in both `output.logits` and `batch["labels"]`. We know that when "right" padding, we
                # insert `self.vlm.vision_backbone.num_patches` at index 1.
                #
                # Computing `action_prediction_accuracy` is then pretty straightforward:
                #   1) Extract "aligned" predictions & labels
                #   2) Compute boolean "mask" where "labels > 2" (where 2 is ID for `EOS_TOKEN`)
                #           => If masking out EOS, then it's just "labels != -100 (IGNORE_INDEX)
                #   3) Compute masked accuracy as `(preds == logits) & mask` --> sum/divide by # unmasked
                action_preds = output.logits[:, int(history_frames * 256 / grid_size / grid_size + 256): -1].argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = action_gt > action_tokenizer.action_token_begin_idx

                # Compute Accuracy
                correct_preds = (action_preds == action_gt) & mask
                action_accuracy = correct_preds.sum().float() / mask.sum().float()

                # Compute L1 Loss on Predicted (Continuous) Actions
                continuous_actions_pred = torch.tensor(
                    action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
                )
                continuous_actions_gt = torch.tensor(
                    action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
                )
                action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred, continuous_actions_gt)

                # Commit Metrics
                metrics.commit(action_accuracy=action_accuracy, l1_loss=action_l1_loss, update_step_time=True)
                metrics.commit(
                    has_event_labels=torch.tensor(1.0 if has_event_labels else 0.0),
                    has_event_loss_mask=torch.tensor(1.0 if has_event_loss_mask else 0.0),
                    has_event_logits=torch.tensor(1.0 if has_event_logits else 0.0),
                    has_event_head=torch.tensor(1.0 if has_event_head else 0.0),
                    valid_event_count=torch.tensor(float(valid_event_count)),
                    has_intent_labels=torch.tensor(1.0 if has_intent_labels else 0.0),
                    has_intent_loss_mask=torch.tensor(1.0 if has_intent_loss_mask else 0.0),
                    has_intent_logits=torch.tensor(1.0 if has_intent_logits else 0.0),
                    has_intent_hidden_states=torch.tensor(1.0 if has_intent_hidden_states else 0.0),
                    has_intent_head=torch.tensor(1.0 if has_intent_head else 0.0),
                    did_intent_branch_run=torch.tensor(1.0 if did_intent_branch_run else 0.0),
                    valid_intent_count=torch.tensor(float(valid_intent_count)),
                )
                if event_accuracy is not None:
                    metrics.commit(
                        event_accuracy=event_accuracy,
                        event_loss=event_loss,
                        event_positive_ratio=event_positive_ratio,
                        event_precision=event_precision,
                        event_recall=event_recall,
                        event_grad_norm=torch.tensor(event_grad_norm if event_grad_norm is not None else 0.0),
                    )
                if phase_accuracy is not None:
                    metrics.commit(
                        intent_accuracy=phase_accuracy,
                        intent_loss=intent_loss,
                        intent_grad_norm=torch.tensor(intent_grad_norm if intent_grad_norm is not None else 0.0),
                        intent_label_mode=torch.tensor(label_mode),
                        intent_pred_mode=torch.tensor(pred_mode),
                    )

                # Compute metrics per dataset --> only on rank_zero since we don't log them on other workers anyways
                if overwatch.is_rank_zero():
                    datasets = set(batch["dataset_names"])
                    if len(datasets) > 1:
                        for ds in datasets:
                            ds_mask = torch.tensor([elem == ds for elem in batch["dataset_names"]])
                            action_accuracy_ds = correct_preds[ds_mask].sum().float() / mask[ds_mask].sum().float()
                            continuous_actions_pred_ds = torch.tensor(
                                action_tokenizer.decode_token_ids_to_actions(
                                    action_preds[ds_mask][mask[ds_mask]].cpu().numpy()
                                )
                            )
                            continuous_actions_gt_ds = torch.tensor(
                                action_tokenizer.decode_token_ids_to_actions(
                                    action_gt[ds_mask][mask[ds_mask]].cpu().numpy()
                                )
                            )
                            action_l1_loss_ds = torch.nn.functional.l1_loss(
                                continuous_actions_pred_ds, continuous_actions_gt_ds
                            )

                            metrics.commit_for_dataset(
                                dataset_name=ds.decode(), action_accuracy=action_accuracy_ds, l1_loss=action_l1_loss_ds
                            )
                
                # === Gradient Step ===

                # Clip Gradients --> this is custom, per-strategy because of DDP vs. FSDP locality assumptions
                self.clip_grad_norm()

                # Optimizer & LR Scheduler Step
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # Compute epoch value using number of completed gradient steps
                epoch = (metrics.global_step + 1) // (len(vla_dataset) // self.global_batch_size)

                # Push Metrics
                metrics.commit(global_step=metrics.global_step + 1, epoch=epoch, lr=self.lr_scheduler.get_last_lr()[0])
                status = metrics.push()

                # Check for Save Interval or Max Steps & Save Checkpoint
                if (terminate := (self.max_steps is not None and metrics.global_step >= self.max_steps)) or (
                    (metrics.global_step % save_interval) == 0
                ):
                    self.save_checkpoint(
                        metrics.run_dir, metrics.global_step, epoch, loss.item(), only_trainable=not save_full_model
                    )
                    dist.barrier()

                    if terminate:
                        return

                # Update Progress Bar
                progress.update()
                progress.set_description(status)
