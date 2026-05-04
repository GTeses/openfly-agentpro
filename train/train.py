# =============== 必须加在第 1 行 ===============
import os
import sys

# 添加项目根目录到 Python 搜索路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# =============================================

# === 训练时强制 TensorFlow 只使用 CPU，避免 TFDS 抢占 GPU 显存 ===
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
try:
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
except ImportError:
    pass
except Exception as e:
    print(f"TF Config Warning: {e}")

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union
import datetime
import draccus
import torch
import torch.distributed as dist
import yaml
import transformers
from transformers import AutoConfig, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import HfArgumentParser, set_seed
from transformers.modeling_outputs import CausalLMOutputWithPast
from model.config import OpenFlyConfig
from model.overwatch import initialize_overwatch
from model.load_model import load_vla
from datasets import save_dataset_statistics
from datasets import get_vla_dataset_and_collator, make_dataset_from_rlds, make_interleaved_dataset, get_oxe_dataset_kwargs_and_weights

from model.strategy import TrainingStrategy
from model.metrics import VLAMetrics



@dataclass
class DataArguments:
    
    # Directory Paths
    data_root_dir: Path = Path(                                 
        "tensorflow_dataset"
    )
    run_root_dir: Path = Path("runs")                                                              

    data_mix: str = "vln_mix"        

    shuffle_buffer_size: int = 256_000  
    resume_step: Optional[int] = None                           
    resume_epoch: Optional[int] = None                          
    turn_bucket_curriculum: Optional[str] = None
    turn_bucket_weights: Optional[str] = None

    # Run Arguments                    
    save_interval: int = 5000                                   
    image_aug: bool = False                                           

    # Tracking Parameters
    trackers: Tuple[str, ...] = ("jsonl", "wandb")              
    wandb_project: str = "openvla"                              
    wandb_entity: str = "stanford-voltron"                      


# @dataclass
# class TrainingArguments:
#
#     seed: int = 7
#     pretrained_checkpoint: Optional[Path] = None
#     hf_token = ""
#     is_resume: bool = True
#
#     freeze_vision_backbone: bool = False
#     freeze_llm_backbone: bool = False
#     unfreeze_last_llm_layer: bool = False
#
#     epochs: int = 1000
#     max_steps: Optional[int] = None
#
#     expected_world_size: int = 8
#     global_batch_size: int = 128
#     per_device_batch_size: int = 16
#     learning_rate: float = 2e-5
#     weight_decay: float = 0.0
#     max_grad_norm: float = 1.0
#     lr_scheduler_type: str = "constant"
#     warmup_ratio: float = 0.0
#
#     train_strategy: str = "fsdp-full-shard"
#     enable_gradient_checkpointing: bool = True
#     enable_mixed_precision_training: bool = True
#     reduce_in_full_precision: bool = True
#     mixed_precision_dtype: torch.dtype = torch.bfloat16
#
#     grid_size: int = 16
#     history_frames: int = 2
    # fmt: on
@dataclass
class TrainingArguments:
    seed: int = 7
    pretrained_checkpoint: Optional[Path] = None
    hf_token = ""
    is_resume: bool = True
    freeze_vision_backbone: bool = False
    freeze_llm_backbone: bool = False
    unfreeze_last_llm_layer: bool = False

    # === 【新增】LoRA 配置参数 ===
    use_lora: bool = True  # 是否启用 LoRA
    lora_r: int = 64  # LoRA rank
    lora_alpha: int = 16  # LoRA alpha
    lora_dropout: float = 0.05  # LoRA dropout
    lora_target_modules: str = "all"  # "all" 或逗号分隔的模块名
    num_intent_classes: int = 3
    intent_loss_weight: float = 0.1
    event_loss_weight: float = 0.05
    resume_from: Optional[Path] = None
    resume_max_steps_is_delta: bool = True
    run_id_override: Optional[str] = None

    # === 训练配置（针对 4 卡优化）===
    epochs: int = 3  # 降低 epoch，避免过拟合
    max_steps: Optional[int] = None
    expected_world_size: int = 4  # 改为 4 卡
    global_batch_size: int = 32  # 降低全局 batch
    per_device_batch_size: int = 2  # 每卡 batch=2，节省显存
    learning_rate: float = 2e-4  # LoRA 可以用稍大的学习率
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"  # 余弦退火，更稳定
    warmup_ratio: float = 0.03  # 3% warmup
    train_strategy: str = "fsdp-full-shard"
    enable_gradient_checkpointing: bool = True  # 必须开启，节省显存
    enable_mixed_precision_training: bool = True  # 必须开启，bfloat16
    reduce_in_full_precision: bool = True
    mixed_precision_dtype: torch.dtype = torch.bfloat16
    grid_size: int = 16
    history_frames: int = 2


def _infer_resume_metadata(resume_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Infer saved global_step / epoch from companion debug json or checkpoint filename."""
    if resume_path.is_file() and resume_path.suffix == ".pt":
        debug_path = resume_path.with_suffix(".debug.json")
        if debug_path.exists():
            with open(debug_path, "r") as f:
                debug = json.load(f)
            return debug.get("global_step"), debug.get("epoch")

        match = re.search(r"step-(\d+)-epoch-(\d+)", resume_path.name)
        if match:
            return int(match.group(1)), int(match.group(2))

    return None, None


def _resolve_resume_paths(resume_from: Path) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Resolve `(run_dir, lora_dir, checkpoint_path)` for supported resume inputs."""
    resume_path = Path(resume_from)

    if resume_path.is_file() and resume_path.suffix == ".pt":
        run_dir = resume_path.parent.parent if resume_path.parent.name == "checkpoints" else resume_path.parent
        return run_dir, None, resume_path

    if resume_path.is_dir() and (resume_path / "lora_weights").is_dir():
        return resume_path, resume_path / "lora_weights", None

    if resume_path.is_dir() and (
        (resume_path / "adapter_config.json").exists()
        or (resume_path / "adapter_model.safetensors").exists()
        or (resume_path / "adapter_model.bin").exists()
    ):
        run_dir = resume_path.parent if resume_path.name == "lora_weights" else None
        return run_dir, resume_path, None

    return None, None, None


def _load_resume_artifacts(model, resume_from: Path, overwatch) -> Tuple[Optional[int], Optional[int]]:
    """
    Resume LoRA fine-tuning from either:
    1. a compact trainable checkpoint `.pt`
    2. a run dir containing `lora_weights/` (+ optional intent head exports)
    3. a `lora_weights/` directory directly
    """
    resume_path = Path(resume_from)
    inferred_step, inferred_epoch = None, None
    run_dir, lora_dir, checkpoint_path = _resolve_resume_paths(resume_path)

    if checkpoint_path is not None:
        raw_ckpt = torch.load(checkpoint_path, map_location="cpu")
        model_state = raw_ckpt.get("model", raw_ckpt)
        if isinstance(model_state, dict) and "trainable" in model_state:
            model_state = model_state["trainable"]

        incompatible = model.load_state_dict(model_state, strict=False)
        inferred_step, inferred_epoch = _infer_resume_metadata(checkpoint_path)
        overwatch.info(
            f"Resumed trainable checkpoint from {checkpoint_path} "
            f"(missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)})"
        )
        return inferred_step, inferred_epoch

    if lora_dir is None:
        raise ValueError(
            f"Unsupported --resume_from path `{resume_path}`. "
            "Expected a compact checkpoint `.pt`, a run dir, or a `lora_weights/` dir."
        )

    from peft import set_peft_model_state_dict

    adapter_safetensors = lora_dir / "adapter_model.safetensors"
    adapter_bin = lora_dir / "adapter_model.bin"
    if adapter_safetensors.exists():
        from safetensors.torch import load_file as load_safetensors_file

        adapter_state = load_safetensors_file(adapter_safetensors)
    elif adapter_bin.exists():
        adapter_state = torch.load(adapter_bin, map_location="cpu")
    else:
        raise ValueError(f"Could not find adapter weights under {lora_dir}")

    set_peft_model_state_dict(model, adapter_state)

    visited = set()
    stack = [model]
    base_vlm = None
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        if current.__class__.__name__ == "OpenFly":
            base_vlm = current
            break

        for attr in ("module", "model", "base_model"):
            if hasattr(current, attr):
                stack.append(getattr(current, attr))

    if run_dir is not None and base_vlm is not None:
        intent_head_path = run_dir / "intent_head.pt"
        if intent_head_path.exists() and hasattr(base_vlm, "intent_head"):
            base_vlm.intent_head.load_state_dict(torch.load(intent_head_path, map_location="cpu"), strict=False)

        event_head_path = run_dir / "event_head.pt"
        if event_head_path.exists() and hasattr(base_vlm, "event_head"):
            base_vlm.event_head.load_state_dict(torch.load(event_head_path, map_location="cpu"), strict=False)

        intent_visual_path = run_dir / "intent_visual_mlp.pt"
        if intent_visual_path.exists() and hasattr(base_vlm, "intent_visual_mlp"):
            base_vlm.intent_visual_mlp.load_state_dict(torch.load(intent_visual_path, map_location="cpu"), strict=False)

        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.exists():
            latest_ckpts = sorted(ckpt_dir.glob("step-*.pt"))
            if latest_ckpts:
                inferred_step, inferred_epoch = _infer_resume_metadata(latest_ckpts[-1])

    overwatch.info(f"Resumed LoRA artifacts from {lora_dir}")
    return inferred_step, inferred_epoch


def _extract_trainable_debug_report(model) -> dict:
    """Build a lightweight trainability report without mutating the model."""
    categories = {
        "event_head": [],
        "intent_head": [],
        "intent_visual_mlp": [],
        "projector": [],
        "vision_backbone": [],
        "lora": [],
    }
    prefix_totals = {}
    total_trainable = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        numel = int(param.numel())
        total_trainable += numel
        entry = {"name": name, "numel": numel}

        if "event_head." in name:
            categories["event_head"].append(entry)
        if "intent_head." in name:
            categories["intent_head"].append(entry)
        if "intent_visual_mlp." in name:
            categories["intent_visual_mlp"].append(entry)
        if "projector." in name:
            categories["projector"].append(entry)
        if "vision_backbone." in name:
            categories["vision_backbone"].append(entry)
        if (
            "lora_A." in name
            or "lora_B." in name
            or "lora_embedding_A" in name
            or "lora_embedding_B" in name
        ):
            categories["lora"].append(entry)

        if "event_head." in name:
            prefix = "event_head"
        elif "intent_head." in name:
            prefix = "intent_head"
        elif "intent_visual_mlp." in name:
            prefix = "intent_visual_mlp"
        elif "projector." in name:
            prefix = "projector"
        elif "vision_backbone." in name:
            prefix = "vision_backbone"
        elif "llm_backbone." in name and "lora_" in name:
            prefix = "llm_lora"
        else:
            prefix = ".".join(name.split(".")[:4])

        prefix_totals[prefix] = prefix_totals.get(prefix, 0) + numel

    category_totals = {
        key: {
            "count": len(entries),
            "numel": sum(item["numel"] for item in entries),
            "param_names": [item["name"] for item in entries],
        }
        for key, entries in categories.items()
    }

    return {
        "total_trainable_params": total_trainable,
        "category_totals": category_totals,
        "trainable_prefix_totals": dict(sorted(prefix_totals.items())),
    }


# def main(data_args=None, training_args=None):
#
#     # Initialize Overwatch =>> Wraps `logging.Logger`
#     overwatch = initialize_overwatch(__name__)
#
#     torch.cuda.set_device(device_id := overwatch.local_rank())
#     torch.cuda.empty_cache()
#     run_id = (
#         f"n{training_args.expected_world_size // 8}+b{training_args.per_device_batch_size}+x{training_args.seed}"
#     )
#
#
#     worker_init_fn = None
#
#     os.makedirs(run_dir := (data_args.run_root_dir / run_id), exist_ok=True)
#     os.makedirs(data_args.run_root_dir / run_id / "checkpoints", exist_ok=True)
#
#     model = load_vla(training_args.pretrained_checkpoint, hf_token=training_args.hf_token, load_for_training=True, grid_size=training_args.grid_size)
#
#     for param in model.parameters():
#         assert param.dtype == torch.float32, f"Loaded VLM parameter not in full precision: {param}"
#
#     # Determine training "stage" based on frozen vs unfrozen parameters --> supports different fine-tuning schemes!
#     if not training_args.freeze_vision_backbone and not training_args.freeze_llm_backbone:
#         stage = "vla-full-train"  # Full fine-tuning
#     elif training_args.freeze_vision_backbone and not training_args.freeze_llm_backbone:
#         stage = "vla-train"  # Frozen vision encoder
#     elif not training_args.freeze_vision_backbone and training_args.freeze_llm_backbone:
#         assert training_args.unfreeze_last_llm_layer, "You should unfreeze at least the last layer of your LLM!"
#         stage = "vla-sandwich-train"  # Fine-tuning vision encoder, projector, and LLM last layer
#     elif training_args.freeze_vision_backbone and training_args.freeze_llm_backbone:
#         assert training_args.unfreeze_last_llm_layer, "Need to unfreeze at least last LLM layer to train!"
#         stage = "vla-last-layer-train"  # Fine-tuning LLM last layer only
#     else:
#         raise ValueError(
#             "Weight freezing configuration not supported. VLA config has the following parameters: "
#             f"freeze_vision_backbone: {training_args.freeze_vision_backbone}"
#             f"freeze_llm_backbone: {training_args.freeze_llm_backbone}"
#             f"unfreeze_last_llm_layer: {training_args.unfreeze_last_llm_layer}"
#         )
#
#     # [Explicit] Call to `freeze_backbones` here for clarity =>> will log exactly what is/is not frozen
#     overwatch.info(f"Stage Info: ")
#     model.freeze_backbones(stage)
#
#     # Print number of total/trainable model parameters
#     num_params = sum(p.numel() for p in model.parameters())
#     num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     overwatch.info(
#         f"# Parameters (in millions): {num_params / 10**6:.3f} Total, {num_trainable_params / 10**6:.3f} Trainable"
#     )
#
#     vla_dataset, action_tokenizer, collator = get_vla_dataset_and_collator(
#         data_args.data_root_dir,
#         data_args.data_mix,
#         image_transform=model.vision_backbone.get_image_transform(),
#         tokenizer=model.llm_backbone.get_tokenizer(),
#         default_image_resolution=model.vision_backbone.default_image_resolution,
#         shuffle_buffer_size=data_args.shuffle_buffer_size,
#         image_aug=data_args.image_aug,
#     )
#
#     if overwatch.is_rank_zero():
#         save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)
#
#     train_strategy = TrainingStrategy(
#         vlm=model,
#         device_id=device_id,
#         stage=stage,
#         epochs=training_args.epochs,
#         max_steps=training_args.max_steps,
#         global_batch_size=training_args.global_batch_size,
#         per_device_batch_size=training_args.per_device_batch_size,
#         learning_rate=training_args.learning_rate,
#         weight_decay=training_args.weight_decay,
#         max_grad_norm=training_args.max_grad_norm,
#         lr_scheduler_type=training_args.lr_scheduler_type,
#         warmup_ratio=training_args.warmup_ratio,
#         enable_gradient_checkpointing=training_args.enable_gradient_checkpointing,
#         enable_mixed_precision_training=training_args.enable_mixed_precision_training,
#         reduce_in_full_precision=training_args.reduce_in_full_precision,
#         mixed_precision_dtype=training_args.mixed_precision_dtype,
#         worker_init_fn=worker_init_fn,
#         sharding_strategy="full-shard",
#     )
#     train_strategy.run_setup(run_dir=run_dir, n_train_examples=len(vla_dataset))
#
#     metrics = VLAMetrics(
#         data_args.trackers,
#         run_id,
#         run_dir,
#         draccus.encode(data_args),
#         wandb_project=data_args.wandb_project,
#         wandb_entity=data_args.wandb_entity,
#         resume_step=data_args.resume_step,
#         resume_epoch=data_args.resume_epoch,
#     )
#
#     train_strategy.run_vla_training(
#         vla_dataset,
#         collator,
#         action_tokenizer,
#         metrics,
#         save_interval=data_args.save_interval,
#         history_frames=training_args.history_frames,
#         grid_size=training_args.grid_size,
#     )
#
#     metrics.finalize()
#     dist.barrier()
#     dist.destroy_process_group()
def main(data_args=None, training_args=None):
    # Initialize Overwatch
    overwatch = initialize_overwatch(__name__)
    torch.cuda.set_device(device_id := overwatch.local_rank())
    torch.cuda.empty_cache()

    run_id = training_args.run_id_override or (
        f"n{training_args.expected_world_size // 8}+b{training_args.per_device_batch_size}+x{training_args.seed}"
    )
    worker_init_fn = None
    os.makedirs(run_dir := (data_args.run_root_dir / run_id), exist_ok=True)
    os.makedirs(data_args.run_root_dir / run_id / "checkpoints", exist_ok=True)

    # 加载模型
    model = load_vla(training_args.pretrained_checkpoint,
                     hf_token=training_args.hf_token,
                     load_for_training=True,
                     grid_size=training_args.grid_size,
                     num_intent_classes=training_args.num_intent_classes,
                     intent_loss_weight=training_args.intent_loss_weight,
                     event_loss_weight=training_args.event_loss_weight)

    for param in model.parameters():
        assert param.dtype == torch.float32, f"Loaded VLM parameter not in full precision: {param}"

    # === 【新增】LoRA 初始化 ===
    if training_args.use_lora:
        overwatch.info("=== Initializing LoRA ===")
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        # 确定目标模块
        if training_args.lora_target_modules == "all":
            # LLaMa-2 的标准 LoRA 目标模块
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
                "gate_proj", "up_proj", "down_proj",  # MLP
            ]
        else:
            target_modules = [m.strip() for m in training_args.lora_target_modules.split(",")]

        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=training_args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        # 准备模型用于 LoRA
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)

        # event/intent heads 不走 PEFT 的 modules_to_save 包装，直接保持为普通可训练模块。
        def _locate_event_head(module):
            visited = set()
            current = module
            stack = [current]
            while stack:
                current = stack.pop()
                obj_id = id(current)
                if obj_id in visited:
                    continue
                visited.add(obj_id)

                if hasattr(current, "event_head"):
                    return current.event_head

                for attr in ("module", "model", "base_model"):
                    if hasattr(current, attr):
                        stack.append(getattr(current, attr))
            return None

        def _locate_intent_head(module):
            visited = set()
            current = module
            stack = [current]
            while stack:
                current = stack.pop()
                obj_id = id(current)
                if obj_id in visited:
                    continue
                visited.add(obj_id)

                if hasattr(current, "intent_head"):
                    return current.intent_head

                for attr in ("module", "model", "base_model"):
                    if hasattr(current, attr):
                        stack.append(getattr(current, attr))
            return None

        def _locate_intent_visual_mlp(module):
            visited = set()
            current = module
            stack = [current]
            while stack:
                current = stack.pop()
                obj_id = id(current)
                if obj_id in visited:
                    continue
                visited.add(obj_id)

                if hasattr(current, "intent_visual_mlp"):
                    return current.intent_visual_mlp

                for attr in ("module", "model", "base_model"):
                    if hasattr(current, attr):
                        stack.append(getattr(current, attr))
            return None

        def _locate_prismatic_vlm(module):
            visited = set()
            stack = [module]
            while stack:
                current = stack.pop()
                obj_id = id(current)
                if obj_id in visited:
                    continue
                visited.add(obj_id)

                if current.__class__.__name__ == "OpenFly":
                    return current

                for attr in ("module", "model", "base_model"):
                    if hasattr(current, attr):
                        stack.append(getattr(current, attr))
            return None

        event_head = _locate_event_head(model)
        if event_head is not None:
            event_head.requires_grad_(True)
            inner_vlm = _locate_prismatic_vlm(model)
            if inner_vlm is not None:
                inner_vlm.event_head = event_head
            overwatch.info("Event head marked trainable outside PEFT modules_to_save.")
        else:
            overwatch.info("Event head not found after LoRA wrapping.")

        intent_head = _locate_intent_head(model)
        if intent_head is not None:
            intent_head.requires_grad_(True)
            inner_vlm = _locate_prismatic_vlm(model)
            if inner_vlm is not None:
                inner_vlm.intent_head = intent_head
            overwatch.info("Intent head marked trainable outside PEFT modules_to_save.")
        else:
            overwatch.info("Intent head not found after LoRA wrapping.")

        # Keep the temporal visual branch trainable as well; otherwise the new
        # current/history/delta adapter participates in forward but never learns.
        intent_visual_mlp = _locate_intent_visual_mlp(model)
        if intent_visual_mlp is not None:
            intent_visual_mlp.requires_grad_(True)
            inner_vlm = _locate_prismatic_vlm(model)
            if inner_vlm is not None:
                inner_vlm.intent_visual_mlp = intent_visual_mlp
            overwatch.info("Intent visual MLP marked trainable outside PEFT modules_to_save.")
        else:
            overwatch.info("Intent visual MLP not found after LoRA wrapping.")

        # 打印可训练参数
        model.print_trainable_parameters()
        overwatch.info(
            f"LoRA Config: r={training_args.lora_r}, alpha={training_args.lora_alpha}, targets={target_modules}")

        if training_args.resume_from is not None:
            inferred_step, inferred_epoch = _load_resume_artifacts(model, training_args.resume_from, overwatch)
            if data_args.resume_step is None and inferred_step is not None:
                data_args.resume_step = inferred_step
            if data_args.resume_epoch is None and inferred_epoch is not None:
                data_args.resume_epoch = inferred_epoch

            if (
                training_args.resume_max_steps_is_delta
                and data_args.resume_step is not None
                and training_args.max_steps is not None
            ):
                requested_delta_steps = training_args.max_steps
                training_args.max_steps = data_args.resume_step + requested_delta_steps
                overwatch.info(
                    "Resume mode enabled: interpreting `max_steps` as additional steps, "
                    f"targeting total step {training_args.max_steps} "
                    f"(resume_step={data_args.resume_step}, delta={requested_delta_steps})."
                )
    # ===========================

    # 确定训练 stage（如果使用 LoRA，跳过冻结逻辑）
    if training_args.use_lora:
        stage = "lora-train"
        overwatch.info(f"Training Stage: {stage} (LoRA)")
    else:
        # 原有冻结逻辑保持不变
        if not training_args.freeze_vision_backbone and not training_args.freeze_llm_backbone:
            stage = "vla-full-train"
        elif training_args.freeze_vision_backbone and not training_args.freeze_llm_backbone:
            stage = "vla-train"
        elif not training_args.freeze_vision_backbone and training_args.freeze_llm_backbone:
            assert training_args.unfreeze_last_llm_layer, "You should unfreeze at least the last layer of your LLM!"
            stage = "vla-sandwich-train"
        elif training_args.freeze_vision_backbone and training_args.freeze_llm_backbone:
            assert training_args.unfreeze_last_llm_layer, "Need to unfreeze at least last LLM layer to train!"
            stage = "vla-last-layer-train"
        else:
            raise ValueError("Weight freezing configuration not supported...")

        overwatch.info(f"Stage Info: {stage}")
        model.freeze_backbones(stage)

    # 打印参数统计
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    overwatch.info(
        f"# Parameters (in millions): {num_params / 10 ** 6:.3f} Total, {num_trainable_params / 10 ** 6:.3f} Trainable"
    )

    if overwatch.is_rank_zero() and os.environ.get("OPENFLY_DEBUG_TRAINABLE_PARAMS", "0") == "1":
        trainable_report = _extract_trainable_debug_report(model)
        trainable_report_path = run_dir / "trainable_param_debug.json"
        with open(trainable_report_path, "w", encoding="utf-8") as f:
            json.dump(trainable_report, f, indent=2, ensure_ascii=False)
        overwatch.info(f"Saved trainability debug report to {trainable_report_path}")

    # 加载数据集（与修改后的 dataset.py 兼容）
    vla_dataset, action_tokenizer, collator = get_vla_dataset_and_collator(
        data_args.data_root_dir,
        data_args.data_mix,
        image_transform=model.vision_backbone.get_image_transform(),
        tokenizer=model.llm_backbone.get_tokenizer(),
        default_image_resolution=model.vision_backbone.default_image_resolution,
        shuffle_buffer_size=data_args.shuffle_buffer_size,
        image_aug=data_args.image_aug,
        turn_bucket_curriculum=data_args.turn_bucket_curriculum,
        turn_bucket_weights=data_args.turn_bucket_weights,
    )

    if overwatch.is_rank_zero():
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # 初始化训练策略
    train_strategy = TrainingStrategy(
        vlm=model,
        device_id=device_id,
        stage=stage,
        epochs=training_args.epochs,
        max_steps=training_args.max_steps,
        global_batch_size=training_args.global_batch_size,
        per_device_batch_size=training_args.per_device_batch_size,
        learning_rate=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        max_grad_norm=training_args.max_grad_norm,
        lr_scheduler_type=training_args.lr_scheduler_type,
        warmup_ratio=training_args.warmup_ratio,
        enable_gradient_checkpointing=training_args.enable_gradient_checkpointing,
        enable_mixed_precision_training=training_args.enable_mixed_precision_training,
        reduce_in_full_precision=training_args.reduce_in_full_precision,
        mixed_precision_dtype=training_args.mixed_precision_dtype,
        worker_init_fn=worker_init_fn,
        sharding_strategy="full-shard",
    )

    train_strategy.run_setup(run_dir=run_dir, n_train_examples=len(vla_dataset))

    if training_args.resume_from is not None:
        resume_run_dir, _, _ = _resolve_resume_paths(training_args.resume_from)
        if resume_run_dir is not None:
            resumed_training_state = train_strategy.load_training_state(resume_run_dir)
            if resumed_training_state is not None:
                resumed_state_step = resumed_training_state.get("global_step")
                resumed_state_epoch = resumed_training_state.get("epoch")
                if resumed_state_step is not None:
                    data_args.resume_step = resumed_state_step
                if resumed_state_epoch is not None:
                    data_args.resume_epoch = resumed_state_epoch

    # 初始化指标追踪
    metrics = VLAMetrics(
        data_args.trackers,
        run_id,
        run_dir,
        draccus.encode(data_args),
        wandb_project=data_args.wandb_project,
        wandb_entity=data_args.wandb_entity,
        resume_step=data_args.resume_step,
        resume_epoch=data_args.resume_epoch,
    )

    # 开始训练
    train_strategy.run_vla_training(
        vla_dataset,
        collator,
        action_tokenizer,
        metrics,
        save_interval=data_args.save_interval,
        save_full_model=not training_args.use_lora,
        history_frames=training_args.history_frames,
        grid_size=training_args.grid_size,
    )

    # === 保存 LoRA 权重（FSDP 安全版本）===
    if training_args.use_lora:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        # Long temporal-intent runs were repeatedly OOM-killed during save because
        # FULL_STATE_DICT gathers the entire 7B model on CPU before we filter out the
        # tiny LoRA/intent subsets we actually need. Instead, temporarily summon full
        # params on rank0 and only copy the small adapter/intent tensors to CPU.
        with FSDP.summon_full_params(train_strategy.vlm, writeback=False, rank0_only=True):
            if overwatch.is_rank_zero():
                lora_save_path = run_dir / "lora_weights"
                fsdp_wrapped_model = train_strategy.vlm
                peft_model = fsdp_wrapped_model.module if hasattr(fsdp_wrapped_model, "module") else fsdp_wrapped_model
                base_vlm = train_strategy._unwrap_vlm(fsdp_wrapped_model)

                lora_state_dict = {
                    key: param.detach().cpu().clone()
                    for key, param in peft_model.named_parameters()
                    if (
                        "lora_A." in key
                        or "lora_B." in key
                        or "lora_embedding_A" in key
                        or "lora_embedding_B" in key
                    )
                }
                peft_model.save_pretrained(lora_save_path, state_dict=lora_state_dict)

                # Keep the legacy intent_head export for existing eval tooling.
                intent_head_state = {
                    key.split("intent_head.", 1)[1]: param.detach().cpu().clone()
                    for key, param in base_vlm.named_parameters()
                    if key.startswith("intent_head.")
                }
                if intent_head_state:
                    torch.save(intent_head_state, run_dir / "intent_head.pt")

                event_head_state = {
                    key.split("event_head.", 1)[1]: param.detach().cpu().clone()
                    for key, param in base_vlm.named_parameters()
                    if key.startswith("event_head.")
                }
                if event_head_state:
                    torch.save(event_head_state, run_dir / "event_head.pt")

                # Save the temporal visual branch separately so future intent-only
                # inference/debug tooling can reconstruct the full auxiliary branch.
                intent_visual_state = {
                    key.split("intent_visual_mlp.", 1)[1]: param.detach().cpu().clone()
                    for key, param in base_vlm.named_parameters()
                    if key.startswith("intent_visual_mlp.")
                }
                if intent_visual_state:
                    torch.save(intent_visual_state, run_dir / "intent_visual_mlp.pt")

                overwatch.info(f"LoRA weights saved to {lora_save_path}")

        dist.barrier()
    # ===========================

    metrics.finalize()
    dist.barrier()
    dist.destroy_process_group()
    

if __name__ == '__main__':
    parser = transformers.HfArgumentParser(
        (DataArguments, TrainingArguments))
    data_args, training_args = parser.parse_args_into_dataclasses()
    main(data_args, training_args)
