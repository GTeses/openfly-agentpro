# =============== 必须加在第 1 行 ===============
import os
import sys
import tensorflow as tf
# 强行对 TensorFlow 隐藏 GPU，防止它和 PyTorch 抢显存并触发 XLA 编译错误
tf.config.set_visible_devices([], 'GPU')
# 添加项目根目录到 Python 搜索路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# =============================================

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
    # === 【修复】初始化分布式进程组（FSDP 需要，torchrun 会自动初始化，直接 python 需要手动初始化）===
    # torchrun 启动时会自动设置 RANK, WORLD_SIZE, LOCAL_RANK 等环境变量
    # 如果这些变量不存在（直接 python 启动），则设置默认值
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"
    if "RANK" not in os.environ:
        os.environ["RANK"] = os.environ["LOCAL_RANK"]
    if "WORLD_SIZE" not in os.environ:
        os.environ["WORLD_SIZE"] = str(training_args.expected_world_size)
    if "MASTER_ADDR" not in os.environ:
        import socket
        os.environ.setdefault("MASTER_ADDR", socket.gethostname())
    if "MASTER_PORT" not in os.environ:
        os.environ.setdefault("MASTER_PORT", "29500")

    # 初始化分布式进程组（如果尚未初始化）
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    # ========================================

    # Initialize Overwatch
    overwatch = initialize_overwatch(__name__)
    device_id = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    run_id = (
        f"n{training_args.expected_world_size // 8}+b{training_args.per_device_batch_size}+x{training_args.seed}"
    )
    worker_init_fn = None
    os.makedirs(run_dir := (data_args.run_root_dir / run_id), exist_ok=True)
    os.makedirs(data_args.run_root_dir / run_id / "checkpoints", exist_ok=True)

    # 加载模型
    model = load_vla(training_args.pretrained_checkpoint,
                     hf_token=training_args.hf_token,
                     load_for_training=True,
                     grid_size=training_args.grid_size)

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
            modules_to_save=["language_model.embed_tokens"],  # 如果需要微调 embedding
        )

        # 准备模型用于 LoRA
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)

        # 打印可训练参数
        model.print_trainable_parameters()
        overwatch.info(
            f"LoRA Config: r={training_args.lora_r}, alpha={training_args.lora_alpha}, targets={target_modules}")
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

    # 加载数据集（与修改后的 dataset.py 兼容）
    vla_dataset, action_tokenizer, collator = get_vla_dataset_and_collator(
        data_args.data_root_dir,
        data_args.data_mix,
        image_transform=model.vision_backbone.get_image_transform(),
        tokenizer=model.llm_backbone.get_tokenizer(),
        default_image_resolution=model.vision_backbone.default_image_resolution,
        shuffle_buffer_size=data_args.shuffle_buffer_size,
        image_aug=data_args.image_aug,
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
        history_frames=training_args.history_frames,
        grid_size=training_args.grid_size,
    )

    # === 【修复】FSDP 下正确的 LoRA 保存姿势 ===
    if training_args.use_lora:
        overwatch.info("Gathering FSDP weights for final LoRA save...")
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType

        # 所有人必须一起集合！设置收集策略：只收集到 CPU 上，且只给 Rank 0
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

        # 所有 Rank 共同进入上下文，执行 All-Gather 通信
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            full_state_dict = model.state_dict()

        # 收集完毕后，由 Rank 0 负责写入硬盘
        if overwatch.is_rank_zero():
            lora_save_path = run_dir / "lora_weights"
            # 剥离 FSDP 外壳
            unwrapped_model = model.module if hasattr(model, "module") else model

            # 使用 peft 的专属工具，从完整的 state_dict 中只抠出 LoRA 的权重
            from peft import get_peft_model_state_dict
            lora_state_dict = get_peft_model_state_dict(unwrapped_model, state_dict=full_state_dict)

            # 写入硬盘
            unwrapped_model.save_pretrained(lora_save_path, state_dict=lora_state_dict)
            overwatch.info(f"LoRA weights successfully saved to {lora_save_path}")

        dist.barrier()
    # ============================================

    metrics.finalize()
    dist.barrier()
    dist.destroy_process_group()
    

if __name__ == '__main__':
    parser = transformers.HfArgumentParser(
        (DataArguments, TrainingArguments))
    data_args, training_args = parser.parse_args_into_dataclasses()
    main(data_args, training_args)
