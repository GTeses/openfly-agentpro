"""
prismatic.py

PyTorch Module defining a PrismaticVLM, our general interface for defining the various different VLMs in our work.

Notes:
    - For now, we don't subclass `transformers.PretrainedModel` (or CausalLM). Instead, we assume a very limited subset
      of the {Model}ForCausalLM API that enables dispatch to the underlying LLM's `generate` utilities (feeding inputs
      through our custom projection shim).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type, Union
import torch
import os
import numpy as np
from PIL import Image
import torch.nn as nn
from torch.distributed.fsdp.wrap import _module_wrap_policy, _or_policy

from transformers import GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from model.llm_backbone import LLaMa2LLMBackbone
from model.vision_backbone import DinoSigLIPViTBackbone, DinoSigLIPImageTransform
from model.overwatch import initialize_overwatch


from model.base_prompter import PromptBuilder

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)


# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100



class FusedMLPProjector(nn.Module):
    def __init__(self, fused_vision_dim: int, llm_dim: int, mlp_type: str = "fused-gelu-mlp") -> None:
        super().__init__()
        self.initial_projection_dim = fused_vision_dim * 4
        if mlp_type == "fused-gelu-mlp":
            self.projector = nn.Sequential(
                nn.Linear(fused_vision_dim, self.initial_projection_dim, bias=True),
                nn.GELU(),
                nn.Linear(self.initial_projection_dim, llm_dim, bias=True),
                nn.GELU(),
                nn.Linear(llm_dim, llm_dim, bias=True),
            )
        else:
            raise ValueError(f"Fused Projector with `{mlp_type = }` is not supported!")

    def forward(self, fused_img_patches: torch.Tensor) -> torch.Tensor:
        return self.projector(fused_img_patches)

class VLM(nn.Module, GenerationMixin, ABC):
    def __init__(
        self,
        model_family: str,
        model_id: str,
        vision_backbone: DinoSigLIPViTBackbone,
        llm_backbone: LLaMa2LLMBackbone,
        enable_mixed_precision_training: bool = True,
    ) -> None:
        super().__init__()
        self.model_family, self.model_id = model_family, model_id
        self.vision_backbone, self.llm_backbone = vision_backbone, llm_backbone
        self.enable_mixed_precision_training = enable_mixed_precision_training

        # Instance Attributes for a generic VLM
        self.all_module_keys, self.trainable_module_keys = None, None

        # === GenerationMixin Expected Attributes =>> *DO NOT MODIFY* ===
        self.generation_config = self.llm_backbone.llm.generation_config
        self.main_input_name = "input_ids"

    @property
    def device(self) -> torch.device:
        """Borrowed from `transformers.modeling_utils.py` -- checks parameter device; assumes model on *ONE* device!"""
        return next(self.parameters()).device

    @classmethod
    @abstractmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: Path,
        model_family: str,
        model_id: str,
        vision_backbone: DinoSigLIPViTBackbone,
        llm_backbone: LLaMa2LLMBackbone,
        **kwargs: str,
    ) -> VLM: ...

    @abstractmethod
    def get_prompt_builder(self, system_prompt: Optional[str] = None) -> PromptBuilder: ...

    @abstractmethod
    def freeze_backbones(self, stage: str) -> None: ...

    @abstractmethod
    def load_from_checkpoint(self, stage: str, run_dir: Path, pretrained_checkpoint: Optional[Path] = None) -> None: ...

    @abstractmethod
    def get_fsdp_wrapping_policy(self) -> Callable: ...

    @abstractmethod
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        intent_positions: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        multimodal_indices: Optional[torch.LongTensor] = None,
    ) -> CausalLMOutputWithPast: ...

    # === GenerationMixin Expected Properties & Methods (DO NOT MODIFY) ===
    @staticmethod
    def can_generate() -> bool:
        return True

    @property
    def config(self) -> PretrainedConfig:
        return self.llm_backbone.llm.config

    # => Beam Search Utility
    def _reorder_cache(self, past_key_values, beam_idx):
        return self.llm_backbone.llm._reorder_cache(past_key_values, beam_idx)

    def _locate_intent_head(self):
        visited = set()
        stack = [self]
        while stack:
            current = stack.pop()
            obj_id = id(current)
            if obj_id in visited:
                continue
            visited.add(obj_id)

            direct_head = current.__dict__.get("intent_head", None)
            if direct_head is not None:
                return direct_head

            modules = current.__dict__.get("_modules", {})
            if isinstance(modules, dict) and "intent_head" in modules:
                return modules["intent_head"]

            for attr in ("module", "model", "base_model"):
                target = getattr(current, attr, None)
                if target is not None:
                    stack.append(target)
        return None


class PrismaticVLM(VLM):
    def __init__(
        self,
        model_id: str,
        vision_backbone: DinoSigLIPViTBackbone,
        llm_backbone: LLaMa2LLMBackbone,
        enable_mixed_precision_training: bool = True,
        arch_specifier: str = "gelu-mlp",
        **kwargs,
    ) -> None:
        super().__init__(
            "prismatic",
            model_id,
            vision_backbone,
            llm_backbone,
            enable_mixed_precision_training=enable_mixed_precision_training,
        )

        # Set Weight Initialization Seed for Projector Consistency
        torch.manual_seed(vision_backbone.embed_dim)

        # Initialize Projection (Adapter) based on `arch_specifier`
        self.arch_specifier = arch_specifier
        self.projector = FusedMLPProjector(vision_backbone.embed_dim, llm_backbone.embed_dim)

        # Trackers
        self.vision_backbone_requires_grad = False

        # Set Module Keys =>> used in Checkpoint Saving / Model Loading
        self.all_module_keys = ["vision_backbone", "llm_backbone", "projector"]
        self.trainable_module_keys = []

        # === Generation Utilities ===
        #   => For computing likelihoods --> get tokens corresponding to "True", "False" and "Yes", "No"
        self.string2idx = {}
        for trigger_string in ["True", "False", "Yes", "No"] + [chr(ord("A") + i) for i in range(26)]:
            token_idx_list = self.llm_backbone.tokenizer.encode(trigger_string, add_special_tokens=False)
            assert len(token_idx_list) == 1, f'String "{trigger_string}" is tokenized as more than one token!'
            self.string2idx[trigger_string] = token_idx_list[0]

    @classmethod
    def from_pretrained(
            cls,
            pretrained_checkpoint: Path,
            model_id: str,
            vision_backbone: DinoSigLIPViTBackbone,
            llm_backbone: LLaMa2LLMBackbone,
            enable_mixed_precision_training: bool = True,
            arch_specifier: str = "gelu-mlp",
            freeze_weights: bool = True,
            **kwargs,
    ) -> PrismaticVLM:
        """Initialize a PrismaticVLM from a pretrained checkpoint, freezing all weights, tailored for inference."""
        vlm = cls(
            model_id,
            vision_backbone,
            llm_backbone,
            enable_mixed_precision_training=enable_mixed_precision_training,
            arch_specifier=arch_specifier,
            **kwargs,
        )

        ckpt_path = Path(pretrained_checkpoint)

        if ckpt_path.is_dir():
            # === 情况 A：Safetensors 文件夹模式 (OpenFly / OpenVLA 下载的 HF 格式) ===
            from safetensors.torch import load_file as sf_load_file
            import json

            index_file = ckpt_path / "model.safetensors.index.json"
            flat_state_dict = {}

            if index_file.exists():
                with open(index_file, "r") as f:
                    index_data = json.load(f)
                weight_files = set(index_data["weight_map"].values())

                overwatch.info("Loading Safetensors directory...", ctx_level=1)
                for w_file in weight_files:
                    shard_dict = sf_load_file(ckpt_path / w_file)
                    flat_state_dict.update(shard_dict)
            else:
                if (ckpt_path / "model.safetensors").exists():
                    flat_state_dict = sf_load_file(ckpt_path / "model.safetensors")
                else:
                    raise ValueError(f"No valid index.json or model.safetensors found in {ckpt_path}")

            # 🔥 【核心修复：字典整形】把 HF 的扁平结构转化为 Prismatic 期望的嵌套结构
            model_state_dict = {"vision_backbone": {}, "projector": {}, "llm_backbone": {}}
            for k, v in flat_state_dict.items():
                if k.startswith("vision_backbone."):
                    model_state_dict["vision_backbone"][k.replace("vision_backbone.", "", 1)] = v
                elif k.startswith("projector."):
                    model_state_dict["projector"][k.replace("projector.", "", 1)] = v
                elif k.startswith("language_model."):
                    # HF 格式前缀是 language_model，而底层代码期望是 llm
                    new_k = k.replace("language_model.", "llm.", 1)
                    model_state_dict["llm_backbone"][new_k] = v
                # 兼容其他可能的命名规则
                elif k.startswith("vision_model."):
                    model_state_dict["vision_backbone"][k.replace("vision_model.", "", 1)] = v
                elif k.startswith("multimodal_projector."):
                    model_state_dict["projector"][k.replace("multimodal_projector.", "", 1)] = v

        else:
            # === 情况 B：PyTorch .pt 单文件模式 ===
            raw_ckpt = torch.load(ckpt_path, map_location="cpu")
            if isinstance(raw_ckpt, dict) and "model" in raw_ckpt:
                model_state_dict = raw_ckpt["model"]
            else:
                model_state_dict = raw_ckpt

        # 再次验证结构完整性
        assert "projector" in model_state_dict and "llm_backbone" in model_state_dict, \
            f"Critical Error: State dict must contain 'projector' and 'llm_backbone'. Found keys: {list(model_state_dict.keys())}"

        # 🚀 恢复正常的权重加载
        # vlm.projector.load_state_dict(model_state_dict["projector"])
        # vlm.llm_backbone.load_state_dict(model_state_dict["llm_backbone"])
        # if "vision_backbone" in model_state_dict:
        #     vlm.vision_backbone.load_state_dict(model_state_dict["vision_backbone"])
        # === 【新增修复】：将 HF 的 fc1/2/3 翻译为 PyTorch Sequential 的 0/2/4 ===
        projector_sd = model_state_dict["projector"]
        keys_to_rename = list(projector_sd.keys())
        for k in keys_to_rename:
            if k.startswith("fc1."):
                projector_sd[k.replace("fc1.", "projector.0.")] = projector_sd.pop(k)
            elif k.startswith("fc2."):
                projector_sd[k.replace("fc2.", "projector.2.")] = projector_sd.pop(k)
            elif k.startswith("fc3."):
                projector_sd[k.replace("fc3.", "projector.4.")] = projector_sd.pop(k)
        # =========================================================
        # === 👇【这一步的新增修复】：翻译 Vision Backbone 的名字 👇 ===
        if "vision_backbone" in model_state_dict:
            vision_sd = model_state_dict["vision_backbone"]
            keys_to_rename_vis = list(vision_sd.keys())
            for k in keys_to_rename_vis:
                new_k = k

                # 兼容多套历史命名：
                # 1. HF/OpenVLA 风格：dino_model.* / siglip_model.*
                # 2. 旧本地风格：featurizer.* / fused_featurizer.*
                if new_k.startswith("dino_model."):
                    new_k = new_k.replace("dino_model.", "dino_featurizer.", 1)
                elif new_k.startswith("siglip_model.vision_model."):
                    new_k = new_k.replace("siglip_model.vision_model.", "siglip_featurizer.", 1)
                elif new_k.startswith("siglip_model."):
                    new_k = new_k.replace("siglip_model.", "siglip_featurizer.", 1)
                elif new_k.startswith("featurizer."):
                    new_k = new_k.replace("featurizer.", "dino_featurizer.", 1)
                elif new_k.startswith("fused_featurizer."):
                    new_k = new_k.replace("fused_featurizer.", "siglip_featurizer.", 1)

                # 老 checkpoint 里的 LayerScale 参数名是 `scale_factor`，当前 timm 版本期望 `gamma`。
                new_k = new_k.replace(".ls1.scale_factor", ".ls1.gamma")
                new_k = new_k.replace(".ls2.scale_factor", ".ls2.gamma")

                if new_k != k:
                    vision_sd[new_k] = vision_sd.pop(k)
        # =============================================================================
        # 🚀 恢复正常的权重加载
        vlm.projector.load_state_dict(projector_sd)
        vlm.llm_backbone.load_state_dict(model_state_dict["llm_backbone"])
        if "vision_backbone" in model_state_dict:
            vlm.vision_backbone.load_state_dict(model_state_dict["vision_backbone"])

        # Freeze Weights
        if freeze_weights:
            vlm.requires_grad_(False)
            vlm.eval()

        return vlm
    # def from_pretrained(
    #     cls,
    #     pretrained_checkpoint: Path,
    #     model_id: str,
    #     vision_backbone: DinoSigLIPViTBackbone,
    #     llm_backbone: LLaMa2LLMBackbone,
    #     enable_mixed_precision_training: bool = True,
    #     arch_specifier: str = "gelu-mlp",
    #     freeze_weights: bool = True,
    #     **kwargs,
    # ) -> PrismaticVLM:
    #     """Initialize a PrismaticVLM from a pretrained checkpoint, freezing all weights, tailored for inference."""
    #     vlm = cls(
    #         model_id,
    #         vision_backbone,
    #         llm_backbone,
    #         enable_mixed_precision_training=enable_mixed_precision_training,
    #         arch_specifier=arch_specifier,
    #         **kwargs,
    #     )
    #
    #     # # Load from Checkpoint (Custom --> should load both *projector* and *llm* weights)
    #     # model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")["model"]
    #     # assert (
    #     #     "projector" in model_state_dict and "llm_backbone" in model_state_dict
    #     # ), "PrismaticVLM `from_pretrained` expects checkpoint with keys for `projector` AND `llm_backbone`!"
    #     # === 替换为 ===
    #     # === 【新增：支持多种加载方式，包括 .pt 文件和 .safetensors 目录】===
    #     ckpt_path = Path(pretrained_checkpoint)
    #
    #     if ckpt_path.is_dir():
    #         # === 情况 A：Safetensors 文件夹模式 (OpenFly / OpenVLA 下载的 HF 格式) ===
    #         from safetensors import safe_open
    #         from safetensors.torch import load_file as sf_load_file
    #         import json
    #
    #         index_file = ckpt_path / "model.safetensors.index.json"
    #         model_state_dict = {}
    #
    #         if index_file.exists():
    #             # 读取索引文件，获取所有分片文件名
    #             with open(index_file, "r") as f:
    #                 index_data = json.load(f)
    #
    #             weight_files = set(index_data["weight_map"].values())
    #
    #             # 逐个加载分片并拼接到统一字典
    #             overwatch.info("Loading Safetensors directory...", ctx_level=1)
    #             for w_file in weight_files:
    #                 shard_dict = sf_load_file(ckpt_path / w_file)
    #                 model_state_dict.update(shard_dict)
    #         else:
    #             # 如果只有一个 model.safetensors 文件，直接加载
    #             if (ckpt_path / "model.safetensors").exists():
    #                 model_state_dict = sf_load_file(ckpt_path / "model.safetensors")
    #             else:
    #                 raise ValueError(f"No valid index.json or model.safetensors found in {ckpt_path}")
    #
    #         # 🔥 关键修复：适配 Prismatic 的加载逻辑
    #         # OpenFly/Safetensors 格式通常直接就是 {vision_backbone:..., llm_backbone:..., projector:..., ...}
    #         # 所以不需要再解包 ["model"] 这个嵌套字典
    #
    #         # 检查是否已经是扁平化的正确结构
    #         if not ("projector" in model_state_dict and "llm_backbone" in model_state_dict):
    #             # 如果是旧式嵌套结构 {"model": {...}}，则提取
    #             if "model" in model_state_dict:
    #                 model_state_dict = model_state_dict["model"]
    #                 # 验证提取后的结构
    #                 assert (
    #                         "projector" in model_state_dict and "llm_backbone" in model_state_dict
    #                 ), "Extracted state dict missing 'projector' OR 'llm_backbone' keys!"
    #
    #     else:
    #         # === 情况 B：PyTorch .pt 单文件模式 (OpenFLY 官方 train.sh 风格) ===
    #         raw_ckpt = torch.load(ckpt_path, map_location="cpu")
    #         if isinstance(raw_ckpt, dict) and "model" in raw_ckpt:
    #             model_state_dict = raw_ckpt["model"]
    #         else:
    #             model_state_dict = raw_ckpt
    #
    #     # 最后再次验证结构完整性
    #     assert "projector" in model_state_dict and "llm_backbone" in model_state_dict, \
    #         f"Critical Error: State dict must contain 'projector' and 'llm_backbone'. Found keys: {list(model_state_dict.keys())}"
    #
    #     # vlm.projector.load_state_dict(model_state_dict["projector"])
    #     #vlm.llm_backbone.load_state_dict(model_state_dict["llm_backbone"])
    #
    #     if "vision_backbone" in model_state_dict.keys():
    #         vlm.vision_backbone.load_state_dict(model_state_dict["vision_backbone"])
    #
    #     # Freeze Weights
    #     if freeze_weights:
    #         vlm.requires_grad_(False)
    #         vlm.eval()
    #
    #     return vlm

    def get_prompt_builder(self, system_prompt: Optional[str] = None) -> PromptBuilder:
        prompt_initializer: Type[PromptBuilder] = self.llm_backbone.prompt_builder_fn
        return prompt_initializer(self.model_family, system_prompt=system_prompt)

    def freeze_backbones(self, stage: str) -> None:
        """
        This function sets `requires_grad_` on each of the component modules explicitly, depending on stage.

        We support two separate stages --> "align" and "finetune".
            => "align" --> vision_backbone*, llm_backbone* are frozen; only the `projector` is trained.
            => "finetune" --> vision_backbone* is frozen; both `projector` and `llm_backbone` are trained.

        :param stage: Pretraining stage in < "align" | "finetune" | "full-finetune" | "vla-train" | "vla-full-train" >
        """
        if stage == "align":
            self.vision_backbone.requires_grad_(False)
            self.llm_backbone.requires_grad_(False)
            self.projector.requires_grad_(True)

            # Add to `self.trainable_module_keys`
            self.trainable_module_keys = ["projector"]

            # Update Trackers
            self.vision_backbone_requires_grad = False

        elif stage in {"finetune", "vla-train"}:
            self.vision_backbone.requires_grad_(False)
            self.llm_backbone.requires_grad_(True)
            self.projector.requires_grad_(True)

            # Add to `self.trainable_module_keys`
            self.trainable_module_keys = ["projector", "llm_backbone"]

            # Update Trackers
            self.vision_backbone_requires_grad = False

        elif stage in {"full-finetune", "vla-full-train"}:
            self.vision_backbone.dtype = torch.float32
            self.vision_backbone.requires_grad_(True)
            self.llm_backbone.requires_grad_(True)
            self.projector.requires_grad_(True)

            # Add to `self.trainable_module_keys`
            self.trainable_module_keys = ["vision_backbone", "projector", "llm_backbone"]

            # Update Trackers
            self.vision_backbone_requires_grad = True

        elif stage in {"last-layer-finetune", "vla-last-layer-train"}:
            self.vision_backbone.requires_grad_(False)
            self.projector.requires_grad_(False)
            self.llm_backbone.requires_grad_(False)

            # Unfreeze final LLM layer
            for module in self.llm_backbone.last_layer_finetune_modules:
                module.requires_grad_(True)

            # Add to `self.trainable_module_keys`
            self.trainable_module_keys = ["llm_backbone"]

            # Update Trackers
            self.vision_backbone_requires_grad = False

        elif stage in {"vla-sandwich-train"}:
            self.vision_backbone.dtype = torch.float32
            self.vision_backbone.requires_grad_(True)
            self.projector.requires_grad_(True)
            self.llm_backbone.requires_grad_(False)

            # Unfreeze final LLM layer
            for module in self.llm_backbone.last_layer_finetune_modules:
                module.requires_grad_(True)

            # Add to `self.trainable_module_keys`
            self.trainable_module_keys = ["vision_backbone", "projector", "llm_backbone"]

            # Update Trackers
            self.vision_backbone_requires_grad = True

        else:
            raise ValueError(f"Stage `{stage}` is not supported for LLaVa! Try < align | finetune >")

        overwatch.debug("##################################################")
        overwatch.debug("#####      Trainable Network Parameters:     #####")
        overwatch.debug("##################################################")
        for name, param in self.named_parameters():
            if param.requires_grad:
                overwatch.debug(name)

    def load_from_checkpoint(self, stage: str, run_dir: Path, pretrained_checkpoint: Optional[Path] = None) -> None:
        """Load weights from checkpoint (if required by the given stage)."""
        assert stage in {"align", "finetune", "full-finetune"}, f"Stage {stage} is not supported!"

        # If we're running a `no-align` architecture, we're good!
        if self.arch_specifier.startswith("no-align"):
            overwatch.info(
                f"PrismaticVLM with `{self.arch_specifier = }` does not require pretrained weights!", ctx_level=1
            )
            return

        # Otherwise, handle stage-specific logic!
        if stage == "align":
            overwatch.info("Stage `align` does not require pretrained weights =>> Starting Training", ctx_level=1)
            return

        # Otherwise, load from `pretrained_checkpoint` or match on `run_dir` (s/+stage-finetune/+stage-align/g)
        overwatch.info("Stage `finetune` requires `align` pretrained weights", ctx_level=1)

        # Config specifies path to a checkpoint to load
        if pretrained_checkpoint is not None:
            overwatch.info(f"Loading from Provided Checkpoint `{pretrained_checkpoint}`", ctx_level=1)
            model_state_dict = torch.load(pretrained_checkpoint)["model"]
            self.projector.load_state_dict(model_state_dict["projector"])
            return

        # [Contract] If no `pretrained_checkpoint`, assume `align` lives in the run directory; string substitution!
        model, scale, _, seed = run_dir.name.split("+")
        align_dirs = [
            d
            for d in run_dir.parent.iterdir()
            if (d.name.startswith(f"{model}+{scale}") and d.name.endswith(f"+stage-align+{seed}"))
        ]
        assert len(align_dirs) == 1, "Multiple or No Valid Pretrained Directories Exist -- Double Check `runs`!"
        if (pretrained_checkpoint := (align_dirs[0] / "checkpoints" / "latest-checkpoint.pt")).exists():
            overwatch.info(f"Loading from Discovered Checkpoint `{pretrained_checkpoint}`", ctx_level=1)
            model_state_dict = torch.load(pretrained_checkpoint)["model"]
            self.projector.load_state_dict(model_state_dict["projector"])
        else:
            raise ValueError(f"Could not find valid `align` checkpoint at {pretrained_checkpoint}!")

    def get_fsdp_wrapping_policy(self) -> Callable:
        """Return an FSDP _or_policy over the policies returned by each individual backbone (and our VLM policy)."""
        vision_fsdp_wrapping_policy = self.vision_backbone.get_fsdp_wrapping_policy()
        llm_fsdp_wrapping_policy = self.llm_backbone.get_fsdp_wrapping_policy()

        # Get Prismatic Wrapping Policy =>> just a module wrapping policy around `self.projector`
        prismatic_fsdp_wrapping_policy = partial(
            _module_wrap_policy,
            module_classes={FusedMLPProjector},
        )

        # Return union (_or_) over constituent policies
        #   => Note: there is *not* a fall-through policy; any module that isn't covered by the above constituents will
        #            automatically be folded into the root VLM FSDP instance.
        return partial(
            _or_policy,
            policies=[
                vision_fsdp_wrapping_policy,
                llm_fsdp_wrapping_policy,
                prismatic_fsdp_wrapping_policy,
            ],
        )

    # Note =>> We're not explicitly subclassing `PreTrainedModel` because we don't need the bloat; however, `forward()`
    #          *must* match the signature of a `{Model}ForCausalLM` so that we can inherit from `GenerationMixin`

    # ruff: noqa: C901
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        intent_positions: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        multimodal_indices: Optional[torch.LongTensor] = None,
    ) -> CausalLMOutputWithPast:
        """Run a forward pass through the VLM, returning a CausalLMOutputWithPast instance (contains loss)."""

        # Handle Inference (leverage cache, short-circuit on just LLM forward)
        if input_ids.shape[1] == 1 and past_key_values is not None:
            # We're leveraging the cache, so just redirect to `self.llm_backbone` with `input_ids` and `past_key_values`
            output = self.llm_backbone(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=None,
                past_key_values=past_key_values,
                inputs_embeds=None,
                labels=None,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            return output

        elif input_ids.shape[1] == 1 or pixel_values is None:
            raise RuntimeError("Invalid `forward()` call!")

        # Handle Multimodal Indices is None --> pretend like the batch is fully multimodal (always image + text)!
        if multimodal_indices is None:
            multimodal_indices = torch.arange(len(input_ids), dtype=torch.long, device=input_ids.device)

        # Handle Multimodal Indices is Empty (len == 0) --> simple unimodal forward
        elif len(multimodal_indices) == 0:
            return self.llm_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=None,
                past_key_values=past_key_values,
                inputs_embeds=None,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

                
        """ TODO 
            1. add a image token in the front of img_tokens 
            2. parse the [image_2], [image_3] into the dict, and add to the pixel_values
            3. traverse the vit of pixel_values
            4. max pooling the patch_features from 16*16 -> 4*4
        """
        
        # Run Visual Feature Extraction
        with torch.set_grad_enabled(self.vision_backbone_requires_grad):
            if isinstance(pixel_values, dict):
                patch_features = self.vision_backbone({k: pixel_values[k][multimodal_indices] for k in pixel_values})
            else:
                patch_features = self.vision_backbone(pixel_values[multimodal_indices])

        # Projection Logic :: [bsz, num_patches, llm_embed_dim] =>> num_patches = (2 *) (256 + 1) for ViT-L + CLS    
        
        projected_patch_embedding = []
        for idx, patch_feature in enumerate(patch_features):
            projected_patch_embedding.append(self.projector(patch_feature))

        # Build an intent-only temporal signal from the three already-separated visual frames.
        # This does not alter the main action-token path: we only expose the summary to the
        # auxiliary intent branch later in `model/strategy.py`.
        intent_visual_inputs = None
        if len(projected_patch_embedding) >= 3:
            z_cur = projected_patch_embedding[0].mean(dim=1)
            z_h1 = projected_patch_embedding[1].mean(dim=1)
            z_h2 = projected_patch_embedding[2].mean(dim=1)
            z_hist = 0.5 * (z_h1 + z_h2)
            z_delta = z_cur - z_hist
            intent_visual_inputs = torch.cat([z_cur, z_hist, z_delta], dim=-1)
        
        projected_patch_embeddings = torch.cat(projected_patch_embedding[::-1], dim=1)
        projected_patch_attention_mask = None
        
        if attention_mask is not None:
            projected_patch_attention_mask = torch.full(
                (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
                True,
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )

        input_embeddings = self.llm_backbone.embed_input_ids(input_ids)
        # torch.Size([16, 56, 4096])
        
        # Build Multimodal Embeddings (and build resulting attention mask)
        multimodal_embeddings = torch.cat(
            [
                input_embeddings[multimodal_indices, :1, :],
                projected_patch_embeddings,
                input_embeddings[multimodal_indices, 1:, :],
            ],
            dim=1,
        )

        multimodal_attention_mask = None
        if attention_mask is not None:
            multimodal_attention_mask = torch.cat(
                [
                    attention_mask[multimodal_indices, :1],
                    projected_patch_attention_mask,
                    attention_mask[multimodal_indices, 1:],
                ],
                dim=1,
            )


        # [Contract] We assume the first token of `labels` (associated with <BOS>) is already marked as "IGNORE"
        #   => We'll ignore the per-token outputs for each of the patch embeddings as well!
        multimodal_labels = None
        if labels is not None:
            projected_patch_labels = torch.full(
                (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
                IGNORE_INDEX,
                dtype=labels.dtype,
                device=labels.device,
            )
            multimodal_labels = torch.cat(
                [labels[multimodal_indices, :1], projected_patch_labels, labels[multimodal_indices, 1:]], dim=1
            )

        # === Add Unimodal Handling ===

        # Create Fused Embeddings, Attention Mask, and Labels by Merging with "unimodal" Inputs (if applicable)
        unimodal_indices = torch.tensor(
            [idx for idx in range(len(input_ids)) if idx not in multimodal_indices],
            dtype=torch.long,
            device=multimodal_indices.device,
        )

        # No "unimodal" data --> Fused == Multimodal
        if len(unimodal_indices) == 0:
            fused_embeddings = multimodal_embeddings
            fused_attention_mask = multimodal_attention_mask
            fused_labels = multimodal_labels
            fused_intent_visual_inputs = intent_visual_inputs

        else:
            # Otherwise --> Merge w/ unimodal data

            # This doesn't matter --> but in the "normal" case this is the embedding of the <PAD> token
            #   => NOTE :: Verified that `zeros/randn/empty/<PAD> embedding` all return the same result!
            unimodal_embeddings_pad = torch.zeros(
                (len(unimodal_indices), projected_patch_embeddings.shape[1], input_embeddings.shape[2]),
                dtype=input_embeddings.dtype,
                device=input_embeddings.device,
            )
            unimodal_attention_pad = torch.full(
                (len(unimodal_indices), projected_patch_embeddings.shape[1]),
                False,
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            unimodal_labels_pad = torch.full(
                (len(unimodal_indices), projected_patch_embeddings.shape[1]),
                IGNORE_INDEX,
                dtype=labels.dtype,
                device=labels.device,
            )

            unimodal_embeddings = torch.cat([input_embeddings[unimodal_indices], unimodal_embeddings_pad], dim=1)
            unimodal_attention_mask = torch.cat([attention_mask[unimodal_indices], unimodal_attention_pad], dim=1)
            unimodal_labels = torch.cat([labels[unimodal_indices], unimodal_labels_pad], dim=1)

            if intent_visual_inputs is not None:
                unimodal_intent_visual_pad = torch.zeros(
                    (len(unimodal_indices), intent_visual_inputs.shape[1]),
                    dtype=intent_visual_inputs.dtype,
                    device=intent_visual_inputs.device,
                )
                fused_intent_visual_inputs = torch.vstack([intent_visual_inputs, unimodal_intent_visual_pad])
            else:
                fused_intent_visual_inputs = None

            # Create "Fused" Tensors by Stacking Multimodal & Unimodal
            fused_embeddings = torch.vstack([multimodal_embeddings, unimodal_embeddings])
            fused_attention_mask = torch.vstack([multimodal_attention_mask, unimodal_attention_mask])
            fused_labels = torch.vstack([multimodal_labels, unimodal_labels])
        # Run LLM Forward --> returns CausalLMOutputWithPast!
        llm_output = self.llm_backbone(
            input_ids=None,
            attention_mask=fused_attention_mask,
            position_ids=None,
            past_key_values=past_key_values,
            inputs_embeds=fused_embeddings,
            labels=fused_labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # Intent auxiliary supervision is computed in `model/strategy.py` from the shared hidden states.
        # Keep the forward path here side-effect free to avoid PEFT/FSDP wrapper/device issues.
        has_intent_positions = intent_positions is not None
        has_hidden_states = hasattr(llm_output, "hidden_states") and llm_output.hidden_states is not None
        llm_output._intent_has_positions = has_intent_positions
        llm_output._intent_has_head = False
        llm_output._intent_has_hidden_states = has_hidden_states
        llm_output._intent_branch_ran = False
        llm_output._intent_visual_inputs = fused_intent_visual_inputs
        try:
            llm_output["_intent_has_positions"] = has_intent_positions
            llm_output["_intent_has_head"] = False
            llm_output["_intent_has_hidden_states"] = has_hidden_states
            llm_output["_intent_branch_ran"] = False
            llm_output["_intent_visual_inputs"] = fused_intent_visual_inputs
        except Exception:
            pass

        return llm_output

    # === GenerationMixin Methods ===
    #   => Note: The following methods override the functionality of `transformers.GenerationMixin`; these expect the
    #            contract in each of the function signatures, and also expect our `forward` function to roughly take
    #            the same arguments as the underlying LLM (see `LlamaModelForCausalLM` as an example)

    def prepare_inputs_for_generation(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        **kwargs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Borrowed from `LlamaForCausalLM` --> in general, just handles caching logic during generation."""
        if past_key_values:
            input_ids = input_ids[:, -1:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        # Make sure `pixel_values` are preserved in `model_inputs`
        model_inputs.update(
            {
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
            }
        )

        return model_inputs

    @torch.inference_mode()
    def generate_batch(
        self,
        pixel_values: Union[torch.Tensor, Dict[str, torch.Tensor]],
        texts: List[str],
        return_string_probabilities: Optional[List[str]] = None,
        **kwargs: str,
    ) -> Union[List[str], List[List[float]]]:
        # For now, only support generation with a batch size of 1 for simplicity
        tokenizer = self.llm_backbone.tokenizer

        # Prepare Inputs
        batch_input_ids = [
            tokenizer(text, truncation=True, return_tensors="pt").input_ids.to(self.device) for text in texts
        ]
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(self.device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(self.device) for k, v in pixel_values.items()}
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        # Create Output Lists
        gen_texts, gen_probabilities = [], []

        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.llm_backbone.half_precision_dtype
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=self.enable_mixed_precision_training):
            for idx, input_ids in enumerate(batch_input_ids):
                if isinstance(pixel_values, torch.Tensor):
                    pixel_values = pixel_values[idx]
                elif isinstance(pixel_values, dict):
                    pixel_values = {k: pixel_values[k][idx] for k in pixel_values}
                else:
                    raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

                # Handle `return_string_probabilities`
                if return_string_probabilities is None:
                    full_out_ids = super().generate(input_ids=input_ids, pixel_values=pixel_values, **kwargs)
                    gen_ids = full_out_ids[0, input_ids.shape[1] :]

                    # Decode `gen_ids` and strip any <EOS> tokens
                    gen_texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

                else:
                    full_out_dict = super().generate(
                        input_ids=input_ids,
                        pixel_values=pixel_values,
                        output_scores=True,
                        return_dict_in_generate=True,
                        **kwargs,
                    )

                    # Generation pattern should usually be [TOKEN] <EOS> for True/False and Yes/No Generations
                    gen_ids = full_out_dict.sequences[0, input_ids.shape[1] :]

                    # [Debug] Verify that the first token generated is in `self.string2idx.values()`
                    # assert gen_ids[0] in self.string2idx.values(), "Generated ID not in mapping!"

                    # Decode `gen_ids` and strip any <EOS> tokens
                    gen_texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

                    # Get all token probabilities --> softmax over logits
                    token_probs = torch.softmax(full_out_dict.scores[0][0], dim=0)

                    # Get *normalized* probabilities for all values in `return_token_probabilities`
                    slice_idxs = torch.tensor([self.string2idx[s] for s in return_string_probabilities])
                    string_probs_unnormalized = token_probs[slice_idxs]
                    string_probs = string_probs_unnormalized / string_probs_unnormalized.sum()
                    gen_probabilities.append(string_probs.cpu().numpy().tolist())

        return gen_texts if return_string_probabilities is None else gen_probabilities

    @torch.inference_mode()
    def generate(self, image: Image, prompt_text: str, **kwargs: str) -> str:
        # For now, only support generation with a batch size of 1 for simplicity
        image_transform, tokenizer = self.vision_backbone.image_transform, self.llm_backbone.tokenizer

        # Prepare Inputs
        input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(self.device)
        pixel_values = image_transform(image)
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(self.device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(self.device) for k, v in pixel_values.items()}
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.llm_backbone.half_precision_dtype
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=self.enable_mixed_precision_training):
            # fmt: off
            generated_ids = super().generate(
                input_ids=input_ids,            # Shape: [1, seq]
                pixel_values=pixel_values,      # Shape: [1, 3, res, res] or Dict[str, Shape[1, 3, res, res]]
                **kwargs
            )
            # fmt: on

        generated_text = tokenizer.decode(generated_ids[0, input_ids.shape[1] :], skip_special_tokens=True).strip()

        return generated_text
