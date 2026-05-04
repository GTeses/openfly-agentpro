import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TIMM_USE_OLD_CACHE", "1")

import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from extern.hf.configuration_prismatic import OpenFlyConfig
from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def find_subseq(seq, subseq):
    if not subseq:
        return -1
    for i in range(len(seq) - len(subseq) + 1):
        if seq[i : i + len(subseq)] == subseq:
            return i
    return -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./models/openfly-agent-7b")
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--unnorm_key", default="vln")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    AutoConfig.register("openvla", OpenFlyConfig)
    AutoImageProcessor.register(OpenFlyConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenFlyConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenFlyConfig, OpenVLAForActionPrediction)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=True,
    ).to(args.device)

    if args.lora_path:
        from peft import PeftModel

        print(f"[info] merging LoRA from: {args.lora_path}")
        model = PeftModel.from_pretrained(model, args.lora_path)
        model = model.merge_and_unload()

    images = [load_image(args.image_path)] * 3
    inputs = processor(args.prompt, images).to(args.device, dtype=torch.bfloat16)
    input_ids = inputs["input_ids"]

    if not torch.all(input_ids[:, -1] == 29871):
        input_ids = torch.cat(
            (input_ids, torch.tensor([[29871]], device=input_ids.device, dtype=input_ids.dtype)),
            dim=1,
        )

    generation_output = model.generate(
        pixel_values=inputs["pixel_values"],
        input_ids=input_ids,
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
    )

    tokenizer = processor.tokenizer
    new_token_ids = generation_output[0, input_ids.shape[1] :].tolist()
    valid_token_ids = [t for t in new_token_ids if t not in [tokenizer.eos_token_id, tokenizer.pad_token_id]]

    print("=== tokenizer ===")
    print("len(tokenizer):", len(tokenizer))
    print("tokenizer.vocab_size:", tokenizer.vocab_size)
    print("pad/eos/bos:", tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id)
    for text in ["<ACT>", "<intent>", "</intent>", "<PAD>"]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        print(f"{text}: ids={ids}, decoded={tokenizer.decode(ids)}")

    print("\n=== generation ===")
    print("raw new_token_ids:", new_token_ids)
    print("decoded raw text:", tokenizer.decode(new_token_ids))
    print("decoded valid text:", tokenizer.decode(valid_token_ids))

    act_token_ids = tokenizer.encode("<ACT>", add_special_tokens=False)
    act_start_idx = find_subseq(valid_token_ids, act_token_ids)
    print("act_token_ids:", act_token_ids)
    print("act_start_idx:", act_start_idx)

    action_dim = model.get_action_dim(args.unnorm_key)
    print("action_dim:", action_dim)

    if act_start_idx != -1:
        intent_ids = valid_token_ids[:act_start_idx]
        action_ids = valid_token_ids[act_start_idx + len(act_token_ids) : act_start_idx + len(act_token_ids) + action_dim]
        print("intent_ids:", intent_ids)
        print("intent_text:", tokenizer.decode(intent_ids, skip_special_tokens=True))
    else:
        action_ids = valid_token_ids[-action_dim:]
        print("fallback action_ids:", action_ids)

    vocab_size = model.config.text_config.vocab_size - model.config.pad_to_multiple_of
    discretized_actions = vocab_size - torch.tensor(action_ids).cpu().numpy()
    print("effective_vocab_size:", vocab_size)
    print("decoded action bin ids:", discretized_actions.tolist())

    stats_path = Path(args.model_path) / "config.json"
    if stats_path.exists():
        cfg = json.loads(stats_path.read_text())
        print("config.text_config.vocab_size:", cfg.get("text_config", {}).get("vocab_size"))
        print("config.pad_to_multiple_of:", cfg.get("pad_to_multiple_of"))


if __name__ == "__main__":
    main()
