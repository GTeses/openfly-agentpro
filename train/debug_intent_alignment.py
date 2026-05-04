import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
# Prefer the vendored dlimp package in this repo for the debug script, because
# some eval/training environments expose an empty namespace package at `dlimp`
# unless the inner package directory is added explicitly.
sys.path.insert(0, os.path.join(REPO_ROOT, "dlimp"))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
try:
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

import argparse
from collections import Counter
from typing import Any

import numpy as np
import dlimp as dl

from datasets.data_collector import get_vla_dataset_and_collator
from datasets.dataset import map_intent_to_label
from model.load_model import load_vla


def _decode_intent_value(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "dtype") and str(getattr(value, "dtype", "")) == "<dtype: 'string'>":
        return value.numpy().decode("utf-8", errors="ignore")
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _decode_intent_value(value.item())
        if value.ndim >= 1 and len(value) > 0:
            return _decode_intent_value(value[0])
    return str(value)


def _summarize_array(name: str, value: Any) -> str:
    arr = np.asarray(value)
    return f"{name}: shape={arr.shape}, dtype={arr.dtype}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root_dir",
        default="/ssdfs/datahome/u20526/ofdataset/tfds_data_output",
        help="TFDS root containing vln/1.0.0",
    )
    parser.add_argument("--data_mix", default="vln_mix")
    parser.add_argument("--model_path", default="./models/openfly-agent-7b")
    parser.add_argument("--grid_size", type=int, default=16)
    parser.add_argument("--num_intent_classes", type=int, default=5)
    parser.add_argument("--intent_loss_weight", type=float, default=0.03)
    parser.add_argument("--num_raw", type=int, default=5, help="How many raw RLDS items to print")
    parser.add_argument("--num_transformed", type=int, default=64, help="How many transformed samples to summarize")
    args = parser.parse_args()

    print("Loading model assets for tokenizer/image transform...")
    model = load_vla(
        args.model_path,
        load_for_training=False,
        grid_size=args.grid_size,
        num_intent_classes=args.num_intent_classes,
        intent_loss_weight=args.intent_loss_weight,
    )

    dataset, action_tokenizer, collator = get_vla_dataset_and_collator(
        args.data_root_dir,
        args.data_mix,
        image_transform=model.vision_backbone.get_image_transform(),
        tokenizer=model.llm_backbone.get_tokenizer(),
        default_image_resolution=model.vision_backbone.default_image_resolution,
        shuffle_buffer_size=1024,
        image_aug=False,
    )

    print("\n=== RAW RLDS SAMPLE INSPECTION ===")
    raw_iter = dataset.dataset.as_numpy_iterator()
    for idx in range(args.num_raw):
        raw = next(raw_iter)
        print(f"\n--- raw sample {idx} ---")
        print(_summarize_array("action", raw["action"]))
        if "intent" in raw:
            print(_summarize_array("intent", raw["intent"]))
            intent_arr = np.asarray(raw["intent"])
            preview = []
            if intent_arr.ndim == 0:
                preview = [_decode_intent_value(intent_arr)]
            else:
                for item in intent_arr[: min(3, len(intent_arr))]:
                    preview.append(_decode_intent_value(item))
            print("intent_preview:", preview)
            try:
                first_intent = _decode_intent_value(raw["intent"][0])
            except Exception as e:
                first_intent = f"<index_error: {e}>"
            print("intent_[0]:", first_intent)
            print("mapped_label_from_[0]:", map_intent_to_label(first_intent.replace("<intent>", "").replace("</intent>", "").strip()))
        else:
            print("intent: MISSING")
        print(_summarize_array("obs.image_primary", raw["observation"]["image_primary"]))
        print(_summarize_array("obs.image_secondary", raw["observation"]["image_secondary"]))
        print(_summarize_array("obs.image_wrist", raw["observation"]["image_wrist"]))

    print("\n=== TRANSFORMED SAMPLE LABEL DISTRIBUTION ===")
    transformed_iter = iter(dataset)
    label_counter = Counter()
    dataset_counter = Counter()
    for idx in range(args.num_transformed):
        sample = next(transformed_iter)
        label = int(sample["intent_label"].item())
        label_counter[label] += 1
        dataset_name = sample["dataset_name"]
        if isinstance(dataset_name, bytes):
            dataset_name = dataset_name.decode("utf-8", errors="ignore")
        dataset_counter[str(dataset_name)] += 1

        if idx < 10:
            print(
                f"sample={idx} "
                f"dataset={dataset_name} "
                f"intent_label={label} "
                f"intent_position={int(sample['intent_position'].item())} "
                f"input_len={int(sample['input_ids'].shape[0])} "
                f"label_len={int(sample['labels'].shape[0])}"
            )

    print("\nlabel_counter_first_n:", dict(label_counter))
    print("dataset_counter_first_n:", dict(dataset_counter))
    print("done")


if __name__ == "__main__":
    main()
