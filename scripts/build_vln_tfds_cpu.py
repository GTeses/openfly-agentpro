import os
import sys
import argparse
from pathlib import Path


os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import tensorflow_datasets as tfds


def parse_args():
    parser = argparse.ArgumentParser(description="Build OpenFly TFDS package with the official vln builder.")
    parser.add_argument(
        "--train-json",
        type=str,
        default=None,
        help="Wrapped training JSON path. If omitted, falls back to OPENFLY_TRAIN_JSON.",
    )
    parser.add_argument(
        "--tfds-data-dir",
        type=str,
        default=None,
        help="TFDS output root. If omitted, falls back to TFDS_DATA_DIR.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Underlying image root. If omitted, falls back to OPENFLY_DATA_ROOT.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Delete the existing TFDS output directory for this builder version before rebuilding.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tf.config.set_visible_devices([], "GPU")

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from train.dataset_builder.vln.vln_dataset_builder import Builder

    default_json = repo_root / "openflydataset" / "train_noany45_turn2.json"

    train_json = args.train_json or os.environ.get("OPENFLY_TRAIN_JSON") or str(default_json)
    data_dir = args.tfds_data_dir or os.environ.get("TFDS_DATA_DIR")
    data_root = args.data_root or os.environ.get("OPENFLY_DATA_ROOT")

    if not data_dir:
        raise ValueError("TFDS_DATA_DIR is not set")
    if not data_root:
        raise ValueError("OPENFLY_DATA_ROOT is not set")

    os.environ["OPENFLY_TRAIN_JSON"] = train_json
    os.environ["TFDS_DATA_DIR"] = data_dir
    os.environ["OPENFLY_DATA_ROOT"] = data_root

    print("=== TFDS Build Config ===")
    print(f"builder_name     : vln")
    print(f"train_json       : {train_json}")
    print(f"tfds_output_root : {data_dir}")
    print(f"data_root        : {data_root}")
    print(f"output_dataset   : {Path(data_dir) / 'vln' / '1.0.0'}")
    print("=========================")

    builder = Builder(data_dir=data_dir)
    if args.overwrite_existing:
        output_dir = Path(data_dir) / builder.name / str(builder.VERSION)
        if output_dir.exists():
            print(f"Removing existing TFDS directory: {output_dir}")
            shutil.rmtree(output_dir)
    builder.download_and_prepare()
    print(f"TFDS build finished: {builder.name} -> {data_dir}")


if __name__ == "__main__":
    main()
