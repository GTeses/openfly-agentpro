import argparse
import json
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def count_images(traj_dir: Path) -> int:
    return sum(
        1
        for child in traj_dir.iterdir()
        if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
    )


def get_env(item):
    return str(item["image_path"]).split("/")[0]


def get_bucket(item):
    parts = str(item["image_path"]).split("/")
    if len(parts) >= 3:
        return "/".join(parts[1:3])
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--data-root", default="uav_vln_data")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    input_json = Path(args.input_json).resolve()
    data_root = Path(args.data_root).resolve()
    output_json = Path(args.output_json).resolve()
    report_json = Path(args.report_json).resolve()

    with input_json.open("r") as f:
        data = json.load(f)

    complete_items = []
    incomplete = []
    env_counter = Counter()
    bucket_counter = Counter()

    for item in data:
        traj_dir = data_root / Path(item["image_path"])
        pose_count = len(item["action"])

        if not traj_dir.exists():
            incomplete.append(
                {
                    "image_path": item["image_path"],
                    "reason": "missing_dir",
                    "pose_count": pose_count,
                    "image_count": 0,
                }
            )
            continue

        image_count = count_images(traj_dir)
        if image_count == pose_count:
            complete_items.append(item)
            env_counter[get_env(item)] += 1
            bucket_counter[get_bucket(item)] += 1
        else:
            incomplete.append(
                {
                    "image_path": item["image_path"],
                    "reason": "image_count_mismatch",
                    "pose_count": pose_count,
                    "image_count": image_count,
                }
            )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    with output_json.open("w") as f:
        json.dump(complete_items, f, ensure_ascii=False, indent=2)

    with report_json.open("w") as f:
        json.dump(
            {
                "input_json": str(input_json),
                "data_root": str(data_root),
                "output_json": str(output_json),
                "total_input": len(data),
                "complete_count": len(complete_items),
                "incomplete_count": len(incomplete),
                "complete_by_env": dict(env_counter),
                "complete_by_bucket": dict(bucket_counter),
                "incomplete_examples": incomplete[:200],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"total_input={len(data)}")
    print(f"complete_count={len(complete_items)}")
    print(f"incomplete_count={len(incomplete)}")
    print(f"output_json={output_json}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()
