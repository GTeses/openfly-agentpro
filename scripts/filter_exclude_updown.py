#!/usr/bin/env python3
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_records(path: Path):
    with path.open() as f:
        data = json.load(f)
    if isinstance(data, dict) and "episodes" in data:
        return data["episodes"], True
    if isinstance(data, list):
        return data, False
    raise ValueError(f"Unsupported JSON structure: {path}")


def path_has_updown(image_path: str) -> bool:
    return "updown" in image_path.lower()


def env_bucket(image_path: str):
    norm = image_path.replace("../uav_vln_data/", "").replace("uav_vln_data/", "")
    parts = norm.split("/")
    env = parts[0] if parts else "UNKNOWN"
    bucket = "/".join(parts[1:3]) if len(parts) >= 3 else "UNKNOWN"
    return env, bucket


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--report-json", required=True)
    args = ap.parse_args()

    records, wrapped = load_records(Path(args.input_json))

    kept = []
    removed = []
    kept_env = Counter()
    kept_bucket = Counter()
    removed_env = Counter()
    removed_bucket = Counter()
    action_counts = Counter()

    for item in records:
        image_path = item["image_path"]
        env, bucket = env_bucket(image_path)
        if path_has_updown(image_path):
            removed.append(item)
            removed_env[env] += 1
            removed_bucket[bucket] += 1
            continue
        kept.append(item)
        kept_env[env] += 1
        kept_bucket[bucket] += 1
        action_counts.update(map(str, item["action"]))

    out_obj = {"episodes": kept} if wrapped else kept
    with Path(args.output_json).open("w") as f:
        json.dump(out_obj, f, ensure_ascii=False)

    total_steps = sum(action_counts.values())
    report = {
        "input_count": len(records),
        "kept_count": len(kept),
        "removed_count": len(removed),
        "kept_action_steps": total_steps,
        "kept_action_distribution": {
            k: {
                "count": action_counts[k],
                "ratio": round(action_counts[k] / total_steps, 6) if total_steps else 0.0,
            }
            for k in sorted(action_counts, key=lambda x: int(x))
        },
        "kept_by_env": dict(sorted(kept_env.items())),
        "removed_by_env": dict(sorted(removed_env.items())),
        "kept_by_bucket": dict(sorted(kept_bucket.items())),
        "removed_by_bucket": dict(sorted(removed_bucket.items())),
    }
    with Path(args.report_json).open("w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"input_count={len(records)}")
    print(f"kept_count={len(kept)}")
    print(f"removed_count={len(removed)}")
    print(f"output_json={Path(args.output_json).resolve()}")
    print(f"report_json={Path(args.report_json).resolve()}")


if __name__ == "__main__":
    main()
