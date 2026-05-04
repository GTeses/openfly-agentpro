import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


AIRSIM_ENVS = {
    "env_airsim_16",
    "env_airsim_18",
    "env_airsim_23",
    "env_airsim_26",
    "env_airsim_gz",
    "env_airsim_sh",
}

LENGTH_BINS = (
    ("len_02_08", 2, 8),
    ("len_09_16", 9, 16),
    ("len_17_32", 17, 32),
    ("len_33_inf", 33, None),
)


def get_env(item):
    return str(item["image_path"]).split("/")[0]


def get_bucket(item):
    parts = str(item["image_path"]).split("/")
    if len(parts) >= 3:
        return "/".join(parts[1:3])
    if len(parts) >= 2:
        return parts[1]
    return "unknown"


def get_length_bin(item):
    length = len(item.get("action", []))
    for name, low, high in LENGTH_BINS:
        if length >= low and (high is None or length <= high):
            return name
    return "len_other"


def largest_remainder_allocation(counts, target_total):
    total = sum(counts.values())
    if total == 0:
        return {key: 0 for key in counts}

    raw = {key: counts[key] * target_total / total for key in counts}
    alloc = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = target_total - sum(alloc.values())

    order = sorted(raw, key=lambda key: (raw[key] - alloc[key], counts[key]), reverse=True)
    for key in order[:remaining]:
        alloc[key] += 1
    return alloc


def sample_group(items, target, rng):
    if target >= len(items):
        return list(items)
    return rng.sample(items, target)


def summarize(items):
    env_counter = Counter()
    bucket_counter = Counter()
    bin_counter = Counter()
    for item in items:
        env_counter[get_env(item)] += 1
        bucket_counter[get_bucket(item)] += 1
        bin_counter[get_length_bin(item)] += 1
    return env_counter, bucket_counter, bin_counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--target", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    input_path = Path(args.input)

    with input_path.open("r") as f:
        data = json.load(f)

    airsim_items = [item for item in data if get_env(item) in AIRSIM_ENVS]
    if args.target > len(airsim_items):
        raise ValueError(f"target={args.target} exceeds AirSim pool size={len(airsim_items)}")

    groups = defaultdict(list)
    env_counts = Counter()
    env_bucket_counts = Counter()
    for item in airsim_items:
        env = get_env(item)
        bucket = get_bucket(item)
        length_bin = get_length_bin(item)
        groups[(env, bucket, length_bin)].append(item)
        env_counts[env] += 1
        env_bucket_counts[(env, bucket)] += 1

    env_targets = largest_remainder_allocation(env_counts, args.target)

    sampled = []
    for env, env_target in env_targets.items():
        bucket_counts = Counter()
        for (group_env, bucket), count in env_bucket_counts.items():
            if group_env == env:
                bucket_counts[bucket] = count
        bucket_targets = largest_remainder_allocation(bucket_counts, env_target)

        env_selected = []
        env_groups = {key: value for key, value in groups.items() if key[0] == env}
        for bucket, bucket_target in bucket_targets.items():
            bin_counts = Counter()
            for (group_env, group_bucket, length_bin), items in env_groups.items():
                if group_bucket == bucket:
                    bin_counts[length_bin] = len(items)
            bin_targets = largest_remainder_allocation(bin_counts, bucket_target)

            for length_bin, bin_target in bin_targets.items():
                candidates = env_groups[(env, bucket, length_bin)]
                env_selected.extend(sample_group(candidates, bin_target, rng))

        if len(env_selected) > env_target:
            env_selected = sample_group(env_selected, env_target, rng)
        elif len(env_selected) < env_target:
            selected_ids = {id(item) for item in env_selected}
            remaining = [item for item in airsim_items if get_env(item) == env and id(item) not in selected_ids]
            env_selected.extend(sample_group(remaining, env_target - len(env_selected), rng))

        sampled.extend(env_selected)

    if len(sampled) > args.target:
        sampled = sample_group(sampled, args.target, rng)
    elif len(sampled) < args.target:
        selected_ids = {id(item) for item in sampled}
        remaining = [item for item in airsim_items if id(item) not in selected_ids]
        sampled.extend(sample_group(remaining, args.target - len(sampled), rng))

    rng.shuffle(sampled)

    output_path = Path(args.output)
    report_path = Path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    src_env, src_bucket, src_bin = summarize(airsim_items)
    dst_env, dst_bucket, dst_bin = summarize(sampled)

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "seed": args.seed,
        "target": args.target,
        "source_total_airsim": len(airsim_items),
        "selected_total": len(sampled),
        "source_env": dict(src_env),
        "selected_env": dict(dst_env),
        "source_bucket": dict(src_bucket),
        "selected_bucket": dict(dst_bucket),
        "source_length_bin": dict(src_bin),
        "selected_length_bin": dict(dst_bin),
    }
    with report_path.open("w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"selected {len(sampled)} samples from {len(airsim_items)} AirSim trajectories")
    print(f"subset saved to {output_path}")
    print(f"report saved to {report_path}")


if __name__ == "__main__":
    main()
