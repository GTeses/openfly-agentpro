import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


TURN_IDS = {2, 3}
LABELS = ("IGNORE", "PRE_TURN", "TURNING", "POST_TURN")


def angle_diff(a, b):
    d = a - b
    while d <= -math.pi:
        d += 2 * math.pi
    while d > math.pi:
        d -= 2 * math.pi
    return d


def compute_features(item):
    actions = item["action"]
    yaw = item["yaw"]
    feats = []
    for i, act in enumerate(actions):
        yaw_delta_prev = 0.0
        yaw_delta_next = 0.0
        if i > 0:
            yaw_delta_prev = abs(angle_diff(yaw[i], yaw[i - 1]))
        if i + 1 < len(yaw):
            yaw_delta_next = abs(angle_diff(yaw[i + 1], yaw[i]))
        feats.append(
            {
                "action": act,
                "yaw_delta_prev": yaw_delta_prev,
                "yaw_delta_next": yaw_delta_next,
                "is_turn_seed": act in TURN_IDS,
            }
        )
    return feats


def merge_segments(indices, max_gap):
    if not indices:
        return []
    indices = sorted(indices)
    merged = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx - prev <= max_gap + 1:
            prev = idx
        else:
            merged.append((start, prev))
            start = prev = idx
    merged.append((start, prev))
    return merged


def identify_big_turn_segments(item, max_gap, min_turn_seeds, min_total_yaw):
    feats = compute_features(item)
    seed_indices = [i for i, feat in enumerate(feats) if feat["is_turn_seed"]]
    candidate_segments = merge_segments(seed_indices, max_gap)
    big_segments = []

    for start, end in candidate_segments:
        seed_count = sum(1 for i in range(start, end + 1) if feats[i]["is_turn_seed"])
        total_yaw = sum(feats[i]["yaw_delta_next"] for i in range(start, end + 1))
        if seed_count >= min_turn_seeds or total_yaw >= min_total_yaw:
            big_segments.append(
                {
                    "start": start,
                    "end": end,
                    "seed_count": seed_count,
                    "total_yaw": total_yaw,
                }
            )
    return big_segments, feats


def sparse_turn_labels(item, max_gap, min_turn_seeds, min_total_yaw, pre_window, post_window):
    actions = item["action"]
    labels = ["IGNORE"] * len(actions)
    segments, feats = identify_big_turn_segments(item, max_gap, min_turn_seeds, min_total_yaw)

    expanded = []
    for seg in segments:
        start = max(0, seg["start"] - pre_window)
        end = min(len(actions) - 1, seg["end"] + post_window)
        if expanded and start <= expanded[-1]["end"] + 1:
            expanded[-1]["end"] = max(expanded[-1]["end"], end)
            expanded[-1]["core_start"] = min(expanded[-1]["core_start"], seg["start"])
            expanded[-1]["core_end"] = max(expanded[-1]["core_end"], seg["end"])
            expanded[-1]["seed_count"] += seg["seed_count"]
            expanded[-1]["total_yaw"] += seg["total_yaw"]
        else:
            expanded.append(
                {
                    "start": start,
                    "end": end,
                    "core_start": seg["start"],
                    "core_end": seg["end"],
                    "seed_count": seg["seed_count"],
                    "total_yaw": seg["total_yaw"],
                }
            )

    for seg in expanded:
        for i in range(seg["start"], seg["end"] + 1):
            if i < seg["core_start"]:
                labels[i] = "PRE_TURN"
            elif i > seg["core_end"]:
                labels[i] = "POST_TURN"
            else:
                labels[i] = "TURNING"

    return labels, expanded, feats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", default="openflydataset/train_airsim_complete_6722.json")
    parser.add_argument("--report-json", default="openflydataset/sparse_turn_intent_report.json")
    parser.add_argument("--max-gap", type=int, default=2)
    parser.add_argument("--min-turn-seeds", type=int, default=2)
    parser.add_argument("--min-total-yaw-deg", type=float, default=60.0)
    parser.add_argument("--pre-window", type=int, default=1)
    parser.add_argument("--post-window", type=int, default=1)
    parser.add_argument("--show-top", type=int, default=20)
    args = parser.parse_args()

    min_total_yaw = math.radians(args.min_total_yaw_deg)

    with Path(args.input_json).open("r") as f:
        data = json.load(f)

    label_counter = Counter()
    raw_action_counter = Counter()
    event_action_counter = Counter()
    outside_action_counter = Counter()
    big_turn_seed_counter = Counter()
    env_stats = defaultdict(lambda: Counter())
    bucket_stats = defaultdict(lambda: Counter())
    event_lengths = Counter()
    trajectory_event_counts = Counter()
    examples = []

    for item in data:
        labels, segments, feats = sparse_turn_labels(
            item,
            max_gap=args.max_gap,
            min_turn_seeds=args.min_turn_seeds,
            min_total_yaw=min_total_yaw,
            pre_window=args.pre_window,
            post_window=args.post_window,
        )
        path = item["image_path"]
        parts = path.split("/")
        env = parts[0]
        bucket = "/".join(parts[1:3]) if len(parts) >= 3 else "unknown"

        trajectory_event_counts[len(segments)] += 1

        for seg in segments:
            event_lengths[seg["core_end"] - seg["core_start"] + 1] += 1
            if len(examples) < args.show_top:
                examples.append(
                    {
                        "path": path,
                        "core_range": [seg["core_start"], seg["core_end"]],
                        "expanded_range": [seg["start"], seg["end"]],
                        "seed_count": seg["seed_count"],
                        "total_yaw_deg": round(math.degrees(seg["total_yaw"]), 2),
                        "actions": item["action"][max(0, seg["start"] - 2) : min(len(item["action"]), seg["end"] + 3)],
                    }
                )

        for action in item["action"]:
            raw_action_counter[action] += 1

        for action, label in zip(item["action"], labels):
            label_counter[label] += 1
            if label == "IGNORE":
                outside_action_counter[action] += 1
                env_stats[env]["ignore_steps"] += 1
                bucket_stats[bucket]["ignore_steps"] += 1
            else:
                event_action_counter[action] += 1
                env_stats[env]["event_steps"] += 1
                bucket_stats[bucket]["event_steps"] += 1
                if action in TURN_IDS:
                    big_turn_seed_counter[action] += 1
            env_stats[env]["total_steps"] += 1
            bucket_stats[bucket]["total_steps"] += 1

        env_stats[env]["events"] += len(segments)
        bucket_stats[bucket]["events"] += len(segments)

    total_steps = sum(label_counter.values())
    event_steps = total_steps - label_counter["IGNORE"]
    event_ratio = event_steps / total_steps if total_steps else 0.0

    print(
        f"config max_gap={args.max_gap} min_turn_seeds={args.min_turn_seeds} "
        f"min_total_yaw_deg={args.min_total_yaw_deg} pre={args.pre_window} post={args.post_window}"
    )
    print(f"trajectories={len(data)} total_steps={total_steps}")
    for label in LABELS:
        count = label_counter[label]
        print(f"{label}\t{count}\t{count / total_steps:.4%}")

    print("\nraw_action_distribution")
    for action, count in sorted(raw_action_counter.items()):
        print(f"action_{action}\t{count}\t{count / total_steps:.4%}")

    print("\nevent_window_action_distribution")
    for action, count in sorted(event_action_counter.items()):
        print(f"action_{action}\t{count}\t{count / max(1, event_steps):.4%}")

    print("\noutside_event_action_distribution")
    ignore_steps = label_counter["IGNORE"]
    for action, count in sorted(outside_action_counter.items()):
        print(f"action_{action}\t{count}\t{count / max(1, ignore_steps):.4%}")

    print("\nby_env")
    for env in sorted(env_stats):
        stats = env_stats[env]
        print(
            f"{env}\ttotal_steps={stats['total_steps']}\tevent_steps={stats['event_steps']}"
            f"\tevent_ratio={stats['event_steps'] / max(1, stats['total_steps']):.4%}\tevents={stats['events']}"
        )

    print("\ntrajectory_event_count_distribution")
    for event_count, traj_count in sorted(trajectory_event_counts.items()):
        print(f"events_{event_count}\t{traj_count}\t{traj_count / len(data):.4%}")

    report = {
        "config": {
            "input_json": args.input_json,
            "max_gap": args.max_gap,
            "min_turn_seeds": args.min_turn_seeds,
            "min_total_yaw_deg": args.min_total_yaw_deg,
            "pre_window": args.pre_window,
            "post_window": args.post_window,
        },
        "summary": {
            "trajectory_count": len(data),
            "total_steps": total_steps,
            "event_steps": event_steps,
            "event_ratio": round(event_ratio, 6),
            "label_count": dict(label_counter),
            "label_ratio": {
                key: round(value / max(1, total_steps), 6) for key, value in label_counter.items()
            },
        },
        "raw_action_distribution": {
            str(k): {"count": v, "ratio": round(v / max(1, total_steps), 6)}
            for k, v in sorted(raw_action_counter.items())
        },
        "event_window_action_distribution": {
            str(k): {"count": v, "ratio": round(v / max(1, event_steps), 6)}
            for k, v in sorted(event_action_counter.items())
        },
        "outside_event_action_distribution": {
            str(k): {"count": v, "ratio": round(v / max(1, label_counter['IGNORE']), 6)}
            for k, v in sorted(outside_action_counter.items())
        },
        "by_env": {
            env: {
                "total_steps": int(stats["total_steps"]),
                "event_steps": int(stats["event_steps"]),
                "event_ratio": round(stats["event_steps"] / max(1, stats["total_steps"]), 6),
                "events": int(stats["events"]),
            }
            for env, stats in sorted(env_stats.items())
        },
        "by_bucket": {
            bucket: {
                "total_steps": int(stats["total_steps"]),
                "event_steps": int(stats["event_steps"]),
                "event_ratio": round(stats["event_steps"] / max(1, stats["total_steps"]), 6),
                "events": int(stats["events"]),
            }
            for bucket, stats in sorted(bucket_stats.items())
        },
        "trajectory_event_count_distribution": {
            str(k): {"count": v, "ratio": round(v / len(data), 6)}
            for k, v in sorted(trajectory_event_counts.items())
        },
        "event_length_distribution": {
            str(k): {"count": v, "ratio": round(v / max(1, sum(event_lengths.values())), 6)}
            for k, v in sorted(event_lengths.items())
        },
        "sample_events": examples,
    }

    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nreport_json={report_path.resolve()}")


if __name__ == "__main__":
    main()
