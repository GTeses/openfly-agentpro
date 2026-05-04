import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path


TURN_IDS = {2, 3}
LABELS = ("IGNORE", "PRE_TURN", "TURNING", "POST_TURN")

INTENT_TEXT = {
    "IGNORE": "<intent> No auxiliary turn-event supervision for this frame. </intent>",
    "PRE_TURN": "<intent> Preparing to execute a major heading change along the planned route. </intent>",
    "TURNING": "<intent> Executing a major heading change to follow the planned route. </intent>",
    "POST_TURN": "<intent> Stabilizing after the major heading change and resuming the route. </intent>",
}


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
    return big_segments


def sparse_turn_labels(item, max_gap, min_turn_seeds, min_total_yaw, pre_window, post_window):
    actions = item["action"]
    labels = ["IGNORE"] * len(actions)
    segments = identify_big_turn_segments(item, max_gap, min_turn_seeds, min_total_yaw)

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

    return labels, expanded


def add_train_prefix(image_path):
    image_path = str(image_path)
    if image_path.startswith("../uav_vln_data/"):
        return image_path
    return f"../uav_vln_data/{image_path}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-list-json", required=True)
    parser.add_argument("--output-episodes-json", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--max-gap", type=int, default=2)
    parser.add_argument("--min-turn-seeds", type=int, default=2)
    parser.add_argument("--min-total-yaw-deg", type=float, default=60.0)
    parser.add_argument("--pre-window", type=int, default=1)
    parser.add_argument("--post-window", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--sample-seed", type=int, default=7)
    args = parser.parse_args()

    input_json = Path(args.input_json).resolve()
    output_list_json = Path(args.output_list_json).resolve()
    output_episodes_json = Path(args.output_episodes_json).resolve()
    report_json = Path(args.report_json).resolve()
    min_total_yaw = math.radians(args.min_total_yaw_deg)

    with input_json.open("r") as f:
        data = json.load(f)

    labeled_items = []
    label_counter = Counter()
    event_count_counter = Counter()
    examples = []

    for item in data:
        item_copy = dict(item)
        labels, segments = sparse_turn_labels(
            item_copy,
            max_gap=args.max_gap,
            min_turn_seeds=args.min_turn_seeds,
            min_total_yaw=min_total_yaw,
            pre_window=args.pre_window,
            post_window=args.post_window,
        )
        intents = [INTENT_TEXT[label] for label in labels]
        intent_mask = [0 if label == "IGNORE" else 1 for label in labels]

        item_copy["intent"] = intents
        item_copy["intent_label_name"] = labels
        item_copy["intent_loss_mask"] = intent_mask
        labeled_items.append(item_copy)

        label_counter.update(labels)
        event_count_counter[len(segments)] += 1
        if segments:
            examples.append(
                {
                    "image_path": item["image_path"],
                    "gpt_instruction": item["gpt_instruction"],
                    "segments": [
                        {
                            "core_range": [seg["core_start"], seg["core_end"]],
                            "expanded_range": [seg["start"], seg["end"]],
                            "seed_count": seg["seed_count"],
                            "total_yaw_deg": round(math.degrees(seg["total_yaw"]), 2),
                        }
                        for seg in segments
                    ],
                    "action": item["action"],
                    "intent_label_name": labels,
                    "intent_loss_mask": intent_mask,
                }
            )

    rng = random.Random(args.sample_seed)
    sampled_examples = rng.sample(examples, min(args.sample_count, len(examples))) if examples else []

    output_list_json.parent.mkdir(parents=True, exist_ok=True)
    output_episodes_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    with output_list_json.open("w") as f:
        json.dump(labeled_items, f, ensure_ascii=False, indent=2)

    wrapped = []
    for item in labeled_items:
        wrapped_item = dict(item)
        wrapped_item["image_path"] = add_train_prefix(item["image_path"])
        wrapped.append(wrapped_item)

    with output_episodes_json.open("w") as f:
        json.dump({"episodes": wrapped}, f, ensure_ascii=False, indent=2)

    total = sum(label_counter.values())
    with report_json.open("w") as f:
        json.dump(
            {
                "input_json": str(input_json),
                "output_list_json": str(output_list_json),
                "output_episodes_json": str(output_episodes_json),
                "config": {
                    "max_gap": args.max_gap,
                    "min_turn_seeds": args.min_turn_seeds,
                    "min_total_yaw_deg": args.min_total_yaw_deg,
                    "pre_window": args.pre_window,
                    "post_window": args.post_window,
                },
                "trajectory_count": len(labeled_items),
                "frame_count": total,
                "event_trajectory_count": len(examples),
                "label_count": dict(label_counter),
                "label_ratio": {
                    key: round(value / max(1, total), 6) for key, value in label_counter.items()
                },
                "event_count_distribution": {
                    str(key): {"count": value, "ratio": round(value / max(1, len(labeled_items)), 6)}
                    for key, value in sorted(event_count_counter.items())
                },
                "intent_text": INTENT_TEXT,
                "training_note": "IGNORE frames must be excluded from intent loss using intent_loss_mask; do not map IGNORE into a normal class.",
                "sampled_event_trajectories": sampled_examples,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"trajectory_count={len(labeled_items)}")
    print(f"frame_count={total}")
    for key in LABELS:
        value = label_counter[key]
        print(f"{key}={value} ratio={value / max(1, total):.6f}")
    print(f"event_trajectory_count={len(examples)}")
    print(f"output_list_json={output_list_json}")
    print(f"output_episodes_json={output_episodes_json}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()
