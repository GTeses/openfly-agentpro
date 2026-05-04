import argparse
import json
import math
from collections import Counter
from pathlib import Path


ALTITUDE_IDS = {-2, -1, 4, 5}
TURN_IDS = {2, 3}

INTENT_TEXT = {
    "ALTITUDE": "<intent> Adjusting altitude to navigate the current environment safely. </intent>",
    "CRUISE": "<intent> Path ahead is clear, maintaining forward momentum along the planned route. </intent>",
    "TURN_PREP": "<intent> Anticipating a required turn ahead, stabilizing and preparing to change heading. </intent>",
    "TURN_EXEC": "<intent> Following the planned route, executing a turn to align with the next waypoint. </intent>",
    "POST_TURN": "<intent> Rejoining the main navigational heading after the completed turn. </intent>",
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
    pos = item["pos"]
    yaw = item["yaw"]
    feats = []
    for i, act in enumerate(actions):
        hz = 0.0
        vt = 0.0
        yaw_delta = 0.0
        if i > 0:
            dx = pos[i][0] - pos[i - 1][0]
            dy = pos[i][1] - pos[i - 1][1]
            dz = pos[i][2] - pos[i - 1][2]
            hz = math.hypot(dx, dy)
            vt = abs(dz)
            yaw_delta = abs(angle_diff(yaw[i], yaw[i - 1]))
        feats.append(
            {
                "action": act,
                "hz": hz,
                "vt": vt,
                "yaw_delta": yaw_delta,
                "is_alt": act in ALTITUDE_IDS,
                "is_turn_seed": act in TURN_IDS,
            }
        )
    return feats


def merge_segments(indices, max_gap):
    if not indices:
        return []
    indices = sorted(indices)
    segments = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx - prev <= max_gap + 1:
            prev = idx
        else:
            segments.append((start, prev))
            start = prev = idx
    segments.append((start, prev))
    return segments


def label_trajectory(item, yaw_thresh, prep_window, post_window, merge_gap):
    feats = compute_features(item)
    labels = ["CRUISE"] * len(feats)

    for i, feat in enumerate(feats):
        if feat["is_alt"] or (feat["vt"] >= 1.5 and feat["vt"] > feat["hz"]):
            labels[i] = "ALTITUDE"

    turn_seed_indices = []
    for i, feat in enumerate(feats):
        if labels[i] == "ALTITUDE":
            continue
        if feat["is_turn_seed"] or feat["yaw_delta"] >= yaw_thresh:
            turn_seed_indices.append(i)

    segments = merge_segments(turn_seed_indices, merge_gap)
    expanded = []
    for start, end in segments:
        while start > 0 and labels[start - 1] != "ALTITUDE" and feats[start - 1]["yaw_delta"] >= yaw_thresh * 0.5:
            start -= 1
        while end + 1 < len(feats) and labels[end + 1] != "ALTITUDE" and feats[end + 1]["yaw_delta"] >= yaw_thresh * 0.5:
            end += 1
        expanded.append((start, end))

    for start, end in expanded:
        for i in range(start, end + 1):
            if labels[i] != "ALTITUDE":
                labels[i] = "TURN_EXEC"

        for i in range(max(0, start - prep_window), start):
            if labels[i] == "CRUISE":
                labels[i] = "TURN_PREP"

        for i in range(end + 1, min(len(labels), end + 1 + post_window)):
            if labels[i] == "CRUISE":
                labels[i] = "POST_TURN"

    return labels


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
    parser.add_argument("--yaw-thresh", type=float, default=0.35)
    parser.add_argument("--prep-window", type=int, default=2)
    parser.add_argument("--post-window", type=int, default=2)
    parser.add_argument("--merge-gap", type=int, default=1)
    args = parser.parse_args()

    input_json = Path(args.input_json).resolve()
    output_list_json = Path(args.output_list_json).resolve()
    output_episodes_json = Path(args.output_episodes_json).resolve()
    report_json = Path(args.report_json).resolve()

    with input_json.open("r") as f:
        data = json.load(f)

    labeled_items = []
    label_counter = Counter()

    for item in data:
        item_copy = dict(item)
        labels = label_trajectory(
            item_copy,
            yaw_thresh=args.yaw_thresh,
            prep_window=args.prep_window,
            post_window=args.post_window,
            merge_gap=args.merge_gap,
        )
        intents = [INTENT_TEXT[label] for label in labels]
        item_copy["intent"] = intents
        labeled_items.append(item_copy)
        label_counter.update(labels)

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

    with report_json.open("w") as f:
        json.dump(
            {
                "input_json": str(input_json),
                "output_list_json": str(output_list_json),
                "output_episodes_json": str(output_episodes_json),
                "config": {
                    "yaw_thresh": args.yaw_thresh,
                    "prep_window": args.prep_window,
                    "post_window": args.post_window,
                    "merge_gap": args.merge_gap,
                },
                "trajectory_count": len(labeled_items),
                "frame_count": sum(label_counter.values()),
                "label_count": dict(label_counter),
                "label_ratio": {
                    key: round(value / max(1, sum(label_counter.values())), 6)
                    for key, value in label_counter.items()
                },
                "intent_text": INTENT_TEXT,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"trajectory_count={len(labeled_items)}")
    print(f"frame_count={sum(label_counter.values())}")
    for key, value in label_counter.items():
        print(f"{key}={value}")
    print(f"output_list_json={output_list_json}")
    print(f"output_episodes_json={output_episodes_json}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()
