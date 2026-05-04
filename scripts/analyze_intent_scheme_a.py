import argparse
import json
import math
from collections import Counter
from pathlib import Path


ALTITUDE_IDS = {-2, -1, 4, 5}
TURN_IDS = {2, 3}
LABELS = ("ALTITUDE", "CRUISE", "TURN_PREP", "TURN_EXEC", "POST_TURN")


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


def summarize(data, **kwargs):
    counter = Counter()
    traj_stats = []
    for item in data:
        labels = label_trajectory(item, **kwargs)
        counter.update(labels)
        traj_stats.append(Counter(labels))
    return counter, traj_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", default="openflydataset/train_airsim_complete_6722.json")
    parser.add_argument("--yaw-thresh", type=float, default=0.35)
    parser.add_argument("--prep-window", type=int, default=2)
    parser.add_argument("--post-window", type=int, default=2)
    parser.add_argument("--merge-gap", type=int, default=1)
    args = parser.parse_args()

    with Path(args.input_json).open("r") as f:
        data = json.load(f)

    counter, traj_stats = summarize(
        data,
        yaw_thresh=args.yaw_thresh,
        prep_window=args.prep_window,
        post_window=args.post_window,
        merge_gap=args.merge_gap,
    )

    total = sum(counter.values())
    print(
        f"config yaw_thresh={args.yaw_thresh} prep={args.prep_window} "
        f"post={args.post_window} merge_gap={args.merge_gap}"
    )
    print(f"trajectories={len(data)} total_frames={total}")
    for label in LABELS:
        value = counter[label]
        print(f"{label}\t{value}\t{value/total:.2%}")

    dominant = Counter()
    for stats in traj_stats:
        dominant[stats.most_common(1)[0][0]] += 1
    print("\ntrajectory_dominant_label")
    for label, value in dominant.items():
        print(f"{label}\t{value}\t{value/len(data):.2%}")


if __name__ == "__main__":
    main()
