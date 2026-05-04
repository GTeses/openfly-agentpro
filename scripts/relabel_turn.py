import argparse
import json
from collections import Counter
from pathlib import Path


TURN_IDS = {2, 3}
PHASE_TO_ID = {"PRE_TURN": 0, "TURNING": 1, "POST_TURN": 2}
TURN_BUCKET_TO_ID = {
    "NON_EVENT": 0,
    "MINOR_TURN": 1,
    "PRE_TURN": 2,
    "TURNING": 3,
    "POST_TURN": 4,
}
def _load_episodes(path: Path):
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "episodes" in payload:
        return payload["episodes"], True
    if isinstance(payload, list):
        return payload, False
    raise ValueError(f"Unsupported json format: {path}")


def _find_minor_turn_indices(actions, major_mask):
    """Keep only non-major turn snippets that contain a single turn action."""
    minor_indices = set()
    current_segment = []

    for idx, action in enumerate(actions):
        is_minor_seed = (action in TURN_IDS) and (not major_mask[idx])
        if is_minor_seed:
            current_segment.append(idx)
        else:
            if len(current_segment) == 1:
                minor_indices.add(current_segment[0])
            current_segment = []

    if len(current_segment) == 1:
        minor_indices.add(current_segment[0])

    return minor_indices


def _relabel_episode(episode):
    actions = episode["action"]
    label_names = episode["intent_label_name"]
    if len(actions) != len(label_names):
        raise ValueError("action and intent_label_name length mismatch")

    major_mask = [label != "IGNORE" for label in label_names]
    minor_indices = _find_minor_turn_indices(actions, major_mask)

    turn_bucket = []
    turn_bucket_name = []
    event_label = []
    event_label_name = []
    phase_label = []
    phase_label_name = []
    phase_loss_mask = []

    for idx, label_name in enumerate(label_names):
        if major_mask[idx]:
            bucket_name = label_name
        elif idx in minor_indices:
            bucket_name = "MINOR_TURN"
        else:
            bucket_name = "NON_EVENT"

        bucket_id = TURN_BUCKET_TO_ID[bucket_name]
        turn_bucket.append(bucket_id)
        turn_bucket_name.append(bucket_name)

        if bucket_id == TURN_BUCKET_TO_ID["NON_EVENT"]:
            event_label.append(0)
            event_label_name.append("NON_EVENT")
        else:
            event_label.append(1)
            event_label_name.append(bucket_name if bucket_name == "MINOR_TURN" else "MAJOR_EVENT")

        if bucket_id == TURN_BUCKET_TO_ID["PRE_TURN"]:
            phase_label.append(0)
            phase_label_name.append("PRE_TURN")
            phase_loss_mask.append(1)
        elif bucket_id == TURN_BUCKET_TO_ID["TURNING"]:
            phase_label.append(1)
            phase_label_name.append("TURNING")
            phase_loss_mask.append(1)
        elif bucket_id == TURN_BUCKET_TO_ID["POST_TURN"]:
            phase_label.append(2)
            phase_label_name.append("POST_TURN")
            phase_loss_mask.append(1)
        else:
            phase_label.append(-100)
            phase_label_name.append("IGNORE")
            phase_loss_mask.append(0)

    item = dict(episode)
    item["turn_bucket"] = turn_bucket
    item["turn_bucket_name"] = turn_bucket_name
    item["event_label"] = event_label
    item["event_label_name"] = event_label_name
    item["event_loss_mask"] = [1] * len(actions)
    item["phase_label"] = phase_label
    item["phase_label_name"] = phase_label_name
    item["phase_loss_mask"] = phase_loss_mask
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    input_json = Path(args.input_json).resolve()
    output_json = Path(args.output_json).resolve()
    report_json = Path(args.report_json).resolve()

    episodes, wrapped = _load_episodes(input_json)
    relabeled = [_relabel_episode(episode) for episode in episodes]

    output_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    with output_json.open("w", encoding="utf-8") as f:
        if wrapped:
            json.dump({"episodes": relabeled}, f, ensure_ascii=False, indent=2)
        else:
            json.dump(relabeled, f, ensure_ascii=False, indent=2)

    bucket_counter = Counter()
    event_counter = Counter()
    phase_counter = Counter()
    for episode in relabeled:
        bucket_counter.update(episode["turn_bucket_name"])
        event_counter.update(episode["event_label_name"])
        phase_counter.update(name for name, mask in zip(episode["phase_label_name"], episode["phase_loss_mask"]) if mask)

    total_frames = sum(len(episode["action"]) for episode in relabeled)
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input_json": str(input_json),
                "output_json": str(output_json),
                "trajectory_count": len(relabeled),
                "frame_count": total_frames,
                "turn_bucket_count": dict(bucket_counter),
                "turn_bucket_ratio": {
                    key: round(value / max(1, total_frames), 6) for key, value in sorted(bucket_counter.items())
                },
                "event_label_count": dict(event_counter),
                "event_label_ratio": {
                    key: round(value / max(1, total_frames), 6) for key, value in sorted(event_counter.items())
                },
                "phase_label_count": dict(phase_counter),
                "phase_label_ratio": {
                    key: round(value / max(1, total_frames), 6) for key, value in sorted(phase_counter.items())
                },
                "note": "Source trajectories are copied 1:1 from NO_ANY_45; only event/phase supervision fields are added.",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"trajectory_count={len(relabeled)}")
    print(f"frame_count={total_frames}")
    print(f"turn_bucket_count={dict(bucket_counter)}")
    print(f"event_label_count={dict(event_counter)}")
    print(f"phase_label_count={dict(phase_counter)}")


if __name__ == "__main__":
    main()
