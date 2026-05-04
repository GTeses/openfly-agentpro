import argparse
import json
from pathlib import Path


ACTION_ID_TO_TYPE = {
    -2: "down",
    -1: "up",
    0: "stop",
    1: "go straight",
    2: "turn left",
    3: "turn right",
    4: "go up",
    5: "go down",
    6: "move left",
    7: "move right",
}


def normalize_image_id(index_value, fallback_idx):
    if index_value is None:
        return str(fallback_idx)
    return str(index_value)


def build_action_object(action_id, image_id, pos, yaw):
    return {
        "action": {
            "type": ACTION_ID_TO_TYPE.get(action_id, f"unknown_{action_id}"),
            "id": action_id,
            "imageid": image_id,
            "pos": pos,
            "yaw": yaw,
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to AirSim subset json")
    parser.add_argument("--output-root", required=True, help="Dataset root like uav_vln_data")
    parser.add_argument("--manifest", required=True, help="Output traj list json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output_root)
    manifest_path = Path(args.manifest)

    with input_path.open("r") as f:
        episodes = json.load(f)

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = []
    duplicate_paths = set()

    for item in episodes:
        rel_path = Path(item["image_path"])
        traj_dir = output_root / rel_path

        if traj_dir in duplicate_paths:
            raise ValueError(f"duplicate trajectory path detected: {traj_dir}")
        duplicate_paths.add(traj_dir)

        if traj_dir.exists() and not args.overwrite:
            raise FileExistsError(f"{traj_dir} already exists, pass --overwrite to replace it")

        traj_dir.mkdir(parents=True, exist_ok=True)
        manifest.append(str(traj_dir))

        pose_path = traj_dir / "pose.jsonl"
        meta_path = traj_dir / "meta.json"
        instruction_path = traj_dir / "instruction.txt"

        actions = item["action"]
        positions = item["pos"]
        yaws = item["yaw"]
        indices = item["index_list"]

        if not (len(actions) == len(positions) == len(yaws) == len(indices)):
            raise ValueError(f"length mismatch in {item['image_path']}")

        with pose_path.open("w") as f:
            for idx, (action_id, pos, yaw, image_index) in enumerate(zip(actions, positions, yaws, indices)):
                image_id = normalize_image_id(image_index, idx)
                action_obj = build_action_object(action_id, image_id, pos, yaw)
                f.write(json.dumps(action_obj, ensure_ascii=False))
                f.write("\n")

        meta = {
            "image_path": item["image_path"],
            "gpt_instruction": item["gpt_instruction"],
            "index_list": [normalize_image_id(v, i) for i, v in enumerate(indices)],
            "action": actions,
            "pos": positions,
            "yaw": yaws,
        }
        with meta_path.open("w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        with instruction_path.open("w") as f:
            f.write(str(item["gpt_instruction"]).strip())
            f.write("\n")

    with manifest_path.open("w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"prepared {len(episodes)} trajectories under {output_root}")
    print(f"manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
