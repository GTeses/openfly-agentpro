import argparse
import json
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def has_rendered_images(traj_dir: Path) -> bool:
    for child in traj_dir.iterdir():
        if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES:
            return True
    return False


def find_trajectory_dirs(data_root: Path):
    for pose_path in data_root.glob("**/pose.jsonl"):
        yield pose_path.parent


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="uav_vln_data", help="渲染后的轨迹根目录")
    parser.add_argument("--output-root", required=True, help="集中导出目录")
    parser.add_argument("--manifest", default=None, help="可选：导出清单 json")
    parser.add_argument("--require-pose", action="store_true", help="只导出存在 pose.jsonl 的轨迹")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    exported = []
    skipped = []

    for traj_dir in find_trajectory_dirs(data_root):
        if args.require_pose and not (traj_dir / "pose.jsonl").exists():
            skipped.append({"traj_dir": str(traj_dir), "reason": "missing_pose"})
            continue

        if not has_rendered_images(traj_dir):
            skipped.append({"traj_dir": str(traj_dir), "reason": "no_images"})
            continue

        rel_path = traj_dir.relative_to(data_root)
        dst_dir = output_root / rel_path
        dst_dir.mkdir(parents=True, exist_ok=True)

        copy_if_exists(traj_dir / "pose.jsonl", dst_dir / "pose.jsonl")
        copy_if_exists(traj_dir / "meta.json", dst_dir / "meta.json")
        copy_if_exists(traj_dir / "instruction.txt", dst_dir / "instruction.txt")

        exported.append(
            {
                "traj_dir": str(traj_dir),
                "relative_path": str(rel_path),
                "output_dir": str(dst_dir),
            }
        )

    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w") as f:
            json.dump(
                {
                    "data_root": str(data_root),
                    "output_root": str(output_root),
                    "exported_count": len(exported),
                    "skipped_count": len(skipped),
                    "exported": exported,
                    "skipped": skipped,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    print(f"data_root={data_root}")
    print(f"output_root={output_root}")
    print(f"exported={len(exported)}")
    print(f"skipped={len(skipped)}")


if __name__ == "__main__":
    main()
