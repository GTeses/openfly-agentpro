# scripts/sim/teleport_render.py
import os
import json
import time
import glob
import subprocess
import signal
import airsim
import cv2
import numpy as np
import argparse
import yaml


class OfflineRenderer:
    def __init__(self, env_name, startup_wait=45.0, pose_settle=0.2, log_dir=None):
        self.env_name = env_name
        self.startup_wait = startup_wait
        self.pose_settle = pose_settle
        self.log_dir = log_dir
        self.scale_ratio = self._get_scale_ratio()
        print(f"[Renderer] 正在启动 AirSim (环境: {env_name}, 坐标缩放比: {self.scale_ratio})...")
        self._kill_stale_processes()
        self._init_airsim_sim()
        self._connect_client()

    def _get_scale_ratio(self):
        yaml_path = f"configs/{self.env_name}.yaml"
        if os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
                pcd_scale = config.get('traj_map', {}).get('pcd_scale_ratio', 1.0)
                traj_scale = config.get('traj_map', {}).get('traj_scale_ratio', 1.0)
                return traj_scale / pcd_scale
        return 1.0

    def _keyword_candidates(self):
        suffix = self.env_name.replace("env_airsim_", "")
        keywords = {
            "sh": ["shanghai", "AirVLN"],
            "gz": ["guangzhou", "AirVLN"],
            "16": ["AirVLN"],
            "18": ["AirVLN"],
            "23": ["AirVLN"],
            "26": ["AirVLN"],
        }
        return keywords.get(suffix, [])

    def _kill_stale_processes(self):
        # 环境串跑时最容易出问题的是上一张地图没真正退出，导致客户端还连在旧实例上。
        for keyword in self._keyword_candidates():
            if not keyword:
                continue
            subprocess.run(
                ["pkill", "-f", keyword],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        subprocess.run(
            ["pkill", "-f", "CrashReport"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        time.sleep(3.0)

    def _init_airsim_sim(self):
        env_dir = f"envs/airsim/{self.env_name}"
        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")

        stdout_target = subprocess.DEVNULL
        stderr_target = subprocess.DEVNULL
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            log_path = os.path.join(self.log_dir, f"{self.env_name}.log")
            log_f = open(log_path, "ab")
            self._log_file = log_f
            stdout_target = log_f
            stderr_target = log_f

        command = [
            "bash", f"{env_dir}/LinuxNoEditor/start.sh",
            "-windowed", "-ResX=224", "-ResY=224",
            "-RenderOffScreen", "-NoMouseCapture", "-NOSOUND", "-lowmem",
            "-ExecCmds=t.MaxFPS 10,r.Streaming.PoolSize=256,sg.TextureQuality=0,sg.ShadowQuality=0,sg.PostProcessQuality=0,sg.EffectsQuality=0,sg.FoliageQuality=0,sg.ViewDistanceQuality=0,r.ShadowQuality=0"
        ]
        self.process = subprocess.Popen(command, stdout=stdout_target, stderr=stderr_target)

    def _connect_client(self):
        deadline = time.time() + self.startup_wait
        last_err = None
        while time.time() < deadline:
            try:
                self._client = airsim.MultirotorClient()
                self._client.confirmConnection()
                self._client.enableApiControl(True)
                self._client.armDisarm(True)
                print(f"[Renderer] AirSim 已连接: {self.env_name}")
                return
            except Exception as e:
                last_err = e
                time.sleep(2.0)
        raise RuntimeError(f"Failed to connect to AirSim for {self.env_name}: {last_err}")

    def _parse_multiple_jsons(self, file_path):
        with open(file_path, 'r') as f:
            content = f.read()

        decoder = json.JSONDecoder()
        objs = []
        idx = 0
        while idx < len(content):
            while idx < len(content) and content[idx].isspace():
                idx += 1
            if idx >= len(content):
                break
            obj, end_idx = decoder.raw_decode(content[idx:])
            objs.append(obj)
            idx += end_idx
        return objs

    def render_all_jsons(self, base_folder):
        search_pattern = os.path.join(base_folder, "**", "pose.jsonl")
        json_files = glob.glob(search_pattern, recursive=True)
        print(f"[Renderer] 在 {base_folder} 下找到了 {len(json_files)} 条轨迹 (pose.jsonl) 准备渲染。")

        for json_path in json_files:
            folder_path = os.path.dirname(json_path)

            objs = self._parse_multiple_jsons(json_path)
            actions = [obj["action"] for obj in objs if "action" in obj]

            if not actions:
                continue

            # ==========================================
            # 🚀 绝招 1：轨迹级断点续传
            # 检查最后一张图是否已存在。如果存在，说明这条轨迹之前已经跑完，直接光速跳过！
            # ==========================================
            last_img_id = actions[-1]["imageid"]
            last_img_path = os.path.join(folder_path, f"{last_img_id}.jpg")
            if os.path.exists(last_img_path):
                print(f"[Renderer] ⏩ 轨迹已存在，自动跳过: {folder_path}")
                continue

            print(f"\n[Renderer] 开始渲染轨迹目录: {folder_path} (共 {len(actions)} 张图)")
            pitch_deg = -45.0 if "high" in folder_path else 0.0

            for action_data in actions:
                img_id = action_data["imageid"]
                img_path = os.path.join(folder_path, f"{img_id}.jpg")

                # ==========================================
                # 🚀 绝招 2：图片级断点续传
                # 如果某条轨迹只渲染了一半报错了，跳过前面已经存好的图片
                # ==========================================
                if os.path.exists(img_path):
                    continue

                pos = action_data["pos"]
                yaw_rad = action_data["yaw"]

                x = pos[0] * self.scale_ratio
                y = pos[1] * self.scale_ratio
                z = pos[2] * self.scale_ratio

                target_pose = airsim.Pose(
                    airsim.Vector3r(x, -y, -z),
                    airsim.to_quaternion(np.deg2rad(pitch_deg), 0, -yaw_rad),
                )

                # ==========================================
                # 🚀 绝招 3：空图检测与重试机制 (防止 OpenCV 崩溃)
                # ==========================================
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        # 对齐评估链：双重 set pose + 更长 settle time，降低瞬移后读到旧画面的概率。
                        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
                        self._client.simSetVehiclePose(target_pose, True)
                        time.sleep(self.pose_settle)
                        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
                        self._client.simSetVehiclePose(target_pose, True)
                        time.sleep(self.pose_settle)

                        responses = self._client.simGetImages(
                            [airsim.ImageRequest('front_custom', airsim.ImageType.Scene, False, False)])
                        response = responses[0]

                        # 【核心防御】检查是不是空图
                        if response.width == 0 or response.height == 0 or len(response.image_data_uint8) == 0:
                            print(
                                f"⚠️ 警告: AirSim 传回了空图像，可能引擎卡顿 (尝试 {attempt + 1}/{max_retries})，等待 0.5 秒后重试...")
                            time.sleep(0.5)
                            continue

                        img_data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
                        img_data = img_data.reshape(response.height, response.width, 3)

                        img_resized = cv2.resize(img_data, (224, 224), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(img_path, img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        break  # 成功保存，跳出重试循环

                    except Exception as e:
                        print(f"⚠️ 异常: 渲染图片时出错: {e} (尝试 {attempt + 1}/{max_retries})")
                        time.sleep(0.5)
                else:
                    print(f"❌ 严重错误: 连续 {max_retries} 次获取图像失败，这张图被跳过: {img_id}.jpg")

            print(f"[Renderer] ✅ 轨迹 {folder_path} 渲染完成！")

    def close(self):
        if hasattr(self, "_client"):
            try:
                self._client.armDisarm(False)
            except Exception:
                pass
            try:
                self._client.enableApiControl(False)
            except Exception:
                pass
        if hasattr(self, "process") and self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if hasattr(self, "_log_file"):
            try:
                self._log_file.close()
            except Exception:
                pass
        self._kill_stale_processes()


def get_env_list(base_data_dir, requested_env=None):
    if requested_env:
        return [requested_env]

    env_dirs = []
    if not os.path.exists(base_data_dir):
        return env_dirs

    for name in sorted(os.listdir(base_data_dir)):
        full_path = os.path.join(base_data_dir, name)
        if os.path.isdir(full_path) and name.startswith("env_airsim_"):
            env_dirs.append(name)
    return env_dirs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default=None, help='只渲染单个环境；不传则自动顺序渲染 uav_vln_data 下全部 env_airsim_*')
    parser.add_argument('--data-root', type=str, default='uav_vln_data', help='轨迹数据根目录')
    parser.add_argument('--startup-wait', type=float, default=45.0, help='启动环境后等待并重试连接的秒数')
    parser.add_argument('--pose-settle', type=float, default=0.2, help='每次 teleport 后等待引擎稳定的秒数')
    parser.add_argument('--log-dir', type=str, default='render_logs', help='环境启动日志目录')
    args = parser.parse_args()

    data_root = os.path.abspath(args.data_root)
    env_list = get_env_list(data_root, args.env)

    if not env_list:
        print(f"⚠️ 警告: 在 {data_root} 下没有找到可渲染的 AirSim 环境目录。")
    else:
        print(f"[Renderer] 本次将顺序渲染 {len(env_list)} 个环境: {env_list}")
        for env_name in env_list:
            base_data_dir = os.path.join(data_root, env_name)
            if not os.path.exists(base_data_dir):
                print(f"⚠️ 警告: 目录 {base_data_dir} 不存在，跳过。")
                continue

            renderer = OfflineRenderer(
                env_name,
                startup_wait=args.startup_wait,
                pose_settle=args.pose_settle,
                log_dir=os.path.abspath(args.log_dir),
            )
            try:
                renderer.render_all_jsons(base_data_dir)
            finally:
                renderer.close()
                time.sleep(5)

    print("\n🎉 所有离线渲染任务完成！")
