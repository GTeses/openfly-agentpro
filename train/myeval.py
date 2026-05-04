# =============== 必须加在文件的第 1 行 ===============
import os
import sys
import subprocess

# 1. 设置当前目录路径（解决之前 import extern 找不到的问题）
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 2. 选择评估使用的 GPU。
# 优先级：
# 1) 终端已显式设置 CUDA_VISIBLE_DEVICES
# 2) OPENFLY_GPU=<物理卡号>
# 3) 自动选择显存占用最低的 GPU
def _pick_idle_gpu():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        candidates = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            gpu_idx, mem_used = int(parts[0]), int(parts[1])
            candidates.append((mem_used, gpu_idx))
        if not candidates:
            return None
        candidates.sort()
        return str(candidates[0][1])
    except Exception as e:
        print(f"GPU auto-pick warning: {e}")
        return None


def _configure_cuda_visible_devices():
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing:
        print(f"Using CUDA_VISIBLE_DEVICES from shell: {existing}")
        return existing

    requested = os.environ.get("OPENFLY_GPU")
    if requested:
        os.environ["CUDA_VISIBLE_DEVICES"] = requested
        print(f"Using OPENFLY_GPU from shell: {requested}")
        return requested

    picked = _pick_idle_gpu()
    if picked is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = picked
        print(f"Auto-selected idle GPU: {picked}")
        return picked

    print("Falling back to default CUDA visibility (no GPU override).")
    return os.environ.get("CUDA_VISIBLE_DEVICES", "")


SELECTED_CUDA_VISIBLE_DEVICES = _configure_cuda_visible_devices()
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
try:
    import tensorflow as tf

    # 隐藏 GPU，让 TF 以为自己在 CPU 机器上运行
    tf.config.set_visible_devices([], 'GPU')
except ImportError:
    pass
except Exception as e:
    print(f"TF Config Warning: {e}")

# 3. 确保 PyTorch 优先初始化 CUDA
import torch

try:
    # 简单触发一下 CUDA 初始化，确立 PyTorch 的“主权”
    torch.cuda.init()
except:
    pass
# ===================================================
import accelerate.utils
if not hasattr(accelerate.utils, "is_npu_available"):
    accelerate.utils.is_npu_available = lambda: False

from unrealcv import Client
import cv2
import numpy as np
import io
import time
import math
import subprocess, threading
import airsim
from common import *
import psutil
import requests
import random
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
import os, json
import tempfile
import shutil
from extern.hf.configuration_prismatic import OpenFlyConfig
from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from planner.planner import LLMPlanner

# === 【核心防崩溃补丁】强制禁用 OpenCV 多线程 ===
# 这一步至关重要，绝对不能删
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# ============================================

AutoConfig.register("openvla", OpenFlyConfig)
AutoImageProcessor.register(OpenFlyConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenFlyConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenFlyConfig, OpenVLAForActionPrediction)

# === 调试开关 ===
# 默认关闭 Intent 解析，先保证 base model 走回原始动作解码路径。
# 若要测试你新增的 "intent + <ACT> + action" 解析，请在运行前显式设置：
#   export OPENFLY_USE_INTENT_PARSE=1
USE_INTENT_PARSE = os.environ.get("OPENFLY_USE_INTENT_PARSE", "0") == "1"
SHOW_INTENT_HEAD = os.environ.get("OPENFLY_SHOW_INTENT_HEAD", "1") == "1"
FORCE_GENERATIVE_INTENT_PARSE = os.environ.get("OPENFLY_FORCE_GENERATIVE_INTENT_PARSE", "0") == "1"

# 默认保持当前行为：加载 LoRA 和自定义统计。
# 调试时可通过入口脚本将它们关闭，做真正的 base 对照实验。
LOAD_LORA = os.environ.get("OPENFLY_LOAD_LORA", "1") == "1"
LOAD_CUSTOM_STATS = os.environ.get("OPENFLY_LOAD_CUSTOM_STATS", "1") == "1"
UNNORM_KEY = os.environ.get("OPENFLY_UNNORM_KEY", "vln")
RUN_DIR = os.environ.get("OPENFLY_RUN_DIR", "./runs/n0+b2+x19")
ACTIVE_UNNORM_KEY = UNNORM_KEY
# 评估视频默认保持开启，只有显式设为 0 时才跳过写盘。
SAVE_EVAL_VIDEO = os.environ.get("OPENFLY_SAVE_EVAL_VIDEO", "1") == "1"
MODEL_DEVICE = os.environ.get("OPENFLY_MODEL_DEVICE", "cuda:0")


def kill_env_process(keyword):
    result = subprocess.run(['pgrep', '-n', keyword], stdout=subprocess.PIPE)
    cr_pid = result.stdout.decode().strip()
    if len(cr_pid) > 0:
        subprocess.run(['kill', '-9', cr_pid])


class AirsimBridge:
    def __init__(self, env_name):
        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_airsim_sim)
        self._sim_thread.start()
        print("Waiting for AirSim to start...")  # 加个提示
        time.sleep(60)  # <--- 改成 60 秒，稳一点print("Waiting for AirSim to start...") # 加个提示

        self._client = airsim.MultirotorClient()
        self._client.confirmConnection()
        self._client.enableApiControl(True)
        self._client.armDisarm(True)

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    def _init_airsim_sim(self):
        env_dir = "envs/airsim/" + self.env_name

        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")

        command = ["bash", f"{env_dir}/LinuxNoEditor/start.sh"]
        #command = ["bash", f"{env_dir}/start.sh"]
        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # ========================================================================xiu
        if self.process.poll() is not None:
            print("Error: Simulator process failed to start!")
        # ==========================================================================
        stdout, stderr = self.process.communicate()
        # print("Command output:\n", stdout)

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        target_pose = airsim.Pose(airsim.Vector3r(x, -y, -z),
                                  airsim.to_quaternion(math.radians(pitch), 0, math.radians(-yaw)))
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        self._client.simSetVehiclePose(target_pose, True)

    def set_drone_pos(self, x, y, z, pitch, yaw, roll):
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        qua = euler_to_quaternion(pitch, -yaw, roll)
        target_pose = airsim.Pose(airsim.Vector3r(x, y, z),
                                  airsim.Quaternionr(qua[0], qua[1], qua[2], qua[3]))
        #是否允许撞墙=========================================================================================================
        self._client.simSetVehiclePose(target_pose, False)
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        time.sleep(0.1)

    def _camera_init(self):
        '''Camera initialization'''
        camera_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(math.radians(15), 0, 0))
        self._client.simSetCameraPose("0", camera_pose)
        time.sleep(1)

    def _drone_init(self):
        '''Drone initialization'''
        self.set_drone_pos(0, 0, 0, 0, 0, 0)
        time.sleep(1)

    def get_camera_data(self, camera_type='color'):
        valid_types = {'color', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'color':
            image_type = airsim.ImageType.Scene
        elif camera_type == 'depth':
            image_type = airsim.ImageType.DepthPlanar
        else:
            image_type = airsim.ImageType.Segmentation

        responses = self._client.simGetImages([airsim.ImageRequest('front_custom', image_type, False, False)])
        response = responses[0]
        if response.pixels_as_float:
            img_data = np.array(response.image_data_float, dtype=np.float32)
            img_data = np.reshape(img_data, (response.height, response.width))
        else:
            img_data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_data = img_data.reshape(response.height, response.width, 3)

        return img_data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='color'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)
        print("Image saved")


class UEBridge:
    def __init__(self, ue_ip, ue_port, env_name):
        self.kill_failed_process()
        time.sleep(10)

        # port = self.find_available_port()

        port = random.randint(9000, 9100)
        print(f"Available port: {port}")
        self.modify_port_in_ini(port, env_name)
        ue_port = port

        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_ue_sim)
        self._sim_thread.start()
        time.sleep(15)

        self._client = Client((ue_ip, ue_port))
        self._connection_check()

        self._camera_init()

        # self._drone_init()
        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"

    def find_available_port(self):
        port = 9000
        while True:
            result = subprocess.run(['lsof', f'-i:{port}'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            netstat_output = result.stdout.decode()

            if f'PID' not in netstat_output:
                return port
            port += 1

    def modify_port_in_ini(self, port, ue_env_name):
        ini_file = f"envs/ue/{ue_env_name}/City_UE52/Binaries/Linux/unrealcv.ini"
        with open(ini_file, 'r') as file:
            lines = file.readlines()

        with open(ini_file, 'w') as file:
            for line in lines:
                if line.startswith("Port="):
                    file.write(f"Port={port}\n")
                else:
                    file.write(line)

    def kill_failed_process(self):
        result = subprocess.run(['pgrep', '-n', 'CrashReport'], stdout=subprocess.PIPE)
        cr_pid = result.stdout.decode().strip()
        if len(cr_pid) > 0:
            subprocess.run(['kill', '-9', cr_pid])

        result = subprocess.run(['pgrep', '-n', 'CitySample'], stdout=subprocess.PIPE)
        cr_pid = result.stdout.decode().strip()
        if len(cr_pid) > 0:
            subprocess.run(['kill', '-9', cr_pid])

    def _init_ue_sim(self):
        env_dir = "envs/ue/" + self.env_name
        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")

        command = ["bash", f"{env_dir}/CitySample.sh"]

        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = self.process.communicate()
        # print("Command output:\n", stdout)
        time.sleep(2)

    def __del__(self):
        self._client.disconnect()

    def _connection_check(self):
        '''Check if connected'''
        if self._client.connect():
            print('UnrealCV connected successfully')
        else:
            print('UnrealCV is not connected')
            exit()

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        '''Set camera position'''
        x = x * 100
        y = - y * 100
        z = z * 100
        camera_settings = {
            'location': {'x': x, 'y': y, 'z': z},
            'rotation': {'pitch': pitch, 'yaw': -yaw, 'roll': roll}
        }

        self._client.request('vset /camera/0/location {x} {y} {z}'.format(**camera_settings['location']))
        self._client.request('vset /camera/1/location {x} {y} {z}'.format(**camera_settings['location']))
        self._client.request('vset /camera/0/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        self._client.request('vset /camera/1/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        print('camera_settings', camera_settings)

    def _camera_init(self):
        '''Camera initialization'''
        time.sleep(2)
        self._client.request('vset /cameras/spawn')
        self._client.request('vset /camera/1/size 1920 1080')
        time.sleep(2)
        self.set_camera_pose(150, 400, 15, 0, 0, 0)  # Initial position
        time.sleep(2)

    def get_camera_data(self, camera_type='lit'):
        valid_types = {'lit', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'lit':
            data = self._client.request('vget /camera/1/lit png')
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'object_mask':
            data = self._client.request('vget /camera/1/object_mask png')
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'depth':
            data = self._client.request('vget /camera/1/depth npy')
            depth_np = np.load(io.BytesIO(data))
            return depth_np  # Return depth data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='lit'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)


class GSBridge:
    def __init__(self, env_name):
        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_gs_sim)
        self._sim_thread.start()
        self.url = "http://localhost:18080/render"
        time.sleep(10)

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"

    def _init_gs_sim(self):
        # dataset_dir = "envs/gs/" + self.env_name
        dataset_dir = "/media/pjlabrl/hdd/all_files_relate_to_3dgs/reconstruction_result/nwpu02"
        gs_vis_tool_dir = "envs/gs/SIBR_viewers/"
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Specified directory {dataset_dir} does not exist")
        command = [
            gs_vis_tool_dir + "install/bin/SIBR_gaussianHierarchyViewer_app",
            "--path", f"{dataset_dir}/camera_calibration/aligned",
            "--scaffold", f"{dataset_dir}/output/scaffold/point_cloud/iteration_30000",
            "--model-path", f"{dataset_dir}/output/merged.hier",
            "--images-path", f"{dataset_dir}/camera_calibration/rectified/images"
        ]
        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = self.process.communicate()
        print("Command output:\n", stdout)

    def transform_euler_to_new_frame(self, roll, pitch, yaw):
        R = euler_to_rotation_matrix(roll, pitch, yaw)
        transformation_matrix = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, -1]
        ])
        new_R = np.dot(transformation_matrix, R)
        new_roll, new_pitch, new_yaw = rotation_matrix_to_euler_angles(new_R)
        return new_roll, new_pitch, new_yaw

    def rotation_matrix_roll(self, roll):
        return np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

    def rotation_matrix_pitch(self, pitch):
        return np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

    def rotation_matrix_yaw(self, yaw):
        return np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

    def transform_to_camera_frame(self, roll, pitch, yaw):
        R_roll = self.rotation_matrix_roll(roll)
        R_pitch = self.rotation_matrix_pitch(pitch)
        R_yaw = self.rotation_matrix_yaw(yaw)
        R_combined = np.dot(R_pitch, np.dot(R_yaw, R_roll))
        QW, QX, QY, QZ = rotation_matrix_to_quaternion(R_combined)
        print(f"QW: {QW}, QX: {QX}, QY: {QY}, QZ: {QZ}")
        transformation_matrix = np.array([
            [0, -1, 0],
            [0, 0, -1],
            [1, 0, 0]
        ])
        new_R = np.dot(transformation_matrix, R_combined)
        QW_new, QX_new, QY_new, QZ_new = rotation_matrix_to_quaternion(new_R)
        return QW_new, QX_new, QY_new, QZ_new

    def set_camera_pose(self, x, y, z, pitch, yaw, roll, path_params):
        yaw = -yaw
        pitch = -40
        QW, QX, QY, QZ = self.transform_to_camera_frame(math.radians(roll), math.radians(pitch), math.radians(yaw))
        camera_position = world2cam_WXYZ(x, y, z, QW, QX, QY, QZ)
        quat = [QW, QX, QY, QZ]
        camera_id = 0
        image_name = "00000000.png"
        image_data = f"{camera_id} {' '.join(map(str, quat))} {' '.join(map(str, [camera_position[0], camera_position[1], camera_position[2]]))} {0} {image_name}"
        camera_params = f"0 PINHOLE 1436 1077 718.861 718.861 718 538.5"
        data = {
            "camera": camera_params,
            "image": image_data,
            "path": path_params
        }
        print(data)
        try:
            response = requests.post(self.url, data=data)
            if response.status_code == 200:
                print("Request successful!")
                print(response.text)
            else:
                print(f"Request failed, status code: {response.status_code}")
                print(response.text)
            memory = psutil.virtual_memory()
            print(memory.percent)
            if memory.percent >= 90:
                print("Memory usage is above 90%")
                self.process.terminate()
                self.__init__()
        except requests.RequestException as e:
            print(f"Error during request: {e}")
            time.sleep(20)

    def process_camera_data(self, file_path):
        pass


def get_images(lst, if_his, step):
    if if_his is False:
        return lst[-1]
    else:
        if step == 1:
            if len(lst) >= 2:
                return lst[-2:]
            elif len(lst) == 1:
                return [lst[0], lst[0]]
        elif step == 2:
            if len(lst) >= 3:
                return lst[-3:]
            elif len(lst) == 2:
                return [lst[0], lst[0], lst[1]]
            elif len(lst) == 1:
                return [lst[0], lst[0], lst[0]]


def convert_to_action_id(action):
    action_dict = {
        "0": np.array([1, 0, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # stop
        "1": np.array([0, 3, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward
        "2": np.array([0, 0, 15, 0, 0, 0, 0, 0]).astype(np.float32),  # turn left 30
        "3": np.array([0, 0, 0, 15, 0, 0, 0, 0]).astype(np.float32),  # turn right 30
        "4": np.array([0, 0, 0, 0, 2, 0, 0, 0]).astype(np.float32),  # go up
        "5": np.array([0, 0, 0, 0, 0, 2, 0, 0]).astype(np.float32),  # go down
        "6": np.array([0, 0, 0, 0, 0, 0, 5, 0]).astype(np.float32),  # move left
        "7": np.array([0, 0, 0, 0, 0, 0, 0, 5]).astype(np.float32),  # move right
        "8": np.array([0, 6, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward 6
        "9": np.array([0, 9, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward 9
    }
    action_values = list(action_dict.values())
    result = 0

    matched = False
    for idx, value in enumerate(action_values):
        if np.array_equal(action, value):
            result = idx
            matched = True
            break
    # If no match is found, default to 0
    if not matched:
        result = 0
    return result


def _debug_print_action_decode(policy, raw_action, rounded_action, action_id):
    """Print high-signal decode diagnostics for unexpected vertical actions."""
    try:
        action_stats = policy.get_action_stats(ACTIVE_UNNORM_KEY)
    except Exception as e:
        action_stats = {"error": str(e)}

    print("[Action Decode Debug] Suspicious decoded action detected.")
    print(f"[Action Decode Debug] unnorm_key={ACTIVE_UNNORM_KEY}")
    print(f"[Action Decode Debug] raw_action={np.asarray(raw_action).tolist()}")
    print(f"[Action Decode Debug] rounded_action={np.asarray(rounded_action).tolist()}")
    print(f"[Action Decode Debug] action_id={action_id}")
    print(f"[Action Decode Debug] action_stats={json.dumps(action_stats, ensure_ascii=False)}")


def get_action(policy, processor, image_list, text, his, if_his=False, his_step=0):
    global ACTIVE_UNNORM_KEY
    # Otherwise, generate new actions using the policy
    image_list = get_images(image_list, if_his, his_step)

    if isinstance(image_list, np.ndarray):
        img = image_list
        img = Image.fromarray(img)
        images = [img, img, img]
    else:
        images = []
        for img in image_list:
            img = Image.fromarray(img)
            images.append(img)

    prompt = text
    inputs = processor(prompt, images).to(MODEL_DEVICE, dtype=torch.bfloat16)

    intent_head_loaded = hasattr(policy, "intent_head") and getattr(policy, "intent_head", None) is not None

    if SHOW_INTENT_HEAD and intent_head_loaded:
        try:
            intent_id, intent_text = policy.predict_intent(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                return_text=True,
            )
            print(f"[💡 Intent Head]: ({intent_id}) {intent_text}")
        except Exception as e:
            print(f"[Intent Warning] intent_head loaded but predict_intent failed: {e}")

    # === 最小调试补丁 ===
    # 默认不传 processor，避免 base model 被强制拉进 "<ACT>" 解析分支。
    # 只有在显式设置 OPENFLY_USE_INTENT_PARSE=1 时，才启用你新增的 Intent 解析逻辑。
    use_generative_intent_parse = USE_INTENT_PARSE and (not intent_head_loaded or FORCE_GENERATIVE_INTENT_PARSE)
    if USE_INTENT_PARSE and intent_head_loaded and not FORCE_GENERATIVE_INTENT_PARSE:
        print("[Intent Mode] intent_head is loaded; skipping legacy generative `<ACT>` parsing.")

    if use_generative_intent_parse:
        action = policy.predict_action(**inputs, unnorm_key=ACTIVE_UNNORM_KEY, do_sample=False, processor=processor)
    else:
        action = policy.predict_action(**inputs, unnorm_key=ACTIVE_UNNORM_KEY, do_sample=False)
    raw_action = np.array(action, copy=True)
    action = action.round().astype(int)

    # Convert action_chunk to action IDs
    action_id = convert_to_action_id(action)

    if action_id in [4, 5]:
        _debug_print_action_decode(policy, raw_action, action, action_id)

    cur_action = action_id
    #print("Action:", action_id)
    return cur_action


def load_lora_compat(policy, lora_path):
    from peft import PeftModel

    adapter_config_path = os.path.join(lora_path, "adapter_config.json")
    temp_dir = None
    try:
        return PeftModel.from_pretrained(policy, lora_path)
    except TypeError as e:
        if not os.path.exists(adapter_config_path):
            raise

        print("[LoRA Compat] Detected older PEFT on eval server. Stripping unsupported adapter_config fields.")
        with open(adapter_config_path, "r") as f:
            adapter_config = json.load(f)
        for key in ("layer_replication", "use_rslora", "use_dora"):
            adapter_config.pop(key, None)

        temp_dir = tempfile.mkdtemp(prefix="openfly_lora_compat_")
        for name in os.listdir(lora_path):
            src = os.path.join(lora_path, name)
            dst = os.path.join(temp_dir, name)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

        with open(os.path.join(temp_dir, "adapter_config.json"), "w") as f:
            json.dump(adapter_config, f, indent=2)

        model = PeftModel.from_pretrained(policy, temp_dir)
        return model
    finally:
        if temp_dir is not None and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def resolve_unnorm_key(policy, preferred_key, custom_stats_loaded):
    available_stats = getattr(policy, "norm_stats", None)
    if available_stats is None and hasattr(policy, "config"):
        available_stats = getattr(policy.config, "norm_stats", None)

    if not isinstance(available_stats, dict):
        return preferred_key

    if preferred_key in available_stats:
        return preferred_key

    if not custom_stats_loaded and "vln_norm" in available_stats:
        print(f"[Unnorm Fallback] `{preferred_key}` unavailable in base stats; falling back to `vln_norm`.")
        return "vln_norm"

    return preferred_key


def calculate_distance(point1, point2):
    return math.sqrt((point2[0] - point1[0]) ** 2 +
                     (point2[1] - point1[1]) ** 2 +
                     (point2[2] - point1[2]) ** 2)


def getPoseAfterMakeAction(new_pose, action):
    x, y, z, yaw = new_pose

    # Define step size
    step_size = 3.0  # Translation step size (units can be adjusted as needed)

    # Update new_pose based on action value
    if action == 0:
        pass
    elif action == 1:
        x += step_size * math.cos(yaw)
        y += step_size * math.sin(yaw)
    elif action == 2:
        yaw += math.radians(30)
    elif action == 3:
        yaw -= math.radians(30)
    elif action == 4:
        z += step_size
    elif action == 5:
        z -= step_size
    elif action == 6:
        x -= step_size * math.sin(yaw)
        y += step_size * math.cos(yaw)
    elif action == 7:
        x += step_size * math.sin(yaw)
        y -= step_size * math.cos(yaw)
    elif action == 8:
        x += step_size * math.cos(yaw) * 2
        y += step_size * math.sin(yaw) * 2
    elif action == 9:
        x += step_size * math.cos(yaw) * 3
        y += step_size * math.sin(yaw) * 3

    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi

    return [x, y, z, yaw]


class Visualizer:
    def __init__(self, save_path, start_pose, fps=30):
        self.save_path = save_path
        self.fps = fps
        self.writer = None
        self.disabled = False

        # 强制转换为 float，防止传入 Tensor 导致显存泄漏
        self.start_origin_x = float(start_pose[0])
        self.start_origin_y = float(start_pose[1])

        self.map_size = 600
        self.center = self.map_size // 2

        # 动态比例尺
        self.base_scale = 20.0
        self.min_scale = 0.5
        self.current_scale = self.base_scale

        self.traj_history_world = []

        # 预先创建画布
        self.blank_map = np.ones((self.map_size, self.map_size, 3), dtype=np.uint8) * 255
        cv2.line(self.blank_map, (self.center - 10, self.center), (self.center + 10, self.center), (200, 200, 200), 1)
        cv2.line(self.blank_map, (self.center, self.center - 10), (self.center, self.center + 10), (200, 200, 200), 1)

    def get_relative_pos(self, wx, wy):
        dx = wx - self.start_origin_x
        dy = - (wy - self.start_origin_y)
        return dx, dy

    def update_scale(self, current_dx, current_dy):
        max_dist = max(abs(current_dx), abs(current_dy))
        if max_dist < 0.1: return

        safe_radius_px = (self.map_size // 2) * 0.75
        required_scale = safe_radius_px / max_dist

        if required_scale < self.current_scale:
            self.current_scale = required_scale

    def world_to_pixel(self, dx, dy):
        # 坐标映射: dx(北) -> -y(上), dy(东) -> +x(右)
        px = int(self.center + dy * self.current_scale)
        py = int(self.center - dx * self.current_scale)
        return px, py

    def process_frame(self, rgb_img, current_pose, step_idx, action_name, info_text=""):
        if self.disabled:
            return

        # === 安全修正：强制解包 Tensor 为 float ===
        try:
            wx = float(current_pose[0])
            wy = float(current_pose[1])
            wz = float(current_pose[2])
            yaw = float(current_pose[3])
        except Exception:
            wx = current_pose[0].item() if hasattr(current_pose[0], 'item') else current_pose[0]
            wy = current_pose[1].item() if hasattr(current_pose[1], 'item') else current_pose[1]
            yaw = current_pose[3].item() if hasattr(current_pose[3], 'item') else current_pose[3]

        # 1. 计算相对位置
        dx, dy = self.get_relative_pos(wx, wy)
        self.traj_history_world.append((dx, dy))
        self.update_scale(dx, dy)

        # 2. 绘图
        curr_map = self.blank_map.copy()

        # 重绘历史轨迹
        pixels_points = []
        for w_pos in self.traj_history_world:
            pixels_points.append(self.world_to_pixel(w_pos[0], w_pos[1]))

        if len(pixels_points) > 1:
            pts = np.array(pixels_points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(curr_map, [pts], False, (0, 0, 255), 2, cv2.LINE_AA)

        # 3. 画箭头
        cx, cy = self.world_to_pixel(dx, dy)
        arrow_len = 20

        # === 核心修正 1：方向反转 ===
        # 你的反馈是：无人机右转(Yaw减少)，箭头却左转(Yaw增加)
        # 原始代码是 yaw - pi/2。若 yaw 变小，(yaw - pi/2) 变小(CCW)，屏幕上确实是向左。
        # 修复：改为 (-yaw) - pi/2。若 yaw 变小(右转)，(-yaw) 变大，箭头顺时针转(右转)，符合直觉。
        map_yaw = (-yaw) - (math.pi / 2)

        end_x = int(cx + arrow_len * math.cos(map_yaw))
        end_y = int(cy + arrow_len * math.sin(map_yaw))

        cv2.arrowedLine(curr_map, (cx, cy), (end_x, end_y), (255, 0, 0), 2, tipLength=0.3)
        cv2.circle(curr_map, (cx, cy), 3, (0, 255, 0), -1)

        # 4. 拼接
        if hasattr(rgb_img, 'cpu'): rgb_img = rgb_img.cpu().numpy()

        h, w, _ = rgb_img.shape
        map_resized = cv2.resize(curr_map, (h, h))
        vis_frame = np.hstack([rgb_img, map_resized])

        # --- 新增：动态计算信息面板大小 ---
        # --- 新增：智能换行函数 ---
        def wrap_text(text, max_chars_per_line=50):
            """将长文本按最大字符数换行，返回行列表"""
            lines = []
            while len(text) > max_chars_per_line:
                # 尽量在空格处换行，避免拆单词
                split_point = text.rfind(' ', 0, max_chars_per_line)
                if split_point == -1:  # 没有空格，强制截断
                    split_point = max_chars_per_line
                lines.append(text[:split_point])
                text = text[split_point:].lstrip()
            lines.append(text)
            return lines

        # --- 构建 info_lines ---
        info_lines = [
            f"Step: {step_idx} | Action: {action_name}",
            f"Scale: 1m = {self.current_scale:.1f}px",
        ]

        # 处理指令文本，自动换行
        instr_lines = wrap_text(f"Instr: {info_text}", max_chars_per_line=60)
        info_lines.extend(instr_lines)

        # 过滤空行
        info_lines = [line for line in info_lines if line]

        font_face = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        padding = 12
        line_gap = 5

        # 计算每行文字尺寸
        text_sizes = []
        for line in info_lines:
            (text_w, text_h), _ = cv2.getTextSize(line, font_face, font_scale, thickness)
            text_sizes.append((text_w, text_h))

        if text_sizes:
            max_text_w = max(w for w, h in text_sizes)
            total_text_h = sum(h for w, h in text_sizes) + line_gap * (len(text_sizes) - 1)

            bg_w = min(max_text_w + 2 * padding, vis_frame.shape[1] // 2)
            bg_h = min(total_text_h + 2 * padding, vis_frame.shape[0] // 2)

            # 绘制动态背景
            overlay = vis_frame.copy()
            cv2.rectangle(overlay, (0, 0), (bg_w, bg_h), (0, 0, 0), -1)
            alpha = 0.6
            vis_frame = cv2.addWeighted(overlay, alpha, vis_frame, 1 - alpha, 0)

            # 绘制文字
            y_offset = padding + text_sizes[0][1]
            for i, line in enumerate(info_lines):
                if line:
                    cv2.putText(vis_frame, line, (padding, y_offset),
                                font_face, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                    if i < len(text_sizes) - 1:
                        y_offset += text_sizes[i][1] + line_gap
        # --- 新增结束 ---

        # 5. 写入视频
        try:
            if self.writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                full_h, full_w, _ = vis_frame.shape
                self.writer = cv2.VideoWriter(self.save_path, fourcc, self.fps, (full_w, full_h))
                if not self.writer.isOpened():
                    print(f"[Video Warning] Failed to open video writer: {self.save_path}. Disable recording for this sample.")
                    self.disabled = True
                    self.writer = None
                    return

            frames_to_repeat = 15
            for _ in range(frames_to_repeat):
                self.writer.write(vis_frame)
        except Exception as e:
            print(f"[Video Warning] Failed to write video frame: {e}. Disable recording for this sample.")
            if self.writer is not None:
                self.writer.release()
            self.writer = None
            self.disabled = True

    def release(self):
        if self.writer:
            self.writer.release()
            self.writer = None

def get_depth_sensing(env_bridge):
    try:
        camera_name = "0"
        responses = env_bridge._client.simGetImages([
            airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, True, False)
        ])

        if not responses:
            return 100.0, 100.0, 100.0

        response = responses[0]
        img1d = np.array(response.image_data_float, dtype=np.float32)
        depth_img = img1d.reshape(response.height, response.width)

        # ROI 裁剪
        h, w = depth_img.shape
        h_start = int(h * 0.4)
        h_end = int(h * 0.7)
        depth_roi = depth_img[h_start:h_end, :]

        # 区域切割：让左右各占40%，中间20%
        left_width = int(w * 0.49)
        right_width = int(w * 0.49)

        img_left = depth_roi[:, :left_width]
        img_front = depth_roi[:, left_width:w - right_width]
        img_right = depth_roi[:, w - right_width:]

        # === 修改结束 ===

        def safe_min(arr):
            arr = np.minimum(arr, 100.0)
            valid_pixels = arr[arr > 0.2]
            if valid_pixels.size == 0:
                return 100.0
            return np.min(valid_pixels)

        min_left = safe_min(img_left)
        min_front = safe_min(img_front)
        min_right = safe_min(img_right)

        return min_front, min_left, min_right

    except Exception as e:
        print(f"[Depth Error] {e}")
        # 发生错误时，返回“安全”，避免程序崩溃
        return 20.0, 20.0, 20.0


class SafetyShield:
    def __init__(self, env_bridge):
        self.env_bridge = env_bridge
        # 安全缓冲距离 (米)：比如前方有墙在 3.1米，你想走 3米
        # 如果缓冲是 0.5米，安全线是 2.6米，那么 3米的动作就会被拦截
        self.buffer_dist = 1.0

        # 动作ID -> 物理前进距离 (米) 的映射表
        # 基于你的 getPoseAfterMakeAction 函数逻辑：
        # Action 1 (Forward) = step_size (3.0m)
        # Action 8 (Fwd6)    = step_size * 2 (6.0m)
        # Action 9 (Fwd9)    = step_size * 3 (9.0m)
        self.action_dist_map = {
            0: 0.0,  # Stop
            1: 3.0,  # Forward
            2: 0.0,  # Left (原地旋转，不计入前方碰撞)
            3: 0.0,  # Right
            4: 0.0,  # Up
            5: 0.0,  # Down
            6: 0.0,  # MoveL (侧向移动暂忽略前方检测)
            7: 0.0,  # MoveR
            8: 6.0,  # Fwd6
            9: 9.0  # Fwd9
        }

    def check_safety(self, action_id):
        """
        输入：拟执行的动作 ID
        输出：(is_safe: bool, obstacle_dist: float)
        """
        # 1. 获取感知数据 (调用你已有的深度感知函数)
        # 返回值顺序是 (前, 左, 右)，我们只取前方 min_front
        try:
            d_front, _, _ = get_depth_sensing(self.env_bridge)
        except Exception as e:
            print(f"SafetyShield Sensing Error: {e}")
            return True, 99.9  # 感知失败时，为了防卡死，默认放行或按需处理

        # 2. 获取该动作计划前进的距离
        intended_dist = self.action_dist_map.get(action_id, 0.0)

        # 3. 如果是原地动作 (距离为0)，直接放行
        if intended_dist <= 0.1:
            return True, d_front

        # 4. 计算安全阈值
        # 允许的最大距离 = 障碍物距离 - 缓冲距离
        safety_limit = d_front - self.buffer_dist

        # 5. 判定逻辑
        if intended_dist > safety_limit:
            # 动作距离 3.0 > 安全限度 2.5 -> 碰撞风险 -> 拦截
            return False, d_front
        else:
            # 动作距离 3.0 <= 安全限度 5.0 -> 安全 -> 放行
            return True, d_front


class Arbiter:
    def __init__(self, agent_policy, agent_processor, planner_model, safety_shield, env_bridge):
        self.agent_policy = agent_policy  # OpenFly (System 1)
        self.agent_processor = agent_processor
        self.planner = planner_model  # LLM Planner (System 2)
        self.safety_shield = safety_shield  # Hard Constraint
        self.env_bridge = env_bridge  # 用于获取深度进行重置检查

        # 状态机
        self.mode = "AGENT"  # 初始模式
        self.last_mode = "AGENT"  # 上一帧模式 (用于死锁检测)

        # 死锁检测计数器
        self.force_forward_counter = 0

        # === [新增] 语义重置需要的状态变量 === 26.2.28
        self.current_instruction = None  # 当前生效的指令（Arbiter内部维护）
        self.blocked_image = None  # 撞墙瞬间的视野图
        self.detour_history = []  # 避障动作历史记录
        self.action_name_map = {2: "Left", 3: "Right"}  # 将ID转为大模型能懂的英文单词
        # ==================================

    def decide_step(self, image_list, text_instruction, action_history, current_image):
        """
        核心调度函数。
        返回：action_id (int)
        """

        # =======================================================
        # 模式 A: AGENT (System 1 正常导航)
        # =======================================================
        if self.mode == "AGENT":
            # 1. 让 OpenFly 预测动作
            # 注意：这里直接调用 myeval0.py 里的全局函数 get_action
            action = get_action(
                self.agent_policy,
                self.agent_processor,
                image_list,
                text_instruction,
                action_history,
                if_his=True,
                his_step=2
            )

            # 2. 死锁熔断机制 (Deadlock Check)
            # 场景：刚从 Planner 切回来，OpenFly 因为历史帧原因，可能想立刻回头(转回障碍物)
            # 逻辑：如果是 Planner 刚交接完的第一帧，且 OpenFly 想转弯，强制改为前进动作刷新视野
            if self.last_mode == "PLANNER":
                # 只有当试图转弯/停止时才干预 (2=Left, 3=Right, 0=Stop)
                # 强制注入 "Forward" (Action 1)
                if action in [0, 2, 3, 6, 7]:
                    print(f"[Arbiter] Deadlock Shield: Force Forward Injection!")
                    self.last_mode = "AGENT"  # 标记状态已处理
                    return 1  # Force Forward 3m
                self.last_mode = "AGENT"  # 标记状态已处理

            # 3. 防护层检查 (Safety Check)
            is_safe, obs_dist = self.safety_shield.check_safety(action)

            if is_safe:
                return action
            else:
                # 触发拦截！
                print(f"[Arbiter] Safety Shield Triggered! Dist: {obs_dist:.2f}m. Switch to PLANNER.")
                # === [新增] 记录撞墙瞬间的图像，并清空历史动作 ===26.2.28
                self.blocked_image = current_image.copy()  # 深度拷贝当前帧备用
                self.detour_history = []  # 清空之前的绕行记忆
                # ===============================================
                self.last_mode = "AGENT"
                self.mode = "PLANNER"
                return 0  # 这一帧先刹车 (Stop)，下一帧交给 Planner 处理

        # =======================================================
        # 模式 B: PLANNER (System 2 异常脱困)
        # =======================================================
        elif self.mode == "PLANNER":
            # 1. 视觉重置检查 (Visual Reset Check)
            # 获取当前正前方深度
            try:
                d_front, _, _ = get_depth_sensing(self.env_bridge)
            except:
                d_front = 0.0

            # 阈值判定：如果你定义的豁然开朗是 8米
            if d_front > 10.0:
                print(f"[Arbiter] Visual Reset Success! (Front: {d_front:.1f}m > 8m). Handover to AGENT.")
                # === [新增] 调用 Planner 对比两张图，生成拼接新指令 ===26.2.28
                if self.planner is not None and self.blocked_image is not None:
                    new_text = self.planner.get_new_instruction(
                        img_blocked=self.blocked_image,  # 撞墙前的图
                        img_clear=current_image,  # 当前开朗的图
                        original_text=text_instruction,  # 原指令
                        detour_history=self.detour_history  # 绕行方向列表
                    )
                    self.current_instruction = new_text  # 存储新指令
                else:
                    self.current_instruction = text_instruction  # 兜底机制
                # ========================================================
                self.last_mode = "PLANNER"
                self.mode = "AGENT"


                # 递归调用自己，立即让 OpenFly 接管这一帧，不浪费时间
                return self.decide_step(image_list, text_instruction, action_history, current_image)

            #判空
            if self.planner is None:
                print("[Arbiter] No planner available, random fallback.")
                return random.choice([2, 3])

            # 2. 调用 LLM Planner 生成脱困指令
            # 假设 planner.py 里有一个 get_recovery_action 方法
            # 输入：当前 RGB 图，当前的障碍物提示
            print(f"[Arbiter] System 2 Planning... (Obstacle at {d_front:.1f}m)")

            planner_action = self.planner.get_recovery_action(
                rgb_image=current_image,
                instruction=text_instruction,
                obstacle_dist=d_front
            )
            # === [新增] 记录避障历史给大模型当里程计 ===26.2.28
            if planner_action in self.action_name_map:
                self.detour_history.append(self.action_name_map[planner_action])
            # =========================================
            return planner_action

        return 0  # Fallback


def main():
    global ACTIVE_UNNORM_KEY
    eval_info = "configs/eval_test.json"

    f = open(eval_info, 'r')
    all_eval_info = json.loads(f.read())
    f.close()

    # Load model (System 1: OpenFly)
    model_name_or_path = "./models/openfly-agent-7b"
    processor = AutoProcessor.from_pretrained(model_name_or_path)
    policy = AutoModelForVision2Seq.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        # `low_cpu_mem_usage=True` may keep parts of the model on meta tensors on
        # older eval environments, which can silently degrade action generation.
        # Prefer the safer full materialization path for evaluation.
        low_cpu_mem_usage=False,
        trust_remote_code=True,
    ).to(MODEL_DEVICE)

    # === 调试开关：是否加载 LoRA 权重 ===
    lora_path = os.path.join(RUN_DIR, "lora_weights")
    if LOAD_LORA and os.path.exists(lora_path):
        print(f"Loading LoRA weights from {lora_path}...")
        policy = load_lora_compat(policy, lora_path)
        policy = policy.merge_and_unload()
        print("LoRA merged into base model successfully!")
    elif LOAD_LORA:
        print(f"[Eval Artifact Warning] Expected LoRA weights but directory is missing: {lora_path}")
    elif not LOAD_LORA:
        print("Skipping LoRA loading because OPENFLY_LOAD_LORA=0")

    # === 调试开关：是否注入微调阶段的动作统计数据 ===
    stats_path = os.path.join(RUN_DIR, "dataset_statistics.json")
    custom_stats_loaded = False
    if LOAD_CUSTOM_STATS and os.path.exists(stats_path):
        print(f"Loading custom dataset statistics from {stats_path}...")
        with open(stats_path, "r") as f:
            custom_norm_stats = json.load(f)

        # 将新字典强行覆盖基础模型的旧字典
        policy.norm_stats = custom_norm_stats
        if hasattr(policy, "config"):
            policy.config.norm_stats = custom_norm_stats
        print("Custom dataset statistics injected successfully!")
        custom_stats_loaded = True
    elif not LOAD_CUSTOM_STATS:
        print("Skipping custom dataset statistics because OPENFLY_LOAD_CUSTOM_STATS=0")
    else:
        print(f"Warning: {stats_path} not found. Actions may decode incorrectly.")

    ACTIVE_UNNORM_KEY = resolve_unnorm_key(policy, UNNORM_KEY, custom_stats_loaded)
    print(f"Using unnorm key: {ACTIVE_UNNORM_KEY}")

    intent_head_path = os.path.join(RUN_DIR, "intent_head.pt")
    if SHOW_INTENT_HEAD and os.path.exists(intent_head_path) and hasattr(policy, "load_intent_head"):
        print(f"Loading intent head from {intent_head_path}...")
        policy.load_intent_head(intent_head_path)
        print("Intent head loaded successfully!")
    elif SHOW_INTENT_HEAD:
        print(f"Intent head not loaded. Missing file or unsupported policy: {intent_head_path}")
    # ==========================================================
    # ==========================================

    # Load Planner (System 2: LLM Planner)
    # [新增] 初始化 LLM Planner
    print("Loading LLM Planner (System 2)...")
    try:
        planner_model = LLMPlanner(device=MODEL_DEVICE)
    except Exception as e:
        print(f"Warning: Failed to load LLMPlanner: {e}")
        planner_model = None

    # Test metrics
    acc = 0
    stop = 0
    data_num = 0
    MAX_STEP = 100

    # Group by environment type
    env_groups = {}
    for item in all_eval_info:
        env_type = item["image_path"].split("/")[0]  # Get environment type
        if env_type not in env_groups:
            env_groups[env_type] = []
        env_groups[env_type].append(item)

    # Process each environment type sequentially
    ACTION_NAMES = ["Stop", "Forward", "Left", "Right", "Up", "Down", "MoveL", "MoveR", "Fwd6", "Fwd9"]
    for env_name, eval_info in env_groups.items():
        print(f"Starting evaluation of environment: {env_name}, with {len(eval_info)} data entries")
        time.sleep(5)

        # Create appropriate environment bridge based on environment type
        if "airsim" in env_name:
            env_bridge = AirsimBridge(env_name)
            pos_ratio = 1.0
        elif "ue" in env_name:
            env_bridge = UEBridge(ue_ip="127.0.0.1", ue_port="9000", env_name=env_name)
            pos_ratio = 1.0
        elif "gs" in env_name:
            env_bridge = GSBridge(env_name)
            pos_ratio = 5.15
        else:
            print(f"Unknown environment type: {env_name}, skipping")
            continue

        # Evaluate all data for current environment
        for idx, item in enumerate(eval_info):
            acts = []  # Reset action list

            pos_list = item['pos']
            text = item['gpt_instruction']
            start_postion = pos_list[0]
            start_yaw = item['yaw'][0]
            new_pose = [start_postion[0], start_postion[1], start_postion[2], start_yaw]
            end_position = pos_list[-1]

            # 这一行保留，让你知道当前跑到了第几个 sample
            print(f"Sample {idx}: {start_postion} -> {end_position}, initial heading: {start_yaw}")

            stop_error = 1
            image_error = False

            # 初始化视频录制。通过 OPENFLY_SAVE_EVAL_VIDEO=0 可安全关闭写盘，避免 test_vis 挤满。
            vis_tool = None
            if SAVE_EVAL_VIDEO:
                video_dir = f"test_vis/{env_name}/videos"
                os.makedirs(video_dir, exist_ok=True)
                video_path = f"{video_dir}/sample_{idx}.mp4"
                vis_tool = Visualizer(save_path=video_path, start_pose=new_pose, fps=30)

            # Set camera pose
            pitch = -45.0 if 'high' in item['image_path'] else 0.0

            # === 【修复 2：增加物理稳定与双重设置，解决位置错乱】 ===
            # 第一次设置
            env_bridge.set_camera_pose(
                start_postion[0] / pos_ratio,
                start_postion[1] / pos_ratio,
                start_postion[2] / pos_ratio,
                pitch,
                np.rad2deg(start_yaw),
                0
            )
            time.sleep(0.5)  # 等待物理引擎结算
            # 第二次设置 (强制覆盖任何可能的碰撞残留状态)
            env_bridge.set_camera_pose(
                start_postion[0] / pos_ratio,
                start_postion[1] / pos_ratio,
                start_postion[2] / pos_ratio,
                pitch,
                np.rad2deg(start_yaw),
                0
            )
            time.sleep(0.2)
            # =====================================================

            # ------------------------------------------------------------------
            # [架构初始化] 为当前 Sample 实例化防护层与仲裁器
            # ------------------------------------------------------------------
            # 1. 实例化防护层 (传入 env_bridge 以便获取深度图)
            safety_shield = SafetyShield(env_bridge)

            # 2. 实例化仲裁器 (传入所有大脑：Policy, Planner 和 SafetyShield)
            # 仲裁器会在每一轮 sample 开始时重置状态 (Mode=AGENT)
            arbiter = Arbiter(
                agent_policy=policy,
                agent_processor=processor,
                planner_model=planner_model,
                safety_shield=safety_shield,
                env_bridge=env_bridge
            )
            # === [新增] 初始化 Arbiter 的当前指令 ===26.2.28
            arbiter.current_instruction = text
            # ========================================
            step = 0
            flag_osr = 0
            image_list = []
            env_bridge.pass_len = 1e-3
            old_pose = new_pose

            while step < MAX_STEP:
                try:
                    raw_image = env_bridge.get_camera_data()

                    # frame_dir = f"test_vis/{env_name}/sample_{idx}"
                    # os.makedirs(frame_dir, exist_ok=True)
                    # cv2.imwrite(f"{frame_dir}/step_{step:03d}.jpg", raw_image)
                    image = raw_image

                    image_list.append(image)

                    # ----------------------------------------------------------
                    # [关键修改] 调用层级式架构获取动作
                    # 原代码: model_action = get_action(...)
                    # 新逻辑: 委托给 Arbiter 进行 System 1/2 调度和安全拦截
                    # ----------------------------------------------------------
                    model_action = arbiter.decide_step(
                        image_list=image_list,  # 历史图像 (给 OpenFly 用)
                        text_instruction=arbiter.current_instruction,  # <--- [修改] 传入 arbiter 维护的最新指令26.2.28
                        action_history=acts,  # 动作历史
                        current_image=image  # 当前图像 (给 Planner/Safety 用)
                    )
                    # === [新增] 将最新指令同步给主循环的 text 变量，用于视频界面显示 ===26.2.28
                    text = arbiter.current_instruction
                    # ==========================================================
                    # ----------------------------------------------------------

                    acts.append(model_action)
                    new_pose = getPoseAfterMakeAction(new_pose, model_action)

                    # === 详细输出已注释 ===
                    print(f"Environment: {env_name}, Sample: {idx}, Step: {step}, Action: {model_action}, New position: {new_pose}, Mode: {arbiter.mode}")

                    act_name = ACTION_NAMES[model_action] if model_action < len(ACTION_NAMES) else str(model_action)

                    # [可视化] 在视频左上角增加当前模式显示 (Mode: AGENT / PLANNER)
                    vis_info = text + f" [Mode: {arbiter.mode}]"

                    if vis_tool is not None:
                        vis_tool.process_frame(
                            rgb_img=raw_image,
                            current_pose=old_pose,
                            step_idx=step,
                            action_name=act_name,
                            info_text=vis_info
                        )

                    env_bridge.set_camera_pose(
                        new_pose[0] / pos_ratio,
                        new_pose[1] / pos_ratio,
                        new_pose[2] / pos_ratio,
                        pitch,
                        np.rad2deg(new_pose[3]),
                        0
                    )
                    env_bridge.pass_len += calculate_distance(old_pose, new_pose)
                    dis = calculate_distance(end_position, new_pose)
                    if dis < 20 and flag_osr != 2:
                        flag_osr = 2
                        env_bridge.osr.append(1)
                    old_pose = new_pose

                    # === 【修复 1：防止 Planner 思考时的 Stop 导致退出】 ===
                    if model_action == 0:
                        # 只有在 AGENT 模式下，且确实是模型输出的 Stop，才结束
                        if arbiter.mode == "AGENT":
                            print(f"[Main] Agent decided to STOP. Mission End.")
                            stop_error = 0
                            break
                        else:
                            # Planner 模式下的 0 只是悬停/刹车，继续循环，让 LLM 在下一帧接管
                            pass
                    # ===================================================

                    step += 1
                except Exception as e:
                    print(f"Error processing image: {e}")
                    image_error = True
                    if vis_tool is not None:
                        vis_tool.release()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break

            if vis_tool is not None:
                vis_tool.release()

            dis = calculate_distance(end_position, new_pose)
            env_bridge.traj_len = calculate_distance(end_position, start_postion)
            env_bridge.distance_to_goal.append(dis)
            if dis < 20:
                env_bridge.success.append(1)
                env_bridge.spl.append(env_bridge.traj_len / env_bridge.pass_len)
            else:
                env_bridge.success.append(0)
                env_bridge.spl.append(0)
            if flag_osr == 0:
                env_bridge.osr.append(0)

            # === 单条结果打印 ===
            env_bridge.print_info()

            if image_error:
                continue

        # === 统计并打印平均指标及成功案例 ===
        print(f"\n[{env_name}] Environment Evaluation Results:")

        avg_sr = np.mean(env_bridge.success) * 100 if env_bridge.success else 0.0
        avg_osr = np.mean(env_bridge.osr) * 100 if env_bridge.osr else 0.0
        avg_ne = np.mean(env_bridge.distance_to_goal) if env_bridge.distance_to_goal else 0.0
        avg_spl = np.mean(env_bridge.spl) * 100 if env_bridge.spl else 0.0

        # === [新增需求] 提取成功案例的索引 ===
        # 遍历 env_bridge.success 列表，找出所有值为 1 的下标
        success_indices = [i for i, s in enumerate(env_bridge.success) if s == 1]

        print(f"SR:  {avg_sr:.2f}%")
        print(f"OSR: {avg_osr:.2f}%")
        print(f"NE:  {avg_ne:.2f}")
        print(f"SPL: {avg_spl:.2f}%")
        print(f"Success Sample IDs: {success_indices}")  # <--- 这里会打印 [0, 5, 12] 这种列表
        print("-" * 40)
        # ========================================================

        # Clean up environment resources
        print(f"Completed evaluation of environment {env_name}")
        kill_env_process("AirVLN")
        kill_env_process("guangzhou")
        kill_env_process("shanghai")
        kill_env_process("CitySample")
        kill_env_process("CrashReport")

        del env_bridge
        import gc
        gc.collect()

    # Final results
    final_acc = acc / data_num if data_num > 0 else 0
    final_stop = 1 - stop / data_num if data_num > 0 else 0

    print(f"\nEvaluation complete!")
    print(f"Total samples: {data_num}")
    print(f"Final accuracy: {final_acc:.4f}")
    print(f"Final stop rate: {final_stop:.4f}")


if __name__ == '__main__':
    main()
