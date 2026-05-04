# scripts/sim/fake_bridge.py
import socket
import argparse
import yaml
import os
import json

class FakeTCPServer:
    def __init__(self, host='0.0.0.0', port=9999):
        self.server_address = (host, port)
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # 允许端口复用，防止重启脚本时报错端口被占用
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind(self.server_address)
        self.server_socket.listen(1)
        print(f"[Fake Bridge] 监听端口 {host}:{port} -> 只存数据，不搞渲染！")

    def accept_connection(self):
        conn, addr = self.server_socket.accept()
        print(f"[Fake Bridge] C++ 寻路节点已连接: {addr}")
        return conn

def load_config(config_file):
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    return config['thread_params']

def handle_planner_fake(config_params):
    tcp_server = FakeTCPServer(port=config_params['aim_port'])
    
    while True:
        print("\n[Fake Bridge] 等待 C++ 节点发送轨迹...")
        conn = tcp_server.accept_connection()
        
        current_path = ""
        current_poses = []
        
        while True:
            try:
                data = conn.recv(1024).decode()
            except Exception as e:
                break
                
            if not data:
                # 连接断开，保存最后一条轨迹
                if current_path and current_poses:
                    save_trajectory(current_path, current_poses)
                break 

            # 因为去掉了 sleep，TCP 可能会发生“粘包”(把两三个数据包合并了)
            # 我们直接把收到的数据中的 "path:" 替换一下来稳妥解析
            if "path:" in data:
                # 如果已经有一条轨迹的数据了，先存下来
                if current_path and current_poses:
                    save_trajectory(current_path, current_poses)
                
                parts = data.split("path:")
                current_path = parts[1].split(',')[0].strip() # 提取路径
                current_poses = []
                print(f"[Fake Bridge] 开始记录新轨迹: {current_path}")
                continue

            # 解析坐标
            try:
                # 处理可能粘包的情况 (例如 "1,2,3,4,5,61,2,3,4,5,6")
                # 简单起见，我们假设数据是以逗号分隔的
                values = data.replace('\n', '').split(',')
                pose = [float(v) for v in values if v.strip()]
                
                # 确保是 6 个坐标值 (x, y, z, pitch, yaw, roll)
                if len(pose) >= 6:
                    current_poses.append(pose[:6])
            except ValueError:
                pass

def save_trajectory(folder_path, poses):
    # folder_path 长这样: uav_vln_data/env_airsim_16/low_long/20260312_194752/
    os.makedirs(folder_path, exist_ok=True)
    # 强制在当前时间戳文件夹下命名为 poses.json
    json_path = os.path.join(folder_path, "poses.json") 
    with open(json_path, 'w') as f:
        json.dump(poses, f, indent=4)
    print(f"[Fake Bridge] ✅ 成功保存 {len(poses)} 个坐标点至 -> {json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='env_airsim_16', help="input env name")
    args = parser.parse_args()

    config_file = "configs/" + args.env + ".yaml"
    planner_configs = load_config(config_file)

    # 测试阶段，我们只启动第一个线程配置
    handle_planner_fake(planner_configs[0])