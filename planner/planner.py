import os
import cv2
import base64
import random
import time
import json
import re
from http import HTTPStatus
from pathlib import Path  # 新增
from dotenv import load_dotenv  # 新增

# 加载自定义 .key 文件
key_file = Path(__file__).parent.parent / '.key'
if key_file.exists():
    load_dotenv(dotenv_path=key_file)
else:
    # 尝试从环境变量获取（兼容其他部署方式）
    pass

import dashscope
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

if not dashscope.api_key:
    raise ValueError("DASHSCOPE_API_KEY not found! Please create .key file in project root or set environment variable.")


class LLMPlanner:
    def __init__(self, device="cpu"):
        """
        初始化 LLM Planner
        :param device: 虽然 API 调用不需要本地显存，但为了保持接口一致性保留参数
        """
        print("[System 2] Initializing Qwen-VL Planner (Cloud API)...")
        # 动作 ID 映射 (参考 myeval0.py 的 ACTION_NAMES)
        # 2: Left (左转)
        # 3: Right (右转)
        self.action_map = {
            "left": 2,
            "right": 3
        }

    def _encode_image(self, cv2_img):
        """
        辅助函数：将 OpenCV 图像转为 Base64，并进行压缩以节省成本和时间
        """
        # 1. 缩放图像 (Cost Saving):
        # 将长边限制在 512 像素，对于判断大方向足够了，能显著减少 Token 和延迟
        h, w = cv2_img.shape[:2]
        scale = 512 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_img = cv2.resize(cv2_img, (new_w, new_h))

        # 2. 编码为 JPG
        _, buffer = cv2.imencode('.jpg', resized_img)
        return base64.b64encode(buffer).decode('utf-8')

    def get_recovery_action(self, rgb_image, instruction, obstacle_dist):
        """
        核心接口：被 Arbiter 调用
        :param rgb_image: 当前帧 RGB 图像 (numpy array)
        :param instruction: 原始导航指令 (str)
        :param obstacle_dist: 防护层检测到的前方障碍物距离 (float)
        :return: action_id (int) -> 2 (Left) or 3 (Right)
        """
        try:
            # 1. 图像编码
            base64_img = self._encode_image(rgb_image)
            img_prefix = "data:image/jpeg;base64,"

            # 2. 构建 Prompt (精简版)
            # System 1 已经失败了，System 2 的目标很简单：找路。
            # 我们不需要复杂的思维链，只需要快速的直觉判断。
            prompt = (
                f"你是一个无人机导航助手。当前任务是：{instruction}。\n"
                f"警告：前方 {obstacle_dist:.1f} 米处检测到障碍物，即将发生碰撞。\n"
                "请观察当前视野，判断哪个方向（左边还是右边）看起来更空旷、更安全,更有利于完成任务？\n"
                "如果是左边更空旷，请输出 'Left'。\n"
                "如果是右边更空旷，请输出 'Right'。\n"
                "请只输出一个单词，不要包含任何标点或其他解释。"
            )

            # 3. 调用千问 VL 模型 (qwen-vl-plus 或 qwen-vl-max)
            # qwen-vl-plus 性价比比较高，速度也快
            start_time = time.time()

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"image": img_prefix + base64_img},
                        {"text": prompt}
                    ]
                }
            ]

            response = dashscope.MultiModalConversation.call(
                model='qwen3-vl-plus',
                messages=messages
            )

            latency = time.time() - start_time

            # 4. 解析结果
            if response.status_code == HTTPStatus.OK:
                # === [修改 3：增强型解析，兼容 List 和 String] ===
                content = response.output.choices[0].message.content

                # 如果返回的是 List (如 [{'text': 'Left'}])
                if isinstance(content, list):
                    if len(content) > 0 and 'text' in content[0]:
                        text_output = content[0]['text']
                    else:
                        text_output = str(content)  # 强转
                # 如果返回的是 String
                else:
                    text_output = content

                text_output = text_output.strip().lower()
                # ==============================================
                # text_output = response.output.choices[0].message.content.strip().lower()
                # print(f"[Planner] Qwen Response: '{text_output}' (Time: {latency:.2f}s)")

                # 简单的关键词匹配
                if "left" in text_output:
                    return self.action_map["left"]
                elif "right" in text_output:
                    return self.action_map["right"]
                else:
                    print(f"[Planner] Unknown response, defaulting to Random.")
                    return random.choice([2, 3])
            else:
                print(f"[Planner] API Error: {response.code} - {response.message}")
                # API 挂了，随机选一个方向脱困，总比卡死好
                return random.choice([2, 3])

        except Exception as e:
            print(f"[Planner] Exception: {e}")
            return random.choice([2, 3])

    # =====================================================================
    # [新增] 避障成功后，用于语义重置和生成新指令的方法
    # =====================================================================
    def get_new_instruction(self, img_blocked, img_clear, original_text, detour_history):
        """
        核心接口：被 Arbiter 在 Visual Reset 成功时调用
        :param img_blocked: 撞墙/避障前的那一帧 RGB 图像
        :param img_clear: 豁然开朗（当前）的那一帧 RGB 图像
        :param original_text: 原始的导航指令 (str)
        :param detour_history: 避障期间执行的动作历史，如 ["Right", "Right"]
        :return: new_instruction (str) 修正后的纯英文导航指令
        """
        try:
            print("[Planner] Generating new semantic instruction based on detour history...")

            # 1. 编码两张图片
            base64_blocked = self._encode_image(img_blocked)
            base64_clear = self._encode_image(img_clear)
            img_prefix = "data:image/jpeg;base64,"

            # 2. 将 detour_history 列表转为可读的字符串 (例如: "Right, Right")
            history_str = ", ".join(detour_history) if detour_history else "None"

            # 3. 构建强大的 Prompt
            # 前半部分用中文确保大模型完全理解逻辑，后半部分用强烈约束限制输出为英文
            prompt = (
                f"你是一个无人机导航专家。我们的原始导航任务是：'{original_text}'。\n"
                f"【历史背景】：图 1 是无人机之前的视野，当时正前方被障碍物阻挡，偏离了原有路线。\n"
                f"为了避开图 1 中的障碍物，无人机执行了以下绕行动作：[{history_str}]。\n"
                f"【当前状态】：图 2 是无人机绕过障碍物后的当前视野，目前前方已经开阔。\n"
                f"【任务】：由于发生了绕行，无人机的朝向已经改变。请对比图 1 和图 2，结合绕行动作，推测原始任务目标在当前图 2 视野中的大致方位。\n"
                f"请生成一句简短的“导航修正指令”，附加在原指令之后，以引导无人机重新找回目标。\n"
                f"【严格约束】：\n"
                f"1. 你的分析可以在脑内进行，但输出必须是纯英文（Pure English）！因为下游自动驾驶模型只懂英文。\n"
                f"2. 修正指令的格式应类似于：{original_text} [The target is now on your left, turn left and keep moving forward to a grey building.]\n"
                f"3. 请务必将最终的纯英文指令包裹在 <instruction> 和 </instruction> 标签中，不要输出任何额外的中文字符或推理过程！"
            )

            start_time = time.time()

            # 构建包含两张图的 messages
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"text": "图 1（避障前）："},
                        {"image": img_prefix + base64_blocked},
                        {"text": "图 2（避障后）："},
                        {"image": img_prefix + base64_clear},
                        {"text": prompt}
                    ]
                }
            ]

            # 4. 调用千问 API
            response = dashscope.MultiModalConversation.call(
                model='qwen3-vl-plus',
                messages=messages
            )

            latency = time.time() - start_time

            # 5. 解析并提取 <instruction> 内容
            if response.status_code == HTTPStatus.OK:
                content = response.output.choices[0].message.content

                # 兼容返回格式处理
                if isinstance(content, list):
                    text_output = content[0]['text'] if len(content) > 0 and 'text' in content[0] else str(content)
                else:
                    text_output = content

                print(f"[Planner] Raw Qwen Response (Time: {latency:.2f}s):\n{text_output}")

                # 使用正则表达式提取标签内的内容 (忽略大小写)
                match = re.search(r'<instruction>(.*?)</instruction>', text_output, re.IGNORECASE | re.DOTALL)
                if match:
                    new_instruction = match.group(1).strip()
                    print(f"[Planner] Extracted New Instruction: {new_instruction}")
                    return new_instruction
                else:
                    print("[Planner] Regex match failed. Fallback to original instruction.")
                    return original_text
            else:
                print(f"[Planner] API Error: {response.code} - {response.message}. Fallback to original instruction.")
                return original_text

        except Exception as e:
            print(f"[Planner] Exception in get_new_instruction: {e}")
            return original_text

# 简单测试代码
if __name__ == "__main__":
    # 模拟一张黑图片测试 API 连通性
    import numpy as np

    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    planner = LLMPlanner()
    action = planner.get_recovery_action(dummy_img, "Find the kitchen", 1.5)
    print(f"Test Action ID: {action}")