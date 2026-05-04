"""bridge_dataset dataset."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np
from pathlib import Path
import glob
from PIL import Image
import numpy as np
import json
import random


# 记录起始帧、拐点帧以及当前帧

class Builder(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for trajectory dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
      '1.0.0': 'Initial release.',
    }
    
    def _info(self) -> tfds.core.DatasetInfo:
        """Returns the dataset metadata."""
        return tfds.core.DatasetInfo(
            builder=self,
            description="Dataset of trajectories where each step has the following fields: steps, episode_metadata.",
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'action': tfds.features.Tensor(shape=(8,), dtype=tf.float32),
                    'intent': tfds.features.Text(),
                    'intent_loss_mask': tfds.features.Scalar(dtype=tf.bool),
                    'turn_bucket': tfds.features.Scalar(dtype=tf.int64),
                    'event_label': tfds.features.Scalar(dtype=tf.int64),
                    'event_loss_mask': tfds.features.Scalar(dtype=tf.bool),
                    'phase_label': tfds.features.Scalar(dtype=tf.int64),
                    'phase_loss_mask': tfds.features.Scalar(dtype=tf.bool),
                    'history': tfds.features.Text(),
                    'is_terminal': tfds.features.Scalar(dtype=tf.bool),
                    'is_last': tfds.features.Scalar(dtype=tf.bool),
                    'language_instruction': tfds.features.Text(),
                    'observation': {
                        'image_1': tfds.features.Image(shape=(224, 224, 3), encoding_format='png'),
                        'image_2': tfds.features.Image(shape=(224, 224, 3), encoding_format='png'),
                        'image_3': tfds.features.Image(shape=(224, 224, 3), encoding_format='png'),
                    },
                    'is_first': tfds.features.Scalar(dtype=tf.bool),
                    'discount': tfds.features.Scalar(dtype=tf.float32),
                    'reward': tfds.features.Scalar(dtype=tf.float32),
                }),
                'episode_metadata': {
                    'has_image_2': tfds.features.Scalar(dtype=tf.bool),
                    'has_image_3': tfds.features.Scalar(dtype=tf.bool),
                    'file_path': tfds.features.Text(),
                    'has_language': tfds.features.Scalar(dtype=tf.bool),
                    'has_image_1': tfds.features.Scalar(dtype=tf.bool),
                    'has_image_0': tfds.features.Scalar(dtype=tf.bool),
                    'episode_id': tfds.features.Scalar(dtype=tf.int32),
                },
            }),
            supervised_keys=None,
            homepage='https://dataset-homepage/',
            citation=r"""@misc{vln_2024, title={VLN Dataset}, year={2024}}""",
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Returns SplitGenerators."""
        json_path = os.environ.get("OPENFLY_TRAIN_JSON", "/home/tongbo/OpenFly-Platform/train_final.json")
        return {
            'train': self._generate_examples(json_path),
        }

    def _generate_examples(self, json_path):
        """Yields examples."""
        f = open(json_path, 'r')
        js = json.load(f)['episodes']
        data_len = len(js)  
                
        action_dict = {
            "0":np.array([1,0,0,0,0,0,0,0]).astype(np.float32), # stop
            "1":np.array([0,3,0,0,0,0,0,0]).astype(np.float32), # move forward
            "2":np.array([0,0,15,0,0,0,0,0]).astype(np.float32), #turn left
            "3":np.array([0,0,0,15,0,0,0,0]).astype(np.float32), # turn right
            "4":np.array([0,0,0,0,2,0,0,0]).astype(np.float32), # go up
            "5":np.array([0,0,0,0,0,2,0,0]).astype(np.float32), # go down
            "6":np.array([0,0,0,0,0,0,5,0]).astype(np.float32), # move left
            "7":np.array([0,0,0,0,0,0,0,5]).astype(np.float32), # move right
            "8":np.array([0,6,0,0,0,0,0,0]).astype(np.float32), # move forward 
            "9":np.array([0,9,0,0,0,0,0,0]).astype(np.float32), # move forward
            # 👇👇👇 [核心修复：兼容历史遗留数据格式] 👇👇👇
            "-1": np.array([0, 0, 0, 0, 2, 0, 0, 0]).astype(np.float32),  # 物理意义等同于 4 (go up)
            "-2": np.array([0, 0, 0, 0, 0, 2, 0, 0]).astype(np.float32),  # 物理意义等同于 5 (go down)
            # 👆👆👆 👆👆👆 👆👆👆
        }
        # 👇👇👇 [新增：补充用于生成 history 文本的 action_map] 👇👇👇

        action_map = {
            "0": "stop",
            "1": "move forward",
            "2": "turn left",
            "3": "turn right",
            "4": "go up",
            "5": "go down",
            "6": "move left",
            "7": "move right",
            "8": "move forward",
            "9": "move forward",
            "-1": "go up",  # 对应之前的 -1
            "-2": "go down"  # 对应之前的 -2
        }
        
        def history_recorder(action_list): 
            if not action_list:
                return ""
            # Create a summary of actions with reduced consecutive duplicates
            summary = [action_list[0]]
            for action in action_list[1:]:
                if action != summary[-1]:
                    summary.append(action)

            # Join the actions into a history string
            history = ' then '.join(summary)
            return history
        
        exp_name = os.environ.get("OPENFLY_TFDS_DATASET_NAME", "vln_norm")
        data_root = os.environ.get("OPENFLY_DATA_ROOT", "/home/tongbo/OpenFly-Platform/uav_vln_data")
        ###############################################################################
        for episode_id in range(data_len):
            data_dict = js[episode_id]

            historys = [" "]

            # 【修复1：统一将 "actions" 改为 "action"】
            if len(data_dict["action"]) > 400:
                continue

            # 这里就是你之前没找到的动作读取逻辑，原封不动保留了它的截断处理
            actions = [action_dict[str(x)] for x in data_dict["action"][:-2]] + [action_dict["0"]] * 2

            # 👇👇👇 【这就是你要新增的读取 intents 的地方】 👇👇👇
            intents = data_dict["intent"]
            intent_loss_mask = data_dict.get("intent_loss_mask", [1] * len(data_dict["action"]))
            turn_buckets = data_dict.get("turn_bucket", [0] * len(data_dict["action"]))
            event_labels = data_dict.get("event_label", [0] * len(data_dict["action"]))
            event_loss_mask = data_dict.get("event_loss_mask", [1] * len(data_dict["action"]))
            phase_labels = data_dict.get("phase_label", [-100] * len(data_dict["action"]))
            phase_loss_mask = data_dict.get("phase_loss_mask", intent_loss_mask)
            # 👆👆👆 👆👆👆 👆👆👆

            if len(intents) != len(data_dict["action"]):
                print(f"intent/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(intent_loss_mask) != len(data_dict["action"]):
                print(f"intent_loss_mask/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(turn_buckets) != len(data_dict["action"]):
                print(f"turn_bucket/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(event_labels) != len(data_dict["action"]):
                print(f"event_label/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(event_loss_mask) != len(data_dict["action"]):
                print(f"event_loss_mask/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(phase_labels) != len(data_dict["action"]):
                print(f"phase_label/action 长度不一致，跳过: {current_episode_dir}")
                continue
            if len(phase_loss_mask) != len(data_dict["action"]):
                print(f"phase_loss_mask/action 长度不一致，跳过: {current_episode_dir}")
                continue

            instruction = data_dict['gpt_instruction']  # 确保和你的 train_final.json 键名一致

            # 【核心修复 1：将 JSON 里的相对路径转为服务器真实的绝对路径】
            raw_path = data_dict.get("image_path", "")
            current_episode_dir = raw_path.replace("../uav_vln_data", data_root)

            if not os.path.exists(current_episode_dir):
                print(f"找不到文件夹，跳过: {current_episode_dir}")
                continue

            image_array = []
            try:
                image_ids = [str(x) for x in data_dict["index_list"]]
                if len(image_ids) != len(data_dict["action"]):
                    print(f"index_list/action 长度不一致，跳过: {current_episode_dir}")
                    continue

                for image_id in image_ids:
                    img_file = f"{current_episode_dir}/{image_id}.jpg"
                    image_array.append(np.array(Image.open(img_file).convert("RGB"), dtype=np.uint8))

            except Exception as e:
                print(f"读取图片出错，文件夹被跳过: {e}")
                continue

            total_steps = len(actions)
            steps = []

            # 【修复：换回 action_map，让它提取英文字符串】
            actions_mapped = [action_map[str(item)] for item in data_dict["action"][:-2]]
            for index in range(1, total_steps):
                historys.append(history_recorder(actions_mapped[:index]))
            historys.append(historys[-1])
            historys.append(historys[-1])
            #######################################################################
            
            for idx in range(total_steps):
                image_1 = image_array[idx]  # 当前帧
                image_4 = image_array[0]
#                 if idx < 4:
#                     image_3 = image_4 = image_5 = image_2 = image_array[idx-2]
#                 elif idx < 6:
#                     image_2 = image_array[idx-2]
#                     image_3 = image_4 = image_5 = image_array[idx-4]
#                 elif idx < 8:
#                     image_2 = image_array[idx-2]
#                     image_3 = image_array[idx-4]
#                     image_4 = image_5 = image_array[idx-6]
#                 else:
#                     image_2 = image_array[idx-2]
#                     image_3 = image_array[idx-4]
#                     image_4 = image_array[idx-6]
#                     image_5 = image_array[idx-8]
                keypoint = 0
                try:
                    keypoint = next(i for i in range(1, len(data_dict["action"])) if data_dict["action"][i] != data_dict["action"][i-1])
                except:
                    keypoint = 0
    
                if idx == 0:
                    image_2 = image_3 = image_array[0]
                elif idx == 1: 
                    image_2 = image_array[-1]
                    image_3 = image_array[-2]
                    # image_4 = image_array[-2]
                elif keypoint == idx - 1:
                    image_2 = image_array[keypoint]
                    image_3 = image_array[idx-2]
                elif keypoint != 0:
                    image_2 = image_array[idx-1]
                    image_3 = image_array[keypoint]
                else:
                    image_2 = image_array[-2]
                    image_3 = image_array[-3]

                steps.append(
                    {
                      'action': actions[idx],
                      'intent': intents[idx],
                      'intent_loss_mask': bool(intent_loss_mask[idx]),
                      'turn_bucket': int(turn_buckets[idx]),
                      'event_label': int(event_labels[idx]),
                      'event_loss_mask': bool(event_loss_mask[idx]),
                      'phase_label': int(phase_labels[idx]),
                      'phase_loss_mask': bool(phase_loss_mask[idx]),
                      'history': historys[idx],
                      'is_terminal': False if idx < total_steps - 2 else True,
                      'is_last': False if idx < total_steps - 2 else True,
                      'language_instruction': instruction,
                      'observation': {
                          'image_1': image_1,
                          'image_2': image_2,
                          'image_3': image_3,
                      },
                      'is_first': True if idx == 0 else False,
                      'discount': 1.0,
                      'reward': 0.0,
                    }
                )
            
            yield f"{exp_name}/{episode_id}" , {
              'steps': steps,
              'episode_metadata': {
                  'has_image_2': True,
                  'has_image_3': True,
                  'file_path': current_episode_dir,
                  'has_language': True,
                  'has_image_1': True,
                  'has_image_0': False,
                  'episode_id': episode_id,
              },
          }
