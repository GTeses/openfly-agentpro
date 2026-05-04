"""
datasets.py

Lightweight PyTorch Dataset Definition for wrapping RLDS TFDS Pipeline; just defines transform from RLDS default
format to OpenVLA, IterableDataset shim.
"""
import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Union, List, Optional, Callable
from copy import deepcopy
import inspect
import numpy as np
import torch
import dlimp as dl
from functools import partial
from PIL import Image
from model import DinoSigLIPImageTransform
from torch.utils.data import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase
import tensorflow as tf
import tensorflow_datasets as tfds
import json
from model.action_tokenizer import ActionTokenizer
from datasets.data_utils import (
    NormalizationType,
    tree_map, 
    allocate_threads,
    get_dataset_statistics,
    normalize_action_and_proprio,
    pprint_data_mixture,
    decode_and_resize,
    add_pad_mask_dict,
    chunk_act_obs,
    subsample,
)

from model.prompt_llama2 import LLaMa2ChatPromptBuilder
from model.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100
TURN_BUCKET_NON_EVENT = 0
TURN_BUCKET_MINOR = 1
TURN_BUCKET_PRE = 2
TURN_BUCKET_TURNING = 3
TURN_BUCKET_POST = 4
TURN_BUCKET_ID_TO_NAME = {
    TURN_BUCKET_NON_EVENT: "NON_EVENT",
    TURN_BUCKET_MINOR: "MINOR_TURN",
    TURN_BUCKET_PRE: "PRE_TURN",
    TURN_BUCKET_TURNING: "TURNING",
    TURN_BUCKET_POST: "POST_TURN",
}

# Optional early-stage intent alignment debug. Disabled by default so the
# normal training path stays unchanged.
INTENT_DEBUG_ENABLED = os.environ.get("OPENFLY_INTENT_DEBUG", "0") == "1"
INTENT_DEBUG_LIMIT = int(os.environ.get("OPENFLY_INTENT_DEBUG_LIMIT", "12"))
_INTENT_DEBUG_COUNTER = 0
_INVALID_PHASE_SUPERVISION_COUNTER = 0


def map_intent_to_label(intent_text: str) -> int:
    """Map sparse turn intent templates into a 3-way label space.

    IMPORTANT:
    - `IGNORE` is not a trainable class and must be filtered by `intent_loss_mask`.
    - We return `IGNORE_INDEX` for ignored / unknown text so downstream CE can skip it.
    """
    text = intent_text.lower().strip()

    if "preparing to execute a major heading change" in text:
        return 0  # PRE_TURN
    if "executing a major heading change" in text:
        return 1  # TURNING
    if "stabilizing after the major heading change" in text:
        return 2  # POST_TURN
    if "no auxiliary turn-event supervision" in text:
        return IGNORE_INDEX

    return IGNORE_INDEX


TURN_BUCKET_CURRICULUM_PRESETS: Dict[str, Dict[str, float]] = {
    "stage_a": {"non_event": 0.45, "minor": 0.25, "pre": 0.10, "turning": 0.10, "post": 0.10},
    "stage_b": {"non_event": 0.34, "minor": 0.16, "pre": 0.16, "turning": 0.18, "post": 0.16},
    "stage_c": {"non_event": 0.50, "minor": 0.18, "pre": 0.11, "turning": 0.10, "post": 0.11},
}


def parse_turn_bucket_weights(
    curriculum: Optional[str] = None, raw_weights: Optional[str] = None
) -> Optional[Dict[int, float]]:
    if raw_weights:
        parsed = json.loads(raw_weights)
        if not isinstance(parsed, dict):
            raise ValueError("turn_bucket_weights must decode to a JSON object.")
        source = parsed
    elif curriculum:
        preset_key = curriculum.lower()
        if preset_key not in TURN_BUCKET_CURRICULUM_PRESETS:
            raise ValueError(
                f"Unknown turn bucket curriculum `{curriculum}`. "
                f"Expected one of {sorted(TURN_BUCKET_CURRICULUM_PRESETS)}."
            )
        source = TURN_BUCKET_CURRICULUM_PRESETS[preset_key]
    else:
        return None

    alias_to_bucket = {
        "0": TURN_BUCKET_NON_EVENT,
        "1": TURN_BUCKET_MINOR,
        "2": TURN_BUCKET_PRE,
        "3": TURN_BUCKET_TURNING,
        "4": TURN_BUCKET_POST,
        "non_event": TURN_BUCKET_NON_EVENT,
        "minor": TURN_BUCKET_MINOR,
        "minor_turn": TURN_BUCKET_MINOR,
        "pre": TURN_BUCKET_PRE,
        "pre_turn": TURN_BUCKET_PRE,
        "turning": TURN_BUCKET_TURNING,
        "post": TURN_BUCKET_POST,
        "post_turn": TURN_BUCKET_POST,
    }
    weights = {bucket: 0.0 for bucket in range(5)}
    for key, value in source.items():
        bucket_key = str(key).strip().lower()
        if bucket_key not in alias_to_bucket:
            raise ValueError(f"Unknown turn bucket key `{key}`.")
        weights[alias_to_bucket[bucket_key]] = float(value)

    total = sum(weight for weight in weights.values() if weight > 0)
    if total <= 0:
        raise ValueError("Turn bucket weights must contain at least one positive value.")
    return {bucket: weight / total for bucket, weight in weights.items() if weight > 0}


def _decode_intent_scalar(intent_value: Any) -> str:
    """Decode a single intent field from RLDS into plain text.

    RLDS may hand us:
    - Python `bytes`
    - `numpy.bytes_`
    - scalar `np.ndarray`
    - Python `str`
    - eager TF scalar

    The previous code indexed `rlds_batch["intent"][0]` unconditionally, which is
    wrong when `intent` is already a scalar bytes object: `[0]` then returns the
    first byte / character code instead of the whole string.
    """
    if isinstance(intent_value, bytes):
        return intent_value.decode("utf-8", errors="ignore")
    if isinstance(intent_value, np.bytes_):
        return bytes(intent_value).decode("utf-8", errors="ignore")
    if isinstance(intent_value, np.ndarray):
        if intent_value.ndim == 0:
            return _decode_intent_scalar(intent_value.item())
        if len(intent_value) > 0:
            return _decode_intent_scalar(intent_value[0])
        return ""
    if isinstance(intent_value, str):
        return intent_value
    if hasattr(intent_value, "numpy"):
        try:
            return _decode_intent_scalar(intent_value.numpy())
        except Exception:
            pass
    return str(intent_value)


def _decode_mask_scalar(mask_value: Any) -> bool:
    """Decode a single intent mask field from RLDS into Python bool."""
    if isinstance(mask_value, np.ndarray):
        if mask_value.ndim == 0:
            return _decode_mask_scalar(mask_value.item())
        if len(mask_value) > 0:
            return _decode_mask_scalar(mask_value[0])
        return False
    if isinstance(mask_value, (np.bool_, bool)):
        return bool(mask_value)
    if isinstance(mask_value, (np.integer, int)):
        return bool(int(mask_value))
    if hasattr(mask_value, "numpy"):
        try:
            return _decode_mask_scalar(mask_value.numpy())
        except Exception:
            pass
    return bool(mask_value)


def _decode_int_scalar(value: Any, default: int = 0) -> int:
    """Decode a scalar numeric label coming from RLDS / TFDS."""
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _decode_int_scalar(value.item(), default=default)
        if len(value) > 0:
            return _decode_int_scalar(value[0], default=default)
        return default
    if isinstance(value, (np.integer, int)):
        return int(value)
    if hasattr(value, "numpy"):
        try:
            return _decode_int_scalar(value.numpy(), default=default)
        except Exception:
            pass
    try:
        return int(value)
    except Exception:
        return default


def make_dataset_from_rlds(
    name: str,
    data_dir: str,
    *,
    train: bool,
    standardize_fn: Optional[Callable[[dict], dict]] = None,
    shuffle: bool = True,
    image_obs_keys: Dict[str, Optional[str]] = {},
    depth_obs_keys: Dict[str, Optional[str]] = {},
    state_obs_keys: List[Optional[str]] = (),
    language_key: Optional[str] = None,
    action_proprio_normalization_type: NormalizationType = NormalizationType.BOUNDS_Q99,
    dataset_statistics: Optional[Union[dict, str]] = None,
    absolute_action_mask: Optional[List[bool]] = None,
    action_normalization_mask: Optional[List[bool]] = None,
    num_parallel_reads: int = 1,
    num_parallel_calls: int = 1,
) -> Tuple[dl.DLataset, dict]:
    """
    This function is responsible for loading a specific RLDS dataset from storage and getting it into a standardized
    format. Yields a dataset of trajectories. Does not include CPU-intensive operations.

    If `standardize_fn` is provided, it will be applied to each trajectory. This function should get the trajectory
    into a standard format, which includes the keys "observation" and "action". Entry "observation" should be a
    dictionary containing some number of additional keys, which will be extracted into an even more standardized format
    according to the "*_obs_keys" arguments.

    The `image_obs_keys` and `depth_obs_keys` arguments are mappings from new names to old names, or None in place of an
    old name to insert padding. For example, if after `standardize_fn`, your "observation" dict has RGB images called
    "workspace" and "wrist", and `image_obs_keys={"primary": "workspace", "secondary": None, "wrist": "wrist"}`, then
    the resulting dataset will have an "observation" dict containing the keys "image_primary", "image_secondary", and
    "image_wrist", where "image_primary" corresponds to "workspace", "image_secondary" is a padding image, and
    "image_wrist" corresponds to "wrist".

    Entry `state_obs_keys` is a list of 1-dimensional proprioceptive keys to concatenate into a single array, which will
    be placed in the "proprio" key of the "observation" dict. A single padding element (zero) will be inserted for each
    None entry.

    The dataset will also include a "task" dict. If `language_key` is provided, then the "task" dict will contain the
    key "language_instruction", extracted from `traj[language_key]`.

    Args:
        name (str): The name of the RLDS dataset (usually "name" or "name:version").
        data_dir (str): The path to the data directory.
        train (bool): Whether to use the training or validation split.
        shuffle (bool, optional): Whether to shuffle the file read order (does NOT fully shuffle the dataset, since one
            file usually contains many trajectories)!
        standardize_fn (Callable[[dict], dict], optional): A function that, if provided, will be the first
            thing applied to each trajectory.
        image_obs_keys (Mapping[str, str|None]): Mapping from {new: old} indicating which RGB images to extract from the
            "observation" dict. `new_obs = {f"image_{new}": old_obs[old] for new, old in image_obs_keys.items()}`.
            If a value of `old` is None, inserts a padding image instead (empty string).
        depth_obs_keys (Mapping[str, str|None]): Same as `image_obs_keys`, but for depth images. Keys will be
            prefixed with "depth_" instead of "image_".
        state_obs_keys (Sequence[str|None]): List of 1-dimensional proprioception keys to be extracted from the
            "observation" dict, concatenated, and mapped to "proprio". Inserts 1 element of padding for each None entry.
        language_key (str, optional): If provided, the "task" dict will contain the key "language_instruction",
            extracted from `traj[language_key]`.
        action_proprio_normalization_type (str, optional): The type of normalization to perform on the action,
            proprio, or both. Can be "normal" (mean 0, std 1) or "bounds" (normalized to [-1, 1]).
        dataset_statistics: (dict|str, optional): dict (or path to JSON file) that contains dataset statistics
            for normalization. If `action_proprio_normalization_type` is "normal", this should contain "mean" and
            "std" keys. If `action_proprio_normalization_type` is "bounds", this should contain "min" and "max"
            keys. May also provide "num_transitions" and "num_trajectories" keys for downstream usage (e.g., for
            `make_interleaved_dataset`). If not provided, the statistics will be computed on the fly.
        absolute_action_mask (Sequence[bool], optional): By default, all action dimensions are assumed to be
            relative. This is important for when `future_action_window_size > 0`: actions that are taken
            from beyond the end of the trajectory need to be made "neutral" to indicate that the task has been completed.
            For relative actions, "neutral" means zero, but for absolute actions, "neutral" means repeating the last valid action.
            This mask, if provided, indicates which action dimensions are absolute.
        action_normalization_mask (Sequence[bool], optional): If provided, indicates which action dimensions
            should be normalized. For example, you might not want to normalize the gripper action dimension if
            it's always exactly 0 or 1. By default, all action dimensions are normalized.
        num_parallel_reads (int): number of parallel read workers. Default to AUTOTUNE.
        num_parallel_calls (int): number of parallel calls for traj_map operations. Default to AUTOTUNE.
    Returns:
        Dataset of trajectories where each step has the following fields:
        - observation:
            - image_{name1, name2, ...} # RGB image observations
            - depth_{name1, name2, ...} # depth image observations
            - proprio                   # 1-dimensional array of proprioceptive observations
            - timestep                  # timestep of each frame
        - task:
            - language_instruction      # language instruction, present if `language_key` is provided
        - action                        # action vector
        - dataset_name                  # name of the dataset
    """
    REQUIRED_KEYS = {"observation", "action"}
    if language_key is not None:
        REQUIRED_KEYS.add(language_key)

    def restructure(traj):
        # apply a standardization function, if provided
        if standardize_fn is not None:
            traj = standardize_fn(traj)

        if not all(k in traj for k in REQUIRED_KEYS):
            raise ValueError(
                f"Trajectory is missing keys: {REQUIRED_KEYS - set(traj.keys())}. " "Did you write a `standardize_fn`?"
            )

        # extracts images, depth images and proprio from the "observation" dict
        traj_len = tf.shape(traj["action"])[0]
        old_obs = traj["observation"]
        new_obs = {}
        for new, old in image_obs_keys.items():  # image_
            if old is None:
                new_obs[f"image_{new}"] = tf.repeat("", traj_len)  # padding
            else:
                new_obs[f"image_{new}"] = old_obs[old]

        for new, old in depth_obs_keys.items():
            if old is None:
                new_obs[f"depth_{new}"] = tf.repeat("", traj_len)  # padding
            else:
                new_obs[f"depth_{new}"] = old_obs[old]

        if state_obs_keys:
            new_obs["proprio"] = tf.concat(
                [
                    (
                        tf.zeros((traj_len, 1), dtype=tf.float32)  # padding
                        if key is None
                        else tf.cast(old_obs[key], tf.float32)
                    )
                    for key in state_obs_keys
                ],
                axis=1,
            )
        # add timestep info
        new_obs["timestep"] = tf.range(traj_len)

        # extracts `language_key` into the "task" dict
        task = {}
        if language_key is not None:
            if traj[language_key].dtype != tf.string:
                raise ValueError(
                    f"Language key {language_key} has dtype {traj[language_key].dtype}, " "but it must be tf.string."
                )
            task["language_instruction"] = traj.pop(language_key)
            
        # traj = {
        #     "observation": new_obs,
        #     "task": task,
        #     #"history": traj["history"],
        #     "action": tf.cast(traj["action"], tf.float32),
        #     "dataset_name": tf.repeat(name, traj_len),
        # }
        # === 提取 sparse-turn intent 相关字段 ===
        # `intent` / `event` / `phase` 都是一条轨迹上按 timestep 对齐的序列。
        intent = tf.fill([traj_len], tf.constant("", dtype=tf.string))
        intent_loss_mask = tf.ones([traj_len], dtype=tf.bool)
        turn_bucket = tf.zeros([traj_len], dtype=tf.int64)
        event_label = tf.zeros([traj_len], dtype=tf.int64)
        event_loss_mask = tf.ones([traj_len], dtype=tf.bool)
        phase_label = tf.fill([traj_len], tf.constant(IGNORE_INDEX, dtype=tf.int64))
        phase_loss_mask = tf.zeros([traj_len], dtype=tf.bool)
        if "intent" in traj:
            intent = traj["intent"]
            # 也放入 task 字典，方便后续访问
            task["intent"] = intent
        if "intent_loss_mask" in traj:
            intent_loss_mask = tf.cast(traj["intent_loss_mask"], tf.bool)
        if "turn_bucket" in traj:
            turn_bucket = tf.cast(traj["turn_bucket"], tf.int64)
        if "event_label" in traj:
            event_label = tf.cast(traj["event_label"], tf.int64)
        if "event_loss_mask" in traj:
            event_loss_mask = tf.cast(traj["event_loss_mask"], tf.bool)
        if "phase_label" in traj:
            phase_label = tf.cast(traj["phase_label"], tf.int64)
        if "phase_loss_mask" in traj:
            phase_loss_mask = tf.cast(traj["phase_loss_mask"], tf.bool)

        traj = {
            "observation": new_obs,
            "task": task,
            "intent": intent,  # 单独保留一份
            "intent_loss_mask": intent_loss_mask,
            "turn_bucket": turn_bucket,
            "event_label": event_label,
            "event_loss_mask": event_loss_mask,
            "phase_label": phase_label,
            "phase_loss_mask": phase_loss_mask,
            # "history": traj["history"],
            "action": tf.cast(traj["action"], tf.float32),
            "dataset_name": tf.repeat(name, traj_len),
        }
        
        if absolute_action_mask is not None:
            if len(absolute_action_mask) != traj["action"].shape[-1]:
                raise ValueError(
                    f"Length of absolute_action_mask ({len(absolute_action_mask)}) "
                    f"does not match action dimension ({traj['action'].shape[-1]})."
                )
            traj["absolute_action_mask"] = tf.tile(
                tf.convert_to_tensor(absolute_action_mask, dtype=tf.bool)[None],
                [traj_len, 1],
            )

        return traj

    builder = tfds.builder(name, data_dir=data_dir)
    # load or compute dataset statistics
    if isinstance(dataset_statistics, str):
        with tf.io.gfile.GFile(dataset_statistics, "r") as f:
            dataset_statistics = json.load(f)
    elif dataset_statistics is None:
        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=1
        )

        full_dataset = full_dataset.traj_map(restructure, 1)
        
        # tries to load from cache, otherwise computes on the fly
        dataset_statistics = get_dataset_statistics(
            full_dataset,
            hash_dependencies=(
                str(builder.info),
                str(state_obs_keys),
                inspect.getsource(standardize_fn) if standardize_fn is not None else "",
            ),
            save_dir=builder.data_dir,
        )
    dataset_statistics = tree_map(np.array, dataset_statistics)

    # skip normalization for certain action dimensions
    if action_normalization_mask is not None:
        if len(action_normalization_mask) != dataset_statistics["action"]["mean"].shape[-1]:
            raise ValueError(
                f"Length of skip_normalization_mask ({len(action_normalization_mask)}) "
                f"does not match action dimension ({dataset_statistics['action']['mean'].shape[-1]})."
            )
        dataset_statistics["action"]["mask"] = np.array(action_normalization_mask)

    # construct the dataset
    if "val" not in builder.info.splits:
        split = "train[:95%]" if train else "train[95%:]"
    else:
        split = "train" if train else "val"

    dataset = dl.DLataset.from_rlds(builder, split=split, shuffle=shuffle, num_parallel_reads=num_parallel_reads)

    dataset = dataset.traj_map(restructure, num_parallel_calls)
    
    dataset = dataset.traj_map(
        partial(
            normalize_action_and_proprio,
            metadata=dataset_statistics,
            normalization_type=action_proprio_normalization_type,
        ),
        num_parallel_calls,
    )

    return dataset, dataset_statistics


def apply_trajectory_transforms(
    dataset: dl.DLataset,
    *,
    train: bool,
    goal_relabeling_strategy: Optional[str] = None,
    goal_relabeling_kwargs: dict = {},
    window_size: int = 1,
    future_action_window_size: int = 0,
    subsample_length: Optional[int] = None,
    skip_unlabeled: bool = False,
    max_action: Optional[float] = None,
    max_proprio: Optional[float] = None,
    task_augment_strategy: Optional[str] = None,
    task_augment_kwargs: dict = {},
    num_parallel_calls: int = tf.data.AUTOTUNE,
) -> dl.DLataset:
    """
    Applies common transforms that happen at a trajectory level. Such transforms are usually some sort of "relabeling"
    (e.g., filtering, chunking, adding goals, dropping keys).

    Transforms in this function should have the following properties:
        - They require access to an entire trajectory (i.e., they cannot be applied frame-wise).
        - They are generally not CPU-intensive, mostly involving moving and copying data.
        - They do not require decoded images.

    Args:
        dataset (dl.DLataset): The dataset to transform.
        train (bool): Whether the dataset is for training (affects subsampling).
        goal_relabeling_strategy (str, optional): The goal relabeling strategy to use, or None for
            no goal relabeling. See `goal_relabeling.py`.
        goal_relabeling_kwargs (dict, optional): Additional keyword arguments to pass to the goal relabeling function.
        window_size (int, optional): The length of the snippets that trajectories are chunked into.
        future_action_window_size (int, optional): The number of future actions beyond window_size to include
            in the chunked actions.
        subsample_length (int, optional): If provided, trajectories longer than this will be subsampled to
            this length (after goal relabeling and chunking).
        skip_unlabeled (bool, optional): Whether to skip trajectories with no language labels.
        max_action: (float, optional): If provided, trajectories in which *any* action dimension
            of *any* transition has an absolute value larger than this will be skipped.
        max_proprio: (float, optional): If provided, trajectories in which *any* proprio dimension
            of *any* transition has an absolute value larger than this will be skipped.
        task_augment_strategy (str, optional): The task augmentation strategy to use, or None for no task
            augmentation. See `task_augmentation.py`.
        task_augment_kwargs (dict, optional): Additional keyword arguments to pass to the task augmentation
            function.
        num_parallel_calls (int, optional): number of parallel calls for map operations. Default to AUTOTUNE.
    """
    if skip_unlabeled:
        if "language_instruction" not in dataset.element_spec["task"]:
            raise ValueError("skip_unlabeled=True but dataset does not have language labels.")

        dataset = dataset.filter(lambda x: tf.math.reduce_any(x["task"]["language_instruction"] != ""))

    if max_action is not None:
        dataset = dataset.filter(lambda x: tf.math.reduce_all(tf.math.abs(x["action"]) <= max_action))

    if max_proprio is not None and "proprio" in dataset.element_spec["observation"]:
        dataset = dataset.filter(lambda x: tf.math.reduce_all(tf.math.abs(x["observation"]["proprio"]) <= max_proprio))

    # marks which entires of the observation and task dicts are padding
    dataset = dataset.traj_map(add_pad_mask_dict, num_parallel_calls)

    # updates the "task" dict
    if goal_relabeling_strategy is not None:
        dataset = dataset.traj_map(
            partial(getattr(goal_relabeling, goal_relabeling_strategy), **goal_relabeling_kwargs),
            num_parallel_calls,
        )

    # must run task augmentation before chunking, in case it changes goal timesteps
    if train and task_augment_strategy is not None:
        # perform task augmentation (e.g., dropping keys)
        dataset = dataset.traj_map(
            partial(
                getattr(task_augmentation, task_augment_strategy),
                **task_augment_kwargs,
            ),
            num_parallel_calls,
        )

    # chunks observations and actions, giving them a new axis at index 1 of size `window_size` and
    # `window_size + future_action_window_size`, respectively
    dataset = dataset.traj_map(
        partial(
            chunk_act_obs,
            window_size=window_size,
            future_action_window_size=future_action_window_size,
        ),
        num_parallel_calls,
    )

    if train and subsample_length is not None:
        dataset = dataset.traj_map(
            partial(subsample, subsample_length=subsample_length),
            num_parallel_calls,
        )

    return dataset

def apply_per_dataset_frame_transforms(
    dataset: dl.DLataset,
    chunk_filter_fn: Optional[Callable] = None,
):
    """
    Optionally applied *per-dataset* transforms that happen at a frame level.

    Args:
        chunk_filter_fn (callable, optional): Filter function for chunks.
    """
    if chunk_filter_fn:
        dataset = dataset.filter(chunk_filter_fn)
    return dataset
    
def apply_frame_transforms(
    dataset: dl.DLataset,
    *,
    train: bool,
    image_augment_kwargs: Union[Dict, Dict[str, Dict]] = {},
    resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]] = {},
    depth_resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]] = {},
    num_parallel_calls: int = tf.data.AUTOTUNE,
) -> dl.DLataset:
    """
    Applies common transforms that happen at a frame level. These transforms are usually more CPU-intensive, (e.g.,
    decoding or resizing images).

    Args:
        train (bool): Whether the dataset is for training (affects image augmentation).
        dataset (dl.DLataset): The dataset to transform.
        image_augment_kwargs (dict|Mapping[str, dict]): Keyword arguments to pass to the image augmentation
            function. See `dlimp.transforms.augment_image` for documentation of these kwargs. If a dict of
            dicts is provided, then key "k" will be used for "image_{k}" (names determined by `image_obs_keys`
            in `make_dataset_from_rlds`). Augmentation will be skipped for missing keys (so pass an empty dict
            to skip augmentation for all images).
        resize_size (Tuple[int, int]|Mapping[str, Tuple[int, int]]): If provided, images will be resized to
            this size. If a dict of tuples is provided, then key "k" will be used for "image_{k}" (names
            determined by `image_obs_keys` in `make_dataset_from_rlds`). Resizing will be skipped for missing
            keys (so pass an empty dict to skip resizing for all images).
        depth_resize_size (Tuple[int, int]|Mapping[str, Tuple[int, int]]): Same as resize_size, but for depth
            images.
        num_parallel_calls (int): number of parallel calls for frame_map operations. Default to AUTOTUNE.
    """

    # Convenience wrapper that takes a function that operates on a non-chunked "observation" dict and applies
    # it to the chunked "observation" dict as well as the non-chunked "task" dict
    def apply_obs_transform(fn: Callable[[Dict], Dict], frame: Dict) -> Dict:
        frame["task"] = fn(frame["task"])
        frame["observation"] = dl.vmap(fn)(frame["observation"])
        return frame

    # Decode + resize images (and depth images)
    dataset = dataset.frame_map(
        partial(
            apply_obs_transform,
            partial(decode_and_resize, resize_size=resize_size, depth_resize_size=depth_resize_size),
        ),
        num_parallel_calls,
    )

    return dataset
# === Core Initializer ===
def make_interleaved_dataset(
    dataset_kwargs_list: List[Dict],
    sample_weights: Optional[List[float]] = None,
    *,
    train: bool,
    shuffle_buffer_size: int,
    traj_transform_kwargs: Optional[Dict] = None,
    frame_transform_kwargs: Optional[Dict] = None,
    batch_size: Optional[int] = None,
    balance_weights: bool = False,
    traj_transform_threads: Optional[int] = None,
    traj_read_threads: Optional[int] = None,
) -> dl.DLataset:
    """
    Creates an interleaved dataset from list of dataset configs (kwargs). Returns a dataset of batched frames.

    Args:
        dataset_kwargs_list: list of kwargs, each element of which is passed to `make_dataset_from_rlds`.
            "num_parallel_calls" and "num_parallel_reads" are overridden using `traj_transform_threads` and
            `traj_read_threads`, respectively.
        sample_weights: sampling weights for each dataset in list. If None, defaults to uniform.
        train: whether this is a training or validation dataset.
        shuffle_buffer_size: size of the dataset shuffle buffer (in number of frames).
        traj_transform_kwargs: kwargs passed to `apply_trajectory_transforms`. "num_parallel_calls" is
            overridden using `traj_transform_threads`.
        frame_transform_kwargs: kwargs passed to `apply_frame_transforms`.
        batch_size: batch size, if not provided output is not batched.
        balance_weights: if True, the sample weights are multiplied by the number of frames in each dataset.
            This makes it so that, if all the sample weights are equal, one full iteration through the interleaved
            dataset will correspond to one full iteration through each individual dataset (only in expectation,
            since in practice the sampling is random).
        traj_transform_threads: total number of parallel calls for trajectory transforms, distributed across
            datasets according to their sampling weights. If None, defaults to AUTOTUNE for every dataset.
        traj_read_threads: total number of parallel read workers for trajectory transforms, distributed across
            datasets according to their sampling weights. If None, defaults to AUTOTUNE for every dataset.
    """
    # Default to uniform sampling (if `sample_weights` is not specified)
    if not sample_weights:
        sample_weights = [1.0] * len(dataset_kwargs_list)

    if len(sample_weights) != len(dataset_kwargs_list):
        raise ValueError(f"sample_weights must be None or have length {len(dataset_kwargs_list)}.")

    # Check valid `traj_transform_kwargs` and `frame_transform_kwargs`
    if (traj_transform_kwargs is None) or (frame_transform_kwargs is None):
        raise ValueError("Missing `traj_transform_kwargs` and `frame_transform_kwargs`!")

    # Get Dataset Sizes
    dataset_sizes, all_dataset_statistics = [], {}
    for dataset_kwargs in dataset_kwargs_list:
        data_kwargs = copy.deepcopy(dataset_kwargs)
        if "dataset_frame_transform_kwargs" in data_kwargs:
            data_kwargs.pop("dataset_frame_transform_kwargs")
        data_kwargs.pop("__sample_weight__", None)
        data_kwargs.pop("mixture_display_name", None)
        statistics_source_name = data_kwargs.pop("dataset_statistics_source_name", data_kwargs["name"])
        data_kwargs["name"] = statistics_source_name
        _, dataset_statistics = make_dataset_from_rlds(**data_kwargs, train=train)
        dataset_sizes.append(dataset_statistics["num_transitions"])
        all_dataset_statistics[statistics_source_name] = dataset_statistics

    # Get the indices of the "primary" datasets (i.e., datasets with sample_weight == 1.0)
    primary_dataset_indices = np.array([idx for idx in range(len(sample_weights)) if sample_weights[idx] == 1.0])
    if len(primary_dataset_indices) == 0:
        primary_dataset_indices = np.arange(len(sample_weights))

    # Balance and Normalize Weights
    if balance_weights:
        sample_weights = np.array(sample_weights) * np.array(dataset_sizes)
    sample_weights = np.array(sample_weights) / np.sum(sample_weights)
    pprint_data_mixture(dataset_kwargs_list, sample_weights)

    # Effective Dataset Length = Number of samples until each dataset has completed at least one epoch
    #   =>> Note :: Only counting the "primary" datasets (i.e., datasets with sample_weight == 1.0)
    dataset_len = int((np.array(dataset_sizes) / sample_weights)[primary_dataset_indices].max())

    # Allocate Threads based on Weights
    threads_per_dataset = allocate_threads(traj_transform_threads, sample_weights)
    reads_per_dataset = allocate_threads(traj_read_threads, sample_weights)

    overwatch.info("Threads per Dataset: %s", threads_per_dataset)
    overwatch.info("Reads per Dataset: %s", reads_per_dataset)

    # Construct Datasets
    overwatch.info("Constructing datasets...")
    datasets = []
    for dataset_kwargs, threads, reads in zip(
        dataset_kwargs_list,
        threads_per_dataset,
        reads_per_dataset,
    ):
        current_dataset_kwargs = copy.deepcopy(dataset_kwargs)
        source_dataset_name = current_dataset_kwargs.get(
            "dataset_statistics_source_name",
            current_dataset_kwargs["name"],
        )
        dataset_frame_transform_kwargs = (
            current_dataset_kwargs.pop("dataset_frame_transform_kwargs")
            if "dataset_frame_transform_kwargs" in current_dataset_kwargs
            else {}
        )
        current_dataset_kwargs.pop("__sample_weight__", None)
        current_dataset_kwargs.pop("dataset_statistics_source_name", None)
        current_dataset_kwargs.pop("mixture_display_name", None)
        current_dataset_kwargs["name"] = source_dataset_name
        dataset, _ = make_dataset_from_rlds(
            **current_dataset_kwargs,
            train=train,
            num_parallel_calls=threads,
            num_parallel_reads=reads,
            dataset_statistics=all_dataset_statistics[
                dataset_kwargs.get("dataset_statistics_source_name", dataset_kwargs["name"])
            ],
        )
        dataset = apply_trajectory_transforms(
            dataset.repeat(),
            **traj_transform_kwargs,
            num_parallel_calls=threads,
            train=train,
        ).flatten(num_parallel_calls=threads)
        dataset = apply_per_dataset_frame_transforms(dataset, **dataset_frame_transform_kwargs)
        datasets.append(dataset)

    # Interleave at the Frame Level
    dataset: dl.DLataset = dl.DLataset.sample_from_datasets(datasets, sample_weights)

    # Validation =>> fix a single shuffle buffer of data and cache it in RAM; prevents gradual memory increase!
    if not train:
        dataset = dataset.take(shuffle_buffer_size).cache()

    # Shuffle the Dataset
    #   =>> IMPORTANT :: Shuffle AFTER .cache(), or else memory will still leak!
    dataset = dataset.shuffle(shuffle_buffer_size)

    # Apply Frame Transforms
    overwatch.info("Applying frame transforms on dataset...")
    dataset = apply_frame_transforms(dataset, **frame_transform_kwargs, train=train)

    # [Contract] When training VLA Policies, we let the Collator handle Batching!
    if batch_size is not None:
        dataset = dataset.batch(batch_size)

    # Note =>> Seems to reduce memory usage without affecting speed?
    dataset = dataset.with_ram_budget(1)

    # Save for Later
    dataset.sample_weights = sample_weights

    return dataset, dataset_len, all_dataset_statistics


def make_turn_bucket_interleaved_dataset(
    dataset_kwargs_list: List[Dict],
    bucket_weights: Dict[int, float],
    sample_weights: Optional[List[float]] = None,
    *,
    train: bool,
    shuffle_buffer_size: int,
    traj_transform_kwargs: Optional[Dict] = None,
    frame_transform_kwargs: Optional[Dict] = None,
    batch_size: Optional[int] = None,
    balance_weights: bool = False,
    traj_transform_threads: Optional[int] = None,
    traj_read_threads: Optional[int] = None,
) -> dl.DLataset:
    num_bucket_datasets = len(dataset_kwargs_list) * len(bucket_weights)
    if traj_transform_threads is not None:
        traj_transform_threads = max(traj_transform_threads, num_bucket_datasets)
    if traj_read_threads is not None:
        traj_read_threads = max(traj_read_threads, num_bucket_datasets)

    expanded_dataset_kwargs = []
    expanded_weights = []
    for idx, dataset_kwargs in enumerate(dataset_kwargs_list):
        source_dataset_name = dataset_kwargs["name"]
        base_weight = (
            float(sample_weights[idx])
            if sample_weights is not None
            else float(dataset_kwargs.pop("__sample_weight__", 1.0))
        )
        for bucket_id, bucket_weight in bucket_weights.items():
            bucket_dataset_kwargs = copy.deepcopy(dataset_kwargs)
            bucket_name = TURN_BUCKET_ID_TO_NAME.get(bucket_id, f"bucket_{bucket_id}").lower()
            bucket_dataset_kwargs["mixture_display_name"] = f"{source_dataset_name}__{bucket_name}"
            bucket_dataset_kwargs["dataset_frame_transform_kwargs"] = {
                "chunk_filter_fn": (
                    lambda frame, bucket_id=bucket_id: tf.equal(frame["turn_bucket"], tf.cast(bucket_id, tf.int64))
                )
            }
            bucket_dataset_kwargs["dataset_statistics_source_name"] = source_dataset_name
            expanded_dataset_kwargs.append(bucket_dataset_kwargs)
            expanded_weights.append(base_weight * bucket_weight)

    return make_interleaved_dataset(
        dataset_kwargs_list=expanded_dataset_kwargs,
        sample_weights=expanded_weights,
        train=train,
        shuffle_buffer_size=shuffle_buffer_size,
        traj_transform_kwargs=traj_transform_kwargs,
        frame_transform_kwargs=frame_transform_kwargs,
        batch_size=batch_size,
        balance_weights=False if balance_weights else False,
        traj_transform_threads=traj_transform_threads,
        traj_read_threads=traj_read_threads,
    )

def vln_transform(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """
    Applies to original version of Bridge V2 from the official project website.

    Note =>> In original Bridge V2 dataset, the first timestep has an all-zero action, so we remove it!
    """
   
    for key in trajectory.keys():
        if key == "traj_metadata":
            continue
        elif key == "observation":
            for key2 in trajectory[key]:
                trajectory[key][key2] = trajectory[key][key2][1:]
        else:
            trajectory[key] = trajectory[key][1:]

    trajectory["action"] = tf.concat(
        [
            trajectory["action"][:, :3],
            trajectory["action"][:, 3:],
        ],
        axis=1,
    )
    return trajectory

def make_oxe_dataset_kwargs(
    dataset_name: str,
    data_root_dir: Path,
    load_camera_views: Tuple[str] = ("primary",),
    load_depth: bool = False,
    load_proprio: bool = True,
    load_language: bool = True,
    action_proprio_normalization_type: NormalizationType = NormalizationType.NORMAL,
) -> Dict[str, Any]:
    """Generates config (kwargs) for given dataset from Open-X Embodiment."""
    dataset_kwargs = {
        "image_obs_keys": {"primary": "image_1", "secondary": "image_2", "wrist": "image_3",},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["base_pose_tool_reached", "gripper_closed"],
        "state_encoding": 2,
        "action_encoding": 5,
    }
    dataset_kwargs["action_proprio_normalization_type"] = action_proprio_normalization_type

    # Adjust Loaded Camera Views
    if len(missing_keys := (set(load_camera_views) - set(dataset_kwargs["image_obs_keys"]))) > 0:
        raise ValueError(f"Cannot load `{dataset_name}`; missing camera views `{missing_keys}`")

    # Filter
    dataset_kwargs["image_obs_keys"] = {
        k: v for k, v in dataset_kwargs["image_obs_keys"].items() if k in load_camera_views
    }
    dataset_kwargs["depth_obs_keys"] = {
        k: v for k, v in dataset_kwargs["depth_obs_keys"].items() if k in load_camera_views
    }

    # Eliminate Unnecessary Keys
    dataset_kwargs.pop("state_encoding")
    dataset_kwargs.pop("action_encoding")
    if not load_depth:
        dataset_kwargs.pop("depth_obs_keys")
    if not load_proprio:
        dataset_kwargs.pop("state_obs_keys")

    # Load Language
    if load_language:
        dataset_kwargs["language_key"] = "language_instruction"

    # Specify Standardization Transform
    dataset_kwargs["standardize_fn"] = vln_transform

    # Add any aux arguments
    if "aux_kwargs" in dataset_kwargs:
        dataset_kwargs.update(dataset_kwargs.pop("aux_kwargs"))

    return {"name": dataset_name, "data_dir": str(data_root_dir), **dataset_kwargs}


def get_oxe_dataset_kwargs_and_weights(
    data_root_dir: Path,
    mixture_spec: List[Tuple[str, float]],
    load_camera_views: Tuple[str] = ("primary",),
    load_depth: bool = False,
    load_proprio: bool = True,
    load_language: bool = True,
    action_proprio_normalization_type: NormalizationType = NormalizationType.NORMAL,
) -> Tuple[Dict[str, Any], List[float]]:
    """
    Generates dataset kwargs for a given dataset mix from the Open X-Embodiment dataset. The returned kwargs
    (per-dataset configs) and weights can be passed directly to `make_interleaved_dataset`.

    :param data_root_dir: Base directory containing RLDS/TFDS-formatted datasets (from Open-X)
    :param mixture_spec: List of (dataset_name, sampling_weight) from `oxe.mixtures.OXE_NAMED_MIXTURES`
    :param load_camera_views: Camera views to load; see `oxe.dataset_configs.py` for available views.
    :param load_depth: Load depth information in addition to camera RGB.
    :param load_proprio: Load proprioceptive state.
    :param load_language: Load language instructions.
    :param action_proprio_normalization_type: Normalization scheme to use for proprioceptive actions.

    return: Tuple of (per_dataset_kwargs, sampling_weights)
    """
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight in mixture_spec:
        if d_name in included_datasets:
            overwatch.warning(f"Skipping Duplicate Dataset: `{(d_name, d_weight)}`")
            continue

        included_datasets.add(d_name)
        filtered_mixture_spec.append((d_name, d_weight))

    # Assemble Dataset Config (kwargs) and Weights
    per_dataset_kwargs, sampling_weights = [], []
    for d_name, d_weight in filtered_mixture_spec:
        try:
            per_dataset_kwargs.append(
                make_oxe_dataset_kwargs(
                    d_name,
                    data_root_dir,
                    load_camera_views,
                    load_depth,
                    load_proprio,
                    load_language,
                    action_proprio_normalization_type,
                )
            )
            sampling_weights.append(d_weight)

        except ValueError as e:
            overwatch.warning(f"Skipping `{d_name}` due to Error: {e}")

    return per_dataset_kwargs, sampling_weights

@dataclass
class RLDSBatchTransform:
    action_tokenizer: ActionTokenizer
    base_tokenizer: PreTrainedTokenizerBase
    image_transform: DinoSigLIPImageTransform
    predict_stop_token: bool = True

    # def __call__(self, rlds_batch: Dict[str, Any]) -> Dict[str, Any]:
    #     """Converts a RLDS batch to the format expected by the OpenVLA collator/models."""
    #     dataset_name, action = rlds_batch["dataset_name"], rlds_batch["action"][0]
    #     img_cur = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
    #     img_past1 = Image.fromarray(rlds_batch["observation"]["image_secondary"][0])
    #     img_past2 = Image.fromarray(rlds_batch["observation"]["image_wrist"][0])
    #     lang = rlds_batch["task"]["language_instruction"].decode().lower()
    #
    #     # Construct Chat-based Prompt =>> Input is default query + language instruction, output are the action tokens
    #     prompt_builder = LLaMa2ChatPromptBuilder("prismatic")
    #     conversation = [
    #         {"from": "human", "value": f"What action should the robot take to {lang}?"},
    #         {"from": "gpt", "value": self.action_tokenizer(action)},
    #     ]
    #     for turn in conversation:
    #         prompt_builder.add_turn(turn["from"], turn["value"])
    #
    #     # Tokenize (w/ `base_tokenizer`)
    #     input_ids = self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
    #     labels = list(input_ids)
    #
    #     # Tensorize =>> Run Image Transform to get `pixel_values` =>> Return
    #     #   =>> IMPORTANT :: IF WE'RE USING HF LLM.forward(..., labels=labels), SHIFTING HAPPENS _INSIDE_ MODEL!
    #     input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
    #
    #     tr_img_cur, tr_pst1, tr_pst2 = self.image_transform(img_cur), self.image_transform(img_past1), self.image_transform(img_past2)# , self.image_transform(img_past3),
    #     pixel_values = {
    #             k: torch.cat(
    #                   (tr_img_cur[k], tr_pst1[k], tr_pst2[k]), dim=0  # , tr_pst3[k]
    #             )
    #             for k in tr_img_cur.keys()
    #         }
    #
    #     # [CRITICAL] We do not want to take the loss for anything but the predicted action tokens!
    #     labels[: -(len(action) + 1)] = IGNORE_INDEX
    #     if not self.predict_stop_token:
    #         labels[-1] = IGNORE_INDEX
    #
    #     return dict(pixel_values=pixel_values, input_ids=input_ids, labels=labels, dataset_name=dataset_name)
    def __call__(self, rlds_batch: Dict[str, Any]) -> Dict[str, Any]:
        """Converts a RLDS batch to the format expected by the OpenVLA collator/models."""
        global _INTENT_DEBUG_COUNTER, _INVALID_PHASE_SUPERVISION_COUNTER
        dataset_name, action = rlds_batch["dataset_name"], rlds_batch["action"][0]
        img_cur = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        img_past1 = Image.fromarray(rlds_batch["observation"]["image_secondary"][0])
        img_past2 = Image.fromarray(rlds_batch["observation"]["image_wrist"][0])
        lang = rlds_batch["task"]["language_instruction"].decode().lower()

        # === Sparse-turn intent: decode text + loss mask ===
        intent_text = ""
        intent_loss_mask = False
        turn_bucket = TURN_BUCKET_NON_EVENT
        event_label = 0
        event_loss_mask = True
        phase_label = IGNORE_INDEX
        phase_loss_mask = False
        if "intent" in rlds_batch:
            intent_text = _decode_intent_scalar(rlds_batch["intent"])
            intent_text = intent_text.replace("<intent>", "").replace("</intent>", "").strip()
        if "intent_loss_mask" in rlds_batch:
            intent_loss_mask = _decode_mask_scalar(rlds_batch["intent_loss_mask"])
        if "turn_bucket" in rlds_batch:
            turn_bucket = _decode_int_scalar(rlds_batch["turn_bucket"], default=TURN_BUCKET_NON_EVENT)
        if "event_label" in rlds_batch:
            event_label = _decode_int_scalar(rlds_batch["event_label"], default=0)
        if "event_loss_mask" in rlds_batch:
            event_loss_mask = _decode_mask_scalar(rlds_batch["event_loss_mask"])
        if "phase_label" in rlds_batch:
            phase_label = _decode_int_scalar(rlds_batch["phase_label"], default=IGNORE_INDEX)
        if "phase_loss_mask" in rlds_batch:
            phase_loss_mask = _decode_mask_scalar(rlds_batch["phase_loss_mask"])

        # Backward-compatible fallback for older TFDS shards that only carry the legacy intent fields.
        if "phase_label" not in rlds_batch:
            phase_label = map_intent_to_label(intent_text)
        if "phase_loss_mask" not in rlds_batch:
            phase_loss_mask = intent_loss_mask
        if "turn_bucket" not in rlds_batch:
            if phase_loss_mask and phase_label == 0:
                turn_bucket = TURN_BUCKET_PRE
            elif phase_loss_mask and phase_label == 1:
                turn_bucket = TURN_BUCKET_TURNING
            elif phase_loss_mask and phase_label == 2:
                turn_bucket = TURN_BUCKET_POST
            elif "event_label" in rlds_batch and event_label == 1:
                turn_bucket = TURN_BUCKET_MINOR
            else:
                turn_bucket = TURN_BUCKET_NON_EVENT
        if "event_label" not in rlds_batch:
            event_label = 1 if turn_bucket != TURN_BUCKET_NON_EVENT else 0
        if "event_loss_mask" not in rlds_batch:
            event_loss_mask = True

        # Contract: ignored samples must never become a normal class.
        if not phase_loss_mask:
            phase_label = IGNORE_INDEX
        elif phase_label == IGNORE_INDEX:
            # Defensive guard: stale / mis-packed TFDS shards can carry phase_loss_mask=True
            # while phase_label is still IGNORE_INDEX. Treat them as unsupervised so phase CE
            # never receives an all-ignore batch and surfaces as NaN.
            if _INVALID_PHASE_SUPERVISION_COUNTER < 20 and os.environ.get("RANK", "0") == "0":
                dataset_name_str = (
                    dataset_name.decode("utf-8", errors="ignore") if isinstance(dataset_name, bytes) else str(dataset_name)
                )
                print(
                    "[IntentDebug/InvalidPhaseSupervision] "
                    f"idx={_INVALID_PHASE_SUPERVISION_COUNTER} "
                    f"dataset={dataset_name_str} "
                    f"intent={intent_text!r} "
                    f"event_label={event_label} "
                    f"phase_mask=1 "
                    f"phase_label={phase_label} "
                    "=> forcing phase_loss_mask=0"
                )
            _INVALID_PHASE_SUPERVISION_COUNTER += 1
            phase_loss_mask = False

        if (
            INTENT_DEBUG_ENABLED
            and os.environ.get("RANK", "0") == "0"
            and _INTENT_DEBUG_COUNTER < INTENT_DEBUG_LIMIT
        ):
            try:
                raw_intent = rlds_batch.get("intent", None)
                raw_intent_shape = getattr(raw_intent, "shape", None)
                raw_action_shape = getattr(rlds_batch.get("action", None), "shape", None)
                raw_intent_preview = []
                if raw_intent is not None:
                    raw_intent_arr = np.asarray(raw_intent)
                    preview_len = min(3, len(raw_intent_arr)) if raw_intent_arr.ndim > 0 else 1
                    if raw_intent_arr.ndim == 0:
                        raw_intent_preview = [_decode_intent_scalar(raw_intent_arr.item())]
                    else:
                        for item in raw_intent_arr[:preview_len]:
                            raw_intent_preview.append(_decode_intent_scalar(item))

                dataset_name_str = (
                    dataset_name.decode("utf-8", errors="ignore") if isinstance(dataset_name, bytes) else str(dataset_name)
                )
                print(
                    "[IntentDebug/RLDSBatchTransform] "
                    f"idx={_INTENT_DEBUG_COUNTER} "
                    f"dataset={dataset_name_str} "
                    f"raw_action_shape={raw_action_shape} "
                    f"raw_intent_shape={raw_intent_shape} "
                    f"action0={np.asarray(action).tolist()} "
                    f"turn_bucket={turn_bucket} "
                    f"event_label={event_label} "
                    f"event_mask={int(event_loss_mask)} "
                    f"phase_mask={int(phase_loss_mask)} "
                    f"intent0={intent_text!r} "
                    f"phase_label={phase_label} "
                    f"intent_preview={raw_intent_preview}"
                )
            except Exception as e:
                print(f"[IntentDebug/RLDSBatchTransform] failed: {e}")
            _INTENT_DEBUG_COUNTER += 1

        # Construct Chat-based Prompt with CoT
        prompt_builder = LLaMa2ChatPromptBuilder("prismatic")
        action_text = self.action_tokenizer(action)

        # 第一版稳定方案：恢复原始 OpenFly 动作输出，只把 intent 当作辅助监督。
        gpt_value = action_text

        conversation = [
            {"from": "human", "value": f"What action should the robot take to {lang}?"},
            {"from": "gpt", "value": gpt_value},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize
        input_ids = self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)

        # Tensorize
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        tr_img_cur, tr_pst1, tr_pst2 = self.image_transform(img_cur), self.image_transform(
            img_past1), self.image_transform(img_past2)
        pixel_values = {
            k: torch.cat((tr_img_cur[k], tr_pst1[k], tr_pst2[k]), dim=0)
            for k in tr_img_cur.keys()
        }

        # === 修改：正确的 Mask 计算（考虑 Intent + Action）===
        # 重新 tokenize GPT 回复，计算其长度
        gpt_response_ids = self.base_tokenizer(gpt_value, add_special_tokens=False).input_ids
        response_len = len(gpt_response_ids)
        stop_token_len = 1 if self.predict_stop_token else 0
        cut_index = len(labels) - (response_len + stop_token_len)
        cut_index = max(0, cut_index)
        labels[:cut_index] = IGNORE_INDEX
        intent_position = max(0, cut_index - 1)

        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX

        return dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            labels=labels,
            dataset_name=dataset_name,
            turn_bucket=torch.tensor(turn_bucket, dtype=torch.long),
            event_label=torch.tensor(event_label, dtype=torch.long),
            event_loss_mask=torch.tensor(event_loss_mask, dtype=torch.bool),
            phase_label=torch.tensor(phase_label, dtype=torch.long),
            phase_loss_mask=torch.tensor(phase_loss_mask, dtype=torch.bool),
            intent_label=torch.tensor(phase_label, dtype=torch.long),
            intent_loss_mask=torch.tensor(phase_loss_mask, dtype=torch.bool),
            intent_position=torch.tensor(intent_position, dtype=torch.long),
        )


class RLDSDataset(IterableDataset):
    def __init__(
        self,
        data_root_dir: Path,
        data_mix: str,
        batch_transform: RLDSBatchTransform,
        resize_resolution: Tuple[int, int],
        shuffle_buffer_size: int = 256_000,
        train: bool = True,
        image_aug: bool = False,
        turn_bucket_curriculum: Optional[str] = None,
        turn_bucket_weights: Optional[str] = None,
    ) -> None:
        """Lightweight wrapper around RLDS TFDS Pipeline for use with PyTorch/OpenVLA Data Loaders."""
        self.data_root_dir, self.data_mix, self.batch_transform = data_root_dir, data_mix, batch_transform
        self.turn_bucket_sampling = parse_turn_bucket_weights(turn_bucket_curriculum, turn_bucket_weights)

        OXE_NAMED_MIXTURES: Dict[str, List[Tuple[str, float]]] = {
            "vln_mix" : [                                  
                ("vln", 1.0),
            ],
        }

        mixture_spec = OXE_NAMED_MIXTURES[self.data_mix]

        # fmt: off
        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            self.data_root_dir,
            mixture_spec,
            load_camera_views= ("primary", "secondary", "wrist",),
            load_depth=False,
            load_proprio=False,
            load_language=True,
            action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,
        )
        rlds_config = dict(
            traj_transform_kwargs=dict(
                window_size=1,                                      # If we wanted to feed / predict more than one step
                future_action_window_size=0,                        # For action chunking
                skip_unlabeled=True,                                # Skip trajectories without language labels
            ),
            frame_transform_kwargs=dict(
                resize_size=resize_resolution,
                num_parallel_calls=16,                          # For CPU-intensive ops (decoding, resizing, etc.)
            ),
            dataset_kwargs_list=per_dataset_kwargs,
            shuffle_buffer_size=shuffle_buffer_size,
            sample_weights=weights,
            balance_weights=True,
            traj_transform_threads=len(mixture_spec),
            traj_read_threads=len(mixture_spec),
            train=train,
        )
        if self.turn_bucket_sampling is not None:
            for dataset_kwargs, weight in zip(rlds_config["dataset_kwargs_list"], weights):
                dataset_kwargs["__sample_weight__"] = float(weight)
            rlds_config["turn_bucket_weights"] = self.turn_bucket_sampling
            rlds_config["balance_weights"] = False

        # If applicable, enable image augmentations
        if image_aug:
            rlds_config["frame_transform_kwargs"].update({"image_augment_kwargs" : dict(
                random_resized_crop=dict(scale=[0.9, 0.9], ratio=[1.0, 1.0]),
                random_brightness=[0.2],
                random_contrast=[0.8, 1.2],
                random_saturation=[0.8, 1.2],
                random_hue=[0.05],
                augment_order=[
                    "random_resized_crop",
                    "random_brightness",
                    "random_contrast",
                    "random_saturation",
                    "random_hue",
                ],
            )}),
        # fmt: on

        # Initialize RLDS Dataset
        self.dataset, self.dataset_length, self.dataset_statistics = self.make_dataset(rlds_config)

    def make_dataset(self, rlds_config):
        turn_bucket_weights = rlds_config.pop("turn_bucket_weights", None)
        if turn_bucket_weights is not None:
            return make_turn_bucket_interleaved_dataset(**rlds_config, bucket_weights=turn_bucket_weights)
        return make_interleaved_dataset(**rlds_config)

    def __iter__(self) -> Dict[str, Any]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            yield self.batch_transform(rlds_batch)

    def __len__(self) -> int:
        return self.dataset_length

    # === Explicitly Unused ===
    def __getitem__(self, idx: int) -> None:
        raise NotImplementedError("IterableDataset does not implement map-style __getitem__; see __iter__ instead!")
