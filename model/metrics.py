"""
metrics.py

Utility classes defining a Metrics container and multiple Trackers to enable model/stage-specific logging to various
endpoints (e.g., JSONL local logs, Weights & Biases).
"""

import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple, Union

import jsonlines
import numpy as np
import torch
import wandb

from model.overwatch import initialize_overwatch

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)


# === Define Tracker Interface ===
class Tracker(Protocol):
    def write_hyperparameters(self) -> None: ...

    def write(self, global_step: int, metrics: Dict[str, Union[int, float]]) -> None: ...

    def finalize(self) -> None: ...


# === Individual Tracker Definitions ===
class JSONLinesTracker:
    def __init__(self, run_id: str, run_dir: Path, hparams: Dict[str, Any]) -> None:
        self.run_id, self.run_dir, self.hparams = run_id, run_dir, hparams

    @overwatch.rank_zero_only
    def write_hyperparameters(self) -> None:
        with jsonlines.open(self.run_dir / "run-metrics.jsonl", mode="w", sort_keys=True) as js_tracker:
            js_tracker.write({"run_id": self.run_id, "hparams": self.hparams})

    @overwatch.rank_zero_only
    def write(self, _: int, metrics: Dict[str, Union[int, float]]) -> None:
        with jsonlines.open(self.run_dir / f"{self.run_id}.jsonl", mode="a", sort_keys=True) as js_tracker:
            js_tracker.write(metrics)

    def finalize(self) -> None:
        return


class WeightsBiasesTracker:
    def __init__(
        self,
        run_id: str,
        run_dir: Path,
        hparams: Dict[str, Any],
        project: str = "prismatic",
        entity: Optional[str] = None,
        group: str = "align",
    ) -> None:
        self.run_id, self.run_dir, self.hparams = run_id, run_dir, hparams

        # Get W&B-Specific Initialization Parameters
        self.project, self.entity, self.group, self.wandb_dir = project, entity, group, self.run_dir

        # Call W&B.init()
        self.initialize()

    @overwatch.rank_zero_only
    def initialize(self) -> None:
        wandb.init(
            name=self.run_id,
            dir=self.wandb_dir,
            config=self.hparams,
            project=self.project,
            group=self.group,
        )

    @overwatch.rank_zero_only
    def write_hyperparameters(self) -> None:
        wandb.config = self.hparams

    @overwatch.rank_zero_only
    def write(self, global_step: int, metrics: Dict[str, Union[int, float]]) -> None:
        wandb.log(metrics, step=global_step)

    @staticmethod
    def finalize() -> None:
        if overwatch.is_rank_zero():
            wandb.finish()

        # A job gets 210 seconds to get its affairs in order
        time.sleep(210)


# === Core Metrics Container :: Initializes Trackers => Compiles/Pushes Metrics ===


class Metrics:
    def __init__(
        self,
        active_trackers: Tuple[str, ...],
        run_id: str,
        run_dir: Path,
        hparams: Dict[str, Any],
        stage: str,
        wandb_project: str = "prismatic",
        wandb_entity: Optional[str] = None,
        grad_accumulation_steps: int = 1,
        window_size: int = 128,
    ) -> None:
        self.run_id, self.run_dir, self.hparams, self.stage = run_id, run_dir, hparams, stage

        # Initialize Trackers
        self.trackers = []
        for tracker_type in active_trackers:
            if tracker_type == "jsonl":
                tracker = JSONLinesTracker(run_id, run_dir, hparams)
            elif tracker_type == "wandb":
                tracker = WeightsBiasesTracker(
                    run_id, run_dir, hparams, project=wandb_project, group=self.stage
                )
            else:
                raise ValueError(f"Tracker with type `{tracker_type} is not supported!")

            # Add Hyperparameters --> add to `self.trackers`
            tracker.write_hyperparameters()
            self.trackers.append(tracker)

        # Create Universal Metrics Buffers
        self.global_step, self.start_time, self.step_start_time = 0, time.time(), time.time()
        self.state = {
            "loss_raw": deque(maxlen=grad_accumulation_steps),
            "loss": deque(maxlen=window_size),
            "step_time": deque(maxlen=window_size),
            "lr": [],
        }

    def log(self, global_step: int, metrics: Dict[str, Union[int, float]]) -> None:
        for tracker in self.trackers:
            tracker.write(global_step, metrics)

    def get_status(self, loss: Optional[torch.Tensor] = None) -> str:
        lr = self.state["lr"][-1] if len(self.state["lr"]) > 0 else 0
        if loss is None:
            return f"=>> [Global Step] {self.global_step:06d} =>> LR :: {lr:.6f}"

        # Otherwise, embed `loss` in status report!
        return f"=>> [Global Step] {self.global_step:06d} =>> LR :: {lr:.6f} -- Loss :: {loss:.4f}"

    def commit(
        self, *, global_step: Optional[int] = None, lr: Optional[float] = None, update_step_time: bool = False, **kwargs
    ) -> None:
        """Update all metrics in `self.state` by iterating through special positional arguments & kwargs."""
        if global_step is not None:
            self.global_step = global_step

        # For all other variables --> only track on rank zero!
        if not overwatch.is_rank_zero():
            return

        # Special Positional Arguments
        if lr is not None:
            self.state["lr"].append(lr)

        if update_step_time:
            self.state["step_time"].append(time.time() - self.step_start_time)
            self.step_start_time = time.time()

        # Generic Keyword Arguments
        for key, value in kwargs.items():
            if key == "loss":
                loss_val = value.detach()
                self.state["loss_raw"].append(loss_val)
                self.state["loss"].append(loss_val)
            else:
                self.state[key].append(value.detach())

    @overwatch.rank_zero_only
    def push(self) -> str:
        # Note :: Raw Loss is an Average over Gradient Accumulation Steps --> No Smoothing!
        loss_raw = torch.stack(list(self.state["loss_raw"])).mean().item()
        loss = torch.stack(list(self.state["loss"])).mean().item()
        step_time, lr = np.mean(list(self.state["step_time"])), self.state["lr"][-1]
        status = self.get_status(loss)

        # Fire to Trackers
        prefix = self.stage.capitalize()
        self.log(
            self.global_step,
            metrics={
                f"{prefix}/Step": self.global_step,
                f"{prefix}/Loss": loss,
                f"{prefix}/Loss (Raw)": loss_raw,
                f"{prefix}/Learning Rate": lr,
                f"{prefix}/Step Time": step_time,
            },
        )
        return status

    def finalize(self) -> str:
        for tracker in self.trackers:
            tracker.finalize()


class VLAMetrics:
    def __init__(
        self,
        active_trackers: Tuple[str, ...],
        run_id: str,
        run_dir: Path,
        hparams: Dict[str, Any],
        wandb_project: str = "openvla",
        wandb_entity: Optional[str] = "stanford-voltron",
        grad_accumulation_steps: int = 1,
        window_size: int = 1,
        resume_step: Optional[int] = None,
        resume_epoch: Optional[int] = None,
    ) -> None:
        self.run_id, self.run_dir, self.hparams = run_id, run_dir, hparams

        # Initialize Trackers
        self.trackers = []
        for tracker_type in active_trackers:
            if tracker_type == "jsonl":
                tracker = JSONLinesTracker(run_id, run_dir, hparams)
            elif tracker_type == "wandb":
                tracker = WeightsBiasesTracker(
                    run_id, run_dir, hparams, project=wandb_project,  group="vla-train"
                )
            else:
                raise ValueError(f"Tracker with type `{tracker_type} is not supported!")

            # Add Hyperparameters --> add to `self.trackers`
            tracker.write_hyperparameters()
            self.trackers.append(tracker)

        # Create Universal Metrics Buffers
        self.global_step = 0 if resume_step is None else resume_step
        self.epoch = 0 if resume_epoch is None else resume_epoch
        self.start_time, self.step_start_time = time.time(), time.time()
        self.state = {
            "loss_raw": deque(maxlen=grad_accumulation_steps),
            "loss": deque(maxlen=window_size),
            "l1_loss": deque(maxlen=window_size),
            "action_accuracy": deque(maxlen=window_size),
            "event_accuracy": deque(maxlen=window_size),
            "event_loss": deque(maxlen=window_size),
            "event_positive_ratio": deque(maxlen=window_size),
            "event_precision": deque(maxlen=window_size),
            "event_recall": deque(maxlen=window_size),
            "event_grad_norm": deque(maxlen=window_size),
            "intent_accuracy": deque(maxlen=window_size),
            "intent_loss": deque(maxlen=window_size),
            "intent_grad_norm": deque(maxlen=window_size),
            "has_event_labels": deque(maxlen=window_size),
            "has_event_loss_mask": deque(maxlen=window_size),
            "has_event_logits": deque(maxlen=window_size),
            "has_event_head": deque(maxlen=window_size),
            "valid_event_count": deque(maxlen=window_size),
            "intent_label_mode": deque(maxlen=window_size),
            "intent_pred_mode": deque(maxlen=window_size),
            "has_intent_labels": deque(maxlen=window_size),
            "has_intent_loss_mask": deque(maxlen=window_size),
            "has_intent_logits": deque(maxlen=window_size),
            "has_intent_hidden_states": deque(maxlen=window_size),
            "has_intent_head": deque(maxlen=window_size),
            "did_intent_branch_run": deque(maxlen=window_size),
            "valid_intent_count": deque(maxlen=window_size),
            "step_time": deque(maxlen=window_size),
            "lr": [],
            "loss_recent20": deque(maxlen=20),
            "loss_recent100": deque(maxlen=100),
            "action_accuracy_recent20": deque(maxlen=20),
            "action_accuracy_recent100": deque(maxlen=100),
            "event_accuracy_recent20": deque(maxlen=20),
            "event_accuracy_recent100": deque(maxlen=100),
            "phase_accuracy_recent20": deque(maxlen=20),
            "phase_accuracy_recent100": deque(maxlen=100),
        }

        # Created metrics buffers for individual tracked datasets
        self.dataset_trackers = defaultdict(lambda: VLAMetrics([], "", "", {}))

    def log(self, global_step: int, metrics: Dict[str, Union[int, float]]) -> None:
        for tracker in self.trackers:
            tracker.write(global_step, metrics)

    def get_status(self, loss: Optional[torch.Tensor] = None) -> str:
        lr = self.state["lr"][-1] if len(self.state["lr"]) > 0 else 0
        if loss is None:
            return f"=>> [Epoch {self.epoch:03d}] Global Step {self.global_step:06d} =>> LR :: {lr:.6f}"

        # Otherwise, embed `loss` in status report!
        if len(self.state["event_accuracy"]) > 0 or len(self.state["intent_accuracy"]) > 0:
            event_accuracy = (
                torch.stack(list(self.state["event_accuracy"])).mean().item()
                if len(self.state["event_accuracy"]) > 0
                else 0.0
            )
            intent_accuracy = (
                torch.stack(list(self.state["intent_accuracy"])).mean().item()
                if len(self.state["intent_accuracy"]) > 0
                else 0.0
            )
            return (
                f"=>> [Epoch {self.epoch:03d}] Global Step {self.global_step:06d} "
                f"=>> LR :: {lr:.6f} - Loss :: {loss:.4f} - Event Acc :: {event_accuracy:.4f} - Phase Acc :: {intent_accuracy:.4f}"
            )
        return f"=>> [Epoch {self.epoch:03d}] Global Step {self.global_step:06d} =>> LR :: {lr:.6f} - Loss :: {loss:.4f}"

    def commit(
        self,
        *,
        global_step: Optional[int] = None,
        epoch: Optional[int] = None,
        lr: Optional[float] = None,
        update_step_time: bool = False,
        **kwargs,
    ) -> None:
        """Update all metrics in `self.state` by iterating through special positional arguments & kwargs."""
        if global_step is not None:
            self.global_step = global_step

        if epoch is not None:
            self.epoch = epoch

        # For all other variables --> only track on rank zero!
        if not overwatch.is_rank_zero():
            return

        # Special Positional Arguments
        if lr is not None:
            self.state["lr"].append(lr)

        if update_step_time:
            self.state["step_time"].append(time.time() - self.step_start_time)
            self.step_start_time = time.time()

        # Generic Keyword Arguments
        for key, value in kwargs.items():
            if key == "loss":
                loss_val = value.detach()
                self.state["loss_raw"].append(loss_val)
                self.state["loss"].append(loss_val)
                self.state["loss_recent20"].append(loss_val)
                self.state["loss_recent100"].append(loss_val)
            else:
                self.state[key].append(value.detach())
                if key == "action_accuracy":
                    self.state["action_accuracy_recent20"].append(value.detach())
                    self.state["action_accuracy_recent100"].append(value.detach())
                elif key == "event_accuracy":
                    self.state["event_accuracy_recent20"].append(value.detach())
                    self.state["event_accuracy_recent100"].append(value.detach())
                elif key == "intent_accuracy":
                    self.state["phase_accuracy_recent20"].append(value.detach())
                    self.state["phase_accuracy_recent100"].append(value.detach())

    def commit_for_dataset(self, dataset_name: str, **kwargs) -> None:
        self.dataset_trackers[dataset_name].commit(**kwargs)

    @overwatch.rank_zero_only
    def push(self) -> str:
        # Note :: Raw Loss is an Average over Gradient Accumulation Steps --> No Smoothing!
        loss_raw = torch.stack(list(self.state["loss_raw"])).mean().item()
        loss = torch.stack(list(self.state["loss"])).mean().item()
        l1_loss = torch.stack(list(self.state["l1_loss"])).mean().item()
        action_accuracy = torch.stack(list(self.state["action_accuracy"])).mean().item()
        event_accuracy = torch.stack(list(self.state["event_accuracy"])).mean().item() if len(self.state["event_accuracy"]) > 0 else 0.0
        event_loss = torch.stack(list(self.state["event_loss"])).mean().item() if len(self.state["event_loss"]) > 0 else 0.0
        event_positive_ratio = (
            torch.stack(list(self.state["event_positive_ratio"])).mean().item()
            if len(self.state["event_positive_ratio"]) > 0
            else 0.0
        )
        event_precision = (
            torch.stack(list(self.state["event_precision"])).mean().item()
            if len(self.state["event_precision"]) > 0
            else 0.0
        )
        event_recall = (
            torch.stack(list(self.state["event_recall"])).mean().item()
            if len(self.state["event_recall"]) > 0
            else 0.0
        )
        event_grad_norm = (
            torch.stack(list(self.state["event_grad_norm"])).mean().item() if len(self.state["event_grad_norm"]) > 0 else 0.0
        )
        intent_accuracy = torch.stack(list(self.state["intent_accuracy"])).mean().item() if len(self.state["intent_accuracy"]) > 0 else 0.0
        intent_loss = torch.stack(list(self.state["intent_loss"])).mean().item() if len(self.state["intent_loss"]) > 0 else 0.0
        intent_grad_norm = (
            torch.stack(list(self.state["intent_grad_norm"])).mean().item() if len(self.state["intent_grad_norm"]) > 0 else 0.0
        )
        intent_label_mode = (
            torch.stack(list(self.state["intent_label_mode"])).float().mean().item() if len(self.state["intent_label_mode"]) > 0 else -1.0
        )
        intent_pred_mode = (
            torch.stack(list(self.state["intent_pred_mode"])).float().mean().item() if len(self.state["intent_pred_mode"]) > 0 else -1.0
        )
        has_event_labels = (
            torch.stack(list(self.state["has_event_labels"])).float().mean().item() if len(self.state["has_event_labels"]) > 0 else 0.0
        )
        has_event_loss_mask = (
            torch.stack(list(self.state["has_event_loss_mask"])).float().mean().item()
            if len(self.state["has_event_loss_mask"]) > 0
            else 0.0
        )
        has_event_logits = (
            torch.stack(list(self.state["has_event_logits"])).float().mean().item() if len(self.state["has_event_logits"]) > 0 else 0.0
        )
        has_event_head = (
            torch.stack(list(self.state["has_event_head"])).float().mean().item() if len(self.state["has_event_head"]) > 0 else 0.0
        )
        valid_event_count = (
            torch.stack(list(self.state["valid_event_count"])).float().mean().item() if len(self.state["valid_event_count"]) > 0 else 0.0
        )
        has_intent_labels = (
            torch.stack(list(self.state["has_intent_labels"])).float().mean().item() if len(self.state["has_intent_labels"]) > 0 else 0.0
        )
        has_intent_loss_mask = (
            torch.stack(list(self.state["has_intent_loss_mask"])).float().mean().item()
            if len(self.state["has_intent_loss_mask"]) > 0
            else 0.0
        )
        has_intent_logits = (
            torch.stack(list(self.state["has_intent_logits"])).float().mean().item() if len(self.state["has_intent_logits"]) > 0 else 0.0
        )
        has_intent_hidden_states = (
            torch.stack(list(self.state["has_intent_hidden_states"])).float().mean().item()
            if len(self.state["has_intent_hidden_states"]) > 0
            else 0.0
        )
        has_intent_head = (
            torch.stack(list(self.state["has_intent_head"])).float().mean().item()
            if len(self.state["has_intent_head"]) > 0
            else 0.0
        )
        did_intent_branch_run = (
            torch.stack(list(self.state["did_intent_branch_run"])).float().mean().item()
            if len(self.state["did_intent_branch_run"]) > 0
            else 0.0
        )
        valid_intent_count = (
            torch.stack(list(self.state["valid_intent_count"])).float().mean().item()
            if len(self.state["valid_intent_count"]) > 0
            else 0.0
        )
        loss_recent20 = torch.stack(list(self.state["loss_recent20"])).mean().item() if len(self.state["loss_recent20"]) > 0 else loss
        loss_recent100 = torch.stack(list(self.state["loss_recent100"])).mean().item() if len(self.state["loss_recent100"]) > 0 else loss
        action_accuracy_recent20 = (
            torch.stack(list(self.state["action_accuracy_recent20"])).mean().item()
            if len(self.state["action_accuracy_recent20"]) > 0
            else action_accuracy
        )
        action_accuracy_recent100 = (
            torch.stack(list(self.state["action_accuracy_recent100"])).mean().item()
            if len(self.state["action_accuracy_recent100"]) > 0
            else action_accuracy
        )
        event_accuracy_recent20 = (
            torch.stack(list(self.state["event_accuracy_recent20"])).mean().item()
            if len(self.state["event_accuracy_recent20"]) > 0
            else event_accuracy
        )
        event_accuracy_recent100 = (
            torch.stack(list(self.state["event_accuracy_recent100"])).mean().item()
            if len(self.state["event_accuracy_recent100"]) > 0
            else event_accuracy
        )
        phase_accuracy_recent20 = (
            torch.stack(list(self.state["phase_accuracy_recent20"])).mean().item()
            if len(self.state["phase_accuracy_recent20"]) > 0
            else intent_accuracy
        )
        phase_accuracy_recent100 = (
            torch.stack(list(self.state["phase_accuracy_recent100"])).mean().item()
            if len(self.state["phase_accuracy_recent100"]) > 0
            else intent_accuracy
        )
        step_time, lr = np.mean(list(self.state["step_time"])), self.state["lr"][-1]
        status = self.get_status(loss)

        # Get metrics per dataset
        dataset_metrics = {}
        for ds, tracker in self.dataset_trackers.items():
            dataset_metrics.update(
                {
                    f"{ds}/L1 Loss": torch.stack(list(tracker.state["l1_loss"])).mean().item(),
                    f"{ds}/Action Token Accuracy": torch.stack(list(tracker.state["action_accuracy"])).mean().item(),
                }
            )

        # Fire to Trackers
        prefix = "VLA Train"
        self.log(
            self.global_step,
            metrics={
                f"{prefix}/Step": self.global_step,
                f"{prefix}/Epoch": self.epoch,
                f"{prefix}/Loss": loss,
                f"{prefix}/L1 Loss": l1_loss,
                f"{prefix}/Action Token Accuracy": action_accuracy,
                f"{prefix}/Event Accuracy": event_accuracy,
                f"{prefix}/Event Loss": event_loss,
                f"{prefix}/Event Positive Ratio": event_positive_ratio,
                f"{prefix}/Event Precision": event_precision,
                f"{prefix}/Event Recall": event_recall,
                f"{prefix}/Event Grad Norm": event_grad_norm,
                f"{prefix}/Phase Accuracy": intent_accuracy,
                f"{prefix}/Phase Loss": intent_loss,
                f"{prefix}/Phase Grad Norm": intent_grad_norm,
                f"{prefix}/Valid Phase Count": valid_intent_count,
                f"{prefix}/Has Event Labels": has_event_labels,
                f"{prefix}/Has Event Loss Mask": has_event_loss_mask,
                f"{prefix}/Has Event Logits": has_event_logits,
                f"{prefix}/Has Event Head": has_event_head,
                f"{prefix}/Valid Event Count": valid_event_count,
                f"{prefix}/Intent Label Mode": intent_label_mode,
                f"{prefix}/Intent Pred Mode": intent_pred_mode,
                f"{prefix}/Has Intent Labels": has_intent_labels,
                f"{prefix}/Has Intent Loss Mask": has_intent_loss_mask,
                f"{prefix}/Has Intent Logits": has_intent_logits,
                f"{prefix}/Has Intent Hidden States": has_intent_hidden_states,
                f"{prefix}/Has Intent Head": has_intent_head,
                f"{prefix}/Did Intent Branch Run": did_intent_branch_run,
                f"{prefix}/Valid Intent Count": valid_intent_count,
                f"{prefix}/Loss (Raw)": loss_raw,
                f"{prefix}/Loss Recent20": loss_recent20,
                f"{prefix}/Loss Recent100": loss_recent100,
                f"{prefix}/Action Token Accuracy Recent20": action_accuracy_recent20,
                f"{prefix}/Action Token Accuracy Recent100": action_accuracy_recent100,
                f"{prefix}/Event Accuracy Recent20": event_accuracy_recent20,
                f"{prefix}/Event Accuracy Recent100": event_accuracy_recent100,
                f"{prefix}/Phase Accuracy Recent20": phase_accuracy_recent20,
                f"{prefix}/Phase Accuracy Recent100": phase_accuracy_recent100,
                f"{prefix}/Learning Rate": lr,
                f"{prefix}/Step Time": step_time,
                **dataset_metrics,
            },
        )
        return status

    def finalize(self) -> str:
        for tracker in self.trackers:
            tracker.finalize()
