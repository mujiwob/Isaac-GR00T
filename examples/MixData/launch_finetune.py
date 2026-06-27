# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Launch finetuning for N1.7 on "single node".
# Minimal invasive version:
# 1. keep original FinetuneConfig + tyro logic
# 2. add multi-robot modality registration
# 3. add optional --dataset-config yaml loading

import argparse
import json
import os
import sys
from pathlib import Path

import tyro
import yaml

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


# ==================== 新增 1：多机器人类型注册 ====================
def register_multi_robot_modality_configs():
    """
    Register multi-robot modality configs in memory.

    This is equivalent to your old multi_robot_config.py registration,
    but written compactly to reduce repeated code.
    """
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    def make_non_eef_config(video_keys, state_action_keys):
        return {
            "video": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(video_keys),
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(state_action_keys),
            ),
            "action": ModalityConfig(
                delta_indices=list(range(30)),
                modality_keys=list(state_action_keys),
                action_configs=[
                    ActionConfig(
                        rep=ActionRepresentation.RELATIVE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.RELATIVE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                ],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.task_description"],
            ),
        }
    # GR2=============================================================
    GR2_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_head_left", "cam_head_right"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_hand_qpos", "right_hand_qpos",
                "head_qpos", "waist_qpos", 
                "left_leg_qpos", "right_leg_qpos",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                            "left_hand_qpos", "right_hand_qpos",
                            "head_qpos", "waist_qpos", 
                            "left_leg_qpos", "right_leg_qpos",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # lejukuafu======================================================
    LEJUKUAFU_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "neck_qpos",
                "left_leg_qpos", "right_leg_qpos",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "neck_qpos",
                "left_leg_qpos", "right_leg_qpos",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # ZHIYUANA2_Config==============================================================
    ZHIYUANA2_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_head", "cam_chest_left", "cam_chest_right"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_hand_qpos", "right_hand_qpos",
                "head_qpos",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", "left_hand_qpos", "right_hand_qpos", "head_qpos",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # QINLONGROS2_Config===================================================================================
    QINLONGROS2_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "neck_qpos", "waist_qpos",
                "left_leg", "right_leg"
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",
                           "neck_qpos", "waist_qpos",
                           "left_leg", "right_leg"],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # ASTRIBOTS1_Config===============================================================================================
    ASTRIBOTS1_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist", "cam_torso"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "neck_qpos", "waist_qpos",],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",
                           "neck_qpos", "waist_qpos",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # FR3_Config========================================================================================================
    FR3_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_eef", "right_eef",
                "left_quaternion", "right_quaternion"
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                           "left_gripper", "right_gripper",
                           "left_eef", "right_eef",
                           "left_quaternion", "right_quaternion"],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # DWHEEL_Config =============================================================================================
    DWHEEL_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "waist_qpos", "robot_vel"
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",
                           "waist_qpos", "robot_vel"],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # agilex_1cam=====================================================================================
    agilex_1cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # agilex_3cam=====================================================================================
    agilex_3cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # franka_1cam_Config=====================================================================================
    franka_1cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # franka_3cam_Config=====================================================================================
    franka_3cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left", "cam_right"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # franka_4cam_Config=====================================================================================
    franka_4cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_left", "cam_right", "cam_top"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # franka_6cam_Config=====================================================================================
    franka_6cam_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_top", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # tianyi_Config=====================================================================================
    tianyi_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # tienkung_dim16_Config=====================================================================================
    tienkung_dim16_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # tienkung_dim26_Config=====================================================================================
    tienkung_dim26_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_finger", "right_finger",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_finger", "right_finger",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # ur5_Config=====================================================================================
    ur5_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_top", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_gripper", "right_gripper",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # ur5_dex_Config=====================================================================================
    ur5_dex_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_top", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_finger", "right_finger",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos", 
                           "left_finger", "right_finger",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # LIBERO_FRANKA_PANDA_Config==================================================================================
    LIBERO_FRANKA_PANDA_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "arm_qpos", "eef",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["eef", "gripper"],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF, format=ActionFormat.XYZ_ROTVEC),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # sim_robotwin2_aloha_agilex_Config=====================================================================================
    sim_robotwin2_aloha_agilex_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_high", "cam_head", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_xyz", "right_xyz",
                "left_quat", "right_quat",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                    "left_gripper", "right_gripper",
                    "left_xyz", "right_xyz",
                    "left_quat", "right_quat",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # sim_robotwin2_arx_x5_Config=====================================================================================
    sim_robotwin2_arx_x5_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_head", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_xyz", "right_xyz",
                "left_quat", "right_quat",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                    "left_gripper", "right_gripper",
                    "left_xyz", "right_xyz",
                    "left_quat", "right_quat",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # sim_robotwin2_franka_Config=====================================================================================
    sim_robotwin2_franka_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_third", "cam_head", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_xyz", "right_xyz",
                "left_quat", "right_quat",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                    "left_gripper", "right_gripper",
                    "left_xyz", "right_xyz",
                    "left_quat", "right_quat",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # sim_robotwin2_piper_Config=====================================================================================
    sim_robotwin2_piper_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_head", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_xyz", "right_xyz",
                "left_quat", "right_quat",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                    "left_gripper", "right_gripper",
                    "left_xyz", "right_xyz",
                    "left_quat", "right_quat",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    # sim_robotwin2_ur5_Config=====================================================================================
    sim_robotwin2_ur5_Config = {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["cam_third", "cam_head", "cam_left_wrist", "cam_right_wrist"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm_qpos", "right_arm_qpos",
                "left_gripper", "right_gripper",
                "left_xyz", "right_xyz",
                "left_quat", "right_quat",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(30)),
            modality_keys=["left_arm_qpos", "right_arm_qpos",
                    "left_gripper", "right_gripper",
                    "left_xyz", "right_xyz",
                    "left_quat", "right_quat",],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }
    #=================
    cam_high_wrist = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    arm_gripper = ["left_arm_qpos", "right_arm_qpos", "left_gripper", "right_gripper"]

    registry = {
        EmbodimentTag.QinLongROS2: QINLONGROS2_Config,
        EmbodimentTag.QinLongROS1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.Genie1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.GR2: GR2_Config,
        EmbodimentTag.lejukuafu: LEJUKUAFU_Config,
        EmbodimentTag.xinghaitu_r1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.ZhiYuanA2: ZHIYUANA2_Config,
        EmbodimentTag.arx_loong: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.AstribotS1: ASTRIBOTS1_Config,
        EmbodimentTag.cobotmagic: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.fr3: FR3_Config,
        EmbodimentTag.TIANJI: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.DualUR5e: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.Dwheel: DWHEEL_Config,
        EmbodimentTag.zhengzhou_zhiyuan_G1: make_non_eef_config(cam_high_wrist, arm_gripper),
        # robomind
        EmbodimentTag.agilex_1cam: agilex_1cam_Config,
        EmbodimentTag.agilex_3cam: agilex_3cam_Config,
        EmbodimentTag.franka_1cam: franka_1cam_Config,
        EmbodimentTag.franka_3cam: franka_3cam_Config,
        EmbodimentTag.franka_4cam: franka_4cam_Config,
        EmbodimentTag.franka_6cam: franka_6cam_Config,
        EmbodimentTag.tianyi: tianyi_Config,
        EmbodimentTag.tienkung_dim16: tienkung_dim16_Config,
        EmbodimentTag.tienkung_dim26: tienkung_dim26_Config,
        EmbodimentTag.ur5: ur5_Config,
        EmbodimentTag.ur5_dex: ur5_dex_Config,
        # sim
        EmbodimentTag.sim_libero_franka: LIBERO_FRANKA_PANDA_Config,
        EmbodimentTag.sim_robotwin2_aloha_agilex: sim_robotwin2_aloha_agilex_Config,
        EmbodimentTag.sim_robotwin2_arx_x5: sim_robotwin2_arx_x5_Config,
        EmbodimentTag.sim_robotwin2_franka: sim_robotwin2_franka_Config,
        EmbodimentTag.sim_robotwin2_piper: sim_robotwin2_piper_Config,
        EmbodimentTag.sim_robotwin2_ur5: sim_robotwin2_ur5_Config,
    }

    for tag, modality_config in registry.items():
        MODALITY_CONFIGS[tag.value] = modality_config

    print(f"✓ Registered {len(registry)} multi-robot modality configs in memory")


# ==================== 新增 2：只提前解析 --dataset-config ====================
def extract_dataset_config_arg():
    """
    Extract --dataset-config before tyro parses FinetuneConfig.

    This avoids modifying FinetuneConfig and avoids tyro unknown-argument errors.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset-config", type=str, default=None)

    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    return args.dataset_config


def load_dataset_config(dataset_config_path: str):
    path = Path(dataset_config_path)

    if not path.exists():
        candidate = Path(__file__).parent / dataset_config_path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Cannot find dataset config file: {dataset_config_path}")

    print(f"Loading dataset config from: {path}")

    with open(path, "r", encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)

    if not isinstance(dataset_cfg, dict) or "datasets" not in dataset_cfg:
        raise ValueError(
            f"Invalid dataset config: {path}. Expected YAML format with top-level key: datasets"
        )

    if not isinstance(dataset_cfg["datasets"], list) or len(dataset_cfg["datasets"]) == 0:
        raise ValueError(f"Invalid dataset config: {path}. `datasets` must be a non-empty list.")

    return dataset_cfg["datasets"]


if __name__ == "__main__":
    # 新增：提前取出 --dataset-config，避免 tyro 报 unknown argument
    dataset_config_path = extract_dataset_config_arg()

    # Set LOGURU_LEVEL environment variable if not already set, default: INFO
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"

    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)

    from gr00t.data.embodiment_tags import EmbodimentTag

    # 新增：如果使用多机器人 YAML，则注册多机器人类型
    if dataset_config_path is not None:
        register_multi_robot_modality_configs()

    # ==================== 修改点：dataset 来源二选一 ====================
    if dataset_config_path is not None:
        # 多机器人 / 多数据集模式：从 YAML 读取 datasets
        datasets = load_dataset_config(dataset_config_path)
    else:
        # 原始单数据集模式：完全保留原逻辑
        if not ft_config.dataset_path or not ft_config.embodiment_tag:
            raise ValueError(
                "Single-dataset mode requires --dataset-path and --embodiment-tag "
                "when --dataset-config is not provided."
            )
        # all rank workers should register for the modality config
        if ft_config.modality_config_path is not None:
            load_modality_config(ft_config.modality_config_path)
        ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
        embodiment_tag = ft_config.embodiment_tag.value

        datasets = [
            {
                "dataset_paths": [ft_config.dataset_path],
                "mix_ratio": 1.0,
                "embodiment_tag": embodiment_tag,
            }
        ]

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": datasets,
            }
        }
    )
    config.load_config_path = None

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params

    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.model_name = os.getenv("GR00T_BACKBONE_MODEL_NAME", "nvidia/Cosmos-Reason2-2B")
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    # 新增：多机器人时建议设置，避免 embodiment 数量不够
    if dataset_config_path is not None and hasattr(config.model, "max_num_embodiments"):
        config.model.max_num_embodiments = max(
            getattr(config.model, "max_num_embodiments", 0) or 0,
            64,
        )

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch

    config.training.save_only_model = ft_config.save_only_model
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)