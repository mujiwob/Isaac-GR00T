#!/usr/bin/env python3
"""
支持自定义配置的数据集统计预计算脚本 (批量模式)

使用方法:
    python precompute_with_custom_config.py --dataset-config multi_robot_datasets.yaml --num-workers 8
"""

import argparse
import sys
import os
import yaml
import json
import concurrent.futures
from pathlib import Path


# ==================== 1. 配置注册部分 (原 multi_robot_config.py 内容) ====================
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ModalityConfig,
    ActionConfig,
    ActionRepresentation,
    ActionType,
    ActionFormat,
)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
# ========== 青龙配置 ==========
# ==================== 1. 配置注册部分：与训练脚本保持一致 ====================
# 依赖前置 imports:
# from gr00t.data.embodiment_tags import EmbodimentTag
# from gr00t.data.types import ModalityConfig, ActionConfig, ActionRepresentation, ActionType, ActionFormat
# from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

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
            "neck_qpos", "waist_qpos",
            "chassis"
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(30)),
        modality_keys=["left_arm_qpos", "right_arm_qpos", 
                       "left_gripper", "right_gripper",
                       "neck_qpos", "waist_qpos",
                       "chassis"],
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
# LIBERO_FRANKA_PANDA_Config=====================================================================================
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
# =========================================================


def _shorten_text(text: str, max_chars: int = 120) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\n", " ").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def count_dataset_steps(dataset_path: str) -> int:
    """
    统计单个数据集的数据维度 step 总数（按 episode 长度求和）。
    优先读取: meta/episodes.jsonl -> 每行的 length / num_frames
    """
    path_obj = Path(dataset_path)
    episodes_file = path_obj / "meta" / "episodes.jsonl"

    if not episodes_file.exists():
        return 0

    total = 0
    with episodes_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += int(obj.get("length", obj.get("num_frames", 0)))
    return total


def _collect_task_texts(path_obj: Path) -> list[str]:
    """
    收集任务文本：
    1) meta/tasks.jsonl 的 task（优先）
    2) meta/episodes.jsonl 的 tasks / sub_tasks[].text（兼容）
    """
    texts: list[str] = []

    tasks_file = path_obj / "meta" / "tasks.jsonl"
    episodes_file = path_obj / "meta" / "episodes.jsonl"

    if tasks_file.exists():
        with tasks_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get("task", "")
                if isinstance(t, str) and t.strip():
                    texts.append(t)

    if episodes_file.exists():
        with episodes_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                tasks = obj.get("tasks", [])
                if isinstance(tasks, str):
                    tasks = [tasks]
                if isinstance(tasks, list):
                    for t in tasks:
                        if isinstance(t, str) and t.strip():
                            texts.append(t)

                sub_tasks = obj.get("sub_tasks", [])
                if isinstance(sub_tasks, list):
                    for st in sub_tasks:
                        if isinstance(st, dict):
                            t = st.get("text", "")
                            if isinstance(t, str) and t.strip():
                                texts.append(t)

    return texts


# ==================== [新增功能] 计算最大Token长度 ====================
def get_max_token_length(dataset_path: str, tokenizer_path: str) -> dict:
    """
    计算两种长度：
    - raw_max: 裸文本 tokenize 长度
    - chat_max: 套用 chat template 后长度（更接近训练输入）
    同时返回对应的任务文本以便验证。
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor

    path_obj = Path(dataset_path)
    texts = _collect_task_texts(path_obj)
    if not texts:
        return {
            "raw_max": 0,
            "chat_max": 0,
            "raw_max_text": "",
            "chat_max_text": "",
        }

    try:
        processor = AutoProcessor.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            clean_up_tokenization_spaces=False,
        )
        tokenizer = processor.tokenizer
    except Exception as e:
        print(f"\n⚠️ 无法加载 processor/tokenizer {tokenizer_path}: {e}")
        return {
            "raw_max": 0,
            "chat_max": 0,
            "raw_max_text": "",
            "chat_max_text": "",
        }

    def _raw_len(text: str) -> int:
        ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        return len(ids)

    def _chat_len(text: str) -> int:
        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=False,
            )
            ids = tokenizer(
                rendered,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            return len(ids)
        return _raw_len(text)

    raw_max = 0
    chat_max = 0
    raw_max_text = ""
    chat_max_text = ""

    for t in texts:
        r = _raw_len(t)
        c = _chat_len(t)
        if r > raw_max:
            raw_max = r
            raw_max_text = t
        if c > chat_max:
            chat_max = c
            chat_max_text = t

    return {
        "raw_max": raw_max,
        "chat_max": chat_max,
        "raw_max_text": raw_max_text,
        "chat_max_text": chat_max_text,
    }
# ===================================================================


def process_single_dataset(
    dataset_path: str,
    embodiment_tag_str: str,
    calc_token_len: bool = False,
    tokenizer_path: str = "",
):
    """
    单个任务：并行 worker 内完成
    1) 统计 steps
    2) generate_stats
    3) generate_rel_stats
    4) 计算最大 Token 长度 (可选)
    """
    from gr00t.data.stats import generate_stats, generate_rel_stats

    path_obj = Path(dataset_path)
    result = {
        "name": path_obj.name,
        "path": str(path_obj),
        "tag": embodiment_tag_str,
        "steps": 0,
        "raw_max_tokens": 0,
        "chat_max_tokens": 0,
        "raw_max_text": "",
        "chat_max_text": "",
        "ok": False,
        "error": None,
    }

    if not path_obj.exists():
        result["error"] = f"数据集路径不存在: {dataset_path}"
        return result

    # Tag 解析
    # Tag 解析
    try:
        emb_tag = EmbodimentTag.resolve(embodiment_tag_str)
    except ValueError:
        result["error"] = f"无效 embodiment_tag: {embodiment_tag_str}"
        return result

    try:
        result["steps"] = count_dataset_steps(dataset_path)
        generate_stats(path_obj)
        generate_rel_stats(path_obj, emb_tag)

        if calc_token_len and tokenizer_path:
            lens = get_max_token_length(dataset_path, tokenizer_path)
            result["raw_max_tokens"] = int(lens.get("raw_max", 0))
            result["chat_max_tokens"] = int(lens.get("chat_max", 0))
            result["raw_max_text"] = str(lens.get("raw_max_text", ""))
            result["chat_max_text"] = str(lens.get("chat_max_text", ""))

        result["ok"] = True
        result["tag"] = emb_tag.value
        return result
    except Exception as e:
        import traceback
        result["error"] = traceback.format_exc()
    
        print(
            "\n❌ DATASET FAILED\n"
            f"name={result['name']}\n"
            f"path={result['path']}\n"
            f"tag={result['tag']}\n"
            f"steps={result['steps']}\n"
            f"error=\n{result['error']}\n",
            flush=True,
        )
    
        return result


def main():
    parser = argparse.ArgumentParser(description="批量预计算数据集统计（读取YAML配置）")

    parser.add_argument(
        "--dataset-config",
        type=str,
        default="multi_robot_datasets.yaml",
        help="包含数据集列表的YAML配置文件路径",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="并发进程数 (默认: 16)",
    )
    parser.add_argument(
        "--calc-token-len",
        action="store_true",
        help="是否开启最大指令Token长度计算",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="/workspace/gr00t/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2",
        help="本地分词器/Processor路径",
    )

    args = parser.parse_args()

    if "ConfigBasePath" not in os.environ:
        print("⚠️  Warning: ConfigBasePath 环境变量未设置。统计文件将直接保存到数据集目录下的 meta/ 中。")
    else:
        print(f"ℹ️  ConfigBasePath: {os.environ['ConfigBasePath']}")

    config_path = args.dataset_config
    if not os.path.exists(config_path):
        potential_path = os.path.join(os.path.dirname(__file__), args.dataset_config)
        if os.path.exists(potential_path):
            config_path = potential_path

    if not os.path.exists(config_path):
        print(f"❌ 无法找到配置文件: {config_path}")
        sys.exit(1)

    print(f"📂 读取配置文件: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)

    datasets_list = dataset_cfg.get("datasets", [])
    if not datasets_list:
        print("⚠️ 配置文件中没有找到 'datasets' 列表或列表为空。")
        sys.exit(0)

    # --- 1. 收集所有任务 ---
    all_tasks = []
    for group_idx, item in enumerate(datasets_list):
        tag = item.get("embodiment_tag")
        paths = item.get("dataset_paths", [])

        if not tag:
            print(f"⚠️ 第 {group_idx + 1} 组缺少 embodiment_tag，跳过。")
            continue

        for d_path in paths:
            all_tasks.append((d_path, tag))

    if not all_tasks:
        print("⚠️ 没有可执行任务。")
        sys.exit(0)

    max_cpu = os.cpu_count() or 1
    worker_count = max(1, min(args.num_workers, len(all_tasks), max_cpu))
    print(f"\n⚡ 准备处理 {len(all_tasks)} 个数据集，使用 {worker_count} 个进程并发...")

    # --- 2. 并行执行 ---
    results = []
    if worker_count > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_task = {
                executor.submit(
                    process_single_dataset,
                    path,
                    tag,
                    args.calc_token_len,
                    args.tokenizer_path,
                ): (path, tag)
                for path, tag in all_tasks
            }
            for future in concurrent.futures.as_completed(future_to_task):
                path, tag = future_to_task[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    results.append(
                        {
                            "name": Path(path).name,
                            "path": str(path),
                            "tag": str(tag),
                            "steps": 0,
                            "raw_max_tokens": 0,
                            "chat_max_tokens": 0,
                            "raw_max_text": "",
                            "chat_max_text": "",
                            "ok": False,
                            "error": f"Task exception: {exc}",
                        }
                    )
    else:
        for path, tag in all_tasks:
            results.append(process_single_dataset(path, tag, args.calc_token_len, args.tokenizer_path))

        # --- 3. 汇总输出 ---
    # --- 3. 汇总输出 ---
    total_steps_all = 0
    global_raw_max = 0
    global_chat_max = 0
    ok_cnt, fail_cnt = 0, 0
    failed_items = []
    
    # 新增：按机型统计总帧数
    embodiment_frame_counts = {}
    
    for r in sorted(results, key=lambda x: x["name"]):
        if r["ok"]:
            ok_cnt += 1
            steps = int(r["steps"])
            total_steps_all += steps
    
            # 新增：累计每种机型帧数
            embodiment_frame_counts[r["tag"]] = embodiment_frame_counts.get(r["tag"], 0) + steps
    
            global_raw_max = max(global_raw_max, int(r.get("raw_max_tokens", 0)))
            global_chat_max = max(global_chat_max, int(r.get("chat_max_tokens", 0)))
    
            token_display = ""
            if args.calc_token_len:
                token_display = (
                    f" raw_max_tokens={r.get('raw_max_tokens', 0)}"
                    f" chat_max_tokens={r.get('chat_max_tokens', 0)}"
                    f" max_task=\"{_shorten_text(r.get('raw_max_text', ''), 140)}\""
                )
            print(f"✅ {r['name']:<30} tag={r['tag']:<16} steps={r['steps']:<10}{token_display}")
        else:
            fail_cnt += 1
            failed_items.append(r)
            print(f"❌ {r['name']:<30} path={r.get('path', '')} tag={r.get('tag', '')} error={r['error']}")
    
    print(f"\n🎉 全部处理完毕! success={ok_cnt}, failed={fail_cnt}")
    
    if failed_items:
        print("\n==================== 失败数据集路径汇总 ====================")
        for i, r in enumerate(failed_items, 1):
            err = str(r.get("error", "")).replace("\n", " | ")
            if len(err) > 500:
                err = err[:500] + "..."
            print(f"[{i}] name={r.get('name', '')}")
            print(f"    tag={r.get('tag', '')}")
            print(f"    path={r.get('path', '')}")
            print(f"    error={err}")
        print("============================================================")
    
    print(f"📌 所有成功数据集总 steps（数据维度）: {total_steps_all}")
    
    # 新增：打印各机型帧数占比
    print("\n📊 各机型帧数占比：")
    for embodiment, frame_count in sorted(
        embodiment_frame_counts.items(),
        key=lambda x: x[1],
        reverse=True,
    ):
        ratio = frame_count / total_steps_all * 100 if total_steps_all > 0 else 0
        print(
            f"{embodiment:<20} "
            f"frames={frame_count:<12,} "
            f"ratio={ratio:.2f}%"
        )
    
    if args.calc_token_len:
        print(f"🔥 全局最大任务描述 Token 长度（raw）: {global_raw_max}")
        print(f"🔥 全局最大任务描述 Token 长度（chat template后）: {global_chat_max}")

if __name__ == "__main__":
    main()