#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from collections import OrderedDict


def list_subdirs(dir_path):
    if not os.path.isdir(dir_path):
        print(f"[WARN] 目录不存在，跳过: {dir_path}")
        return []

    return sorted([
        name for name in os.listdir(dir_path)
        if os.path.isdir(os.path.join(dir_path, name))
    ])


def main():
    output_yaml = "datasets.yaml"

    robot_configs = OrderedDict({
        "sim_robotwin2_aloha_agilex": {
            "root_dir": "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v3.1-p2_sim_robotwin2/sim_robotwin2_aloha_agilex",
            "embodiment_tag": "sim_robotwin2_aloha_agilex",
            "mix_ratio": 0.1,
        },
        "sim_robotwin2_arx_x5": {
            "root_dir": "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v3.1-p2_sim_robotwin2/sim_robotwin2_arx_x5",
            "embodiment_tag": "sim_robotwin2_arx_x5",
            "mix_ratio": 0.1,
        },
        "sim_robotwin2_franka": {
            "root_dir": "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v3.1-p2_sim_robotwin2/sim_robotwin2_franka",
            "embodiment_tag": "sim_robotwin2_franka",
            "mix_ratio": 0.1,
        },
        "sim_robotwin2_piper": {
            "root_dir": "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v3.1-p2_sim_robotwin2/sim_robotwin2_piper",
            "embodiment_tag": "sim_robotwin2_piper",
            "mix_ratio": 0.1,
        },
        "sim_robotwin2_ur5": {
            "root_dir": "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v3.1-p2_sim_robotwin2/sim_robotwin2_ur5",
            "embodiment_tag": "sim_robotwin2_ur5",
            "mix_ratio": 0.1,
        }       
    })

    lines = []
    lines.append("datasets:")

    for robot_name, config in robot_configs.items():
        subdirs = list_subdirs(config["root_dir"])
        if not subdirs:
            continue

        lines.append("  - dataset_paths:")
        for subdir in subdirs:
            path = os.path.join(config["root_dir"], subdir)
            lines.append(f'      - "{path}"')

        lines.append(f'    embodiment_tag: "{config["embodiment_tag"]}"')
        lines.append(f'    mix_ratio: {config["mix_ratio"]}')
        lines.append("")

    with open(output_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    print(f"[INFO] YAML 已生成: {output_yaml}")


if __name__ == "__main__":
    main()