#!/usr/bin/env python3
"""
基于 YAML 配置文件的 LeRobot 数据集视频帧数一致性检查脚本。
读取 metadata (episodes.jsonl) 中记录的 length 和对应 mp4 文件的实际真实帧数进行对比，找出异常的数据。

使用方法:
    python check_video_lengths.py --dataset-config multi_robot_datasets.yaml --num-workers 8
"""

import argparse
import sys
import os
import yaml
import json
import concurrent.futures
from pathlib import Path
import warnings
from tqdm import tqdm

# 忽略潜在的解码警告
warnings.filterwarnings('ignore')

def get_video_frame_count(video_path: str) -> int:
    """获取视频的实际总帧数 using torchcodec"""
    try:
        import torchcodec
        decoder = torchcodec.decoders._video_decoder.VideoDecoder(video_path)
        return len(decoder)
    except Exception as e:
        return -1

def check_single_dataset(dataset_path_str: str, tag: str):
    """
    单个数据集检查流程：
    1. 解析 meta/info.json 获取 chunk 逻辑和 video 列
    2. 解析 meta/episodes.jsonl 
    3. 针对每个 episode 的每路相机视频，校验实际帧数 >= meta 中要求的 length
    """
    dataset_path = Path(dataset_path_str)
    result = {
        "name": dataset_path.name,
        "path": str(dataset_path),
        "tag": tag,
        "ok": True,
        "checked_videos": 0,
        "errors": [],  # 收集所有由于索引越界、文件丢失等原因的错误信息
        "system_error": None
    }

    if not dataset_path.exists():
        result["ok"] = False
        result["system_error"] = f"数据集路径不存在: {dataset_path}"
        return result

    meta_dir = dataset_path / "meta"
    info_path = meta_dir / "info.json"
    episodes_path = meta_dir / "episodes.jsonl"

    if not info_path.exists() or not episodes_path.exists():
        result["ok"] = False
        result["system_error"] = f"缺少 {info_path.name} 或 {episodes_path.name}"
        return result

    try:
        with open(info_path, "r", encoding="utf-8") as f:
            info_meta = json.load(f)
            
        episodes_meta = []
        with open(episodes_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    episodes_meta.append(json.loads(line.strip()))
    except Exception as e:
        result["ok"] = False
        result["system_error"] = f"JSON解析失败: {e}"
        return result

    video_path_pattern = info_meta.get("video_path")
    if not video_path_pattern:
        result["system_error"] = "此数据集不包含 video_path，跳过视频检查"
        return result

    chunk_size = info_meta.get("chunks_size", 1000)
    features = info_meta.get("features", {})
    
    # 抽取数据集中所有记录为 dtype="video" 的键 (例如 observation.images.cam_high)
    video_keys = [k for k, v in features.items() if v.get("dtype") == "video"]
    if not video_keys:
        result["system_error"] = "info.json 中没有找到 dtype='video' 的特征"
        return result

    # 遍历每个 episode 开始对账
    for ep in episodes_meta:
        ep_index = ep["episode_index"]
        nominal_length = int(ep.get("length", ep.get("num_frames", 0)))
        chunk_idx = ep_index // chunk_size

        for v_key in video_keys:
            video_filename = video_path_pattern.format(
                episode_chunk=chunk_idx, video_key=v_key, episode_index=ep_index
            )
            v_path = dataset_path / video_filename
            
            if not v_path.exists():
                result["ok"] = False
                result["errors"].append(f"Episode {ep_index}: 视频文件丢失 -> {video_filename}")
                continue

            actual_frames = get_video_frame_count(str(v_path))
            result["checked_videos"] += 1
            
            if actual_frames == -1:
                result["ok"] = False
                result["errors"].append(f"Episode {ep_index}: 视频无法打开/解析 -> {video_filename}")
            elif actual_frames < nominal_length:
                # 如果实际帧数小于 meta 的长度，读取最后几帧时必定越界！
                result["ok"] = False
                result["errors"].append(
                    f"Episode {ep_index}: 索引越界风险在 {v_key}! "
                    f"Meta 要求长度: {nominal_length}, 但视频实际仅有: {actual_frames} 帧。视频路径: {video_filename}"
                )

    return result

def main():
    parser = argparse.ArgumentParser(description="批量检查数据集视频帧数与meta索引长度一致性")
    parser.add_argument("--dataset-config", type=str, default="multi_robot_datasets.yaml", help="包含数据集列表的YAML配置文件路径")
    parser.add_argument("--num-workers", type=int, default=16, help="并发进程数 (默认: 16)")

    args = parser.parse_args()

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

    # 抽取待检查的数据集任务
    all_tasks = []
    for group_idx, item in enumerate(datasets_list):
        tag = item.get("embodiment_tag", "UNKNOWN")
        for d_path in item.get("dataset_paths", []):
            all_tasks.append((d_path, tag))

    if not all_tasks:
        print("⚠️ 没有可执行任务。")
        sys.exit(0)

    max_cpu = os.cpu_count() or 1
    worker_count = max(1, min(args.num_workers, len(all_tasks), max_cpu))
    print(f"\n⚡ 准备检查 {len(all_tasks)} 个数据集的视频合法性，使用 {worker_count} 个进程并发...")

    results = []
    if worker_count > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_task = {
                executor.submit(check_single_dataset, path, tag): (path, tag)
                for path, tag in all_tasks
            }
            for future in tqdm(concurrent.futures.as_completed(future_to_task), total=len(future_to_task), desc="正在检查"):
                path, tag = future_to_task[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    results.append({
                        "name": Path(path).name,
                        "path": path,
                        "tag": tag,
                        "ok": False,
                        "system_error": f"进程崩溃: {exc}",
                        "errors": [],
                        "checked_videos": 0
                    })
    else:
        for path, tag in all_tasks:
            results.append(check_single_dataset(path, tag))

    # --- 结果打印汇总 ---
    ok_cnt, fail_cnt = 0, 0
    total_videos_checked = 0

    error_logs_for_summary = []

    for r in sorted(results, key=lambda x: x["name"]):
        total_videos_checked += r.get("checked_videos", 0)
        if r["ok"]:
            ok_cnt += 1
            print(f"✅ {r['name']:<30} tag={r['tag']:<16} [视频全部匹配, 检查数:{r['checked_videos']}]")
        else:
            fail_cnt += 1
            print(f"❌ {r['name']:<30} tag={r['tag']:<16} [检测到异常!]")
            
            if r.get("system_error"):
                err_str = f"  -> 系统错误: {r['system_error']}"
                print(err_str)
                error_logs_for_summary.append((r['path'], err_str))
                
            for err in r.get("errors", []):
                err_str = f"  -> {err}"
                print(err_str)
                error_logs_for_summary.append((r['path'], err_str))

    print(f"\n🎉 视频合法性检查完毕! 成功符合要求的数据集={ok_cnt}, 存在异常的数据集={fail_cnt}")
    print(f"📌 总共检查了 {total_videos_checked} 个视频文件。")

    if error_logs_for_summary:
        print("\n📋 【错误汇总明细】(可用于修剪脏数据):")
        for path, err in error_logs_for_summary:
            print(f"{path} | {err}")

if __name__ == "__main__":
    main()
