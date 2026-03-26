"""
prepare_face_data.py
将 300VW 数据集转换为 AllTracker 训练格式。

300VW 原始格式:
  clip_id/
    vid.avi          # 视频文件
    annot/
      000001.pts     # 第1帧的68个关键点
      000002.pts     # ...

AllTracker 训练格式:
  clip_id/
    frames/
      000000.jpg     # 从视频中提取的帧
      000001.jpg
      ...
    annot.npy        # 包含 point_xys (S,N,2), point_visibs (S,N), point_xys_valid (S,N)

用法:
  python prepare_face_data.py \
      --input_dir /path/to/300VW_Dataset_2015_12_14 \
      --output_dir /path/to/face_data_alltracker \
      --seq_len 64 \
      --stride 16
"""

import os
import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm


def parse_pts_file(pts_path):
    """
    解析 300VW 的 .pts 文件，返回 (68, 2) 的 numpy 数组。
    
    .pts 格式:
      version: 1
      n_points: 68
      {
      x1 y1
      x2 y2
      ...
      }
    """
    points = []
    with open(pts_path, 'r') as f:
        lines = f.readlines()
    
    inside_block = False
    for line in lines:
        line = line.strip()
        if line == '{':
            inside_block = True
            continue
        if line == '}':
            break
        if inside_block:
            parts = line.split()
            if len(parts) == 2:
                x, y = float(parts[0]), float(parts[1])
                points.append([x, y])
    
    return np.array(points, dtype=np.float32)  # (68, 2)


def extract_frames_from_video(video_path):
    """
    顺序读取视频所有帧（最快方式），返回 list of BGR numpy arrays。
    503GB 内存完全够用。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f'  [警告] 无法打开视频: {video_path}')
        return []
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)  # BGR, 不做转换，省时间
    cap.release()
    return frames


def process_clip(clip_dir, output_dir, seq_len, stride):
    """
    处理一个 300VW 视频 clip，切分成多个固定长度的片段。
    顺序读取整个视频到内存（快），然后切片写出。
    
    返回生成的样本数量。
    """
    video_path = clip_dir / 'vid.avi'
    annot_dir = clip_dir / 'annot'
    
    if not video_path.exists():
        print(f'  [跳过] 未找到视频: {video_path}')
        return 0
    if not annot_dir.exists():
        print(f'  [跳过] 未找到标注目录: {annot_dir}')
        return 0
    
    # 获取所有标注文件并排序
    pts_files = sorted(annot_dir.glob('*.pts'))
    if len(pts_files) == 0:
        print(f'  [跳过] 标注为空: {annot_dir}')
        return 0
    
    # 顺序读取整个视频（顺序解码极快，比 seek 快 100x）
    frames = extract_frames_from_video(video_path)
    if len(frames) == 0:
        print(f'  [跳过] 视频为空: {video_path}')
        return 0
    
    total_video_frames = len(frames)
    
    # 解析所有标注
    annot_frame_ids = sorted([int(pf.stem) for pf in pts_files])
    
    valid_frame_indices = []
    all_landmarks = {}
    
    for fid in annot_frame_ids:
        video_idx = fid - 1
        if 0 <= video_idx < total_video_frames:
            pts_path = annot_dir / f'{fid:06d}.pts'
            landmarks = parse_pts_file(pts_path)
            if landmarks.shape[0] == 68:
                valid_frame_indices.append(video_idx)
                all_landmarks[video_idx] = landmarks
    
    if len(valid_frame_indices) < seq_len:
        print(f'  [跳过] clip {clip_dir.name}: 有效帧数 {len(valid_frame_indices)} < seq_len {seq_len}')
        return 0
    
    clip_name = clip_dir.name
    sample_count = 0
    
    for start_idx in range(0, len(valid_frame_indices) - seq_len + 1, stride):
        segment_indices = valid_frame_indices[start_idx:start_idx + seq_len]
        
        if len(segment_indices) < seq_len:
            break
        
        # 断点续跑：跳过已生成的
        sample_name = f'{clip_name}_s{start_idx:05d}'
        sample_dir = Path(output_dir) / sample_name
        if (sample_dir / 'annot.npy').exists():
            sample_count += 1
            continue
        
        frames_dir = sample_dir / 'frames'
        frames_dir.mkdir(parents=True, exist_ok=True)
        
        point_xys = []
        point_visibs = []
        
        for i, vidx in enumerate(segment_indices):
            frame = frames[vidx]
            
            # 直接写 BGR，不转换
            img_path = frames_dir / f'{i:06d}.jpg'
            cv2.imwrite(str(img_path), frame)
            
            lm = all_landmarks[vidx]
            point_xys.append(lm)
            
            H, W = frame.shape[:2]
            vis = np.ones(68, dtype=np.float32)
            vis[(lm[:, 0] < 0) | (lm[:, 0] >= W) | (lm[:, 1] < 0) | (lm[:, 1] >= H)] = 0
            point_visibs.append(vis)
        
        point_xys = np.stack(point_xys, axis=0).astype(np.float32)
        point_visibs = np.stack(point_visibs, axis=0).astype(np.float32)
        point_xys_valid = np.ones_like(point_visibs)
        
        annot = {
            'point_xys': point_xys,
            'point_visibs': point_visibs,
            'point_xys_valid': point_xys_valid,
        }
        np.save(str(sample_dir / 'annot.npy'), annot)
        sample_count += 1
    
    # 释放视频帧内存
    del frames
    
    return sample_count


def main():
    parser = argparse.ArgumentParser(description='将 300VW 数据集转换为 AllTracker 训练格式')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='300VW 数据集根目录，包含 001/, 002/, ... 子目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录，AllTracker 格式')
    parser.add_argument('--seq_len', type=int, default=64,
                        help='每个训练片段的帧数（默认 64）')
    parser.add_argument('--stride', type=int, default=32,
                        help='滑动窗口步长，控制片段之间的重叠（默认 32）')
    parser.add_argument('--max_clips', type=int, default=None,
                        help='最多处理多少个 clip（调试用）')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 自动发现所有 clip 目录（包含 vid.avi 的目录）
    clip_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir() and (d / 'vid.avi').exists()])
    
    if args.max_clips:
        clip_dirs = clip_dirs[:args.max_clips]
    
    print(f'找到 {len(clip_dirs)} 个视频 clip')
    print(f'输出目录: {output_dir}')
    print(f'序列长度: {args.seq_len}, 步长: {args.stride}')
    print()
    
    total_samples = 0
    for clip_dir in tqdm(clip_dirs, desc='处理 clip'):
        n = process_clip(clip_dir, output_dir, args.seq_len, args.stride)
        total_samples += n
    
    print(f'\n完成! 共生成 {total_samples} 个训练样本')
    print(f'保存在: {output_dir}')
    print(f'\n下一步: 将 {output_dir} 上传到服务器，然后运行:')
    print(f'  python train_finetune_face.py --data_dir {output_dir} --mixed_precision --exp face_v1')


if __name__ == '__main__':
    main()
