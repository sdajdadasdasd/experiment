"""
prepare_flame_flow_data.py
将 2DGS+FLAME 输出（密集光流 .flo + 深度 .npz + 渲染图）转换为 AllTracker 训练格式。

数据源格式:
  flame_xxx/train/ours_600000/
    gt/               # 真实图 00000.png, 00001.png, ...
    renders/          # 渲染图（2DGS 渲染）
    flow_normal/      # 光流文件 00000.flo, 00001.flo, ... (帧t→帧t+1)
    flow_normalV/     # 光流可视化 PNG（不用于训练）
    depth/            # 深度图 00000.npz, 00001.npz, ...
    depth_V/          # 深度可视化 PNG（不用于训练）

AllTracker 训练格式:
  output/
    sample_name/
      frames/
        000000.jpg
        000001.jpg
        ...
      annot.npy     # point_xys (S,N,2), point_visibs (S,N), point_xys_valid (S,N)

核心逻辑:
  1. 在第0帧上均匀采样 N 个点（或网格采样）
  2. 通过链式叠加 pairwise flow 得到每个点在后续帧的位置
  3. 用深度图检测遮挡，标记可见性
  4. 切分成固定长度的片段，输出 AllTracker 格式

用法:
  python prepare_flame_flow_data.py \
      --input_dir /media/2d-gaussian-splatting/output/flame_038_optC3/train/ours_600000 \
      --output_dir /media/flame_flow_data \
      --seq_len 64 \
      --stride 32 \
      --num_points 2048
"""

import os
import cv2
import struct
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm


def read_flo(flo_path):
    """
    读取 Middlebury .flo 光流文件。
    返回 (H, W, 2) float32 数组，通道为 (dx, dy)。
    """
    with open(flo_path, 'rb') as f:
        magic = struct.unpack('f', f.read(4))[0]
        if magic != 202021.25:
            raise ValueError(f'Invalid .flo file: {flo_path} (magic={magic})')
        w = struct.unpack('i', f.read(4))[0]
        h = struct.unpack('i', f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.float32)
        flow = data.reshape((h, w, 2))
    return flow


def read_depth(npz_path):
    """
    读取深度图 .npz 文件。
    尝试常见的 key: 'depth', 'arr_0' 等。
    返回 (H, W) float32 数组。
    """
    data = np.load(npz_path)
    # 尝试常见的 key
    for key in ['depth', 'arr_0', 'data']:
        if key in data:
            return data[key].astype(np.float32)
    # 如果只有一个 key，直接用
    keys = list(data.keys())
    if len(keys) == 1:
        return data[keys[0]].astype(np.float32)
    raise ValueError(f'无法识别 depth npz 的 key: {keys}, 文件: {npz_path}')


def chain_flow_trajectories(flows, start_points, H, W):
    """
    通过链式叠加 pairwise flow 计算长程轨迹。
    
    Args:
        flows: list of (H, W, 2) 光流, flows[t] = 帧t→帧t+1 的位移
        start_points: (N, 2) 第0帧上的采样点坐标 (x, y)
        H, W: 图像尺寸
    
    Returns:
        trajs: (S, N, 2) 每个点在每帧的坐标
        valid: (S, N) 是否在图像边界内
    """
    S = len(flows) + 1  # 帧数 = 光流数 + 1
    N = start_points.shape[0]
    
    trajs = np.zeros((S, N, 2), dtype=np.float32)
    valid = np.ones((S, N), dtype=np.float32)
    
    # 第0帧：初始位置
    trajs[0] = start_points.copy()
    
    for t in range(len(flows)):
        flow = flows[t]  # (H, W, 2)
        prev_xy = trajs[t]  # (N, 2)
        
        # 双线性插值采样光流
        x = prev_xy[:, 0]
        y = prev_xy[:, 1]
        
        # 边界检查
        oob = (x < 0) | (x >= W - 1) | (y < 0) | (y >= H - 1)
        
        # 安全的坐标
        x_safe = np.clip(x, 0, W - 1.001)
        y_safe = np.clip(y, 0, H - 1.001)
        
        # 双线性插值
        x0 = np.floor(x_safe).astype(int)
        y0 = np.floor(y_safe).astype(int)
        x1 = np.minimum(x0 + 1, W - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        
        wx = x_safe - x0
        wy = y_safe - y0
        
        # 采样四个角的光流
        f00 = flow[y0, x0]  # (N, 2)
        f01 = flow[y1, x0]
        f10 = flow[y0, x1]
        f11 = flow[y1, x1]
        
        # 双线性插值
        wx = wx[:, np.newaxis]
        wy = wy[:, np.newaxis]
        flow_at_pts = (
            f00 * (1 - wx) * (1 - wy) +
            f10 * wx * (1 - wy) +
            f01 * (1 - wx) * wy +
            f11 * wx * wy
        )
        
        # 更新位置
        new_xy = prev_xy + flow_at_pts
        trajs[t + 1] = new_xy
        
        # 标记出界的点
        valid[t + 1] = valid[t]  # 继承之前的有效性
        valid[t + 1][oob] = 0
        new_oob = (new_xy[:, 0] < 0) | (new_xy[:, 0] >= W) | (new_xy[:, 1] < 0) | (new_xy[:, 1] >= H)
        valid[t + 1][new_oob] = 0
    
    return trajs, valid


def compute_visibility_from_depth(depths, trajs, valid, depth_threshold=0.05):
    """
    用深度图检测遮挡。
    如果某个点在当前帧的深度与周围像素深度差异过大，说明该点被遮挡。
    
    Args:
        depths: list of (H, W) 深度图
        trajs: (S, N, 2) 轨迹
        valid: (S, N) 边界有效性
        depth_threshold: 深度差异阈值（相对值）
    
    Returns:
        visibs: (S, N) 综合可见性
    """
    S, N, _ = trajs.shape
    visibs = valid.copy()
    
    if depths is None or len(depths) == 0:
        return visibs
    
    # 获取第0帧每个点的参考深度
    H, W = depths[0].shape
    x0 = np.clip(trajs[0, :, 0], 0, W - 1).astype(int)
    y0 = np.clip(trajs[0, :, 1], 0, H - 1).astype(int)
    ref_depths = depths[0][y0, x0]  # (N,)
    
    for t in range(S):
        if t >= len(depths):
            break
        depth = depths[t]
        
        x = np.clip(trajs[t, :, 0], 0, W - 1).astype(int)
        y = np.clip(trajs[t, :, 1], 0, H - 1).astype(int)
        curr_depths = depth[y, x]  # (N,)
        
        # 背景像素（深度为0或非常大）标记为不可见
        bg_mask = (curr_depths <= 0) | (curr_depths > 1e5)
        visibs[t][bg_mask] = 0
        
        # 深度变化过大的点可能被遮挡
        if ref_depths is not None:
            valid_ref = ref_depths > 0
            depth_ratio = np.ones(N, dtype=np.float32)
            depth_ratio[valid_ref] = np.abs(curr_depths[valid_ref] - ref_depths[valid_ref]) / (ref_depths[valid_ref] + 1e-8)
            visibs[t][depth_ratio > depth_threshold] = 0
    
    return visibs


def sample_points_grid(H, W, num_points, margin=5):
    """
    在图像上均匀网格采样点。
    
    Args:
        H, W: 图像尺寸
        num_points: 期望的采样点数
        margin: 边缘留白
    
    Returns:
        points: (N, 2) 采样点坐标 (x, y)
    """
    # 计算网格间距
    area = (H - 2 * margin) * (W - 2 * margin)
    spacing = np.sqrt(area / num_points)
    
    xs = np.arange(margin, W - margin, spacing)
    ys = np.arange(margin, H - margin, spacing)
    
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    
    return points


def sample_points_on_foreground(depth, num_points, margin=5):
    """
    只在前景区域（有深度的区域）采样点，避免追踪背景。
    
    Args:
        depth: (H, W) 深度图
        num_points: 期望的采样点数
        margin: 边缘留白
    
    Returns:
        points: (N, 2) 采样点坐标 (x, y)
    """
    H, W = depth.shape
    
    # 前景 mask（有效深度区域）
    fg_mask = (depth > 0) & (depth < 1e5)
    
    # 加上边缘留白
    fg_mask[:margin, :] = False
    fg_mask[-margin:, :] = False
    fg_mask[:, :margin] = False
    fg_mask[:, -margin:] = False
    
    fg_coords = np.argwhere(fg_mask)  # (M, 2), 格式 (y, x)
    
    if len(fg_coords) == 0:
        # 没有前景，回退到全图采样
        return sample_points_grid(H, W, num_points, margin)
    
    if len(fg_coords) <= num_points:
        # 前景点不够，全部使用
        points = fg_coords[:, ::-1].astype(np.float32)  # (y,x) -> (x,y)
        return points
    
    # 随机采样
    indices = np.random.choice(len(fg_coords), num_points, replace=False)
    points = fg_coords[indices, ::-1].astype(np.float32)  # (y,x) -> (x,y)
    
    return points


def process_sequence(input_dir, output_dir, seq_len, stride, num_points, 
                     foreground_only=True, depth_threshold=0.05, image_source='gt'):
    """
    处理一个 2DGS+FLAME 输出序列。
    
    Returns:
        生成的样本数量
    """
    input_dir = Path(input_dir)
    images_dir = input_dir / image_source  # 'gt' 或 'renders'
    flow_dir = input_dir / 'flow_normal'
    depth_dir = input_dir / 'depth'
    
    # 检查目录
    if not images_dir.exists():
        print(f'[错误] 未找到图片目录: {images_dir}')
        return 0
    if not flow_dir.exists():
        print(f'[错误] 未找到光流目录: {flow_dir}')
        return 0
    
    has_depth = depth_dir.exists()
    
    # 发现所有帧
    img_files = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
    flo_files = sorted([f for f in flow_dir.iterdir() if f.suffix == '.flo'])
    
    total_frames = len(img_files)
    total_flows = len(flo_files)
    
    print(f'  渲染图: {total_frames} 帧')
    print(f'  光流: {total_flows} 帧')
    if has_depth:
        depth_files = sorted([f for f in depth_dir.iterdir() if f.suffix == '.npz'])
        print(f'  深度图: {len(depth_files)} 帧')
    
    if total_frames < seq_len:
        print(f'  [跳过] 帧数 {total_frames} < seq_len {seq_len}')
        return 0
    
    # 读取第0帧获取尺寸
    first_img = cv2.imread(str(img_files[0]))
    H, W = first_img.shape[:2]
    print(f'  分辨率: {W}x{H}')
    del first_img
    
    # 预读取所有光流（每个 .flo 很小，内存OK）
    print('  加载光流...')
    all_flows = []
    for flo_f in tqdm(flo_files, desc='  读取 .flo', leave=False):
        all_flows.append(read_flo(str(flo_f)))
    
    # 预读取深度图（可选）
    all_depths = []
    if has_depth:
        print('  加载深度图...')
        for dep_f in tqdm(depth_files[:total_frames], desc='  读取 depth', leave=False):
            try:
                all_depths.append(read_depth(str(dep_f)))
            except Exception as e:
                print(f'  [警告] 无法读取深度图 {dep_f}: {e}')
                all_depths.append(None)
    
    # 切分片段
    output_dir = Path(output_dir)
    seq_name = input_dir.parent.parent.parent.name  # e.g., "flame_038_optC3"
    sample_count = 0
    
    for start_idx in tqdm(range(0, total_frames - seq_len + 1, stride), desc='  生成片段'):
        end_idx = start_idx + seq_len
        
        # 需要 seq_len-1 个光流
        if start_idx + seq_len - 1 > total_flows:
            break
        
        # 断点续跑
        sample_name = f'{seq_name}_f{start_idx:05d}'
        sample_dir = output_dir / sample_name
        if (sample_dir / 'annot.npy').exists():
            sample_count += 1
            continue
        
        frames_out_dir = sample_dir / 'frames'
        frames_out_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取该片段的光流
        segment_flows = all_flows[start_idx:start_idx + seq_len - 1]
        
        # 获取该片段的深度图
        segment_depths = []
        if has_depth:
            for t in range(start_idx, end_idx):
                if t < len(all_depths) and all_depths[t] is not None:
                    segment_depths.append(all_depths[t])
                else:
                    segment_depths.append(None)
        
        # 在第0帧上采样追踪点
        if foreground_only and has_depth and segment_depths[0] is not None:
            start_points = sample_points_on_foreground(segment_depths[0], num_points)
        else:
            start_points = sample_points_grid(H, W, num_points)
        
        # 链式追踪
        trajs, valid = chain_flow_trajectories(segment_flows, start_points, H, W)
        
        # 深度遮挡检测
        if has_depth and len(segment_depths) > 0:
            non_none_depths = [d for d in segment_depths if d is not None]
            if len(non_none_depths) > 0:
                visibs = compute_visibility_from_depth(
                    segment_depths, trajs, valid, depth_threshold
                )
            else:
                visibs = valid
        else:
            visibs = valid
        
        # 保存帧图片
        for i, t in enumerate(range(start_idx, end_idx)):
            if t < len(img_files):
                img = cv2.imread(str(img_files[t]))
                cv2.imwrite(str(frames_out_dir / f'{i:06d}.jpg'), img)
                del img
        
        # 保存标注
        annot = {
            'point_xys': trajs.astype(np.float32),           # (S, N, 2)
            'point_visibs': visibs.astype(np.float32),        # (S, N)
            'point_xys_valid': valid.astype(np.float32),      # (S, N)
        }
        np.save(str(sample_dir / 'annot.npy'), annot)
        sample_count += 1
    
    return sample_count


def main():
    parser = argparse.ArgumentParser(description='将 2DGS+FLAME 光流数据转换为 AllTracker 训练格式')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='2DGS 输出目录 (包含 renders/, flow_normal/, depth/ 子目录)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录，AllTracker 格式')
    parser.add_argument('--seq_len', type=int, default=64,
                        help='每个训练片段的帧数（默认 64）')
    parser.add_argument('--stride', type=int, default=32,
                        help='滑动窗口步长（默认 32）')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='每帧采样的追踪点数（默认 2048）')
    parser.add_argument('--foreground_only', action='store_true', default=True,
                        help='只在前景（人脸）区域采样')
    parser.add_argument('--no_foreground', dest='foreground_only', action='store_false',
                        help='在全图采样')
    parser.add_argument('--depth_threshold', type=float, default=0.05,
                        help='深度变化阈值，用于遮挡检测（默认 0.05）')
    parser.add_argument('--image_source', type=str, default='gt', choices=['gt', 'renders'],
                        help='用真实图(gt)还是渲染图(renders)作为训练帧（默认 gt）')
    args = parser.parse_args()
    
    print('='*60)
    print('2DGS+FLAME 光流数据 → AllTracker 格式')
    print('='*60)
    print(f'输入: {args.input_dir}')
    print(f'输出: {args.output_dir}')
    print(f'序列长度: {args.seq_len}, 步长: {args.stride}')
    print(f'每帧追踪点: {args.num_points}')
    print(f'仅前景采样: {args.foreground_only}')
    print()
    
    total = process_sequence(
        args.input_dir, args.output_dir,
        args.seq_len, args.stride, args.num_points,
        args.foreground_only, args.depth_threshold,
        args.image_source,
    )
    
    print(f'\n完成! 共生成 {total} 个训练样本')
    print(f'保存在: {args.output_dir}')
    print(f'\n下一步:')
    print(f'  python train_finetune_face.py --data_dir {args.output_dir} --mixed_precision --lr 1e-5 --max_steps 30000 --crop_size 256 256 --exp flame_v1')


if __name__ == '__main__':
    main()
