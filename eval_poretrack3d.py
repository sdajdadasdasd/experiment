"""
eval_poretrack3d.py
用 PoreTrack3D 的 GT 轨迹量化评估 AllTracker（原始 vs 微调）。

工作流程:
  1. 加载 PoreTrack3D GT 的 completed_traj_2D.json（150帧 2D轨迹）
  2. 从 NeRSemble 读取对应视角的视频帧
  3. 跑 AllTracker，在第0帧查询 GT 初始点 → 得到预测轨迹
  4. 计算 AEE / PCK / Survival Rate
  5. 对比原始模型 vs 微调模型

用法:
  # 评估微调模型
  python eval_poretrack3d.py \
      --gt_root /media/PoreTrack3D_dataset \
      --nersemble_root /media/data \
      --ckpt /media/alltracker/checkpoints/2Ai4_1e-5m_mixed_v1_1213/model-000030000.pth \
      --output_csv results_finetuned.csv

  # 评估原始模型
  python eval_poretrack3d.py \
      --gt_root /media/PoreTrack3D_dataset \
      --nersemble_root /media/data \
      --output_csv results_original.csv

  # 对比两个结果
  python eval_poretrack3d.py --compare results_original.csv results_finetuned.csv
"""

import os
import sys
import json
import csv
import cv2
import torch
import numpy as np
import argparse
from pathlib import Path
from glob import glob

# ========== 配置 ==========

# PoreTrack3D subject -> NeRSemble 文件夹名 + 正脸 cam_id 的映射
# cam_id 是 PoreTrack3D 生成 GT 时用的正脸视角
SUBJECT_MAP = {
    '031': {'dir': '031_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '033': {'dir': '033_EMO-3_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '038': {'dir': '038_EMO-4_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '056': {'dir': '056_EMO-1_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '063': {'dir': '063_EMO-3_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '124': {'dir': '124_EMO-4_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 9},
    '196': {'dir': '196_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
    '264': {'dir': '264_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150', 'cam': 11},
}


def parse_subjects(subjects_arg):
    if not subjects_arg:
        return sorted(SUBJECT_MAP.keys())
    return sorted([s.strip() for s in subjects_arg.split(',') if s.strip()])


def load_model_state_dict(model, ckpt_path, init_from_v1=False):
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    if init_from_v1 and hasattr(model, 'load_v1_compatible_state_dict'):
        model.load_v1_compatible_state_dict(state_dict, verbose=True)
    else:
        model.load_state_dict(state_dict, strict=True)


def load_gt_trajectory(gt_dir):
    """
    加载 PoreTrack3D 的 GT 2D 轨迹。
    优先使用 manualreview/completed_traj_2D.json（完整150帧人工审核）。
    回退到 all_trajectory2D.json（多条不同长度轨迹，选最长的）。
    
    Returns:
        traj: (T, 2) numpy 数组, 每帧的 [x, y] 像素坐标
        start_frame: int, 轨迹起始帧（通常为0）
    """
    gt_dir = Path(gt_dir)
    
    # 优先：manualreview 的完整轨迹
    completed = gt_dir / 'manualreview' / 'completed_traj_2D.json'
    if completed.exists():
        with open(completed) as f:
            data = json.load(f)
        traj = np.array(data, dtype=np.float32)  # (150, 2)
        return traj, 0
    
    # 回退：all_trajectory2D.json，选最长的轨迹
    all_traj_f = gt_dir / 'all_trajectory2D.json'
    if all_traj_f.exists():
        with open(all_traj_f) as f:
            data = json.load(f)
        # data 是 dict，key 是 trajectory ID
        best_key = max(data.keys(), key=lambda k: data[k]['length'])
        best = data[best_key]
        traj = np.array(best['keypoints'], dtype=np.float32)
        return traj, best['start_frame']
    
    return None, None


def load_nersemble_video(nersemble_dir, cam_id, num_frames=150):
    """
    从 NeRSemble 目录加载指定视角的视频帧。
    
    Args:
        nersemble_dir: NeRSemble subject 目录
        cam_id: 相机 ID (0-15)
        num_frames: 帧数
    
    Returns:
        frames: list of (H, W, 3) RGB numpy 数组
    """
    images_dir = Path(nersemble_dir) / 'images'
    frames = []
    
    for i in range(num_frames):
        fname = f'{i:05d}_{cam_id:02d}.png'
        fpath = images_dir / fname
        if not fpath.exists():
            print(f'  [警告] 帧不存在: {fpath}')
            break
        img = cv2.imread(str(fpath))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img)
    
    return frames


def run_alltracker(model, frames, query_points, image_size=768):
    """
    用 AllTracker 追踪查询点。
    
    Args:
        model: AllTracker 模型
        frames: list of (H, W, 3) RGB numpy 数组
        query_points: (N, 2) 第0帧上的查询点坐标（原始分辨率）
        image_size: 最大图像尺寸
    
    Returns:
        pred_trajs: (T, N, 2) 预测轨迹（原始分辨率坐标）
    """
    H_orig, W_orig = frames[0].shape[:2]
    
    # 缩放
    scale = min(image_size / H_orig, image_size / W_orig)
    H = int(H_orig * scale)
    W = int(W_orig * scale)
    H = H // 8 * 8
    W = W // 8 * 8
    
    scale_x = W / W_orig
    scale_y = H / H_orig
    
    # 缩放查询点
    query_scaled = query_points.copy()
    query_scaled[:, 0] *= scale_x
    query_scaled[:, 1] *= scale_y
    
    # 准备输入
    rgbs = [cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) for f in frames]
    rgbs = [torch.from_numpy(r).permute(2, 0, 1) for r in rgbs]
    rgbs = torch.stack(rgbs, dim=0).unsqueeze(0).float()  # 1, T, 3, H, W
    
    T = rgbs.shape[1]
    
    # 前向
    with torch.no_grad():
        traj_maps_e, visconf_maps_e = model.forward_sliding(
            rgbs.cuda(), iters=4, sw=None, is_training=False
        )
    
    # traj_maps_e: (1, T, 2, H, W)
    # 在查询点位置采样
    N = query_scaled.shape[0]
    pred_trajs = np.zeros((T, N, 2), dtype=np.float32)
    
    traj_maps = traj_maps_e[0].cpu().numpy()  # (T, 2, H, W)
    
    for n in range(N):
        x0 = int(np.clip(query_scaled[n, 0], 0, W - 1))
        y0 = int(np.clip(query_scaled[n, 1], 0, H - 1))
        
        for t in range(T):
            pred_x = traj_maps[t, 0, y0, x0]
            pred_y = traj_maps[t, 1, y0, x0]
            # 还原到原始分辨率
            pred_trajs[t, n, 0] = pred_x / scale_x
            pred_trajs[t, n, 1] = pred_y / scale_y
    
    return pred_trajs


def compute_metrics(pred_traj, gt_traj, thresholds=[5, 10, 20]):
    """
    计算追踪评估指标。
    
    Args:
        pred_traj: (T, 2) 预测轨迹
        gt_traj: (T, 2) GT 轨迹
        thresholds: PCK 阈值列表（像素）
    
    Returns:
        dict: AEE, PCK@k, survival_rate 等
    """
    T = min(len(pred_traj), len(gt_traj))
    pred = pred_traj[:T]
    gt = gt_traj[:T]
    
    # AEE (Average Endpoint Error)
    errors = np.sqrt(np.sum((pred - gt) ** 2, axis=1))  # (T,)
    aee = np.mean(errors)
    median_ee = np.median(errors)
    
    # PCK (Percentage of Correct Keypoints)
    pck = {}
    for thr in thresholds:
        pck[f'PCK@{thr}'] = np.mean(errors < thr) * 100
    
    # Survival Rate: 连续追踪误差 < 阈值的帧数占比
    survival_10 = 0
    for t in range(T):
        if errors[t] < 10:
            survival_10 += 1
        else:
            break
    survival_rate = survival_10 / T * 100
    
    # 各时间段误差
    results = {
        'AEE': aee,
        'Median_EE': median_ee,
        'Survival_10px': survival_rate,
    }
    results.update(pck)
    
    # 分段误差
    if T >= 50:
        results['AEE_0_50'] = np.mean(errors[:50])
        results['AEE_50_100'] = np.mean(errors[50:100]) if T >= 100 else np.nan
        results['AEE_100_150'] = np.mean(errors[100:150]) if T >= 150 else np.nan
    
    return results


def evaluate_all(args):
    """主评估流程"""
    gt_root = Path(args.gt_root)
    nersemble_root = Path(args.nersemble_root)
    
    # 加载模型
    sys.path.insert(0, '.')
    if args.model_version == 'v2':
        from nets.alltracker_v2 import NetV2
        model = NetV2(16, use_global_init=args.use_global_init, dino_ckpt_path=args.dino_ckpt_path)
    else:
        from nets.alltracker import Net
        model = Net(16, use_global_init=args.use_global_init)

    if args.ckpt:
        load_model_state_dict(model, args.ckpt, init_from_v1=args.init_from_v1)
        model_name = Path(args.ckpt).stem
        print(f'加载微调权重: {args.ckpt}')
    else:
        url = "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth"
        state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')['model']
        if hasattr(model, 'load_v1_compatible_state_dict'):
            model.load_v1_compatible_state_dict(state_dict, verbose=True)
        else:
            model.load_state_dict(state_dict, strict=True)
        model_name = 'original'
        print('加载原始权重')
    if args.model_version == 'v2':
        model_name += '_v2'
    if args.use_global_init:
        model_name += '_ginit'
    
    model.cuda()
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    
    # 收集所有评估结果
    all_results = []
    
    for subject_id in parse_subjects(args.subjects):
        if subject_id not in SUBJECT_MAP:
            print(f'[跳过] 未知 subject: {subject_id}')
            continue
        subject_gt = gt_root / subject_id
        if not subject_gt.exists():
            continue
        
        config = SUBJECT_MAP[subject_id]
        nersemble_dir = nersemble_root / config['dir']
        cam_id = config['cam']
        
        if not nersemble_dir.exists():
            print(f'[跳过] {subject_id}: NeRSemble 目录不存在 {nersemble_dir}')
            continue
        
        # 加载视频帧
        print(f'\n{"="*50}')
        print(f'评估 Subject {subject_id} (cam{cam_id})')
        print(f'{"="*50}')
        
        frames = load_nersemble_video(str(nersemble_dir), cam_id, 150)
        if len(frames) < 10:
            print(f'  [跳过] 帧数不足: {len(frames)}')
            continue
        print(f'  加载 {len(frames)} 帧, 分辨率 {frames[0].shape[1]}x{frames[0].shape[0]}')
        
        # 跑一次 AllTracker（整个视频只需要跑一次）
        print(f'  运行 AllTracker ...')
        
        # 准备输入
        H_orig, W_orig = frames[0].shape[:2]
        image_size = args.image_size
        scale = min(image_size / H_orig, image_size / W_orig)
        H = int(H_orig * scale)
        W = int(W_orig * scale)
        H = H // 8 * 8
        W = W // 8 * 8
        scale_x = W / W_orig
        scale_y = H / H_orig
        
        rgbs = [cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) for f in frames]
        rgbs_t = [torch.from_numpy(r).permute(2, 0, 1) for r in rgbs]
        rgbs_t = torch.stack(rgbs_t, dim=0).unsqueeze(0).float()
        
        T = rgbs_t.shape[1]
        
        # 创建坐标网格（和 demo.py 一样）
        grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W))
        grid_xy = torch.stack([grid_x, grid_y], dim=0).float()  # 2, H, W
        grid_xy = grid_xy.reshape(1, 1, 2, H, W)  # 1, 1, 2, H, W
        
        with torch.no_grad():
            flows_e, visconf_maps_e, _, _ = model.forward_sliding(
                rgbs_t.cuda(), iters=4, sw=None, is_training=False
            )
        # flows_e 是光流（位移），需要加上坐标网格得到绝对位置
        traj_maps_e = flows_e + grid_xy  # B, T, 2, H, W
        traj_maps = traj_maps_e[0].cpu().numpy()  # (T, 2, H, W)
        
        # Debug: 验证第0帧坐标一致性
        print(f'  traj_maps shape: {traj_maps.shape}, frame0 range: x=[{traj_maps[0,0].min():.1f}, {traj_maps[0,0].max():.1f}] y=[{traj_maps[0,1].min():.1f}, {traj_maps[0,1].max():.1f}]')
        
        del rgbs_t, flows_e, traj_maps_e, visconf_maps_e
        torch.cuda.empty_cache()
        
        # 评估各个位置
        positions = [d.name for d in subject_gt.iterdir() if d.is_dir() and d.name != 'mesh']
        
        for pos in sorted(positions):
            pos_dir = subject_gt / pos
            gt_traj, start_frame = load_gt_trajectory(str(pos_dir))
            
            if gt_traj is None:
                continue
            
            # GT 坐标从原始高分辨率缩放到 DS4 图像分辨率
            gt_scale = args.gt_scale
            gt_traj_scaled = gt_traj / gt_scale
            
            # 取初始查询点（DS4 分辨率下）
            query_xy = gt_traj_scaled[0]  # (2,) DS4 分辨率
            
            # 缩放到 AllTracker 输入分辨率并在 traj_maps 中采样
            x0 = int(np.clip(query_xy[0] * scale_x, 0, W - 1))
            y0 = int(np.clip(query_xy[1] * scale_y, 0, H - 1))
            
            traj_len = min(len(gt_traj_scaled), T - start_frame)
            pred_traj = np.zeros((traj_len, 2), dtype=np.float32)
            
            for t in range(traj_len):
                frame_idx = start_frame + t
                if frame_idx >= T:
                    break
                # AllTracker 输出是 AllTracker 输入分辨率下的坐标
                # 还原到 DS4 图像分辨率
                pred_traj[t, 0] = traj_maps[frame_idx, 0, y0, x0] / scale_x
                pred_traj[t, 1] = traj_maps[frame_idx, 1, y0, x0] / scale_y
            
            gt_eval = gt_traj_scaled[:traj_len]
            metrics = compute_metrics(pred_traj, gt_eval)
            
            result = {
                'model': model_name,
                'subject': subject_id,
                'position': pos,
                'frames': traj_len,
                **metrics
            }
            all_results.append(result)
            
            print(f'  {pos:20s}  AEE={metrics["AEE"]:.2f}px  '
                  f'PCK@5={metrics["PCK@5"]:.1f}%  '
                  f'PCK@10={metrics["PCK@10"]:.1f}%  '
                  f'Survival={metrics["Survival_10px"]:.1f}%')
    
    # 保存 CSV
    if all_results and args.output_csv:
        fieldnames = list(all_results[0].keys())
        with open(args.output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f'\n结果保存至: {args.output_csv}')
    
    # 打印汇总
    if all_results:
        print(f'\n{"="*60}')
        print(f'汇总 ({model_name})')
        print(f'{"="*60}')
        aees = [r['AEE'] for r in all_results]
        pck5s = [r['PCK@5'] for r in all_results]
        pck10s = [r['PCK@10'] for r in all_results]
        survivals = [r['Survival_10px'] for r in all_results]
        print(f'  平均 AEE:         {np.mean(aees):.2f}px')
        print(f'  平均 PCK@5:       {np.mean(pck5s):.1f}%')
        print(f'  平均 PCK@10:      {np.mean(pck10s):.1f}%')
        print(f'  平均 Survival@10: {np.mean(survivals):.1f}%')
    
    return all_results


def compare_results(csv_files):
    """对比两个模型的结果"""
    all_data = {}
    for csv_file in csv_files:
        with open(csv_file) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        model_name = rows[0]['model'] if rows else csv_file
        all_data[model_name] = rows
    
    print(f'\n{"="*70}')
    print(f'模型对比')
    print(f'{"="*70}')
    
    metrics = ['AEE', 'PCK@5', 'PCK@10', 'PCK@20', 'Survival_10px']
    
    # 表头
    header = f'{"指标":<20s}'
    for name in all_data:
        header += f'{name:>20s}'
    print(header)
    print('-' * 70)
    
    for metric in metrics:
        line = f'{metric:<20s}'
        for name, rows in all_data.items():
            vals = [float(r[metric]) for r in rows if metric in r and r[metric] != 'nan']
            mean_val = np.mean(vals) if vals else float('nan')
            if 'AEE' in metric:
                line += f'{mean_val:>18.2f}px'
            else:
                line += f'{mean_val:>19.1f}%'
        print(line)
    
    # 逐 subject 对比
    print(f'\n{"="*70}')
    print('逐 Subject AEE 对比')
    print(f'{"="*70}')
    
    subjects = sorted(set(r['subject'] for rows in all_data.values() for r in rows))
    for subject in subjects:
        line = f'Subject {subject}: '
        for name, rows in all_data.items():
            subj_rows = [r for r in rows if r['subject'] == subject]
            if subj_rows:
                aee = np.mean([float(r['AEE']) for r in subj_rows])
                line += f'  {name}={aee:.2f}px'
        print(line)


def main():
    parser = argparse.ArgumentParser(description='PoreTrack3D 量化评估 AllTracker')
    parser.add_argument('--gt_root', type=str, help='PoreTrack3D GT 数据目录')
    parser.add_argument('--nersemble_root', type=str, help='NeRSemble 图像数据目录')
    parser.add_argument('--ckpt', type=str, default='', help='微调权重路径（空=原始权重）')
    parser.add_argument('--output_csv', type=str, default='eval_results.csv', help='输出 CSV')
    parser.add_argument('--image_size', type=int, default=768, help='AllTracker 输入分辨率')
    parser.add_argument('--gt_scale', type=float, default=4.0, help='GT 坐标缩放因子 (DS4=4, DS2=2, 原始=1)')
    parser.add_argument('--subjects', type=str, default='', help='逗号分隔的 subject 列表，空=全部')
    parser.add_argument('--compare', nargs='+', type=str, help='对比多个 CSV 结果文件')
    parser.add_argument('--model_version', type=str, default='v1', choices=['v1', 'v2'], help='选择 AllTracker V1 或 V2')
    parser.add_argument('--init_from_v1', action='store_true', default=False, help='在 V2 中只加载 V1 兼容头部权重')
    parser.add_argument('--dino_ckpt_path', type=str, default='/media/alltracker/pretrained/dinov2_vitb14_reg4_pretrain.pth', help='V2 使用的 DINOv2 权重路径')
    parser.add_argument('--use_global_init', action='store_true', default=False, help='启用 global correlation softmax warm-start (A1)')
    args = parser.parse_args()
    
    if args.compare:
        compare_results(args.compare)
        return
    
    if not args.gt_root or not args.nersemble_root:
        parser.error('需要指定 --gt_root 和 --nersemble_root')
    
    evaluate_all(args)


if __name__ == '__main__':
    main()
