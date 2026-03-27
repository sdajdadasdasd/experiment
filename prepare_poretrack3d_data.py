
"""
prepare_poretrack3d_data.py
将 PoreTrack3D 数据整理成 AllTracker 微调格式。

支持两种来源:
  1. completed_windows: 用 manualreview/completed_traj_2D.json 的 150 帧长轨迹切窗
  2. all_short2d: 用 all_trajectory2D.json 里的原生短轨迹作为训练样本

输出格式:
  sample_dir/
    frames/
      000000.png / 000001.png ...
    annot.npy

all_short2d 模式默认使用符号链接，不复制原始图像。
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np


SUBJECT_MAP = {
    "031": {"dir": "031_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "033": {"dir": "033_EMO-3_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "038": {"dir": "038_EMO-4_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "056": {"dir": "056_EMO-1_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "063": {"dir": "063_EMO-3_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "124": {"dir": "124_EMO-4_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 9},
    "196": {"dir": "196_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
    "264": {"dir": "264_EMO-2_v16_DS4_whiteBg_staticOffset_maskBelowLine_150", "cam": 11},
}


def parse_subjects(subjects_arg):
    if not subjects_arg:
        return sorted(SUBJECT_MAP.keys())
    return [s.strip() for s in subjects_arg.split(",") if s.strip()]


def keep_position(name, position_mode):
    if position_mode == "all":
        return True
    if position_mode == "pore_only":
        return name.startswith("pore")
    raise ValueError(f"unknown position_mode: {position_mode}")


def load_review_flags(track_dir, expected_len):
    flag_path = track_dir / "manualreview" / "color_flag.npy"
    if not flag_path.exists():
        return np.zeros(expected_len, dtype=np.float32)
    flags = np.load(flag_path).astype(np.float32)
    if flags.shape[0] != expected_len:
        return np.zeros(expected_len, dtype=np.float32)
    return flags


def load_completed_track(track_dir, gt_scale):
    completed_path = track_dir / "manualreview" / "completed_traj_2D.json"
    if not completed_path.exists():
        return None
    with open(completed_path) as f:
        traj = np.asarray(json.load(f), dtype=np.float32)
    if traj.ndim != 2 or traj.shape[1] != 2:
        return None
    return traj / gt_scale


def collect_completed_subject_tracks(subject_gt_dir, position_mode, gt_scale):
    point_xys = []
    point_visibs = []
    point_valids = []
    point_xyzs3d = []
    point_xyzs3d_valid = []
    point_review_flags = []
    point_names = []

    for pos_dir in sorted(subject_gt_dir.iterdir()):
        if not pos_dir.is_dir() or pos_dir.name == "mesh":
            continue
        if not keep_position(pos_dir.name, position_mode):
            continue

        traj = load_completed_track(pos_dir, gt_scale)
        if traj is None or len(traj) < 2:
            continue

        xyz_path = pos_dir / "_xyz.json"
        if xyz_path.exists():
            xyz = np.asarray(json.load(open(xyz_path)), dtype=np.float32)
            if xyz.ndim == 2 and xyz.shape[0] == len(traj) and xyz.shape[1] == 3:
                xyz_valid = np.ones(len(traj), dtype=np.float32)
            else:
                xyz = np.zeros((len(traj), 3), dtype=np.float32)
                xyz_valid = np.zeros(len(traj), dtype=np.float32)
        else:
            xyz = np.zeros((len(traj), 3), dtype=np.float32)
            xyz_valid = np.zeros(len(traj), dtype=np.float32)

        point_xys.append(traj)
        point_visibs.append(np.ones(len(traj), dtype=np.float32))
        point_valids.append(np.ones(len(traj), dtype=np.float32))
        point_xyzs3d.append(xyz)
        point_xyzs3d_valid.append(xyz_valid)
        point_review_flags.append(load_review_flags(pos_dir, len(traj)))
        point_names.append(pos_dir.name)

    if not point_xys:
        return None

    return {
        "point_xys": np.stack(point_xys, axis=1),
        "point_visibs": np.stack(point_visibs, axis=1),
        "point_xys_valid": np.stack(point_valids, axis=1),
        "point_xyzs3d": np.stack(point_xyzs3d, axis=1),
        "point_xyzs3d_valid": np.stack(point_xyzs3d_valid, axis=1),
        "point_review_flags": np.stack(point_review_flags, axis=1),
        "point_names": np.asarray(point_names, dtype=object),
    }


def get_images_dir(subject_id, nersemble_root):
    config = SUBJECT_MAP[subject_id]
    return Path(nersemble_root) / config["dir"] / "images"


def get_frame_path(images_dir, cam_id, frame_idx):
    return images_dir / f"{frame_idx:05d}_{cam_id:02d}.png"


def get_image_hw(images_dir, cam_id):
    first_frame = get_frame_path(images_dir, cam_id, 0)
    frame = cv2.imread(str(first_frame), cv2.IMREAD_COLOR)
    if frame is None:
        return None, None
    h, w = frame.shape[:2]
    return h, w


def compute_3d_quality_stats(points3d):
    points3d = np.asarray(points3d, dtype=np.float32)
    disp = float(np.linalg.norm(points3d[-1] - points3d[0]))
    seg = np.linalg.norm(points3d[1:] - points3d[:-1], axis=1)
    path_len = float(seg.sum()) if len(seg) else 0.0
    if len(points3d) >= 3:
        acc = points3d[2:] - 2 * points3d[1:-1] + points3d[:-2]
        acc_norm = np.linalg.norm(acc, axis=1)
        p95_acc = float(np.percentile(acc_norm, 95))
    else:
        p95_acc = 0.0
    return disp, path_len, p95_acc


def ensure_frame_link_or_copy(src_path, dst_path, copy_frames=False):
    if dst_path.exists() or dst_path.is_symlink():
        return
    if copy_frames:
        frame = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(src_path)
        cv2.imwrite(str(dst_path), frame)
    else:
        os.symlink(src_path, dst_path)


def filter_window_tracks(point_xys, point_visibs, point_valids, point_names, min_tracks, min_valid_frames, only_first_visible):
    visible_valid = point_visibs * point_valids
    track_ok = np.sum(visible_valid, axis=0) >= min_valid_frames
    if only_first_visible:
        track_ok &= visible_valid[0] > 0
    if np.sum(track_ok) < min_tracks:
        return None
    return (
        point_xys[:, track_ok],
        point_visibs[:, track_ok],
        point_valids[:, track_ok],
        point_names[track_ok],
        track_ok,
    )


def save_sample(sample_dir, point_xys, point_visibs, point_valids, meta):
    annot = {
        "point_xys": point_xys.astype(np.float32),
        "point_visibs": point_visibs.astype(np.float32),
        "point_xys_valid": point_valids.astype(np.float32),
    }
    annot.update(meta)
    np.save(str(sample_dir / "annot.npy"), annot)


def process_subject_completed(subject_id, args):
    subject_gt_dir = Path(args.gt_root) / subject_id
    subject_tracks = collect_completed_subject_tracks(subject_gt_dir, args.position_mode, args.gt_scale)
    if subject_tracks is None:
        print(f"[跳过] {subject_id}: 没有可用的 reviewed 轨迹")
        return 0

    config = SUBJECT_MAP[subject_id]
    images_dir = get_images_dir(subject_id, args.nersemble_root)
    if not images_dir.exists():
        print(f"[跳过] {subject_id}: 图像目录不存在 {images_dir}")
        return 0

    total_frames = subject_tracks["point_xys"].shape[0]
    h, w = get_image_hw(images_dir, config["cam"])
    if h is None:
        print(f"[跳过] {subject_id}: 无法读取图像")
        return 0

    point_xys = subject_tracks["point_xys"].copy()
    point_visibs = subject_tracks["point_visibs"].copy()
    point_valids = subject_tracks["point_xys_valid"].copy()
    point_xyzs3d = subject_tracks["point_xyzs3d"].copy()
    point_xyzs3d_valid = subject_tracks["point_xyzs3d_valid"].copy()
    point_review_flags = subject_tracks["point_review_flags"].copy()
    point_names = subject_tracks["point_names"]

    in_bounds = (
        (point_xys[..., 0] >= 0)
        & (point_xys[..., 0] < w)
        & (point_xys[..., 1] >= 0)
        & (point_xys[..., 1] < h)
    ).astype(np.float32)
    point_visibs *= in_bounds
    point_valids *= in_bounds

    sample_count = 0
    for start_idx in range(0, total_frames - args.seq_len + 1, args.stride):
        end_idx = start_idx + args.seq_len
        sample_name = f"{subject_id}_cam{config['cam']:02d}_s{start_idx:03d}"
        sample_dir = Path(args.output_dir) / sample_name
        if (sample_dir / 'annot.npy').exists():
            sample_count += 1
            continue

        window_xys = point_xys[start_idx:end_idx].copy()
        window_visibs = point_visibs[start_idx:end_idx].copy()
        window_valids = point_valids[start_idx:end_idx].copy()
        window_xyzs3d = point_xyzs3d[start_idx:end_idx].copy()
        window_xyzs3d_valid = point_xyzs3d_valid[start_idx:end_idx].copy()
        window_flags = point_review_flags[start_idx:end_idx].copy()

        filtered = filter_window_tracks(
            window_xys,
            window_visibs,
            window_valids,
            point_names,
            min_tracks=args.min_tracks,
            min_valid_frames=args.min_valid_frames,
            only_first_visible=args.only_first_visible,
        )
        if filtered is None:
            continue

        window_xys, window_visibs, window_valids, window_names, track_mask = filtered
        window_xyzs3d = window_xyzs3d[:, track_mask]
        window_xyzs3d_valid = window_xyzs3d_valid[:, track_mask]
        window_flags = window_flags[:, track_mask]

        frames_dir = sample_dir / 'frames'
        frames_dir.mkdir(parents=True, exist_ok=True)
        for local_idx, frame_idx in enumerate(range(start_idx, end_idx)):
            src = get_frame_path(images_dir, config['cam'], frame_idx)
            ensure_frame_link_or_copy(src, frames_dir / f"{local_idx:06d}.png", copy_frames=args.copy_frames)

        save_sample(
            sample_dir,
            window_xys,
            window_visibs,
            window_valids,
            {
                "point_xyzs3d": window_xyzs3d.astype(np.float32),
                "point_xyzs3d_valid": window_xyzs3d_valid.astype(np.float32),
                "point_review_flags": window_flags.astype(np.float32),
                "point_names": np.asarray(window_names, dtype=object),
                "subject_id": subject_id,
                "cam_id": int(config['cam']),
                "frame_ids": np.arange(start_idx, end_idx, dtype=np.int32),
                "trajectory_source": "completed_windows",
            },
        )
        sample_count += 1

    print(f"{subject_id}: completed_windows samples={sample_count}, cam={config['cam']}")
    return sample_count


def process_subject_short(subject_id, args):
    subject_gt_dir = Path(args.gt_root) / subject_id
    config = SUBJECT_MAP[subject_id]
    images_dir = get_images_dir(subject_id, args.nersemble_root)
    if not images_dir.exists():
        print(f"[跳过] {subject_id}: 图像目录不存在 {images_dir}")
        return 0

    h, w = get_image_hw(images_dir, config['cam'])
    if h is None:
        print(f"[跳过] {subject_id}: 无法读取图像")
        return 0

    sample_count = 0
    kept_tracks = 0
    for pos_dir in sorted(subject_gt_dir.iterdir()):
        if not pos_dir.is_dir() or pos_dir.name == 'mesh':
            continue
        if not keep_position(pos_dir.name, args.position_mode):
            continue

        all_traj_path = pos_dir / 'all_trajectory2D.json'
        all_traj3_path = pos_dir / 'all_trajectory3D.json'
        if not all_traj_path.exists():
            continue
        data = json.load(open(all_traj_path))
        data3 = json.load(open(all_traj3_path)) if all_traj3_path.exists() else {}

        for track_id, track in data.items():
            length = int(track.get('length', len(track.get('keypoints', []))))
            if length < args.min_track_len:
                continue

            start_frame = int(track.get('start_frame', 0))
            points = np.asarray(track.get('keypoints', []), dtype=np.float32)
            if points.ndim != 2 or points.shape[0] != length or points.shape[1] != 2:
                continue

            track3 = data3.get(track_id)
            if args.min_3d_disp > 0 or args.min_3d_path_len > 0 or args.max_3d_p95_acc < 1e8:
                if track3 is None:
                    continue
                points3 = np.asarray(track3.get('keypoints', []), dtype=np.float32)
                if points3.ndim != 2 or points3.shape[0] != length or points3.shape[1] != 3:
                    continue
                disp3, path_len3, p95_acc3 = compute_3d_quality_stats(points3)
                if disp3 < args.min_3d_disp:
                    continue
                if path_len3 < args.min_3d_path_len:
                    continue
                if p95_acc3 > args.max_3d_p95_acc:
                    continue
            else:
                disp3 = path_len3 = p95_acc3 = -1.0

            points = points / args.gt_scale

            frame_paths = [get_frame_path(images_dir, config['cam'], start_frame + i) for i in range(length)]
            if not all(p.exists() for p in frame_paths):
                continue

            visibs = np.ones((length, 1), dtype=np.float32)
            valids = np.ones((length, 1), dtype=np.float32)
            in_bounds = (
                (points[:, 0] >= 0)
                & (points[:, 0] < w)
                & (points[:, 1] >= 0)
                & (points[:, 1] < h)
            ).astype(np.float32)
            visibs[:, 0] *= in_bounds
            valids[:, 0] *= in_bounds
            if args.only_first_visible and visibs[0, 0] == 0:
                continue
            if float(valids.sum()) < args.min_valid_frames:
                continue

            if track3 is not None:
                points3 = np.asarray(track3.get("keypoints", []), dtype=np.float32)
                xyz_valid = np.ones((length, 1), dtype=np.float32)
            else:
                points3 = np.zeros((length, 3), dtype=np.float32)
                xyz_valid = np.zeros((length, 1), dtype=np.float32)

            sample_name = f"{subject_id}_{pos_dir.name}_t{int(track_id):06d}_s{start_frame:03d}_l{length:03d}"
            sample_dir = Path(args.output_dir) / sample_name
            if (sample_dir / 'annot.npy').exists():
                sample_count += 1
                kept_tracks += 1
                continue

            frames_dir = sample_dir / 'frames'
            frames_dir.mkdir(parents=True, exist_ok=True)
            for local_idx, src in enumerate(frame_paths):
                ensure_frame_link_or_copy(src, frames_dir / f"{local_idx:06d}.png", copy_frames=args.copy_frames)

            save_sample(
                sample_dir,
                points[:, None, :],
                visibs,
                valids,
                {
                    "point_xyzs3d": points3[:, None, :].astype(np.float32),
                    "point_xyzs3d_valid": xyz_valid.astype(np.float32),
                    "point_names": np.asarray([pos_dir.name], dtype=object),
                    "subject_id": subject_id,
                    "cam_id": int(config['cam']),
                    "frame_ids": np.arange(start_frame, start_frame + length, dtype=np.int32),
                    "track_id": str(track_id),
                    "track_length": int(length),
                    "track_start_frame": int(start_frame),
                    "trajectory_source": "all_short2d",
                    "track_3d_disp": float(disp3),
                    "track_3d_path_len": float(path_len3),
                    "track_3d_p95_acc": float(p95_acc3),
                },
            )
            sample_count += 1
            kept_tracks += 1

    print(f"{subject_id}: all_short2d samples={sample_count}, kept_tracks={kept_tracks}, cam={config['cam']}")
    return sample_count


def process_subject(subject_id, args):
    if subject_id not in SUBJECT_MAP:
        print(f"[跳过] 未知 subject: {subject_id}")
        return 0
    if args.trajectory_source == 'completed_windows':
        return process_subject_completed(subject_id, args)
    if args.trajectory_source == 'all_short2d':
        return process_subject_short(subject_id, args)
    raise ValueError(args.trajectory_source)


def main():
    parser = argparse.ArgumentParser(description="将 PoreTrack3D 转成 AllTracker 微调格式")
    parser.add_argument("--gt_root", type=str, required=True, help="PoreTrack3D GT 根目录")
    parser.add_argument("--nersemble_root", type=str, required=True, help="NeRSemble DS4 图像根目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--subjects", type=str, default="", help="逗号分隔的 subject 列表，空=全部")
    parser.add_argument("--trajectory_source", type=str, default="all_short2d", choices=["all_short2d", "completed_windows"], help="训练样本来源")
    parser.add_argument("--seq_len", type=int, default=16, help="completed_windows 模式下的切窗长度")
    parser.add_argument("--stride", type=int, default=8, help="completed_windows 模式下的滑窗步长")
    parser.add_argument("--min_track_len", type=int, default=16, help="all_short2d 模式下保留的最短轨迹长度")
    parser.add_argument("--gt_scale", type=float, default=4.0, help="将原始 GT 缩放到 DS4 的比例")
    parser.add_argument("--min_3d_disp", type=float, default=0.0, help="all_short2d 模式下 3D 端点位移下限")
    parser.add_argument("--min_3d_path_len", type=float, default=0.0, help="all_short2d 模式下 3D 轨迹路径长度下限")
    parser.add_argument("--max_3d_p95_acc", type=float, default=1e9, help="all_short2d 模式下 3D 加速度 95 分位上限")
    parser.add_argument("--copy_frames", action='store_true', default=False, help="默认用符号链接，传入该参数则复制图像")
    parser.add_argument(
        "--position_mode",
        type=str,
        default="all",
        choices=["all", "pore_only"],
        help="使用全部点位，或只使用 pore* 点位",
    )
    parser.add_argument("--min_tracks", type=int, default=1, help="每个样本最少保留多少条轨迹")
    parser.add_argument("--min_valid_frames", type=int, default=2, help="每条轨迹至少有效多少帧")
    parser.add_argument("--only_first_visible", default=True, action="store_true", help="只保留首帧可见轨迹")
    parser.add_argument("--allow_first_invisible", dest="only_first_visible", action="store_false")
    args = parser.parse_args()

    if args.trajectory_source == 'completed_windows' and args.seq_len < 16:
        raise ValueError("completed_windows 模式下，seq_len 建议至少为 16")
    if args.trajectory_source == 'all_short2d' and args.min_track_len < 2:
        raise ValueError("min_track_len 必须 >= 2")
    if args.stride <= 0:
        raise ValueError("stride 必须大于 0")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_samples = 0
    for subject_id in parse_subjects(args.subjects):
        total_samples += process_subject(subject_id, args)

    print(f"\n完成，共生成 {total_samples} 个样本")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
