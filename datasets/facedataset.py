"""
facedataset.py
人脸数据集加载器，用于 AllTracker 微调。

支持 AllTracker 标准格式（由 prepare_face_data.py 生成）:
  sample_dir/
    frames/
      000000.jpg
      000001.jpg
      ...
    annot.npy  (包含 point_xys, point_visibs, point_xys_valid)

人脸关键点只有 68 个（远少于原始训练的 256+ 轨迹），
因此在数据增强时会通过抖动 (jitter) 来生成更多追踪点。
"""

import os
import torch
import cv2
import imageio
import numpy as np
import random
from pathlib import Path
from datasets.pointdataset import PointDataset
import utils.data


class FaceDataset(PointDataset):
    def __init__(
        self,
        data_root,
        crop_size=(384, 512),
        seq_len=24,
        traj_per_sample=256,
        traj_max_factor=4,          # 人脸只有68点，factor不用太大
        use_augs=False,
        random_seq_len=False,
        shuffle=True,
        only_first=True,
        jitter_landmarks=True,      # 是否在关键点周围抖动生成更多追踪点
        jitter_radius=5.0,          # 抖动半径 (像素)
        jitter_copies=8,            # 每个关键点生成多少个抖动副本
    ):
        super(FaceDataset, self).__init__(
            data_root=data_root,
            crop_size=crop_size,
            seq_len=seq_len,
            traj_per_sample=traj_per_sample,
            use_augs=use_augs,
        )
        print('loading face dataset...')

        self.dname = 'face%d' % seq_len
        self.only_first = only_first
        self.traj_max_factor = traj_max_factor
        self.random_seq_len = random_seq_len
        self.jitter_landmarks = jitter_landmarks
        self.jitter_radius = jitter_radius
        self.jitter_copies = jitter_copies

        # 人脸数据增强参数 —— 比通用场景保守
        # 不做大幅度翻转（人脸不会上下颠倒）
        self.h_flip_prob = 0.5   # 水平翻转还是合理的
        self.v_flip_prob = 0.0   # 不做垂直翻转
        self.rot_prob = 0.0      # 不做旋转
        self.pad_bounds = [5, 50]
        self.resize_lim = [0.5, 1.5]  # 缩放范围更小
        self.resize_delta = 0.1
        self.max_crop_offset = 30

        # 发现所有样本目录
        folder_names = sorted([
            str(d) for d in Path(data_root).iterdir()
            if d.is_dir() and (d / 'annot.npy').exists() and (d / 'frames').is_dir()
        ])

        if shuffle:
            random.shuffle(folder_names)

        self.seq_names = []
        for fol in folder_names:
            rgb_path = os.path.join(fol, 'frames')
            img_paths = sorted(os.listdir(rgb_path))
            if len(img_paths) >= seq_len:
                self.seq_names.append(fol)

        print('found %d face video samples in %s' % (len(self.seq_names), self.data_root))

    def _add_jittered_points(self, trajs, visibs):
        """
        在每个关键点周围添加抖动副本，增加追踪点数量。
        
        输入:
            trajs: (S, N, 2)  原始68个关键点
            visibs: (S, N)    可见性
        输出:
            trajs: (S, N_new, 2)  扩增后的追踪点
            visibs: (S, N_new)    扩增后的可见性
        """
        S, N, _ = trajs.shape

        all_trajs = [trajs]       # 包含原始的
        all_visibs = [visibs]

        for _ in range(self.jitter_copies):
            # 为每个关键点生成随机偏移，且所有帧使用相同的偏移
            # 这样"抖动点"在时间上与原始关键点保持一致的相对运动
            jitter = np.random.randn(1, N, 2).astype(np.float32) * self.jitter_radius
            jittered_trajs = trajs + jitter  # 广播到所有帧 (S, N, 2)
            all_trajs.append(jittered_trajs)
            all_visibs.append(visibs.copy())

        trajs = np.concatenate(all_trajs, axis=1)    # (S, N*(1+copies), 2)
        visibs = np.concatenate(all_visibs, axis=1)   # (S, N*(1+copies))

        return trajs, visibs

    def getitem_helper(self, index):
        gotit = True
        fol = self.seq_names[index]
        npy_path = os.path.join(fol, 'annot.npy')
        rgb_path = os.path.join(fol, 'frames')

        seq_name = os.path.basename(fol)

        # 加载图片
        img_paths = sorted(os.listdir(rgb_path))
        rgbs = []
        for img_path in img_paths:
            rgbs.append(imageio.v2.imread(os.path.join(rgb_path, img_path)))
        rgbs = np.stack(rgbs)  # (S_total, H, W, 3)

        # 加载标注
        annot_dict = np.load(npy_path, allow_pickle=True).item()
        trajs = annot_dict['point_xys'].astype(np.float32)         # (S_total, N, 2)
        visibs = annot_dict['point_visibs'].astype(np.float32)     # (S_total, N)

        S_total = len(rgbs)

        # 可选: 随机序列长度
        if self.random_seq_len:
            seq_len = np.random.randint(max(8, self.seq_len // 2), self.seq_len + 1)
        else:
            seq_len = self.seq_len

        # 随机取一个子序列
        if seq_len < S_total:
            start_ind = np.random.randint(0, S_total - seq_len + 1)
            rgbs = rgbs[start_ind:start_ind + seq_len]
            trajs = trajs[start_ind:start_ind + seq_len]
            visibs = visibs[start_ind:start_ind + seq_len]
        elif seq_len > S_total:
            # 不够长，跳过
            gotit = False
            return None, gotit

        S = len(rgbs)

        # 时间翻转增强
        if self.use_augs and np.random.rand() < 0.5:
            rgbs = np.flip(rgbs, axis=[0]).copy()
            trajs = np.flip(trajs, axis=[0]).copy()
            visibs = np.flip(visibs, axis=[0]).copy()

        # 只保留第一帧可见的轨迹
        if self.only_first:
            vis_ok = np.nonzero(visibs[0] == 1)[0]
            trajs = trajs[:, vis_ok]
            visibs = visibs[:, vis_ok]

        N = trajs.shape[1]
        if N < 10:
            # 有效关键点太少
            return None, False

        # 在关键点周围添加抖动点，增加训练点数量
        if self.jitter_landmarks:
            trajs, visibs = self._add_jittered_points(trajs, visibs)

        # 数据增强
        crop_size = self.crop_size
        if self.use_augs and np.random.rand() < 0.95:
            rgbs, trajs, visibs = self.add_photometric_augs(rgbs, trajs, visibs, replace=False)
            rgbs, trajs = self.add_spatial_augs(rgbs, trajs, visibs, crop_size)
        else:
            rgbs, trajs = self.crop(rgbs, trajs, crop_size)

        # 更新可见性（裁剪后超出边界的点标为不可见）
        visibs[trajs[:, :, 0] > crop_size[1] - 1] = 0
        visibs[trajs[:, :, 0] < 0] = 0
        visibs[trajs[:, :, 1] > crop_size[0] - 1] = 0
        visibs[trajs[:, :, 1] < 0] = 0

        # 过滤异常值
        all_valid = np.nonzero(
            np.sum(np.sum(np.abs(trajs), axis=-1) < 100000, axis=0) == S
        )[0]
        trajs = trajs[:, all_valid]
        visibs = visibs[:, all_valid]

        if self.only_first:
            vis_ok = np.nonzero(visibs[0] == 1)[0]
            trajs = trajs[:, vis_ok]
            visibs = visibs[:, vis_ok]

        N = trajs.shape[1]
        if N < self.traj_per_sample:
            # 追踪点不足，重复采样来补充
            if N < 10:
                return None, False
            repeat_factor = (self.traj_per_sample * self.traj_max_factor + N - 1) // N
            trajs = np.tile(trajs, (1, repeat_factor, 1))
            visibs = np.tile(visibs, (1, repeat_factor))
            N = trajs.shape[1]

        visibs = torch.from_numpy(visibs)
        trajs = torch.from_numpy(trajs)

        # 过滤离中心太远的点
        crop_tensor = torch.tensor(crop_size).flip(0)[None, None] / 2.0
        close_pts_inds = torch.all(
            torch.linalg.vector_norm(trajs[..., :2] - crop_tensor, dim=-1) < 1000.0,
            dim=0,
        )
        trajs = trajs[:, close_pts_inds]
        visibs = visibs[:, close_pts_inds]

        N = trajs.shape[1]
        target_N = self.traj_per_sample * self.traj_max_factor
        point_inds = torch.randperm(N)[:target_N]

        if len(point_inds) < self.traj_per_sample:
            return None, False

        trajs = trajs[:, point_inds]
        visibs = visibs[:, point_inds]
        valids = torch.ones_like(visibs)

        rgbs = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float()

        trajs = trajs[:, :target_N]
        visibs = visibs[:, :target_N]
        valids = valids[:, :target_N]

        sample = utils.data.VideoData(
            video=rgbs,
            trajs=trajs,
            visibs=visibs,
            valids=valids,
            dname=self.dname,
        )
        return sample, gotit

    def __len__(self):
        return len(self.seq_names)
