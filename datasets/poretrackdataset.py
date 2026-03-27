"""
poretrackdataset.py
PoreTrack3D 微调数据集加载器。

期望输入目录结构与 prepare_poretrack3d_data.py 的输出一致:
  sample_dir/
    frames/
      000000.jpg
      ...
    annot.npy

annot.npy 至少包含:
  point_xys: (S, N, 2)
  point_visibs: (S, N)
  point_xys_valid: (S, N)
"""

import os
import random
from pathlib import Path

import imageio
import numpy as np
import torch

from datasets.pointdataset import PointDataset
import utils.data


class PoreTrackDataset(PointDataset):
    def __init__(
        self,
        data_root,
        crop_size=(384, 512),
        seq_len=24,
        traj_per_sample=128,
        traj_max_factor=2,
        use_augs=False,
        random_seq_len=False,
        shuffle=True,
        only_first=True,
        jitter_tracks=True,
        jitter_radius=2.0,
        jitter_copies=24,
        min_tracks=1,
        min_valid_frames=2,
    ):
        super(PoreTrackDataset, self).__init__(
            data_root=data_root,
            crop_size=crop_size,
            seq_len=seq_len,
            traj_per_sample=traj_per_sample,
            use_augs=use_augs,
        )
        print("loading poretrack dataset...")

        self.dname = "pore%d" % seq_len
        self.only_first = only_first
        self.traj_max_factor = traj_max_factor
        self.random_seq_len = random_seq_len
        self.jitter_tracks = jitter_tracks
        self.jitter_radius = jitter_radius
        self.jitter_copies = jitter_copies
        self.min_tracks = min_tracks
        self.min_valid_frames = min_valid_frames

        self.h_flip_prob = 0.5
        self.v_flip_prob = 0.0
        self.rot_prob = 0.0
        self.pad_bounds = [5, 40]
        self.resize_lim = [0.75, 1.25]
        self.resize_delta = 0.05
        self.max_crop_offset = 20

        folder_names = sorted(
            str(d)
            for d in Path(data_root).iterdir()
            if d.is_dir() and (d / "annot.npy").exists() and (d / "frames").is_dir()
        )

        if shuffle:
            random.shuffle(folder_names)

        self.seq_names = []
        for fol in folder_names:
            img_paths = sorted(os.listdir(os.path.join(fol, "frames")))
            if len(img_paths) >= seq_len:
                self.seq_names.append(fol)

        print("found %d poretrack samples in %s" % (len(self.seq_names), self.data_root))

    def _choose_seq_len(self):
        if not self.random_seq_len:
            return self.seq_len

        valid_lengths = [
            length
            for length in range(max(16, self.seq_len // 2), self.seq_len + 1)
            if length >= 16 and (length - 16) % 8 == 0
        ]
        if not valid_lengths:
            return self.seq_len
        return random.choice(valid_lengths)

    def _add_jittered_points(self, trajs, visibs, valids, trajs3d, trajs3d_valids):
        all_trajs = [trajs]
        all_visibs = [visibs]
        all_valids = [valids]
        all_trajs3d = [trajs3d]
        all_trajs3d_valids = [trajs3d_valids]

        _, n_points, _ = trajs.shape
        for _ in range(self.jitter_copies):
            jitter = np.random.randn(1, n_points, 2).astype(np.float32) * self.jitter_radius
            all_trajs.append(trajs + jitter)
            all_visibs.append(visibs.copy())
            all_valids.append(valids.copy())
            all_trajs3d.append(trajs3d.copy())
            all_trajs3d_valids.append(trajs3d_valids.copy())

        return (
            np.concatenate(all_trajs, axis=1),
            np.concatenate(all_visibs, axis=1),
            np.concatenate(all_valids, axis=1),
            np.concatenate(all_trajs3d, axis=1),
            np.concatenate(all_trajs3d_valids, axis=1),
        )

    def getitem_helper(self, index):
        gotit = True
        fol = self.seq_names[index]
        npy_path = os.path.join(fol, "annot.npy")
        rgb_path = os.path.join(fol, "frames")

        img_paths = sorted(os.listdir(rgb_path))
        rgbs = [imageio.v2.imread(os.path.join(rgb_path, img_path)) for img_path in img_paths]
        rgbs = np.stack(rgbs)

        annot_dict = np.load(npy_path, allow_pickle=True).item()
        trajs = annot_dict["point_xys"].astype(np.float32)
        visibs = annot_dict.get("point_visibs", np.ones(trajs.shape[:2], dtype=np.float32)).astype(np.float32)
        valids = annot_dict.get("point_xys_valid", np.ones(trajs.shape[:2], dtype=np.float32)).astype(np.float32)
        trajs3d = annot_dict.get("point_xyzs3d", np.zeros(trajs.shape[:2] + (3,), dtype=np.float32)).astype(np.float32)
        trajs3d_valids = annot_dict.get("point_xyzs3d_valid", np.zeros(trajs.shape[:2], dtype=np.float32)).astype(np.float32)

        seq_len = self._choose_seq_len()
        s_total = len(rgbs)

        if seq_len < s_total:
            start_ind = np.random.randint(0, s_total - seq_len + 1)
            rgbs = rgbs[start_ind:start_ind + seq_len]
            trajs = trajs[start_ind:start_ind + seq_len]
            visibs = visibs[start_ind:start_ind + seq_len]
            valids = valids[start_ind:start_ind + seq_len]
            trajs3d = trajs3d[start_ind:start_ind + seq_len]
            trajs3d_valids = trajs3d_valids[start_ind:start_ind + seq_len]
        elif seq_len > s_total:
            return None, False

        if self.use_augs and np.random.rand() < 0.5:
            rgbs = np.flip(rgbs, axis=[0]).copy()
            trajs = np.flip(trajs, axis=[0]).copy()
            visibs = np.flip(visibs, axis=[0]).copy()
            valids = np.flip(valids, axis=[0]).copy()
            trajs3d = np.flip(trajs3d, axis=[0]).copy()
            trajs3d_valids = np.flip(trajs3d_valids, axis=[0]).copy()

        visible_valid = visibs * valids
        if self.only_first:
            first_ok = np.nonzero(visible_valid[0] > 0)[0]
            trajs = trajs[:, first_ok]
            visibs = visibs[:, first_ok]
            valids = valids[:, first_ok]
            trajs3d = trajs3d[:, first_ok]
            trajs3d_valids = trajs3d_valids[:, first_ok]

        n_points = trajs.shape[1]
        if n_points < self.min_tracks:
            return None, False

        if self.jitter_tracks:
            trajs, visibs, valids, trajs3d, trajs3d_valids = self._add_jittered_points(trajs, visibs, valids, trajs3d, trajs3d_valids)

        crop_size = self.crop_size
        if self.use_augs and np.random.rand() < 0.95:
            rgbs, trajs, visibs = self.add_photometric_augs(rgbs, trajs, visibs, replace=False)
            rgbs, trajs = self.add_spatial_augs(rgbs, trajs, visibs * valids, crop_size)
        else:
            rgbs, trajs = self.crop(rgbs, trajs, crop_size)

        in_bounds = (
            (trajs[:, :, 0] >= 0)
            & (trajs[:, :, 0] <= crop_size[1] - 1)
            & (trajs[:, :, 1] >= 0)
            & (trajs[:, :, 1] <= crop_size[0] - 1)
        ).astype(np.float32)
        visibs = visibs * in_bounds
        valids = valids * in_bounds
        trajs3d_valids = trajs3d_valids * in_bounds

        finite_ok = np.sum(np.sum(np.abs(trajs), axis=-1) < 100000, axis=0) == len(rgbs)
        valid_ok = np.sum(valids, axis=0) >= self.min_valid_frames
        keep = np.nonzero(finite_ok & valid_ok)[0]
        trajs = trajs[:, keep]
        visibs = visibs[:, keep]
        valids = valids[:, keep]
        trajs3d = trajs3d[:, keep]
        trajs3d_valids = trajs3d_valids[:, keep]

        if self.only_first:
            first_ok = np.nonzero((visibs[0] * valids[0]) > 0)[0]
            trajs = trajs[:, first_ok]
            visibs = visibs[:, first_ok]
            valids = valids[:, first_ok]
            trajs3d = trajs3d[:, first_ok]
            trajs3d_valids = trajs3d_valids[:, first_ok]

        n_points = trajs.shape[1]
        if n_points < self.min_tracks:
            return None, False

        target_n = self.traj_per_sample * self.traj_max_factor
        if n_points < target_n:
            repeat_factor = (target_n + n_points - 1) // n_points
            trajs = np.tile(trajs, (1, repeat_factor, 1))
            visibs = np.tile(visibs, (1, repeat_factor))
            valids = np.tile(valids, (1, repeat_factor))
            trajs3d = np.tile(trajs3d, (1, repeat_factor, 1))
            trajs3d_valids = np.tile(trajs3d_valids, (1, repeat_factor))

        trajs = torch.from_numpy(trajs)
        visibs = torch.from_numpy(visibs)
        valids = torch.from_numpy(valids)
        trajs3d = torch.from_numpy(trajs3d)
        trajs3d_valids = torch.from_numpy(trajs3d_valids)

        crop_tensor = torch.tensor(crop_size).flip(0)[None, None] / 2.0
        close_pts_inds = torch.all(
            torch.linalg.vector_norm(trajs[..., :2] - crop_tensor, dim=-1) < 1000.0,
            dim=0,
        )
        trajs = trajs[:, close_pts_inds]
        visibs = visibs[:, close_pts_inds]
        valids = valids[:, close_pts_inds]
        trajs3d = trajs3d[:, close_pts_inds]
        trajs3d_valids = trajs3d_valids[:, close_pts_inds]

        n_points = trajs.shape[1]
        if n_points < self.min_tracks:
            return None, False
        if n_points < target_n:
            repeat_factor = (target_n + n_points - 1) // n_points
            trajs = trajs.repeat(1, repeat_factor, 1)
            visibs = visibs.repeat(1, repeat_factor)
            valids = valids.repeat(1, repeat_factor)
            trajs3d = trajs3d.repeat(1, repeat_factor, 1)
            trajs3d_valids = trajs3d_valids.repeat(1, repeat_factor)
            n_points = trajs.shape[1]

        point_inds = torch.randperm(n_points)[:target_n]
        trajs = trajs[:, point_inds]
        visibs = visibs[:, point_inds]
        valids = valids[:, point_inds]
        trajs3d = trajs3d[:, point_inds]
        trajs3d_valids = trajs3d_valids[:, point_inds]

        rgbs = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float()

        sample = utils.data.VideoData(
            video=rgbs,
            trajs=trajs.float(),
            visibs=visibs.float(),
            valids=valids.float(),
            trajs3d=trajs3d.float(),
            trajs3d_valids=trajs3d_valids.float(),
            dname=self.dname,
        )
        return sample, gotit

    def __len__(self):
        return len(self.seq_names)
