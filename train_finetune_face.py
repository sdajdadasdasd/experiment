"""
train_finetune_face.py
AllTracker 人脸微调训练脚本。

基于预训练的 AllTracker 权重，在人脸数据（300VW 等）上继续训练，
使模型更好地追踪人脸关键点。

用法 (单GPU):
  export CUDA_VISIBLE_DEVICES=0
  python train_finetune_face.py \
      --data_dir /path/to/face_data_alltracker \
      --mixed_precision \
      --lr 1e-5 \
      --max_steps 20000 \
      --exp face_v1

用法 (双GPU, 4090x2):
  export CUDA_VISIBLE_DEVICES=0,1
  python train_finetune_face.py \
      --data_dir /path/to/face_data_alltracker \
      --mixed_precision \
      --lr 1e-5 \
      --max_steps 20000 \
      --exp face_v1

关键区别 vs train_stage1.py / train_stage2.py:
  1. 从预训练权重初始化（默认自动下载官方权重）
  2. 小学习率 (1e-5 vs 5e-4)
  3. 少量步数 (20k vs 200k/400k)
  4. 只用人脸数据
  5. 支持冻结编码器（可选）
  6. 1-2 GPU 即可
"""

import os
import random
import torch
import torch.nn.functional as F
import numpy as np
import argparse
from lightning_fabric import Fabric
import utils.loss
import utils.samp
import utils.data
import utils.improc
import utils.misc
import utils.saveload
from tensorboardX import SummaryWriter
import datetime
import time
from nets.blocks import bilinear_sampler

torch.set_float32_matmul_precision('medium')


def get_parameter_names(model, forbidden_layer_types):
    """
    Returns the names of the model parameters that are not inside a forbidden layer.
    """
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    result += list(model._parameters.keys())
    return result


def get_face_dataset(args, crop_size, N, T):
    """加载人脸数据集"""
    from datasets.facedataset import FaceDataset
    dataset = FaceDataset(
        data_root=args.data_dir,
        crop_size=crop_size,
        seq_len=T,
        traj_per_sample=N,
        traj_max_factor=args.traj_max_factor,
        use_augs=args.use_augs,
        random_seq_len=args.random_seq_len,
        shuffle=True,
        only_first=True,
        jitter_landmarks=True,
        jitter_radius=args.jitter_radius,
        jitter_copies=args.jitter_copies,
    )
    return dataset, [dataset.dname]


def create_pools(n_pool=50, min_size=10):
    pools = {}
    n_pool = max(n_pool, 10)
    thrs = [1, 2, 4, 8, 16]
    for thr in thrs:
        pools['d_%d' % thr] = utils.misc.SimplePool(n_pool, version='np', min_size=min_size)
    pools['d_avg'] = utils.misc.SimplePool(n_pool, version='np', min_size=min_size)
    pool_names = [
        'seq_loss_visible',
        'seq_loss_invisible',
        'vis_loss',
        'conf_loss',
        'total_loss',
    ]
    for pool_name in pool_names:
        pools[pool_name] = utils.misc.SimplePool(n_pool, version='np', min_size=min_size)
    return pools


def fetch_optimizer(args, model):
    """Create the optimizer and learning rate scheduler"""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params}")

    decay_parameters = get_parameter_names(model, [torch.nn.LayerNorm])
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    nondecay_parameters = [n for n, p in model.named_parameters() if n not in decay_parameters]

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if n in decay_parameters and p.requires_grad],
            "lr": args.lr,
            "weight_decay": args.wdecay,
        },
        {
            "params": [p for n, p in model.named_parameters() if n in nondecay_parameters and p.requires_grad],
            "lr": args.lr,
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(params=optimizer_grouped_parameters, lr=args.lr, weight_decay=args.wdecay)

    if args.use_scheduler:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            args.lr,
            args.max_steps + 100,
            pct_start=0.05,
            cycle_momentum=False,
            anneal_strategy="cos",
        )
    else:
        scheduler = None

    return optimizer, scheduler


def forward_batch_sparse(batch, model, args, sw, inference_iters):
    """前向传播 + 计算损失，与 train_stage1.py 保持一致"""
    rgbs = batch.video
    trajs_g = batch.trajs
    vis_g = batch.visibs
    valids = batch.valids
    dname = batch.dname

    B, T, C, H, W = rgbs.shape
    assert C == 3
    B, T, N, D = trajs_g.shape
    device = rgbs.device
    S = 16  # AllTracker 的 window_len

    if N == 0 or torch.any(vis_g[:, 0].reshape(-1) == 0):
        print('vis_g', vis_g.shape)
        return None, None

    all_flow_e, all_visconf_e, all_flow_preds, all_visconf_preds = model(
        rgbs, iters=inference_iters, sw=sw, is_training=True
    )

    grid_xy = utils.basic.gridcloud2d(1, H, W, norm=False, device=device).float()
    grid_xy = grid_xy.permute(0, 2, 1).reshape(1, 1, 2, H, W)
    traj_maps_e = all_flow_e + grid_xy

    xy0 = trajs_g[:, 0]  # B,N,2
    xy0[:, :, 0] = xy0[:, :, 0].clamp(0, W - 1)
    xy0[:, :, 1] = xy0[:, :, 1].clamp(0, H - 1)

    traj_maps_e_ = traj_maps_e.reshape(B * T, 2, H, W)
    xy0_ = xy0.reshape(B, 1, N, 2).repeat(1, T, 1, 1).reshape(B * T, N, 1, 2)
    trajs_e_ = utils.samp.bilinear_sampler(traj_maps_e_, xy0_)
    trajs_e = trajs_e_.reshape(B, T, 2, N).permute(0, 1, 3, 2)

    xy0_ = xy0.reshape(B, 1, N, 2).repeat(1, S, 1, 1).reshape(B * S, N, 1, 2)

    coord_predictions = []
    assert B == 1
    for fpl in all_flow_preds:
        cps = []
        for fp in fpl:
            traj_map = fp + grid_xy
            traj_map_ = traj_map.reshape(B * S, 2, H, W)
            traj_e_ = utils.samp.bilinear_sampler(traj_map_, xy0_)
            traj_e = traj_e_.reshape(B, S, 2, N).permute(0, 1, 3, 2)
            cps.append(traj_e)
        coord_predictions.append(cps)

    # NN采样 visconf
    assert B == 1
    x0, y0 = xy0[0, :, 0], xy0[0, :, 1]
    x0 = torch.clamp(x0, 0, W - 1).round().long()
    y0 = torch.clamp(y0, 0, H - 1).round().long()
    vis_predictions, confidence_predictions = [], []
    for vcl in all_visconf_preds:
        vps = []
        cps = []
        for vc in vcl:
            vc = vc[:, :, :, y0, x0]
            vps.append(vc[:, :, 0])
            cps.append(vc[:, :, 1])
        vis_predictions.append(vps)
        confidence_predictions.append(cps)

    vis_gts = []
    invis_gts = []
    traj_gts = []
    valids_gts = []

    for ind in range(0, T - S // 2, S // 2):
        vis_gts.append(vis_g[:, ind:ind + S])
        invis_gts.append(1 - vis_g[:, ind:ind + S])
        traj_gts.append(trajs_g[:, ind:ind + S, :, :2])
        valids_gts.append(valids[:, ind:ind + S])

    total_loss = torch.tensor(0.0, requires_grad=True, device=device)
    metrics = {}

    seq_loss_visible = utils.loss.sequence_loss(
        coord_predictions, traj_gts, valids_gts,
        vis=vis_gts, gamma=0.8, use_huber_loss=args.use_huber_loss,
        loss_only_for_visible=True,
    )
    confidence_loss = utils.loss.sequence_prob_loss(
        coord_predictions, confidence_predictions, traj_gts, vis_gts
    )
    vis_loss = utils.loss.sequence_BCE_loss(vis_predictions, vis_gts)
    seq_loss_invisible = utils.loss.sequence_loss(
        coord_predictions, traj_gts, valids_gts,
        vis=invis_gts, gamma=0.8, use_huber_loss=args.use_huber_loss,
        loss_only_for_visible=True,
    )

    total_loss = (
        seq_loss_visible.mean() * 0.05 +
        seq_loss_invisible.mean() * 0.01 +
        vis_loss.mean() +
        confidence_loss.mean()
    )

    if sw is not None and sw.save_scalar:
        dn = dname[0]
        metrics['dname'] = dn
        metrics['seq_loss_visible'] = seq_loss_visible.mean().item()
        metrics['seq_loss_invisible'] = seq_loss_invisible.mean().item()
        metrics['vis_loss'] = vis_loss.item()
        metrics['conf_loss'] = confidence_loss.mean().item()
        thrs = [1, 2, 4, 8, 16]
        sx_ = (W - 1) / 255.0
        sy_ = (H - 1) / 255.0
        sc_py = np.array([sx_, sy_]).reshape([1, 1, 1, 2])
        sc_pt = torch.from_numpy(sc_py).float().to(device)
        d_sum = 0.0
        for thr in thrs:
            d_ = (torch.norm(trajs_e / sc_pt - trajs_g / sc_pt, dim=-1) < thr).float().mean().item()
            d_sum += d_
            metrics['d_%d' % thr] = d_
        d_avg = d_sum / len(thrs)
        metrics['d_avg'] = d_avg
        metrics['total_loss'] = total_loss.item()

    if sw is not None and sw.save_this:
        utils.basic.print_stats('rgbs', rgbs)
        prep_rgbs = utils.basic.normalize(rgbs[0:1]) - 0.5
        sw.summ_rgb('0_inputs/rgb0', prep_rgbs[:, 0], frame_str=dname[0])
        inds = np.random.choice(trajs_g.shape[2], min(1024, trajs_g.shape[2]))
        sw.summ_traj2ds_on_rgb('0_inputs/trajs_g_on_rgb0', trajs_g[0:1, :, inds], prep_rgbs[:, 0],
                               cmap='winter', linewidth=1)
        out = utils.improc.preprocess_color(
            sw.summ_traj2ds_on_rgb('', trajs_g[0:1, :, inds], prep_rgbs[:, 0],
                                   cmap='winter', linewidth=1, only_return=True))
        sw.summ_traj2ds_on_rgb('2_outputs/trajs_e_on_g', trajs_e[0:1, :, inds], out,
                               cmap='spring', linewidth=1)

    return total_loss, metrics


def freeze_encoder(model):
    """冻结特征编码器，只训练 update block 和 heads"""
    frozen_count = 0
    for name, param in model.named_parameters():
        if any(key in name for key in ['cnn', 'fnet', 'cnet', 'dot_conv']):
            param.requires_grad = False
            frozen_count += 1
    print(f'Froze {frozen_count} encoder parameters')


def unfreeze_all(model):
    """解冻所有参数"""
    for param in model.parameters():
        param.requires_grad = True
    print('Unfroze all parameters')


def run(model, args):
    fabric = Fabric(
        devices="auto",
        num_nodes=1,
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        accelerator="cuda",
        precision="bf16-mixed" if args.mixed_precision else "32-true",
    )
    fabric.launch()

    def seed_everything(seed: int):
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed + worker_id)
        random.seed(worker_seed + worker_id)

    random_data = os.urandom(4)
    seed = int.from_bytes(random_data, byteorder="big")
    seed_everything(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    B_ = args.batch_size * torch.cuda.device_count()
    model_name = "%d" % B_
    if args.use_augs:
        model_name += "A"
    model_name += "i%d" % args.inference_iters
    lrn = utils.basic.get_lr_str(args.lr)
    model_name += "_%s" % lrn
    if args.mixed_precision:
        model_name += "m"
    if args.freeze_encoder:
        model_name += "f"
    model_name += "_%s" % args.exp
    model_date = datetime.datetime.now().strftime('%M%S')
    model_name = model_name + '_' + model_date
    print('model_name', model_name)

    save_dir = '%s/%s' % (args.ckpt_dir, model_name)

    # ========== 加载预训练权重 ==========
    model.cuda()

    if args.ckpt_init:
        # 从指定 checkpoint 加载
        _ = utils.saveload.load(
            None, args.ckpt_init, model,
            optimizer=None, scheduler=None,
            ignore_load=None, strict=True, verbose=False, weights_only=False,
        )
        print('loaded weights from', args.ckpt_init)
    else:
        # 自动下载官方预训练权重
        url = "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth"
        print('downloading pretrained weights from', url)
        state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
        model.load_state_dict(state_dict['model'], strict=True)
        print('loaded pretrained weights')

    # ========== 可选: 冻结编码器 ==========
    if args.freeze_encoder:
        freeze_encoder(model)
        print('Encoder frozen for first %d steps' % args.unfreeze_step)

    # ========== 数据集 ==========
    dataset, dataset_names = get_face_dataset(
        args, crop_size=args.crop_size, N=args.traj_per_sample, T=args.seq_len_data,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        pin_memory=False,
        collate_fn=utils.data.collate_fn_train,
        drop_last=True,
    )
    dataloader = fabric.setup_dataloaders(dataloader, move_to_device=False)
    print('len(dataloader)', len(dataloader))
    iterloader = iter(dataloader)

    # ========== 优化器 ==========
    optimizer, scheduler = fetch_optimizer(args, model)
    model, optimizer = fabric.setup(model, optimizer, move_to_device=False)
    model.train()

    # ========== 日志 ==========
    if fabric.global_rank == 0:
        log_dir = './logs_finetune'
        pools_t = {}
        for dname in dataset_names:
            pools_t[dname] = create_pools()
        overpools_t = create_pools()
        writer_t = SummaryWriter(log_dir + '/' + model_name + '/t', max_queue=10, flush_secs=60)
    else:
        writer_t = None

    # ========== 训练循环 ==========
    global_step = 0
    while global_step < args.max_steps + 10:
        global_step += 1

        # 动态解冻
        if args.freeze_encoder and global_step == args.unfreeze_step:
            unfreeze_all(model.module if hasattr(model, 'module') else model)
            # 解冻后重建 optimizer 以包含新参数
            raw_model = model.module if hasattr(model, 'module') else model
            optimizer, scheduler = fetch_optimizer(args, raw_model)
            model, optimizer = fabric.setup(raw_model, optimizer, move_to_device=False)

        f_start_time = time.time()
        optimizer.zero_grad(set_to_none=True)

        if fabric.global_rank == 0:
            sw_t = utils.improc.Summ_writer(
                writer=writer_t,
                global_step=global_step,
                log_freq=args.log_freq,
                fps=8,
                scalar_freq=min(53, args.log_freq),
                just_gif=True,
            )
        else:
            sw_t = None

        # 获取数据
        gotit = [False, False]
        while not all(gotit):
            try:
                batch = next(iterloader)
            except StopIteration:
                iterloader = iter(dataloader)
                batch = next(iterloader)
            batch, gotit = batch

        rtime = time.time() - f_start_time

        utils.data.dataclass_to_cuda_(batch)
        total_loss, metrics = forward_batch_sparse(
            batch, model, args, sw_t, args.inference_iters
        )
        ftime = time.time() - f_start_time
        fabric.barrier()

        b_start_time = time.time()
        if metrics is not None:
            if fabric.global_rank == 0 and sw_t.save_scalar:
                sw_t.summ_scalar('_/current_lr', optimizer.param_groups[-1]["lr"])
                sw_t.summ_scalar('total_loss', metrics['total_loss'])

                dname = metrics['dname']
                if dname in dataset_names:
                    for key in list(pools_t[dname].keys()):
                        if key in metrics:
                            pools_t[dname][key].update([metrics[key]])
                            overpools_t[key].update([metrics[key]])
                for key in list(overpools_t.keys()):
                    for dname in dataset_names:
                        sw_t.summ_scalar('%s/%s' % (dname, key), pools_t[dname][key].mean())
                    sw_t.summ_scalar('_/%s' % key, overpools_t[key].mean())

            fabric.backward(total_loss)
            fabric.clip_gradients(model, optimizer, max_norm=1.0, norm_type=2, error_if_nonfinite=False)
            optimizer.step()
            if args.use_scheduler:
                scheduler.step()

        btime = time.time() - b_start_time
        fabric.barrier()

        itime = ftime + btime

        if global_step % args.save_freq == 0:
            if fabric.global_rank == 0:
                utils.saveload.save(save_dir, model.module, optimizer, scheduler, global_step, keep_latest=2)

        info_str = '%s; step %06d/%d; rtime %.2f; itime %.2f' % (
            model_name, global_step, args.max_steps, rtime, itime)
        if fabric.global_rank == 0:
            if overpools_t['total_loss'].have_min_size():
                info_str += '; loss_t %.2f; d_avg %.1f' % (
                    overpools_t['total_loss'].mean(),
                    overpools_t['d_avg'].mean() * 100.0,
                )
        info_str += '; (rank %d)' % fabric.global_rank
        print(info_str)

    print('done!')
    if fabric.global_rank == 0:
        writer_t.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='AllTracker 人脸微调')

    # === 基本设置 ===
    parser.add_argument("--exp", default='face_finetune', help='实验名称')
    parser.add_argument("--ckpt_init", type=str, default='', help='预训练权重路径 (留空则自动下载)')
    parser.add_argument("--ckpt_dir", type=str, default='./checkpoints')
    parser.add_argument("--data_dir", type=str, required=True, help='人脸数据目录 (prepare_face_data.py 的输出)')

    # === 训练参数 ===
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", default=False, action='store_true', help='使用 bf16 混合精度')
    parser.add_argument("--lr", type=float, default=1e-5, help='学习率 (微调建议 1e-5)')
    parser.add_argument("--wdecay", type=float, default=0.0005)
    parser.add_argument("--max_steps", type=int, default=20000, help='训练步数 (微调建议 10k-50k)')
    parser.add_argument("--use_scheduler", default=True)

    # === 数据参数 ===
    parser.add_argument("--seq_len_data", type=int, default=24, help='每个训练样本的帧数')
    parser.add_argument("--crop_size", nargs="+", default=[384, 512], help='裁剪尺寸 [H, W]')
    parser.add_argument("--traj_per_sample", type=int, default=256, help='每个样本的追踪点数')
    parser.add_argument("--traj_max_factor", type=int, default=4)
    parser.add_argument("--use_augs", default=True)
    parser.add_argument("--no_augs", dest='use_augs', action='store_false')
    parser.add_argument("--random_seq_len", default=False, action='store_true')
    parser.add_argument("--use_huber_loss", default=False, action='store_true')

    # === 人脸特定参数 ===
    parser.add_argument("--jitter_radius", type=float, default=5.0, help='关键点抖动半径 (像素)')
    parser.add_argument("--jitter_copies", type=int, default=8, help='每个关键点的抖动副本数')

    # === 冻结策略 ===
    parser.add_argument("--freeze_encoder", default=False, action='store_true',
                        help='冻结编码器，先只训练 update block 和 heads')
    parser.add_argument("--unfreeze_step", type=int, default=5000,
                        help='在第几步解冻编码器 (仅当 --freeze_encoder 时有效)')

    # === 模型参数 (保持与预训练一致) ===
    parser.add_argument("--seqlen", type=int, default=16, help='模型 window_len')
    parser.add_argument("--inference_iters", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hdim", type=int, default=128)

    # === 日志 ===
    parser.add_argument("--save_freq", type=int, default=2000)
    parser.add_argument("--log_freq", type=int, default=500)

    args = parser.parse_args()

    # 修正类型
    args.crop_size = (int(args.crop_size[0]), int(args.crop_size[1]))

    # 创建模型 (与预训练保持一致的默认配置)
    from nets.alltracker import Net
    model = Net(
        args.seqlen,
        dim=args.dim,
        hdim=args.hdim,
    )

    print('='*60)
    print('AllTracker 人脸微调')
    print('='*60)
    print(f'数据目录: {args.data_dir}')
    print(f'学习率: {args.lr}')
    print(f'训练步数: {args.max_steps}')
    print(f'冻结编码器: {args.freeze_encoder}')
    print(f'混合精度: {args.mixed_precision}')
    print(f'GPU数量: {torch.cuda.device_count()}')
    print('='*60)

    run(model, args)
