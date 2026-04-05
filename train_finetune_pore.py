"""
train_finetune_pore.py
用 PoreTrack3D 的短轨迹窗口微调 AllTracker。

建议流程:
  1. 用 prepare_poretrack3d_data.py 把 reviewed 150 帧轨迹切成 16/24/32 帧窗口
  2. 用本脚本从预训练 AllTracker 权重继续训练
  3. 用 eval_poretrack3d.py 对比原始模型和微调模型

示例:
  python train_finetune_pore.py \
      --data_dir /media/poretrack_train_24 \
      --mixed_precision \
      --lr 1e-5 \
      --max_steps 15000 \
      --freeze_encoder \
      --exp pore_v1
"""

import argparse
import datetime
import os
import random
import time

import numpy as np
import torch
from lightning_fabric import Fabric
from tensorboardX import SummaryWriter

import utils.basic
import utils.data
import utils.improc
import utils.loss
import utils.misc
import utils.samp
import utils.saveload


torch.set_float32_matmul_precision("medium")


def parse_checkpoint_step(ckpt_path):
    ckpt_path = str(ckpt_path)
    if '-' not in ckpt_path:
        return 0
    stem = ckpt_path.rsplit('/', 1)[-1]
    try:
        return int(stem.split('-')[-1].split('.')[0])
    except (ValueError, IndexError):
        return 0


def load_resume_checkpoint(model, optimizer, scheduler, resume_ckpt):
    step = utils.saveload.load(
        None,
        resume_ckpt,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        ignore_load=None,
        strict=True,
        verbose=False,
        weights_only=False,
    )
    if step == 0:
        step = parse_checkpoint_step(resume_ckpt)
    return step


def load_pretrained_weights_ddp(fabric, model, ckpt_init, init_from_v1=False):
    if ckpt_init:
        checkpoint = torch.load(ckpt_init, map_location='cpu', weights_only=False)
        state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
        if init_from_v1 and hasattr(model, 'load_v1_compatible_state_dict'):
            model.load_v1_compatible_state_dict(state_dict, verbose=(fabric.global_rank == 0))
        else:
            model.load_state_dict(state_dict, strict=True)
        if fabric.global_rank == 0:
            print("loaded weights from", ckpt_init)
        fabric.barrier()
        return

    url = "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth"
    if fabric.global_rank == 0:
        print("downloading pretrained weights from", url)
        checkpoint = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        state_dict = checkpoint["model"]
    else:
        state_dict = None

    fabric.barrier()
    state_dict = fabric.broadcast(state_dict, src=0)
    if (init_from_v1 or hasattr(model, 'load_v1_compatible_state_dict')) and hasattr(model, 'load_v1_compatible_state_dict'):
        model.load_v1_compatible_state_dict(state_dict, verbose=(fabric.global_rank == 0))
    else:
        model.load_state_dict(state_dict, strict=True)
    if fabric.global_rank == 0:
        print("loaded pretrained weights")
    fabric.barrier()


def parse_csv_arg(value, cast_fn=str):
    if not value:
        return []
    return [cast_fn(v.strip()) for v in value.split(',') if v.strip()]


def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    result += list(model._parameters.keys())
    return result


def get_pore_dataset(args, crop_size, n_points, seq_len):
    from datasets.poretrackdataset import PoreTrackDataset

    roots = []
    if args.data_dirs:
        roots = parse_csv_arg(args.data_dirs, str)
    elif args.data_dir:
        roots = [args.data_dir]

    datasets = []
    for root in roots:
        dataset = PoreTrackDataset(
            data_root=root,
            crop_size=crop_size,
            seq_len=seq_len,
            traj_per_sample=n_points,
            traj_max_factor=args.traj_max_factor,
            use_augs=args.use_augs,
            random_seq_len=args.random_seq_len,
            shuffle=True,
            only_first=True,
            jitter_tracks=True,
            jitter_radius=args.jitter_radius,
            jitter_copies=args.jitter_copies,
            min_tracks=args.min_tracks,
            min_valid_frames=args.min_valid_frames,
        )
        datasets.append(dataset)

    if len(datasets) == 1:
        return datasets[0], [datasets[0].dname], None

    root_probs = parse_csv_arg(args.dataset_root_probs, float) if args.dataset_root_probs else []
    if root_probs:
        if len(root_probs) != len(datasets):
            raise ValueError('dataset_root_probs 数量必须和 data_dirs 一致')
    else:
        root_probs = [1.0 / len(datasets)] * len(datasets)

    total_prob = sum(root_probs)
    root_probs = [p / total_prob for p in root_probs]

    concat_dataset = torch.utils.data.ConcatDataset(datasets)
    weights = []
    for dataset, prob in zip(datasets, root_probs):
        sample_weight = prob / float(len(dataset))
        weights.extend([sample_weight] * len(dataset))

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )

    mix_name = datasets[0].dname + '_mix'
    return concat_dataset, [mix_name], sampler


def create_pools(n_pool=50, min_size=10):
    pools = {}
    n_pool = max(n_pool, 10)
    for thr in [1, 2, 4, 8, 16]:
        pools[f"d_{thr}"] = utils.misc.SimplePool(n_pool, version="np", min_size=min_size)
    pools["d_avg"] = utils.misc.SimplePool(n_pool, version="np", min_size=min_size)
    for pool_name in [
        "seq_loss_visible",
        "seq_loss_invisible",
        "vis_loss",
        "conf_loss",
        "loss_3d_vel",
        "total_loss",
    ]:
        pools[pool_name] = utils.misc.SimplePool(n_pool, version="np", min_size=min_size)
    return pools


def fetch_optimizer(args, model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params}")

    decay_parameters = get_parameter_names(model, [torch.nn.LayerNorm])
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    nondecay_parameters = [n for n, _ in model.named_parameters() if n not in decay_parameters]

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
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr, weight_decay=args.wdecay)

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


def compute_3d_motion_weights(trajs3d, trajs3d_valids, alpha=0.5, min_weight=0.5, max_weight=1.5):
    if trajs3d is None or trajs3d_valids is None:
        return None

    b, t, n, _ = trajs3d.shape
    weights = torch.ones((b, t, n), device=trajs3d.device, dtype=trajs3d.dtype)
    if t < 2:
        return weights * trajs3d_valids

    vel3d = torch.linalg.vector_norm(trajs3d[:, 1:] - trajs3d[:, :-1], dim=-1)
    vel_valid = trajs3d_valids[:, 1:] * trajs3d_valids[:, :-1]

    frame_speed = torch.zeros((b, t, n), device=trajs3d.device, dtype=trajs3d.dtype)
    frame_count = torch.zeros((b, t, n), device=trajs3d.device, dtype=trajs3d.dtype)
    frame_speed[:, :-1] += vel3d
    frame_speed[:, 1:] += vel3d
    frame_count[:, :-1] += vel_valid
    frame_count[:, 1:] += vel_valid
    frame_speed = frame_speed / (frame_count + 1e-6)

    mean_speed = (frame_speed * trajs3d_valids).sum(dim=1, keepdim=True) / (trajs3d_valids.sum(dim=1, keepdim=True) + 1e-6)
    norm_speed = frame_speed / (mean_speed + 1e-6)
    weights = 1.0 + alpha * (norm_speed - 1.0)
    weights = torch.clamp(weights, min_weight, max_weight)
    weights = weights * trajs3d_valids
    return weights


def compute_3d_velocity_loss(pred_trajs, gt_trajs, valids, visibs, trajs3d, trajs3d_valids, alpha=0.5, min_weight=0.5, max_weight=1.5):
    if trajs3d is None or trajs3d_valids is None:
        return None
    if pred_trajs.shape[1] < 2:
        return None

    gt_vel = gt_trajs[:, 1:] - gt_trajs[:, :-1]
    pred_vel = pred_trajs[:, 1:] - pred_trajs[:, :-1]
    pair_valid = valids[:, 1:] * valids[:, :-1]
    pair_vis = visibs[:, 1:] * visibs[:, :-1]
    pair_3d_valid = trajs3d_valids[:, 1:] * trajs3d_valids[:, :-1]
    mask = pair_valid * pair_vis * pair_3d_valid

    frame_weights = compute_3d_motion_weights(
        trajs3d, trajs3d_valids, alpha=alpha, min_weight=min_weight, max_weight=max_weight
    )
    if frame_weights is None:
        return None
    pair_weights = 0.5 * (frame_weights[:, 1:] + frame_weights[:, :-1])
    mask = mask * pair_weights

    vel_loss = (pred_vel - gt_vel).abs().mean(dim=-1)
    return utils.basic.reduce_masked_mean(vel_loss, mask)


def forward_batch_sparse(batch, model, args, sw, inference_iters):
    rgbs = batch.video
    trajs_g = batch.trajs
    vis_g = batch.visibs
    valids = batch.valids
    dname = batch.dname
    trajs3d_g = batch.trajs3d
    trajs3d_valids = batch.trajs3d_valids

    batch_size, t_frames, channels, height, width = rgbs.shape
    assert channels == 3
    _, _, n_points, _ = trajs_g.shape
    device = rgbs.device
    window_len = 16

    if n_points == 0 or torch.any(vis_g[:, 0].reshape(-1) == 0):
        return None, None

    all_flow_e, _, all_flow_preds, all_visconf_preds = model(
        rgbs, iters=inference_iters, sw=sw, is_training=True
    )

    grid_xy = utils.basic.gridcloud2d(1, height, width, norm=False, device=device).float()
    grid_xy = grid_xy.permute(0, 2, 1).reshape(1, 1, 2, height, width)
    traj_maps_e = all_flow_e + grid_xy

    xy0 = trajs_g[:, 0]
    xy0[:, :, 0] = xy0[:, :, 0].clamp(0, width - 1)
    xy0[:, :, 1] = xy0[:, :, 1].clamp(0, height - 1)

    traj_maps_e_ = traj_maps_e.reshape(batch_size * t_frames, 2, height, width)
    xy0_ = xy0.reshape(batch_size, 1, n_points, 2).repeat(1, t_frames, 1, 1).reshape(batch_size * t_frames, n_points, 1, 2)
    trajs_e_ = utils.samp.bilinear_sampler(traj_maps_e_, xy0_)
    trajs_e = trajs_e_.reshape(batch_size, t_frames, 2, n_points).permute(0, 1, 3, 2)

    xy0_windows = xy0.reshape(batch_size, 1, n_points, 2).repeat(1, window_len, 1, 1).reshape(batch_size * window_len, n_points, 1, 2)

    coord_predictions = []
    assert batch_size == 1
    for flow_pred_list in all_flow_preds:
        current_preds = []
        for flow_pred in flow_pred_list:
            traj_map = flow_pred + grid_xy
            traj_map_ = traj_map.reshape(batch_size * window_len, 2, height, width)
            traj_e_ = utils.samp.bilinear_sampler(traj_map_, xy0_windows)
            traj_e = traj_e_.reshape(batch_size, window_len, 2, n_points).permute(0, 1, 3, 2)
            current_preds.append(traj_e)
        coord_predictions.append(current_preds)

    x0, y0 = xy0[0, :, 0], xy0[0, :, 1]
    x0 = torch.clamp(x0, 0, width - 1).round().long()
    y0 = torch.clamp(y0, 0, height - 1).round().long()
    vis_predictions = []
    confidence_predictions = []
    for visconf_pred_list in all_visconf_preds:
        vp_list = []
        cp_list = []
        for visconf_pred in visconf_pred_list:
            gathered = visconf_pred[:, :, :, y0, x0]
            vp_list.append(gathered[:, :, 0])
            cp_list.append(gathered[:, :, 1])
        vis_predictions.append(vp_list)
        confidence_predictions.append(cp_list)

    vis_gts = []
    invis_gts = []
    traj_gts = []
    valids_gts = []
    for ind in range(0, t_frames - window_len // 2, window_len // 2):
        vis_gts.append(vis_g[:, ind : ind + window_len])
        invis_gts.append(1 - vis_g[:, ind : ind + window_len])
        traj_gts.append(trajs_g[:, ind : ind + window_len, :, :2])
        valids_gts.append(valids[:, ind : ind + window_len])

    seq_loss_visible = utils.loss.sequence_loss(
        coord_predictions,
        traj_gts,
        valids_gts,
        vis=vis_gts,
        gamma=0.8,
        use_huber_loss=args.use_huber_loss,
        loss_only_for_visible=True,
    )
    confidence_loss = utils.loss.sequence_prob_loss(
        coord_predictions,
        confidence_predictions,
        traj_gts,
        vis_gts,
    )
    vis_loss = utils.loss.sequence_BCE_loss(vis_predictions, vis_gts)
    seq_loss_invisible = utils.loss.sequence_loss(
        coord_predictions,
        traj_gts,
        valids_gts,
        vis=invis_gts,
        gamma=0.8,
        use_huber_loss=args.use_huber_loss,
        loss_only_for_visible=True,
    )

    total_loss = (
        seq_loss_visible.mean() * 0.05
        + seq_loss_invisible.mean() * 0.01
        + vis_loss.mean()
        + confidence_loss.mean()
    )

    loss_3d_vel = None
    if args.lambda_3d_vel_loss > 0.0 and trajs3d_g is not None and trajs3d_valids is not None:
        loss_3d_vel = compute_3d_velocity_loss(
            trajs_e,
            trajs_g,
            valids,
            vis_g,
            trajs3d_g,
            trajs3d_valids,
            alpha=args.motion_weight_alpha,
            min_weight=args.motion_weight_min,
            max_weight=args.motion_weight_max,
        )
        if loss_3d_vel is not None:
            total_loss = total_loss + args.lambda_3d_vel_loss * loss_3d_vel

    metrics = {}
    if sw is not None and sw.save_scalar:
        metrics["dname"] = dname[0]
        metrics["seq_loss_visible"] = seq_loss_visible.mean().item()
        metrics["seq_loss_invisible"] = seq_loss_invisible.mean().item()
        metrics["vis_loss"] = vis_loss.item()
        metrics["conf_loss"] = confidence_loss.mean().item()
        metrics["total_loss"] = total_loss.item()
        if loss_3d_vel is not None:
            metrics["loss_3d_vel"] = loss_3d_vel.item()

        sx_ = (width - 1) / 255.0
        sy_ = (height - 1) / 255.0
        sc_py = np.array([sx_, sy_]).reshape([1, 1, 1, 2])
        sc_pt = torch.from_numpy(sc_py).float().to(device)
        d_sum = 0.0
        for thr in [1, 2, 4, 8, 16]:
            d_ = (torch.norm(trajs_e / sc_pt - trajs_g / sc_pt, dim=-1) < thr).float().mean().item()
            d_sum += d_
            metrics[f"d_{thr}"] = d_
        metrics["d_avg"] = d_sum / 5.0

    if sw is not None and sw.save_this:
        prep_rgbs = utils.basic.normalize(rgbs[0:1]) - 0.5
        sw.summ_rgb("0_inputs/rgb0", prep_rgbs[:, 0], frame_str=dname[0])
        inds = np.random.choice(trajs_g.shape[2], min(1024, trajs_g.shape[2]), replace=False)
        sw.summ_traj2ds_on_rgb(
            "0_inputs/trajs_g_on_rgb0",
            trajs_g[0:1, :, inds],
            prep_rgbs[:, 0],
            cmap="winter",
            linewidth=1,
        )
        out = utils.improc.preprocess_color(
            sw.summ_traj2ds_on_rgb(
                "",
                trajs_g[0:1, :, inds],
                prep_rgbs[:, 0],
                cmap="winter",
                linewidth=1,
                only_return=True,
            )
        )
        sw.summ_traj2ds_on_rgb(
            "2_outputs/trajs_e_on_g",
            trajs_e[0:1, :, inds],
            out,
            cmap="spring",
            linewidth=1,
        )

    return total_loss, metrics


def freeze_encoder(model):
    frozen_count = 0
    for name, param in model.named_parameters():
        if any(key in name for key in ["cnn", "fnet", "cnet", "dot_conv"]):
            param.requires_grad = False
            frozen_count += 1
    print(f"Froze {frozen_count} encoder parameters")


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True
    print("Unfroze all parameters")


def run(model, args):
    fabric = Fabric(
        devices="auto",
        num_nodes=1,
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        accelerator="cuda",
        precision="bf16-mixed" if args.mixed_precision else "32-true",
    )
    fabric.launch()

    def seed_everything(seed):
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed + worker_id)
        random.seed(worker_seed + worker_id)

    seed = int.from_bytes(os.urandom(4), byteorder="big")
    seed_everything(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)

    batch_all = args.batch_size * max(torch.cuda.device_count(), 1)
    model_name = "%d" % batch_all
    if args.model_version == 'v2':
        model_name += 'v2'
    if args.use_augs:
        model_name += "A"
    model_name += "i%d" % args.inference_iters
    if args.use_global_init:
        model_name += "g"
    model_name += "_%s" % utils.basic.get_lr_str(args.lr)
    if args.mixed_precision:
        model_name += "m"
    if args.freeze_encoder:
        model_name += "f"
    model_name += "_%s" % args.exp
    model_name += "_" + datetime.datetime.now().strftime("%M%S")
    print("model_name", model_name)

    save_dir = "%s/%s" % (args.ckpt_dir, model_name)
    model.cuda()

    if not args.resume_ckpt:
        load_pretrained_weights_ddp(fabric, model, args.ckpt_init, init_from_v1=args.init_from_v1)

    if args.freeze_encoder:
        freeze_encoder(model)
        if args.unfreeze_step > args.max_steps:
            print("Encoder frozen for entire run")
        else:
            print("Encoder frozen for first %d steps" % args.unfreeze_step)

    dataset, dataset_names, sampler = get_pore_dataset(
        args,
        crop_size=args.crop_size,
        n_points=args.traj_per_sample,
        seq_len=args.seq_len_data,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=generator if sampler is None else None,
        pin_memory=False,
        collate_fn=utils.data.collate_fn_train,
        drop_last=True,
    )
    dataloader = fabric.setup_dataloaders(dataloader, move_to_device=False)
    iterloader = iter(dataloader)
    print("len(dataloader)", len(dataloader))

    optimizer, scheduler = fetch_optimizer(args, model)

    start_step = 0
    if args.resume_ckpt:
        # OneCycleLR is tied to a fixed total-step budget; for resumed fine-tuning we keep the optimizer state
        # but continue with a constant LR to avoid scheduler step-count mismatches.
        start_step = load_resume_checkpoint(model, optimizer, scheduler=None, resume_ckpt=args.resume_ckpt)
        scheduler = None
        if fabric.global_rank == 0:
            print(f"resumed full training state from {args.resume_ckpt} at step {start_step}")
            print("disabled scheduler after resume; continuing with current optimizer lr")

    model, optimizer = fabric.setup(model, optimizer, move_to_device=False)
    model.train()

    if fabric.global_rank == 0:
        log_dir = "./logs_finetune"
        pools_t = {dname: create_pools() for dname in dataset_names}
        overpools_t = create_pools()
        writer_t = SummaryWriter(log_dir + "/" + model_name + "/t", max_queue=10, flush_secs=60)
    else:
        writer_t = None

    global_step = start_step
    while global_step < args.max_steps:
        global_step += 1

        if args.freeze_encoder and global_step == args.unfreeze_step:
            raw_model = model.module if hasattr(model, "module") else model
            unfreeze_all(raw_model)
            optimizer, scheduler = fetch_optimizer(args, raw_model)
            model, optimizer = fabric.setup(raw_model, optimizer, move_to_device=False)

        start_time = time.time()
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

        gotit = [False] * args.batch_size
        while not all(gotit):
            try:
                batch = next(iterloader)
            except StopIteration:
                iterloader = iter(dataloader)
                batch = next(iterloader)
            batch, gotit = batch

        read_time = time.time() - start_time
        utils.data.dataclass_to_cuda_(batch)
        total_loss, metrics = forward_batch_sparse(batch, model, args, sw_t, args.inference_iters)
        forward_time = time.time() - start_time
        fabric.barrier()

        backward_start = time.time()
        if metrics is not None:
            if fabric.global_rank == 0 and sw_t.save_scalar:
                sw_t.summ_scalar("_/current_lr", optimizer.param_groups[-1]["lr"])
                sw_t.summ_scalar("total_loss", metrics["total_loss"])

                dname = metrics["dname"]
                if dname in dataset_names:
                    for key in list(pools_t[dname].keys()):
                        if key in metrics:
                            pools_t[dname][key].update([metrics[key]])
                            overpools_t[key].update([metrics[key]])
                for key in list(overpools_t.keys()):
                    for dataset_name in dataset_names:
                        sw_t.summ_scalar(f"{dataset_name}/{key}", pools_t[dataset_name][key].mean())
                    sw_t.summ_scalar(f"_/{key}", overpools_t[key].mean())

            fabric.backward(total_loss)
            fabric.clip_gradients(model, optimizer, max_norm=1.0, norm_type=2, error_if_nonfinite=False)
            optimizer.step()
            if args.use_scheduler and scheduler is not None:
                scheduler.step()

        backward_time = time.time() - backward_start
        fabric.barrier()

        iter_time = forward_time + backward_time
        if global_step % args.save_freq == 0 and fabric.global_rank == 0:
            raw_model = model.module if hasattr(model, "module") else model
            utils.saveload.save(save_dir, raw_model, optimizer, scheduler, global_step, keep_latest=args.keep_latest)

        info_str = "%s; step %06d/%d; rtime %.2f; itime %.2f" % (
            model_name,
            global_step,
            args.max_steps,
            read_time,
            iter_time,
        )
        if fabric.global_rank == 0 and overpools_t["total_loss"].have_min_size():
            info_str += "; loss_t %.2f; d_avg %.1f" % (
                overpools_t["total_loss"].mean(),
                overpools_t["d_avg"].mean() * 100.0,
            )
        info_str += "; (rank %d)" % fabric.global_rank
        print(info_str)

    print("done!")
    if fabric.global_rank == 0:
        writer_t.close()


def validate_args(args):
    roots = []
    if args.data_dirs:
        roots = [os.path.abspath(p) for p in parse_csv_arg(args.data_dirs, str)]
    elif args.data_dir:
        roots = [os.path.abspath(args.data_dir)]
    else:
        raise ValueError('需要指定 --data_dir 或 --data_dirs')

    for data_dir in roots:
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"训练数据目录不存在: {data_dir}\n"
                "请先运行 prepare_poretrack3d_data.py 生成短轨迹训练样本。"
            )

    if args.data_dirs and args.dataset_root_probs:
        probs = parse_csv_arg(args.dataset_root_probs, float)
        if len(probs) != len(roots):
            raise ValueError('dataset_root_probs 数量必须和 data_dirs 一致')

    if args.resume_ckpt and not os.path.isfile(args.resume_ckpt):
        raise FileNotFoundError(f"resume_ckpt 不存在: {args.resume_ckpt}")
    if args.model_version == 'v2' and not os.path.isfile(args.dino_ckpt_path):
        raise FileNotFoundError(f"dino_ckpt_path 不存在: {args.dino_ckpt_path}")

    step = args.seqlen // 2
    if args.seq_len_data < args.seqlen:
        raise ValueError("seq_len_data 必须 >= seqlen")
    if step <= 0 or (args.seq_len_data - args.seqlen) % step != 0:
        raise ValueError("seq_len_data 需要和 AllTracker 的 16 帧窗口对齐，例如 16/24/32")
    if args.batch_size != 1:
        print("注意: 当前微调脚本默认按 batch_size=1 调优。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AllTracker PoreTrack3D 微调")

    parser.add_argument("--exp", default="pore_finetune", help="实验名称")
    parser.add_argument("--ckpt_init", type=str, default="", help="预训练权重路径，空=自动下载官方权重")
    parser.add_argument("--resume_ckpt", type=str, default="", help="完整恢复训练状态的 checkpoint 路径，优先于 ckpt_init")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    parser.add_argument("--data_dir", type=str, default="", help="单个训练数据目录")
    parser.add_argument("--data_dirs", type=str, default="", help="逗号分隔的多个训练数据目录")
    parser.add_argument("--dataset_root_probs", type=str, default="", help="与 data_dirs 对应的采样概率，例如 0.9,0.1")

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", default=False, action="store_true")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wdecay", type=float, default=0.0005)
    parser.add_argument("--max_steps", type=int, default=15000, help="小数据微调建议 10k-30k")
    parser.add_argument("--use_scheduler", default=True)

    parser.add_argument("--seq_len_data", type=int, default=16, help="每个训练样本的帧数")
    parser.add_argument("--crop_size", nargs="+", default=[384, 512], help="裁剪尺寸 [H, W]")
    parser.add_argument("--traj_per_sample", type=int, default=128, help="每个样本采样的查询点数")
    parser.add_argument("--traj_max_factor", type=int, default=2, help="内部点数上限倍数")
    parser.add_argument("--use_augs", default=True)
    parser.add_argument("--no_augs", dest="use_augs", action="store_false")
    parser.add_argument("--random_seq_len", default=False, action="store_true")
    parser.add_argument("--use_huber_loss", default=False, action="store_true")
    parser.add_argument("--lambda_3d_vel_loss", type=float, default=0.0, help="3D-aware 2D velocity loss 权重")
    parser.add_argument("--motion_weight_alpha", type=float, default=0.5, help="3D 运动权重强度")
    parser.add_argument("--motion_weight_min", type=float, default=0.5, help="3D 运动权重下界")
    parser.add_argument("--motion_weight_max", type=float, default=1.5, help="3D 运动权重上界")

    parser.add_argument("--jitter_radius", type=float, default=2.0, help="在 GT 点周围抖动生成更多查询点")
    parser.add_argument("--jitter_copies", type=int, default=24, help="每个 GT 点生成多少个抖动副本")
    parser.add_argument("--min_tracks", type=int, default=1, help="每个样本最少保留多少条原始轨迹")
    parser.add_argument("--min_valid_frames", type=int, default=2, help="每条轨迹至少有效多少帧")

    parser.add_argument("--freeze_encoder", default=False, action="store_true")
    parser.add_argument("--unfreeze_step", type=int, default=999999, help="若 <= max_steps，则在该步解冻编码器；默认整个 run 保持冻结")

    parser.add_argument("--model_version", type=str, default="v1", choices=["v1", "v2"], help="选择 AllTracker V1 或 V2")
    parser.add_argument("--init_from_v1", default=False, action="store_true", help="在 V2 中只加载 V1 兼容头部权重")
    parser.add_argument("--dino_ckpt_path", type=str, default="/media/alltracker/pretrained/dinov2_vitb14_reg4_pretrain.pth", help="V2 使用的 DINOv2 权重路径")
    parser.add_argument("--freeze_dino", dest="freeze_dino", default=True, action="store_true", help="V2 中冻结 DINO backbone")
    parser.add_argument("--no_freeze_dino", dest="freeze_dino", action="store_false", help="V2 中不冻结 DINO backbone")

    parser.add_argument("--seqlen", type=int, default=16, help="模型 window_len")
    parser.add_argument("--inference_iters", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hdim", type=int, default=128)
    parser.add_argument("--use_global_init", default=False, action="store_true", help="启用 global correlation softmax warm-start (A1)")

    parser.add_argument("--save_freq", type=int, default=2000)
    parser.add_argument("--keep_latest", type=int, default=10, help="最多保留多少个最近 checkpoint")
    parser.add_argument("--log_freq", type=int, default=500)

    args = parser.parse_args()
    args.crop_size = (int(args.crop_size[0]), int(args.crop_size[1]))
    validate_args(args)

    if args.model_version == 'v2':
        from nets.alltracker_v2 import NetV2
        model = NetV2(
            args.seqlen,
            dim=args.dim,
            hdim=args.hdim,
            use_global_init=args.use_global_init,
            dino_ckpt_path=args.dino_ckpt_path,
            freeze_dino=args.freeze_dino,
        )
    else:
        from nets.alltracker import Net
        model = Net(args.seqlen, dim=args.dim, hdim=args.hdim, use_global_init=args.use_global_init)

    print("=" * 60)
    print("AllTracker PoreTrack3D 微调")
    print("=" * 60)
    print(f"数据目录: {args.data_dir}")
    print(f"学习率: {args.lr}")
    print(f"训练步数: {args.max_steps}")
    print(f"短轨迹长度: {args.seq_len_data}")
    print(f"模型版本: {args.model_version}")
    print(f"冻结编码器: {args.freeze_encoder}")
    print(f"Global warm-start: {args.use_global_init}")
    if args.model_version == 'v2':
        print(f"DINO 权重: {args.dino_ckpt_path}")
        print(f"V1 partial init: {args.init_from_v1}")
    print(f"混合精度: {args.mixed_precision}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print("=" * 60)

    run(model, args)
