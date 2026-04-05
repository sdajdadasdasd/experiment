import math
from pathlib import Path

import torch
import torch.nn.functional as F

from nets.alltracker import Net
from nets.dinov2_layers.vision_transformer import vit_base
from nets.dpt_head import SimpleDPTHead


class NetV2(Net):
    DEFAULT_DINO_CKPT = str(Path(__file__).resolve().parent.parent / 'pretrained' / 'dinov2_vitb14_reg4_pretrain.pth')

    def __init__(
        self,
        seqlen,
        dino_ckpt_path: str | None = None,
        freeze_dino: bool = True,
        dino_chunk_size: int = 8,
        **kwargs,
    ):
        kwargs.setdefault('use_global_init', True)
        super().__init__(seqlen, **kwargs)

        if hasattr(self, 'cnn'):
            del self.cnn
        if hasattr(self, 'dot_conv'):
            del self.dot_conv
        if hasattr(self, 'fnet'):
            del self.fnet
        if hasattr(self, 'cnet'):
            del self.cnet

        self.dino_patch_size = 14
        self.dino_embed_dim = 768
        self.dino_num_register_tokens = 4
        self.dino_chunk_size = dino_chunk_size
        self.dino_intermediate_layers = [2, 5, 8, 11]

        self.dino = vit_base(
            patch_size=self.dino_patch_size,
            num_register_tokens=self.dino_num_register_tokens,
            img_size=518,
            init_values=1.0,
            block_chunks=0,
        )
        self.dpt_head = SimpleDPTHead(dim_in=self.dino_embed_dim, dim_out=self.dim * 2)

        ckpt_path = dino_ckpt_path or self.DEFAULT_DINO_CKPT
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f'DINO checkpoint not found: {ckpt_path}')
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.dino.load_state_dict(state_dict, strict=True)

        if freeze_dino:
            for p in self.dino.parameters():
                p.requires_grad = False
            self.dino.eval()

    def load_v1_compatible_state_dict(self, state_dict, verbose: bool = True):
        allowed_prefixes = (
            'update_block.',
            'flow_head.',
            'visconf_head.',
            'upsample_weight.',
            'time_emb',
        )
        filtered = {k: v for k, v in state_dict.items() if k.startswith(allowed_prefixes)}
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        if verbose:
            print(f'Loaded {len(filtered)} V1-compatible tensors into NetV2')
            print(f'Missing after partial load: {len(missing)}')
            print(f'Unexpected after partial load: {len(unexpected)}')
        return missing, unexpected

    def _extract_dino_features(self, images: torch.Tensor) -> list[torch.Tensor]:
        if self.training:
            self.dino.eval()
        with torch.no_grad():
            outputs = self.dino.get_intermediate_layers(
                images,
                n=self.dino_intermediate_layers,
                reshape=True,
                return_class_token=False,
                norm=True,
            )
        return list(outputs)

    def get_fmaps(self, images_, B, T, sw, is_training):
        _, _, H_pad, W_pad = images_.shape
        target_size = (H_pad // 8, W_pad // 8)

        device = images_.device
        if not is_training and device.type != 'cuda':
            images_ = images_.cuda()
            device = images_.device

        dino_h = math.ceil(H_pad / self.dino_patch_size) * self.dino_patch_size
        dino_w = math.ceil(W_pad / self.dino_patch_size) * self.dino_patch_size

        outputs = []
        chunk_size = self.dino_chunk_size if (T > self.dino_chunk_size) else T
        images = images_.reshape(B, T, 3, H_pad, W_pad)

        for t in range(0, T, chunk_size):
            chunk = images[:, t : t + chunk_size].reshape(-1, 3, H_pad, W_pad)
            chunk = F.interpolate(chunk, size=(dino_h, dino_w), mode='bilinear', align_corners=True)
            inter_feats = self._extract_dino_features(chunk)
            fused = self.dpt_head(inter_feats, target_size=target_size)
            outputs.append(fused)

        return torch.cat(outputs, dim=0)
