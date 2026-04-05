import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def custom_interpolate(
    x: torch.Tensor,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        if scale_factor is None:
            raise ValueError("Either size or scale_factor must be provided")
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.activation = activation
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True, align_corners: bool = True) -> None:
        super().__init__()
        self.has_residual = has_residual
        self.align_corners = align_corners
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        if has_residual:
            self.res_unit1 = ResidualConvUnit(features, nn.ReLU(inplace=True))
        self.res_unit2 = ResidualConvUnit(features, nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, size: tuple[int, int] | None = None) -> torch.Tensor:
        if self.has_residual and residual is not None:
            x = x + self.res_unit1(residual)
        x = self.res_unit2(x)
        if size is None:
            x = custom_interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=self.align_corners)
        else:
            x = custom_interpolate(x, size=size, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(x)


def _make_fusion_block(features: int, has_residual: bool = True) -> nn.Module:
    return FeatureFusionBlock(features, has_residual=has_residual, align_corners=True)


def _make_scratch(in_shape: Sequence[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    return scratch


class SimpleDPTHead(nn.Module):
    """A more faithful MegaFlow-style DPT fusion head for 4 ViT intermediate layers."""

    def __init__(
        self,
        dim_in: int = 768,
        dim_out: int = 256,
        out_channels: Iterable[int] = (256, 512, 1024, 1024),
        use_pos_embed: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = list(out_channels)
        if len(self.out_channels) != 4:
            raise ValueError(f"Expected 4 out_channels, got {len(self.out_channels)}")
        self.use_pos_embed = use_pos_embed
        self.token_norm = nn.LayerNorm(dim_in)

        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0) for oc in self.out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(self.out_channels[0], self.out_channels[0], kernel_size=2, stride=2, padding=0),
                nn.ConvTranspose2d(self.out_channels[1], self.out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(self.out_channels[3], self.out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )

        self.scratch = _make_scratch(self.out_channels, dim_out)
        self.scratch.refinenet1 = _make_fusion_block(dim_out)
        self.scratch.refinenet2 = _make_fusion_block(dim_out)
        self.scratch.refinenet3 = _make_fusion_block(dim_out)
        self.scratch.refinenet4 = _make_fusion_block(dim_out, has_residual=False)
        self.scratch.output_conv1 = nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1)

    def _apply_pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_pos_embed:
            return x
        _, c, h, w = x.shape
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype),
            indexing='ij',
        )
        pos = torch.stack([xs, ys], dim=0).unsqueeze(0)
        repeats = math.ceil(c / 2)
        pos = pos.repeat(1, repeats, 1, 1)[:, :c]
        return x + 0.1 * pos

    def forward(self, features: list[torch.Tensor], target_size: tuple[int, int]) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError(f"Expected 4 intermediate features, got {len(features)}")

        processed = []
        for feat, project, resize in zip(features, self.projects, self.resize_layers):
            if feat.ndim != 4:
                raise ValueError(f"Expected BCHW features, got shape {tuple(feat.shape)}")
            x = feat.permute(0, 2, 3, 1)
            x = self.token_norm(x)
            x = x.permute(0, 3, 1, 2).contiguous()
            x = project(x)
            x = self._apply_pos_embed(x)
            x = resize(x)
            processed.append(x)

        layer_1 = self.scratch.layer1_rn(processed[0])
        layer_2 = self.scratch.layer2_rn(processed[1])
        layer_3 = self.scratch.layer3_rn(processed[2])
        layer_4 = self.scratch.layer4_rn(processed[3])

        out = self.scratch.refinenet4(layer_4, size=layer_3.shape[-2:])
        out = self.scratch.refinenet3(out, layer_3, size=layer_2.shape[-2:])
        out = self.scratch.refinenet2(out, layer_2, size=layer_1.shape[-2:])
        out = self.scratch.refinenet1(out, layer_1, size=target_size)
        return self.scratch.output_conv1(out)
