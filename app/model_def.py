from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def _add_profile_buffers(module: nn.Module) -> None:
    if "total_ops" not in module._buffers:
        module.register_buffer("total_ops", torch.zeros(1, dtype=torch.float64), persistent=True)
    if "total_params" not in module._buffers:
        module.register_buffer("total_params", torch.zeros(1, dtype=torch.float64), persistent=True)


class BasicConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)
        _add_profile_buffers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RFBModified(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.branch0 = nn.Sequential(BasicConv(in_ch, out_ch, 1))
        self.branch1 = nn.Sequential(
            BasicConv(in_ch, out_ch, 1),
            BasicConv(out_ch, out_ch, (1, 3), padding=(0, 1)),
            BasicConv(out_ch, out_ch, (3, 1), padding=(1, 0)),
            BasicConv(out_ch, out_ch, 3, padding=3, dilation=3),
        )
        self.branch2 = nn.Sequential(
            BasicConv(in_ch, out_ch, 1),
            BasicConv(out_ch, out_ch, (1, 5), padding=(0, 2)),
            BasicConv(out_ch, out_ch, (5, 1), padding=(2, 0)),
            BasicConv(out_ch, out_ch, 3, padding=5, dilation=5),
        )
        self.branch3 = nn.Sequential(
            BasicConv(in_ch, out_ch, 1),
            BasicConv(out_ch, out_ch, (1, 7), padding=(0, 3)),
            BasicConv(out_ch, out_ch, (7, 1), padding=(3, 0)),
            BasicConv(out_ch, out_ch, 3, padding=7, dilation=7),
        )
        self.conv_cat = BasicConv(out_ch * 4, out_ch, 3, padding=1)
        self.conv_res = BasicConv(in_ch, out_ch, 1)
        self.relu = nn.ReLU(inplace=True)
        _add_profile_buffers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cat = torch.cat(
            (self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)),
            dim=1,
        )
        return self.relu(self.conv_cat(x_cat) + self.conv_res(x))


class AggregationCPD(nn.Module):
    def __init__(self, ch: int = 64) -> None:
        super().__init__()
        self.c1 = BasicConv(ch, ch, 3, padding=1)
        self.c2 = BasicConv(ch, ch, 3, padding=1)
        self.c3 = BasicConv(ch, ch, 3, padding=1)
        self.c4 = BasicConv(ch * 2, ch * 2, 3, padding=1)
        self.c5 = BasicConv(ch, ch, 3, padding=1)
        self.cc2 = BasicConv(ch * 2, ch * 2, 3, padding=1)
        self.cc3 = BasicConv(ch * 4, ch * 4, 3, padding=1)
        self.out = BasicConv(ch * 4, ch, 3, padding=1)
        _add_profile_buffers(self)

    @staticmethod
    def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
        x1u = self._resize_like(x1, x2)
        x2_1 = self.c1(x1u) * x2

        x2_1u = self._resize_like(x2_1, x3)
        x3_1 = self.c2(x2_1u) * x3

        x2_2 = self.cc2(torch.cat((x2_1, self.c3(x1u)), dim=1))
        x2_2u = self._resize_like(x2_2, x3)

        x3_2 = torch.cat(
            (
                x3_1,
                self.c4(x2_2u),
                self.c5(self._resize_like(x1, x3)),
            ),
            dim=1,
        )
        return self.out(self.cc3(x3_2))


class ChannelAttention(nn.Module):
    def __init__(self, in_planes: int, ratio: int = 16) -> None:
        super().__init__()
        hidden = max(in_planes // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        _add_profile_buffers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        _add_profile_buffers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat((avg_out, max_out), dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int, ratio: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, ratio=ratio)
        self.sa = SpatialAttention(kernel_size=kernel_size)
        _add_profile_buffers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


class SwinV2EDLBoundarySeg(nn.Module):
    def __init__(
        self,
        encoder_name: str = "swinv2_base_window16_256",
        img_size: int = 256,
        mid_ch: int = 64,
        dropout_p: float = 0.20,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.encoder_name = encoder_name
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=False,
            features_only=True,
            out_indices=(1, 2, 3),
            img_size=img_size,
        )
        try:
            channels = list(self.encoder.feature_info.channels())
        except Exception:
            channels = [192, 384, 768]

        self.rfb1 = RFBModified(channels[0], mid_ch)
        self.rfb2 = RFBModified(channels[1], mid_ch)
        self.rfb3 = RFBModified(channels[2], mid_ch)
        self.agg = AggregationCPD(mid_ch)
        self.low = nn.Sequential(
            nn.Conv2d(3, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.refine = nn.Sequential(
            BasicConv(mid_ch * 2, mid_ch, 3, padding=1),
            BasicConv(mid_ch, mid_ch, 3, padding=1),
        )
        self.cbam = CBAM(mid_ch)
        self.drop_refine = nn.Dropout2d(dropout_p)
        self.drop_head = nn.Dropout2d(dropout_p)
        _add_profile_buffers(self.drop_refine)
        _add_profile_buffers(self.drop_head)

        self.head_aux1 = nn.Conv2d(mid_ch, 2, 1)
        self.head_aux2 = nn.Conv2d(mid_ch, 2, 1)
        self.head_bnd = nn.Conv2d(mid_ch, 1, 1)
        self.head_main = nn.Conv2d(mid_ch, 2, 1)
        _add_profile_buffers(self)

    @staticmethod
    def _nchw(feature: torch.Tensor, expected_channels: int) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError(f"Expected 4D feature map, got shape {tuple(feature.shape)}")
        if feature.shape[1] == expected_channels:
            return feature
        if feature.shape[-1] == expected_channels:
            return feature.permute(0, 3, 1, 2).contiguous()
        return feature

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.encoder(x)
        f1 = self._nchw(feats[0], self.rfb1.conv_res.net[0].in_channels)
        f2 = self._nchw(feats[1], self.rfb2.conv_res.net[0].in_channels)
        f3 = self._nchw(feats[2], self.rfb3.conv_res.net[0].in_channels)

        r1 = self.rfb1(f1)
        r2 = self.rfb2(f2)
        r3 = self.rfb3(f3)
        agg = self.agg(r3, r2, r1)
        low = self.low(x)
        if low.shape[-2:] != agg.shape[-2:]:
            low = F.interpolate(low, size=agg.shape[-2:], mode="bilinear", align_corners=False)
        refined = self.refine(torch.cat((agg, low), dim=1))
        refined = self.cbam(refined)
        refined = self.drop_refine(refined)
        head_features = self.drop_head(refined)

        main = self.head_main(head_features)
        aux1 = self.head_aux1(agg)
        aux2 = self.head_aux2(r1)
        bnd = self.head_bnd(refined)
        main = F.interpolate(main, size=x.shape[-2:], mode="bilinear", align_corners=False)
        aux1 = F.interpolate(aux1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        aux2 = F.interpolate(aux2, size=x.shape[-2:], mode="bilinear", align_corners=False)
        bnd = F.interpolate(bnd, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return main, aux1, aux2, bnd


def infer_encoder_name_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    fallback: str = "swinv2_tiny_window16_256",
) -> str:
    """Infer the SwinV2 variant from saved RFB input-channel shapes."""

    key = "rfb1.branch0.0.net.0.weight"
    weight = state_dict.get(key)
    if weight is None or weight.ndim < 2:
        return fallback
    in_channels = int(weight.shape[1])
    if in_channels == 192:
        return "swinv2_tiny_window16_256"
    if in_channels == 256:
        return "swinv2_base_window16_256"
    return fallback


def build_model(
    encoder_name: str = "swinv2_base_window16_256",
    img_size: int = 256,
    mid_ch: int = 64,
    dropout_p: float = 0.20,
) -> SwinV2EDLBoundarySeg:
    return SwinV2EDLBoundarySeg(
        encoder_name=encoder_name,
        img_size=img_size,
        mid_ch=mid_ch,
        dropout_p=dropout_p,
    )
