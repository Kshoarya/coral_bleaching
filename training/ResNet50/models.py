"""
Role B — Step 4: Model definition.
ResNet50 backbone (timm, ImageNet-pretrained) + CBAM attention + classification head.

Pipeline: image -> ResNet50 backbone -> CBAM -> global average pool -> dropout -> linear -> logits
"""

import torch
import torch.nn as nn
import timm


class ChannelAttention(nn.Module):
    """CBAM channel attention: learns which FEATURE CHANNELS matter.

    Squeezes the feature map with both avg-pool and max-pool, runs each
    through a shared small MLP, sums them, and squashes to a per-channel
    weight in [0, 1].
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        weights = self.sigmoid(avg_out + max_out)  # (B, C, 1, 1)
        return x * weights


class SpatialAttention(nn.Module):
    """CBAM spatial attention: learns WHICH REGIONS of the image matter.

    Pools across the channel dimension (avg + max), concatenates the two
    single-channel maps, and runs a conv to produce one weight per
    spatial location in [0, 1].
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        weights = self.sigmoid(self.conv(combined))      # (B, 1, H, W)
        return x * weights


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018).

    Applies channel attention first, then spatial attention, on the
    backbone's final feature map. This is also the layer Grad-CAM should
    hook into (the output of this module) — it is where the network has
    already learned to look at coral regions specifically.
    """

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class CoralClassifier(nn.Module):
    """ResNet50 (or another timm backbone) + optional CBAM + classification head.

    Args:
        backbone_name: any timm backbone name, e.g. "resnet50".
        num_classes: 2 for healthy (0) vs bleached (1).
        use_cbam: toggle CBAM on/off — needed for the required "with vs
            without CBAM" comparison runs.
        dropout: dropout before the final linear layer.
        pretrained: load ImageNet weights (should be True unless testing).
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        num_classes: int = 2,
        use_cbam: bool = True,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_cbam = use_cbam

        # features_only=True gives us the feature map before any pooling,
        # which is what CBAM and Grad-CAM both need to operate on.
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, features_only=True, out_indices=(-1,)
        )
        feat_channels = self.backbone.feature_info.channels()[-1]  # 2048 for resnet50

        self.cbam = CBAM(feat_channels) if use_cbam else nn.Identity()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat_channels, num_classes)

        self._feat_channels = feat_channels

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze/unfreeze the backbone. CBAM + head are always trainable."""
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feat = self.backbone(x)[-1]       # (B, 2048, 7, 7) for 224x224 input
        feat = self.cbam(feat)            # same shape, re-weighted -- Grad-CAM hooks here
        pooled = self.pool(feat).flatten(1)  # (B, 2048)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)  # (B, num_classes)
        if return_features:
            return logits, feat
        return logits

    @property
    def gradcam_layer_name(self) -> str:
        """Name to hand the Lead for Grad-CAM: the feature map AFTER CBAM."""
        return "cbam" if self.use_cbam else "backbone"


def load_model(path: str, map_location: str = "cpu") -> CoralClassifier:
    """Load a saved checkpoint produced by train.py's save step.

    Checkpoint format: {"state_dict": ..., "config": {backbone_name, use_cbam,
    dropout, num_classes}}.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ckpt["config"]
    model = CoralClassifier(
        backbone_name=cfg.get("backbone_name", "resnet50"),
        num_classes=cfg.get("num_classes", 2),
        use_cbam=cfg.get("use_cbam", True),
        dropout=cfg.get("dropout", 0.3),
        pretrained=False,  # we're loading trained weights, no need to re-download ImageNet
    )
    model.load_state_dict(ckpt["state_dict"])
    return model


def count_params_and_size(model: nn.Module):
    """Returns (num_params, size_in_mb) — for the size/speed table (step 16)."""
    num_params = sum(p.numel() for p in model.parameters())
    size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    size_mb = size_bytes / (1024 ** 2)
    return num_params, size_mb


if __name__ == "__main__":
    # Quick smoke test: does a forward pass run and produce the right shape?
    model = CoralClassifier(use_cbam=True, pretrained=False)
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    n_params, size_mb = count_params_and_size(model)
    print("output shape:", out.shape)                 # expect (4, 2)
    print("gradcam layer:", model.gradcam_layer_name)
    print(f"params: {n_params:,}  size: {size_mb:.2f} MB")
