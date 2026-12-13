"""Backbone (timm, ImageNet-pretrained) + optional CBAM attention + classification head.

  backbone feature map -> [CBAM] -> global average pool -> BatchNorm -> Dropout -> Linear

Backbones used in the plan (timm names):
  resnet50, efficientnet_b0, densenet121, mobilenetv3_large_100   (+ convnext_tiny as a modern extra)
"""
import torch
import torch.nn as nn
import timm

BACKBONES = ["resnet50", "efficientnet_b0", "densenet121", "mobilenetv3_large_100", "convnext_tiny"]


class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // r, c, 1, bias=False))

    def forward(self, x):
        return torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True)))


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class CBAM(nn.Module):
    """Woo et al., ECCV 2018. Channel attention ('what') then spatial attention ('where')."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.ca, self.sa = ChannelAttention(c, r), SpatialAttention(k)
        self.last_spatial = None

    def forward(self, x):
        x = x * self.ca(x)
        s = self.sa(x)
        self.last_spatial = s.detach()           # kept for visualising the attention map
        return x * s


class SE(nn.Module):
    """Squeeze-and-excitation (Hu et al. 2018) - channel-only attention, for the ablation."""

    def __init__(self, c, r=16):
        super().__init__()
        self.ca = ChannelAttention(c, r)

    def forward(self, x):
        return x * self.ca(x)


class CoralNet(nn.Module):
    def __init__(self, backbone="resnet50", num_classes=2, attention="cbam", pretrained=True, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        self.backbone.eval()
        with torch.no_grad():
            c = self.backbone.forward_features(torch.zeros(1, 3, 224, 224)).shape[1]
        self.backbone.train()
        self.attention = {"cbam": CBAM, "se": SE}.get(attention, lambda c: nn.Identity())(c)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.BatchNorm1d(c),
                                  nn.Dropout(dropout), nn.Linear(c, num_classes))
        self.feature_layer = nn.Identity()       # hook point for Grad-CAM (after attention)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        return self.head(self.feature_layer(self.attention(f)))

    def cam_layers(self):
        """Layer whose activations/gradients Grad-CAM uses: the final feature map, after attention."""
        return [self.feature_layer]

    def param_groups(self, lr_backbone, lr_head):
        head = list(self.attention.parameters()) + list(self.head.parameters())
        return [{"params": self.backbone.parameters(), "lr": lr_backbone},
                {"params": head, "lr": lr_head}]

    def freeze_backbone(self, frozen=True):
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
