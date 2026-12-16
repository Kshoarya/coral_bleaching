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


class ResidualCBAM(nn.Module):
    """CBAM with a learned skip:  out = x + gamma * (CBAM(x) - x),  gamma starts at 0.

    At initialisation the module is an exact identity, so the pretrained features are untouched; training decides
    how much attention to apply. Used for CBAM *inside* the backbone (attention="cbam_multi")."""

    def __init__(self, c, r=8, k=7):
        super().__init__()
        self.cbam = CBAM(c, r, k)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gamma * (self.cbam(x) - x)


# Stage outputs that get a ResidualCBAM for attention="cbam_multi" (28x28, 14x14 and 7x7 resolution at 224 input).
MULTI_STAGES = {"mobilenetv3": ["blocks.2", "blocks.4", "blocks.5"],      # 40, 112, 160 channels
                "resnet": ["layer2", "layer3", "layer4"]}                 # 512, 1024, 2048 channels


class CoralNet(nn.Module):
    """attention: none | se | cbam (one module after the backbone) | cbam_multi (residual CBAM after 3 stages)."""

    def __init__(self, backbone="resnet50", num_classes=2, attention="cbam", pretrained=True, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        self.inserted = []                       # attention modules placed inside the backbone (cbam_multi)
        if attention == "cbam_multi":
            self._insert_stage_attention(backbone)
        self.backbone.eval()
        with torch.no_grad():
            c = self.backbone.forward_features(torch.zeros(1, 3, 224, 224)).shape[1]
        self.backbone.train()
        self.attention = {"cbam": CBAM, "se": SE}.get(attention, lambda c: nn.Identity())(c)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.BatchNorm1d(c),
                                  nn.Dropout(dropout), nn.Linear(c, num_classes))
        self.feature_layer = nn.Identity()       # hook point for Grad-CAM (after attention)

    def _insert_stage_attention(self, backbone):
        family = next((f for f in MULTI_STAGES if backbone.startswith(f)), None)
        if family is None:
            raise ValueError(f"cbam_multi has no stage list for backbone '{backbone}'")
        names = MULTI_STAGES[family]
        chans = {}
        hooks = [self.backbone.get_submodule(n).register_forward_hook(
            lambda m, i, o, n=n: chans.__setitem__(n, o.shape[1])) for n in names]
        self.backbone.eval()
        with torch.no_grad():
            self.backbone.forward_features(torch.zeros(1, 3, 224, 224))
        for h in hooks:
            h.remove()
        for n in names:
            parent_name, _, child = n.rpartition(".")
            parent = self.backbone.get_submodule(parent_name) if parent_name else self.backbone
            att = ResidualCBAM(chans[n])
            setattr(parent, child, nn.Sequential(getattr(parent, child), att))
            self.inserted.append(att)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        return self.head(self.feature_layer(self.attention(f)))

    def cam_layers(self):
        """Layer whose activations/gradients Grad-CAM uses: the final feature map, after attention."""
        return [self.feature_layer]

    def _attention_param_ids(self):
        return {id(p) for m in self.inserted for p in m.parameters()}

    def param_groups(self, lr_backbone, lr_head):
        """New layers (attention anywhere + head) get lr_head; pretrained backbone weights get lr_backbone."""
        att = self._attention_param_ids()
        backbone = [p for p in self.backbone.parameters() if id(p) not in att]
        head = ([p for m in self.inserted for p in m.parameters()] + list(self.attention.parameters())
                + list(self.head.parameters()))
        return [{"params": backbone, "lr": lr_backbone}, {"params": head, "lr": lr_head}]

    def freeze_backbone(self, frozen=True):
        """Freezes the pretrained weights only; inserted attention modules always train."""
        att = self._attention_param_ids()
        for p in self.backbone.parameters():
            p.requires_grad = (not frozen) or id(p) in att
