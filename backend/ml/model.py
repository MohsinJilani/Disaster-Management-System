"""Multi-Task Siamese U-Net architecture for joint structural, flood, and wildfire segmentation."""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double 3x3 convolution block with BatchNorm, ReLU, and spatial Dropout2d."""

    def __init__(self, in_c: int, out_c: int, dropout_rate: float = 0.2):
        """Initialize double-conv feature extractor.

        Args:
            in_c: Number of input feature channels.
            out_c: Number of output feature channels.
            dropout_rate: Spatial channel dropout probability between the two convolutions.
        """
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform tensor `(B, in_c, H, W)` -> `(B, out_c, H, W)`."""
        return self.conv(x)


class DecoderBlock(nn.Module):
    """Task-specific U-Net decoder branch reconstructing full spatial resolution via skip connections."""

    def __init__(self, num_classes: int):
        """Initialize 3-stage transposed-convolution decoder head.

        Args:
            num_classes: Output logit channels (4 for ordinal xBD damage, 1 for binary flood/fire).
        """
        super().__init__()
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.d3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.d2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d1 = ConvBlock(128, 64)
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(
        self,
        mb: torch.Tensor,
        x3: torch.Tensor,
        x2: torch.Tensor,
        x1: torch.Tensor
    ) -> torch.Tensor:
        """Decode bottleneck and encoder skip features into pixel logits.

        Args:
            mb: Bottleneck feature map `(B, 512, H/8, W/8)`.
            x3: Stage-3 encoder skip map `(B, 256, H/4, W/4)`.
            x2: Stage-2 encoder skip map `(B, 128, H/2, W/2)`.
            x1: Stage-1 encoder skip map `(B, 64, H, W)`.

        Returns:
            Raw segmentation logits of shape `(B, num_classes, H, W)`.
        """
        d3 = self.d3(torch.cat([self.up3(mb), x3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d3), x2], dim=1))
        d1 = self.d1(torch.cat([self.up1(d2), x1], dim=1))
        return self.final(d1)


class MultiHeadDisasterUNet(nn.Module):
    """6-channel shared-encoder U-Net with three decoupled hazard segmentation heads."""

    def __init__(self, in_channels: int = 6):
        """Initialize shared bi-temporal encoder (`[Pre-RGB | Post-RGB]`) and 3 task decoders.

        Args:
            in_channels: Input channel count (default 6: 3 pre-disaster RGB + 3 post-disaster RGB).
        """
        super().__init__()
        # Shared Encoder: extracts joint bi-temporal spatial representations across 4 scales
        self.e1 = ConvBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.e2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.e3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.b = ConvBlock(256, 512)

        # Decoupled Task Decoders: prevent gradient interference across distinct hazard label spaces
        self.damage_head = DecoderBlock(num_classes=4)  # Ordinal classes 0-3 (No/Minor/Major/Destroyed)
        self.flood_head = DecoderBlock(num_classes=1)   # Binary logit for flood water inundation
        self.fire_head = DecoderBlock(num_classes=1)    # Binary logit for wildfire burn scars / active flame

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass through shared encoder and all three hazard decoder heads.

        Args:
            x: Stacked bi-temporal tensor `(B, 6, H, W)` where `x[:, :3]` is pre-RGB
               (or duplicated post-RGB in post-only fallback mode) and `x[:, 3:]` is post-RGB.

        Returns:
            Dict mapping `'building'` -> `(B, 4, H, W)`, `'flood'` -> `(B, 1, H, W)`,
            and `'fire'` -> `(B, 1, H, W)` unnormalized logits.
        """
        x1 = self.e1(x)
        x2 = self.e2(self.pool1(x1))
        x3 = self.e3(self.pool2(x2))
        mb = self.b(self.pool3(x3))

        damage_out = self.damage_head(mb, x3, x2, x1)
        flood_out = self.flood_head(mb, x3, x2, x1)
        fire_out = self.fire_head(mb, x3, x2, x1)

        return {
            'building': damage_out,
            'flood': flood_out,
            'fire': fire_out
        }
