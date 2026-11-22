import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout_rate=0.2):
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

    def forward(self, x):
        return self.conv(x)

class DecoderBlock(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.d3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.d2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d1 = ConvBlock(128, 64)
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, mb, x3, x2, x1):
        d3 = self.d3(torch.cat([self.up3(mb), x3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d3), x2], dim=1))
        d1 = self.d1(torch.cat([self.up1(d2), x1], dim=1))
        return self.final(d1)

class MultiHeadDisasterUNet(nn.Module):
    def __init__(self, in_channels=6):
        super().__init__()
        # Shared Encoder (The Brain)
        self.e1 = ConvBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.e2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.e3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.b = ConvBlock(256, 512)
        
        # Three Separate Decoders (The Mouths)
        self.damage_head = DecoderBlock(num_classes=4)  # Categorical (0-3)
        self.flood_head = DecoderBlock(num_classes=1)   # Binary (0-1)
        self.fire_head = DecoderBlock(num_classes=1)    # Binary (0-1)

    def forward(self, x):
        # Encoder Pass
        x1 = self.e1(x)
        x2 = self.e2(self.pool1(x1))
        x3 = self.e3(self.pool2(x2))
        mb = self.b(self.pool3(x3))
        
        # Decoder Passes
        damage_out = self.damage_head(mb, x3, x2, x1)
        flood_out = self.flood_head(mb, x3, x2, x1)
        fire_out = self.fire_head(mb, x3, x2, x1)
        
        return {
            'building': damage_out,
            'flood': flood_out,
            'fire': fire_out
        }
