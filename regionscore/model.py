import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


class UpBlock(nn.Module):
    def __init__(self, up_channels, skip_channels, out_channels):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(up_channels + skip_channels, out_channels * 2, 1, bias=False),
            nn.BatchNorm2d(out_channels * 2), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * 2, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, up, skip):
        up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((up, skip), dim=1))


class RegionNet(nn.Module):
    stride = 2

    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4
        self.bridge = nn.Sequential(
            nn.Conv2d(2048, 1024, 1, bias=False),
            nn.BatchNorm2d(1024), nn.ReLU(inplace=True),
        )
        self.up1 = UpBlock(1024, 1024, 512)
        self.up2 = UpBlock(512, 512, 256)
        self.up3 = UpBlock(256, 256, 64)
        self.up4 = UpBlock(64, 64, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        # Initialize only new layers, never the pretrained encoder.
        for block in (self.bridge, self.up1, self.up2, self.up3, self.up4, self.head):
            for module in block.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        nn.init.normal_(self.head[-1].weight, std=0.001)

    def forward(self, image):
        c1 = self.stem(image)
        c2 = self.layer1(self.pool(c1))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        out = self.up1(self.bridge(c5), c4)
        out = self.up2(out, c3)
        out = self.up3(out, c2)
        return self.head(self.up4(out, c1))
