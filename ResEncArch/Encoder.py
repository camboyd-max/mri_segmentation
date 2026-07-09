import ResEncArch.ResEncBlock as ResEncBlock
import torch.nn as nn
import torch

class Encoder(nn.Module):
    def __init__(self, in_channels=1, stage_channels=(32, 64, 128, 256, 320, 320)):
        super().__init__()
        self.stage_channels = stage_channels

        # Stem kept as its own named attribute so it can be swapped later
        # for the 2-channel (real/imaginary) fine-tuning stage.
        self.stem = nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, padding=1, bias=False)
        self.stem_norm = nn.InstanceNorm2d(stage_channels[0], affine=True)
        self.stem_act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        # Stage 0: full resolution, no downsampling. Stages 1+: stride-2 downsample.
        self.stages = nn.ModuleList()
        in_ch = stage_channels[0]
        for i, out_ch in enumerate(stage_channels):
            stride = 1 if i == 0 else 2
            self.stages.append(ResEncBlock(in_ch, out_ch, stride=stride))
            in_ch = out_ch

    def forward(self, x):
        x = self.stem_act(self.stem_norm(self.stem(x)))
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips  # skips[-1] is the bottleneck


if __name__ == "__main__":
    enc = Encoder(in_channels=1)
    dummy = torch.randn(2, 1, 128, 128)
    skips = enc(dummy)
    for i, s in enumerate(skips):
        print(f"stage {i}: {tuple(s.shape)}")