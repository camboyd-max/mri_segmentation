import ResEncArch.Encoder as Encoder
import ResEncArch.Decoder as Decoder
import torch
import torch.nn as nn

class ResEncUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, stage_channels=(32, 64, 128, 256, 320, 320)):
        super().__init__()
        self.encoder = Encoder(in_channels=in_channels, stage_channels=stage_channels)
        self.decoder = Decoder(stage_channels=stage_channels, num_classes=num_classes)

    def forward(self, x):
        skips = self.encoder(x)
        return self.decoder(skips)


if __name__ == "__main__":
    model = ResEncUNet(in_channels=1, num_classes=3)

    dummy = torch.randn(2, 1, 128, 128)
    out = model(dummy)
    print(f"\nOutput shape: {tuple(out.shape)}")  # expect (2, 3, 128, 128)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable params: {n_params:,}")