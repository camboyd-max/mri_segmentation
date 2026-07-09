import ResEncArch.ResEncBlock as ResEncBlock
import torch.nn as nn
import torch
import ResEncArch.Encoder as Encoder

class Decoder(nn.Module):
    def __init__(self, stage_channels=(32, 64, 128, 256, 320, 320), num_classes=3):
        super().__init__()
        rev = list(reversed(stage_channels))  # [320, 320, 256, 128, 64, 32]

        self.up_blocks = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for i in range(len(rev) - 1):
            in_ch = rev[i]
            skip_ch = rev[i + 1]
            # Learned upsampling: doubles spatial size, halves channel count to match skip
            self.up_blocks.append(
                nn.ConvTranspose2d(in_ch, skip_ch, kernel_size=2, stride=2)
            )
            # After concat with skip connection, channels = skip_ch * 2
            self.dec_blocks.append(ResEncBlock(skip_ch * 2, skip_ch, stride=1))

        self.seg_head = nn.Conv2d(rev[-1], num_classes, kernel_size=1)

    def forward(self, skips):
        x = skips[-1]  # bottleneck, deepest/smallest feature map
        skips_rev = list(reversed(skips[:-1]))  # exclude bottleneck, order deep -> shallow

        for up, dec, skip in zip(self.up_blocks, self.dec_blocks, skips_rev):
            x = up(x)
            x = torch.cat([x, skip], dim=1)  # concat along channel dim
            x = dec(x)

        return self.seg_head(x)


if __name__ == "__main__":
    enc = Encoder(in_channels=1)
    dec = Decoder(num_classes=3)

    dummy = torch.randn(2, 1, 128, 128)
    skips = enc(dummy)
    out = dec(skips)
    print(f"\nOutput shape: {tuple(out.shape)}")  # expect (2, 3, 128, 128)