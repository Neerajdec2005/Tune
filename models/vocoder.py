
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm, remove_weight_norm

LRELU_SLOPE = 0.1

def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2

class ResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(
                channels, channels, kernel_size,
                dilation=d, padding=get_padding(kernel_size, d)
            )) for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(
                channels, channels, kernel_size,
                dilation=1, padding=get_padding(kernel_size, 1)
            )) for _ in dilation
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x  = x + xt
        return x

    def remove_weight_norm(self):
        for c in self.convs1 + self.convs2:
            remove_weight_norm(c)

class HiFiGANGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        mc = config.model
        ac = config.audio
        n_mels = ac.n_mels

        self.num_kernels   = len(mc.resblock_kernel_sizes)
        self.num_upsamples = len(mc.upsample_rates)

        self.conv_pre = weight_norm(
            nn.Conv1d(n_mels, mc.upsample_initial_channel, 7, 1, padding=3)
        )

        self.ups     = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = mc.upsample_initial_channel
        for i, (u, k) in enumerate(zip(mc.upsample_rates, mc.upsample_kernel_sizes)):
            self.ups.append(weight_norm(
                nn.ConvTranspose1d(ch, ch // 2, k, stride=u, padding=(k - u) // 2)
            ))
            ch //= 2
            for kk, dd in zip(mc.resblock_kernel_sizes, mc.resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, kk, tuple(dd)))

        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:

        x = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                rb_out = self.resblocks[i * self.num_kernels + j](x)
                xs = rb_out if xs is None else xs + rb_out
            x = xs / self.num_kernels
        x = F.leaky_relu(x, LRELU_SLOPE)
        x = torch.tanh(self.conv_post(x))
        return x

    def remove_weight_norm(self):
        remove_weight_norm(self.conv_pre)
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()
        remove_weight_norm(self.conv_post)

class DiscriminatorP(nn.Module):

    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1,   32,  (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size), 0))),
            weight_norm(nn.Conv2d(32,  128, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size), 0))),
            weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size), 0))),
            weight_norm(nn.Conv2d(512, 1024,(kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size), 0))),
            weight_norm(nn.Conv2d(1024,1024,(kernel_size, 1), 1,           padding=(get_padding(kernel_size), 0))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        B, C, T = x.shape

        n_pad = (self.period - (T % self.period)) % self.period
        x = F.pad(x, (0, n_pad), "reflect")
        T_pad = x.shape[-1]
        x = x.view(B, C, T_pad // self.period, self.period)
        fmaps = []
        for c in self.convs:
            x = F.leaky_relu(c(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps

class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorP(p) for p in periods])

    def forward(self, wav_real, wav_fake):
        real_outs, fake_outs = [], []
        real_fmaps, fake_fmaps = [], []
        for d in self.discriminators:
            ro, rfm = d(wav_real)
            fo, ffm = d(wav_fake)
            real_outs.append(ro); real_fmaps.append(rfm)
            fake_outs.append(fo); fake_fmaps.append(ffm)
        return real_outs, fake_outs, real_fmaps, fake_fmaps

class DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm = nn.utils.spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList([
            norm(nn.Conv1d(1,    128, 15, 1, padding=7)),
            norm(nn.Conv1d(128,  128, 41, 2, groups=4,  padding=20)),
            norm(nn.Conv1d(128,  256, 41, 2, groups=16, padding=20)),
            norm(nn.Conv1d(256,  512, 41, 4, groups=16, padding=20)),
            norm(nn.Conv1d(512,  1024,41, 4, groups=16, padding=20)),
            norm(nn.Conv1d(1024, 1024,41, 1, groups=16, padding=20)),
            norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor):
        fmaps = []
        for c in self.convs:
            x = F.leaky_relu(c(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps

class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(use_spectral_norm=True),
            DiscriminatorS(),
            DiscriminatorS(),
        ])
        self.meanpools = nn.ModuleList([
            nn.Identity(),
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(4, 2, padding=2),
        ])

    def forward(self, wav_real, wav_fake):
        real_outs, fake_outs = [], []
        real_fmaps, fake_fmaps = [], []
        for d, pool in zip(self.discriminators, self.meanpools):
            ro, rfm = d(pool(wav_real))
            fo, ffm = d(pool(wav_fake))
            real_outs.append(ro); real_fmaps.append(rfm)
            fake_outs.append(fo); fake_fmaps.append(ffm)
        return real_outs, fake_outs, real_fmaps, fake_fmaps
