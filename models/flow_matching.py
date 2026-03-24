
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class TimestepEmbedding(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:

        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / half
        )
        args  = t[:, None] * freqs[None]
        emb   = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)

class CFMDecoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        mc  = config.model
        ac  = config.audio

        n_mels   = ac.n_mels
        H        = mc.decoder_hidden_dim

        H_p = mc.prosody_hidden_dim
        Se  = mc.speaker_embed_dim
        Ee  = mc.emotion_embed_dim
        cond_in = H_p + Se + Ee + 2

        self.noisy_mel_proj = nn.Linear(n_mels, H)
        self.cond_proj      = nn.Linear(cond_in, H)
        self.t_emb          = TimestepEmbedding(H)

        layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=mc.decoder_num_heads,
            dim_feedforward=H * 4,
            dropout=mc.decoder_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=mc.decoder_num_layers)

        self.out_proj = nn.Linear(H, n_mels)

    def forward(
        self,
        x_t:    torch.Tensor,
        t:      torch.Tensor,
        cond:   torch.Tensor,
        mask:   torch.Tensor = None,
    ) -> torch.Tensor:

        B, T, _ = x_t.shape

        t_emb = self.t_emb(t).unsqueeze(1).expand(B, T, -1)
        h = self.noisy_mel_proj(x_t) + self.cond_proj(cond) + t_emb

        h = self.transformer(h, src_key_padding_mask=mask)
        return self.out_proj(h)

    @torch.no_grad()
    def sample(
        self,
        cond:       torch.Tensor,
        n_steps:    int    = 10,
        mask:       torch.Tensor = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:

        B, T, _ = cond.shape
        n_mels  = self.out_proj.out_features

        x = torch.randn(B, T, n_mels, device=cond.device) * temperature
        dt = 1.0 / n_steps

        for i in range(n_steps):
            t_val = torch.full((B,), i / n_steps, device=cond.device)
            v = self.forward(x, t_val, cond, mask=mask)
            x = x + dt * v

        return x

def cfm_loss(
    v_pred: torch.Tensor,
    x0:     torch.Tensor,
    x1:     torch.Tensor,
    mask:   torch.Tensor = None,
) -> torch.Tensor:

    v_target = x1 - x0
    loss = F.mse_loss(v_pred, v_target, reduction="none")

    if mask is not None:

        m = (~mask).unsqueeze(-1).float()
        loss = (loss * m).sum() / (m.sum() * loss.shape[-1] + 1e-8)
    else:
        loss = loss.mean()

    return loss
