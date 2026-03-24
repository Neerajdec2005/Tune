
import math
import torch
import torch.nn as nn

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 3000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]

class VariancePredictor(nn.Module):

    def __init__(self, in_dim: int, hidden: int = 256, kernel_size: int = 3):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size, padding=pad),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Conv1d(hidden, hidden, kernel_size, padding=pad),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        self.conv1 = nn.Conv1d(in_dim, hidden, kernel_size, padding=pad)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.norm2 = nn.LayerNorm(hidden)
        self.out   = nn.Linear(hidden, 1)
        self.relu  = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        h = self.relu(self.norm1(self.conv1(x.permute(0, 2, 1)).permute(0, 2, 1)))
        h = self.relu(self.norm2(self.conv2(h.permute(0, 2, 1)).permute(0, 2, 1)))
        return self.out(h).squeeze(-1)

class ProsodyPredictor(nn.Module):

    def __init__(self, config):
        super().__init__()
        mc = config.model

        cond_dim = mc.vq_code_dim + mc.speaker_embed_dim + mc.emotion_embed_dim
        H = mc.prosody_hidden_dim

        self.emotion_emb = nn.Embedding(mc.num_emotions, mc.emotion_embed_dim)

        self.input_proj = nn.Linear(cond_dim, H)

        self.pos_enc = SinusoidalPositionalEncoding(H)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=mc.prosody_num_layers,
            dim_feedforward=H * 4,
            dropout=mc.prosody_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=mc.prosody_num_layers)

        self.f0_predictor      = VariancePredictor(H)
        self.energy_predictor  = VariancePredictor(H)
        self.duration_predictor = VariancePredictor(H)

    def forward(
        self,
        codes:   torch.Tensor,
        spk_emb: torch.Tensor,
        emotion: torch.Tensor,
        src_key_padding_mask: torch.Tensor = None,
    ) -> dict:
        B, T, _ = codes.shape

        emb_e = self.emotion_emb(emotion)
        spk_t = spk_emb.unsqueeze(1).expand(B, T, -1)
        emo_t = emb_e.unsqueeze(1).expand(B, T, -1)

        x = torch.cat([codes, spk_t, emo_t], dim=-1)
        x = self.pos_enc(self.input_proj(x))

        h = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        f0       = self.f0_predictor(h)
        energy   = self.energy_predictor(h)
        log_dur  = self.duration_predictor(h)

        return {
            "f0":      f0,
            "energy":  energy,
            "log_dur": log_dur,
            "hidden":  h,
        }
