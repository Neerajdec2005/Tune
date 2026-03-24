
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import HubertModel, AutoFeatureExtractor

from .vq import VectorQuantizer

class ContentEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        mc  = config.model
        ac  = config.audio

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(mc.hubert_model)

        self.hubert = HubertModel.from_pretrained(mc.hubert_model)
        for p in self.hubert.parameters():
            p.requires_grad_(False)
        self.hubert = self.hubert.cpu()

        self.proj = nn.Linear(mc.hubert_hidden_size, mc.vq_code_dim)

        self.vq = VectorQuantizer(
            codebook_size=mc.vq_codebook_size,
            code_dim=mc.vq_code_dim,
            commitment_cost=mc.vq_commitment_cost,
        )

        self.target_sr   = ac.hubert_sample_rate
        self.source_sr   = ac.sample_rate
        self.hop_length  = ac.hop_length

    def _apply(self, fn):

        for name, module in self._modules.items():
            if name != "hubert":
                module._apply(fn)
        for key, param in self._parameters.items():
            if param is not None:
                param_new = fn(param.data)
                self._parameters[key] = nn.Parameter(param_new, param.requires_grad)
        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)
        return self

    def _resample_to_hubert(self, wav: torch.Tensor) -> torch.Tensor:

        import torchaudio
        return torchaudio.functional.resample(wav, self.source_sr, self.target_sr)

    def forward(self, wav: torch.Tensor, mel_len: torch.Tensor) -> dict:

        B = wav.shape[0]
        device = wav.device
        wav_16k = self._resample_to_hubert(wav)

        with torch.no_grad():
            hubert_out = self.hubert(wav_16k.cpu(), output_hidden_states=False)
        hidden = hubert_out.last_hidden_state.to(device)

        z = self.proj(hidden)

        vq_out  = self.vq(z)
        codes   = vq_out["quantized"]

        codes = codes.permute(0, 2, 1)
        T_mel = int(mel_len.max().item())
        codes = F.interpolate(codes, size=T_mel, mode="nearest")
        codes = codes.permute(0, 2, 1)

        return {
            "codes":      codes,
            "vq_loss":    vq_out["vq_loss"],
            "perplexity": vq_out["perplexity"],
        }
