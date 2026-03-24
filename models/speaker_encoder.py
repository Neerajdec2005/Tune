
import torch
import torch.nn as nn
import torchaudio.transforms as T

class SpeakerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        mc = config.model
        ac = config.audio

        self.mel_tf = T.MelSpectrogram(
            sample_rate=ac.sample_rate,
            n_fft=ac.n_fft,
            hop_length=ac.hop_length,
            win_length=ac.win_length,
            n_mels=ac.speaker_n_mels,
            f_min=ac.fmin,
            f_max=ac.fmax,
            power=1.0,
        )

        self.lstm = nn.LSTM(
            input_size=ac.speaker_n_mels,
            hidden_size=mc.speaker_encoder_hidden,
            num_layers=mc.speaker_encoder_layers,
            batch_first=True,
        )

        self.proj = nn.Linear(mc.speaker_encoder_hidden, mc.speaker_embed_dim)

    def _apply(self, fn):

        for name, module in self._modules.items():
            if name != "mel_tf":
                module._apply(fn)
        for key, param in self._parameters.items():
            if param is not None:
                self._parameters[key] = nn.Parameter(fn(param.data), param.requires_grad)
        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)
        return self

    def _mel(self, wav: torch.Tensor) -> torch.Tensor:

        device = wav.device
        mel = self.mel_tf(wav.cpu())
        log_mel = torch.log(mel.clamp(min=1e-5))
        return log_mel.permute(0, 2, 1).to(device)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:

        mel = self._mel(wav)
        out, _ = self.lstm(mel)
        pooled = out.mean(dim=1)
        emb    = self.proj(pooled)
        return nn.functional.normalize(emb, p=2, dim=-1)
