import torch
import torch.nn as nn
import torch.nn.functional as F

from .content_encoder  import ContentEncoder
from .speaker_encoder  import SpeakerEncoder
from .prosody_predictor import ProsodyPredictor
from .flow_matching    import CFMDecoder, cfm_loss

class ScrubPredictRebuild(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.cfg = config
        mc = config.model
        ac = config.audio

        self.content_encoder   = ContentEncoder(config)
        self.speaker_encoder   = SpeakerEncoder(config)
        self.prosody_predictor = ProsodyPredictor(config)
        self.cfm_decoder       = CFMDecoder(config)

        H_p = mc.prosody_hidden_dim
        Se  = mc.speaker_embed_dim
        Ee  = mc.emotion_embed_dim
        cond_in = H_p + Se + Ee + 2

        self.cond_in = cond_in

    def _build_padding_mask(self, mel_len: torch.Tensor, T: int) -> torch.Tensor:
        B = mel_len.shape[0]
        mask = torch.arange(T, device=mel_len.device).unsqueeze(0) >= mel_len.unsqueeze(1)
        return mask

    def forward(self, batch: dict) -> dict:
        mel     = batch["mel"]
        f0_tgt  = batch["f0"]
        eng_tgt = batch["energy"]
        wav     = batch["wav"]
        wav_spk = batch.get("wav_spk_ref", wav)
        emotion = batch["emotion"]
        mel_len = batch["mel_len"]
        B, n_mels, T = mel.shape
        device  = mel.device

        pad_mask = self._build_padding_mask(mel_len, T)

        content_out = self.content_encoder(wav, mel_len)
        codes    = content_out["codes"]
        vq_loss  = content_out["vq_loss"]

        spk_emb  = self.speaker_encoder(wav_spk)

        prosody  = self.prosody_predictor(codes, spk_emb, emotion, src_key_padding_mask=pad_mask)
        f0_pred  = prosody["f0"]
        eng_pred = prosody["energy"]
        log_dur_pred = prosody["log_dur"]
        h_prosody    = prosody["hidden"]

        Se = spk_emb.shape[-1]
        Ee = self.prosody_predictor.emotion_emb.embedding_dim
        emb_e = self.prosody_predictor.emotion_emb(emotion)
        spk_t = spk_emb.unsqueeze(1).expand(B, T, Se)
        emo_t = emb_e.unsqueeze(1).expand(B, T, Ee)
        f0_n  = f0_pred.unsqueeze(-1) / 500.0
        eng_n = eng_pred.unsqueeze(-1)
        cond  = torch.cat([h_prosody, spk_t, emo_t, f0_n, eng_n], dim=-1)

        mel_t = mel.permute(0, 2, 1)
        t_sample = torch.rand(B, device=device)
        x0  = torch.randn_like(mel_t)
        x_t = (1 - t_sample[:, None, None]) * x0 + t_sample[:, None, None] * mel_t
        v_pred = self.cfm_decoder(x_t, t_sample, cond, mask=pad_mask)
        flow_loss = cfm_loss(v_pred, x0, mel_t, mask=pad_mask)

        valid = (~pad_mask).float()
        n_valid = valid.sum().clamp(min=1.0)

        voiced_mask = (f0_tgt > 0).float() * valid
        n_voiced = voiced_mask.sum().clamp(min=1.0)
        log_f0_pred = torch.log(f0_pred.clamp(min=1.0))
        log_f0_tgt  = torch.log(f0_tgt.clamp(min=1.0))
        f0_loss  = (F.mse_loss(log_f0_pred, log_f0_tgt, reduction="none") * voiced_mask).sum() / n_voiced
        eng_loss = (F.mse_loss(eng_pred, eng_tgt, reduction="none") * valid).sum() / n_valid

        tc = self.cfg.training
        total_loss = (
            tc.vq_weight     * vq_loss
          + tc.f0_weight     * f0_loss
          + tc.energy_weight * eng_loss
          + tc.cfm_weight    * flow_loss
        )

        return {
            "loss":       total_loss,
            "vq_loss":    vq_loss.detach(),
            "f0_loss":    f0_loss.detach(),
            "eng_loss":   eng_loss.detach(),
            "flow_loss":  flow_loss.detach(),
            "mel_pred_cond": cond.detach(),
            "spk_emb":   spk_emb.detach(),
        }

    @torch.no_grad()
    def synthesise(
        self,
        wav_content:     torch.Tensor,
        mel_len:         torch.Tensor,
        emotion:         torch.Tensor,
        config,
        wav_speaker_ref: torch.Tensor = None,
        n_cfm_steps:     int = 10,
    ) -> torch.Tensor:
        device = wav_content.device
        self.eval()

        content_out = self.content_encoder(wav_content, mel_len)
        codes = content_out["codes"]

        spk_ref = wav_speaker_ref if wav_speaker_ref is not None else wav_content
        spk_emb = self.speaker_encoder(spk_ref)

        T = codes.shape[1]
        pad_mask = self._build_padding_mask(mel_len, T)

        prosody   = self.prosody_predictor(codes, spk_emb, emotion,
                                           src_key_padding_mask=pad_mask)
        h_prosody = prosody["hidden"]
        f0_pred   = prosody["f0"]
        eng_pred  = prosody["energy"]

        emotion_name = {v: k for k, v in config.emotion_map.items()}.get(
            emotion.item(), "neutral"
        )
        if emotion_name == "sad":
            f0_mean  = f0_pred[f0_pred > 0].mean().clamp(min=1.0)
            voiced   = f0_pred > 0
            f0_pred  = torch.where(
                voiced,
                (f0_pred - f0_mean) * config.sad_f0_var_scale
                + f0_mean * config.sad_f0_mean_scale,
                f0_pred,
            )
            eng_pred = eng_pred * config.sad_energy_scale

        B = 1
        Se = spk_emb.shape[-1]
        Ee = self.prosody_predictor.emotion_emb.embedding_dim
        emb_e = self.prosody_predictor.emotion_emb(emotion)
        spk_t = spk_emb.unsqueeze(1).expand(B, T, Se)
        emo_t = emb_e.unsqueeze(1).expand(B, T, Ee)
        f0_n  = f0_pred.unsqueeze(-1) / 500.0
        eng_n = eng_pred.unsqueeze(-1)
        cond  = torch.cat([h_prosody, spk_t, emo_t, f0_n, eng_n], dim=-1)

        mel_pred_t = self.cfm_decoder.sample(cond, n_steps=n_cfm_steps, mask=pad_mask)
        mel_pred   = mel_pred_t.permute(0, 2, 1)

        return mel_pred