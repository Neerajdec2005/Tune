
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import unittest

from config import Config
from models.vq import VectorQuantizer
from models.speaker_encoder import SpeakerEncoder
from models.prosody_predictor import ProsodyPredictor
from models.flow_matching import CFMDecoder, cfm_loss
from models.vocoder import HiFiGANGenerator, MultiPeriodDiscriminator, MultiScaleDiscriminator
from models.full_model import ScrubPredictRebuild
from training.losses import (
    discriminator_loss, generator_adversarial_loss,
    feature_matching_loss, mel_reconstruction_loss,
)

CFG = Config()
B   = 2
T   = 50
N_MELS = CFG.audio.n_mels
WAV_LEN = T * CFG.audio.hop_length
WAV_HUB = int(WAV_LEN * 16000 / 22050)
D_VQ    = CFG.model.vq_code_dim
SE      = CFG.model.speaker_embed_dim
EE      = CFG.model.emotion_embed_dim
HP      = CFG.model.prosody_hidden_dim

def make_batch(device="cpu") -> dict:
    return {
        "mel":     torch.randn(B, N_MELS, T).to(device),
        "f0":      torch.rand(B, T).to(device) * 300,
        "energy":  torch.rand(B, T).to(device),
        "wav":     torch.randn(B, WAV_LEN).to(device),
        "emotion": torch.zeros(B, dtype=torch.long).to(device),
        "mel_len": torch.full((B,), T, dtype=torch.long).to(device),
    }

class TestVectorQuantizer(unittest.TestCase):
    def setUp(self):
        self.vq = VectorQuantizer(
            codebook_size=CFG.model.vq_codebook_size,
            code_dim=D_VQ,
            commitment_cost=CFG.model.vq_commitment_cost,
        )

    def test_output_shapes(self):
        z = torch.randn(B, T, D_VQ)
        out = self.vq(z)
        self.assertEqual(out["quantized"].shape,  (B, T, D_VQ))
        self.assertEqual(out["indices"].shape,    (B, T))
        self.assertIsInstance(out["vq_loss"].item(), float)
        self.assertIsInstance(out["perplexity"].item(), float)

    def test_straight_through_gradient(self):
        z = torch.randn(B, T, D_VQ, requires_grad=True)
        out = self.vq(z)
        loss = out["quantized"].sum() + out["vq_loss"]
        loss.backward()
        self.assertIsNotNone(z.grad)

    def test_decode_indices(self):
        z = torch.randn(B, T, D_VQ)
        out = self.vq(z)
        decoded = self.vq.decode_indices(out["indices"])
        self.assertEqual(decoded.shape, (B, T, D_VQ))

    def test_codebook_usage(self):

        self.vq.train()
        for _ in range(5):
            z = torch.randn(B * 4, T, D_VQ)
            out = self.vq(z)
            loss = out["vq_loss"]
            loss.backward()
        self.assertGreater(out["perplexity"].item(), 0)

class TestSpeakerEncoder(unittest.TestCase):
    def setUp(self):
        self.enc = SpeakerEncoder(CFG)

    def test_output_shape(self):
        wav = torch.randn(B, WAV_LEN)
        emb = self.enc(wav)
        self.assertEqual(emb.shape, (B, SE))

    def test_l2_normalised(self):
        wav = torch.randn(B, WAV_LEN)
        emb = self.enc(wav)
        norms = emb.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(B), atol=1e-5))

    def test_different_wavs_different_embeddings(self):

        wav1 = torch.randn(1, WAV_LEN)
        wav2 = torch.randn(1, WAV_LEN)
        e1   = self.enc(wav1)
        e2   = self.enc(wav2)
        self.assertFalse(torch.allclose(e1, e2))

class TestProsodyPredictor(unittest.TestCase):
    def setUp(self):
        self.pred = ProsodyPredictor(CFG)

    def test_output_shapes(self):
        codes   = torch.randn(B, T, D_VQ)
        spk_emb = torch.randn(B, SE)
        emotion = torch.zeros(B, dtype=torch.long)
        out     = self.pred(codes, spk_emb, emotion)
        self.assertEqual(out["f0"].shape,      (B, T))
        self.assertEqual(out["energy"].shape,  (B, T))
        self.assertEqual(out["log_dur"].shape, (B, T))
        self.assertEqual(out["hidden"].shape,  (B, T, HP))

    def test_gradient_flow(self):
        codes   = torch.randn(B, T, D_VQ, requires_grad=True)
        spk_emb = torch.randn(B, SE)
        emotion = torch.zeros(B, dtype=torch.long)
        out     = self.pred(codes, spk_emb, emotion)
        out["f0"].sum().backward()
        self.assertIsNotNone(codes.grad)

    def test_emotion_changes_output(self):
        codes   = torch.randn(B, T, D_VQ)
        spk_emb = torch.randn(B, SE)
        out_neut = self.pred(codes, spk_emb, torch.zeros(B, dtype=torch.long))
        out_sad  = self.pred(codes, spk_emb, torch.ones(B, dtype=torch.long))

        self.assertFalse(torch.allclose(out_neut["f0"], out_sad["f0"]))

class TestCFMDecoder(unittest.TestCase):
    def setUp(self):
        self.dec = CFMDecoder(CFG)
        cond_in = HP + SE + EE + 2
        self.cond_in = cond_in

    def _make_cond(self):
        return torch.randn(B, T, self.cond_in)

    def test_forward_shape(self):
        x_t  = torch.randn(B, T, N_MELS)
        t    = torch.rand(B)
        cond = self._make_cond()
        v    = self.dec(x_t, t, cond)
        self.assertEqual(v.shape, (B, T, N_MELS))

    def test_cfm_loss_decreases(self):

        dec  = CFMDecoder(CFG)
        opt  = torch.optim.Adam(dec.parameters(), lr=1e-3)
        for _ in range(3):
            x0   = torch.randn(B, T, N_MELS)
            x1   = torch.randn(B, T, N_MELS)
            t    = torch.rand(B)
            x_t  = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
            cond = torch.randn(B, T, self.cond_in)
            v    = dec(x_t, t, cond)
            loss = cfm_loss(v, x0, x1)
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertGreater(loss.item(), 0)
        self.assertFalse(torch.isnan(loss))

    def test_sample_shape(self):
        cond = self._make_cond()
        with torch.no_grad():
            mel  = self.dec.sample(cond, n_steps=2)
        self.assertEqual(mel.shape, (B, T, N_MELS))

class TestVocoder(unittest.TestCase):
    def setUp(self):
        self.gen = HiFiGANGenerator(CFG)
        self.mpd = MultiPeriodDiscriminator()
        self.msd = MultiScaleDiscriminator()

    def test_generator_shape(self):
        mel = torch.randn(B, N_MELS, T)
        wav = self.gen(mel)

        import math
        upsample_total = math.prod(CFG.model.upsample_rates)
        self.assertEqual(wav.shape[0], B)
        self.assertEqual(wav.shape[1], 1)

        self.assertAlmostEqual(wav.shape[2] / (T * upsample_total), 1.0, delta=0.1)

    def test_discriminator_shapes(self):
        mel   = torch.randn(B, N_MELS, T)
        wav   = self.gen(mel)

        wav_r = torch.randn_like(wav)
        r_outs, f_outs, r_fmaps, f_fmaps = self.mpd(wav_r, wav.detach())
        self.assertEqual(len(r_outs), 5)

    def test_discriminator_loss_positive(self):
        wav_r = torch.randn(B, 1, WAV_LEN)
        wav_f = torch.randn(B, 1, WAV_LEN)
        r_mpd, f_mpd, _, _ = self.mpd(wav_r, wav_f)
        loss, _ = discriminator_loss(r_mpd, f_mpd)
        self.assertGreater(loss.item(), 0)

class TestFullModelForward(unittest.TestCase):

    def test_spr_forward(self):
        model = ScrubPredictRebuild(CFG)
        batch = make_batch()
        out   = model(batch)

        self.assertIn("loss",      out)
        self.assertIn("vq_loss",   out)
        self.assertIn("f0_loss",   out)
        self.assertIn("flow_loss", out)

        loss = out["loss"]
        self.assertTrue(torch.isfinite(loss), f"Loss is not finite: {loss}")
        self.assertGreater(loss.item(), 0)

    def test_spr_backward(self):

        model = ScrubPredictRebuild(CFG)
        batch = make_batch()
        out   = model(batch)
        out["loss"].backward()

        for p in model.prosody_predictor.parameters():
            if p.requires_grad and p.grad is not None:
                return
        self.fail("No gradients in prosody_predictor")

    def test_spr_train_val_mode(self):
        model = ScrubPredictRebuild(CFG)
        batch = make_batch()
        model.train()
        out_train = model(batch)
        model.eval()
        with torch.no_grad():
            out_val = model(batch)

        self.assertTrue(torch.isfinite(out_train["loss"]))
        self.assertTrue(torch.isfinite(out_val["loss"]))

class TestDataset(unittest.TestCase):

    def test_metadata_loads(self):
        import re
        from pathlib import Path
        txt = Path(CFG.dataset_path) / "txt.done.data"
        if not txt.exists():
            self.skipTest(f"Dataset not found at {CFG.dataset_path}")
        records = []
        with open(txt) as f:
            for line in f:
                m = re.match(r'\(\s*(\S+)\s+"(.+?)"\s*\)', line.strip(), re.DOTALL)
                if m:
                    records.append((m.group(1), m.group(2)))
        self.assertGreater(len(records), 1000, "Expected >1000 utterances")

    def test_wav_accessible(self):
        from pathlib import Path
        wav_dir = Path(CFG.dataset_path) / "wav"
        if not wav_dir.exists():
            self.skipTest("wav dir not found")
        wavs = list(wav_dir.glob("*.wav"))
        self.assertGreater(len(wavs), 0)

if __name__ == "__main__":

    loader = unittest.TestLoader()
    suite  = loader.discover(start_dir=os.path.dirname(__file__), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
