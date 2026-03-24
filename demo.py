import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import sys
import math
import random
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from config import Config, AudioConfig, ModelConfig, TrainingConfig

def make_demo_config(epochs: int = 30) -> Config:
    cfg = Config()
    cfg.model.decoder_num_layers  = 3
    cfg.model.decoder_hidden_dim  = 256
    cfg.model.decoder_num_heads   = 4
    cfg.model.prosody_num_layers  = 2
    cfg.model.prosody_hidden_dim  = 128
    cfg.model.speaker_embed_dim   = 128
    cfg.model.speaker_encoder_hidden = 256
    cfg.training.num_epochs       = epochs
    cfg.training.batch_size       = 4
    cfg.training.grad_accum_steps = 2
    cfg.training.max_frames       = 500
    cfg.training.num_workers      = 0
    cfg.training.warmup_steps     = 200
    cfg.training.log_every        = 10
    cfg.training.save_every       = 10
    cfg.training.cross_utt_ratio  = 0.5
    return cfg

def cosine_schedule(optimizer, warmup: int, total: int):
    def lr_fn(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * p)))
    return LambdaLR(optimizer, lr_fn)

def train_demo(cfg: Config, ckpt_path: str):
    from data.dataset         import collate_fn
    from data.ravdess_dataset import RAVDESSDataset
    from models.full_model    import ScrubPredictRebuild

    device = torch.device("mps"  if torch.backends.mps.is_available()  else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Demo] Device : {device}")
    print(f"[Demo] Epochs : {cfg.training.num_epochs}")

    from data.ravdess_dataset import RAVDESSDataset

    try:
        train_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="train")
        print(f"[Demo] RAVDESS: {len(train_ds)} train utts")
    except FileNotFoundError as e:
        print(f"[Demo] RAVDESS not found: {e}")
        sys.exit(1)

    train_dl = DataLoader(
        train_ds,
        batch_size   = cfg.training.batch_size,
        shuffle      = True,
        collate_fn   = collate_fn,
        num_workers  = cfg.training.num_workers,
        drop_last    = True,
    )
    print(f"[Demo] {len(train_dl)} batches/epoch")

    model = ScrubPredictRebuild(cfg).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Demo] Trainable params: {params/1e6:.2f}M")

    accum      = cfg.training.grad_accum_steps
    total_opt  = cfg.training.num_epochs * math.ceil(len(train_dl) / accum)
    optimizer  = AdamW(model.parameters(), lr=cfg.training.learning_rate,
                       betas=(0.9, 0.98), weight_decay=1e-2)
    scheduler  = cosine_schedule(optimizer, cfg.training.warmup_steps, total_opt)

    start_epoch = 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
        print(f"[Demo] Resumed from epoch {start_epoch}")

    opt_step   = 0
    optimizer.zero_grad()

    for epoch in range(start_epoch, cfg.training.num_epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "f0": 0.0, "flow": 0.0}
        accum_buf = 0

        for step, batch in enumerate(train_dl):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            if random.random() < cfg.training.cross_utt_ratio:
                batch["wav_spk_ref"] = torch.roll(batch["wav"], 1, dims=0)

            out  = model(batch)
            loss = out["loss"] / accum
            loss.backward()
            accum_buf += 1

            running["loss"] += out["loss"].item()
            running["f0"]   += out["f0_loss"].item()
            running["flow"] += out["flow_loss"].item()

            if accum_buf == accum or (step + 1) == len(train_dl):
                nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum_buf = 0
                opt_step += 1

                if opt_step % cfg.training.log_every == 0:
                    lr = scheduler.get_last_lr()[0]
                    n  = (step + 1)
                    print(f"  [Ep {epoch+1:3d} | opt-step {opt_step:5d}]  "
                          f"loss={running['loss']/n:.4f}  "
                          f"f0={running['f0']/n:.4f}  "
                          f"flow={running['flow']/n:.4f}  "
                          f"lr={lr:.1e}")

        n = len(train_dl)
        print(f"  ── Epoch {epoch+1:3d}/{cfg.training.num_epochs}  "
              f"avg_loss={running['loss']/n:.4f}  "
              f"elapsed={time.time()-t0:.0f}s")

        if (epoch + 1) % cfg.training.save_every == 0 or \
                (epoch + 1) == cfg.training.num_epochs:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save({"epoch": epoch + 1,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)
            print(f"  Checkpoint saved → {ckpt_path}")

    print("[Demo] Training complete.")
    return model

def griffin_lim_vocode(log_mel: torch.Tensor, cfg: Config,
                       n_iter: int = 60) -> torch.Tensor:
    ac = cfg.audio

    mel_fb = T.MelSpectrogram(
        sample_rate=ac.sample_rate, n_fft=ac.n_fft,
        hop_length=ac.hop_length, win_length=ac.win_length,
        n_mels=ac.n_mels, f_min=ac.fmin, f_max=ac.fmax, power=2.0,
    )
    inv_mel = T.InverseMelScale(
        n_stft      = ac.n_fft // 2 + 1,
        n_mels      = ac.n_mels,
        sample_rate = ac.sample_rate,
        f_min       = ac.fmin,
        f_max       = ac.fmax,
    )
    gl = T.GriffinLim(
        n_fft       = ac.n_fft,
        n_iter      = n_iter,
        hop_length  = ac.hop_length,
        win_length  = ac.win_length,
        power       = 2.0,
    )

    mel_amp = log_mel.squeeze(0).cpu().exp()
    spec    = inv_mel(mel_amp.unsqueeze(0)).squeeze(0)
    wav     = gl(spec)
    return wav

def run_demo_inference(cfg: Config, ckpt_path: str,
                       input_wav: str, output_wav: str):
    from models.full_model import ScrubPredictRebuild
    import soundfile as sf
    import numpy as np

    device = torch.device("mps"  if torch.backends.mps.is_available()  else
                          "cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n[Demo Infer] Loading model from {ckpt_path}")
    model = ScrubPredictRebuild(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    wav_c, sr = torchaudio.load(input_wav)
    if wav_c.shape[0] > 1:
        wav_c = wav_c.mean(0, keepdim=True)
    if sr != cfg.audio.sample_rate:
        wav_c = torchaudio.functional.resample(wav_c, sr, cfg.audio.sample_rate)
    wav_c = wav_c.to(device)

    spk_ref_path = os.path.join(
        cfg.dataset_path, "wav", "ASF050-EN-ST03U3.wav"
    )
    if not os.path.exists(spk_ref_path):
        import glob
        wavs = glob.glob(os.path.join(cfg.dataset_path, "wav", "*.wav"))
        spk_ref_path = wavs[min(50, len(wavs) - 1)]

    wav_s, sr2 = torchaudio.load(spk_ref_path)
    if wav_s.shape[0] > 1:
        wav_s = wav_s.mean(0, keepdim=True)
    if sr2 != cfg.audio.sample_rate:
        wav_s = torchaudio.functional.resample(wav_s, sr2, cfg.audio.sample_rate)
    wav_s = wav_s.to(device)

    T_mel    = wav_c.shape[-1] // cfg.audio.hop_length
    mel_len  = torch.tensor([T_mel], dtype=torch.long, device=device)
    emotion  = torch.tensor([cfg.emotion_map["sad"]], dtype=torch.long, device=device)

    print(f"[Demo Infer] Content  wav : {input_wav}")
    print(f"[Demo Infer] Speaker  ref : {spk_ref_path}")
    print(f"[Demo Infer] Emotion      : sad")

    with torch.no_grad():
        mel_pred = model.synthesise(
            wav_content     = wav_c,
            mel_len         = mel_len,
            emotion         = emotion,
            config          = cfg,
            wav_speaker_ref = wav_s,
            n_cfm_steps     = 20,
        )

    print("[Demo Infer] Vocodering with Griffin-Lim (60 iterations)…")
    wav_out = griffin_lim_vocode(mel_pred, cfg, n_iter=60)

    peak    = wav_out.abs().max().clamp(min=1e-6)
    wav_out = (wav_out / peak * 0.9).numpy()

    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    sf.write(output_wav, wav_out, cfg.audio.sample_rate)
    print(f"\n[Demo Infer] ✓  Output saved → {output_wav}")
    print(
        "\nWhat to listen for:\n"
        "  • Accent  : should sound Indian English (Assamese-influenced)\n"
        "  • Emotion : pitch lower & flatter, speech slightly slower, softer\n"
        "  • Content : same words as the input file\n"
        "  • Quality : will sound buzzy/phasey (Griffin-Lim); run full\n"
        "              training/train.py to get a clean neural-vocoder output."
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PoC demo: train 30 epochs + hear voice conversion in ~2-3 hrs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs",      type=int,  default=30,
                        help="SPR training epochs (30 ≈ 2-3 hrs on M2)")
    parser.add_argument("--skip_train",  action="store_true",
                        help="Skip training, just run inference on existing checkpoint")
    parser.add_argument("--input",       default=None,
                        help="Input WAV to convert (default: a dataset sample)")
    parser.add_argument("--out",         default="outputs/demo_output.wav",
                        help="Output WAV path")
    parser.add_argument("--ckpt",        default="./checkpoints/demo_spr.pt",
                        help="Demo checkpoint path")
    args = parser.parse_args()

    cfg = make_demo_config(epochs=args.epochs)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs",     exist_ok=True)

    if not args.skip_train:
        train_demo(cfg, args.ckpt)
    else:
        if not os.path.exists(args.ckpt):
            print(f"ERROR: checkpoint not found at {args.ckpt}")
            print("Run without --skip_train first.")
            sys.exit(1)

    input_wav = args.input
    if input_wav is None:
        import glob
        wavs = sorted(glob.glob(
            os.path.join(cfg.dataset_path, "wav", "*.wav")
        ))
        input_wav = wavs[0] if wavs else None
        if input_wav is None:
            print("ERROR: no WAV files found in dataset. Check dataset_path in config.")
            sys.exit(1)
        print(f"[Demo] No --input given, using dataset sample: {input_wav}")

    run_demo_inference(cfg, args.ckpt, input_wav, args.out)