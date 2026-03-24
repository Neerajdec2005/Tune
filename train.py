#!/usr/bin/env python3
"""
Tune Training Script

This script trains the Scrub-Predict-Rebuild (SPR) TTS model with emotion control.
The model consists of:
1. Content Encoder (HuBERT-based)
2. Speaker Encoder
3. Prosody Predictor (F0, Energy, Duration)
4. Flow Matching Decoder
5. HiFi-GAN Vocoder

Usage:
    python train.py --config config.py --epochs 100 --batch_size 8

Author: Tune Team
"""

import os
import sys
import argparse
import math
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ExponentialLR
import torchaudio.transforms as T

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import Config
from data.dataset import IndicTTSDataset, collate_fn
from data.ravdess_dataset import RAVDESSDataset
from data.mixed_dataset import CombinedDataset
from models.full_model import ScrubPredictRebuild
from models.vocoder import HiFiGANGenerator, MultiPeriodDiscriminator, MultiScaleDiscriminator
from training.losses import (
    discriminator_loss, generator_adversarial_loss,
    feature_matching_loss, mel_reconstruction_loss,
)
from training.train import EMA, get_cosine_schedule_with_warmup, save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Train Tune model")
    parser.add_argument("--config", type=str, default="config.py",
                       help="Path to config file")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                       help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint path")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device: auto, cuda, mps, cpu")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of dataloader workers")
    parser.add_argument("--train_spr", action="store_true", default=True,
                       help="Train SPR model")
    parser.add_argument("--train_vocoder", action="store_true", default=True,
                       help="Train vocoder after SPR")
    parser.add_argument("--mixed_dataset", action="store_true", default=True,
                       help="Use combined IndicTTS + RAVDESS dataset")
    return parser.parse_args()


def setup_device(device_str):
    """Setup training device with fallback logic."""
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif device.type == "mps":
        print("Using Apple Silicon GPU")

    return device


def create_dataloaders(cfg, num_workers, use_mixed_dataset=True):
    """Create training and validation dataloaders."""
    print("\n=== Setting up datasets ===")

    # Check dataset availability
    indictts_available = os.path.exists(cfg.dataset_path)
    ravdess_available = os.path.exists(cfg.ravdess_path) and any(
        os.path.exists(os.path.join(cfg.ravdess_path, f"Actor_{i:02d}")) for i in range(1, 25)
    )

    print(f"IndicTTS available: {indictts_available}")
    print(f"RAVDESS available: {ravdess_available}")

    if use_mixed_dataset and indictts_available and ravdess_available:
        # Combined IndicTTS + RAVDESS dataset
        indic_ds = IndicTTSDataset(cfg.dataset_path, cfg, split="train")
        indic_val_ds = IndicTTSDataset(cfg.dataset_path, cfg, split="val")

        ravd_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="train")
        ravd_val_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="val")

        train_ds = CombinedDataset(indic_ds, ravd_ds, ravdess_weight=0.3)
        val_ds = CombinedDataset(indic_val_ds, ravd_val_ds, ravdess_weight=0.3)

        print(f"IndicTTS train: {len(indic_ds)} | RAVDESS train: {len(ravd_ds)}")
        print(f"Combined train: {len(train_ds)} | Combined val: {len(val_ds)}")
    else:
        # RAVDESS only (simpler)
        train_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="train")
        val_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="val")
        print(f"RAVDESS train: {len(train_ds)} | val: {len(val_ds)}")

    train_dl = DataLoader(
        train_ds, batch_size=cfg.training.batch_size,
        shuffle=True, collate_fn=collate_fn,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )

    val_dl = DataLoader(
        val_ds, batch_size=cfg.training.batch_size,
        shuffle=False, collate_fn=collate_fn,
        num_workers=min(num_workers, 2),  # Fewer workers for val
    )

    print(f"Train batches: {len(train_dl)} | Val batches: {len(val_dl)}")
    return train_dl, val_dl


def train_spr_model(cfg, train_dl, val_dl, device, checkpoint_dir, resume_path=None):
    """Train the SPR (Scrub-Predict-Rebuild) model."""
    print("\n=== Training SPR Model ===")

    model = ScrubPredictRebuild(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SPR trainable params: {total_params/1e6:.2f}M")

    ema = EMA(model, decay=cfg.training.ema_decay)

    accum = cfg.training.grad_accum_steps
    steps_per_epoch = math.ceil(len(train_dl) / accum)
    total_opt_steps = cfg.training.num_epochs * steps_per_epoch

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=(0.9, 0.98),
        weight_decay=1e-2
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, cfg.training.warmup_steps, total_opt_steps
    )

    start_epoch = 0
    best_val_loss = float("inf")
    ckpt_path = os.path.join(checkpoint_dir, "spr_latest.pt")

    if resume_path and os.path.exists(resume_path):
        start_epoch = load_checkpoint(resume_path, model, optimizer, ema)
        best_val_loss = torch.load(resume_path, map_location="cpu").get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")
    elif os.path.exists(ckpt_path):
        start_epoch = load_checkpoint(ckpt_path, model, optimizer, ema)
        best_val_loss = torch.load(ckpt_path, map_location="cpu").get("best_val_loss", float("inf"))
        print(f"Resumed from latest checkpoint, epoch {start_epoch}")

    global_opt_step = start_epoch * steps_per_epoch
    optimizer.zero_grad()

    print("Starting training...")
    for epoch in range(start_epoch, cfg.training.num_epochs):
        model.train()
        epoch_start = time.time()
        epoch_losses = {k: 0.0 for k in ["loss", "vq_loss", "f0_loss", "eng_loss", "flow_loss"]}
        accum_count = 0
        n_opt_updates = 0

        for step, batch in enumerate(train_dl):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            # Cross-utterance speaker reference for disentanglement
            if random.random() < cfg.training.cross_utt_ratio:
                batch["wav_spk_ref"] = torch.roll(batch["wav"], 1, dims=0)

            out = model(batch)
            loss = out["loss"] / accum
            loss.backward()
            accum_count += 1

            for k in epoch_losses:
                epoch_losses[k] += out[k].item()

            if accum_count == accum or (step + 1) == len(train_dl):
                nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                optimizer.zero_grad()
                accum_count = 0
                n_opt_updates += 1
                global_opt_step += 1

                if global_opt_step % cfg.training.log_every == 0:
                    lr = scheduler.get_last_lr()[0]
                    print(
                        f"  [Ep {epoch+1:3d} | Step {global_opt_step:6d}] "
                        f"loss={out['loss'].item():.4f}  "
                        f"vq={out['vq_loss'].item():.4f}  "
                        f"f0={out['f0_loss'].item():.4f}  "
                        f"flow={out['flow_loss'].item():.4f}  "
                        f"lr={lr:.2e}"
                    )

        # Validation
        val_metrics = {}
        if val_dl is not None and len(val_dl) > 0:
            model.eval()
            with torch.no_grad():
                totals = {"loss": 0.0, "vq_loss": 0.0, "f0_loss": 0.0,
                         "eng_loss": 0.0, "flow_loss": 0.0}
                n = 0
                for batch in val_dl:
                    if n >= 20:  # Limit validation batches
                        break
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                             for k, v in batch.items()}
                    out = model(batch)
                    for k in totals:
                        totals[k] += out[k].item()
                    n += 1
                val_metrics = {k: v / max(n, 1) for k, v in totals.items()}
            model.train()

        # Logging
        n_train = len(train_dl)
        elapsed = time.time() - epoch_start
        print(
            f"Epoch {epoch+1:3d}/{cfg.training.num_epochs}  "
            f"train_loss={epoch_losses['loss']/n_train:.4f}  "
            f"val_flow={val_metrics.get('flow_loss', 0):.4f}  "
            f"val_f0={val_metrics.get('f0_loss', 0):.4f}  "
            f"elapsed={elapsed:.0f}s"
        )

        # Save checkpoints
        val_loss = val_metrics.get("flow_loss", epoch_losses['loss']/n_train)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            backup = ema.apply_shadow(model)
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict(),
                 "best_val_loss": best_val_loss, "optimizer": optimizer.state_dict()},
                os.path.join(checkpoint_dir, "spr_best.pt"),
            )
            ema.restore(model, backup)
            print(f"  ↑ New best val flow_loss: {best_val_loss:.4f}")

        if (epoch + 1) % cfg.training.save_every == 0:
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                 "best_val_loss": best_val_loss},
                ckpt_path,
            )
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict()},
                os.path.join(checkpoint_dir, f"spr_epoch{epoch+1:04d}.pt"),
            )

    # Final checkpoint
    backup = ema.apply_shadow(model)
    save_checkpoint(
        {"epoch": cfg.training.num_epochs, "model": model.state_dict(), "ema": ema.state_dict()},
        os.path.join(checkpoint_dir, "spr_final.pt"),
    )
    ema.restore(model, backup)

    print("SPR training complete!")
    return model


def train_vocoder_model(cfg, spr_model, train_dl, device, checkpoint_dir):
    """Train the HiFi-GAN vocoder."""
    print("\n=== Training Vocoder ===")

    generator = HiFiGANGenerator(cfg).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    opt_g = AdamW(generator.parameters(), lr=cfg.training.vocoder_learning_rate,
                  betas=(0.8, 0.99))
    opt_d = AdamW(list(mpd.parameters()) + list(msd.parameters()),
                  lr=cfg.training.vocoder_learning_rate, betas=(0.8, 0.99))

    sched_g = ExponentialLR(opt_g, gamma=cfg.training.vocoder_lr_gamma)
    sched_d = ExponentialLR(opt_d, gamma=cfg.training.vocoder_lr_gamma)

    ema_g = EMA(generator, decay=cfg.training.ema_decay)

    mel_tf = T.MelSpectrogram(
        sample_rate=cfg.audio.sample_rate,
        n_fft=cfg.audio.n_fft, hop_length=cfg.audio.hop_length,
        win_length=cfg.audio.win_length, n_mels=cfg.audio.n_mels,
        f_min=cfg.audio.fmin, f_max=cfg.audio.fmax, power=1.0,
    ).to(device)

    voc_epochs = cfg.training.vocoder_epochs
    start_voc_epoch = 0
    best_voc_mel = float("inf")
    voc_ckpt_path = os.path.join(checkpoint_dir, "vocoder_latest.pt")

    if os.path.exists(voc_ckpt_path):
        voc_ckpt = torch.load(voc_ckpt_path, map_location="cpu")
        generator.load_state_dict(voc_ckpt["generator"])
        mpd.load_state_dict(voc_ckpt["mpd"])
        msd.load_state_dict(voc_ckpt["msd"])
        opt_g.load_state_dict(voc_ckpt["opt_g"])
        opt_d.load_state_dict(voc_ckpt["opt_d"])
        if "ema_g" in voc_ckpt:
            ema_g.load_state_dict(voc_ckpt["ema_g"])
        start_voc_epoch = voc_ckpt.get("epoch", 0)
        best_voc_mel = voc_ckpt.get("best_mel_loss", float("inf"))
        print(f"Resumed vocoder from epoch {start_voc_epoch}")

    print("Starting vocoder training...")
    for epoch in range(start_voc_epoch, voc_epochs):
        generator.train()
        mpd.train()
        msd.train()
        epoch_mel_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(train_dl):
            mel_gt = batch["mel"].to(device)
            wav_gt = batch["wav"].to(device)

            expected_wav_len = mel_gt.shape[-1] * cfg.audio.hop_length
            wav_gt = wav_gt[:, :expected_wav_len]
            wav_gt = wav_gt.unsqueeze(1)

            wav_fake = generator(mel_gt)

            # Train discriminator
            opt_d.zero_grad()
            r_mpd, f_mpd, _, _ = mpd(wav_gt, wav_fake.detach())
            r_msd, f_msd, _, _ = msd(wav_gt, wav_fake.detach())
            loss_d, _ = discriminator_loss(r_mpd + r_msd, f_mpd + f_msd)
            loss_d.backward()
            nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(msd.parameters()), 1.0)
            opt_d.step()

            # Train generator
            opt_g.zero_grad()
            _, f_mpd, rm_mpd, fm_mpd = mpd(wav_gt, wav_fake)
            _, f_msd, rm_msd, fm_msd = msd(wav_gt, wav_fake)

            loss_adv = generator_adversarial_loss(f_mpd + f_msd)
            loss_fm = feature_matching_loss(rm_mpd + rm_msd, fm_mpd + fm_msd)

            mel_fake = torch.log(mel_tf(wav_fake.squeeze(1)).clamp(min=1e-5))
            mel_real = torch.log(mel_tf(wav_gt.squeeze(1)).clamp(min=1e-5))
            loss_mel = mel_reconstruction_loss(mel_fake, mel_real)

            tc = cfg.training
            loss_g = (tc.vocoder_adv_weight * loss_adv
                      + tc.vocoder_fm_weight * loss_fm
                      + tc.vocoder_mel_weight * loss_mel)
            loss_g.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            sched_d.step()
            ema_g.update(generator)

            epoch_mel_loss += loss_mel.item()

            if step % cfg.training.log_every == 0:
                print(
                    f"  [Voc E{epoch+1:3d} S{step:5d}] "
                    f"D={loss_d.item():.3f} G={loss_g.item():.3f} "
                    f"mel={loss_mel.item():.3f} fm={loss_fm.item():.3f} "
                    f"lr={sched_g.get_last_lr()[0]:.2e}"
                )

        avg_mel = epoch_mel_loss / max(len(train_dl), 1)
        elapsed = time.time() - epoch_start
        print(f"Vocoder Epoch {epoch+1:3d}/{voc_epochs}  avg_mel={avg_mel:.4f}  elapsed={elapsed:.0f}s")

        if avg_mel < best_voc_mel:
            best_voc_mel = avg_mel
            backup = ema_g.apply_shadow(generator)
            save_checkpoint(
                {"generator": generator.state_dict(), "ema_g": ema_g.state_dict(),
                 "best_mel_loss": best_voc_mel},
                os.path.join(checkpoint_dir, "vocoder_best.pt"),
            )
            ema_g.restore(generator, backup)
            print(f"  ↑ New best vocoder mel: {best_voc_mel:.4f}")

        if (epoch + 1) % cfg.training.save_every == 0:
            save_checkpoint(
                {"epoch": epoch + 1, "generator": generator.state_dict(),
                 "mpd": mpd.state_dict(), "msd": msd.state_dict(),
                 "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                 "ema_g": ema_g.state_dict(), "best_mel_loss": best_voc_mel},
                voc_ckpt_path,
            )
            save_checkpoint(
                {"epoch": epoch + 1, "generator": generator.state_dict(),
                 "ema_g": ema_g.state_dict()},
                os.path.join(checkpoint_dir, f"vocoder_epoch{epoch+1:04d}.pt"),
            )

    # Final checkpoint
    backup = ema_g.apply_shadow(generator)
    save_checkpoint(
        {"generator": generator.state_dict(), "ema_g": ema_g.state_dict()},
        os.path.join(checkpoint_dir, "vocoder_final.pt"),
    )
    ema_g.restore(generator, backup)

    print("Vocoder training complete!")
    return generator


def main():
    args = parse_args()

    # Load config
    cfg = Config()

    # Override config with args
    cfg.training.num_epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.learning_rate = args.lr
    cfg.checkpoint_dir = args.checkpoint_dir

    # Setup
    device = setup_device(args.device)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    random.seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed(42)

    # Create dataloaders
    train_dl, val_dl = create_dataloaders(cfg, args.num_workers, args.mixed_dataset)

    # Train SPR model
    if args.train_spr:
        spr_model = train_spr_model(cfg, train_dl, val_dl, device, cfg.checkpoint_dir, args.resume)

        # Save config with training settings
        torch.save(cfg, os.path.join(cfg.checkpoint_dir, "config.pt"))
    else:
        # Load pre-trained SPR model
        spr_ckpt = torch.load(os.path.join(cfg.checkpoint_dir, "spr_best.pt"), map_location=device)
        spr_model = ScrubPredictRebuild(cfg).to(device)
        spr_model.load_state_dict(spr_ckpt["model"])
        print("Loaded pre-trained SPR model")

    # Train vocoder
    if args.train_vocoder:
        vocoder = train_vocoder_model(cfg, spr_model, train_dl, device, cfg.checkpoint_dir)
    else:
        print("Skipping vocoder training")

    print("\nTraining complete!")
    print(f"Checkpoints saved to: {cfg.checkpoint_dir}")
    print("Use inference/infer.py for generating speech samples")

if __name__ == "__main__":
    main()
