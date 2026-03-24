
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import math
import time
import random
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ExponentialLR

from config import Config
from data.dataset import collate_fn
from models.full_model import ScrubPredictRebuild
from models.vocoder import HiFiGANGenerator, MultiPeriodDiscriminator, MultiScaleDiscriminator
from training.losses import (
    discriminator_loss, generator_adversarial_loss,
    feature_matching_loss, mel_reconstruction_loss,
)

class EMA:

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay  = decay

        self.shadow = {
            k: v.clone().detach().cpu()
            for k, v in model.named_parameters() if v.requires_grad
        }

    @torch.no_grad()            
    def update(self, model: nn.Module):

        for k, v in model.named_parameters():
            if k in self.shadow and v.requires_grad:
                self.shadow[k].mul_(self.decay).add_(v.detach().cpu(), alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> dict:

        backup = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
        device = next(model.parameters()).device
        for k, v in model.named_parameters():
            if k in self.shadow and v.requires_grad:
                v.data.copy_(self.shadow[k].to(device))
        return backup

    def restore(self, model: nn.Module, backup: dict):

        for k, v in model.named_parameters():
            if k in backup and v.requires_grad:
                v.data.copy_(backup[k])

    def state_dict(self) -> dict:
        return self.shadow

    def load_state_dict(self, state: dict):
        self.shadow = state

def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  Saved checkpoint → {path}")

def load_checkpoint(path: str, model, optimizer=None, ema: EMA = None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    print(f"  Loaded checkpoint from {path} (epoch {ckpt.get('epoch', '?')})")
    return ckpt.get("epoch", 0)

@torch.no_grad()
def validate_spr(model: ScrubPredictRebuild, val_dl: DataLoader,
                 device: torch.device, max_batches: int = 20) -> dict:

    model.eval()
    totals = {"loss": 0.0, "vq_loss": 0.0, "f0_loss": 0.0,
              "eng_loss": 0.0, "flow_loss": 0.0}
    n = 0
    for batch in val_dl:
        if n >= max_batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        for k in totals:
            totals[k] += out[k].item()
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in totals.items()}

def train_spr(cfg: Config):
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[SPR] Using device: {device}")

    from data.ravdess_dataset import RAVDESSDataset

    train_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="train")
    val_ds   = RAVDESSDataset(cfg.ravdess_path, cfg, split="val")
    print(f"  RAVDESS train: {len(train_ds)} utts | val: {len(val_ds)} utts")

    train_dl = DataLoader(
        train_ds, batch_size=cfg.training.batch_size,
        shuffle=True, collate_fn=collate_fn,
        num_workers=cfg.training.num_workers, pin_memory=True, drop_last=True,
    )
    val_dl   = DataLoader(
        val_ds, batch_size=cfg.training.batch_size,
        shuffle=False, collate_fn=collate_fn,
        num_workers=0,
    )
    print(f"  Train: {len(train_ds)} utts | Val: {len(val_ds)} utts")

    model = ScrubPredictRebuild(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  SPR trainable params: {total_params/1e6:.2f}M")
    ema = EMA(model, decay=cfg.training.ema_decay)

    accum       = cfg.training.grad_accum_steps
    steps_per_epoch = math.ceil(len(train_dl) / accum)
    total_opt_steps = cfg.training.num_epochs * steps_per_epoch
    optimizer   = AdamW(model.parameters(), lr=cfg.training.learning_rate,
                        betas=(0.9, 0.98), weight_decay=1e-2)
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer, cfg.training.warmup_steps, total_opt_steps
    )

    start_epoch   = 0
    best_val_loss = float("inf")
    ckpt_dir      = cfg.checkpoint_dir
    ckpt_path     = os.path.join(ckpt_dir, "spr_latest.pt")
    if os.path.exists(ckpt_path):
        start_epoch = load_checkpoint(ckpt_path, model, optimizer, ema)
        best_val_loss = torch.load(ckpt_path, map_location="cpu").get("best_val_loss", float("inf"))
        print(f"  Resuming from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    global_opt_step = start_epoch * steps_per_epoch
    optimizer.zero_grad()

    for epoch in range(start_epoch, cfg.training.num_epochs):
        model.train()
        t0 = time.time()
        epoch_losses  = {k: 0.0 for k in ["loss", "vq_loss", "f0_loss", "eng_loss", "flow_loss"]}
        accum_count   = 0
        n_opt_updates = 0

        for step, batch in enumerate(train_dl):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            if random.random() < cfg.training.cross_utt_ratio:
                batch["wav_spk_ref"] = torch.roll(batch["wav"], 1, dims=0)

            out  = model(batch)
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
                accum_count  = 0
                n_opt_updates += 1
                global_opt_step += 1

                if global_opt_step % cfg.training.log_every == 0:
                    lr = scheduler.get_last_lr()[0]
                    print(
                        f"  [Ep {epoch+1:3d} | Opt-step {global_opt_step:6d}] "
                        f"loss={out['loss'].item():.4f}  "
                        f"vq={out['vq_loss'].item():.4f}  "
                        f"f0={out['f0_loss'].item():.4f}  "
                        f"flow={out['flow_loss'].item():.4f}  "
                        f"lr={lr:.2e}"
                    )

        val_metrics = validate_spr(model, val_dl, device)
        n_train     = len(train_dl)
        elapsed     = time.time() - t0
        print(
            f"Epoch {epoch+1:3d}/{cfg.training.num_epochs}  "
            f"train_loss={epoch_losses['loss']/n_train:.4f}  "
            f"val_flow={val_metrics['flow_loss']:.4f}  "
            f"val_f0={val_metrics['f0_loss']:.4f}  "
            f"elapsed={elapsed:.0f}s"
        )

        val_loss = val_metrics["flow_loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            backup = ema.apply_shadow(model)
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict(),
                 "best_val_loss": best_val_loss},
                os.path.join(ckpt_dir, "spr_best.pt"),
            )
            ema.restore(model, backup)
            print(f"  ↑ New best val flow_loss: {best_val_loss:.4f}  (spr_best.pt updated)")

        if (epoch + 1) % cfg.training.save_every == 0:
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                 "best_val_loss": best_val_loss},
                ckpt_path,
            )
            save_checkpoint(
                {"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict()},
                os.path.join(ckpt_dir, f"spr_epoch{epoch+1:04d}.pt"),
            )

    backup = ema.apply_shadow(model)
    save_checkpoint(
        {"epoch": cfg.training.num_epochs, "model": model.state_dict(), "ema": ema.state_dict()},
        os.path.join(ckpt_dir, "spr_final.pt"),
    )
    ema.restore(model, backup)
    print("[SPR] Training complete.")
    return model

def train_vocoder(cfg: Config, spr_model: ScrubPredictRebuild):

    device = next(spr_model.parameters()).device
    print(f"\n[Vocoder] Starting HiFi-GAN training on device: {device}")

    from data.ravdess_dataset import RAVDESSDataset
    train_ds = RAVDESSDataset(cfg.ravdess_path, cfg, split="train")
    train_dl = DataLoader(
        train_ds, batch_size=cfg.training.batch_size,
        shuffle=True, collate_fn=collate_fn,
        num_workers=cfg.training.num_workers, drop_last=True, pin_memory=True,
    )

    generator     = HiFiGANGenerator(cfg).to(device)
    mpd           = MultiPeriodDiscriminator().to(device)
    msd           = MultiScaleDiscriminator().to(device)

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

    ckpt_dir   = cfg.checkpoint_dir
    voc_epochs = cfg.training.vocoder_epochs

    start_voc_epoch  = 0
    best_voc_mel     = float("inf")
    voc_ckpt_path    = os.path.join(ckpt_dir, "vocoder_latest.pt")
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
        best_voc_mel    = voc_ckpt.get("best_mel_loss", float("inf"))
        print(f"  [Vocoder] Resumed from epoch {start_voc_epoch}")

    for epoch in range(start_voc_epoch, voc_epochs):
        generator.train(); mpd.train(); msd.train()
        epoch_mel_loss = 0.0

        for step, batch in enumerate(train_dl):
            mel_gt  = batch["mel"].to(device)
            wav_gt  = batch["wav"].to(device)

            expected_wav_len = mel_gt.shape[-1] * cfg.audio.hop_length
            wav_gt = wav_gt[:, :expected_wav_len]
            wav_gt = wav_gt.unsqueeze(1)

            wav_fake = generator(mel_gt)

            opt_d.zero_grad()
            r_mpd, f_mpd, _, _ = mpd(wav_gt,   wav_fake.detach())
            r_msd, f_msd, _, _ = msd(wav_gt,   wav_fake.detach())
            loss_d, _ = discriminator_loss(r_mpd + r_msd, f_mpd + f_msd)
            loss_d.backward()
            nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(msd.parameters()), 1.0)
            opt_d.step()

            opt_g.zero_grad()
            _, f_mpd, rm_mpd, fm_mpd = mpd(wav_gt, wav_fake)
            _, f_msd, rm_msd, fm_msd = msd(wav_gt, wav_fake)

            loss_adv = generator_adversarial_loss(f_mpd + f_msd)
            loss_fm  = feature_matching_loss(rm_mpd + rm_msd, fm_mpd + fm_msd)

            mel_fake  = torch.log(mel_tf(wav_fake.squeeze(1)).clamp(min=1e-5))
            mel_real  = torch.log(mel_tf(wav_gt.squeeze(1)).clamp(min=1e-5))
            loss_mel  = mel_reconstruction_loss(mel_fake, mel_real)

            tc = cfg.training
            loss_g = (tc.vocoder_adv_weight * loss_adv
                      + tc.vocoder_fm_weight  * loss_fm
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
                    f"D={loss_d.item():.3f}  G={loss_g.item():.3f}  "
                    f"mel={loss_mel.item():.3f}  fm={loss_fm.item():.3f}  "
                    f"lr={sched_g.get_last_lr()[0]:.2e}"
                )

        avg_mel = epoch_mel_loss / max(len(train_dl), 1)
        print(f"  [Vocoder] Epoch {epoch+1:3d}/{voc_epochs}  avg_mel={avg_mel:.4f}")

        if avg_mel < best_voc_mel:
            best_voc_mel = avg_mel
            backup = ema_g.apply_shadow(generator)
            save_checkpoint(
                {"generator": generator.state_dict(), "ema_g": ema_g.state_dict(),
                 "best_mel_loss": best_voc_mel},
                os.path.join(ckpt_dir, "vocoder_best.pt"),
            )
            ema_g.restore(generator, backup)
            print(f"    ↑ New best vocoder mel: {best_voc_mel:.4f}  (vocoder_best.pt)")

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
                os.path.join(ckpt_dir, f"vocoder_epoch{epoch+1:04d}.pt"),
            )

    backup = ema_g.apply_shadow(generator)
    save_checkpoint(
        {"generator": generator.state_dict(), "ema_g": ema_g.state_dict()},
        os.path.join(ckpt_dir, "vocoder_final.pt"),
    )
    ema_g.restore(generator, backup)
    print("[Vocoder] Training complete.")
    return generator

if __name__ == "__main__":
    cfg = Config()
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.output_dir, exist_ok=True)

    spr_model = train_spr(cfg)
    train_vocoder(cfg, spr_model)
