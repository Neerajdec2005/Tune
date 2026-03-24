import re
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

class IndicTTSDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        config,
        split: str = "train",
        emotion_idx: int = 0,
    ):
        self.data_dir = Path(data_dir)
        self.cfg = config
        self.audio = config.audio
        self.split = split
        self.emotion_idx = emotion_idx
        self.max_frames = config.training.max_frames

        self.mel_tf = T.MelSpectrogram(
            sample_rate=self.audio.sample_rate,
            n_fft=self.audio.n_fft,
            hop_length=self.audio.hop_length,
            win_length=self.audio.win_length,
            n_mels=self.audio.n_mels,
            f_min=self.audio.fmin,
            f_max=self.audio.fmax,
            power=1.0,
        )

        self.cache_dir = self.data_dir.resolve() / "_feature_cache"
        self.cache_dir.mkdir(exist_ok=True)

        self.metadata: List[Tuple[str, str, str]] = self._load_metadata()

        n = len(self.metadata)
        n_train = int(n * config.training.train_split)
        self.metadata = self.metadata[:n_train] if split == "train" else self.metadata[n_train:]

    def _load_metadata(self) -> List[Tuple[str, str, str]]:
        txt_path = self.data_dir / "txt.done.data"
        records = []
        with open(txt_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                m = re.match(r'\(\s*(\S+)\s+"(.+?)"\s*\)', line, re.DOTALL)
                if not m:
                    continue
                utt_id = m.group(1).strip()
                text = " ".join(m.group(2).split())
                wav_path = self.data_dir / "wav" / f"{utt_id}.wav"
                if wav_path.exists():
                    records.append((utt_id, text, str(wav_path)))
        return records

    def _load_wav(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.audio.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.audio.sample_rate)
        return wav.squeeze(0)

    def _extract_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel_tf(wav.unsqueeze(0)).squeeze(0)
        return torch.log(mel.clamp(min=1e-5))

    def _extract_f0(self, wav: torch.Tensor) -> torch.Tensor:
        import librosa
        wav_np = wav.numpy().astype(np.float32)
        f0, _, _ = librosa.pyin(
            wav_np,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=self.audio.sample_rate,
            hop_length=self.audio.hop_length,
        )
        return torch.from_numpy(np.nan_to_num(f0, nan=0.0).astype(np.float32))

    @staticmethod
    def _extract_energy(mel: torch.Tensor) -> torch.Tensor:
        return mel.exp().pow(2).mean(0).sqrt()

    def _spec_augment(self, mel: torch.Tensor) -> torch.Tensor:
        tc   = self.cfg.training
        mel  = mel.clone()
        n_mels, T = mel.shape
        fill = mel.mean()

        for _ in range(tc.spec_aug_num_freq_masks):
            f = random.randint(0, tc.spec_aug_freq_mask)
            if f == 0 or n_mels - f <= 0:
                continue
            f0 = random.randint(0, n_mels - f)
            mel[f0 : f0 + f, :] = fill

        for _ in range(tc.spec_aug_num_time_masks):
            t  = random.randint(0, min(tc.spec_aug_time_mask, T // 5))
            if t == 0 or T - t <= 0:
                continue
            t0 = random.randint(0, T - t)
            mel[:, t0 : t0 + t] = fill

        return mel

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> dict:
        utt_id, text, wav_path = self.metadata[idx]

        wav = self._load_wav(wav_path)

        cache_path = self.cache_dir / f"{utt_id}.pt"
        if cache_path.exists():
            cached = torch.load(cache_path, weights_only=True)
            mel, f0, energy = cached["mel"], cached["f0"], cached["energy"]
        else:
            mel    = self._extract_mel(wav)
            f0     = self._extract_f0(wav)
            energy = self._extract_energy(mel)
            try:
                torch.save({"mel": mel, "f0": f0, "energy": energy}, cache_path)
            except (RuntimeError, OSError):
                pass

        T = min(mel.shape[1], f0.shape[0], energy.shape[0])
        mel, f0, energy = mel[:, :T], f0[:T], energy[:T]

        if T > self.max_frames:
            if self.split == "train":
                start = torch.randint(0, T - self.max_frames, (1,)).item()
            else:
                start = 0
            mel    = mel[:, start : start + self.max_frames]
            f0     = f0[start : start + self.max_frames]
            energy = energy[start : start + self.max_frames]
            wav    = wav[start * self.audio.hop_length : (start + self.max_frames) * self.audio.hop_length]
            T      = self.max_frames

        if self.split == "train":
            mel = self._spec_augment(mel)

        emotion_idx = self.emotion_idx
        if self.split == "train" and random.random() < self.cfg.training.sad_aug_ratio:
            emotion_idx = self.cfg.emotion_map.get("sad", 1)
            cfg = self.cfg
            voiced = f0 > 0
            if voiced.any():
                f0_mean = f0[voiced].mean()
                f0 = torch.where(
                    voiced,
                    (f0 - f0_mean) * cfg.sad_f0_var_scale + f0_mean * cfg.sad_f0_mean_scale,
                    f0,
                )
            energy = energy * cfg.sad_energy_scale

        return {
            "utt_id":  utt_id,
            "text":    text,
            "wav":     wav,
            "mel":     mel,
            "f0":      f0,
            "energy":  energy,
            "emotion": torch.tensor(emotion_idx, dtype=torch.long),
            "mel_len": torch.tensor(T, dtype=torch.long),
        }

def collate_fn(batch: List[dict]) -> dict:
    mel_lens  = [b["mel_len"].item() for b in batch]
    max_t     = max(mel_lens)
    n_mels    = batch[0]["mel"].shape[0]
    max_wav   = max(b["wav"].shape[0] for b in batch)

    mels      = torch.zeros(len(batch), n_mels, max_t)
    f0s       = torch.zeros(len(batch), max_t)
    energies  = torch.zeros(len(batch), max_t)
    wavs      = torch.zeros(len(batch), max_wav)
    emotions  = torch.stack([b["emotion"] for b in batch])
    mel_len_t = torch.tensor(mel_lens, dtype=torch.long)

    has_spk_ref = any("wav_spk_ref" in b for b in batch)
    if has_spk_ref:
        max_spk = max(
            b["wav_spk_ref"].shape[0] if "wav_spk_ref" in b else b["wav"].shape[0]
            for b in batch
        )
        wavs_spk = torch.zeros(len(batch), max_spk)

    for i, b in enumerate(batch):
        t = b["mel_len"].item()
        mels[i, :, :t]    = b["mel"]
        f0s[i, :t]        = b["f0"]
        energies[i, :t]   = b["energy"]
        w = b["wav"].shape[0]
        wavs[i, :w]       = b["wav"]
        if has_spk_ref:
            ref = b.get("wav_spk_ref", b["wav"])
            wavs_spk[i, : ref.shape[0]] = ref

    out = {
        "mel":     mels,
        "f0":      f0s,
        "energy":  energies,
        "wav":     wavs,
        "emotion": emotions,
        "mel_len": mel_len_t,
        "utt_ids": [b["utt_id"] for b in batch],
    }
    if has_spk_ref:
        out["wav_spk_ref"] = wavs_spk
    return out