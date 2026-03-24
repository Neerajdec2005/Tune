
import glob
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

class RAVDESSDataset(Dataset):

    _SAD_CODE = "04"

    def __init__(self, ravdess_root: str, config, split: str = "train"):
        self.cfg        = config
        self.audio      = config.audio
        self.split      = split
        self.max_frames = config.training.max_frames
        self.sad_idx    = config.emotion_map.get("sad", 1)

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

        pattern  = str(Path(ravdess_root) / "Actor_*" / f"03-01-{self._SAD_CODE}-*.wav")
        all_wavs = sorted(glob.glob(pattern))
        if not all_wavs:
            raise FileNotFoundError(
                f"No RAVDESS sad files found at {pattern}.\n"
                "Ensure Actor_01/…Actor_24/ folders exist inside ravdess_root."
            )

        n       = len(all_wavs)
        n_train = int(n * 0.8)
        self.wavs: List[str] = all_wavs[:n_train] if split == "train" else all_wavs[n_train:]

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

    def __len__(self) -> int:
        return len(self.wavs)

    def __getitem__(self, idx: int) -> dict:
        wav_path = self.wavs[idx]
        utt_id   = Path(wav_path).stem

        wav    = self._load_wav(wav_path)
        mel    = self._extract_mel(wav)
        f0     = self._extract_f0(wav)
        energy = self._extract_energy(mel)

        T = min(mel.shape[1], f0.shape[0], energy.shape[0])
        mel, f0, energy = mel[:, :T], f0[:T], energy[:T]

        if T > self.max_frames:
            start  = random.randint(0, T - self.max_frames) if self.split == "train" else 0
            mel    = mel[:, start: start + self.max_frames]
            f0     = f0[start: start + self.max_frames]
            energy = energy[start: start + self.max_frames]
            wav    = wav[start * self.audio.hop_length: (start + self.max_frames) * self.audio.hop_length]
            T      = self.max_frames

        return {
            "utt_id":  utt_id,
            "text":    "",
            "wav":     wav,
            "mel":     mel,
            "f0":      f0,
            "energy":  energy,
            "emotion": torch.tensor(self.sad_idx, dtype=torch.long),
            "mel_len": torch.tensor(T, dtype=torch.long),
        }

RAVDESSSadDataset = RAVDESSDataset

import glob
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

_LOAD_CODES = {"01", "02", "03", "04", "05", "08"}

class RAVDESSDataset(Dataset):

    def __init__(self, ravdess_root: str, config, split: str = "train"):
        self.cfg        = config
        self.audio      = config.audio
        self.split      = split
        self.max_frames = config.training.max_frames
        self.sad_idx    = config.emotion_map.get("sad", 1)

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

        pattern  = str(Path(ravdess_root) / "Actor_*" / "03-01-*.wav")
        all_wavs = sorted(glob.glob(pattern))
        if not all_wavs:
            raise FileNotFoundError(
                f"No RAVDESS audio-speech files found at {pattern}.\n"
                "Ensure Actor_01/…Actor_24/ folders exist inside ravdess_root."
            )

        filtered: List[str] = []
        for path in all_wavs:
            parts = Path(path).stem.split("-")
            if len(parts) >= 3 and parts[2] in _LOAD_CODES:
                filtered.append(path)

        if not filtered:
            raise FileNotFoundError(
                f"No RAVDESS files matched emotion codes {_LOAD_CODES}.\n"
                f"Checked: {pattern}"
            )

        n       = len(filtered)
        n_train = int(n * 0.8)
        self.wavs: List[str] = filtered[:n_train] if split == "train" else filtered[n_train:]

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

    def _apply_sad_targets(self, f0: torch.Tensor, energy: torch.Tensor):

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
        return f0, energy

    def __len__(self) -> int:
        return len(self.wavs)

    def __getitem__(self, idx: int) -> dict:
        wav_path = self.wavs[idx]
        utt_id   = Path(wav_path).stem

        wav    = self._load_wav(wav_path)
        mel    = self._extract_mel(wav)
        f0     = self._extract_f0(wav)
        energy = self._extract_energy(mel)

        T = min(mel.shape[1], f0.shape[0], energy.shape[0])
        mel, f0, energy = mel[:, :T], f0[:T], energy[:T]

        if T > self.max_frames:
            start  = random.randint(0, T - self.max_frames) if self.split == "train" else 0
            mel    = mel[:, start: start + self.max_frames]
            f0     = f0[start: start + self.max_frames]
            energy = energy[start: start + self.max_frames]
            wav    = wav[start * self.audio.hop_length: (start + self.max_frames) * self.audio.hop_length]
            T      = self.max_frames

        f0, energy = self._apply_sad_targets(f0, energy)

        return {
            "utt_id":  utt_id,
            "text":    "",
            "wav":     wav,
            "mel":     mel,
            "f0":      f0,
            "energy":  energy,
            "emotion": torch.tensor(self.sad_idx, dtype=torch.long),
            "mel_len": torch.tensor(T, dtype=torch.long),
        }

RAVDESSSadDataset = RAVDESSDataset
