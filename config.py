from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class AudioConfig:
    sample_rate: int = 22050
    hubert_sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    speaker_n_mels: int = 40

@dataclass
class ModelConfig:
    hubert_model: str = "facebook/hubert-base-ls960"
    hubert_hidden_size: int = 768

    vq_codebook_size: int = 512
    vq_code_dim: int = 256
    vq_commitment_cost: float = 0.25

    speaker_embed_dim: int = 256
    speaker_encoder_hidden: int = 512
    speaker_encoder_layers: int = 3

    num_emotions: int = 5
    emotion_embed_dim: int = 64

    prosody_hidden_dim: int = 256
    prosody_num_layers: int = 4
    prosody_dropout: float = 0.1

    decoder_hidden_dim: int = 512
    decoder_num_layers: int = 6
    decoder_num_heads: int = 8
    decoder_dropout: float = 0.1
    cfm_num_steps: int = 10

    upsample_rates: List[int] = field(default_factory=lambda: [8, 8, 2, 2])
    upsample_kernel_sizes: List[int] = field(default_factory=lambda: [16, 16, 4, 4])
    upsample_initial_channel: int = 512
    resblock_kernel_sizes: List[int] = field(default_factory=lambda: [3, 7, 11])
    resblock_dilation_sizes: List[List[int]] = field(
        default_factory=lambda: [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
    )

@dataclass
class TrainingConfig:
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 1e-4
    vocoder_learning_rate: float = 2e-4
    grad_clip: float = 1.0

    num_epochs: int = 5
    vocoder_epochs: int = 5
    warmup_steps: int = 500

    ema_decay: float = 0.9999

    vq_weight: float = 0.25
    f0_weight: float = 1.0
    energy_weight: float = 1.0
    cfm_weight: float = 1.0

    vocoder_mel_weight: float = 45.0
    vocoder_fm_weight: float = 2.0
    vocoder_adv_weight: float = 1.0

    vocoder_lr_gamma: float = 0.9999

    train_split: float = 0.95
    max_frames: int = 800
    num_workers: int = 4

    spec_aug_freq_mask: int = 20
    spec_aug_time_mask: int = 60
    spec_aug_num_freq_masks: int = 2
    spec_aug_num_time_masks: int = 2

    cross_utt_ratio: float = 0.75

    sad_aug_ratio: float = 0.30

    save_every: int = 1
    checkpoint_dir: str = "checkpoints"
    log_every: int = 20

@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    dataset_path: str = "datasets/IndicTTS_Assamese_English_Female/english"
    ravdess_path: str = "datasets"
    output_dir: str = "outputs"
    mixed_dataset: bool = True
    checkpoint_dir: str = "checkpoints"

    emotion_map: Dict[str, int] = field(default_factory=lambda: {
        "neutral": 0, "sad": 1, "happy": 2, "angry": 3, "surprised": 4
    })

    sad_f0_mean_scale: float = 0.82
    sad_f0_var_scale: float = 0.55
    sad_duration_scale: float = 1.30
    sad_energy_scale: float = 0.85