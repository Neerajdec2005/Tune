
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchaudio
import soundfile as sf

from config import Config
from models.full_model import ScrubPredictRebuild
from models.vocoder import HiFiGANGenerator

_DEFAULT_SPK_REF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "IndicTTS_Assamese_English_Female",
    "english", "wav", "ASF001-EN-ST01U1.wav",
)

def load_wav(path: str, target_sr: int) -> torch.Tensor:

    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav

def run_inference(
    wav_content_path:  str,
    wav_speaker_path:  str,
    emotion:           str,
    spr_ckpt:          str,
    voc_ckpt:          str,
    out_path:          str,
    n_steps:           int = 10,
    same_speaker:      bool = True,
):

    cfg    = Config()
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Infer] Device : {device}")
    print(f"[Infer] Content: {wav_content_path}")
    print(f"[Infer] Speaker: {wav_speaker_path}")
    print(f"[Infer] Emotion: {emotion}")

    spr = ScrubPredictRebuild(cfg).to(device)
    spr_state = torch.load(spr_ckpt, map_location=device)
    spr.load_state_dict(spr_state["model"] if "model" in spr_state else spr_state)
    spr.eval()

    vocoder = HiFiGANGenerator(cfg).to(device)
    voc_state = torch.load(voc_ckpt, map_location=device)
    vocoder.load_state_dict(
        voc_state["generator"] if "generator" in voc_state else voc_state
    )
    vocoder.eval()
    vocoder.remove_weight_norm()

    wav_content = load_wav(wav_content_path, cfg.audio.sample_rate).to(device)
    T_mel  = wav_content.shape[-1] // cfg.audio.hop_length
    mel_len = torch.tensor([T_mel], dtype=torch.long, device=device)

    if same_speaker:

        wav_speaker = wav_content
        print("[Infer] Mode   : emotion-only (accent preserved from input)")
    else:
        wav_speaker = load_wav(wav_speaker_path, cfg.audio.sample_rate).to(device)
        print("[Infer] Mode   : accent + emotion conversion")

    emotion_idx = cfg.emotion_map.get(emotion.lower())
    if emotion_idx is None:
        raise ValueError(f"Unknown emotion '{emotion}'. Valid: {list(cfg.emotion_map)}")
    emotion_t = torch.tensor([emotion_idx], dtype=torch.long, device=device)

    with torch.no_grad():
        mel_pred = spr.synthesise(
            wav_content     = wav_content,
            mel_len         = mel_len,
            emotion         = emotion_t,
            config          = cfg,
            wav_speaker_ref = wav_speaker,
            n_cfm_steps     = n_steps,
        )

        wav_pred = vocoder(mel_pred)
        wav_out  = wav_pred.squeeze().cpu().numpy()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, wav_out, cfg.audio.sample_rate)
    print(f"[Infer] Output saved → {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SPR wav-in → wav-out: any accent/emotion → Indian English + SAD",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--wav_content", required=True,
        help="Input waveform to convert (any speaker, any accent, any emotion).",
    )
    parser.add_argument(
        "--wav_speaker", default=_DEFAULT_SPK_REF,
        help="Indian-English reference speaker WAV for target accent/timbre. "
             "Defaults to an IndicTTS Female sample.",
    )
    parser.add_argument("--emotion",  default="sad",
                        help="Target emotion: sad | neutral | happy | angry | surprised")
    parser.add_argument("--spr_ckpt", required=True,
                        help="SPR model checkpoint (.pt)")
    parser.add_argument("--voc_ckpt", required=True,
                        help="HiFi-GAN vocoder checkpoint (.pt)")
    parser.add_argument("--out",      default="outputs/output.wav",
                        help="Output WAV path")
    parser.add_argument("--steps",    type=int, default=10,
                        help="Number of CFM ODE solver steps (10 is fast, 50 is high quality)")
    parser.add_argument("--no_same_speaker", action="store_true",
                        help="Use a custom --wav_speaker instead of the input wav as speaker reference")
    args = parser.parse_args()

    run_inference(
        wav_content_path = args.wav_content,
        wav_speaker_path = args.wav_speaker,
        emotion          = args.emotion,
        spr_ckpt         = args.spr_ckpt,
        voc_ckpt         = args.voc_ckpt,
        out_path         = args.out,
        n_steps          = args.steps,
        same_speaker     = not args.no_same_speaker,
    )

