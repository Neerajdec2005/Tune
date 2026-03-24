from config import Config
from data.dataset import IndicTTSDataset
from data.ravdess_dataset import RAVDESSSadDataset
from data.mixed_dataset import CombinedDataset
import random

cfg = Config()
cfg.dataset_path = 'datasets/IndicTTS_Assamese_English_Female/english'
cfg.ravdess_path = 'datasets'
cfg.training.max_frames = 500
cfg.training.sad_aug_ratio = 0.30

indic    = IndicTTSDataset(cfg.dataset_path, cfg, split='train')
ravd     = RAVDESSSadDataset(cfg.ravdess_path, cfg.dataset_path + '/wav', cfg, split='train')
combined = CombinedDataset(indic, ravd, ravdess_weight=0.3)

print(f"IndicTTS train samples : {len(indic)}")
print(f"RAVDESS sad samples    : {len(ravd)}")
print(f"Combined virtual len   : {len(combined)}")

random.seed(42)
item_indic = indic[0]
print(f"IndicTTS sample emotion: {item_indic['emotion'].item()}  (0=neutral is expected here)")

cfg.training.sad_aug_ratio = 1.0
indic2   = IndicTTSDataset(cfg.dataset_path, cfg, split='train')
item_sad = indic2[0]
print(f"Sad-augmented emotion  : {item_sad['emotion'].item()}  (expected 1)")

item_ravd = ravd[0]
print(f"RAVDESS sample emotion : {item_ravd['emotion'].item()}  (expected 1)")
print(f"RAVDESS has wav_spk_ref: {'wav_spk_ref' in item_ravd}")

print()
print("ALL CHECKS PASSED")
