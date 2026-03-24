import torch
from config import Config
from models.full_model import ScrubPredictRebuild
from models.vocoder import HiFiGANGenerator

cfg = Config()
device = "cpu"

spr = ScrubPredictRebuild(cfg).to(device)
voc = HiFiGANGenerator(cfg).to(device)

def count(model, name):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name:30s}  total={total/1e6:.2f}M  trainable={trainable/1e6:.2f}M")
    for n, m in model.named_children():
        p = sum(x.numel() for x in m.parameters())
        print(f"  {n:28s}  {p/1e6:.2f}M")

count(spr, "ScrubPredictRebuild (SPR)")
print()
count(voc, "HiFiGAN Vocoder")
