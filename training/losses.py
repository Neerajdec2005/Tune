
import torch
import torch.nn.functional as F

def discriminator_loss(real_outs, fake_outs):

    loss = 0.0
    losses = []
    for ro, fo in zip(real_outs, fake_outs):
        r_loss = torch.mean(F.relu(1.0 - ro))
        f_loss = torch.mean(F.relu(1.0 + fo))
        l      = r_loss + f_loss
        losses.append(l)
        loss   += l
    return loss, losses

def generator_adversarial_loss(fake_outs):

    loss = 0.0
    for fo in fake_outs:
        loss += torch.mean(F.relu(1.0 - fo))
    return loss

def feature_matching_loss(real_fmaps, fake_fmaps):

    loss = 0.0
    for rfm_list, ffm_list in zip(real_fmaps, fake_fmaps):
        for rf, ff in zip(rfm_list, ffm_list):
            loss += F.l1_loss(ff, rf.detach())
    return loss

def mel_reconstruction_loss(mel_pred, mel_real):

    return F.l1_loss(mel_pred, mel_real)
