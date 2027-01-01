"""Negative ELBO terms in nats per image: sum within an image, mean across images."""
import torch
from torch.nn import functional as F


def reconstruction_per_image(logits, x):
    return F.binary_cross_entropy_with_logits(logits, x, reduction="none").flatten(1).sum(1)


def kl_per_dim(mu, logvar):
    """KL(q(z|x) || N(0, I)) for every image and latent dimension."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)


def vae_loss(logits, x, mu, logvar, beta):
    recon = reconstruction_per_image(logits, x).mean()
    kl_dim = kl_per_dim(mu, logvar).mean(0)
    kl = kl_dim.sum()
    return {"total": recon + beta * kl, "recon": recon, "kl": kl, "kl_dim": kl_dim}
