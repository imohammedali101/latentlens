"""Small convolutional VAE with a diagonal Gaussian posterior and Bernoulli decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.latent = latent
        self.enc_conv1 = nn.Conv2d(1, 32, 4, stride=2, padding=1)   # 28 -> 14
        self.enc_conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)  # 14 -> 7
        self.enc_fc = nn.Linear(64 * 7 * 7, 256)
        self.enc_mu = nn.Linear(256, latent)
        self.enc_logvar = nn.Linear(256, latent)
        self.dec_fc1 = nn.Linear(latent, 256)
        self.dec_fc2 = nn.Linear(256, 64 * 7 * 7)
        self.dec_conv1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)  # 7 -> 14
        self.dec_conv2 = nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)   # 14 -> 28

    def encode(self, x):
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = F.relu(self.enc_fc(h.flatten(1)))
        return self.enc_mu(h), self.enc_logvar(h)

    def reparameterize(self, mu, logvar, eps):
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z):
        """Returns Bernoulli logits; apply a sigmoid to view pixels."""
        h = F.relu(self.dec_fc1(z))
        h = F.relu(self.dec_fc2(h)).view(-1, 64, 7, 7)
        h = F.relu(self.dec_conv1(h))
        return self.dec_conv2(h)

    def forward(self, x, generator=None):
        mu, logvar = self.encode(x)
        eps = torch.randn(mu.shape, generator=generator, device=mu.device)
        return self.decode(self.reparameterize(mu, logvar, eps)), mu, logvar
