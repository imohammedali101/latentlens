"""The VAE's intermediate values for one image, computed with the training code (used by the app)."""
import torch
from torch.nn import functional as F

from src import loss, search


@torch.no_grad()
def trace(model, x, eps):
    """Follow one image (1,1,28,28) through the model using the given noise (latent,)."""
    model.eval()
    mu, logvar = model.encode(x)
    z = model.reparameterize(mu, logvar, eps.to(mu.device))
    logits = model.decode(z)
    pixel_loss = F.binary_cross_entropy_with_logits(logits, x, reduction="none")[0, 0]
    kl_dim = loss.kl_per_dim(mu, logvar)[0]
    return {
        "mu": mu[0], "logvar": logvar[0], "sigma": torch.exp(0.5 * logvar[0]), "eps": eps.to(mu.device),
        "z": z[0], "recon": torch.sigmoid(logits)[0, 0], "pixel_loss": pixel_loss,
        "R": loss.reconstruction_per_image(logits, x).item(), "kl_dim": kl_dim, "K": kl_dim.sum().item(),
    }


@torch.no_grad()
def decode_images(model, codes):
    """Codes (N, latent) to images (N, 28, 28)."""
    return torch.sigmoid(model.decode(codes))[:, 0]


def features(model, images):
    """What search compares: posterior means, or the pixels when there is no model."""
    return images.flatten(1) if model is None else search.encode(model, images)


@torch.no_grad()
def nearest(query, catalog, catalog_ids, k=5):
    """Row numbers of the k nearest catalog items and their Euclidean distances."""
    found = search.topk(query, catalog, catalog_ids, k)[0]
    order = catalog_ids.argsort()
    rows = order[torch.searchsorted(catalog_ids[order], found)]
    return rows, (catalog[rows] - query[0]).norm(dim=1)


@torch.no_grad()
def activations(model, x):
    """What each layer produces for one image (1,1,28,28), as {name: (maps, height, width)}."""
    model.eval()

    def square(v):
        side = int(round(v.numel() ** 0.5))
        return v.reshape(1, side, v.numel() // side) if side * side == v.numel() else v.reshape(1, 1, -1)

    a = F.relu(model.enc_conv1(x))
    b = F.relu(model.enc_conv2(a))
    h = F.relu(model.enc_fc(b.flatten(1)))
    mu = model.enc_mu(h)
    u = F.relu(model.dec_fc1(mu))
    v = F.relu(model.dec_fc2(u)).view(-1, 64, 7, 7)
    w = F.relu(model.dec_conv1(v))
    return {"input": x[0], "conv1": a[0], "conv2": b[0], "summary": square(h[0]), "code": square(mu[0]),
            "expand": square(u[0]), "unpack": v[0], "deconv": w[0], "output": torch.sigmoid(model.dec_conv2(w))[0]}


def code_map(codes, query, ids, sample=1500, seed=0, k=5):
    """3D positions for a sample of the catalogue, the query, and its k nearest in the full code space."""
    from experiments.b_size import fit_pca, project  # imported here: experiments import from src

    mean, comps = fit_pca(codes, 3)
    near = nearest(query, codes, ids, k)[0].tolist()
    picked = torch.randperm(len(codes), generator=torch.Generator().manual_seed(seed))[:sample].tolist()
    rows = list(dict.fromkeys(near + picked))
    kept = project(codes, mean, comps).var(0).sum() / codes.var(0).sum()
    return {"rows": rows, "neighbours": list(range(len(near))), "kept": float(kept),
            "points": project(codes[rows], mean, comps), "query": project(query, mean, comps)[0]}
