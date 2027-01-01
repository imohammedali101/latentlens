"""Measured byte counts for search features and model weights."""


def index_bytes(features):
    return features.numel() * features.element_size()


def encoder_bytes(model):
    """Weights needed to turn a query into a search code."""
    modules = (model.enc_conv1, model.enc_conv2, model.enc_fc, model.enc_mu, model.enc_logvar)
    return sum(p.numel() * p.element_size() for m in modules for p in m.parameters())
