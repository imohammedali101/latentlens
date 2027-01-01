"""Nearest-neighbour search with Euclidean distance and ties broken by catalog ID."""
import torch


@torch.no_grad()
def encode(model, images, batch=512):
    """Posterior means: repeating a query needs no new noise."""
    model.eval()
    return torch.cat([model.encode(x)[0] for x in images.split(batch)])


@torch.no_grad()
def topk(queries, catalog, catalog_ids, k=5, batch=256):
    """Catalog IDs of the k nearest items per query, nearest first."""
    if not bool((catalog_ids[1:] > catalog_ids[:-1]).all()):
        order = catalog_ids.argsort()
        catalog, catalog_ids = catalog[order], catalog_ids[order]
    norms = catalog.pow(2).sum(1)
    found = []
    for q in queries.split(batch):
        # squared distance ranks the same as distance
        d = q.pow(2).sum(1, keepdim=True) + norms - 2.0 * (q @ catalog.T)
        found.append(catalog_ids[d.argsort(dim=1, stable=True)[:, :k]])
    return torch.cat(found)
