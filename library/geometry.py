"""Spectral decompositions, linear representation operators, and matched-rank subspace views."""
import torch


def spectral(matrix, *, descending=False, double=False):
    m = matrix.double() if double else matrix
    eig, vec = torch.linalg.eigh((m + m.T) / 2)
    eig = eig.clamp_min(0)
    return (eig.flip(0), vec.flip(1)) if descending else (eig, vec)


def square_root(matrix):
    values, vectors = spectral(matrix, descending=True, double=True)
    return (vectors * values.sqrt()[None]) @ vectors.T


def orthogonal(matrix, tolerance=1e-8):
    if not matrix.numel():
        return matrix[:, :0]
    u, s, _ = torch.linalg.svd(matrix.double(), full_matrices=False)
    return u[:, s > tolerance]


def overhang(outward, inward, threshold=0.5):
    residual = outward - inward @ (inward.T @ outward)
    return orthogonal(residual, threshold)


def spectral_diagnostics(values, ranks=(16, 64, 128, 256)):
    total = values.sum()
    if total <= 0:
        return {"effective_rank": 0.0, **{f"explained_{r}": 0.0 for r in ranks}}
    p = values / total
    return {
        "effective_rank": float((-(p[p > 0] * p[p > 0].log()).sum()).exp()),
        **{f"explained_{r}": float(values[:r].sum() / total) for r in ranks},
    }


def pca_remove(cov, k):
    _, vec = spectral(cov)
    q = vec[:, -k:]
    return torch.eye(len(cov), device=cov.device, dtype=cov.dtype) - q @ q.T


def top_k_basis(matrix, k, *, weighted=False, ridge=1e-4):
    eig, vec = spectral(matrix)
    basis = vec[:, -k:]
    if not weighted:
        return basis
    eps = ridge * eig.sum() / len(eig)
    return basis * (eig[-k:] + eps).sqrt()


def random_basis(dim, k, seed, device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(dim, k, generator=g, dtype=torch.double)
    return torch.linalg.qr(noise, mode="reduced").Q.to(device=device, dtype=dtype)


def fisher_metric(matrix, alpha, *, ridge=1e-4, trace_normalize=False):
    m = matrix / (matrix.trace() / len(matrix)).clamp_min(1e-30) if trace_normalize else matrix
    eig, vec = spectral(m)
    eps = ridge if trace_normalize else ridge * eig.sum() / len(eig)
    return (vec * (eig + eps).pow(alpha)) @ vec.T


def generalized_fisher(numerator, denominator, *, ridge=1e-4):
    """Symmetric whitened generalized Fisher map G_den^{-1/2} (G_den^{-1/2} G_num G_den^{-1/2})^{1/2} G_den^{-1/2}."""
    de, dv = spectral(denominator)
    inv = (dv * (de + ridge * de.sum() / len(de)).rsqrt()) @ dv.T
    ce, cv = spectral(inv @ numerator @ inv)
    return inv @ ((cv * ce.sqrt()) @ cv.T) @ inv


def type_subtraction(indices, bank_rows, type_vocabulary, type_means, device):
    vocab = {word: i for i, word in enumerate(type_vocabulary)}
    source, target, weight, known = [], [], [], 0
    for local, i in enumerate(indices):
        row = bank_rows[i]
        pieces = set(row["pieces"])
        any_known = False
        for word, positions in row["positions"].items():
            count = len(pieces.intersection(positions))
            if count and row["words"][word].lower() in vocab:
                source.append(local)
                target.append(vocab[row["words"][word].lower()])
                weight.append(count / len(pieces))
                any_known = True
        known += any_known
    output = torch.zeros(len(indices), type_means.shape[-1], device=device)
    if source:
        means = type_means[target].to(device)
        output.index_add_(0, torch.tensor(source, device=device), means * torch.tensor(weight, device=device)[:, None])
    return output, {"known_at_least_one_type_share": known / max(1, len(indices)), "focal_examples": len(indices)}


class ProjectionView:
    ndim = 3

    def __init__(self, raw, specs):
        self.raw, self.specs = raw, specs

    def __getitem__(self, ids):
        x = self.raw[ids].float()
        views = []
        for operation, basis in self.specs:
            q = basis.float()
            projected = (x @ q) @ q.T
            views.append(projected if operation == "keep" else x - projected if operation == "erase" else x)
        return torch.stack(views, 1)


class ConcatenatedView:
    ndim = 3

    def __init__(self, raw, masked):
        self.raw, self.masked = raw, masked

    def __getitem__(self, ids):
        return torch.cat((self.raw[ids], self.masked[ids]), -1)[:, None].float()
