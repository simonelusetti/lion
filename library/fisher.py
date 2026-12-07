"""Pullback MLM Fisher calculus (exact JVP/VJP & unbiased Monte Carlo score estimator) and linear erasure."""
import torch
from torch.func import jvp


def centered_tangent(p, v):
    """Anchor-shifted tangent centering; preserves dominant-class precision when p is near one-hot."""
    anchor = v[torch.arange(len(p), device=p.device), p.argmax(-1)]
    shifted = v - anchor[:, None]
    return shifted - (p * shifted).sum(-1, keepdim=True)


class LayerTail:
    """Propagate a focal token hidden state through BERT layers [layer:] and the frozen MLM head."""

    def __init__(self, model, hidden, attention, focal, layer, output=None):
        self.model = model
        self.hidden = hidden.detach()
        self.attention = attention
        self.focal_pos = focal
        self.output = focal if output is None else output
        self.layer = layer
        self.focal = torch.arange(hidden.shape[1], device=hidden.device)[None] == focal[:, None]
        self.bias = (~attention)[:, None, None].to(hidden.dtype) * torch.finfo(hidden.dtype).min
        self.h0 = hidden[torch.arange(len(hidden), device=hidden.device), focal].detach()

    def subset(self, indices):
        return LayerTail(self.model, self.hidden[indices], self.attention[indices],
                         self.focal_pos[indices], self.layer, self.output[indices])

    def logits(self, h):
        if self.layer == len(self.model.bert.encoder.layer) and torch.equal(self.output, self.focal_pos):
            return self.model.cls(h)
        states = torch.where(self.focal[..., None], h[:, None], self.hidden)
        for block in self.model.bert.encoder.layer[self.layer:]:
            states = block(states, attention_mask=self.bias)
        return self.model.cls(states[torch.arange(len(h), device=h.device), self.output])

    def directional(self, h, w, temperature=1.0):
        z, v = jvp(self.logits, (h,), (w,))
        p = (z / temperature).softmax(-1)
        v = centered_tangent(p, v / temperature)
        return (p * v.square()).sum(-1)

    def fvp(self, h, w, temperature=1.0):
        h = h.detach().requires_grad_()
        z, v = jvp(self.logits, (h,), (w,))
        z, v = z / temperature, v / temperature
        p = z.detach().softmax(-1)
        q = p * centered_tangent(p, v)
        return torch.autograd.grad(z, h, grad_outputs=q)[0].detach()

    def local(self, h, U, temperature=1.0):
        values, p = [], None
        for direction in U.T:
            z, v = jvp(self.logits, (h,), (direction[None].expand_as(h),))
            p = (z / temperature).softmax(-1).detach()
            values.append(centered_tangent(p, (v / temperature).detach()))
        vectors = torch.stack(values, -1)
        entropy = -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
        return torch.einsum("nv,nva,nvb->nab", p, vectors, vectors), entropy


def forward_scores(model, ids, attention, output, layers, temperature=1.0, samples=16):
    """Run one forward pass capturing intermediate layers and full-vocab posterior draws."""
    embedding = model.bert.embeddings(input_ids=ids).detach().requires_grad_()
    bias = (~attention)[:, None, None].float() * torch.finfo(torch.float32).min
    states, hidden = {}, embedding
    for layer_idx, block in enumerate(model.bert.encoder.layer, 1):
        hidden = block(hidden, attention_mask=bias)
        if layer_idx in layers:
            states[layer_idx] = hidden
    logits = model.cls(hidden[torch.arange(len(ids), device=ids.device), output])
    logp = (logits / temperature).log_softmax(-1)
    sampled = torch.multinomial(logp.detach().exp(), samples, replacement=True)
    return states, logp, sampled


def collect_gradients(states, logp, sampled, focal, layers):
    """Unbiased Monte Carlo score gradients d/dh log p(y^(s) | h) at focal positions."""
    bi = torch.arange(len(focal), device=focal.device)
    output = {layer: [] for layer in layers}
    for s in range(sampled.shape[1]):
        score = logp.gather(1, sampled[:, s:s + 1]).sum()
        grad = torch.autograd.grad(score, tuple(states[layer] for layer in layers),
                                   retain_graph=s + 1 < sampled.shape[1])
        for layer, g in zip(layers, grad):
            output[layer].append(g[bi, focal].detach())
    return {layer: torch.stack(values, 1) for layer, values in output.items()}


def class_geometry(h, y, num_classes):
    """Mean, orthonormal concept subspace U, covariance, and scale-matched ridge."""
    mean = h.mean(0)
    x = h - mean
    one = torch.nn.functional.one_hot(y, num_classes).float()
    cross = x.T @ (one - one.mean(0)) / len(x)
    u, _, _ = torch.linalg.svd(cross, full_matrices=False)
    U = u[:, :num_classes - 1]
    cov = x.T @ x / len(x)
    ridge = 1e-5 * cov.trace() / h.shape[1]
    return mean, U, cov, ridge


def leace(cov, U, ridge):
    solution = torch.linalg.solve(cov + ridge * torch.eye(len(cov), device=cov.device), U)
    return solution @ torch.linalg.inv(U.T @ solution)


def curved_solver(x, S, U, ridge):
    """Exact Kronecker/KKT linear erasure minimizing quadratic local-Fisher collateral damage."""
    r, d = U.shape[1], U.shape[0]
    Q = torch.cat([torch.cat([x.T @ (S[:, a, b, None] * x) / len(x) for b in range(r)], 1) for a in range(r)], 0)
    constraint = torch.kron(torch.eye(r, device=x.device), U.T.contiguous())
    target = torch.eye(r, device=x.device).flatten()
    solution = torch.linalg.solve(Q + ridge * torch.eye(r * d, device=x.device), constraint.T)
    w = solution @ torch.linalg.solve(constraint @ solution, target)
    return w.reshape(r, d).T
