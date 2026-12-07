"""Float32 L2 multinomial logistic regression (mean-preconditioned L-BFGS) and cosine 1-NN."""
import torch


def folds(labels, count, seed):
    result = torch.empty(len(labels), dtype=torch.long)
    rng = torch.Generator().manual_seed(seed)
    for label in labels.unique(sorted=True):
        ix = (labels == label).nonzero().flatten()
        ix = ix[torch.randperm(len(ix), generator=rng)]
        result[ix] = torch.arange(len(ix)) % count
    return result


def _lbfgs(params, cfg, origin_scale):
    return torch.optim.LBFGS(
        params, lr=1.0, max_iter=cfg.linear.max_iterations,
        tolerance_grad=cfg.linear.tolerance / (1 + origin_scale),
        tolerance_change=1e-9, history_size=10, line_search_fn="strong_wolfe",
    )


def _original_grad_max(weight_grad, bias_grad, origin):
    original = weight_grad + origin[None, :, None] * bias_grad[:, None, :]
    return max(float(original.abs().max()), float(bias_grad.abs().max()))


def fit(x, y, C, cfg, seed=0, assignment=None):
    device = x.device
    origin = x.mean(0)
    x = x - origin
    y = y.to(device)
    classes = int(y.max()) + 1
    nf = cfg.evaluation.folds if assignment is not None else 1
    torch.manual_seed(seed)
    weight = (torch.randn(nf, x.shape[1], classes, device=device) * 0.001).requires_grad_()
    bias = torch.zeros(nf, classes, device=device, requires_grad=True)
    mask = torch.ones(nf, len(y), device=device) if assignment is None else (
        torch.arange(nf, device=device)[:, None] != assignment.to(device)[None]
    ).float()
    counts = mask.sum(-1)
    optimizer = _lbfgs([weight, bias], cfg, float(origin.abs().max()))
    last = {}

    def closure():
        optimizer.zero_grad()
        value = 0.0
        for start in range(0, len(y), cfg.linear.fit_batch_size):
            end = min(start + cfg.linear.fit_batch_size, len(y))
            logits = torch.einsum("nd,fdk->fnk", x[start:end], weight) + bias[:, None]
            losses = -logits.log_softmax(-1).gather(2, y[start:end][None, :, None].expand(nf, -1, 1)).squeeze(-1)
            contribution = (losses * mask[:, start:end] / counts[:, None]).sum()
            contribution.backward()
            value += float(contribution.detach())
        penalty = (weight.square().sum((1, 2)) / (2 * C * counts)).sum()
        penalty.backward()
        value += float(penalty.detach())
        last["gradient_max"] = _original_grad_max(weight.grad, bias.grad, origin)
        return torch.tensor(value, device=device)

    optimizer.step(closure)
    closure()
    state = optimizer.state[weight]
    return {
        "weight": weight.detach(),
        "bias": bias.detach() - torch.einsum("d,fdk->fk", origin, weight.detach()),
        "gradient_max": last["gradient_max"],
        "iterations": int(state.get("n_iter", 0)),
        "function_evaluations": int(state.get("func_evals", 0)),
        "converged_gradient": last["gradient_max"] <= cfg.linear.tolerance,
    }


def predict(model, x, assignment=None):
    w, b = model["weight"], model["bias"]
    output = []
    for start in range(0, len(x), 8192):
        chunk = x[start:start + 8192]
        if assignment is None:
            logits = chunk @ w[0] + b[0]
        else:
            which = assignment[start:start + 8192].to(x.device)
            logits = torch.einsum("nd,ndk->nk", chunk, w[which]) + b[which]
        output.append(logits.argmax(-1).cpu())
    return torch.cat(output)


def nearest_neighbor(x, labels, assignment):
    normalized = torch.nn.functional.normalize(x, dim=-1)
    predicted = torch.empty(len(labels), dtype=torch.long)
    for fold in assignment.unique():
        fit_idx = (assignment != fold).nonzero().flatten()
        test_idx = (assignment == fold).nonzero().flatten()
        for start in range(0, len(test_idx), 256):
            selected = test_idx[start:start + 256]
            predicted[selected] = labels[fit_idx[(normalized[selected] @ normalized[fit_idx].T).argmax(-1).cpu()]]
    return predicted


def fit_words(x, items, cfg):
    """Length buckets of independent word x fold L2 logistic objectives."""
    counts = {word: sum(p["word"] == word for p in items) for word in sorted({p["word"] for p in items})}
    words = sorted(counts, key=counts.get)
    results, models = {}, []
    for start in range(0, len(words), cfg.runtime.wsd_words_per_batch):
        keep = set(words[start:start + cfg.runtime.wsd_words_per_batch])
        values, model = _fit_word_batch(x, [p for p in items if p["word"] in keep], cfg)
        results.update(values)
        models.append(model)
    return results, {"batches": models, "results": results, "device": cfg.runtime.wsd_probe_device}


def _fit_word_batch(x, items, cfg):
    words = sorted({p["word"] for p in items})
    groups = [[p for p in items if p["word"] == word] for word in words]
    device = cfg.runtime.wsd_probe_device
    W, F, N, D = len(words), cfg.evaluation.folds, max(map(len, groups)), x.shape[1]
    classes = [max(p["label"] for p in group) + 1 for group in groups]
    K = max(classes)
    padded = torch.zeros(W, N, D, device=device)
    gold = torch.zeros(W, N, dtype=torch.long, device=device)
    valid = torch.zeros(W, N, dtype=torch.bool, device=device)
    assignment = torch.full((W, N), -1, dtype=torch.long, device=device)
    origins = torch.zeros(W, D, device=device)
    for wi, group in enumerate(groups):
        values = x[torch.tensor([p["bank"] for p in group])].to(device)
        labels = torch.tensor([p["label"] for p in group])
        size = len(group)
        origins[wi] = values.mean(0)
        padded[wi, :size] = values - origins[wi]
        gold[wi, :size], valid[wi, :size] = labels.to(device), True
        assignment[wi, :size] = folds(labels, F, cfg.seed).to(device)
    train = (torch.arange(F, device=device)[None, :, None] != assignment[:, None]) & valid[:, None]
    counts = train.sum(-1).float()
    torch.manual_seed(cfg.seed)
    weight = (torch.randn(W, F, D, K, device=device) * 0.001).requires_grad_()
    bias = torch.zeros(W, F, K, device=device, requires_grad=True)
    permitted = torch.arange(K, device=device)[None, None, None, :] < torch.tensor(classes, device=device)[:, None, None, None]
    optimizer = _lbfgs([weight, bias], cfg, float(origins.abs().max()))

    def logits():
        w = weight.permute(0, 2, 1, 3).reshape(W, D, F * K)
        return ((padded @ w).reshape(W, N, F, K).permute(0, 2, 1, 3) + bias[:, :, None]).masked_fill(~permitted, -1e9)

    def closure():
        optimizer.zero_grad()
        z = logits()
        loss = -z.log_softmax(-1).gather(3, gold[:, None, :, None].expand(W, F, N, 1)).squeeze(-1)
        objective = (loss * train / counts[:, :, None]).sum() + (weight.square().sum((2, 3)) / (2 * counts)).sum()
        objective.backward()
        return objective

    optimizer.step(closure)
    closure()
    with torch.no_grad():
        z = logits()
        results = {}
        for wi, (word, group) in enumerate(zip(words, groups)):
            size = len(group)
            predicted = z[wi, assignment[wi, :size], torch.arange(size, device=device)].argmax(-1)
            gradient = _original_grad_max(weight.grad[wi], bias.grad[wi], origins[wi])
            results[word] = {
                "linear_accuracy": float((predicted == gold[wi, :size]).float().mean()),
                "gradient_max": gradient,
                "converged_gradient": gradient <= cfg.linear.tolerance,
                "iterations": int(optimizer.state[weight].get("n_iter", 0)),
            }
    return results, {
        "words": words, "weight": weight.detach().cpu(),
        "bias": (bias.detach() - torch.einsum("wd,wfdk->wfk", origins, weight.detach())).cpu(),
        "assignment": assignment.cpu(), "sizes": [len(g) for g in groups], "classes": classes, "results": results,
    }
