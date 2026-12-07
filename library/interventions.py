"""Frozen BERT mid-layer hidden states, non-focal MLM gradients, and causal continuation swaps."""
import torch

from .data import pad_rows, to_device
from .encoder import continue_layers, load_masked_encoder
from .runtime import autocast


def collate_interventions(rows):
    batch = pad_rows(rows, {"ids": 0, "word_ids": -1})
    batch["focal"] = torch.tensor([r.get("focal", 0) for r in rows])
    batch["rows"] = rows
    return batch


class BertInterventions:
    def __init__(self, cfg, *, mask_id=103):
        self.cfg = cfg
        self.mask_id = mask_id
        self.encoder = load_masked_encoder(cfg)
        self.model = self.encoder.model
        self.depth = len(self.model.bert.encoder.layer)
        self.dimension = self.model.config.hidden_size

    def batch(self, batch):
        return to_device(batch, self.cfg.runtime.device)

    def states(self, ids, attention, grad=False):
        inputs = {"inputs_embeds": self.model.bert.embeddings.word_embeddings(ids).detach().requires_grad_()} if grad else {"input_ids": ids}
        with autocast(self.cfg):
            return self.model.bert(**inputs, attention_mask=attention, output_hidden_states=True).hidden_states[1:]

    def focal(self, states, batch):
        mask = batch["word_ids"] == batch["focal"][:, None]
        return torch.stack([(h * mask[..., None]).sum(1) / mask.sum(1)[:, None] for h in states], 1)

    def targets(self, batch):
        ids = batch["ids"].clone()
        focal = batch["word_ids"] == batch["focal"][:, None]
        ids[focal] = self.mask_id
        positions = focal.long().argmax(-1)
        h = self.states(ids, batch["attention"])[-1]
        with autocast(self.cfg):
            return self.model.cls(h[torch.arange(len(ids), device=ids.device), positions]).float().log_softmax(-1)

    def other_mask(self, batch, rng, rate):
        eligible = (batch["word_ids"] >= 0) & (batch["word_ids"] != batch["focal"][:, None])
        return (torch.rand(eligible.shape, device=eligible.device, generator=rng) < rate) & eligible

    def masked_states(self, batch, mask, grad=False):
        ids = batch["ids"].clone()
        ids[mask] = self.mask_id
        return self.states(ids, batch["attention"], grad=grad)

    def log_likelihood(self, hidden, batch, mask):
        with autocast(self.cfg):
            logp = self.model.cls(hidden[mask]).float().log_softmax(-1)
        values = logp.gather(1, batch["ids"][mask][:, None]).squeeze(1)
        return values.new_zeros(len(mask)).index_add_(0, mask.nonzero(as_tuple=True)[0], values)

    def outward(self, batch, mask):
        states = self.masked_states(batch, mask, grad=True)
        m = self.log_likelihood(states[-1], batch, mask)
        gradients = torch.autograd.grad(m.sum(), states)
        return self.focal(gradients, batch).detach(), [h.detach() for h in states], m.detach()

    def continue_from(self, hidden, attention, layer):
        with autocast(self.cfg):
            return continue_layers(self.model, hidden, attention, layer)

    def swap(self, hidden, batch, donor, basis):
        focal = batch["word_ids"] == batch["focal"][:, None]
        current = (hidden * focal[..., None]).sum(1) / focal.sum(1)[:, None]
        q = basis.to(device=hidden.device, dtype=torch.float)
        delta = ((donor.float() - current.float()) @ q) @ q.T
        return hidden + focal[..., None] * delta[:, None]
