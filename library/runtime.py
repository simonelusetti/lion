"""Device, precision, memory-cap, and frozen DataParallel runtime helpers."""
import time
import torch


class FrozenDataParallel(torch.nn.DataParallel):
    """Reuse replicas of an immutable encoder across batch forwards."""

    def __init__(self, module, device_ids):
        super().__init__(module, device_ids=device_ids)
        self._frozen_replicas = []

    def replicate(self, module, device_ids):
        if len(device_ids) > len(self._frozen_replicas):
            with torch.inference_mode(False), torch.no_grad():
                self._frozen_replicas = super().replicate(module, device_ids)
        return self._frozen_replicas[:len(device_ids)]

    def _apply(self, fn, recurse=True):
        self._frozen_replicas = []
        return super()._apply(fn, recurse=recurse)


def device_ids(cfg):
    if not str(cfg.runtime.device).startswith("cuda"):
        return []
    first = torch.device(cfg.runtime.device).index or 0
    return list(cfg.runtime.devices) if cfg.runtime.get("devices") is not None else [
        first, *[i for i in range(torch.cuda.device_count()) if i != first]]


def parallel(module, cfg, *, frozen=False):
    ids = device_ids(cfg)
    if not cfg.runtime.get("parallel", False) or len(ids) <= 1:
        return module
    wrapper = FrozenDataParallel if frozen else torch.nn.DataParallel
    return wrapper(module, device_ids=ids)


def configure(cfg, *, threads=None, strict_fp32=False):
    torch.set_num_threads(cfg.runtime.threads if threads is None else threads)
    torch.manual_seed(cfg.seed)
    if strict_fp32:
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        tf32 = bool(cfg.runtime.get("tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    gpu_gib = cfg.runtime.get("gpu_memory_gib")
    if gpu_gib is not None and str(cfg.runtime.device).startswith("cuda"):
        total = torch.cuda.get_device_properties(cfg.runtime.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gib * 2**30 / total), cfg.runtime.device)


def autocast(cfg):
    amp = cfg.runtime.get("amp")
    return torch.autocast(
        device_type=torch.device(cfg.runtime.device).type,
        dtype=torch.float16 if amp == "fp16" else torch.bfloat16,
        enabled=amp in ("bf16", "fp16"),
    )


def sync(cfg):
    if str(cfg.runtime.device).startswith("cuda"):
        torch.cuda.synchronize(cfg.runtime.device)


def pause(cfg):
    seconds = cfg.runtime.get("batch_pause_seconds", cfg.runtime.get("batch_pause", 0))
    if seconds:
        sync(cfg)
        time.sleep(seconds)
