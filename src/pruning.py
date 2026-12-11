"""Structured filter pruning (Li dkk., ICLR 2017) dan unstructured magnitude
pruning (gaya Han dkk., NeurIPS 2015) untuk ResNet-56.

Structured: di setiap blok, filter conv1 diurutkan menurut norma L1 bobotnya
(jumlah |w| di semua in_channels x k x k), top-k disimpan, lalu dibangun ulang
jaringan dense yang lebih kecil:
  conv1.weight[keep], bn1.{weight,bias,running_mean,running_var}[keep],
  conv2.weight[:, keep].
Karena hanya conv1 yang dipangkas dan lebar input blok tidak berubah, seleksi
"independent" dan "greedy" (paper Sec. 3.2) memberi hasil yang sama untuk
ResNet CIFAR.

Jumlah filter yang disimpan = int(n * (1 - ratio)) (dibulatkan ke bawah).
Dengan pembulatan ini, plan A/B mereproduksi pengurangan FLOP paper (10.4% / 27.6%).

Unstructured: global magnitude pruning pada kumpulan bobot yang sama dengan
yang disentuh structured, yaitu 54 conv di dalam blok residual (conv stem dan
fc tetap dense). Mask membuat bobot menjadi nol tetapi bentuk tensor tetap.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

from .models import ResNetCifar

# Li dkk., Tabel 1 / Sec. 4.2. Rasio per stage (16, 32, 64 kanal).
PAPER_PLANS = {
    "A": {"skip": [16, 20, 38, 54], "ratios": [0.1, 0.1, 0.1]},
    "B": {"skip": [16, 18, 20, 34, 38, 54], "ratios": [0.6, 0.3, 0.1]},
}


def keep_count(n, ratio):
    """Jumlah filter yang disimpan dari n filter."""
    return max(1, int(n * (1.0 - ratio)))


def plan_mids(model: ResNetCifar, ratios_per_stage, skip_layers=()):
    """Lebar conv1 setiap blok setelah pruning."""
    mids = []
    for b, blk in enumerate(model.blocks):
        n = blk.conv1.out_channels
        if model.conv1_layer_id(b) in skip_layers:
            mids.append(n)
        else:
            mids.append(keep_count(n, ratios_per_stage[model.block_stage(b)]))
    return mids


def paper_plan_mids(model, plan):
    """Lebar conv1 untuk plan A atau B dari paper."""
    p = PAPER_PLANS[plan]
    return plan_mids(model, p["ratios"], p["skip"])


def uniform_plan_mids(model, ratio):
    """Rasio yang sama untuk semua blok, tanpa skip."""
    return plan_mids(model, [ratio] * 3, ())


def select_filters(conv1_weight, k, criterion="l1", generator=None):
    """Indeks k filter yang disimpan menurut kriteria."""
    n = conv1_weight.shape[0]
    if criterion == "l1":                 # paper: buang yang norma L1-nya terkecil
        score = conv1_weight.abs().sum(dim=(1, 2, 3))
        idx = torch.topk(score, k, largest=True).indices
    elif criterion == "largest_removed":  # kontrol: buang yang terbesar
        score = conv1_weight.abs().sum(dim=(1, 2, 3))
        idx = torch.topk(score, k, largest=False).indices
    elif criterion == "random":           # kontrol: buang acak
        idx = torch.randperm(n, generator=generator)[:k].to(conv1_weight.device)
    else:
        raise ValueError(criterion)
    return torch.sort(idx).values


@torch.no_grad()
def structured_prune(model: ResNetCifar, mids, criterion="l1", seed=0):
    """Kembalikan ResNet BARU yang benar-benar lebih kecil dengan lebar conv1 = mids."""
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    new = ResNetCifar(depth=model.depth, mids=mids).to(device)
    new.load_state_dict(_non_block_state(model), strict=False)
    for b, (old_blk, new_blk) in enumerate(zip(model.blocks, new.blocks)):
        keep = select_filters(old_blk.conv1.weight, mids[b], criterion, gen)
        new_blk.conv1.weight.copy_(old_blk.conv1.weight[keep])
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(new_blk.bn1, name).copy_(getattr(old_blk.bn1, name)[keep])
        new_blk.bn1.num_batches_tracked.copy_(old_blk.bn1.num_batches_tracked)
        new_blk.conv2.weight.copy_(old_blk.conv2.weight[:, keep])
        new_blk.bn2.load_state_dict(old_blk.bn2.state_dict())
    return new


def _non_block_state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("blocks.")}


def block_convs(model):
    """54 conv di dalam blok residual."""
    return [m for blk in model.blocks for m in (blk.conv1, blk.conv2)]


def unstructured_prune(model: ResNetCifar, sparsity):
    """Global magnitude pruning (L1) pada conv blok. Mengembalikan SALINAN dengan
    mask torch.nn.utils.prune (mask tetap aktif selama fine-tuning)."""
    new = copy.deepcopy(model)
    params = [(m, "weight") for m in block_convs(new)]
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=sparsity)
    return new


def make_permanent(model):
    """Tanam mask ke bobot (wajib sebelum simpan / ekspor ONNX)."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)) and tprune.is_pruned(m):
            tprune.remove(m, "weight")
    return model


def block_conv_sparsity(model, reference_total=None):
    """Fraksi bobot conv blok yang hilang relatif terhadap ResNet-56 utuh.
    Berlaku untuk kedua metode: structured membuang baris/kolom, unstructured membuat nol."""
    nonzero = sum(int((m.weight != 0).sum()) for m in block_convs(model))
    if reference_total is None:
        ref = ResNetCifar(depth=model.depth)
        reference_total = sum(m.weight.numel() for m in block_convs(ref))
    return 1.0 - nonzero / reference_total
