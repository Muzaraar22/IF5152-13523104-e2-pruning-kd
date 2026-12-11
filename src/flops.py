"""Hitung multiply-accumulate (MAC) dan parameter.

Konvensi mengikuti Li dkk.: hanya conv dan fully-connected yang dihitung
(BN, ReLU, penjumlahan residual, pooling tidak). Paper menyebut MAC sebagai
"FLOP" (ResNet-56 = 1.25e8), jadi di sini juga begitu.

  macs_dense   - yang benar-benar dieksekusi kernel dense (berdasarkan shape)
  macs_nonzero - MAC "teoretis" kalau semua bobot nol dilewati
                 (= bobot non-nol x posisi output). Untuk unstructured pruning,
                 selisih kedua angka ini adalah inti masalahnya.
"""
import torch
import torch.nn as nn


@torch.no_grad()
def count_macs_params(model, input_size=(1, 3, 32, 32)):
    """MAC dense, MAC non-nol, jumlah parameter, dan parameter non-nol per citra."""
    device = next(model.parameters()).device
    stats = {"macs_dense": 0, "macs_nonzero": 0}
    hooks = []

    def conv_hook(m, inp, out):
        out_pos = out.shape[2] * out.shape[3]
        stats["macs_dense"] += m.weight.numel() * out_pos
        stats["macs_nonzero"] += int((m.weight != 0).sum()) * out_pos

    def fc_hook(m, inp, out):
        stats["macs_dense"] += m.weight.numel()
        stats["macs_nonzero"] += int((m.weight != 0).sum())

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(fc_hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(*input_size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    params_total, params_nonzero = 0, 0
    for name, p in model.named_parameters():
        # kalau mask torch.nn.utils.prune terpasang, bobot efektif = weight_orig * mask
        if name.endswith("weight_orig"):
            mod = model.get_submodule(name.rsplit(".", 1)[0])
            eff = mod.weight
            params_total += eff.numel()
            params_nonzero += int((eff != 0).sum())
        else:
            params_total += p.numel()
            params_nonzero += int((p != 0).sum())
    stats["params"] = params_total
    stats["params_nonzero"] = params_nonzero
    return stats
