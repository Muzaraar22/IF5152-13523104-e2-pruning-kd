"""Pangkas baseline yang sudah dilatih, lalu retrain (opsional dengan knowledge distillation).

Retraining mengikuti Li dkk. Sec. 4: lr konstan 0.001 selama 40 epoch.
Momentum (0.9) dan weight decay (1e-4) TIDAK disebut paper untuk tahap
retraining - di sini diasumsikan sama dengan baseline (celah yang dicatat).

Metode
  l1_paper        plan A atau B dari paper (rasio per stage + skip layer sensitif)
  l1_uniform      kriteria filter L1 yang sama, satu rasio untuk semua blok, tanpa skip
  random_uniform  filter acak (kontrol untuk kriteria L1)
  unstructured    global magnitude pruning bobot conv blok (gaya Han dkk.)

  python -m src.finetune --method l1_paper --plan B --tag resnet56_prunedB
  python -m src.finetune --method l1_paper --plan B --kd --tag resnet56_prunedB_kd
  python -m src.finetune --method unstructured --ratio 0.9 --epochs 20 --tag unstructured_0.9
"""
import argparse
import os
import time

import torch

from .common import env_info, get_device, get_paths, save_json, set_seed
from .data import make_loaders
from .engine import evaluate, fit
from .flops import count_macs_params
from .models import load_checkpoint, save_checkpoint
from .pruning import (block_conv_sparsity, make_permanent, paper_plan_mids, structured_prune,
                      uniform_plan_mids, unstructured_prune)


def apply_pruning(model, method, plan=None, ratio=None, seed=0):
    """Terapkan metode pruning yang dipilih; mengembalikan model baru."""
    if method == "l1_paper":
        return structured_prune(model, paper_plan_mids(model, plan), "l1", seed)
    if method == "l1_uniform":
        return structured_prune(model, uniform_plan_mids(model, ratio), "l1", seed)
    if method == "random_uniform":
        return structured_prune(model, uniform_plan_mids(model, ratio), "random", seed)
    if method == "unstructured":
        return unstructured_prune(model, ratio)
    raise ValueError(method)


def main():
    """Pangkas -> evaluasi tanpa retrain -> retrain (CE/KD) -> simpan."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None, help="default: <ckpt_dir>/baseline.pt")
    ap.add_argument("--method", required=True,
                    choices=["l1_paper", "l1_uniform", "random_uniform", "unstructured"])
    ap.add_argument("--plan", choices=["A", "B"])
    ap.add_argument("--ratio", type=float)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--kd", action="store_true", help="distilasi dari baseline yang belum dipangkas")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.method == "l1_paper" and not args.plan:
        ap.error("--plan wajib untuk l1_paper")
    if args.method != "l1_paper" and args.ratio is None:
        ap.error("--ratio wajib untuk metode ini")
    if args.smoke:
        args.epochs = min(args.epochs, 1)

    paths = get_paths(args.smoke)
    out_json = os.path.join(paths["runs"], f"{args.tag}.json")
    ckpt_path = os.path.join(paths["ckpt"], f"{args.tag}.pt")
    if os.path.exists(out_json) and os.path.exists(ckpt_path) and not args.force:
        print(f"[skip] {out_json} sudah ada (pakai --force)")
        return

    set_seed(args.seed, args.deterministic)
    device = get_device()
    amp = not args.no_amp
    base_path = args.baseline or os.path.join(paths["ckpt"], "baseline.pt")
    baseline, _ = load_checkpoint(base_path, device)
    train_loader, test_loader = make_loaders(paths["data"], device, args.bs, args.seed, args.smoke)

    base_acc = evaluate(baseline, test_loader, device, amp)["acc"]
    base_stats = count_macs_params(baseline)

    model = apply_pruning(baseline, args.method, args.plan, args.ratio, args.seed).to(device)
    oneshot_acc = evaluate(model, test_loader, device, amp)["acc"]
    print(f"[{args.tag}] baseline {base_acc:.2f}% -> setelah pruning, sebelum retrain {oneshot_acc:.2f}%")

    teacher = baseline if args.kd else None
    t0 = time.time()
    history, peak = [], None
    if args.epochs > 0:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                              weight_decay=args.wd)
        history, peak = fit(model, train_loader, test_loader, opt, None, args.epochs, device, amp,
                            teacher=teacher, T=args.T, alpha=args.alpha)
    train_time = time.time() - t0

    make_permanent(model)  # unstructured: tanam nol ke bobot
    final_acc = evaluate(model, test_loader, device, amp)["acc"]
    stats = count_macs_params(model)
    save_checkpoint(model, ckpt_path, {"tag": args.tag, "test_acc": final_acc})

    result = {
        "tag": args.tag, "kind": "pruned", "method": args.method, "plan": args.plan,
        "ratio": args.ratio, "kd": args.kd,
        "baseline_acc": base_acc, "oneshot_acc": oneshot_acc,
        "final_acc": final_acc, "error": 100.0 - final_acc,
        **stats,
        "macs_dense_reduction": 1 - stats["macs_dense"] / base_stats["macs_dense"],
        "macs_nonzero_reduction": 1 - stats["macs_nonzero"] / base_stats["macs_nonzero"],
        "params_reduction": 1 - stats["params"] / base_stats["params"],
        "params_nonzero_reduction": 1 - stats["params_nonzero"] / base_stats["params_nonzero"],
        "block_conv_sparsity": block_conv_sparsity(model),
        "mids": model.mids, "train_time_s": train_time, "peak_mem_mb": peak,
        "hparams": vars(args), "env": env_info(), "history": history,
    }
    save_json(result, out_json)
    print(f"[selesai] {args.tag}: {final_acc:.2f}% | MAC -{100 * result['macs_dense_reduction']:.1f}% "
          f"(non-nol -{100 * result['macs_nonzero_reduction']:.1f}%) | "
          f"param -{100 * result['params_reduction']:.1f}% | {train_time / 60:.1f} menit")


if __name__ == "__main__":
    main()
