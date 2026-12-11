"""Latih ResNet-56 dari awal di CIFAR-10 dengan resep He dkk. (2016) yang
diikuti Li dkk.:
  SGD, momentum 0.9, weight decay 1e-4, batch 128, lr 0.1,
  lr /10 pada iterasi 32k dan 48k, berhenti di 64k
  (= epoch 82 dan 123 dari 164, 391 iterasi/epoch pada 50k citra).

Juga dipakai untuk kontrol "scratch-train" paper: --plan B melatih
*arsitektur* pruned-B dari inisialisasi acak.

  python -m src.train_baseline                      # baseline
  python -m src.train_baseline --plan B --tag scratch_B
  python -m src.train_baseline --smoke              # cek end-to-end singkat
"""
import argparse
import os
import time

import torch

from .common import env_info, get_device, get_paths, save_json, set_seed
from .data import make_loaders
from .engine import evaluate, fit, make_scaler
from .flops import count_macs_params
from .models import ResNetCifar, save_checkpoint
from .pruning import block_conv_sparsity, paper_plan_mids


def main():
    """Parse argumen, latih, simpan checkpoint + ringkasan JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--plan", choices=["A", "B"], default=None,
                    help="latih arsitektur pruned-A/B dari awal (baris scratch-train di paper)")
    ap.add_argument("--epochs", type=int, default=164)
    ap.add_argument("--milestones", type=int, nargs="+", default=[82, 123])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true", help="latih ulang walau hasil sudah ada")
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.milestones = 2, [1]
    paths = get_paths(args.smoke)
    out_json = os.path.join(paths["runs"], f"{args.tag}.json")
    ckpt_path = os.path.join(paths["ckpt"], f"{args.tag}.pt")
    last_path = os.path.join(paths["ckpt"], f"{args.tag}_last.pt")
    if os.path.exists(out_json) and os.path.exists(ckpt_path) and not args.force:
        print(f"[skip] {out_json} sudah ada (pakai --force untuk melatih ulang)")
        return

    set_seed(args.seed, args.deterministic)
    device = get_device()
    amp = not args.no_amp
    print("device:", device, "| env:", env_info())
    train_loader, test_loader = make_loaders(paths["data"], device, args.bs, args.seed, args.smoke)

    mids = None
    if args.plan:
        mids = paper_plan_mids(ResNetCifar(56), args.plan)
    model = ResNetCifar(56, mids=mids).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=0.1)
    scaler = make_scaler(device, amp)

    # Lanjutkan training setelah terputus (hasil tidak lagi bit-exact).
    start_epoch, history, elapsed_before = 0, [], 0.0
    if os.path.exists(last_path) and not args.force:
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, history = st["epoch"], st["history"]
        elapsed_before = st.get("elapsed_s", 0.0)
        print(f"[resume] lanjut dari epoch {start_epoch}")

    t0 = time.time()

    def on_epoch_end(epoch, hist, scaler_):
        # simpan state tiap epoch agar bisa di-resume
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler_.state_dict(),
                    "epoch": epoch + 1, "history": hist,
                    "elapsed_s": elapsed_before + time.time() - t0}, last_path)

    history, peak = fit(model, train_loader, test_loader, opt, sched, args.epochs, device, amp,
                        on_epoch_end=on_epoch_end, start_epoch=start_epoch, scaler=scaler,
                        history=history)
    train_time = elapsed_before + time.time() - t0
    final = evaluate(model, test_loader, device, amp)
    stats = count_macs_params(model)
    save_checkpoint(model, ckpt_path, {"tag": args.tag, "test_acc": final["acc"]})
    if os.path.exists(last_path):
        os.remove(last_path)

    result = {
        "tag": args.tag, "kind": "scratch" if args.plan else "baseline", "plan": args.plan,
        "method": "none" if not args.plan else f"scratch_{args.plan}", "kd": False,
        "final_acc": final["acc"], "error": 100.0 - final["acc"],
        "best_epoch_acc": max(h["test_acc"] for h in history),
        **stats, "block_conv_sparsity": block_conv_sparsity(model),
        "train_time_s": train_time, "peak_mem_mb": peak,
        "hparams": vars(args), "env": env_info(), "history": history,
    }
    save_json(result, out_json)
    print(f"[selesai] {args.tag}: akurasi test {final['acc']:.2f}% (error {100 - final['acc']:.2f}%), "
          f"waktu training {train_time / 60:.1f} menit -> {ckpt_path}")


if __name__ == "__main__":
    main()
