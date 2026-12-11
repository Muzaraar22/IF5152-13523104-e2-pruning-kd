"""Dua analisis murah, hanya evaluasi, pada baseline terlatih (tanpa retrain):

1. Sensitivitas per layer (Li dkk. Sec. 3.2 / Fig. 3): pangkas conv1 SATU blok
   pada beberapa rasio, sisanya utuh, ukur akurasi test. Untuk mengecek klaim
   paper bahwa layer yang di-skip (16, 18, 20, 34, 38, 54) adalah yang sensitif.
2. Kriteria pemilihan filter (Li dkk. Sec. 4.4): pangkas semua blok secara
   seragam dengan membuang filter L1 terkecil (paper) vs acak vs L1 terbesar.

Catatan: paper memakai validation set; CIFAR-10 tidak punya, jadi yang dilaporkan
akurasi test. Tidak ada hasil di sini yang dipakai untuk men-tuning model.

  python -m src.sensitivity
"""
import argparse
import os

from .common import get_device, get_paths, save_json, set_seed
from .data import make_loaders
from .engine import evaluate
from .models import load_checkpoint
from .pruning import keep_count, structured_prune, uniform_plan_mids

RATIOS = [0.2, 0.4, 0.6, 0.8, 0.9]
CRIT_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]


def main():
    """Jalankan analisis sensitivitas per layer dan perbandingan kriteria."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-repeats", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths = get_paths(args.smoke)
    set_seed(args.seed)
    device = get_device()
    base, _ = load_checkpoint(args.baseline or os.path.join(paths["ckpt"], "baseline.pt"), device)
    _, test_loader = make_loaders(paths["data"], device, 128, args.seed, args.smoke)
    base_acc = evaluate(base, test_loader, device)["acc"]
    print(f"akurasi baseline {base_acc:.2f}%")

    blocks = range(len(base.blocks)) if not args.smoke else range(3)
    per_layer = []
    for b in blocks:
        layer_id = base.conv1_layer_id(b)
        for r in RATIOS:
            mids = list(base.mids)
            mids[b] = keep_count(base.mids[b], r)
            acc = evaluate(structured_prune(base, mids, "l1"), test_loader, device)["acc"]
            per_layer.append({"block": b, "layer_id": layer_id, "stage": base.block_stage(b),
                              "ratio": r, "acc": acc, "drop": base_acc - acc})
        worst = per_layer[-1]
        print(f"layer {layer_id:2d} (stage {base.block_stage(b) + 1}): akurasi saat 90% dipangkas = "
              f"{worst['acc']:.2f}%")

    criterion = []
    ratios = CRIT_RATIOS if not args.smoke else [0.5]
    for r in ratios:
        mids = uniform_plan_mids(base, r)
        row = {"ratio": r}
        row["l1_smallest"] = evaluate(structured_prune(base, mids, "l1"), test_loader, device)["acc"]
        row["l1_largest"] = evaluate(structured_prune(base, mids, "largest_removed"),
                                     test_loader, device)["acc"]
        rand = [evaluate(structured_prune(base, mids, "random", seed=s), test_loader, device)["acc"]
                for s in range(args.random_repeats)]
        row["random_mean"] = sum(rand) / len(rand)
        row["random_all"] = rand
        criterion.append(row)
        print(f"seragam {r:.0%}: L1 terkecil {row['l1_smallest']:.2f}% | acak "
              f"{row['random_mean']:.2f}% | L1 terbesar {row['l1_largest']:.2f}%")

    save_json({"baseline_acc": base_acc, "per_layer": per_layer, "criterion": criterion},
              os.path.join(paths["results"], "sensitivity.json"))


if __name__ == "__main__":
    main()
