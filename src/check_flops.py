"""Cek awal (CPU, beberapa detik, tanpa training): apakah ResNet-56 implementasi ini + tafsiran
penomoran layer paper mereproduksi kolom FLOP/parameter Tabel 1 Li dkk.?

  python -m src.check_flops
"""
import argparse
import os

from .common import get_paths, save_json
from .flops import count_macs_params
from .models import ResNetCifar
from .pruning import paper_plan_mids, structured_prune

PAPER = {  # Li dkk. (2017), Tabel 1
    "ResNet-56": {"macs": 1.25e8, "params": 8.5e5, "macs_red": None, "params_red": None},
    "ResNet-56-pruned-A": {"macs": 1.12e8, "params": 7.7e5, "macs_red": 10.4, "params_red": 9.4},
    "ResNet-56-pruned-B": {"macs": 9.09e7, "params": 7.3e5, "macs_red": 27.6, "params_red": 13.7},
}


def main():
    """Bandingkan MAC/parameter baseline, pruned-A, pruned-B dengan paper."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths = get_paths(args.smoke)

    base = ResNetCifar(56)
    b = count_macs_params(base)
    rows = {"ResNet-56": (b, base.mids)}
    for plan in ("A", "B"):
        m = structured_prune(base, paper_plan_mids(base, plan))
        rows[f"ResNet-56-pruned-{plan}"] = (count_macs_params(m), m.mids)

    out = {}
    print(f"{'model':22s} {'MAC replikasi':>14s} {'paper':>9s} {'turun%':>9s} {'paper':>6s} | "
          f"{'param replikasi':>16s} {'paper':>8s} {'turun%':>9s} {'paper':>6s}")
    for name, (s, mids) in rows.items():
        p = PAPER[name]
        mr = 100 * (1 - s["macs_dense"] / b["macs_dense"])
        pr = 100 * (1 - s["params"] / b["params"])
        print(f"{name:22s} {s['macs_dense']:11.4g} {p['macs']:9.3g} {mr:9.1f} "
              f"{p['macs_red'] if p['macs_red'] is not None else '-':>6} | "
              f"{s['params']:11.4g} {p['params']:8.2g} {pr:9.1f} "
              f"{p['params_red'] if p['params_red'] is not None else '-':>6}")
        out[name] = {"ours": {**s, "macs_reduction_pct": mr, "params_reduction_pct": pr,
                              "mids": mids}, "paper": p}
    save_json(out, os.path.join(paths["results"], "flops_check.json"))


if __name__ == "__main__":
    main()
