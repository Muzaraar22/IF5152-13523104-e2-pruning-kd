"""Gambar hasil + tabel ringkasan Paper vs Replikasi (results/summary.md).

  python -m src.make_plots
"""
import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .common import get_paths, load_json  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
METHOD_COLOR = {"l1_uniform": BLUE, "l1_paper": BLUE, "unstructured": ORANGE,
                "random_uniform": AQUA}
METHOD_NAME = {"l1_uniform": "Structured (filter L1)", "unstructured": "Unstructured (magnitude)"}

PAPER_T1 = {  # Li dkk. 2017, Tabel 1 (CIFAR-10) + Tabel 3 (Titan X, batch 128)
    "baseline": {"error": 6.96, "macs_red": None, "params_red": None, "time_saved": None},
    "A": {"error": 6.90, "macs_red": 10.4, "params_red": 9.4, "time_saved": None},
    "B": {"error": 6.94, "macs_red": 27.6, "params_red": 13.7, "time_saved": 24.4},
    "scratch_B": {"error": 8.69},
}
SKIPPED_LAYERS = {16, 18, 20, 34, 38, 54}  # layer yang di-skip paper pada plan A/B


def style():
    """Gaya plot seragam, ukuran disesuaikan untuk kolom IEEE."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.size": 7,
        "axes.edgecolor": BASE, "axes.labelcolor": INK, "axes.titlesize": 7.5,
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "legend.fontsize": 6, "lines.linewidth": 1.4, "lines.markersize": 4,
    })


def load_runs(paths):
    """Semua results/runs/*.json, dikunci dengan tag."""
    runs = {}
    for p in glob.glob(os.path.join(paths["runs"], "*.json")):
        r = load_json(p)
        runs[r["tag"]] = r
    return runs


def load_bench(paths):
    """results/benchmark.csv sebagai dict tag -> baris (angka sudah float)."""
    p = os.path.join(paths["results"], "benchmark.csv")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        rows = list(csv.DictReader(f))

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    return {r["tag"]: {k: num(v) for k, v in r.items()} for r in rows}


def savefig(fig, paths, name):
    fig.tight_layout()
    out = os.path.join(paths["figures"], name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("ditulis", out)


def sweep(runs, method, kd):
    """Run satu metode (CE atau KD), diurutkan menurut sparsity."""
    pts = [r for r in runs.values() if r.get("method") == method and bool(r.get("kd")) == kd]
    return sorted(pts, key=lambda r: r["block_conv_sparsity"])


def fig_accuracy(runs, paths):
    """Akurasi vs sparsity: tanpa retrain, retrain CE, retrain KD."""
    base = runs.get("baseline")
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    for method in ("l1_uniform", "unstructured"):
        c = METHOD_COLOR[method]
        ce, kd = sweep(runs, method, False), sweep(runs, method, True)
        if not ce:
            continue
        xs = [100 * r["block_conv_sparsity"] for r in ce]
        name = METHOD_NAME[method].split(" ")[0]
        ax.plot(xs, [r["oneshot_acc"] for r in ce], ":", color=c, marker="o", mfc="white",
                label=f"{name}: tanpa retrain")
        ax.plot(xs, [r["final_acc"] for r in ce], "--", color=c, marker="s", label=f"{name}: retrain CE")
        if kd:
            ax.plot([100 * r["block_conv_sparsity"] for r in kd], [r["final_acc"] for r in kd],
                    "-", color=c, marker="D", label=f"{name}: retrain KD")
    if base:
        ax.axhline(base["final_acc"], color=BASE, lw=0.8)
        ax.text(0.99, base["final_acc"] + 1.2, f"baseline {base['final_acc']:.2f}%", color=INK2,
                fontsize=6, ha="right", transform=ax.get_yaxis_transform())
    ax.set_xlabel("Bobot conv blok yang dibuang (%)")
    ax.set_ylabel("Akurasi test CIFAR-10 (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, columnspacing=0.8,
              handlelength=2.2)
    savefig(fig, paths, "fig_akurasi_vs_sparsity.png")


def fig_latency(runs, bench, paths):
    """Latensi relatif terhadap baseline vs sparsity, tiga skenario."""
    if not bench or "baseline" not in bench:
        return
    b = bench["baseline"]
    panels = [("ort_cpu_b1_ms", "ONNX Runtime CPU, batch 1"),
              ("ort_cpu_b32_ms", "ONNX Runtime CPU, batch 32"),
              ("gpu_b128_ms", "PyTorch GPU, batch 128")]
    panels = [p for p in panels if isinstance(b.get(p[0]), float)]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.3), sharey=True)
    axes = [axes] if len(panels) == 1 else axes
    for ax, (key, title) in zip(axes, panels):
        for method in ("l1_uniform", "unstructured"):
            pts = [r for r in sweep(runs, method, False) if r["tag"] in bench]
            if not pts:
                continue
            xs = [0] + [100 * r["block_conv_sparsity"] for r in pts]
            ys = [1.0] + [bench[r["tag"]][key] / b[key] for r in pts]
            ax.plot(xs, ys, color=METHOD_COLOR[method], marker="o", label=METHOD_NAME[method])
        ax.axhline(1.0, color=BASE, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Bobot conv blok yang dibuang (%)")
    axes[0].set_ylabel("Latensi relatif (1.0 = baseline)")
    axes[0].legend(loc="lower left")
    savefig(fig, paths, "fig_latensi_vs_sparsity.png")


def fig_onnx_size(runs, bench, paths):
    """Ukuran file ONNX mentah vs gzip."""
    if not bench or "baseline" not in bench:
        return
    b = bench["baseline"]
    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    for method in ("l1_uniform", "unstructured"):
        pts = [r for r in sweep(runs, method, False) if r["tag"] in bench]
        if not pts:
            continue
        xs = [0] + [100 * r["block_conv_sparsity"] for r in pts]
        raw = [b["onnx_bytes"] / 1e6] + [bench[r["tag"]]["onnx_bytes"] / 1e6 for r in pts]
        gz = [b["onnx_gzip_bytes"] / 1e6] + [bench[r["tag"]]["onnx_gzip_bytes"] / 1e6 for r in pts]
        c = METHOD_COLOR[method]
        name = METHOD_NAME[method].split(" ")[0]
        ax.plot(xs, raw, "-", color=c, marker="o", label=f"{name}: file .onnx")
        ax.plot(xs, gz, "--", color=c, marker="s", label=f"{name}: setelah gzip")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Bobot conv blok yang dibuang (%)")
    ax.set_ylabel("Ukuran (MB)")
    ax.legend()
    savefig(fig, paths, "fig_ukuran_onnx.png")


def fig_training_curves(runs, paths):
    """Kurva error test per epoch untuk training dari awal."""
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for tag, c in (("baseline", BLUE), ("scratch_B", ORANGE)):
        r = runs.get(tag)
        if not r or not r.get("history"):
            continue
        h = r["history"]
        ax.plot([e["epoch"] for e in h], [100 - e["test_acc"] for e in h], color=c,
                label=f"{tag}: error akhir {r['error']:.2f}%")
    ax.axhline(PAPER_T1["baseline"]["error"], color=BASE, lw=0.8, ls="--")
    ax.text(2, PAPER_T1["baseline"]["error"] + 0.6, "paper ResNet-56: 6.96%", color=INK2, fontsize=6)
    ax.set_ylim(0, 30)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error test (%)")
    ax.legend()
    savefig(fig, paths, "fig_kurva_training.png")


def fig_sensitivity(paths):
    """Sensitivitas per layer (90% filter dibuang, tanpa retrain) + perbandingan kriteria."""
    p = os.path.join(paths["results"], "sensitivity.json")
    if not os.path.exists(p):
        return
    s = load_json(p)
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    pts = [e for e in s["per_layer"] if abs(e["ratio"] - 0.9) < 1e-6]
    for e in pts:
        skip = e["layer_id"] in SKIPPED_LAYERS
        ax.bar(e["layer_id"], s["baseline_acc"] - e["acc"], width=1.4,
               color=ORANGE if skip else BLUE)
    for x in (19, 37):  # batas stage
        ax.axvline(x + 0.5, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("Nomor layer (conv1 blok)")
    ax.set_ylabel("Penurunan akurasi (pp)")
    ax.set_xticks(range(2, 56, 4))
    ax.legend(handles=[Patch(color=ORANGE, label="di-skip paper (plan A/B)"),
                       Patch(color=BLUE, label="dipangkas paper")], loc="upper left")
    savefig(fig, paths, "fig_sensitivitas.png")

    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    cr = s["criterion"]
    xs = [100 * r["ratio"] for r in cr]
    ax.plot(xs, [r["l1_smallest"] for r in cr], color=BLUE, marker="o", label="buang L1 terkecil (paper)")
    ax.plot(xs, [r["random_mean"] for r in cr], color=AQUA, marker="s", label="buang acak (rata-rata)")
    ax.plot(xs, [r["l1_largest"] for r in cr], color=ORANGE, marker="D", label="buang L1 terbesar")
    ax.set_xlabel("Filter conv1 yang dibuang di setiap blok (%)")
    ax.set_ylabel("Akurasi test tanpa retrain (%)")
    ax.legend()
    savefig(fig, paths, "fig_kriteria.png")


def fmt(v, nd=2, pct=False):
    if v is None or v == "":
        return "-"
    return f"{v:.{nd}f}{'%' if pct else ''}"


def summary(runs, bench, paths):
    """Tulis results/summary.md: tabel Paper vs Replikasi dan tabel sweep."""
    lines = ["# Ringkasan hasil (dibuat otomatis oleh src/make_plots.py)", ""]
    lines += ["## Paper (Li dkk. 2017, Tabel 1/3) vs replikasi ini: ResNet-56, CIFAR-10", "",
              "| Model | Error paper | Error replikasi (retrain CE) | Error replikasi (retrain KD) | "
              "MAC turun (paper) | MAC turun (replikasi) | Param turun (paper) | Param turun (replikasi) | "
              "Waktu hemat paper (Titan X, b128) | Hemat ORT-CPU b1 | Hemat GPU b128 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    b = bench.get("baseline", {})

    def saved(tag, key):
        if tag in bench and isinstance(b.get(key), float) and isinstance(bench[tag].get(key), float):
            return f"{100 * (1 - bench[tag][key] / b[key]):.1f}%"
        return "-"

    base = runs.get("baseline")
    if base:
        lines.append(f"| ResNet-56 | 6.96% | {fmt(base['error'], pct=True)} | - | - | - | - | - | - | - | - |")
    for plan in ("A", "B"):
        ce, kd = runs.get(f"resnet56_pruned{plan}"), runs.get(f"resnet56_pruned{plan}_kd")
        if not ce:
            continue
        p = PAPER_T1[plan]
        lines.append(
            f"| ResNet-56-pruned-{plan} | {p['error']}% | {fmt(ce['error'], pct=True)} | "
            f"{fmt(kd['error'], pct=True) if kd else '-'} | {p['macs_red']}% | "
            f"{100 * ce['macs_dense_reduction']:.1f}% | {p['params_red']}% | "
            f"{100 * ce['params_reduction']:.1f}% | {fmt(p['time_saved'], 1, True)} | "
            f"{saved(ce['tag'], 'ort_cpu_b1_ms')} | {saved(ce['tag'], 'gpu_b128_ms')} |")
    if "scratch_B" in runs:
        lines.append(f"| pruned-B dilatih dari awal | 8.69% | {fmt(runs['scratch_B']['error'], pct=True)} "
                     "| - | - | - | - | - | - | - | - |")

    lines += ["", "## Sweep: structured vs unstructured, dengan/tanpa KD", "",
              "| Run | Sparsity conv blok | Akurasi tanpa retrain | Akurasi setelah retrain | MAC dense turun | "
              "MAC non-nol turun | ONNX MB | ONNX gzip MB | ORT-CPU b1 ms | ORT-CPU b32 ms | GPU b128 ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(runs.values(), key=lambda r: (r.get("method", ""), r.get("block_conv_sparsity") or 0,
                                                 bool(r.get("kd"))))
    for r in order:
        bb = bench.get(r["tag"], {})
        lines.append(
            f"| {r['tag']} | {100 * (r.get('block_conv_sparsity') or 0):.1f}% | "
            f"{fmt(r.get('oneshot_acc'), pct=True)} | {fmt(r['final_acc'], pct=True)} | "
            f"{fmt(100 * r['macs_dense_reduction'], 1, True) if 'macs_dense_reduction' in r else '-'} | "
            f"{fmt(100 * r['macs_nonzero_reduction'], 1, True) if 'macs_nonzero_reduction' in r else '-'} | "
            f"{fmt(bb.get('onnx_bytes', 0) / 1e6) if bb else '-'} | "
            f"{fmt(bb.get('onnx_gzip_bytes', 0) / 1e6) if bb else '-'} | "
            f"{fmt(bb.get('ort_cpu_b1_ms')) if bb else '-'} | {fmt(bb.get('ort_cpu_b32_ms')) if bb else '-'} | "
            f"{fmt(bb.get('gpu_b128_ms')) if isinstance(bb.get('gpu_b128_ms'), float) else '-'} |")
    out = os.path.join(paths["results"], "summary.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("ditulis", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths = get_paths(args.smoke)
    style()
    runs, bench = load_runs(paths), load_bench(paths)
    fig_accuracy(runs, paths)
    fig_latency(runs, bench, paths)
    fig_onnx_size(runs, bench, paths)
    fig_training_curves(runs, paths)
    fig_sensitivity(paths)
    summary(runs, bench, paths)


if __name__ == "__main__":
    main()
