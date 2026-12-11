"""Analisis latensi dari results/benchmark.csv (tanpa GPU, tanpa training).

Tiga hal yang dihitung:
1. Noise pengukuran. Baseline dan semua model unstructured punya arsitektur dense
   yang identik (nol tetap dihitung), jadi sebaran latensinya = noise pengukuran.
   Median kelompok ini dipakai sebagai latensi acuan (lebih stabil daripada satu run).
   Pasangan CE/KD dengan arsitektur yang sama juga memberi estimasi noise.
2. Penghematan latensi nyata vs pengurangan MAC teoretis untuk setiap arsitektur.
3. Model "padding kanal": jumlah kanal conv1 dibulatkan ke atas ke kelipatan 8
   (lebar blok SIMD AVX2 untuk fp32). Kalau runtime memproses kanal per blok 8,
   MAC efektifnya adalah MAC hasil padding ini.

  python -m src.analisis_latensi
"""
import argparse
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common import get_paths  # noqa: E402
from .make_plots import BASE, BLUE, INK2, ORANGE, load_bench, load_runs, style  # noqa: E402

WIDTHS = (16, 32, 64)
N_BLOCK = 9
FULL_MIDS = [w for w in WIDTHS for _ in range(N_BLOCK)]
COLS = {"ort_cpu_b1_ms": "ORT-CPU b1", "ort_cpu_b32_ms": "ORT-CPU b32",
        "gpu_b1_ms": "GPU b1", "gpu_b128_ms": "GPU b128"}


def macs_from_mids(mids, pad=1):
    """MAC conv+fc ResNet-56 per citra; pad>1 membulatkan lebar conv1 ke kelipatan pad."""
    total = 3 * 16 * 9 * 32 * 32 + 64 * 10
    inp, b = 16, 0
    for s, w in enumerate(WIDTHS):
        hw = 32 // (2 ** s)
        for _ in range(N_BLOCK):
            m = math.ceil(mids[b] / pad) * pad
            total += inp * m * 9 * hw * hw + m * w * 9 * hw * hw
            inp, b = w, b + 1
    return total


def arch_label(run):
    if run.get("method") == "l1_paper":
        return f"plan {run['plan']}"
    return f"seragam {int(round(100 * run['ratio']))}%"


def stage_widths(mids):
    """Lebar conv1 yang paling sering muncul di tiap stage."""
    return tuple(st.mode(mids[s * N_BLOCK:(s + 1) * N_BLOCK]) for s in range(3))


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    syy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / (sxx * syy)


def analyse(runs, bench):
    """Kembalikan acuan, noise, baris structured, dan baris unstructured."""
    dense_tags = [t for t, r in runs.items()
                  if t in bench and r.get("method") in ("none", "unstructured")]
    ref = {c: st.median(bench[t][c] for t in dense_tags) for c in COLS}
    noise = {c: (100 * (min(bench[t][c] for t in dense_tags) / ref[c] - 1),
                 100 * (max(bench[t][c] for t in dense_tags) / ref[c] - 1)) for c in COLS}
    m0, p0 = macs_from_mids(FULL_MIDS), macs_from_mids(FULL_MIDS, 8)

    groups = {}
    for t, r in runs.items():
        if t in bench and r.get("method") in ("l1_paper", "l1_uniform"):
            groups.setdefault(tuple(r["mids"]), []).append(r)
    structured = []
    for mids, rs in groups.items():
        row = {"label": arch_label(rs[0]), "widths": stage_widths(list(mids)),
               "aligned": all(m % 8 == 0 for m in mids),
               "mac_cut": 100 * (1 - macs_from_mids(list(mids)) / m0),
               "pad_cut": 100 * (1 - macs_from_mids(list(mids), 8) / p0),
               "n": len(rs), "acc": {("KD" if r.get("kd") else "CE"): r["final_acc"] for r in rs}}
        for c in COLS:
            v = [bench[r["tag"]][c] for r in rs]
            row[c] = 100 * (1 - st.mean(v) / ref[c])
            row[c + "_pair"] = 100 * (max(v) - min(v)) / ref[c]
        structured.append(row)
    structured.sort(key=lambda r: r["mac_cut"])

    unstructured = []
    for t, r in runs.items():
        if t in bench and r.get("method") == "unstructured" and not r.get("kd"):
            row = {"label": f"unstructured {int(round(100 * r['ratio']))}%",
                   "mac_cut": 100 * r["macs_nonzero_reduction"]}
            for c in COLS:
                row[c] = 100 * (1 - bench[t][c] / ref[c])
            unstructured.append(row)
    unstructured.sort(key=lambda r: r["mac_cut"])
    return ref, noise, structured, unstructured


def write_md(ref, noise, structured, unstructured, path):
    L = ["# Analisis latensi (dibuat oleh src/analisis_latensi.py)", "",
         "Acuan = median latensi kelompok arsitektur dense (baseline + 8 model unstructured).", "",
         "| Skenario | Acuan (ms) | Sebaran kelompok dense |", "|---|---|---|"]
    for c, name in COLS.items():
        L.append(f"| {name} | {ref[c]:.2f} | {noise[c][0]:+.1f}% .. {noise[c][1]:+.1f}% |")
    L += ["", "## Arsitektur structured: penghematan latensi (%) vs pengurangan MAC (%)", "",
          "Angka dalam kurung = selisih latensi dua model berarsitektur sama (CE vs KD), "
          "% dari acuan.", "",
          "| Arsitektur | Lebar conv1 (s1,s2,s3) | Kelipatan 8? | MAC turun | MAC turun (padding 8) | "
          + " | ".join(COLS.values()) + " |",
          "|---|---|---|---|---|" + "---|" * len(COLS)]
    for r in structured:
        L.append(f"| {r['label']} | {r['widths']} | {'ya' if r['aligned'] else 'tidak'} | "
                 f"{r['mac_cut']:.1f} | {r['pad_cut']:.1f} | "
                 + " | ".join(f"{r[c]:.1f} ({r[c + '_pair']:.1f})" for c in COLS) + " |")
    L += ["", "## Unstructured: penghematan latensi (%) vs pengurangan MAC non-nol (%)", "",
          "| Run | MAC non-nol turun | " + " | ".join(COLS.values()) + " |",
          "|---|---|" + "---|" * len(COLS)]
    for r in unstructured:
        L.append(f"| {r['label']} | {r['mac_cut']:.1f} | " + " | ".join(f"{r[c]:.1f}" for c in COLS) + " |")
    L += ["", "## Korelasi Pearson (arsitektur structured)", "",
          "| Skenario | r dengan MAC turun | r dengan MAC turun (padding 8) |", "|---|---|---|"]
    for c, name in COLS.items():
        ys = [r[c] for r in structured]
        L.append(f"| {name} | {pearson([r['mac_cut'] for r in structured], ys):.3f} | "
                 f"{pearson([r['pad_cut'] for r in structured], ys):.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("ditulis", path)


def make_figure(noise, structured, unstructured, path):
    """Dua panel: penghematan latensi nyata vs pengurangan MAC (ORT b32, GPU b128)."""
    panels = [("ort_cpu_b32_ms", "ONNX Runtime CPU (1 thread), batch 32"),
              ("gpu_b128_ms", "PyTorch GPU (cuDNN), batch 128")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (c, title) in zip(axes, panels):
        lo, hi = noise[c]
        ax.axhspan(-hi, -lo, color=BASE, alpha=0.18, lw=0, label="rentang noise (arsitektur dense)")
        ax.plot([0, 100], [0, 100], color=BASE, lw=0.8, ls="--")
        ax.text(70, 74, "hemat = MAC turun", color=INK2, fontsize=6, rotation=33)
        ax.scatter([r["mac_cut"] for r in structured], [r["pad_cut"] for r in structured],
                   marker="D", s=14, facecolor="none", edgecolor=INK2, lw=0.8,
                   label="prediksi padding ke kelipatan 8", zorder=2)
        for r in structured:
            ax.scatter(r["mac_cut"], r[c], s=30, zorder=3, edgecolor=BLUE, lw=1.1,
                       facecolor=BLUE if r["aligned"] else "white")
            off = (-24, 4) if r["label"] == "plan B" else (4, -9)
            ax.annotate(r["label"].replace("seragam ", ""), (r["mac_cut"], r[c]), xytext=off,
                        textcoords="offset points", fontsize=6, color=INK2)
        ax.scatter([], [], s=30, color=BLUE, label="structured, kanal kelipatan 8")
        ax.scatter([], [], s=30, facecolor="white", edgecolor=BLUE, label="structured, bukan kelipatan 8")
        ax.scatter([r["mac_cut"] for r in unstructured], [r[c] for r in unstructured], marker="s",
                   s=22, color=ORANGE, label="unstructured (MAC non-nol)", zorder=3)
        ax.set_xlim(0, 100)
        ax.set_ylim(-40, 100)
        ax.set_title(title)
        ax.set_xlabel("Pengurangan MAC teoretis (%)")
    axes[0].set_ylabel("Penghematan latensi terukur (%)")
    axes[0].legend(loc="upper left", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("ditulis", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths = get_paths(args.smoke)
    style()
    runs, bench = load_runs(paths), load_bench(paths)
    if "baseline" not in bench:
        print("results/benchmark.csv belum ada - jalankan src.benchmark dulu")
        return
    ref, noise, structured, unstructured = analyse(runs, bench)
    write_md(ref, noise, structured, unstructured, os.path.join(paths["results"], "analisis_latensi.md"))
    make_figure(noise, structured, unstructured, os.path.join(paths["figures"], "fig_latensi_vs_mac.png"))


if __name__ == "__main__":
    main()
