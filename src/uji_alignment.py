"""Uji langsung hipotesis "kanal bukan kelipatan 8 memperlambat ONNX Runtime CPU".

Hanya mengukur latensi (bobot acak, tanpa training, beberapa menit di CPU).
Setiap konfigurasi = ResNet-56 dengan lebar conv1 seragam per stage (s1, s2, s3).
Pasangan yang dibandingkan punya MAC hampir sama tetapi berbeda kelipatan 8.
Setiap model diukur dengan dua level optimasi ONNX Runtime:
  ALL      : termasuk layout NCHWc (dipakai di benchmark utama)
  EXTENDED : tanpa optimasi layout
Kalau hipotesis benar, efek "bukan kelipatan 8" hanya muncul di ALL.
Pengukuran diselang-seling (round-robin, urutan diacak tiap ronde) agar drift
suhu/clock tidak menguntungkan satu konfigurasi.

  python -m src.uji_alignment --rounds 5
"""
import argparse
import os
import random
import statistics as st
import tempfile

import numpy as np
import torch

from .benchmark import export_onnx, time_fn
from .common import env_info, get_paths, save_json
from .flops import count_macs_params
from .models import ResNetCifar

CONFIGS = {
    "dense (16,32,64)": (16, 32, 64),
    "(15,31,63)": (15, 31, 63),
    "(14,28,57) ~plan A": (14, 28, 57),
    "(8,24,48)": (8, 24, 48),
    "(11,22,44) ~seragam 30%": (11, 22, 44),
    "(9,17,33)": (9, 17, 33),
    "(8,16,32) ~seragam 50%": (8, 16, 32),
    "(7,15,31)": (7, 15, 31),
}


def make_session(path, level, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths = get_paths(False)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    x = np.random.RandomState(0).randn(args.batch, 3, 32, 32).astype(np.float32)
    levels = ["ORT_ENABLE_ALL", "ORT_ENABLE_EXTENDED"]

    tmp = tempfile.mkdtemp()
    sessions, info = {}, {}
    for name, (k1, k2, k3) in CONFIGS.items():
        model = ResNetCifar(56, mids=[k1] * 9 + [k2] * 9 + [k3] * 9).eval()
        info[name] = {"widths": [k1, k2, k3], "macs": count_macs_params(model)["macs_dense"],
                      "aligned": all(k % 8 == 0 for k in (k1, k2, k3))}
        path = os.path.join(tmp, f"m{len(sessions)}.onnx")
        export_onnx(model, path, args.batch)
        for lv in levels:
            sessions[(name, lv)] = make_session(path, lv, args.threads)

    times = {key: [] for key in sessions}
    for r in range(args.rounds):
        keys = list(sessions)
        rng.shuffle(keys)
        for key in keys:
            sess = sessions[key]
            med, _ = time_fn(lambda: sess.run(None, {"input": x}), 3, args.iters)
            times[key].append(med)
        print(f"ronde {r + 1}/{args.rounds} selesai", flush=True)

    m0 = info["dense (16,32,64)"]["macs"]
    rows = []
    for name in CONFIGS:
        row = {"config": name, **info[name], "mac_cut_pct": 100 * (1 - info[name]["macs"] / m0)}
        for lv in levels:
            row[lv + "_ms"] = st.median(times[(name, lv)])
            row[lv + "_all_rounds"] = times[(name, lv)]
        rows.append(row)
    for row in rows:
        for lv in levels:
            row[lv + "_saving_pct"] = 100 * (1 - row[lv + "_ms"] / rows[0][lv + "_ms"])

    lines = ["# Uji alignment kanal (dibuat oleh src/uji_alignment.py)", "",
             f"ONNX Runtime CPU, {args.threads} thread, batch {args.batch}, median dari {args.rounds} ronde "
             f"x {args.iters} iterasi.", "",
             "| Konfigurasi | Kelipatan 8? | MAC turun | ALL ms | hemat ALL | EXTENDED ms | hemat EXTENDED |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['config']} | {'ya' if row['aligned'] else 'tidak'} | {row['mac_cut_pct']:.1f}% | "
                     f"{row['ORT_ENABLE_ALL_ms']:.1f} | {row['ORT_ENABLE_ALL_saving_pct']:.1f}% | "
                     f"{row['ORT_ENABLE_EXTENDED_ms']:.1f} | {row['ORT_ENABLE_EXTENDED_saving_pct']:.1f}% |")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(paths["results"], "uji_alignment.md"), "w") as f:
        f.write(text)
    save_json({"settings": vars(args), "env": env_info(), "rows": rows},
              os.path.join(paths["results"], "uji_alignment.json"))


if __name__ == "__main__":
    main()
