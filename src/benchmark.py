"""Ukur keuntungan nyata pruning di hardware.

Untuk setiap checkpoint (baseline + semua run pruning):
  * ekspor ke ONNX (fp32, batch statis), catat ukuran file mentah dan setelah gzip
    (nol hasil unstructured pruning bisa dikompres, tetapi tetap disimpan dan dihitung)
  * latensi ONNX Runtime CPU, batch 1 dan 32, jumlah thread tetap
  * latensi PyTorch GPU (kalau ada CUDA), batch 1 dan 128, fp32, cuDNN
Latensi = median iterasi terukur setelah warm-up.

  python -m src.benchmark                 # semua checkpoint yang punya results/runs/<tag>.json
  python -m src.benchmark --threads 1     # jumlah thread ONNX Runtime
"""
import argparse
import csv
import glob
import gzip
import os
import statistics
import time

import numpy as np
import torch

from .common import env_info, get_paths, load_json, save_json
from .models import load_checkpoint


def export_onnx(model, path, batch):
    """Ekspor model ke ONNX dengan batch statis; mengembalikan ukuran file (byte)."""
    model.eval()
    dummy = torch.randn(batch, 3, 32, 32)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    try:
        # PyTorch baru default ke exporter dynamo (butuh onnxscript); exporter
        # TorchScript lebih sederhana untuk CNN dengan shape statis.
        torch.onnx.export(model, (dummy,), path, dynamo=False, **kwargs)
    except TypeError:  # PyTorch lama tanpa argumen `dynamo`
        torch.onnx.export(model, (dummy,), path, **kwargs)
    except Exception as e:  # exporter lama tidak tersedia -> exporter dynamo
        print(f"[onnx] exporter TorchScript gagal ({type(e).__name__}: {e}); mencoba dynamo=True "
              "(pip install onnxscript)")
        torch.onnx.export(model, (dummy,), path, dynamo=True, **kwargs)
    return os.path.getsize(path)


def time_fn(fn, warmup, iters, sync=None):
    """Median dan persentil-90 waktu (ms) setelah warm-up."""
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), float(np.percentile(ts, 90))


def ort_latency(path, batch, threads, warmup, iters):
    """Latensi ONNX Runtime CPU (optimasi graph penuh, thread tetap)."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.RandomState(0).randn(batch, 3, 32, 32).astype(np.float32)
    return time_fn(lambda: sess.run(None, {"input": x}), warmup, iters)


@torch.no_grad()
def torch_gpu_latency(model, batch, warmup, iters):
    """Latensi PyTorch di GPU (fp32, mode eval)."""
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    x = torch.randn(batch, 3, 32, 32, device=dev)
    return time_fn(lambda: model(x), warmup, iters, sync=torch.cuda.synchronize)


def main():
    """Benchmark semua checkpoint lalu tulis results/benchmark.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.iters, args.warmup = 5, 2
    paths = get_paths(args.smoke)
    torch.backends.cudnn.benchmark = True
    has_cuda = torch.cuda.is_available()

    rows = []
    for run_json in sorted(glob.glob(os.path.join(paths["runs"], "*.json"))):
        run = load_json(run_json)
        tag = run["tag"]
        ckpt = os.path.join(paths["ckpt"], f"{tag}.pt")
        if not os.path.exists(ckpt):
            print(f"[peringatan] checkpoint {tag} tidak ada, dilewati")
            continue
        model, _ = load_checkpoint(ckpt, "cpu")
        model.eval()
        row = {k: run.get(k) for k in ("tag", "kind", "method", "plan", "ratio", "kd", "final_acc",
                                        "macs_dense", "macs_nonzero", "params", "params_nonzero",
                                        "block_conv_sparsity")}
        onnx1 = os.path.join(paths["onnx"], f"{tag}_b1.onnx")
        row["onnx_bytes"] = export_onnx(model, onnx1, 1)
        with open(onnx1, "rb") as f:
            row["onnx_gzip_bytes"] = len(gzip.compress(f.read(), compresslevel=6))
        row["ort_cpu_b1_ms"], row["ort_cpu_b1_p90"] = ort_latency(
            onnx1, 1, args.threads, args.warmup, args.iters)
        onnx32 = os.path.join(paths["onnx"], f"{tag}_b32.onnx")
        export_onnx(model, onnx32, 32)
        row["ort_cpu_b32_ms"], row["ort_cpu_b32_p90"] = ort_latency(
            onnx32, 32, args.threads, args.warmup, max(10, args.iters // 5))
        if has_cuda:
            row["gpu_b1_ms"], row["gpu_b1_p90"] = torch_gpu_latency(model, 1, args.warmup, args.iters)
            row["gpu_b128_ms"], row["gpu_b128_p90"] = torch_gpu_latency(
                model, 128, args.warmup, args.iters)
        rows.append(row)
        print(f"{tag:28s} acc {row['final_acc']:.2f}% | onnx {row['onnx_bytes'] / 1e6:.2f} MB "
              f"(gzip {row['onnx_gzip_bytes'] / 1e6:.2f}) | ORT b1 {row['ort_cpu_b1_ms']:.2f} ms "
              f"b32 {row['ort_cpu_b32_ms']:.1f} ms"
              + (f" | GPU b1 {row['gpu_b1_ms']:.2f} b128 {row['gpu_b128_ms']:.2f} ms" if has_cuda else ""))

    if not rows:
        print("belum ada run - latih baseline / model pruning dulu")
        return
    out_csv = os.path.join(paths["results"], "benchmark.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                  if k in rows[0] else 999)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    save_json({"settings": vars(args), "env": env_info(), "rows": rows},
              os.path.join(paths["results"], "benchmark.json"))
    print(f"[selesai] {out_csv}")


if __name__ == "__main__":
    main()
