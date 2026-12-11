# IF5152 Proyek Reproducibility - Track E2: Pruning & Distillation

**Muhammad Zahran Ramadhan Ardiana (13523104)**

**Paper target**
- H. Li, A. Kadav, I. Durdanovic, H. Samet, H. P. Graf. *Pruning Filters for Efficient ConvNets.* ICLR 2017. [arXiv:1608.08710](https://arxiv.org/abs/1608.08710)
- G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* NIPS DL Workshop 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- Pembanding unstructured pruning bergaya S. Han dkk. *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS 2015. [arXiv:1506.02626](https://arxiv.org/abs/1506.02626)

**Target replikasi:** Li dkk. Tabel 1, ResNet-56 di CIFAR-10. Yang dibandingkan adalah error, FLOP, dan parameter baseline serta pruned-A/B, ditambah waktu inferensi di Appendix Tabel 3.

**Ablasi wajib (E2):** grafik sparsity vs akurasi vs latensi **terukur** untuk unstructured dan structured pruning, masing-masing dengan dan tanpa pemulihan KD. Ukuran ONNX dan FLOP teoretis diukur sekaligus.

**Laporan:** [`report.pdf`](report.pdf), dengan sumber LaTeX di [`report/`](report/). Angka-angkanya ada di [`results/summary.md`](results/summary.md) dan [`results/analisis_latensi.md`](results/analisis_latensi.md).

---

## Hasil singkat

| Model | Error paper | Error replikasi (CE / KD) | Error Liu dkk. 2019 | MAC turun (paper / replikasi) |
|---|---|---|---|---|
| ResNet-56 | 6.96% | 7.55% | 6.86% ± 0.12 | - |
| ResNet-56-pruned-A | 6.90% | 7.79% / 7.76% | 7.03% ± 0.17 | 10.4% / 10.4% |
| ResNet-56-pruned-B | 6.94% | 7.75% / 7.77% | 7.33% ± 0.14 | 27.6% / 27.6% |

- FLOP dan parameter cocok persis dengan paper.
- Pada run pertama dengan seed yang sama, error baseline 6.99%. Variasi 0.56 pp ini berasal dari cuDNN autotuning + AMP
  yang tidak deterministik. Relatif terhadap baseline, pruning menurunkan akurasi sekitar 0.2 pp, sejalan dengan
  implementasi ulang Liu dkk. (ICLR 2019), sedangkan paper melaporkan tanpa penurunan.
- Unstructured pruning 90% tidak memberi percepatan nyata di ONNX Runtime CPU maupun GPU, file ONNX tetap 3.44 MB.
- Structured pruning di GPU menghemat jauh lebih sedikit dari pengurangan MAC (pruned-B 11.9% vs paper 24.4%).
  Di ONNX Runtime CPU, lebar kanal yang bukan kelipatan 8 memperlambat model (pruned-A 16% lebih lambat), dan
  `uji_alignment.py` membuktikan penyebabnya adalah optimasi layout NCHWc.

---

## Cara reproduksi

### Notebook (GPU lokal, Kaggle, atau Colab)
Buka [`notebooks/E2_pruning_kd.ipynb`](notebooks/E2_pruning_kd.ipynb) dan jalankan semua sel.
- **Lokal:** jalankan Jupyter dari repo, lalu buka notebook dari folder `notebooks/`. Notebook bisa jalan di Windows maupun Linux, karena script dipanggil lewat Python, bukan bash.
- **Colab:** pilih runtime T4. Sel pertama akan me-mount Drive dan mengambil kode.

Output yang tersimpan di notebook berasal dari run lokal yang dipakai di laporan.

### Command line
```bash
pip install -r requirements.txt
SMOKE=1 bash run_all.sh       # cek end-to-end singkat di data kecil -> ./smoke/
bash run_all.sh               # pipeline penuh (seed 0), Linux/macOS/WSL/Git Bash
ALIGN=1 bash run_all.sh       # + uji alignment kanal (opsional)
```

| Langkah | Perintah | Hasil |
|---|---|---|
| 0 | `python -m src.check_flops` | cek FLOP/param vs Tabel 1, tanpa training → `results/flops_check.json` |
| 1 | `python -m src.train_baseline --tag baseline --seed 0` | ResNet-56, 164 epoch → `checkpoints/baseline.pt` |
| 2 | `python -m src.sensitivity` | sensitivitas per layer + kriteria L1 vs acak vs terbesar → `results/sensitivity.json` |
| 3 | `python -m src.finetune --method l1_paper --plan {A,B} --epochs 40 [--kd] --tag resnet56_pruned{A,B}[_kd]` | replikasi paper |
| 4 | `python -m src.finetune --method {l1_uniform,unstructured} --ratio {0.3,0.5,0.7,0.9} --epochs 20 [--kd] --tag ...` | sweep ablasi |
| 5 | `python -m src.train_baseline --plan B --tag scratch_B` *(opsional)* | pruned-B dilatih dari awal |
| 6 | `python -m src.benchmark --threads 1` | ekspor ONNX + latensi ORT CPU (b1, b32) dan GPU (b1, b128) + ukuran → `results/benchmark.csv` |
| 7 | `python -m src.make_plots` lalu `python -m src.analisis_latensi` | `results/figures/`, `results/summary.md`, `results/analisis_latensi.md` |
| 8 | `python -m src.uji_alignment` *(opsional)* | uji langsung efek kanal kelipatan 8 → `results/uji_alignment.md` |

Setiap script melewati run yang hasilnya sudah ada, dan baseline bisa di-resume. Variabel lingkungan yang bisa diatur:
- `SWEEP_EPOCHS`: jumlah epoch retrain untuk sweep, default 20.
- `PAPER_EPOCHS`: jumlah epoch retrain untuk plan A/B, default 40.
- `E2_CKPT_DIR`: lokasi checkpoint, misalnya folder di Google Drive.

**Waktu di RTX 4060 Laptop:**
- Baseline: 35.4 menit (sekitar 13 s/epoch).
- Plan A/B: 9-12 menit per run.
- Sweep: 4-6 menit per run.
- Total: sekitar 3 jam.

**Seed dan determinisme:** semua run memakai `--seed 0`, dan urutan data serta augmentasi berasal dari generator ber-seed. Namun autotuning cuDNN dan AMP aktif secara default, sehingga training **tidak bit-deterministik**: dua run penuh dengan seed yang sama berbeda sejak epoch pertama dan berakhir dengan selisih akurasi baseline 0.56 pp. Pakai `--deterministic` di `train_baseline` dan `finetune` kalau hasil harus bit-exact (lebih lambat).
```bash
# baseline
python -m src.train_baseline --tag baseline --seed 0 --deterministic

# replikasi paper (contoh plan A, CE dan KD)
python -m src.finetune --method l1_paper --plan A --epochs 40 --tag resnet56_prunedA --seed 0 --deterministic
python -m src.finetune --method l1_paper --plan A --epochs 40 --kd --tag resnet56_prunedA_kd --seed 0 --deterministic

# sweep (contoh structured 50%)
python -m src.finetune --method l1_uniform --ratio 0.5 --epochs 20 --tag l1_uniform_0.5 --seed 0 --deterministic
```

**Checkpoint** di-ignore oleh git karena ukurannya besar.

---

## Catatan implementasi (hal yang tidak ditentukan paper)

| Hal | Paper | Repo ini |
|---|---|---|
| Framework | Torch7 (Lua) | PyTorch 2.14.1, training pakai AMP fp16, evaluasi/benchmark fp32 |
| Shortcut ResNet-56 | tidak disebut eksplisit | opsi A (identitas + zero-pad), tanpa parameter. Hasilnya 0.85M param, sama dengan Tabel 1 |
| Resep baseline | "mengikuti ResNet (He dkk.)" | SGD m=0.9, wd=1e-4, bs 128, lr 0.1, ÷10 di epoch 82/123, 164 epoch |
| Augmentasi / normalisasi | He dkk.: crop pad-4, flip, pengurangan mean per piksel | crop pad-4 + flip (di GPU), normalisasi mean/std per kanal |
| Retraining | lr konstan 0.001, 40 epoch | sama, **momentum 0.9 dan wd 1e-4 diasumsikan** (tidak disebut paper) |
| Penomoran layer ("skip 16, 20, 38, 54") | tidak didefinisikan | conv stem = layer 1, blok *b* → conv1 = 2b, conv2 = 2b+1. Pengurangan FLOP jadi cocok persis (10.4% / 27.6%) |
| Jumlah filter tersisa | "p% dipangkas" | `int(n × (1 - p))` |
| Conv yang dipangkas | hanya conv pertama tiap blok residual | sama, sehingga seleksi independent = greedy |
| FLOP | MAC conv + FC saja | sama, ditambah "MAC non-nol" untuk unstructured |
| Pengukuran waktu | Titan X Pascal, cuDNN 5.1, batch 128 | ONNX Runtime CPU (1 thread, b1/b32) + PyTorch GPU (b1/b128), median 100 iterasi |
| KD (tidak ada di Li dkk.) | - | teacher = baseline utuh, T = 4, α = 0.9, loss = α·T²·KL + (1-α)·CE |
| Unstructured | - | global magnitude pruning pada 54 conv blok, stem & FC tetap dense |
| Sensitivitas | di validation set | di test set (CIFAR-10 tidak punya validation), tidak dipakai untuk memilih apa pun |

---

## Struktur repo
```
├── README.md
├── requirements.txt         # versi persis yang dipakai
├── run_all.sh
├── notebooks/E2_pruning_kd.ipynb   # dengan output tersimpan
├── src/
│   ├── models.py            # ResNet-56 (opsi A), lebar per blok
│   ├── data.py              # CIFAR-10 di GPU + augmentasi di GPU
│   ├── pruning.py           # filter pruning L1 (plan A/B, seragam), kontrol acak/terbesar, unstructured
│   ├── engine.py            # loop train/eval, loss KD
│   ├── flops.py             # penghitung MAC/parameter (dense dan non-nol)
│   ├── check_flops.py       # cek FLOP/param Tabel 1
│   ├── train_baseline.py    # baseline + kontrol scratch-train
│   ├── finetune.py          # pangkas → (retrain CE | KD)
│   ├── sensitivity.py       # sensitivitas per layer, kriteria filter
│   ├── benchmark.py         # ekspor ONNX, latensi ORT CPU + GPU, ukuran
│   ├── make_plots.py        # gambar + summary.md
│   ├── analisis_latensi.py  # noise pengukuran, MAC vs latensi, model padding kanal
│   └── uji_alignment.py     # uji langsung alignment kanal
├── results/                 # JSON, CSV, gambar, ringkasan (di-commit)
├── report/                  # sumber LaTeX laporan (IEEEtran)
└── report.pdf
```
