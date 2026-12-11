#!/usr/bin/env bash
# Pipeline lengkap. Setiap langkah melewati run yang hasilnya sudah ada, jadi
# kalau terputus cukup jalankan lagi (baseline juga lanjut dari epoch terakhir).
#
#   bash run_all.sh                 # semua (~3 jam di RTX 4060 Laptop)
#   SMOKE=1 bash run_all.sh         # cek end-to-end singkat di data kecil, output ke ./smoke/
#   SWEEP_EPOCHS=10 bash run_all.sh # retrain sweep lebih singkat kalau waktu mepet
#   SCRATCH=1 bash run_all.sh       # tambah: pruned-B dilatih dari awal (+1 run sepanjang baseline)
#   ALIGN=1 bash run_all.sh         # tambah: uji langsung alignment kanal (beberapa menit, CPU)
set -euo pipefail

SEED=${SEED:-0}
SWEEP_EPOCHS=${SWEEP_EPOCHS:-20}
PAPER_EPOCHS=${PAPER_EPOCHS:-40}
RATIOS=${RATIOS:-"0.3 0.5 0.7 0.9"}
FLAGS="--seed ${SEED}"
SMOKE_FLAG=""
if [ "${SMOKE:-0}" = "1" ]; then FLAGS="${FLAGS} --smoke"; SMOKE_FLAG="--smoke"; RATIOS="0.5 0.9"; fi

echo "== 0. Cek FLOP/parameter terhadap Tabel 1 paper (CPU, beberapa detik)"
python -m src.check_flops ${SMOKE_FLAG}

echo "== 1. Baseline ResNet-56 (164 epoch, resep He dkk.)"
python -m src.train_baseline --tag baseline ${FLAGS}

echo "== 2. Analisis sensitivitas + kriteria filter (hanya evaluasi)"
python -m src.sensitivity ${FLAGS}

echo "== 3. Replikasi paper: pruned-A / pruned-B, retrain ${PAPER_EPOCHS} epoch lr 1e-3"
for P in A B; do
  python -m src.finetune --method l1_paper --plan ${P} --epochs ${PAPER_EPOCHS} --tag resnet56_pruned${P} ${FLAGS}
  python -m src.finetune --method l1_paper --plan ${P} --epochs ${PAPER_EPOCHS} --kd --tag resnet56_pruned${P}_kd ${FLAGS}
done

echo "== 4. Sweep ablasi: structured vs unstructured, CE vs KD (${SWEEP_EPOCHS} epoch per run)"
for R in ${RATIOS}; do
  for M in l1_uniform unstructured; do
    python -m src.finetune --method ${M} --ratio ${R} --epochs ${SWEEP_EPOCHS} --tag ${M}_${R} ${FLAGS}
    python -m src.finetune --method ${M} --ratio ${R} --epochs ${SWEEP_EPOCHS} --kd --tag ${M}_${R}_kd ${FLAGS}
  done
done

if [ "${SCRATCH:-0}" = "1" ]; then
  echo "== 5. (opsional) arsitektur pruned-B dilatih dari awal"
  python -m src.train_baseline --plan B --tag scratch_B ${FLAGS}
fi

echo "== 6. Benchmark latensi / ukuran (ONNX Runtime CPU + PyTorch GPU)"
python -m src.benchmark --threads ${ORT_THREADS:-1} ${SMOKE_FLAG}

echo "== 7. Gambar, ringkasan, analisis latensi"
python -m src.make_plots ${SMOKE_FLAG}
python -m src.analisis_latensi ${SMOKE_FLAG}

if [ "${ALIGN:-0}" = "1" ]; then
  echo "== 8. (opsional) uji alignment kanal"
  python -m src.uji_alignment --rounds 5
fi
echo "selesai -> results/summary.md, results/analisis_latensi.md, results/figures/"
