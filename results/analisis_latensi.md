# Analisis latensi (dibuat oleh src/analisis_latensi.py)

Acuan = median latensi kelompok arsitektur dense (baseline + 8 model unstructured).

| Skenario | Acuan (ms) | Sebaran kelompok dense |
|---|---|---|
| ORT-CPU b1 | 2.40 | -2.2% .. +2.0% |
| ORT-CPU b32 | 70.38 | -0.9% .. +5.4% |
| GPU b1 | 4.76 | -5.9% .. +40.1% |
| GPU b128 | 16.21 | -5.8% .. +2.1% |

## Arsitektur structured: penghematan latensi (%) vs pengurangan MAC (%)

Angka dalam kurung = selisih latensi dua model berarsitektur sama (CE vs KD), % dari acuan.

| Arsitektur | Lebar conv1 (s1,s2,s3) | Kelipatan 8? | MAC turun | MAC turun (padding 8) | ORT-CPU b1 | ORT-CPU b32 | GPU b1 | GPU b128 |
|---|---|---|---|---|---|---|---|---|
| plan A | (14, 28, 57) | tidak | 10.4 | 0.0 | -15.5 (0.9) | -16.1 (2.5) | -1.0 (14.2) | -3.4 (0.8) |
| plan B | (6, 22, 57) | tidak | 27.6 | 19.7 | 6.5 (0.4) | 8.0 (4.3) | -15.8 (45.1) | 11.9 (2.4) |
| seragam 30% | (11, 22, 44) | tidak | 31.1 | 16.5 | -0.2 (0.3) | -4.2 (4.8) | 0.7 (11.6) | 0.9 (3.8) |
| seragam 50% | (8, 16, 32) | ya | 49.8 | 49.8 | 40.9 (5.5) | 40.1 (1.2) | 6.0 (2.0) | 18.0 (4.0) |
| seragam 70% | (4, 9, 19) | tidak | 72.2 | 53.9 | 48.1 (5.1) | 47.2 (2.7) | 13.7 (2.3) | 31.3 (4.2) |
| seragam 90% | (1, 3, 6) | tidak | 91.4 | 70.4 | 64.2 (0.8) | 65.1 (0.4) | 13.9 (2.3) | 55.6 (0.1) |

## Unstructured: penghematan latensi (%) vs pengurangan MAC non-nol (%)

| Run | MAC non-nol turun | ORT-CPU b1 | ORT-CPU b32 | GPU b1 | GPU b128 |
|---|---|---|---|---|---|
| unstructured 30% | 32.4 | -0.4 | 0.0 | 0.0 | -1.2 |
| unstructured 50% | 51.9 | -0.2 | 0.8 | -1.2 | 0.0 |
| unstructured 70% | 70.1 | 0.2 | 0.2 | -40.1 | 0.7 |
| unstructured 90% | 88.0 | 0.6 | 0.3 | 3.6 | 4.7 |

## Korelasi Pearson (arsitektur structured)

| Skenario | r dengan MAC turun | r dengan MAC turun (padding 8) |
|---|---|---|
| ORT-CPU b1 | 0.969 | 0.999 |
| ORT-CPU b32 | 0.964 | 0.996 |
| GPU b1 | 0.779 | 0.736 |
| GPU b128 | 0.964 | 0.934 |
