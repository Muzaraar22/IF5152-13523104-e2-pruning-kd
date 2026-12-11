# Uji alignment kanal (dibuat oleh src/uji_alignment.py)

ONNX Runtime CPU, 1 thread, batch 32, median dari 5 ronde x 20 iterasi.

| Konfigurasi | Kelipatan 8? | MAC turun | ALL ms | hemat ALL | EXTENDED ms | hemat EXTENDED |
|---|---|---|---|---|---|---|
| dense (16,32,64) | ya | 0.0% | 64.0 | 0.0% | 107.4 | 0.0% |
| (15,31,63) | tidak | 3.7% | 84.8 | -32.6% | 105.8 | 1.5% |
| (14,28,57) ~plan A | tidak | 11.9% | 74.5 | -16.4% | 98.0 | 8.8% |
| (8,24,48) | ya | 33.4% | 46.2 | 27.8% | 80.6 | 24.9% |
| (11,22,44) ~seragam 30% | tidak | 31.1% | 64.2 | -0.3% | 82.2 | 23.5% |
| (9,17,33) | tidak | 46.2% | 58.6 | 8.5% | 70.0 | 34.9% |
| (8,16,32) ~seragam 50% | ya | 49.8% | 37.8 | 40.9% | 67.6 | 37.1% |
| (7,15,31) | tidak | 53.5% | 43.0 | 32.9% | 65.8 | 38.7% |
