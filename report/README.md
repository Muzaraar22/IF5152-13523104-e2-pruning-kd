# Sumber LaTeX laporan

- `main.tex` - laporan format IEEE conference (`IEEEtran`), bahasa Indonesia.
- `figures/` - gambar dari `results/figures/` (dibuat oleh `src/make_plots.py` dan `src/analisis_latensi.py`).

Compile:
- **Overleaf:** upload folder `report/` (main.tex + figures/), compiler pdfLaTeX. `IEEEtran` sudah tersedia di Overleaf.
- **Lokal:** `pdflatex main.tex` dua kali (butuh paket `IEEEtran`, `booktabs`, `multirow`, `cite`, `hyperref`).

Hasil PDF disimpan sebagai `report.pdf` di root repo.
