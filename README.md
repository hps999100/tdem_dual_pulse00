# tdem_dual_pulse00 — TDEM-1D Surrogate/ML-Pipeline (Graphit-Flöz, ~60 m, Sensys FGM3D)

Ausführliche Doku (Grundlagen, SimPEG-Referenz, one-pass NN, FFNN, GPU-Inversion
kalt/warm): siehe **[ANLEITUNG.md](ANLEITUNG.md)**.

Forward: exakter 1D-Port von SimPEG nach PyTorch/GPU (autograd, validiert auf 1e-6 fp64).
Inversion: one-pass NN (best-of-N MC-Dropout) + reine GPU-Inversion (`main_gpu_inv_00.py`)
optional mit NN-Warmstart (Hybrid) + SimPEG-Referenz (gecached).

## Quickstart (ZIP-Download)
1. GitHub-ZIP laden, z. B. nach `C:\Users\<user>\Downloads` entpacken
   (`tdem_results/` bleibt beim erneuten Entpacken erhalten)
2. Spyder: `main_gpu_inv_00.py` oeffnen, speichern, Zelle:
   `%runfile C:/Users/<user>/Downloads/main_gpu_inv_00.py --wdir`
   → Default: 40 synthetische Stationen (50 m/5 A), warm+kalt je 1 Start,
   fertiges NN aus `tdem_results/` (Warmstart), TF32 an, SimPEG-Linie gecached.
   Ergebnis in `tdem_results/<YYYYMMDD_HHMMSS>/` (JSON/NPZ + Plots: Profil linear+log,
   Datenfit mit allen 4 Forward-Kurven, 2D-Sektion).
3. Version checken: SHA1 im Start-Log gegen `git log` / Datei-Hash abgleichen
   (Feld-Laptop ohne git: Warnung ist ok, `TDEM_ALLOW_NONREPO=1` silzt sie).

## Ordner
- `tdem_results/` — **im ZIP enthalten** (curated, klein): fertiges one-pass-NN
  (`gpu_inv_nn_final.pth` + `inv_norm_stats.pth`, Arch `[128,128,128,128]`),
  Synth-Datensatz (`synth_data_n40_..._r50_i5.json`), SimPEG-Cache
  (`simpeg_inv_cache.json`). Lokal CWD-relativ; wird beim Lauf ergänzt
  (neue Run-Ordner `<YYYYMMDD_HHMMSS>/`). Zum Mitnehmen ins Repo: `git add -f tdem_results/...`
  (nie die großen 50k/500k-Trainingscaches — GitHub-Limit 100 MB/Datei)
- `main_clean_00.py` — Bibliothek + one-pass-Pipeline (CRLF!)
- `main_FFNN_00.py` — FFNN-Pipeline + Benchmark vs SimPEG (auch Bibliothek fuer gpu_inv)
- `main_gpu_inv_00.py` — reine GPU-Inversion (kalt/warm/NN/SimPEG-Vergleich, Plots) — **Haupt-Entrypoint**
- `export_dataset.py` — Datensatz-Export (npz/json/xlsx, README-Sheet, --my-models)
- `sweep_hidden_dims.py`, `simpeg_reference.py` — Architektur-Sweep / SimPEG-Referenz
- `TODO.md` — offene Punkte

## Wichtige Schalter (CFG-Block in main_gpu_inv_00.py)
- `"synth_n": 40` — synthetische Stationen; `"stations": "feld.csv"` — echte Feldaten
  (CSV/Verz., Einheiten T/s, nT/s, pT/s … werden erkannt)
- `"nn_warmstart": True`, `"nn_ckpt": "models"` — Warmstart mit fertigem NN
- `"n_starts": 1` — 1 Start (warm = Hybrid); >1 nur fuer p16-p84-Band
- `"do_simpeg": True` — SimPEG-Referenzlinie (erstes Mal langsam, dann gecached)
- `"ff_tf32": True` — Tensor-Cores fuer Hankel-Matmuls (rTE bleibt fp32)
