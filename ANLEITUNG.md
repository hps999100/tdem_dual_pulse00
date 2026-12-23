# ANLEITUNG — TDEM-1D Surrogate/ML-Pipeline (tdem_dual_pulse00)

Für Graphit-"Flöz"-Erkundung (~60 m Tiefe, Sensys FGM3D). Alles 1D geschichtet,
Zentralschleife (src = rx = [0, 0, 0.5] m). Quickstart siehe `README.md`.

---

## 1. Grundlagen (was das Programm rechnet)

- **Messgröße:** FGM3D liefert dB/dt. Einheiten: T/s, nT/s (÷1e9), pT/s (÷1e12) → intern T/s.
- **Modell:** 24 Schichten (23 finite Dicken, erste 0.39 m, ×1.25, bis 262 m + Halbraum),
  Leitfähigkeit σ je Schicht, Bereich **1e-4 … 10 S/m** (log-uniform in den Daten).
- **Zeiten:** 40 Kanäle, log-gleichverteilt **1e-5 … 5e-2 s**.
- **Rauschen:** FGM3D 20 pT/√Hz, SENSOR_BW_HZ = 4000 Hz → `noise_dt(t, n_stacks)`
  (noise ∝ 1/√n_stacks). **Totzeit** t_excl hängt von R/I ab (`turnoff_exclusion_time`).
- **Maske:** Kanal nutzbar, wenn t ≥ t_excl UND |dB/dt| ≥ k·noise_dt (k = 3, „noise floor").
- **Alles in log10:** Daten als log10|dB/dt|, Modelle als log10 σ. Misfit = gewichtetes
  Mittel über nutzbare Kanäle (SNR²-Gewichtung, default).
- **Qualitätsmaß:** Faktor = 10^median|log10 σ_inv − log10 σ_true| (1 = perfekt),
  berichtet gesamt und im **Fokus 25–200 m**.
- **Forward:** exakter 1D-Port von SimPEG nach PyTorch/GPU (`rTE`-Rekursion + Hankel-
  Matmuls). Validiert gegen SimPEG: fp64 ~1e-6, fp32 ~2e-4 auf starken Kanälen
  (assert tol 1e-3 fp32 / 1e-6 fp64). Optional **TF32** für die Hankel-Matmuls
  (`ff_tf32`, rTE bleibt fp32, ~1e-3 rel — für den log-Misfit unerheblich).

## 2. Der normale Weg: klassische SimPEG-Inversion (CPU)

- `invert_simpeg_1d` / gecached `simpeg_inv_cached` (Cache `tdem_results/simpeg_inv_cache.json`,
  Key inkl. Daten-Hash + Params-Header: radius, current, max_iter, noise, t_excl, k, alpha_x).
- SimPEG `Simulation1DLayered` + ExpMap + ProjectedGradient, **rohes L2-Misfit auf dB/dt**,
  Reg alpha_x (fairer Vergleich: 0.02).
- **Kosten:** ~30–90 s pro Station (CPU). Auf 7 Dekaden dB/dt-Dynamik ist das rohe L2
  schlecht konditioniert → große Faktoren (Median ~86 auf synth40).
- Nutzung: `simpeg_reference.py`, oder in `main_gpu_inv_00.py` als Vergleichslinie
  (`"do_simpeg": True`, gecached; `"simpeg_max_iter": 50`).

## 3. One-pass Inversions-NN (das schnelle Screening)

- `train_inversion_mlp` (`main_clean_00.py`): Kurve → log10 σ je Schicht.
- **Features:** log10|dB/dt| (40) + log10 t (40) + log10 R + log10 I = 82, z-score-normalisiert;
  maskierte Kanäle = 0. **Ziel:** log10 σ (24). Split 60/20/20 mit festem seed.
- **Training:** synthetische SimPEG-Daten (Cache `training_data_n*_s*_sig*.json`),
  Mix 60 % realistisch / 5 % Anomalie / 10 % sprunghaft (jumpy) / Rest Zufall (model_gen=4),
  Noise-Augmentation on-the-fly (FGM3D, n_stacks log-uniform 256–4096), RMS-Loss
  (`loss_type="rms"`), Adam/NAdam, BatchNorm+Dropout, **deterministischer Modus**.
- **Architektur (Sweep-Empfehlung):** `[128, 128, 128, 128]` (~64k Parameter).
- **Inferenz:** `invert_direct` (1 Durchlauf) oder `invert_direct_mc_dropout` (n_mc)
  bzw. `invert_direct_bestof_multi` (best-of-N: N MC-Dropout-Kandidaten in einem Batch,
  Physik-Score via torch-FF, argmin) → **~2 ms pro Station**.
- **Dateien:** `tdem_results/gpu_inv_nn_final.pth` + `tdem_results/inv_norm_stats.pth`
  (im ZIP enthalten; sonst erster gpu_inv-Lauf trainiert selbst in `tdem_results/`).

## 4. FFNN-Pipeline (`main_FFNN_00.py`) — Training + Benchmark

- Vollständiger Lauf: Datensatz → one-pass-NN → pro Testgeometrie (z. B. 50 m/5 A):
  FF-Konstanten C (SimPEG → GPU), Forward-Validierung, dann pro Benchmark-Station:
  NN one-pass, best-of-N, **FFNN kalt** (m0_warm=None), **FFNN warm** (m0_warm=NN),
  **Hybrid** (warm_frac=1, kurze Iterationen ab best-of-N), SimPEG-Referenz (gecached).
- FFNN-Loop (`invert_ffnn_multi`): eine GPU-Batch über alle M Stationen × S Starts,
  Beta-Schedule wie SimPEG (beta0=50, cooling 0.97, min 1), L1-Reg mit alpha_x,
  Fokus-Gewichtung, Early-Stop (GPU-seitig, Sync nur alle `patience` Iterationen),
  VRAM-adaptives Frequenz-Chunking, optional `grad_checkpoint`/`save_on_cpu`.
- Ergebnis: `ffnn_results.json` + Plots; Kennzahlen pro Station: Faktoren + Zeiten
  (NN/FFNN kalt/warm/hybrid/SimPEG).

## 5. GPU-Inversion (`main_gpu_inv_00.py`) — Haupt-Entrypoint

Reine Physik-Inversion auf der GPU (torch-FF + autograd), tausende Stationen parallel
(VRAM-adaptives Chunking), **ohne NN** (kalt) oder **mit NN-Warmstart** (warm/Hybrid).

| Modus | Start | Iterationen | typisch |
|---|---|---|---|
| **kalt** | zufällig (log-uniform) | `n_iter`=150 | ~0,5–2 s/Station, Faktor ~12 (synth40) |
| **warm/Hybrid** | best-of-N one-pass + Jitter | `nn_hybrid_iter`=60 | ~0,2–0,7 s/Station, Faktor ~3,7 (synth40) |
| **NN only** | — | — | ~2 ms/Station, Faktor ~3,5 |
| SimPEG (Referenz) | — | max_iter 50 | ~30–90 s/Station, Faktor ~86 |

- Default: warm UND kalt je **1 Start** (`n_starts=1`), kalt-Vergleich automatisch
  (`nn_do_cold_compare`), NN aus `tdem_results/` (Default `nn_ckpt="models"`, Fallback
  `tdem_results/`), TF32 an.
- `n_starts > 1` nur für p16–p84-Unsicherheitsband.
- **Eingaben:** `synth_n` (synthetisch, Cache), `--stations` (Feld-CSV/Verz., Einheiten
  auto), `--training-json` (Cache-Proben), `--ffnn-json` (Benchmark-Stationen).
  Geometrie: `--radius/--current` als Skalar (fix) oder `min:max` (Band wie Training).
- **Ausgabe:** Run-Ordner `tdem_results/<YYYYMMDD_HHMMSS>/`: JSON + NPZ je Station
  (sigma_best/cold, p16/p84, nn_model, simpeg_model, dpred + dpred_cold/nn/simpeg,
  data, noise_dt, Faktoren gesamt/Fokus) + Plots: Profil-Grid (linear + log-Tiefe,
  5 Linien: wahr/kalt/warm/NN/SimPEG), Datenfit (alle 4 Forward-Kurven, Maske sichtbar),
  2D-Sektion. Summary: Median-Faktoren WARM/KALT/NN/SimPEG.
- **Wann was:** Feld-Screening → NN best-of-N allein (Sekunden). Finale Modelle →
  warm/Hybrid (~1 s/Station). Kalt/SimPEG nur als Referenz/Vergleich.

## 6. Dateien & Aufruf

| Datei | Zweck |
|---|---|
| `main_gpu_inv_00.py` | **GPU-Inversion (kalt/warm), Plots, JSON/NPZ** — Entrypoint fürs Feld |
| `main_clean_00.py` | Bibliothek + one-pass-Pipeline (CRLF!) |
| `main_FFNN_00.py` | FFNN-Training + Benchmark vs SimPEG (Bibliothek für gpu_inv) |
| `sweep_hidden_dims.py` | Architektur-Sweep des NN (schreibt Empfehlung nach `tdem_results/sweep_hidden_dims/`) |
| `export_dataset.py` | Datensatz-Export (npz/json/**xlsx** mit README-Sheet, `--from-json`, `--my-models`) |
| `simpeg_reference.py` | klassische SimPEG-Referenz |
| `tdem_results/` | fertiges NN (`gpu_inv_nn_final.pth` + `inv_norm_stats.pth`), Synth-/Trainings-Caches, SimPEG-Cache, Run-Ordner — curated Teil im ZIP via `git add -f` |
| `README.md` | Quickstart; `TODO.md` | offene Punkte |

**Start (Spyder):** ZIP nach `Downloads` entpacken, Datei speichern,
`%runfile C:/Users/<user>/Downloads/main_gpu_inv_00.py --wdir` (alles über CFG-Block oben in der Datei).
**Prompt:** `python main_gpu_inv_00.py --synth 40 ...` (CLI gewinnt über CFG).
**Version prüfen:** SHA1 im Start-Log (Feld-Laptop ohne git: Warnung ok, `TDEM_ALLOW_NONREPO=1`).

**Reproduzierbarkeit:** `deterministic=True` (bit-genau auf gleicher GPU/torch), feste seeds,
Caches mit Header-Prüfung (SHA der Daten im SimPEG-Cache-Key, Meta-Mismatch → neu generieren).
