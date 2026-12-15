# TODO (kurz, Stand: main @ 967ff06)

## Pipeline / Feld
- [ ] **Feld-Input testen**: `main_gpu_inv_00.py --stations <CSV/Verz.>` mit echten
      FGM3D-dB/dt (Einheiten T/s, nT/s, pT/s werden erkannt; TODO 3 in main_clean_00).
- [ ] GPU-Inv **warm mit 500k-NN** vergleichen: CFG `"nn_warmstart": True,
      "nn_ckpt": "tdem_results/<500k-FFNN-Laufordner>"` (test-RMSE 0.83 statt 0.96).
- [ ] **50k-Massentest**: `--synth 50000` (feste Geometrie 50 m/5 A, eine Gruppe)
      -> Skalierung/Speicher messen (VRAM-adaptives Chunking aktiv).
- [ ] FULL-FFNN-Lauf mit jumpy-Mix (model_gen=4) + best-of-N/hybrid-Spalten steht noch aus.

## Methoden (TODO-Block in main_clean_00.py)
- [ ] TODO 1: xyz-Empfaenger (bisher nur z-z), TODO 2: dual pulse.
- [ ] TODO 4: Noise-Fehlerbalken (MC-Dropout p16/p84 als Balken in Plots/JSON).
- [ ] TODO 5: noise_dt/SNR als zusaetzliche NN-Features.
- [ ] TODO 7: dual-domain Loss (log+linear) im FFNN; TODO 8: missing-gate dropout.
- [ ] TODO 9: early stopping auf Validation / laengeres Training.

## Plots
- [ ] Sektion (`_section`) optional auch mit log-Tiefe (Profil schon: `_profile_logdepth`).

## Betrieb
- [ ] Feld-Laptop: GitHub-ZIP nach `~/Downloads`, dort `tdem_results/` behalten,
      SHA1 im Start-Log pruefen (unbearbeitetes `main_gpu_inv_00.py`: `b7c1001dd935`),
      `TDEM_ALLOW_NONREPO=1` silzt die Stale-Guard-Warnung. Spyder: CFG-Block ausfuellen
      + `%runfile ... --wdir` (keine CLI-Args, die frisst die Magic).
