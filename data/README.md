# data/ — Trainings-/Referenz-Datensaetze (JSON-Caches)

Hier koennen fertige Datensaetze abgelegt werden, die im GitHub-ZIP mitkommen.

**Namenskonvention** (wird von `main_clean_00.training_cache_name` erzeugt):
`training_data_n<N>_s<seed>_sig<min>-<max>.json`, z. B.
`training_data_n2000_s42_sig0.0001-10.json`

**Format:** JSON mit `meta` (n_samples, seed, sigma_range, fracs, model_gen, radius,
current, n_times, t_max_s, thicknesses, ...) + `models` (N×24 sigma S/m), `responses`
(N×40 dB/dt T/s, roher SimPEG-Forward ohne Rauschen), `radii`, `currents`.

**Groessenlimit:** GitHub erlaubt max. ~100 MB/Datei (Warnung ab 50 MB) — bitte nur
kompakte Caches hier ablegen (n=2000 ≈ wenige MB). Grosse Caches (50k+) lokal in
`tdem_results/` lassen (die ist git-ignored und bleibt beim ZIP-Entpacken erhalten).

**Nutzen:**
- `main_gpu_inv_00.py`: `--training-json data/training_data_n2000_s42_sig0.0001-10.json --n-max 100`
  (erste N Proben als Stationen invertieren, mit wahrem Modell zum Bewerten)
- `export_dataset.py --from-json data/... --xlsx` (Excel-Export fuers Weitergeben)

**Erzeugen:** `python export_dataset.py --n 2000 --seed 42 --out tdem_results/...`
bzw. FFNN-Phase-1-Lauf (500k) — dann die gewuenschte Datei hierher kopieren und
`git add data && git commit && git push`.
