# -*- coding: utf-8 -*-
"""Datensatz-Export fuer externe Inversions-Tests (z. B. Wissenschaftler).

Generiert N 1D-Untergruende (NUR Zufalls-Hintergrund, jede Schicht log-uniform
aus sigma_range) und rechnet mit SimPEG die zugehoerigen dB/dt-Forward-Kurven
(Zentralschleife src=rx=[0,0,0.5], festes Schichtraster, log-Zeiten 1e-5..2e-2 s).
Pro Probe wird ein eigener Loop-Radius und Sendestrom log-uniform gezogen.

Ausgabe:
  - <out>.npz  : models, responses, radii, currents, times, thicknesses
  - <out>.json : Meta-Datei mit allen Bereichen + Spalten-Doku

Der Empfaenger kann damit eigene Inversions-Modelle testen, ohne SimPEG selbst
zu parametrisieren.

Aufruf:  python export_dataset.py --n 10000 --seed 42
                               --out tdem_results/dataset_n10000_s42
"""
import argparse
import json
import os
import sys

import numpy as np

REPO_DIR = None  # optional: absoluter Pfad zum Repo, falls das Skript woanders liegt
if REPO_DIR:
    sys.path.insert(0, REPO_DIR)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- Stale-Guard (NUR Warnung, kein Abbruch) ---
# Beim Start werden Skript-Pfad, SHA1 und git HEAD (falls verfuegbar) gedruckt,
# damit alte Kopien (z. B. aus ~/Downloads) anhand der SHA1 erkannt werden.
# Das Skript darf von UEBERALL gestartet werden - auch auf Feld-Laptops ohne
# git/GitHub (einfach die .py-Dateien in einen Ordner kopieren). Caches liegen
# CWD-relativ in ./tdem_results/. Updates: auf dem Entwicklungs-PC 'git pull'
# im Repo-Ordner, dann die .py-Dateien auf den Laptop kopieren.
import hashlib as _hl
_SCRIPT = os.path.abspath(__file__)
_SDIR = os.path.dirname(_SCRIPT)
print(f"Skript: {_SCRIPT}")
print(f"SHA1:   {_hl.sha1(open(_SCRIPT, 'rb').read()).hexdigest()[:12]}")
try:
    import subprocess as _sp
    _head = _sp.run(["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True, text=True, cwd=_SDIR).stdout.strip()
    if _head:
        print(f"git HEAD: {_head}")
except Exception:
    pass
if not (os.path.isdir(os.path.join(_SDIR, ".git"))
        or os.path.isfile(os.path.join(_SDIR, "TDEM_REPO_OK"))) \
        and os.environ.get("TDEM_ALLOW_NONREPO") != "1":
    print("WARNUNG (Stale-Guard): kein .git/TDEM_REPO_OK im Skript-Ordner -\n"
          f"  {_SCRIPT}\n"
          "  Version anhand der SHA1 oben pruefen (Entwicklungs-PC: git pull "
          "im Repo-Ordner). Caches liegen CWD-relativ in ./tdem_results/.\n"
          "  Feld-Laptop ohne git/GitHub darf hier normal weiterlaufen.")
# --- Ende Stale-Guard ---
import main_clean_00 as m

print(f"main_clean_00 geladen von: {m.__file__}")
for _fn in ("generate_training_data_1d", "make_fixed_layer_mesh",
            "turnoff_exclusion_time"):
    if not hasattr(m, _fn):
        raise SystemExit(
            f"main_clean_00 ist veraltet ({m.__file__} hat kein '{_fn}'). "
            f"Bitte git pull und aus dem Repo-Ordner starten.")


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000, help="Anzahl Proben")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join("tdem_results", "tdem_dataset"),
                    help="Ausgabepraefix (ohne Endung) -> .npz + .json")
    ap.add_argument("--sigma-min", type=float, default=1e-4)
    ap.add_argument("--sigma-max", type=float, default=10.0)
    ap.add_argument("--radius-min", type=float, default=10.0)
    ap.add_argument("--radius-max", type=float, default=100.0)
    ap.add_argument("--current-min", type=float, default=1.0)
    ap.add_argument("--current-max", type=float, default=20.0)
    ap.add_argument("--frac-realistic", type=float, default=0.60,
                    help="Anteil unbasiert-realistischer Modelle")
    ap.add_argument("--frac-anomaly", type=float, default=0.05,
                    help="Anteil Modelle mit starken Anomalien")
    ap.add_argument("--frac-jumpy", type=float, default=0.10,
                    help="Anteil sprunghafter/blockiger Modelle (Rest Zufall)")
    ap.add_argument("--n-times", type=int, default=None,
                    help="Zeitkanaele (default aus DEV_CONFIG)")
    args = ap.parse_args()

    cfg = dict(m.DEV_CONFIG)
    n_times = args.n_times or cfg["n_times"]
    times = np.logspace(-5, np.log10(cfg["t_max_s"]), n_times)
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])
    n_layer = len(thicknesses) + 1

    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    out_npz = out_abs + ".npz"

    print(f"Generiere {args.n} Proben (seed={args.seed}, {n_times} Kanaele, "
          f"{n_layer} Schichten) ...")
    models, responses, radii, currents = m.generate_training_data_1d(
        n_samples=args.n,
        times=times,
        src_location=src_location,
        rx_location=rx_location,
        thicknesses=thicknesses,
        sigma_range=(args.sigma_min, args.sigma_max),
        radius=(args.radius_min, args.radius_max),
        current=(args.current_min, args.current_max),
        n_workers=cfg["n_workers"],
        frac_realistic=args.frac_realistic,
        frac_anomaly=args.frac_anomaly,
        frac_jumpy=args.frac_jumpy,
        seed=args.seed,
        output_file=out_npz,
        cache_json=None,
    )
    print(f"Fertig: {len(models)} Proben -> {out_npz}")

    meta = {
        "n_samples": int(len(models)),
        "seed": args.seed,
        "geometry": {
            "source": "Zentralschleife (circular loop), src=rx=[0, 0, 0.5] m",
            "radius_m": [args.radius_min, args.radius_max],
            "current_A": [args.current_min, args.current_max],
            "radius_current_per_sample": "log-uniform in den Bereichen, siehe radii/currents",
        },
        "mesh": {
            "thicknesses_m": thicknesses.tolist(),
            "layer_boundaries_m": np.concatenate(([0.0], np.cumsum(thicknesses))).tolist(),
            "n_layer": n_layer,
        },
        "times_s": times.tolist(),
        "sigma_range_S_per_m": [args.sigma_min, args.sigma_max],
        "columns": {
            "models": f"(n, {n_layer}) Leitfaehigkeit je Schicht in S/m (log-uniform aus sigma_range)",
            "responses": f"(n, {n_times}) SimPEG-Forward dB/dt je Zeitkanal in T/s (Vorzeichen wie SimPEG)",
            "radii": "(n,) Loop-Radius je Probe in m",
            "currents": "(n,) Sendestrom je Probe in A",
            "times": f"({n_times},) Zeitkanaele in s (log)",
            "thicknesses": "Schichtdicken des festen Rasters in m",
        },
        "hinweis_totzeit": "Ramp-off-Totzeit haengt von R/I ab: "
                            "t_excl = main_clean_00.turnoff_exclusion_time(R, I)['t_excl']; "
                            "Kanaele mit t < t_excl sind vom Sender-Turnoff gestoert",
        "load_example": "d = np.load('<out>.npz'); models, responses, radii, currents, times, thicknesses = "
                        "d['models'], d['responses'], d['radii'], d['currents'], d['times'], d['thicknesses']",
    }
    with open(out_abs + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Meta gespeichert: {out_abs}.json")


if __name__ == "__main__":
    main()
