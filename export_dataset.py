# -*- coding: utf-8 -*-
"""Datensatz-Export fuer externe Inversions-Tests (z. B. Wissenschaftler).

Generiert N 1D-Untergruende (NUR Zufalls-Hintergrund, jede Schicht log-uniform
aus sigma_range) und rechnet mit SimPEG die zugehoerigen dB/dt-Forward-Kurven
(Zentralschleife src=rx=[0,0,0.5], festes Schichtraster, log-Zeiten 1e-5..2e-2 s).
Pro Probe wird ein eigener Loop-Radius und Sendestrom log-uniform gezogen.

Ausgabe:
  - <out>.npz  : models, responses, radii, currents, times, thicknesses
  - <out>.json : Meta-Datei mit allen Bereichen + Spalten-Doku
  - <out>.xlsx : optional (--xlsx), EINE Datei mit Sheets meta / mesh_times /
                 models / responses - praktisch zum Weitergeben an Kollegen
                 (braucht openpyxl oder xlsxwriter; sonst CSV-Fallback)

Bestehenden Trainings-Cache direkt exportieren (ohne neu zu rechnen):
  --from-json tdem_results/training_data_n50000_s42_sig0.0001-10.json --xlsx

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

# =============================================================================
# ALLE EINSTELLUNGEN in einem Block - Default fuer Start OHNE CLI-Args
# (z. B. Spyder %runfile ... --wdir; CLI-Argumente gewinnen ueber CFG)
# =============================================================================
CFG = {
    "n": 10000, "seed": 42,
    "out": os.path.join("tdem_results", "tdem_dataset"),
    "sigma_min": 1e-4, "sigma_max": 10.0,
    "radius_min": 10.0, "radius_max": 100.0,
    "current_min": 1.0, "current_max": 20.0,
    "frac_realistic": 0.60, "frac_anomaly": 0.05, "frac_jumpy": 0.10,
    "n_times": None,                 # None = aus DEV_CONFIG
    "xlsx": False,                   # True -> zusaetzlich <out>.xlsx (Sheets s. Docstring)
    "from_json": None,              # z. B. "tdem_results/training_data_n50000_s42_sig0.0001-10.json"
}


def build_sheets(meta, times, thicknesses, models, responses, radii, currents):
    """Baut die Excel-Sheets: [(name, rows)] mit rows = Liste von Zeilen-Listen.
    models: (N, n_layer) sigma S/m je Schicht; responses: (N, n_times) dB/dt T/s."""
    n_layer = models.shape[1]
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))   # Schichtgrenzen
    # --- meta ---
    meta_rows = [["key", "value"]]
    for k, v in meta.items():
        meta_rows.append([k, json.dumps(v, ensure_ascii=False)
                          if isinstance(v, (dict, list)) else v])
    # --- mesh_times: Zeiten + Schichtdicken/-grenzen nebeneinander ---
    n_mesh = max(len(times), len(thicknesses))
    mesh_rows = [["time_s", "thickness_m", "layer_top_m", "layer_bot_m"]]
    for i in range(n_mesh):
        mesh_rows.append([
            float(times[i]) if i < len(times) else None,
            float(thicknesses[i]) if i < len(thicknesses) else None,
            float(zb[i]) if i < len(zb) else None,
            float(zb[i + 1]) if i + 1 < len(zb) else None,
        ])
    # --- models: probe, Geometrie, sigma je Schicht (Zeile 2 = Schicht-Top) ---
    hdr = (["probe", "radius_m", "current_A"]
           + [f"L{j + 1:02d}_sigma_S_per_m" for j in range(n_layer)])
    top_row = ["", "", "schicht_top_m"] + [float(zb[j]) for j in range(n_layer)]
    models_rows = [hdr, top_row]
    for i in range(len(models)):
        models_rows.append([int(i), float(radii[i]), float(currents[i])]
                           + [float(x) for x in models[i]])
    # --- responses: probe, Geometrie, dB/dt je Zeitkanal (Header mit t in s) ---
    rhdr = (["probe", "radius_m", "current_A"]
            + [f"t={t:.3e}s_dBdt_T_per_s" for t in times])
    responses_rows = [rhdr]
    for i in range(len(responses)):
        responses_rows.append([int(i), float(radii[i]), float(currents[i])]
                              + [float(x) for x in responses[i]])
    return [("meta", meta_rows), ("mesh_times", mesh_rows),
            ("models", models_rows), ("responses", responses_rows)]


def write_xlsx(path, sheets):
    """schreibt sheets [(name, rows)] nach path (.xlsx). rows: Zeilen-Listen
    (None -> leere Zelle). Rueckgabe: Engine-Name ('openpyxl'/'xlsxwriter')
    oder None, wenn keine Excel-Bibliothek installiert ist."""
    def _clean(row):
        return ["" if v is None else v for v in row]
    try:
        import openpyxl
        try:                                    # write_only = schnell bei 50k Zeilen
            wb = openpyxl.Workbook(write_only=True)
            ws0 = wb.active
            ws0.title = sheets[0][0][:31]
            wss = [ws0] + [wb.create_sheet(n[:31]) for n, _ in sheets[1:]]
        except Exception:
            wb = openpyxl.Workbook()
            wss = [wb.active]
            wss[0].title = sheets[0][0][:31]
            wss += [wb.create_sheet(n[:31]) for n, _ in sheets[1:]]
        for ws, (name, rows) in zip(wss, sheets):
            for row in rows:
                ws.append(_clean(row))
        wb.save(path)
        return "openpyxl"
    except ImportError:
        pass
    try:
        import xlsxwriter
        wb = xlsxwriter.Workbook(path)
        for name, rows in sheets:
            ws = wb.add_worksheet(name[:31])
            for r, row in enumerate(rows):
                ws.write_row(r, 0, _clean(row))
        wb.close()
        return "xlsxwriter"
    except ImportError:
        return None


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="Anzahl Proben (Default: CFG n)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None,
                    help="Ausgabepraefix (ohne Endung) -> .npz + .json (+ .xlsx mit --xlsx)")
    ap.add_argument("--sigma-min", type=float, default=None)
    ap.add_argument("--sigma-max", type=float, default=None)
    ap.add_argument("--radius-min", type=float, default=None)
    ap.add_argument("--radius-max", type=float, default=None)
    ap.add_argument("--current-min", type=float, default=None)
    ap.add_argument("--current-max", type=float, default=None)
    ap.add_argument("--frac-realistic", type=float, default=None,
                    help="Anteil unbasiert-realistischer Modelle")
    ap.add_argument("--frac-anomaly", type=float, default=None,
                    help="Anteil Modelle mit starken Anomalien")
    ap.add_argument("--frac-jumpy", type=float, default=None,
                    help="Anteil sprunghafter/blockiger Modelle (Rest Zufall)")
    ap.add_argument("--n-times", type=int, default=None,
                    help="Zeitkanaele (default aus DEV_CONFIG)")
    ap.add_argument("--xlsx", action="store_true",
                    help="zusaetzlich <out>.xlsx schreiben (Sheets: meta, mesh_times, "
                         "models, responses) - eine Datei zum Weitergeben; braucht "
                         "openpyxl oder xlsxwriter, sonst CSV-Fallback")
    ap.add_argument("--from-json", default=None,
                    help="bestehenden Trainings-Cache (training_data_n...json) laden "
                         "und exportieren, statt neu zu generieren")
    args = ap.parse_args()
    # CLI gewinnt, sonst Default aus dem Settings-Block (CFG) oben
    for _k in ("n", "seed", "out", "sigma_min", "sigma_max", "radius_min",
               "radius_max", "current_min", "current_max", "frac_realistic",
               "frac_anomaly", "frac_jumpy", "n_times", "from_json"):
        _cli = getattr(args, _k)
        if _cli is None:
            setattr(args, _k, CFG[_k])
    if not args.xlsx:
        args.xlsx = bool(CFG["xlsx"])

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

    if args.from_json:
        # bestehenden Trainings-Cache laden (kein Neu-Rechnen)
        with open(args.from_json, encoding="utf-8") as f:
            d = json.load(f)
        tmeta = d.get("meta", {})
        models = np.array(d["models"], dtype=np.float64)
        responses = np.array(d["responses"], dtype=np.float64)
        radii = np.array(d["radii"], dtype=np.float64)
        currents = np.array(d["currents"], dtype=np.float64)
        n_times = int(tmeta.get("n_times", n_times))
        times = np.logspace(-5, np.log10(float(tmeta.get("t_max_s", cfg["t_max_s"]))),
                            n_times)
        if tmeta.get("thicknesses"):
            thicknesses = np.array(tmeta["thicknesses"], dtype=np.float64)
            n_layer = len(thicknesses) + 1
        if isinstance(tmeta.get("sigma_range"), list):
            args.sigma_min, args.sigma_max = map(float, tmeta["sigma_range"])
        if isinstance(tmeta.get("radius"), list):
            args.radius_min, args.radius_max = map(float, tmeta["radius"])
        if isinstance(tmeta.get("current"), list):
            args.current_min, args.current_max = map(float, tmeta["current"])
        np.savez(out_npz, models=models, responses=responses, radii=radii,
                 currents=currents, times=times, thicknesses=thicknesses)
        print(f"Cache geladen: {args.from_json} ({len(models)} Proben) -> {out_npz}")
    else:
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

    if args.xlsx:
        # EINE xlsx-Datei mit Sheets meta / mesh_times / models / responses
        sheets = build_sheets(meta, times, thicknesses, models, responses,
                              radii, currents)
        engine = write_xlsx(out_abs + ".xlsx", sheets)
        if engine:
            print(f"Excel gespeichert: {out_abs}.xlsx "
                  f"(Sheets: meta, mesh_times, models, responses; via {engine})")
        else:
            import csv
            for tag, rows in (("models", sheets[2][1]), ("responses", sheets[3][1])):
                with open(out_abs + f"_{tag}.csv", "w", newline="",
                          encoding="utf-8") as f:
                    csv.writer(f).writerows(rows)
            print("WARNUNG: weder openpyxl noch xlsxwriter installiert -> CSV-Fallback: "
                  f"{out_abs}_models.csv + {out_abs}_responses.csv "
                  f"( fuer .xlsx: pip install openpyxl)")


if __name__ == "__main__":
    main()
