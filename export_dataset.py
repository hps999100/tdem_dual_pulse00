# -*- coding: utf-8 -*-
"""Datensatz-Export fuer externe Inversions-Tests (z. B. Wissenschaftler).

Generiert N 1D-Untergruende (NUR Zufalls-Hintergrund, jede Schicht log-uniform
aus sigma_range) und rechnet mit SimPEG die zugehoerigen dB/dt-Forward-Kurven
(Zentralschleife src=rx=[0,0,0.5], festes Schichtraster, log-Zeiten 1e-5..2e-2 s).
Pro Probe wird ein eigener Loop-Radius und Sendestrom log-uniform gezogen.

Ausgabe:
  - <out>.npz  : models, responses, radii, currents, times, thicknesses
  - <out>.json : Meta-Datei mit allen Bereichen + Spalten-Doku
  - <out>.xlsx : optional (--xlsx), EINE Datei; ERSTES Sheet = README mit
                 Rohdaten-Beschreibung (Bereiche, Schichtanzahl, Mix, Einheiten),
                 dann models / responses / mesh_times (--xlsx-data-only: nur models
                 + responses). Braucht openpyxl oder xlsxwriter, sonst CSV-Fallback

Bestehenden Trainings-Cache direkt exportieren (ohne neu zu rechnen):
  --from-json tdem_results/training_data_n50000_s42_sig0.0001-10.json --xlsx

EIGENE Modelle des Kollegen vorwaerts rechnen (Sheet/CSV mit sigma-Spalten):
  --my-models mein_modell.xlsx --xlsx     # -> gleiches xlsx mit models+responses

Excel schlank halten (nur Daten-Sheets models+responses, ohne meta/mesh_times):
  --xlsx-data-only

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
    "xlsx_data_only": False,        # True -> xlsx nur mit models+responses (schlank)
    "from_json": None,              # z. B. "tdem_results/training_data_n50000_s42_sig0.0001-10.json"
    "my_models": None,               # eigene Modelle (.xlsx/.csv, sigma-Spalten) -> Forward rechnen
    "radius_fix": 50.0, "current_fix": 5.0,   # feste Geometrie fuer --my-models ohne r/i-Spalten
}


def build_sheets(readme_rows, times, thicknesses, models, responses, radii, currents,
                 data_only=False):
    """Baut die Excel-Sheets: [(name, rows)], rows = Zeilen-Listen.
    ERSTES Sheet = README (Rohdaten-Beschreibung, readme_rows = [key, value]-Paare),
    dann models, responses, optional mesh_times.
    data_only=True: nur README + models + responses (schlank zum Weitergeben).
    models: (N, n_layer) sigma S/m; responses: (N, n_times) dB/dt T/s."""
    n_layer = models.shape[1]
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))   # Schichtgrenzen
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
    sheets = [("README", [["key", "value"]] + readme_rows),
              ("models", models_rows), ("responses", responses_rows)]
    if not data_only:
        sheets.append(("mesh_times", mesh_rows))
    return sheets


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


def read_models_file(path):
    """Liest selbst erstellte Modelle: .xlsx (Sheet 'models' bzw. erstes Sheet,
    Spalten mit 'sigma' im Header) oder .csv. Optionale Spalten radius_m /
    current_A je Zeile (fehlend -> None, main fuellt radius_fix/current_fix).
    Rueckgabe: models (N, n_layer), radii (Liste mit evtl. None), currents (Liste)."""
    if path.lower().endswith(".xlsx"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb["models"] if "models" in wb.sheetnames else wb.active
        rows = list(ws.iter_rows(values_only=True))
    else:
        import csv
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    hdr = [str(h).strip().lower() if h is not None else "" for h in rows[0]]
    sig_cols = [j for j, h in enumerate(hdr) if "sigma" in h]
    if not sig_cols:
        raise SystemExit(f"{path}: keine sigma-Spalten im Header gefunden: {hdr}")
    rj = hdr.index("radius_m") if "radius_m" in hdr else None
    cj = hdr.index("current_a") if "current_a" in hdr else None
    models, radii, currents = [], [], []
    for row in rows[1:]:
        try:
            if row is None or len(row) <= max(sig_cols):
                continue
            float(row[0])                      # probe-Spalte numerisch? (Top-Zeile ueberspringen)
            sig = [float(row[j]) for j in sig_cols]
        except (TypeError, ValueError, IndexError):
            continue
        models.append(sig)
        radii.append(float(row[rj]) if rj is not None and row[rj] not in (None, "") else None)
        currents.append(float(row[cj]) if cj is not None and row[cj] not in (None, "") else None)
    try:
        models = np.array(models, dtype=np.float64)
    except ValueError:
        raise SystemExit(f"{path}: Modelle haben ungleiche Schichtanzahl")
    return models, radii, currents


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
    ap.add_argument("--xlsx-data-only", action="store_true",
                    help="xlsx nur mit den Daten-Sheets models+responses (schlank)")
    ap.add_argument("--my-models", default=None,
                    help="eigene Modelle (.xlsx Sheet 'models' oder .csv mit sigma-Spalten, "
                         "optional radius_m/current_A je Zeile) laden und Forward rechnen")
    ap.add_argument("--radius-fix", type=float, default=None,
                    help="fester Loop-Radius fuer --my-models ohne radius_m-Spalte (Default: CFG)")
    ap.add_argument("--current-fix", type=float, default=None,
                    help="fester Sendestrom fuer --my-models ohne current_A-Spalte (Default: CFG)")
    args = ap.parse_args()
    # CLI gewinnt, sonst Default aus dem Settings-Block (CFG) oben
    for _k in ("n", "seed", "out", "sigma_min", "sigma_max", "radius_min",
               "radius_max", "current_min", "current_max", "frac_realistic",
               "frac_anomaly", "frac_jumpy", "n_times", "from_json", "my_models",
               "radius_fix", "current_fix"):
        _cli = getattr(args, _k)
        if _cli is None:
            setattr(args, _k, CFG[_k])
    if not args.xlsx:
        args.xlsx = bool(CFG["xlsx"])
    if not args.xlsx_data_only:
        args.xlsx_data_only = bool(CFG["xlsx_data_only"])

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

    if args.my_models:
        # eigene Modelle des Kollegen laden und Forward rechnen (SimPEG)
        models, radii_l, currents_l = read_models_file(args.my_models)
        if models.shape[1] != n_layer:
            raise SystemExit(f"{args.my_models}: {models.shape[1]} Schichten, "
                             f"Raster hat aber {n_layer} (23 Dicken + Halbraum)")
        radii = np.array([args.radius_fix if v is None else v for v in radii_l],
                         dtype=np.float64)
        currents = np.array([args.current_fix if v is None else v for v in currents_l],
                            dtype=np.float64)
        print(f"Eigene Modelle: {args.my_models} ({len(models)} Modelle, "
              f"R je Probe: {radii.min():g}..{radii.max():g} m, "
              f"I: {currents.min():g}..{currents.max():g} A) -> Forward ...")
        responses = np.empty((len(models), n_times))
        for i in range(len(models)):
            if i % 100 == 0:
                print(f"  Forward {i}/{len(models)} ...")
            responses[i] = m.run_1d_tdem_forward(
                thicknesses, models[i], times, src_location, rx_location,
                radius=float(radii[i]), current=float(currents[i]))
        np.savez(out_npz, models=models, responses=responses, radii=radii,
                 currents=currents, times=times, thicknesses=thicknesses)
        print(f"Fertig: {len(models)} eigene Modelle -> {out_npz}")
    elif args.from_json:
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
        for _fk in ("frac_realistic", "frac_anomaly", "frac_jumpy"):
            if _fk in tmeta:
                setattr(args, _fk, float(tmeta[_fk]))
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

    # --- README (erstes Excel-Sheet): harte Fakten zu den Rohdaten ---
    quelle = (f"eigene Modelle via --my-models: {args.my_models}" if args.my_models
              else (f"Trainings-Cache: {args.from_json}" if args.from_json
                    else f"neu generiert (n={args.n}, seed={args.seed})"))
    readme_rows = [
        ["ROHDATEN TDEM-1D (SimPEG-Forward, ROH = ohne Rauschen)", ""],
        ["n_proben", int(len(models))],
        ["seed", int(args.seed)],
        ["quelle", quelle],
        ["sigma_S_per_m", f"{args.sigma_min:.1e} .. {args.sigma_max:.1e} S/m "
                          f"(log-uniform JE SCHICHT; Standard 1e-4 .. 1e1)"],
        ["schichten", f"{n_layer} Schichten = {len(thicknesses)} finite Dicken + Halbraum; "
                      f"Dicken/Grenzen siehe Sheet mesh_times; models-Spalten L01..L{n_layer:02d} "
                      f"= Schichten 1..{n_layer} (jeweils zwischen layer_top_m/layer_bot_m)"],
        ["zeitkanaele_s", f"{n_times} Kanaele, log-gleichverteilt {times[0]:.1e} .. "
                          f"{times[-1]:.1e} s (Werte siehe mesh_times)"],
        ["forward_einheit", "responses = dB/dt in T/s (1 T/s = 1e9 nT/s = 1e12 pT/s); "
                            "Vorzeichen wie SimPEG StepOff (dB/dt < 0); KEIN Rauschen, "
                            "KEINE Totzeit-Maske in den Rohdaten"],
        ["geometrie", "Zentralschleife (circular loop), src=rx=[0, 0, 0.5] m; "
                      "radius_m und current_A JE PROBE log-uniform aus den Bereichen "
                      "(eigene Spalten in models/responses)"],
        ["radius_bereich_m", f"{args.radius_min:g} .. {args.radius_max:g} (log-uniform)"],
        ["strom_bereich_A", f"{args.current_min:g} .. {args.current_max:g} (log-uniform)"],
        ["modell_mix", f"{args.frac_realistic:.0%} realistisch (glatter Trend 50/50 + wenige "
                       f"Anomalien) / {args.frac_anomaly:.0%} starke Anomalien / "
                       f"{args.frac_jumpy:.0%} sprunghaft-blockig / Rest rein zufaellig "
                       f"(model_gen=4)"],
        ["totzeit_hinweis", "t_excl haengt von R/I ab: t_excl = "
                           "turnoff_exclusion_time(R, I)['t_excl'] (main_clean_00.py); Kanaele mit "
                           "t < t_excl sind senderbedingt gestoert (in Rohdaten NICHT maskiert)"],
        ["sheets", "README = diese Seite | models = probe, radius_m, current_A, L01..L24 sigma S/m "
                   "(Zeile 2 = Schicht-Top in m) | responses = probe, radius_m, current_A, dB/dt je "
                   "t=...s (Header) | mesh_times = time_s, thickness_m, layer_top_m, layer_bot_m"],
        ["laden_npz", "d = np.load('<out>.npz'); models, responses, radii, currents, times, "
                     "thicknesses = d['models'], d['responses'], d['radii'], d['currents'], "
                     "d['times'], d['thicknesses']"],
    ]

    if args.xlsx:
        # EINE xlsx-Datei: ERST README (Rohdaten-Beschreibung), dann models, responses,
        # optional mesh_times
        sheets = build_sheets(readme_rows, times, thicknesses, models, responses,
                              radii, currents, data_only=args.xlsx_data_only)
        engine = write_xlsx(out_abs + ".xlsx", sheets)
        if engine:
            print(f"Excel gespeichert: {out_abs}.xlsx "
                  f"(Sheets: {[n for n, _ in sheets]}; via {engine})")
        else:
            import csv
            by_name = {n: rows for n, rows in sheets}
            for tag in ("models", "responses"):
                with open(out_abs + f"_{tag}.csv", "w", newline="",
                          encoding="utf-8") as f:
                    csv.writer(f).writerows(by_name[tag])
            print("WARNUNG: weder openpyxl noch xlsxwriter installiert -> CSV-Fallback: "
                  f"{out_abs}_models.csv + {out_abs}_responses.csv "
                  f"( fuer .xlsx: pip install openpyxl)")


if __name__ == "__main__":
    main()
