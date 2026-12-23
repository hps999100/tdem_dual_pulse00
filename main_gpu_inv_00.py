# -*- coding: utf-8 -*-
"""GPU-Inversion OHNE neuronales Netz: reine SimPEG-1D-Inversion auf der GPU.

Nutzt den exakten torch-FF (ff_forward_torch aus main_FFNN_00) + Autograd:
L2/L1-Tikhonov auf log10(sigma) + Datenmisfit in log10|dB/dt|, Multi-Start als
eine (M*n_starts, n_layer)-Batch -> TAUSENDE Stationen pro Iterationsschritt
parallel auf der GPU (M Stationen x S Starts in EINEM FF-Durchlauf).
Normalerweise KEIN warm start (m0_warm=None): klassische Inversion, nur GPU-
beschleunigt. Optional (--nn-warmstart / CFG nn_warmstart=True): best-of-N
one-pass-NN als Warmstart - NN wird aus vorhandenem Checkpoint geladen
(--nn-ckpt <Laufordner>) oder kurz auf dem Synth-Cache trainiert; Datei bleibt
sonst NN-frei. Bei Warmstart wird im selben Lauf auch der kalte Vergleich
gerechnet (nn_do_cold_compare) und geplottet: schwarz = wahr, blau = GPU kalt,
rot = GPU warm, gruen gestrichelt = NN one-pass.

Stationen werden nach Geometrie (R, I) gruppiert (C haengt von R/I ab);
innerhalb einer Gruppe in Chunks (CFG["chunk_stations"]) gegen VRAM-Limit.

Eingabe --stations:
  Fall A: EINE Datei, Header-Zeile, erste Spalte Zeit (s), dann je Station
          eine Spalte dB/dt. Einheit aus Header ([T/s], [nT/s], [pT/s],
          [mT/s], [uT/s]) - FGM3D liefert B/dt = dB/dt in T/s; Datei evtl.
          nT/s (-> /1e9) oder pT/s (-> /1e12). Ohne Unit-Header: Heuristik
          (Median |dB/dt| > 1e-3 -> nT/s). Optionale Spalten r/i = Geometrie
          je Station, sonst --radius/--current.
  Fall B: Verzeichnis -> eine Datei pro Station (2 Spalten: t, dB/dt).
Feldkurven werden log-log auf die Modell-Zeiten interpoliert.

Ausgabe --out: <out>.json (Config + Ergebnis je Station) + <out>.npz
(models, p16, p84, datas, dpred, radii, currents) + Plots (Profile je Station,
Datenfit, Untergrund-Sektion 2D log10(sigma) ueber Station x Tiefe).

Aufruf:  python main_gpu_inv_00.py --stations daten/stationen.csv --out tdem_results/gpu_inv
         python main_gpu_inv_00.py --ffnn-json tdem_results/.../ffnn_results.json \
              --out tdem_results/gpu_inv_bench   # FFNN-Benchmark-Kurven als Stationen
         python main_gpu_inv_00.py --training-json tdem_results/training_data_n50000_s42_sig0.0001-10.json \
              --n-max 100 --out tdem_results/gpu_inv_train_smoke   # Trainings-Cache-Proben als Stationen
         python main_gpu_inv_00.py --synth 20 --out tdem_results/gpu_inv_synth20
              # 20 synthetische Proben WIE IM FFNN (Cache wenn vorhanden, sonst via SimPEG
              # neu erstellt), feste Geometrie --radius/--current (Default 50 m / 5 A)
         python main_gpu_inv_00.py --synth 20 --radius 10:100 --current 1:20 ...
              # zusaetzlich mit Geometrie-Band (log-uniform je Probe wie im FFNN-Training)
# Ohne CLI-Args (Spyder %runfile): CFG-Synth-Default synth_n=20 bei 50 m/5 A,
# out automatisch tdem_results/<YYYYMMDD_HHMMSS>/gpu_inv_synth20_r50_i5.* - nichts
# weiter einzutragen.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

# --- Stale-Guard (NUR Warnung, kein Abbruch) ---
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
          "  Version anhand der SHA1 oben pruefen. Caches liegen "
          "CWD-relativ in ./tdem_results/. Feld-Laptop ohne git darf so laufen.")
# --- Ende Stale-Guard ---

sys.path.insert(0, _SDIR)
import main_clean_00 as m
import main_FFNN_00 as ff   # torch-FF + invert_ffnn_multi (main() ist ge-guarded)

# =============================================================================
# ALLE EINSTELLUNGEN in einem Block
# =============================================================================
CFG = {
    # Schichtraster/Zeitkanäle wie im FF-Training (FF-Konstanten passen dazu)
    "z_multiplier": 1.25, "first_layer": 0.39, "z_max": 265.0, "n_layer": 24,
    "n_times": 40, "t_max_s": 0.05,
    # Sensor/Rauschen (FGM3D, 20 pT/sqrt(Hz), BW 4000 Hz - siehe main_clean_00)
    "n_stacks": 1024, "noise_floor_k": 3.0,
    "ff_dtype": "complex64",          # fp32 reicht (rel. Fehler ~1e-6)
    "ff_tf32": True,                  # Hankel-Matmuls auf Tensor-Cores (TF32, fp32-Akkum.,
                                     # rel. ~1e-3 -> fuer log10-Misfit unerheblich; rTE bleibt
                                     # fp32). --no-tf32 schaltet aus; validate_forward ohne TF32.
    # Inversion (rein klassisch auf GPU, KEIN NN, kein warm start)
    "n_starts": 1, "n_iter": 150, "inv_lr": 0.05,   # Default 1 Start: warm = best-of-N + Hybrid-
                                                    # Refine (nn_hybrid_iter), kalt via nn_do_cold_compare;
                                                    # p16-p84-Band wird nur bei n_starts>1 gezeichnet
    "reg_type": "l1",                    # "l1" (kantenerhaltend) oder "l2"
    "reg_alpha_x": 0.02, "reg_alpha_s": 0.0,
    "beta0": 50.0, "beta_cooling": 0.97, "beta_min": 1.0,
    "optimizer": "nadam", "w_clip": 1e4, "chan_weight": "equal",
    "early_stop_patience": 25, "early_stop_tol": 5e-4,
    "sigma_range": (1e-4, 10.0),        # Bounds wie im Training
    "chunk_stations": 256,              # Stationen pro FFNN-Batch (VRAM-Schranke)
    "seed": 42,
    "deterministic": True,           # bit-genaue Reproduzierbarkeit (gleiche GPU/torch)
    "grad_checkpoint": False,        # rTE per Recompute im Backward: ~3-4x weniger VRAM, ~1.3x Zeit
    "save_on_cpu": False,            # FF-Activations in CPU-RAM: spart VRAM, ~2x Zeit (PCIe)
    # Fokus-Fenster fuer Reg-Gewichtung + Auswertung (grau in Plots)
    "focus_top_m": 25.0, "focus_bottom_m": 200.0, "focus_w_out": 4.0,
    "profile_log_depth": True,       # zusaetzlich zum linearen Profil-Grid auch
                                     # log-Tiefen-Variante (<out>_profile_logdepth.*)
    "plot_max_profile": 40,          # max. Stationen im Profil-Grid (alle, wenn <= Wert)
    "plot_max_fit": 40,              # max. Stationen im Datenfit-Grid
    "fit_only_usable": False,        # True: im Fit-Plot nur nutzbare Kanaele zeichnen
                                     # (t>=t_excl & |dB/dt|>=k*noise); False: ungenutzte
                                     # als hellgraue x markieren + Totzeit schattieren
    "do_simpeg": True,               # klassische SimPEG-Referenz je Station mitrechnen und
                                     # als Linie plotten - GECACHED (tdem_results/simpeg_inv_cache.json,
                                     # Key inkl. Daten-Hash + Params); --no-simpeg schaltet aus.
                                     # ACHTUNG: erstes Mal pro Station langsam (~30-90 s CPU)
    "simpeg_max_iter": 50,           # max_iter der SimPEG-Referenz (Cache-Param)
    # Default-Eingabe fuer Start OHNE CLI-Argumente (z. B. Spyder %runfile):
    # hier eintragen, was invertiert werden soll; CLI-Argumente gewinnen.
    "stations": None,            # Stations-Datei/Verzeichnis (Feld); wenn gesetzt, schaltet
                                 # es synth_n ab (explizite Quelle gewinnt ueber Synth-Default)
    "ffnn_json": None,           # oder: ffnn_results.json eines FFNN-Laufs
    "out": None,                 # None = automatisch aus dem Modus in NEUEM Run-Ordner:
                                 #   tdem_results/<YYYYMMDD_HHMMSS>/gpu_inv_synth<N>_r.._i..
                                 #   (bzw. gpu_inv_train<N> | gpu_inv_ffnnjson | gpu_inv_stations);
                                 #   explizites out (hier oder --out) bleibt in tdem_results/ flach
    "radius": 50.0, "current": 5.0,   # Skalar (fix, z. B. 50.0) ODER [min, max] als Bereich
                                     # (log-uniform je Probe wie im FFNN-Training);
                                     # --stations braucht Skalar (feste Geometrie je Datei)
    "synth_n": 40,                   # Default-Modus: N synthetische Stationen WIE IM FFNN bauen
                                     # (Cache laden wenn vorhanden, sonst via SimPEG) + invertieren
                                     # + plotten; 0 = aus, dann stations/ffnn_json/training_json setzen
    "training_json": None,           # oder: Trainings-Cache (training_data_n...json) - erste
                                     #     n_max Proben als Stationen (inkl. true_model)
    "n_max": 200,                    # wie viele Proben aus --training-json uebernommen werden
    # Optionaler NN-Warmstart (best-of-N one-pass -> m0_warm); sonst bleibt die
    # Inversion rein klassisch (kalt, m0_warm=None).
    "nn_warmstart": True,            # Default an: GPU-Inv startet von best-of-N one-pass
                                     #   (= NN-Hybrid: best-of-N als Start + nn_hybrid_iter
                                     #   FFNN-Refine)
    "nn_ckpt": "models",             # NN-Ordner: "models" (falls vorhanden), sonst "tdem_results/"
                                     #   (ZIP-Pfad mit gpu_inv_nn_final.pth + inv_norm_stats.pth,
                                     #   Arch [128]x4; Loader sucht beides). Fehlt/inkompatibel ueberall
                                     #   -> einmalig neu trainieren -> tdem_results/.
                                     #   Alternativen: "tdem_results/sweep_hidden_dims", "tdem_results/<FFNN-Run>"
    "nn_train_samples": 20000,     # nur fuer Training ohne vorhandenes ckpt
    "train_radius": [10.0, 100.0], "train_current": [1.0, 20.0],  # Band wie FFNN Phase 1
    "nn_epochs": 80, "nn_batch_size": 256, "nn_lr": 2e-3,
    "nn_hidden_dims": [128, 128, 128, 128],  # muss zum nn_ckpt passen (Sweep-Empfehlung [128]x4)
    "nn_bestof_n": 10,               # MC-Dropout-Kandidaten je Station (Physik-Score via FF)
    "nn_hybrid_iter": 60,            # Iterationen der warmen GPU-Inv (statt n_iter)
    "nn_warm_jitter": 0.3,            # Jitter (dex) der warmen Starts
    "nn_do_cold_compare": True,       # bei Warmstart zusaetzlich kalten Lauf rechnen
                                     # -> Plots zeigen wahr/kalt/warm/NN in einem Bild
    "frac_realistic_train": 0.60, "frac_anomaly_train": 0.05,
    "frac_jumpy_train": 0.10,        # Modell-Mix wie im FFNN-Training
}

_UNIT_FACTOR = {"t/s": 1.0, "nt/s": 1e9, "pt/s": 1e12, "mt/s": 1e3,
                "ut/s": 1e6, "µt/s": 1e6, "us/s": 1e6}


def _geo_val(v):
    """Geometrie-Eingabe -> float (fix) oder (min, max)-Tupel (Bereich).
    Akzeptiert Skalar, 'min:max'-String (CLI) oder [min, max]-Liste (CFG).
    Bereich = log-uniform je Probe, genau wie radius/current im FFNN-Training
    (generate_training_data_1d)."""
    if v is None:
        return None
    if isinstance(v, str):
        if ":" in v:
            a, b = v.split(":", 1)
            return (float(a), float(b))
        return float(v)
    if isinstance(v, (tuple, list)):
        return (float(v[0]), float(v[1]))
    return float(v)


def _geo_tag(g):
    """Tag fuer Datei-/Cache-Namen: fix -> '50', Bereich -> '10-100'."""
    if isinstance(g, tuple):
        return f"{g[0]:g}-{g[1]:g}"
    return f"{g:g}"


def read_stations(path, default_radius, default_current):
    """Liest Feld-Stationen. Rueckgabe:
    times (n_t,), datas (N, n_t) in T/s, radii (N,), currents (N,), names (N,).
    Siehe Modul-Docstring fuer die Formate."""
    def _load_numeric(fname):
        with open(fname, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()
                     and not ln.lstrip().startswith("#")]
        if not lines:
            raise ValueError(f"{fname}: leer")
        header = None
        first = lines[0].replace(",", " ").replace(";", " ").split()
        try:
            [float(x) for x in first]
        except ValueError:
            header = lines[0].lower()
            lines = lines[1:]
        rows = [[float(x) for x in ln.replace(",", " ").replace(";", " ").split()]
                for ln in lines]
        return header, np.array(rows, dtype=np.float64)

    def _unit_factor(header, vals, fname):
        # Einheit aus Header (z. B. "db/dt [nt/s]"), sonst Heuristik
        if header:
            h = header.lower()
            for u, fac in _UNIT_FACTOR.items():
                if u in h:
                    return fac
        med = np.median(np.abs(vals[np.abs(vals) > 0])) if np.any(vals != 0) else 0.0
        if med > 1e-3:
            print(f"  Hinweis {fname}: Median |dB/dt| = {med:.3e} > 1e-3 -> "
                  f"nehme nT/s an (teile durch 1e9)")
            return 1e9
        return 1.0   # T/s

    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path)
                       if f.lower().endswith((".txt", ".csv", ".dat")))
        if not files:
            raise ValueError(f"{path}: keine Stations-Dateien gefunden")
        times, curves, radii, currents, names = None, [], [], [], []
        for f in files:
            header, arr = _load_numeric(f)
            fac = _unit_factor(header, arr[:, 1], os.path.basename(f))
            t, d = arr[:, 0], arr[:, 1] / fac
            order = np.argsort(t)
            if times is None:
                times = t[order]
            curves.append(d[order])
            radii.append(float(default_radius))
            currents.append(float(default_current))
            names.append(os.path.splitext(os.path.basename(f))[0])
        datas = np.array([np.interp(times, times, c) for c in curves])  # gleiche t
        return times, datas, np.array(radii), np.array(currents), names

    # Fall A: eine Datei, viele Stationen
    header, arr = _load_numeric(path)
    fac = _unit_factor(header, arr[:, 1:], os.path.basename(path))
    times = arr[:, 0]
    order = np.argsort(times)
    times = times[order]
    datas = arr[order, 1:] / fac
    names = [f"sta{j}" for j in range(datas.shape[1])]
    radii = np.full(datas.shape[1], float(default_radius))
    currents = np.full(datas.shape[1], float(default_current))
    if header:
        h = header.replace(",", " ").replace(";", " ").split()
        for j, col in enumerate(h[1:]):
            if col in ("r", "radius", "radius_m") and j < datas.shape[1]:
                # r/i als eigene Spalten hinter den Daten? -> hier: Namen-Mapping
                pass
    return times, datas, radii, currents, names


def _cache_path(name):
    """Cache-Datei aufloesen: zuerst tdem_results/ (lokal, wird beschrieben), sonst
    data/ (aus dem GitHub-ZIP mitgeliefert). Wenn nirgends vorhanden -> tdem_results/
    (dort wird neu generiert und gespeichert). Beim Laden aus data/ mit passendem
    Header wird NICHT zurueckgeschrieben (generate_training_data_1d gibt early zurück)."""
    p_res = os.path.join("tdem_results", name)
    if os.path.exists(p_res):
        return p_res
    p_data = os.path.join("data", name)
    if os.path.exists(p_data):
        print(f"Cache aus data/ (ZIP) verwendet: {p_data}")
        return p_data
    return p_res


def _load_or_train_nn(cfg, times, thicknesses, n_layer, src_location, rx_location, device):
    """One-pass-NN fuer den Warmstart: vorhandenes Checkpoint laden (nn_ckpt =
    Laufordner mit inversion_mlp_final.pth/gpu_inv_nn_final.pth (oder
    tdem_inversion_checkpoint.pth/gpu_inv_nn_ckpt.pth) + inv_norm_stats.pth)
    ODER kurzes Training auf dem Synth-Cache
    (nn_train_samples, Band train_radius/train_current wie FFNN Phase 1).
    Speichert das neue NN als tdem_results/gpu_inv_nn_ckpt.pth +
    inv_norm_stats.pth + gpu_inv_nn_final.pth (naechster Lauf: nn_ckpt setzen).
    Rueckgabe: (inv_model, inv_norm)."""
    import torch
    ckpt = cfg.get("nn_ckpt")
    model_file = norm_file = None
    if ckpt:
        # Such-Ordner: nn_ckpt zuerst, dann tdem_results/ (lokale Caches) -
        # erst wenn nirgends ein komplettes Paar (Modell + inv_norm_stats.pth) liegt,
        # wird unten neu trainiert
        dirs = [ckpt] + ([] if ckpt == "tdem_results" else ["tdem_results"])
        for d in dirs:
            if os.path.isdir(d):
                for cand in ("inversion_mlp_final.pth", "gpu_inv_nn_final.pth",
                             "tdem_inversion_checkpoint.pth", "gpu_inv_nn_ckpt.pth"):
                    p = os.path.join(d, cand)
                    if os.path.exists(p):
                        model_file = p
                        break
                if model_file:
                    norm_file = os.path.join(d, "inv_norm_stats.pth")
                    break
            elif os.path.isfile(d):
                model_file = d
                norm_file = os.path.join(os.path.dirname(d) or ".",
                                         "inv_norm_stats.pth")
                break
    if model_file and os.path.exists(model_file) and norm_file and os.path.exists(norm_file):
        model = m.TDEMInversionMLP(n_time_channels=len(times),
                                   n_model_params=n_layer,
                                   hidden_dims=tuple(cfg["nn_hidden_dims"]))
        sd = torch.load(model_file, map_location=device, weights_only=False)
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        try:
            model.load_state_dict(sd)
        except RuntimeError as e:
            # z. B. alte Architektur (512x512x256) vs. nn_hidden_dims=[128]x4:
            # nicht abbrechen, sondern mit WARNUNG neu trainieren (s. u.)
            print(f"WARNUNG: NN-Checkpoint {model_file} passt nicht zu "
                  f"n_times={len(times)}, n_layer={n_layer}, "
                  f"hidden={tuple(cfg['nn_hidden_dims'])} -> trainiere neu.\n"
                  f"  ({str(e).splitlines()[0]})")
            model_file = None
        if model_file is not None:
            model.to(device).eval()
            inv_norm = torch.load(norm_file, map_location="cpu", weights_only=False)
            print(f"NN-Warmstart: Checkpoint geladen: {model_file} "
                  f"(+ {os.path.basename(norm_file)})")
            return model, inv_norm
    if ckpt:
        print(f"NN-Warmstart: {ckpt} nicht gefunden/vollstaendig/inkompatibel "
              f"-> trainiere neu ...")
    else:
        print(f"NN-Warmstart: kein nn_ckpt -> kurzes one-pass-Training "
              f"({cfg['nn_train_samples']} Proben, {cfg['nn_epochs']} Epochen) ...")
    n_tr = int(cfg["nn_train_samples"])
    cache_json = _cache_path(os.path.basename(
        m.training_cache_name(n_tr, cfg["seed"], tuple(cfg["sigma_range"]))))
    models, responses, radii, currents = m.generate_training_data_1d(
        n_samples=n_tr, times=times,
        src_location=src_location, rx_location=rx_location,
        thicknesses=thicknesses, sigma_range=tuple(cfg["sigma_range"]),
        radius=tuple(cfg["train_radius"]), current=tuple(cfg["train_current"]),
        n_workers=None, seed=cfg["seed"], cache_json=cache_json,
        frac_realistic=cfg.get("frac_realistic_train", 0.60),
        frac_anomaly=cfg.get("frac_anomaly_train", 0.05),
        frac_jumpy=cfg.get("frac_jumpy_train", 0.10))
    os.makedirs("tdem_results", exist_ok=True)
    ckpt_file = os.path.join("tdem_results", "gpu_inv_nn_ckpt.pth")
    model, losses, inv_norm, metrics = m.train_inversion_mlp(
        responses=responses, models=models, times=times,
        n_model_params=n_layer, n_time_channels=len(times),
        epochs=int(cfg["nn_epochs"]), batch_size=int(cfg["nn_batch_size"]),
        lr=float(cfg["nn_lr"]), device=device,
        hidden_dims=tuple(cfg["nn_hidden_dims"]),
        radii=radii, currents=currents, seed=cfg["seed"],
        split=(0.6, 0.2, 0.2),
        checkpoint_every=max(25, int(cfg["nn_epochs"]) + 1),
        checkpoint_file=ckpt_file, train_noise=True,
        n_stacks_train=(256.0, 4096.0), noise_floor_k=cfg["noise_floor_k"],
        loss_type="rms")
    torch.save(model.state_dict(),
               os.path.join("tdem_results", "gpu_inv_nn_final.pth"))
    print(f"  test-RMSE log10(sigma) = {metrics['test_rmse_log10_sigma']:.4f}; "
          f"gespeichert: {ckpt_file} + inv_norm_stats.pth + gpu_inv_nn_final.pth "
          f"(naechster Lauf: nn_ckpt='tdem_results')")
    return model, inv_norm


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default=None,
                    help="CSV/TXT (t + dB/dt je Station) ODER Verzeichnis (eine Datei pro Station)")
    ap.add_argument("--ffnn-json", default=None,
                    help="ffnn_results.json: FFNN-Benchmark-Kurven als Stationen uebernehmen "
                         "(inkl. true_model -> Faktor-Vergleich vs GPU-Inv)")
    ap.add_argument("--synth", type=int, default=None,
                    help="N synthetische Stationen WIE IM FFNN aufbauen (Sample-Size): Cache lesen "
                         "wenn vorhanden, sonst via SimPEG erstellen. Geometrie = --radius/--current: "
                         "Skalar -> fix (eine Gruppe, max. parallel); Bereich 'min:max' -> log-uniform "
                         "je Probe wie im FFNN-Training (jede Probe eigene Gruppe)")
    ap.add_argument("--training-json", default=None,
                    help="Trainings-Cache JSON (training_data_n...json): erste --n-max Proben "
                         "(responses/radii/currents/models) als Stationen invertieren; "
                         "Raster/Zeit/Sigma-Range werden aus dem meta-Header uebernommen")
    ap.add_argument("--n-max", type=int, default=None,
                    help="nur die ersten N Proben aus --training-json (Default: CFG n_max)")
    ap.add_argument("--nn-warmstart", action="store_true", default=None,
                    help="GPU-Inv mit best-of-N one-pass warmstarten (m0_warm, warm_frac=1)")
    ap.add_argument("--nn-ckpt", default=None,
                    help="Laufordner oder .pth des one-pass-NN (inversion_mlp_final.pth / "
                         "gpu_inv_nn_final.pth + inv_norm_stats.pth); ohne Angabe -> kurzes "
                         "Training auf Synth-Cache")
    ap.add_argument("--nn-train-samples", type=int, default=None)
    ap.add_argument("--nn-epochs", type=int, default=None)
    ap.add_argument("--nn-bestof-n", type=int, default=None)
    ap.add_argument("--nn-hybrid-iter", type=int, default=None)
    ap.add_argument("--radius", default=None,
                    help="Loop-Radius (m): Skalar (fix, z. B. 50) ODER Bereich 'min:max' "
                         "(z. B. 10:100, log-uniform je Probe wie im FFNN-Training); Default aus CFG")
    ap.add_argument("--current", default=None,
                    help="Sendestrom (A): Skalar (z. B. 5) ODER Bereich 'min:max'; Default aus CFG")
    ap.add_argument("--out", default=None, help="Ausgabepraefix; Default aus CFG")
    ap.add_argument("--n-stacks", type=float, default=None)
    ap.add_argument("--n-iter", type=int, default=None)
    ap.add_argument("--n-starts", type=int, default=None)
    ap.add_argument("--reg-type", default=None, choices=["l1", "l2"])
    ap.add_argument("--reg-alpha-x", type=float, default=None)
    ap.add_argument("--ff-dtype", default=None, choices=["complex64", "complex128"])
    ap.add_argument("--no-tf32", action="store_true",
                    help="TF32-Tensor-Cores fuer die Hankel-Matmuls AUS (Default: an, CFG ff_tf32)")
    ap.add_argument("--no-simpeg", action="store_true",
                    help="SimPEG-Referenzlinie AUS (Default: an, gecached; CFG do_simpeg)")
    ap.add_argument("--grad-checkpoint", action="store_true", default=None,
                    help="rTE-Chunks per Recompute im Backward (weniger VRAM, ~1.3x Zeit)")
    ap.add_argument("--save-on-cpu", action="store_true", default=None,
                    help="FF-Activations in CPU-RAM auslagern (weniger VRAM, ~2x Zeit)")
    args = ap.parse_args()

    cfg = dict(CFG)
    # CLI hat Vorrang, sonst Default aus dem Settings-Block (CFG) oben
    if args.radius is None: args.radius = cfg.get("radius", 50.0)
    if args.current is None: args.current = cfg.get("current", 5.0)
    radius_g = _geo_val(args.radius)       # float (fix) oder (min, max)
    current_g = _geo_val(args.current)
    _out_explicit = (args.out is not None) or bool(cfg.get("out"))  # User-Vorgabe?
    if args.out is None: args.out = cfg.get("out")   # None = automatisch weiter unten
    if args.stations is None: args.stations = cfg.get("stations")
    if args.ffnn_json is None: args.ffnn_json = cfg.get("ffnn_json")
    if args.synth is None: args.synth = int(cfg.get("synth_n", 0) or 0)
    if args.training_json is None: args.training_json = cfg.get("training_json")
    if args.n_max is None: args.n_max = int(cfg.get("n_max", 200))
    if args.nn_warmstart is None: args.nn_warmstart = bool(cfg.get("nn_warmstart", False))
    if args.nn_ckpt is None: args.nn_ckpt = cfg.get("nn_ckpt")
    for k, v in (("nn_train_samples", args.nn_train_samples),
                 ("nn_epochs", args.nn_epochs),
                 ("nn_bestof_n", args.nn_bestof_n),
                 ("nn_hybrid_iter", args.nn_hybrid_iter)):
        if v is not None:
            cfg[k] = v
    for k, v in (("n_stacks", args.n_stacks), ("n_iter", args.n_iter),
                 ("n_starts", args.n_starts), ("reg_type", args.reg_type),
                 ("reg_alpha_x", args.reg_alpha_x), ("ff_dtype", args.ff_dtype),
                 ("grad_checkpoint", args.grad_checkpoint),
                 ("save_on_cpu", args.save_on_cpu)):
        if v is not None:
            cfg[k] = v
    if args.no_tf32:
        cfg["ff_tf32"] = False
    if args.no_simpeg:
        cfg["do_simpeg"] = False

    # Modus: eine explizite Stations-Quelle (stations/training_json/ffnn_json)
    # schaltet den Synth-Default (synth_n) ab; sonst laeuft --synth.
    if args.stations or args.training_json or args.ffnn_json:
        args.synth = 0
    # out automatisch aus dem Modus, wenn weder CLI noch CFG etwas vorgeben.
    # Ohne explizite Vorgabe -> eigener Run-Ordner tdem_results/<YYYYMMDD_HHMMSS>/
    # (Caches wie synth_data_*/training_data_*/NN-ckpt bleiben gemeinsam in tdem_results/)
    if not args.out:
        if args.synth:
            base = (f"gpu_inv_synth{int(args.synth)}"
                    f"_r{_geo_tag(radius_g)}_i{_geo_tag(current_g)}")
        elif args.training_json:
            base = f"gpu_inv_train{int(args.n_max)}"
        elif args.ffnn_json:
            base = "gpu_inv_ffnnjson"
        elif args.stations:
            base = "gpu_inv_stations"
        else:
            base = "gpu_inv"
        if _out_explicit:
            args.out = os.path.join("tdem_results", base)
        else:
            run_dir = os.path.join("tdem_results", time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(run_dir, exist_ok=True)
            args.out = os.path.join(run_dir, base)
            print(f"Run-Ordner: {run_dir}")
        print(f"out automatisch gesetzt: {args.out}")

    m.apply_deterministic(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Geraet: {device}")
    print(f"FF-TF32 (Hankel-Matmuls auf Tensor-Cores, rTE bleibt fp32): "
          f"{bool(cfg.get('ff_tf32', True))}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Raster/Zeitkanäle wie im FF-Training
    times = np.logspace(-5, np.log10(cfg["t_max_s"]), cfg["n_times"])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])
    n_layer = len(thicknesses) + 1
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])

    true_models = None
    if args.synth:
        # N synthetische Stationen bei FESTER Geometrie (eine Gruppe -> max. Batch).
        # Cache-Datei eigens (mit Geometrie im Namen), damit der FFNN-Trainings-
        # Cache (Radius-Bereich) nicht ueberschrieben wird. generate_training_data_1d
        # liest den Cache bei passendem Header, sonst neu via SimPEG + speichert.
        n_synth = int(args.synth)
        cache_json = _cache_path(
            f"synth_data_n{n_synth}_s{cfg['seed']}_sig{cfg['sigma_range'][0]:g}-"
            f"{cfg['sigma_range'][1]:g}_r{_geo_tag(radius_g)}_i{_geo_tag(current_g)}.json")
        models_s, responses_s, radii_s, currents_s = m.generate_training_data_1d(
            n_samples=n_synth, times=times,
            src_location=src_location, rx_location=rx_location,
            thicknesses=thicknesses, sigma_range=tuple(cfg["sigma_range"]),
            radius=radius_g, current=current_g,   # Skalar ODER (min, max)-Bereich
            n_workers=None, seed=cfg["seed"], cache_json=cache_json,
            frac_realistic=cfg.get("frac_realistic_train", 0.60),
            frac_anomaly=cfg.get("frac_anomaly_train", 0.05),
            frac_jumpy=cfg.get("frac_jumpy_train", 0.10))
        t_field = times
        datas_field = np.asarray(responses_s)
        radii = np.asarray(radii_s); currents = np.asarray(currents_s)
        names = [f"synth{j}" for j in range(len(models_s))]
        true_models = list(models_s)
        print(f"Synth-Stationen: {len(models_s)} bei R={_geo_tag(radius_g)} m, "
              f"I={_geo_tag(current_g)} A (Cache: {os.path.basename(cache_json)})")
    elif args.training_json:
        # Trainings-Cache (training_data_n...json): erste n_max Proben als Stationen -
        # responses/radii/currents + true_model direkt uebernehmen; Raster, Zeiten und
        # Sigma-Range aus dem meta-Header (damit FF-Konstanten dazu passen).
        tj = json.load(open(args.training_json, encoding="utf-8"))
        tmeta = tj.get("meta", {})
        if "t_max_s" in tmeta and "n_times" in tmeta:
            times = np.logspace(-5, np.log10(float(tmeta["t_max_s"])),
                                int(tmeta["n_times"]))
            cfg["n_times"] = int(tmeta["n_times"])
            cfg["t_max_s"] = float(tmeta["t_max_s"])
        if tmeta.get("thicknesses"):
            thicknesses = np.array(tmeta["thicknesses"], dtype=np.float64)
            n_layer = len(thicknesses) + 1
            cfg["n_layer"] = n_layer
        if tmeta.get("sigma_range"):
            cfg["sigma_range"] = tuple(float(x) for x in tmeta["sigma_range"])
        n_max = max(1, int(args.n_max))
        n_all = len(tj["models"])
        sel = list(range(min(n_max, n_all)))
        models_t = np.array(tj["models"], dtype=np.float64)[sel]
        datas_field = np.array(tj["responses"], dtype=np.float64)[sel]
        radii = np.array(tj["radii"], dtype=np.float64)[sel]
        currents = np.array(tj["currents"], dtype=np.float64)[sel]
        names = [f"tr{j}" for j in sel]
        true_models = list(models_t)
        t_field = times                  # schon Modell-Zeiten -> Interp = identity
        print(f"Lese Stationen aus Trainings-Cache: {args.training_json} "
              f"({len(sel)} von {n_all} Proben; R/I je Probe aus dem Cache "
              f"(meta: R={tmeta.get('radius')}, I={tmeta.get('current')}))")
    elif args.ffnn_json:
        # Benchmark-Kurven aus ffnn_results.json als "Stationen" uebernehmen
        fj = json.load(open(args.ffnn_json, encoding="utf-8"))
        fcfg = fj.get("config", {})
        times = np.logspace(-5, np.log10(float(fcfg.get("t_max_s", cfg["t_max_s"]))),
                            int(fcfg.get("n_times", cfg["n_times"])))
        bench = fj.get("benchmarks") or {"benchmark": fj.get("benchmark", [])}
        names, dlist, radii, currents, true_models = [], [], [], [], []
        for gkey, entries in bench.items():
            for e in entries:
                names.append(f"{gkey}|{e.get('name', '?')}")
                dlist.append(np.asarray(e["data"], dtype=np.float64))
                radii.append(float(e["radius_m"]))
                currents.append(float(e["current_A"]))
                true_models.append(np.asarray(e["true_model"], dtype=np.float64)
                                   if e.get("true_model") is not None else None)
        t_field = times                      # schon Modell-Zeiten -> Interp = identity
        datas_field = np.array(dlist)
        radii = np.array(radii); currents = np.array(currents)
        print(f"Lese Stationen aus FFNN-Results: {args.ffnn_json} "
              f"({len(names)} Kurven, {len(bench)} Geometrien)")
    else:
        if not args.stations:
            ap.error("--stations, --ffnn-json, --synth oder --training-json angeben")
        if isinstance(radius_g, tuple) or isinstance(current_g, tuple):
            ap.error("--stations braucht feste Geometrie: --radius/--current als "
                     "Skalar (kein Bereich 'min:max')")
        print(f"Lese Stationen: {args.stations} ...")
        t_field, datas_field, radii, currents, names = read_stations(
            args.stations, radius_g, current_g)
    N = datas_field.shape[0]
    print(f"  {N} Stationen, {len(t_field)} Feld-Zeiten "
          f"({t_field[0]:.2e}..{t_field[-1]:.2e} s)")
    # log-log auf Modell-Zeiten interpolieren (ausserhalb: 1e-300 -> maskiert)
    lt_m = np.log10(times)
    lt_f = np.log10(t_field)
    datas = np.empty((N, len(times)))
    for j in range(N):
        d = datas_field[j]
        sgn = np.sign(d[d != 0][0]) if np.any(d != 0) else 1.0
        datas[j] = np.interp(lt_m, lt_f, d, left=sgn * 1e-300, right=sgn * 1e-300)
    # Rohdaten EINMAL auf die GPU - Chunks werden als GPU-Slices uebergeben
    # (invert_ffnn_multi rechnet dobs/Maske/Gewichte dann komplett auf der GPU,
    #  kein H2D pro Chunk)
    datas_gpu = torch.as_tensor(datas, dtype=torch.float64, device=device)

    # SimPEG-Cache: wenn nur in data/ (ZIP) vorhanden, nach tdem_results/ uebernehmen
    # (lesen+schreiben bleibt in tdem_results/; Cache-Keys enthalten Daten-Hash,
    #  treffen also nur bei identischen Stationen/Parametern)
    _sp_data = os.path.join("data", "simpeg_inv_cache.json")
    _sp_res = os.path.join("tdem_results", "simpeg_inv_cache.json")
    if not os.path.exists(_sp_res) and os.path.exists(_sp_data):
        os.makedirs("tdem_results", exist_ok=True)
        shutil.copy(_sp_data, _sp_res)
        print(f"SimPEG-Cache aus data/ (ZIP) uebernommen: {_sp_res}")

    # Geometrie-Gruppen (C haengt von R/I ab)
    groups = {}
    for j in range(N):
        groups.setdefault((round(float(radii[j]), 3), round(float(currents[j]), 3)),
                          []).append(j)
    print(f"  {len(groups)} Geometrie-Gruppe(n): "
          + ", ".join(f"R={r:g}m/I={i:g}A x{len(ix)}" for (r, i), ix in groups.items()))

    # Optionaler NN-Warmstart (best-of-N one-pass) - nachtraeglich, da die
    # Branches oben times/thicknesses/n_layer aus dem Cache-meta setzen koennen
    inv_model = inv_norm = None
    if args.nn_warmstart:
        inv_model, inv_norm = _load_or_train_nn(
            cfg, times, thicknesses, n_layer, src_location, rx_location, device)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results = []
    t0 = time.time()
    for (r, i), idxs in groups.items():
        print(f"\n--- Geometrie R={r:g} m, I={i:g} A: {len(idxs)} Stationen ---")
        sim = ff.build_simpeg_sim(thicknesses, times, src_location, rx_location, r, i)
        C = ff.extract_forward_constants(sim, device, dtype=cfg["ff_dtype"])
        te = float(m.turnoff_exclusion_time(r, i)["t_excl"])
        nd = m.compute_noise_dt(times, n_stacks=cfg["n_stacks"])
        print(f"  Totzeit t_excl={te*1e6:.1f} us; Konstanten dtype={C['C0s'].dtype}")
        # VRAM-adaptives Chunking: autograd behaelt im rTE-Loop ~4.5 Tensoren
        # der Groesse (B, n_layer, n_freq, n_ul) pro Trajektorie (~11 MB fp32).
        # chunk so waehlen, dass B = chunk*n_starts in den freien VRAM passt.
        el = 8 if C["C0s"].dtype == torch.complex64 else 16
        per_traj = n_layer * C["freqs"].shape[0] * C["lambs"].shape[0] * el * 4.5
        if device == "cuda":
            free, _tot = torch.cuda.mem_get_info()
            b_max = max(1, int(0.55 * free / per_traj))
        else:
            b_max = 4096
        chunk = max(1, min(int(cfg["chunk_stations"]),
                           b_max // max(1, int(cfg["n_starts"]))))
        print(f"  Chunk-Groesse adaptiv: {chunk} Stationen "
              f"(B={chunk * int(cfg['n_starts'])} Trajektorien, "
              f"~{chunk * int(cfg['n_starts']) * per_traj / 1e9:.2f} GB autograd, "
              f"frei {free / 1e9:.1f} GB)" if device == "cuda" else
              f"  Chunk-Groesse: {chunk} Stationen (CPU)")
        for c0 in range(0, len(idxs), chunk):
            idc = idxs[c0:c0 + chunk]
            m0_warm, warm_frac, n_iter_use = None, 0.0, cfg["n_iter"]
            dpred_nn_c = None
            if inv_model is not None:
                # best-of-N one-pass je Station (ein NN-Batch + ein FF-Score-Batch),
                # dann GPU-Inv warm: alle Starts = best-of-N + Jitter
                r_warm = ff.invert_direct_bestof_multi(
                    C, inv_model, inv_norm, datas_gpu[idc], times, r, i, device,  # GPU-Slice
                    dead_time=te, n_stacks=cfg["n_stacks"],
                    noise_floor_k=cfg["noise_floor_k"],
                    sigma_bounds=tuple(cfg["sigma_range"]),
                    n_bestof=int(cfg["nn_bestof_n"]),
                    chan_weight=cfg["chan_weight"], w_clip=cfg["w_clip"],
                    tf32=bool(cfg.get("ff_tf32", True)),
                    seed=cfg["seed"] + c0)
                m0_warm = np.array([rr["sigma_best"] for rr in r_warm])
                warm_frac, n_iter_use = 1.0, int(cfg["nn_hybrid_iter"])
                # FF der NN-best-of-N-Modelle (fuer Fit-Plot) - ein Batch auf der GPU
                with torch.no_grad():
                    rdt_g = (torch.float64 if C["C0s"].dtype == torch.complex128
                             else torch.float32)
                    dpred_nn_c = ff.ff_forward_torch(
                        torch.as_tensor(np.log10(m0_warm) * ff.LN10,
                                        dtype=rdt_g, device=device), C,
                        tf32=bool(cfg.get("ff_tf32", True)))
            print(f"  Chunk {c0//chunk + 1}: {len(idc)} Stationen x "
                  f"{cfg['n_starts']} Starts (1 GPU-Batch, n_iter={n_iter_use}"
                  + (", WARMSTART best-of-N" if m0_warm is not None else ", kalt")
                  + ")...")
            common = dict(
                dead_time=te, n_stacks=cfg["n_stacks"],
                noise_floor_k=cfg["noise_floor_k"],
                sigma_bounds=tuple(cfg["sigma_range"]),
                n_starts=cfg["n_starts"],
                lr=cfg["inv_lr"], reg_alpha_x=cfg["reg_alpha_x"],
                reg_alpha_s=cfg["reg_alpha_s"], w_clip=cfg["w_clip"],
                early_stop_patience=cfg["early_stop_patience"],
                early_stop_tol=cfg["early_stop_tol"],
                chan_weight=cfg["chan_weight"],
                optimizer=cfg["optimizer"], beta0=cfg["beta0"],
                beta_cooling=cfg["beta_cooling"], beta_min=cfg["beta_min"],
                reg_type=cfg["reg_type"],
                warm_jitter=float(cfg.get("nn_warm_jitter", 0.3)),
                focus_top_m=cfg["focus_top_m"],
                focus_bottom_m=cfg["focus_bottom_m"],
                focus_w_out=cfg["focus_w_out"],
                grad_checkpoint=cfg["grad_checkpoint"],
                save_on_cpu=cfg["save_on_cpu"],
                tf32=bool(cfg.get("ff_tf32", True)))
            res = ff.invert_ffnn_multi(
                C, datas_gpu[idc], times, r, i, device,   # GPU-Slice, kein H2D
                n_iter=n_iter_use, m0_warm=m0_warm, warm_frac=warm_frac,
                seed=cfg["seed"] + c0, **common)
            # kalter Vergleich im selben Lauf (nur bei Warmstart + Flag)
            res_cold = None
            if m0_warm is not None and bool(cfg.get("nn_do_cold_compare", True)):
                print(f"    + kalter Vergleich: {len(idc)} Stationen x "
                      f"{cfg['n_starts']} Starts (n_iter={cfg['n_iter']}) ...")
                res_cold = ff.invert_ffnn_multi(
                    C, datas_gpu[idc], times, r, i, device,  # GPU-Slice, kein H2D
                    n_iter=cfg["n_iter"], m0_warm=None, warm_frac=0.0,
                    seed=cfg["seed"] + c0 + 5000, **common)
            for kc, (j, rj) in enumerate(zip(idc, res)):
                fac = fac_f = None
                fac_nn = None
                fac_c = fac_cf = None
                if true_models is not None and true_models[j] is not None:
                    tm = true_models[j]
                    zb_ = np.concatenate(([0.0], np.cumsum(thicknesses)))
                    zc_ = np.append(0.5 * (zb_[:-1] + zb_[1:]),
                                    zb_[-1] + thicknesses[-1])
                    fm_ = (zc_ > cfg["focus_top_m"]) & (zc_ < cfg["focus_bottom_m"])

                    def _fac(sb):   # Faktor gesamt + Fokus vs wahres Modell
                        f = float(10 ** np.median(np.abs(
                            np.log10(sb) - np.log10(tm))))
                        ffo = None
                        if fm_.any():
                            ffo = float(10 ** np.median(np.abs(
                                np.log10(sb[fm_]) - np.log10(tm[fm_]))))
                        return f, ffo

                    fac, fac_f = _fac(rj["sigma_best"])              # warm/primaer
                    if res_cold is not None:
                        fac_c, fac_cf = _fac(res_cold[kc]["sigma_best"])  # kalt
                    if m0_warm is not None:
                        # Faktor des NN-Warmstarts (best-of-N) vs wahres Modell
                        fac_nn = float(10 ** np.median(np.abs(
                            np.log10(m0_warm[kc]) - np.log10(tm))))
                # klassische SimPEG-Referenz je Station - GECACHED (erstes Mal pro
                # Station langsam ~30-90 s CPU, dann Cache-Treffer; Key mit Daten-Hash)
                sp_model = None
                fac_sp = None
                if cfg.get("do_simpeg", True):
                    key = (f"gpu_inv:{names[j]}:r{float(radii[j]):.3f}"
                           f":i{float(currents[j]):.3f}:mi{int(cfg['simpeg_max_iter'])}"
                           f":st{int(cfg['n_stacks'])}:ax{cfg['reg_alpha_x']:g}"
                           f":d{_hl.md5(datas[j].tobytes()).hexdigest()[:10]}")
                    sp_model, _sp_dp = m.simpeg_inv_cached(   # dpred fuer Fit-Plot
                        thicknesses, times, datas[j], float(radii[j]),
                        float(currents[j]), key, noise_dt=nd, dead_time=te,
                        noise_floor_k=cfg["noise_floor_k"],
                        max_iter=int(cfg["simpeg_max_iter"]),
                        alpha_x=cfg["reg_alpha_x"])
                    if true_models is not None and true_models[j] is not None:
                        fac_sp = float(10 ** np.median(np.abs(
                            np.log10(sp_model) - np.log10(true_models[j]))))
                # dpred_best kommt direkt aus invert_ffnn_multi (dort batched auf
                # der GPU gerechnet, eine D2H-Kopie pro Chunk) - kein Extra-Forward
                # und kein H2D/D2H pro Station hier
                results.append({
                    "name": names[j], "radius_m": float(radii[j]),
                    "current_A": float(currents[j]),
                    "sigma_best": rj["sigma_best"].tolist(),
                    "p16": rj["p16"].tolist(), "p84": rj["p84"].tolist(),
                    "loss_starts": rj["loss_starts"],
                    "n_usable_channels": rj["n_usable_channels"],
                    "runtime_s": rj["runtime_s"], "t_excl_s": te,
                    "data": datas[j].tolist(),
                    "dpred": rj["dpred_best"].tolist(),
                    "noise_dt": nd.tolist(),
                    "true_model": (true_models[j].tolist()
                                   if true_models is not None
                                   and true_models[j] is not None else None),
                    "nn_model": (m0_warm[kc].tolist() if m0_warm is not None else None),
                    "sigma_cold": (res_cold[kc]["sigma_best"].tolist()
                                  if res_cold is not None else None),
                    "factor": fac, "factor_focus": fac_f,
                    "nn_factor": fac_nn,
                    "factor_cold": fac_c, "factor_cold_focus": fac_cf,
                    "simpeg_model": (sp_model.tolist() if sp_model is not None
                                     else None),
                    "simpeg_factor": fac_sp,
                    # alle Forward-Kurven fuers Fit-Plot (warm=primary, kalt, NN, SimPEG)
                    "dpred_simpeg": (_sp_dp.tolist()
                                     if cfg.get("do_simpeg", True)
                                     and sp_model is not None else None),
                    "dpred_cold": (res_cold[kc]["dpred_best"].tolist()
                                   if res_cold is not None else None),
                    "dpred_nn": (dpred_nn_c[kc].cpu().numpy().tolist()
                                 if dpred_nn_c is not None else None),
                })
        print(f"  Geometrie fertig ({time.time() - t0:.1f} s kum.)")

    # --- Speichern ---
    out_json = args.out + ".json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "n_stations": len(results),
                   "total_runtime_s": round(time.time() - t0, 1),
                   "stations": results}, f, indent=2, default=str)
    out_npz = args.out + ".npz"
    kw = {}
    if true_models is not None:
        kw["true_models"] = np.array([r["true_model"] for r in results],
                                    dtype=object)
    if any(r.get("nn_model") is not None for r in results):
        kw["nn_models"] = np.array(
            [r["nn_model"] if r.get("nn_model") is not None
             else [float("nan")] * n_layer for r in results])
    if any(r.get("sigma_cold") is not None for r in results):
        kw["models_cold"] = np.array(
            [r["sigma_cold"] if r.get("sigma_cold") is not None
             else [float("nan")] * n_layer for r in results])
    if any(r.get("simpeg_model") is not None for r in results):
        kw["simpeg_models"] = np.array(
            [r["simpeg_model"] if r.get("simpeg_model") is not None
             else [float("nan")] * n_layer for r in results])
    for _k in ("dpred_cold", "dpred_nn", "dpred_simpeg"):
        if any(r.get(_k) is not None for r in results):
            kw[_k + "s"] = np.array([r[_k] if r.get(_k) is not None
                                      else [float("nan")] * len(times)
                                      for r in results])
    np.savez_compressed(
        out_npz,
        models=np.array([r["sigma_best"] for r in results]),
        p16=np.array([r["p16"] for r in results]),
        p84=np.array([r["p84"] for r in results]),
        datas=np.array([r["data"] for r in results]),
        dpred=np.array([r["dpred"] for r in results]),
        radii=np.array([r["radius_m"] for r in results]),
        currents=np.array([r["current_A"] for r in results]),
        names=np.array([r["name"] for r in results]),
        thicknesses=thicknesses, times=times, **kw)
    print(f"\nGespeichert: {out_json} + {out_npz} "
          f"({len(results)} Stationen in {time.time() - t0:.1f} s, "
          f"~{(time.time() - t0) / max(len(results), 1) * 1e3:.1f} ms/Station)")
    if true_models is not None and any(tm is not None for tm in true_models):
        facs = [r["factor"] for r in results if r.get("factor") is not None]
        facs_f = [r["factor_focus"] for r in results
                  if r.get("factor_focus") is not None]
        warm = any(r.get("factor_cold") is not None for r in results)
        print(f"GPU-Inv {'WARM' if warm else ''} vs true_model: Median Faktor gesamt = "
              f"{np.median(facs):.2f} | Fokus "
              f"{cfg['focus_top_m']:.0f}-{cfg['focus_bottom_m']:.0f} m = "
              f"{np.median(facs_f):.2f}  ({len(facs)} Stationen)")
        cold_f = [r["factor_cold"] for r in results if r.get("factor_cold") is not None]
        cold_ff = [r["factor_cold_focus"] for r in results
                   if r.get("factor_cold_focus") is not None]
        if cold_f:
            print(f"GPU-Inv KALT vs true_model: Median Faktor gesamt = "
                  f"{np.median(cold_f):.2f} | Fokus "
                  f"{cfg['focus_top_m']:.0f}-{cfg['focus_bottom_m']:.0f} m = "
                  f"{np.median(cold_ff):.2f}  ({len(cold_f)} Stationen)")
        nnf = [r["nn_factor"] for r in results if r.get("nn_factor") is not None]
        if nnf:
            print(f"NN one-pass (best-of-{cfg.get('nn_bestof_n', 10)}) vs true_model: "
                  f"Median Faktor gesamt = {np.median(nnf):.2f}  ({len(nnf)} Stationen)")
        spf = [r["simpeg_factor"] for r in results if r.get("simpeg_factor") is not None]
        if spf:
            print(f"SimPEG (CPU, alpha_x={cfg['reg_alpha_x']:g}, max_iter="
                  f"{cfg['simpeg_max_iter']}) vs true_model: Median Faktor gesamt = "
                  f"{np.median(spf):.2f}  ({len(spf)} Stationen, gecached)")

    # --- Plots: Profile (p16/p84-Band + best) + Datenfit (bis plot_max_* Stationen) ---
    import matplotlib               # explizit, sonst NameError bei get_backend() unten
    import matplotlib.pyplot as plt
    ftop, fbot = cfg["focus_top_m"], cfg["focus_bottom_m"]
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))

    def _prof(ax, r, log_depth=False):
        z, s = m._model_to_depth_profile(np.array(r["sigma_best"]), thicknesses)
        # p16/p84 sind pro Schicht (n_layer) -> auf das Stufenprofil (2*n_layer) mappen
        _, p16p = m._model_to_depth_profile(np.array(r["p16"]), thicknesses)
        _, p84p = m._model_to_depth_profile(np.array(r["p84"]), thicknesses)
        # z ist negativ (0 oben, Tiefe nach unten); log-Variante braucht positive Tiefe
        y = -z if log_depth else z
        if int(cfg.get("n_starts", 1)) > 1:
            # Unsicherheits-Band nur sinnvoll bei mehreren Starts
            ax.fill_betweenx(y, p16p, p84p, color="tab:red", alpha=0.25,
                            label="p16-p84")
        if r.get("sigma_cold") is not None:
            zc2, sc2 = m._model_to_depth_profile(np.array(r["sigma_cold"]),
                                                thicknesses)
            ax.plot(sc2, -zc2 if log_depth else zc2, "b:", lw=1.5,
                    label="GPU-Inv KALT")
        lbl = "GPU-Inv warm" if r.get("sigma_cold") is not None \
            else "GPU-Inv (best of starts)"
        ax.plot(s, y, "r-", lw=1.8, label=lbl)
        if r.get("nn_model") is not None:
            zn, sn = m._model_to_depth_profile(np.array(r["nn_model"]),
                                               thicknesses)
            ax.plot(sn, -zn if log_depth else zn, "g--", lw=1.4,
                    label="NN one-pass (best-of-N)")
        if r.get("simpeg_model") is not None:
            zs, ss = m._model_to_depth_profile(np.array(r["simpeg_model"]),
                                               thicknesses)
            ax.plot(ss, -zs if log_depth else zs, "m-.", lw=1.2,
                    label="SimPEG (CPU, gecached)")
        if r.get("true_model") is not None:
            zt, st = m._model_to_depth_profile(np.array(r["true_model"]),
                                               thicknesses)
            ax.plot(st, -zt if log_depth else zt, "k-", lw=1.2,
                    label="wahres Modell")
        zbot = -(zb[-1] + 50.0)             # unterste Kante (negativ), immer definieren
        if log_depth:
            ax.set_yscale("log")
            ax.set_ylim(-zbot * 1.03, 0.5)     # 0.5 m oben -> ~313 m unten (invertiert)
            if fbot < 1e8:
                ax.axhspan(0.5, ftop, color="grey", alpha=0.15)
                ax.axhspan(fbot, -zbot, color="grey", alpha=0.15)
        else:
            if fbot < 1e8:
                ax.axhspan(-ftop, 0.0, color="grey", alpha=0.15)
                ax.axhspan(-fbot, zbot, color="grey", alpha=0.15)
            ax.set_ylim(zbot * 1.03, 5.0)
        ax.set_xscale("log")
        # gleiche sigma-Achse in ALLEN Panels (Vergleichbarkeit): volle Range
        ax.set_xlim(float(cfg["sigma_range"][0]), float(cfg["sigma_range"][1]))
        ax.set_xlabel("sigma (S/m)")
        ax.set_ylabel("Tiefe (m)" + (" [log]" if log_depth else ""))
        ax.set_title(f"{r['name']} (R={r['radius_m']:g} m, I={r['current_A']:g} A, "
                     f"{r['n_usable_channels']}/{cfg['n_times']} Kan.)", fontsize=8)
        ax.grid(True, alpha=0.3)

    n_show = min(int(cfg.get("plot_max_profile", 20)), len(results))
    ncols = 4 if n_show <= 12 else 5
    nrows = int(np.ceil(n_show / ncols))
    # Varianten: linear + optional log-Tiefe (wie im FFNN: _models + _models_logdepth)
    variants = [(False, "")]
    if cfg.get("profile_log_depth", True):
        variants.append((True, "_logdepth"))
    for log_depth, suffix in variants:
        pw, ph = (4.0, 3.2) if n_show <= 12 else (3.2, 2.6)   # Panel-Groesse adaptiv
        fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, ph * nrows),
                                 squeeze=False)
        for k in range(nrows * ncols):
            ax = axes[k // ncols][k % ncols]
            if k < n_show:
                _prof(ax, results[k], log_depth=log_depth)
            else:
                ax.axis("off")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower right")
        fig.suptitle(f"GPU-Inversion (rein SimPEG-FF, L{cfg['reg_type']}, "
                     f"alpha_x={cfg['reg_alpha_x']:g}) - {len(results)} Stationen, "
                     f"{cfg['n_starts']} Starts, {cfg['n_iter']} Iterationen"
                     + (" [Tiefe log]" if log_depth else ""))
        fig.tight_layout()
        fig.savefig(args.out + f"_profile{suffix}.png", dpi=200)
        fig.savefig(args.out + f"_profile{suffix}.pdf")

    # Datenfit: beobachtetes dB/dt vs FF(invertiertes Modell), bis plot_max_fit Stationen
    n_fit = min(int(cfg.get("plot_max_fit", 20)), len(results))
    ncols = 3 if n_fit <= 9 else 4
    nrows = int(np.ceil(n_fit / ncols))
    pw, ph = (4.5, 3.2) if n_fit <= 9 else (3.6, 2.6)     # Panel-Groesse adaptiv
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, ph * nrows),
                             squeeze=False)
    for k in range(nrows * ncols):
        ax = axes[k // ncols][k % ncols]
        if k < n_fit:
            r = results[k]
            d = np.array(r["data"])
            dp = np.array(r["dpred"])
            nd = np.array(r["noise_dt"])
            te = r["t_excl_s"]
            use = (times >= te) & (np.abs(d) >= cfg["noise_floor_k"] * nd)
            # alle verfuegbaren Forward-Kurven: warm (primaer/rot), kalt, NN, SimPEG
            curves = [("FF GPU-Inv warm" if r.get("dpred_cold") is not None
                       else "FF(GPU-Inv)", dp, "r-", 1.6)]
            if r.get("dpred_cold") is not None:
                curves.append(("FF GPU-Inv KALT", np.array(r["dpred_cold"]),
                               "b:", 1.2))
            if r.get("dpred_nn") is not None:
                curves.append(("FF NN best-of-N", np.array(r["dpred_nn"]),
                               "g--", 1.2))
            if r.get("dpred_simpeg") is not None:
                curves.append(("FF SimPEG (CPU)", np.array(r["dpred_simpeg"]),
                               "m-.", 1.2))
            if cfg.get("fit_only_usable", False):
                # nur nutzbare Kanaele zeichnen
                ax.plot(times[use], np.abs(d)[use], "o", ms=3, color="gray",
                        label="beobachtet (nutzbar)")
                for lab, dd, ls, lw in curves:
                    ax.plot(times[use], np.abs(dd)[use], ls, lw=lw, label=lab)
            else:
                # ungenutzte Kanaele abgesetzt als hellgraue x, nutzbare als Punkte
                ax.plot(times[~use], np.abs(d)[~use], "x", ms=3, color="0.75",
                        label="nicht nutzbar (t_excl/noise)")
                ax.plot(times[use], np.abs(d)[use], "o", ms=3, color="gray",
                        label="beobachtet (nutzbar)")
                for lab, dd, ls, lw in curves:
                    ax.plot(times[use], np.abs(dd)[use], ls, lw=lw, label=lab)
            ax.plot(times, 3 * nd, "k--", lw=1, label="3*noise_dt")
            ax.axvspan(times[0], te, color="gray", alpha=0.15)   # Totzeit-Bereich
            ax.axvline(te, color="k", lw=0.8, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("t (s)"); ax.set_ylabel("|dB/dt| (T/s)")
            ax.set_title(f"{r['name']} ({int(use.sum())}/{len(times)} Kan.)",
                         fontsize=8)
            ax.grid(True, alpha=0.3)
        else:
            ax.axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right")
    fig.suptitle("Datenfit: beobachtet vs FF(GPU-Inversion)")
    fig.tight_layout()
    fig.savefig(args.out + "_fit.png", dpi=200)
    fig.savefig(args.out + "_fit.pdf")

    # --- Untergrund-Sektion: 2D-Schnitt log10(sigma) ueber Station x Tiefe ---
    # (max. 200 Spalten; bei true_model zusaetzlich Panel 'wahres Modell' + Fehler)
    n_sec = min(len(results), 200)
    idx_sec = (np.linspace(0, len(results) - 1, n_sec).astype(int)
               if len(results) > n_sec else np.arange(len(results)))
    zedges = -np.concatenate((zb, [zb[-1] + 50.0]))     # n_layer+1 Kanten, 0 oben, negativ unten
    sig_inv = np.log10(np.clip(np.array([r["sigma_best"] for r in results])[idx_sec],
                               *cfg["sigma_range"]))
    lo = float(np.log10(cfg["sigma_range"][0]))
    hi = float(np.log10(cfg["sigma_range"][1]))
    clab = "log10 sigma (S/m)"
    has_true = true_models is not None and any(tm is not None for tm in true_models)
    has_cold = any(r.get("sigma_cold") is not None for r in results)
    has_nn = any(r.get("nn_model") is not None for r in results)
    panels = []
    if has_cold:
        cold_arr = np.array([np.asarray(r["sigma_cold"], dtype=np.float64)
                            if r.get("sigma_cold") is not None
                            else np.full(n_layer, np.nan)
                            for r in results])[idx_sec]
        panels.append(("GPU-Inv KALT",
                       np.log10(np.clip(cold_arr, *cfg["sigma_range"])),
                       "viridis", lo, hi, clab))
    panels.append(("GPU-Inv warm" if has_cold else "GPU-Inversion (best)",
                   sig_inv, "viridis", lo, hi, clab))
    if has_nn:
        nn_arr = np.array([np.asarray(r["nn_model"], dtype=np.float64)
                           if r.get("nn_model") is not None
                           else np.full(n_layer, np.nan) for r in results])[idx_sec]
        panels.append(("NN one-pass (best-of-N)",
                       np.log10(np.clip(nn_arr, *cfg["sigma_range"])),
                       "viridis", lo, hi, clab))
    if any(r.get("simpeg_model") is not None for r in results):
        sp_arr = np.array([np.asarray(r["simpeg_model"], dtype=np.float64)
                           if r.get("simpeg_model") is not None
                           else np.full(n_layer, np.nan)
                           for r in results])[idx_sec]
        panels.append(("SimPEG (CPU)",
                       np.log10(np.clip(sp_arr, *cfg["sigma_range"])),
                       "viridis", lo, hi, clab))
    if has_true:
        tm_arr = np.array([np.asarray(tm, dtype=np.float64) if tm is not None
                           else np.full(n_layer, np.nan) for tm in true_models])[idx_sec]
        sig_true = np.log10(np.clip(tm_arr, *cfg["sigma_range"]))
        panels.append(("wahres Modell", sig_true, "viridis", lo, hi, clab))
        panels.append(("|Fehler| warm vs wahr" if has_cold else "|Fehler|",
                       np.abs(sig_inv - sig_true), "magma", 0.0, 2.0,
                       "|Delta log10 sigma| (dex)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5.0),
                             squeeze=False)
    for ax, (title, S, cmap, lo, hi, clab) in zip(axes[0], panels):
        pc = ax.pcolormesh(np.arange(n_sec + 1) - 0.5, zedges, S.T, cmap=cmap,
                           vmin=lo, vmax=hi, shading="flat")
        ax.set_ylim(zedges[-1] * 1.03, 5.0)          # 0 m oben, Tiefe nach unten
        ax.set_ylabel("Tiefe (m)")
        ax.set_xlabel("Station")
        ax.set_xticks(np.arange(n_sec))
        ax.set_xticklabels([results[i]["name"] for i in idx_sec],
                           rotation=90, fontsize=5)
        if fbot < 1e8:
            ax.axhline(-ftop, color="w", lw=0.8, ls="--")
            ax.axhline(-fbot, color="w", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9)
        fig.colorbar(pc, ax=ax, label=clab)
    fig.suptitle(f"Untergrund-Sektion: {len(results)} Stationen ({n_sec} gezeigt), "
                 f"weisse Linien = Fokus {ftop:.0f}-{fbot:.0f} m")
    fig.tight_layout()
    fig.savefig(args.out + "_section.png", dpi=200)
    fig.savefig(args.out + "_section.pdf")
    print(f"Plots: {args.out}_profile[_logdepth]/_fit/_section .png/.pdf")

    if "inline" in matplotlib.get_backend().lower() or "ipykernel" in matplotlib.get_backend().lower() \
            or sys.flags.interactive:
        plt.show()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
