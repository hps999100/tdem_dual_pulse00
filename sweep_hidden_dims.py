# -*- coding: utf-8 -*-
"""Sweep ueber die MLP-Architektur (inv_hidden_dims) des Inversions-NN.

Eigenstaendige Datei: trainiert der Reihe nach mehrere hidden_dims-Kandidaten
auf EINEM Datensatz (feste 2000 SimPEG-Proben, fester seed/split -> fairer
Vergleich). Das Inversions-NN ist das einzige Netz: dB/dt -> Untergrund.

Getestet wird auf dem Hold-out-TESTSET (20 %, wurde nie trainiert):
  - Test-RMSE log10(sigma) direkt aus dem Netz (die zentrale Kennzahl)
  - Val-RMSE + best epoch (Overfit-Kontrolle)
  - angewendete Inversion: Median-Faktor vs. wahrem Modell auf
    n_inv_holdout Hold-out-Proben (echte SimPEG-Kurven, eigene Geometrie
    + Totzeit je Probe via invert_direct)
  - Standardfaelle mit klaren Gewichten (eval_weights): Hold-out-Hintergrund
    + Halbraum 0.01 S/m + 2-Schicht 0.01/0.1 ab 20 m (je SimPEG-Forward,
    dann invert_direct); Score = gewichtetes geom. Mittel der Median-Faktoren
  plus Parameterzahl und Trainingszeit je Kandidat

Empfehlung: kleinste Architektur innerhalb von `tolerance` (default 5 %)
des besten Test-RMSE (Pareto accuracy-vs-size).

Aufruf:  python sweep_hidden_dims.py
"""
import json
import os
import time
import sys

import numpy as np
import torch

# main_clean_00 muss aus DEM Repo kommen, nicht aus einem anderen Ordner
# (sonst laedt Python evtl. eine alte Kopie). Entweder:
#   1) REPO_DIR auf den absoluten Pfad des geklonten Repos setzen, falls das
#      Skript woanders liegt, ODER
#   2) das Skript direkt im Repo-Ordner liegen lassen/ausfuehren.
REPO_DIR = None  # z. B. r"C:\Users\tonih\github\tdem_dual_pulse00"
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

# WICHTIG: Python importiert main_clean_00 aus dem Skript-Ordner. Wenn dort
# eine alte Kopie liegt, fehlen Funktionen -> klarer Fehler statt Raetsel.
print(f"main_clean_00 geladen von: {m.__file__}")
import inspect
for _fn in ("train_inversion_mlp", "invert_direct", "invert_direct_mc_dropout",
            "apply_deterministic", "generate_training_data_1d",
            "turnoff_exclusion_time"):
    if not hasattr(m, _fn):
        raise SystemExit(
            f"main_clean_00 ist veraltet ({m.__file__} hat kein '{_fn}'). "
            f"Bitte beide Dateien aktuell aus dem Repo nehmen (git pull) und "
            f"aus dem Repo-Ordner starten: python sweep_hidden_dims.py")
_NEED_KW = {"train_inversion_mlp": ("train_noise", "n_stacks_train",
                                    "noise_floor_k", "loss_type"),
            "generate_training_data_1d": ("frac_realistic", "frac_anomaly",
                                           "frac_jumpy"),
            "invert_direct_mc_dropout": ("n_mc", "seed")}
for _fn, _kws in _NEED_KW.items():
    _miss = [k for k in _kws
             if k not in inspect.signature(getattr(m, _fn)).parameters]
    if _miss:
        raise SystemExit(
            f"main_clean_00 ist veraltet ({m.__file__}): '{_fn}' fehlt "
            f"Parameter {_miss}. Bitte 'git pull' und aus dem Repo-Ordner "
            f"starten.")

SWEEP = {
    "n_samples": 10000,                    # Proben nur fuer den Sweep
    "seed": 42,
    "split": (0.6, 0.2, 0.2),
    "epochs": 250,
    "batch_size": 1024,                    # grossere Batches = schnellere GPU-Auslastung
    "lr": 1e-3,
    "loss_type": "rms",               # RMS-Loss sqrt(MSE) statt MSE (Kirkby & Miller 2026)
    "n_inv_holdout": 10,                   # Hold-out-Testproben fuers angewendete Inversion
    "eval_weights": {"holdout": 0.6, "halfspace": 0.2, "twolayer": 0.2},  # Gewichte des Eval-Scores
    "tolerance": 0.05,                     # 5 % ueber bestem Test-RMSE
    "deterministic": True,                 # bit-genau reproduzierbar (wie DEV/FULL/gpu_inv)
    "n_mc": 1,                             # Eval-Inversion: >1 = MC-Dropout (invert_direct_mc_dropout,
                                           #   Median ueber n_mc Kandidaten); 1 = bisheriges invert_direct
    # Rauschen wie in DEV/FULL_CONFIG (damit der Sweep die Produktions-Einstellung abbildet):
    "train_noise": True,                   # Noise-Augmentation im Training
    "n_stacks_train": (256.0, 4096.0),    # n_stacks je Trainingsprobe (log-uniform)
    "noise_floor_k": 3.0,                  # Floor-Cut k*noise_dt (Training + Inferenz)
    "frac_realistic_train": 0.60, "frac_anomaly_train": 0.05,
    "frac_jumpy_train": 0.10,             # harte Spruenge/blockig im Sweep-Datensatz
    # Kandidaten: breit-flach vs. tief-schmal (siehe Diskussion)
    "hidden_dims_list": [
        [256, 256],
        [128, 256, 128],
        [512, 512, 256],                   # bisherige Architektur
        [512, 512],
        [512, 512, 512],
        [256, 256, 256],
        [128, 128, 128, 128],
        [128, 128, 128, 128, 128, 128],
        # neu zum Ausloten: breiter (mehr Neuronen) und tiefer (mehr Schichten)
        [1024, 1024],
        [1024, 1024, 1024],
        [512, 512, 512, 512],
        [256, 256, 256, 256],
        [128, 128, 128, 128, 128, 128, 128, 128],
    ],
    "out_dir": os.path.join("tdem_results", "sweep_hidden_dims"),
}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    cfg = dict(m.DEV_CONFIG)
    m.apply_deterministic(cfg)     # vor der ersten CUDA-Matmul (DEV: deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Geraet: {device}")
    os.makedirs(SWEEP["out_dir"], exist_ok=True)

    times = np.logspace(-5, np.log10(cfg["t_max_s"]), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])
    n_layer = len(thicknesses) + 1

    # --- Datensatz EINMAL generieren (SimPEG, fixer seed) und cachen ---
    data_file = os.path.join(
        SWEEP["out_dir"],
        f"sweep_data_n{SWEEP['n_samples']}_s{SWEEP['seed']}"
        f"_sig{cfg['sigma_range'][0]:g}-{cfg['sigma_range'][1]:g}.npz")
    data_ok = False
    if os.path.exists(data_file):
        d = np.load(data_file)
        meta_old = (json.loads(str(d["meta_json"])) if "meta_json" in d.files
                    else None)
        meta_now = {"n_samples": SWEEP["n_samples"], "seed": SWEEP["seed"],
                    "sigma_range": [float(cfg["sigma_range"][0]),
                                    float(cfg["sigma_range"][1])],
                    "n_layer": n_layer, "n_times": len(times),
                    "t_max_s": float(times[-1]),
                    "frac_realistic": SWEEP.get("frac_realistic_train", 0.60),
                    "frac_anomaly": SWEEP.get("frac_anomaly_train", 0.05),
                    "frac_jumpy": SWEEP.get("frac_jumpy_train", 0.10)}
        if meta_old is None or all(meta_old.get(k) == v
                                   for k, v in meta_now.items()):
            models, responses = d["models"], d["responses"]
            radii = d["radii"] if "radii" in d else None
            currents = d["currents"] if "currents" in d else None
            print(f"Datensatz geladen (Header OK): {data_file} "
                  f"({len(models)} Proben)")
            data_ok = True
        else:
            print(f"Sweep-Datensatz {data_file}: Header-Mismatch -> neu generiert")
    if not data_ok:
        models, responses, radii, currents = m.generate_training_data_1d(
            n_samples=SWEEP["n_samples"], times=times,
            src_location=src_location, rx_location=rx_location,
            thicknesses=thicknesses, sigma_range=cfg["sigma_range"],
            radius=cfg["radius"], current=cfg["current"],
            n_workers=cfg["n_workers"], seed=SWEEP["seed"],
            output_file=data_file,
            frac_realistic=SWEEP.get("frac_realistic_train", 0.60),
            frac_anomaly=SWEEP.get("frac_anomaly_train", 0.05),
            frac_jumpy=SWEEP.get("frac_jumpy_train", 0.10),
        )

    # Hold-out-Testindizes exakt wie in train_inversion_mlp (gleicher
    # seed/split) -> faires Eval auf nie gesehenen Proben
    f_learn, f_val, _ = SWEEP["split"]
    perm = np.random.default_rng(SWEEP["seed"]).permutation(len(models))
    n_learn, n_val = int(f_learn * len(models)), int(f_val * len(models))
    idx_inv = perm[n_learn + n_val:][:SWEEP["n_inv_holdout"]]
    print(f"Eval auf {len(idx_inv)} Hold-out-Testproben "
          f"(20 %-Split, seed={SWEEP['seed']})")

    # --- Standard-Testmodelle: EINMAL SimPEG-Forward (gleiche Geometrie
    # wie Phase-3-Benchmark; radius_test innen im Trainingsbereich geklemmt) ---
    radius_test = cfg.get("radius_test", 20.0)
    current_test = cfg.get("current_test", 5.0)
    if isinstance(cfg.get("radius"), (tuple, list)):
        radius_test = min(radius_test, 0.8 * cfg["radius"][1])
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))
    two_layer = np.full(n_layer, 0.01)
    two_layer[int(np.searchsorted(zb, 20.0)):] = 0.1
    std_models = {
        "halfspace": np.full(n_layer, 0.01),   # Halbraum 0.01 S/m
        "twolayer": two_layer,                 # 2-Schicht 0.01/0.1 ab 20 m
    }
    std_data = {
        name: m.run_1d_tdem_forward(thicknesses, mod, times, src_location,
                                    rx_location, radius=radius_test,
                                    current=current_test)
        for name, mod in std_models.items()
    }
    t_excl_test = m.turnoff_exclusion_time(radius_test, current_test)["t_excl"]

    rows = []
    loss_curves = []  # (train_losses, val_losses) je Kandidat fuer den Loss-Plot
    models_by_tag = {}   # tag -> (model, norm_stats) fuers ckpt-Export
    n_mc = int(SWEEP.get("n_mc", 1))

    def _invert(model, norm, data, radius, current, te):
        # n_mc>1: MC-Dropout (Median ueber n_mc Kandidaten); sonst ein Durchlauf
        if n_mc > 1:
            med, _p16, _p84 = m.invert_direct_mc_dropout(
                model, norm, data, times, radius=radius, current=current,
                device=device, dead_time=te,
                noise_floor_k=SWEEP["noise_floor_k"], n_mc=n_mc,
                seed=SWEEP["seed"])
            return med
        return m.invert_direct(
            model, norm, data, times, radius=radius, current=current,
            device=device, dead_time=te,
            noise_floor_k=SWEEP["noise_floor_k"])

    for hd in SWEEP["hidden_dims_list"]:
        tag = "x".join(str(h) for h in hd)
        print(f"\n=== inv_hidden_dims={hd} ===")
        t0 = time.time()
        model, losses, norm_stats, metrics = m.train_inversion_mlp(
            responses=responses, models=models, times=times,
            n_model_params=n_layer, n_time_channels=len(times),
            epochs=SWEEP["epochs"], batch_size=SWEEP["batch_size"],
            lr=SWEEP["lr"], device=device, hidden_dims=hd,
            radii=radii, currents=currents,
            seed=SWEEP["seed"], split=SWEEP["split"],
            train_noise=SWEEP["train_noise"],
            n_stacks_train=SWEEP["n_stacks_train"],
            noise_floor_k=SWEEP["noise_floor_k"],
            loss_type=SWEEP.get("loss_type", "mse"),
            checkpoint_file=os.path.join(SWEEP["out_dir"],
                                         f"ckpt_{tag}.pth"),
        )
        t_train = time.time() - t0
        loss_curves.append((losses, metrics["val_losses"]))
        # Kandidaten-Modell + Norm-Statistik speichern (nn_ckpt-tauglich)
        torch.save(model.state_dict(),
                   os.path.join(SWEEP["out_dir"], f"inv_final_{tag}.pth"))
        torch.save(norm_stats,
                   os.path.join(SWEEP["out_dir"], f"inv_norm_stats_{tag}.pth"))
        models_by_tag[tag] = (model, norm_stats)

        # Standardfaelle (angewendete Inversion auf SimPEG-Forward-Kurven)
        std_fac = {}
        for name, mod in std_models.items():
            r = _invert(model, norm_stats, std_data[name], radius_test,
                        current_test, t_excl_test)
            std_fac[name] = float(10 ** np.median(
                np.abs(np.log10(r) - np.log10(mod))))

        # angewendete Inversion auf dem Hold-out-Testset (echte SimPEG-Kurven,
        # eigene Geometrie + Totzeit je Probe)
        t0 = time.time()
        inv_factors = []
        for j in idx_inv:
            rj, cj = float(radii[j]), float(currents[j])
            te = m.turnoff_exclusion_time(rj, cj)["t_excl"]
            res_j = _invert(model, norm_stats, responses[j], rj, cj, te)
            inv_factors.append(float(10 ** np.median(
                np.abs(np.log10(res_j) - np.log10(models[j])))))
        t_inv_ho = (time.time() - t0) / len(idx_inv)
        inv_med_holdout = float(np.median(inv_factors))

        # gewichteter Eval-Score (geom. Mittel der Median-Faktoren, log-Raum)
        w = SWEEP["eval_weights"]
        eval_score = float(10 ** (
            w["holdout"] * np.log10(inv_med_holdout)
            + sum(w[k] * np.log10(std_fac[k]) for k in std_models)))

        row = {
            "hidden_dims": hd,
            "params": count_params(model),
            "best_epoch": metrics["best_epoch"] + 1,
            "train_rmse_log10_sigma": metrics["train_rmse_log10_sigma"],
            "val_rmse_log10_sigma": metrics["val_rmse_log10_sigma"],
            "test_rmse_log10_sigma": metrics["test_rmse_log10_sigma"],
            "train_s": round(t_train, 1),
            "inv_holdout_s": round(t_inv_ho, 3),
            "inv_median_factor_holdout": inv_med_holdout,
            "inv_median_factor_halfspace": std_fac["halfspace"],
            "inv_median_factor_twolayer": std_fac["twolayer"],
            "eval_score": eval_score,
            "n_mc": n_mc,
        }
        rows.append(row)
        print(f"  params={row['params']}  test_rmse_log10_sigma="
              f"{row['test_rmse_log10_sigma']:.4f}  val="
              f"{row['val_rmse_log10_sigma']:.4f}  train={t_train:.0f}s")
        print(f"  inversion: holdout={inv_med_holdout:.2f} "
              f"halfspace={std_fac['halfspace']:.2f} "
              f"twolayer={std_fac['twolayer']:.2f} "
              f"-> score={eval_score:.2f} ({t_inv_ho:.3f}s/Probe)")

    # --- Auswertung: JSON + Plot + Empfehlung ---
    out_json = os.path.join(SWEEP["out_dir"], "sweep_results.json")
    with open(out_json, "w") as f:
        json.dump({"sweep": SWEEP, "rows": rows}, f, indent=2, default=str)

    import matplotlib.pyplot as plt
    params = [r["params"] for r in rows]
    test_rmse = [r["test_rmse_log10_sigma"] for r in rows]
    inv_fac = [r["eval_score"] for r in rows]
    labels = ["x".join(map(str, r["hidden_dims"])) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    ax.scatter(params, test_rmse, s=80, c="tab:blue")
    for p, e, lab in zip(params, test_rmse, labels):
        ax.annotate(lab, (p, e), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Parameterzahl (log)")
    ax.set_ylabel("Test-RMSE log10(sigma)")
    ax.set_title(f"Inversions-NN (Hold-out 20 %, {SWEEP['n_samples']} Proben)")
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    ax.scatter(params, inv_fac, s=80, c="tab:red")
    for p, e, lab in zip(params, inv_fac, labels):
        ax.annotate(lab, (p, e), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Parameterzahl (log)")
    ax.set_ylabel("Median-Faktor vs. wahrem Modell (1 = perfekt)")
    ax.set_title("angewendete Inversion (gewichteter Eval-Score, 1 = perfekt)")
    ax.grid(True, alpha=0.3)
    ax = axes[2]
    for r, (tr, va) in zip(rows, loss_curves):
        lab = "x".join(map(str, r["hidden_dims"]))
        ax.plot(tr, label=lab)
        ax.plot(va, "--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Epoche")
    ax.set_ylabel(f"Loss ({SWEEP.get('loss_type', 'mse')}, log)")
    ax.set_title("Train-/Val-Loss je Kandidat\n(durchgezogen=train, gestrichelt=val)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.suptitle("inv_hidden_dims-Sweep (fester seed/split)")
    fig.tight_layout()
    fig.savefig(os.path.join(SWEEP["out_dir"], "sweep_hidden_dims.png"),
                dpi=200)
    print(f"\nErgebnisse: {out_json} + sweep_hidden_dims.png")

    best = min(test_rmse)
    best_inv = min(r["eval_score"] for r in rows)
    tol = SWEEP["tolerance"]
    cands = [r for r in rows if r["test_rmse_log10_sigma"] <= best * (1 + tol)]
    rec = min(cands, key=lambda r: r["params"])
    print(f"\nBestes Test-RMSE log10(sigma): {best:.4f} | bester "
          f"Eval-Score (gewichtet): {best_inv:.2f}")
    print(f"Empfehlung (kleinste Architektur innerhalb {tol:.0%} des besten "
          f"Test-RMSE): inv_hidden_dims={rec['hidden_dims']} "
          f"(params={rec['params']}, test_rmse="
          f"{rec['test_rmse_log10_sigma']:.4f}, "
          f"eval_score={rec['eval_score']:.2f}, "
          f"inv_holdout_faktor={rec['inv_median_factor_holdout']:.2f})")
    # empfohlenes Modell als nn_ckpt-tauglich exportieren
    # (main_gpu_inv_00: nn_ckpt=<out_dir> -> inversion_mlp_final.pth + inv_norm_stats.pth)
    rec_tag = "x".join(map(str, rec["hidden_dims"]))
    rec_model, rec_norm = models_by_tag[rec_tag]
    torch.save(rec_model.state_dict(),
               os.path.join(SWEEP["out_dir"], "inversion_mlp_final.pth"))
    torch.save(rec_norm, os.path.join(SWEEP["out_dir"], "inv_norm_stats.pth"))
    print(f"Empfohlenes NN gespeichert: {SWEEP['out_dir']}/inversion_mlp_final.pth "
          f"+ inv_norm_stats.pth  (gpu_inv: nn_ckpt=r\"{SWEEP['out_dir']}\")")
    return rows, rec


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
