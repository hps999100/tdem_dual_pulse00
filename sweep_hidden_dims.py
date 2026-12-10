# -*- coding: utf-8 -*-
"""Sweep ueber die MLP-Architektur (hidden_dims) des Forward-Surrogates.

Eigenstaendige Datei (nicht Teil von main_clean_00.py): importiert die
Pipeline und trainiert der Reihe nach mehrere hidden_dims-Kandidaten auf
EINEM Datensatz (feste 2000 Proben, fester seed/split -> fairer Vergleich).

Getestet wird auf dem Hold-out-TESTSET (20 %, wurde nie trainiert):
  - Test-RMSE log10|dB/dt| (Forward-Genauigkeit, die zentrale Kennzahl)
  - Val-RMSE + best epoch (Overfit-Kontrolle)
  - schlechtester Zeitkanal (test_rmse_per_channel)
  - Parameterzahl, Trainingszeit, Inversionszeit
  - Inversions-Check auf dem tiefen Floez: Median-Faktor + Peak-Schicht

Empfehlung: kleinste Architektur innerhalb von `tolerance` (default 5 %)
des besten Test-RMSE (Pareto accuracy-vs-size).

Aufruf:  python sweep_hidden_dims.py
"""
import json
import os
import time

import numpy as np
import torch
import sys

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

import main_clean_00 as m

# WICHTIG: Python importiert main_clean_00 aus dem Skript-Ordner. Wenn dort
# eine alte Kopie liegt, fehlen Funktionen -> klarer Fehler statt Raetsel.
print(f"main_clean_00 geladen von: {m.__file__}")
for _fn in ("make_deep_floez_model", "train_surrogate_mlp",
            "SurrogateInversion", "generate_training_data_1d"):
    if not hasattr(m, _fn):
        raise SystemExit(
            f"main_clean_00 ist veraltet ({m.__file__} hat kein '{_fn}'). "
            f"Bitte beide Dateien aktuell aus dem Repo nehmen (git pull) und "
            f"aus dem Repo-Ordner starten: python sweep_hidden_dims.py")

SWEEP = {
    "n_samples": 2000,                     # Proben nur fuer den Sweep
    "seed": 42,
    "split": (0.6, 0.2, 0.2),
    "epochs": 250,
    "batch_size": 128,
    "lr": 1e-3,
    "inv_iterations": 200,                 # Inversions-Check pro Architektur
    "tolerance": 0.05,                     # 5 % ueber bestem Test-RMSE
    # Kandidaten: breit-flach vs. tief-schmal (siehe Diskussion)
    "hidden_dims_list": [
        [256, 256],
        [128, 256, 128],
        [256, 512, 512, 256],              # bisherige Architektur
        [512, 512],
        [512, 512, 512],
        [256, 256, 256],
        [128, 128, 128, 128],
        [128, 128, 128, 128, 128, 128],
    ],
    "out_dir": os.path.join("tdem_results", "sweep_hidden_dims"),
}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Geraet: {device}")
    os.makedirs(SWEEP["out_dir"], exist_ok=True)
    cfg = dict(m.DEV_CONFIG)

    times = np.logspace(-5, np.log10(0.02), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])
    n_layer = len(thicknesses) + 1

    # --- Datensatz EINMAL generieren (fixer seed) und cachen ---
    data_file = os.path.join(SWEEP["out_dir"], "sweep_data.npz")
    if os.path.exists(data_file):
        d = np.load(data_file)
        models, responses = d["models"], d["responses"]
        radii = d["radii"] if "radii" in d else None
        currents = d["currents"] if "currents" in d else None
        print(f"Datensatz geladen: {data_file} ({len(models)} Proben)")
    else:
        models, responses, radii, currents = m.generate_training_data_1d(
            n_samples=SWEEP["n_samples"], times=times,
            src_location=src_location, rx_location=rx_location,
            thicknesses=thicknesses, sigma_range=cfg["sigma_range"],
            radius=cfg["radius"], current=cfg["current"],
            n_workers=cfg["n_workers"], seed=SWEEP["seed"],
            output_file=data_file,
        )

    # --- Inversions-Check: tiefes Floez, EINMAL SimPEG-Forward ---
    radius_test = cfg.get("radius_test", 20.0)
    current_test = cfg.get("current_test", 5.0)
    if isinstance(cfg.get("radius"), (tuple, list)):
        radius_test = min(radius_test, 0.8 * cfg["radius"][1])
    floez = m.make_deep_floez_model(
        thicknesses,
        z_top_m=cfg.get("test_floez_z_top", 60.0),
        thickness_m=cfg.get("test_floez_thickness", 1.0),
        sigma_zone=cfg.get("test_floez_sigma", 1.0),
        sigma_background=cfg.get("test_floez_sigma_bg", 0.01),
    )
    floez_data = m.run_1d_tdem_forward(
        thicknesses, floez, times, src_location, rx_location,
        radius=radius_test, current=current_test)

    rows = []
    for hd in SWEEP["hidden_dims_list"]:
        tag = "x".join(str(h) for h in hd)
        print(f"\n=== hidden_dims={hd} ===")
        t0 = time.time()
        model, losses, norm_stats, metrics = m.train_surrogate_mlp(
            models=models, responses=responses, times=times,
            n_model_params=n_layer, n_time_channels=len(times),
            epochs=SWEEP["epochs"], batch_size=SWEEP["batch_size"],
            lr=SWEEP["lr"], device=device, hidden_dims=hd,
            radii=radii, currents=currents,
            seed=SWEEP["seed"], split=SWEEP["split"],
            checkpoint_file=os.path.join(SWEEP["out_dir"],
                                         f"ckpt_{tag}.pth"),
        )
        t_train = time.time() - t0

        # Inversions-Check auf dem tiefen Floez (Surrogate-Inversion)
        inverter = m.SurrogateInversion(
            model, times, device=device, norm_stats=norm_stats,
            radius=radius_test, current=current_test)
        t0 = time.time()
        res = inverter.invert(
            observed_data=floez_data, initial_model=np.full(n_layer, 1e-2),
            n_iterations=SWEEP["inv_iterations"], lr=cfg["inv_lr"],
            regularization_weight=cfg["reg_weight"], verbose=False)
        t_inv = time.time() - t0
        med_factor = float(10 ** np.median(
            np.abs(np.log10(res) - np.log10(floez))))

        row = {
            "hidden_dims": hd,
            "params": count_params(model),
            "best_epoch": metrics["best_epoch"] + 1,
            "train_rmse_log10": metrics["train_rmse_log10"],
            "val_rmse_log10": metrics["val_rmse_log10"],
            "test_rmse_log10": metrics["test_rmse_log10"],
            "worst_channel_rmse": float(max(metrics["test_rmse_per_channel"])),
            "train_s": round(t_train, 1),
            "inv_s": round(t_inv, 2),
            "inv_median_factor_floez": med_factor,
            "inv_peak_layer": int(np.argmax(res)),
            "floez_true_peak_layer": int(np.argmax(floez)),
        }
        rows.append(row)
        print(f"  params={row['params']}  test_rmse={row['test_rmse_log10']:.4f}"
              f"  val={row['val_rmse_log10']:.4f}  worst_ch="
              f"{row['worst_channel_rmse']:.4f}  train={t_train:.0f}s"
              f"  inv={t_inv:.1f}s  floez_faktor={med_factor:.2f}")

    # --- Auswertung: JSON + Plot + Empfehlung ---
    out_json = os.path.join(SWEEP["out_dir"], "sweep_results.json")
    with open(out_json, "w") as f:
        json.dump({"sweep": SWEEP, "rows": rows}, f, indent=2, default=str)

    import matplotlib.pyplot as plt
    params = [r["params"] for r in rows]
    test_rmse = [r["test_rmse_log10"] for r in rows]
    inv_s = [r["inv_s"] for r in rows]
    labels = ["x".join(map(str, r["hidden_dims"])) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(params, test_rmse, c=inv_s, cmap="viridis", s=80)
    for p, e, lab in zip(params, test_rmse, labels):
        ax.annotate(lab, (p, e), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Parameterzahl (log)")
    ax.set_ylabel("Test-RMSE log10|dB/dt| (Hold-out, 20 %)")
    ax.set_title("hidden_dims-Sweep (2000 Proben, fester seed/split)\n"
                 "Farbe = Inversionszeit (s)")
    plt.colorbar(sc, ax=ax, label="Inversionszeit (s)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(SWEEP["out_dir"], "sweep_hidden_dims.png"),
                dpi=200)
    print(f"\nErgebnisse: {out_json} + sweep_hidden_dims.png")

    best = min(test_rmse)
    tol = SWEEP["tolerance"]
    cands = [r for r in rows if r["test_rmse_log10"] <= best * (1 + tol)]
    rec = min(cands, key=lambda r: r["params"])
    print(f"\nBestes Test-RMSE: {best:.4f}")
    print(f"Empfehlung (kleinste Architektur innerhalb {tol:.0%} des Besten): "
          f"hidden_dims={rec['hidden_dims']} "
          f"(params={rec['params']}, test_rmse={rec['test_rmse_log10']:.4f}, "
          f"inv={rec['inv_s']:.1f}s, floez_faktor="
          f"{rec['inv_median_factor_floez']:.2f})")
    return rows, rec


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
