# -*- coding: utf-8 -*-
"""SimPEG-Referenzlauf fuer den Vergleich mit dem Surrogate.

Eigenstaendige Datei: rechnet fuer N Proben (default 5) mit GENAU DEN
GLEICHEN EINGABEN wie das Surrogate (gleiche Modelle/radius/current aus dem
Trainings-JSON-Cache, gleiche Zeiten, Zentralschleife src=rx=[0,0,0.5],
gleiches Schichtraster) einmal SimPEG-Forward UND SimPEG-Inversion.

Ablauf:
  - existiert der JSON-Cache (tdem_results/simpeg_reference_n<N>_s<seed>.json)
    UND enthaelt er wirklich N Proben mit SimPEG-Inversion, wird er geladen
    (kein SimPEG-Lauf noetig; der Cache-Treffer wird explizit geloggt)
  - sonst (oder mit --force): N Modelle (aus dem Trainings-Cache, sonst neu
    generiert mit seed), je Modell SimPEG-Forward + SimPEG-Inversion,
    alles als JSON gespeichert
  - Bild: Forward-Kurven + Inversionsprofile (wahr vs SimPEG-invertiert);
    falls --run-dir auf einen fertigen Surrogate-Lauf zeigt, werden Surrogate-
    Forward/Inversion und InvNet als Vergleich ueberlagert

Aufruf:  python simpeg_reference.py [--n 5] [--seed 42] [--force]
         [--run-dir tdem_results/<lauf-id>] [--max-iter-simpeg 100]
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

import main_clean_00 as m

print(f"main_clean_00 geladen von: {m.__file__}")


def build_inputs(n, seed, cfg):
    """Gleiche Eingaben wie das Surrogate: Modelle/radius/current aus dem
    Trainings-JSON-Cache (erste n Proben), sonst neu generiert mit seed."""
    times = np.logspace(-5, np.log10(0.02), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])

    # Trainings-Cache: DEV- und FULL-CONFIG pruefen (n_samples unterscheidet
    # sich, d.h. der Dateiname haengt davon ab, welcher Lauf zuletzt lief)
    cache = None
    for cfg_try in (cfg, m.FULL_CONFIG):
        cand = os.path.join(
            "tdem_results",
            f"training_data_n{cfg_try['n_samples']}_s{seed}.json")
        if os.path.exists(cand):
            cache = cand
            break
    if cache is not None:
        with open(cache, "r", encoding="utf-8") as f:
            d = json.load(f)
        models = np.array(d["models"][:n])
        radii = np.array(d["radii"][:n])
        currents = np.array(d["currents"][:n])
        print(f"Modelle/Geometrie aus Trainings-Cache: "
              f"{os.path.abspath(cache)}")
    else:
        rng = np.random.default_rng(seed)
        n_layer = len(thicknesses) + 1
        models = np.array([m.generate_random_1d_model(n_layer, cfg["sigma_range"])
                           for _ in range(n)])
        r = cfg["radius"]
        c = cfg["current"]
        radii = 10 ** rng.uniform(np.log10(r[0]), np.log10(r[1]), n) \
            if isinstance(r, (tuple, list)) else np.full(n, float(r))
        currents = 10 ** rng.uniform(np.log10(c[0]), np.log10(c[1]), n) \
            if isinstance(c, (tuple, list)) else np.full(n, float(c))
        print("Trainings-Cache nicht gefunden - Modelle neu generiert (seed)")
    return times, src_location, rx_location, thicknesses, models, radii, currents


def _cache_valid(data, n):
    """Cache nur verwenden, wenn er wirklich n Proben mit berechneter
    SimPEG-Inversion enthaelt (simpeg_inv_model darf nicht null sein)."""
    try:
        samples = data["samples"]
    except (TypeError, KeyError):
        return False
    if len(samples) < n:
        return False
    return all(s.get("simpeg_inv_model") is not None for s in samples[:n])


def run_simpeg(n, seed, max_iter_simpeg=100, force=False):
    cfg = dict(m.DEV_CONFIG)
    times, src, rx, thicknesses, models, radii, currents = build_inputs(n, seed, cfg)
    cache = os.path.join("tdem_results",
                         f"simpeg_reference_n{n}_s{seed}.json")
    cache_abs = os.path.abspath(cache)
    if os.path.exists(cache) and not force:
        data = None
        try:
            with open(cache, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Cache unleserlich ({e}) -> wird neu berechnet")
        if data is not None and _cache_valid(data, n):
            print(f"SimPEG-Referenz aus JSON-Cache geladen (KEIN SimPEG-Lauf): "
                  f"{cache_abs}")
            print(f"  {len(data['samples'])} Proben im Cache, alle mit "
                  f"SimPEG-Inversion - neu rechnen mit: --force")
            return data, times, thicknesses, cfg
        print(f"Cache vorhanden, aber ungueltig/leer: {cache_abs} "
              f"-> SimPEG wird neu gerechnet")
    elif os.path.exists(cache):
        print(f"--force: vorhandener Cache wird ueberschrieben: {cache_abs}")
    else:
        print(f"Kein Cache gefunden ({cache_abs}) -> SimPEG wird neu gerechnet")

    print(f"\n--- SimPEG-Referenz: Forward + Inversion fuer {n} Proben ---")
    samples = []
    for i in range(n):
        r, c = float(radii[i]), float(currents[i])
        dpred = m.run_1d_tdem_forward(thicknesses, models[i], times, src, rx,
                                      radius=r, current=c)
        inv_model, _ = m.invert_simpeg_1d(
            thicknesses, times, dpred, radius=r, current=c,
            noise=False, max_iter=max_iter_simpeg)
        samples.append({
            "i": i, "model": models[i].tolist(), "radius_m": r,
            "current_A": c, "simpeg_dpred": dpred.tolist(),
            "simpeg_inv_model": (inv_model.tolist()
                                 if inv_model is not None else None),
        })
        print(f"  Probe {i+1}/{n}: R={r:.1f} m, I={c:.2f} A "
              f"(SimPEG-Inv: {'ok' if inv_model is not None else 'FEHLER'})")

    data = {
        "meta": {"n": n, "seed": seed, "max_iter_simpeg": max_iter_simpeg,
                 "times": times.tolist(), "src": src.tolist(), "rx": rx.tolist(),
                 "thicknesses": thicknesses.tolist(),
                 "radius_test_clamped": "80% rule see main pipeline",
                 "noise": False},
        "samples": samples,
    }
    os.makedirs("tdem_results", exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"SimPEG-Referenz gespeichert: {cache}")
    return data, times, thicknesses, cfg


def plot(data, times, thicknesses, run_dir=None, device="cuda"):
    import matplotlib.pyplot as plt
    n = data["meta"]["n"]
    samples = data["samples"]
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))

    # optional Surrogate/InvNet aus run_dir laden und fuer Vergleich invertieren
    surr = inv_net = None
    if run_dir and os.path.exists(os.path.join(run_dir, "surrogate_mlp_final.pth")):
        import torch
        cfg = dict(m.DEV_CONFIG)
        norm = torch.load(os.path.join(run_dir, "norm_stats.pth"),
                          map_location=device, weights_only=True)
        surr = m.TDEMSurrogateMLP(len(norm["mu_x"]) - 2, len(times),
                                  hidden_dims=cfg["hidden_dims"], n_cond=2)
        surr.load_state_dict(torch.load(
            os.path.join(run_dir, "surrogate_mlp_final.pth"), map_location=device))
        surr.to(device).eval()
        print(f"Surrogate geladen: {run_dir}")
        inv_path = os.path.join(run_dir, "inversion_mlp_final.pth")
        if os.path.exists(inv_path):
            inv_norm = torch.load(os.path.join(run_dir, "inv_norm_stats.pth"),
                                  map_location=device, weights_only=True)
            inv_net = m.TDEMInversionMLP(len(times), len(samples[0]["model"]),
                                         hidden_dims=cfg.get("inv_hidden_dims",
                                                             [512, 512, 256]),
                                         n_cond=2)
            inv_net.load_state_dict(torch.load(inv_path, map_location=device))
            inv_net.to(device).eval()
            print(f"InvNet geladen: {run_dir}")

    fig, axes = plt.subplots(2, n, figsize=(4.5 * n, 9),
                             gridspec_kw={"height_ratios": [1, 1.4]})
    if n == 1:
        axes = axes.reshape(2, 1)
    for i, s in enumerate(samples):
        true_model = np.array(s["model"])
        r, c = s["radius_m"], s["current_A"]
        # oben: Forward-Kurven
        ax = axes[0, i]
        ax.loglog(np.asarray(times) * 1e3,
                  np.abs(np.asarray(s["simpeg_dpred"])), "k.-",
                  label="SimPEG forward")
        if surr is not None:
            inv = m.SurrogateInversion(surr, times, device=device,
                                       norm_stats=norm, radius=r, current=c)
            ax.loglog(np.asarray(times) * 1e3,
                      np.abs(inv.forward_surrogate(true_model)), "r--",
                      label="Surrogate forward")
        ax.set_title(f"Probe {i}: R={r:.0f} m, I={c:.1f} A", fontsize=9)
        ax.set_xlabel("Zeit (ms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        # unten: Inversionsprofile
        ax = axes[1, i]
        z, sv = m._model_to_depth_profile(true_model, thicknesses)
        ax.plot(sv, z, "k-", lw=2, label="wahr")
        if s["simpeg_inv_model"] is not None:
            z, sv = m._model_to_depth_profile(
                np.array(s["simpeg_inv_model"]), thicknesses)
            ax.plot(sv, z, "b--", label="SimPEG-Inv")
        if surr is not None:
            res = inv.invert(np.asarray(s["simpeg_dpred"]),
                             np.full(len(true_model), 1e-2),
                             n_iterations=cfg["n_iterations"], lr=cfg["inv_lr"],
                             regularization_weight=cfg["reg_weight"],
                             verbose=False)
            z, sv = m._model_to_depth_profile(res, thicknesses)
            ax.plot(sv, z, "r--", label="Surrogate-Inv")
        if inv_net is not None:
            dn = m.invert_direct(inv_net, inv_norm,
                                 np.asarray(s["simpeg_dpred"]), times,
                                 radius=r, current=c, device=device,
                                 dead_time=inv.dead_time)
            z, sv = m._model_to_depth_profile(dn, thicknesses)
            ax.plot(sv, z, ":", color="orange", label="InvNet-direkt")
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_xlabel("sigma (S/m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("|dB/dt| (T/s)")
    axes[1, 0].set_ylabel("Tiefe (m)")
    fig.suptitle(f"SimPEG-Referenz vs Surrogate (n={n}, seed="
                 f"{data['meta']['seed']})")
    fig.tight_layout()
    out = os.path.join("tdem_results",
                       f"simpeg_reference_n{n}_s{data['meta']['seed']}")
    fig.savefig(out + ".png", dpi=200)
    fig.savefig(out + ".pdf")
    print(f"Bild gespeichert: {out}.png/.pdf")


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", default=None,
                    help="fertiger Surrogate-Laufordner fuer Vergleichs-Overlay")
    ap.add_argument("--max-iter-simpeg", type=int, default=100)
    ap.add_argument("--force", action="store_true",
                    help="JSON-Cache ignorieren und SimPEG komplett neu rechnen")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Geraet: {device}")
    data, times, thicknesses, cfg = run_simpeg(args.n, args.seed,
                                               args.max_iter_simpeg,
                                               force=args.force)
    plot(data, times, thicknesses, run_dir=args.run_dir, device=device)


if __name__ == "__main__":
    main()
