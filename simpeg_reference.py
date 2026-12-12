# -*- coding: utf-8 -*-
"""SimPEG-Referenzlauf fuer den Vergleich mit dem Inversions-NN.

Eigenstaendige Datei: rechnet fuer N Proben (default 5) mit GENAU DEN
GLEICHEN EINGABEN wie das Training (gleiche Modelle/radius/current aus dem
Trainings-JSON-Cache, gleiche Zeiten, Zentralschleife src=rx=[0,0,0.5],
gleiches Schichtraster) einmal SimPEG-Forward UND SimPEG-Inversion.

Ablauf:
  - existiert der JSON-Cache (tdem_results/simpeg_reference_n<N>_s<seed>.json)
    UND enthaelt er wirklich N Proben mit SimPEG-Inversion, wird er geladen
    (kein SimPEG-Lauf noetig; der Cache-Treffer wird explizit geloggt)
  - sonst (oder mit --force): N Modelle (aus dem Trainings-Cache, sonst neu
    generiert mit seed), je Modell SimPEG-Forward + SimPEG-Inversion,
    alles als JSON gespeichert
  - Bild: oben SimPEG-Forward-Kurven, unten Inversionsprofile
    (wahr vs SimPEG-Inv vs Inversions-NN aus --run-dir, falls vorhanden)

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


def build_inputs(n, seed, cfg):
    """Gleiche Eingaben wie das Training: Modelle/radius/current aus dem
    Trainings-JSON-Cache (erste n Proben), sonst neu generiert mit seed."""
    times = np.logspace(-5, np.log10(cfg["t_max_s"]), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        cfg["z_multiplier"], cfg["first_layer"], cfg["z_max"])

    # Trainings-Cache: DEV- und FULL-CONFIG pruefen (n_samples unterscheidet
    # sich, d.h. der Dateiname haengt davon ab, welcher Lauf zuletzt lief)
    cache = None
    for cfg_try in (cfg, m.FULL_CONFIG):
        cand = m.training_cache_name(cfg_try["n_samples"], seed,
                                     cfg_try["sigma_range"])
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
            mt = data.get("meta", {})
            cur = {"n": n, "seed": seed,
                   "sigma_range": list(cfg["sigma_range"]),
                   "radius": (list(cfg["radius"]) if isinstance(cfg["radius"], (tuple, list))
                              else float(cfg["radius"])),
                   "current": (list(cfg["current"]) if isinstance(cfg["current"], (tuple, list))
                               else float(cfg["current"])),
                   "n_times": cfg["n_times"]}
            if mt and all(mt.get(k) == v for k, v in cur.items()):
                print(f"SimPEG-Referenz aus JSON-Cache geladen (KEIN SimPEG-Lauf, "
                      f"Header OK): {cache_abs}")
                print(f"  {len(data['samples'])} Proben im Cache, alle mit "
                      f"SimPEG-Inversion - neu rechnen mit: --force")
                return data, times, thicknesses, cfg
            print(f"Cache {cache_abs}: Header passt nicht zu den aktuellen "
                  f"Parametern -> wird neu gerechnet")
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
                 "sigma_range": list(cfg["sigma_range"]),
                 "radius": (list(cfg["radius"]) if isinstance(cfg["radius"], (tuple, list))
                            else float(cfg["radius"])),
                 "current": (list(cfg["current"]) if isinstance(cfg["current"], (tuple, list))
                             else float(cfg["current"])),
                 "n_times": cfg["n_times"],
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

    # optional Inversions-NN aus run_dir laden fuer Vergleich
    inv_net = inv_norm = None
    if run_dir and os.path.exists(os.path.join(run_dir, "inversion_mlp_final.pth")):
        import torch
        cfg = dict(m.DEV_CONFIG)
        inv_norm = torch.load(os.path.join(run_dir, "inv_norm_stats.pth"),
                              map_location=device, weights_only=True)
        inv_net = m.TDEMInversionMLP(len(times), len(samples[0]["model"]),
                                     hidden_dims=cfg.get("inv_hidden_dims",
                                                         [512, 512, 256]),
                                     n_cond=2)
        inv_net.load_state_dict(torch.load(
            os.path.join(run_dir, "inversion_mlp_final.pth"),
            map_location=device))
        inv_net.to(device).eval()
        print(f"Inversions-NN geladen: {run_dir}")

    fig, axes = plt.subplots(2, n, figsize=(4.5 * n, 9),
                             gridspec_kw={"height_ratios": [1, 1.4]})
    if n == 1:
        axes = axes.reshape(2, 1)
    for i, s in enumerate(samples):
        true_model = np.array(s["model"])
        r, c = s["radius_m"], s["current_A"]
        t_excl = m.turnoff_exclusion_time(r, c)["t_excl"]
        # oben: Forward-Kurve (SimPEG)
        ax = axes[0, i]
        ax.loglog(np.asarray(times) * 1e3,
                  np.abs(np.asarray(s["simpeg_dpred"])), "k.-",
                  label="SimPEG forward")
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
        if inv_net is not None:
            dn = m.invert_direct(inv_net, inv_norm,
                                 np.asarray(s["simpeg_dpred"]), times,
                                 radius=r, current=c, device=device,
                                 dead_time=t_excl)
            z, sv = m._model_to_depth_profile(dn, thicknesses)
            ax.plot(sv, z, "r--", label="NN-Inv")
        ax.set_xscale("log")
        # KEIN invert_yaxis: z negativ -> 0 m oben, Tiefe nach unten
        ax.set_xlabel("sigma (S/m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("|dB/dt| (T/s)")
    axes[1, 0].set_ylabel("Tiefe (m)")
    fig.suptitle(f"SimPEG-Referenz vs Inversions-NN (n={n}, "
                 f"seed={data['meta']['seed']})")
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
                    help="fertiger Laufordner mit inversion_mlp_final.pth "
                         "fuer NN-Vergleichs-Overlay")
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
