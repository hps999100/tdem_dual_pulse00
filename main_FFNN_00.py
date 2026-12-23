# -*- coding: utf-8 -*-
"""main_FFNN_00.py - FFNN: exakter SimPEG-1D-Forward als torch-Funktion (GPU,
autograd-faehig) + iterative Inversion als NN-Schleife durch das FF.

Idee (best of both worlds):
  - Forward: KEIN Forward-NN noetig. Der SimPEG-1D-TDEM-Forward ist semi-
    analytisch (geschlossene Schicht-Rekursion rTE + Hankel-DLF + CosSin-
    Zeitfilter). Der modellabhaengige Teil (rTE-Rekursion aus geoana) wird 1:1
    nach torch portiert (komplexe Operationen, autograd-faehig, GPU). Alle
    Konstanten (Hankel-Filter j0/j1, Geometrie C0s/C1s/W, Zeitmatrix As,
    Frequenzen, lambdas) werden einmal pro Geometrie aus einer instanziierten
    SimPEG-Simulation gezogen und als torch-Tensoren auf die GPU gelegt.
  - Inversion: Adam-Schleife durch das torch-FF (log10-sigma als Parameter,
    Projektion auf sigma_bounds), Multi-Start als EIN GPU-Batch (alle Starts
    parallel), gewichteter log-Misfit (SNR^2-Gewichtung aus compute_noise_dt,
    Totzeit- + Rauschdecken-Maske wie im one-pass NN), Tikhonov-Reg.
    Optionaler Warm-Start aus dem one-pass Inversions-NN (invert_direct).
  - Validierung: torch-FF vs SimPEG-dpred auf Zufallsmodellen (assert < 1e-6),
    dann Benchmark: direktes NN vs FFNN(kalt) vs FFNN(warm) vs SimPEG-Ref.

Aufruf:  python main_FFNN_00.py   (aus dem Repo-Ordner; Caches sind CWD-relativ)
         python main_FFNN_00.py --forward-only   (nur torch-FF + Validierung + Speed)

# TODO (offen):
# - UMGESETZT: ff_dtype="complex64" im torch-FF (fp32, rel. Fehler ~1e-6 -
#   weit unter der Rauschdecke; RTX-Laptop fp64 = 1/64 fp32 -> FFNN-Loop viel
#   schneller. Exakt fp64 weiter via ff_dtype="complex128".)
# - FFNN-Ergebnisse cachen (wie simpeg_inv_cache), damit 2. Lauf ohne Rechenzeit
"""
import json
import os
import sys
import time

import numpy as np
import torch

# main_clean_00 muss aus DEM Repo kommen (sonst evtl. alte Kopie aus einem
# anderen Ordner). Entweder REPO_DIR setzen oder Skript im Repo-Ordner starten.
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

print(f"main_clean_00 geladen von: {m.__file__}")
import inspect
# Stale-Check: Funktionen UND die wirklich benutzten Keyword-Parameter pruefen
# (alte Kopie aus einem anderen Ordner -> klare Fehlermeldung statt TypeError)
_NEED = {
    "run_1d_tdem_forward": (),
    "generate_training_data_1d": ("frac_realistic", "frac_anomaly",
                                   "frac_jumpy"),
    "train_inversion_mlp": ("train_noise", "n_stacks_train", "noise_floor_k",
                            "loss_type"),
    "invert_direct": ("n_stacks", "noise_floor_k"),
    "compute_noise_dt": (),
    "turnoff_exclusion_time": (),
    "training_cache_name": (),
    "make_fixed_layer_mesh": (),
    "_build_inv_features": ("return_mask", "noise_floor_k"),
    "simpeg_inv_cached": ("noise_floor_k", "alpha_x"),
    "add_receiver_noise": (),
    "make_deep_floez_model": (),
    "make_background_model": (),
    "_model_to_depth_profile": (),
    "make_run_dir": (),
    "generate_random_1d_model": (),
    "make_realistic_model": (),
    "make_jumpy_model": (),
}
for _fn, _kwargs in _NEED.items():
    if not hasattr(m, _fn):
        raise SystemExit(
            f"main_clean_00 ist veraltet ({m.__file__} hat kein '{_fn}'). "
            f"Bitte 'git pull' im Repo-Ordner und Skripte AUS DEM REPO-ORDNER "
            f"starten (nicht aus Downloads/Cache-Kopien).")
    if _kwargs:
        _sig = inspect.signature(getattr(m, _fn)).parameters
        _missing = [k for k in _kwargs if k not in _sig]
        if _missing:
            raise SystemExit(
                f"main_clean_00 ist veraltet ({m.__file__}): '{_fn}' fehlt "
                f"Parameter {_missing}. Bitte 'git pull' im Repo-Ordner und "
                f"aus dem Repo-Ordner starten (Caches sind CWD-relativ!).")


# =============================================================================
# HAUPT-EINSTELLUNGEN (alle wichtigen Schalter an einer Stelle)
# =============================================================================
DEV_MODE = True   # True = DEV_CONFIG (Schnelltest), False = FULL_CONFIG

DEV_CONFIG = {
    # Phase 0/1: Raster + Trainingsdaten (Cache aus main_clean_00 wird wiederverwendet)
    "z_multiplier": 1.25, "first_layer": 0.39, "z_max": 265.0,
    "n_layer": 24,   # 23 endliche Schichten + Halbraum, Rastertiefe exakt 265 m
    "n_times": 40, "t_max_s": 0.05,
    "n_samples": 500, "seed": 42, "split": (0.6, 0.2, 0.2), "deterministic": True,
    "sigma_range": (1e-4, 10.0),
    "frac_realistic_train": 0.60,  # unbasiert-realistische Modelle (Trend 50/50)
    "frac_anomaly_train": 0.05,      # starke Anomalien (Floez-artig)
    "frac_jumpy_train": 0.10,        # harte Spruenge/blockig (make_jumpy_model); Rest = Zufall (25 %)
    "radius": (10.0, 100.0), "current": (1.0, 20.0), "n_workers": None,
    "radius_test": 50.0, "current_test": 5.0,
    "test_geometries": [(50.0, 5.0)],   # Benchmark-Geometrien (R, I); DEV: nur 50 m / 5 A
    # Phase 2: one-pass Inversions-NN (nur fuer Warm-Start, 1 Mitglied)
    "inv_hidden_dims": [128, 128, 128, 128],
    "epochs": 250, "batch_size": 256, "lr": 1e-3,
    "loss_type": "rms",   # RMS-Loss sqrt(MSE) statt MSE (Kirkby & Miller 2026: weniger Oszillationen)
    "train_noise": True, "n_stacks_train": (256.0, 4096.0),
    # Phase 3/4: FFNN-Schleife
    "noise_floor_k": 3.0, "n_stacks": 1024,
    "n_starts": 8,            # Multi-Starts (parallel als ein GPU-Batch)
    "n_iter": 150,           # Adam-Schritte durch das torch-FF (Misfit plateauiert frueher)
    "ffnn_do_cold": True,    # kalter FFNN-Batch zusaetzlich (DEV: ja, zum Vergleich warm/kalt)
    "ff_dtype": "complex64",  # torch-FF in fp32 (rel. Fehler ~1e-6; RTX-Laptop fp64=1/64 fp32 -> viel schneller)
    "nn_bestof_n": 10,        # best-of-N MC-Dropout-Kandidaten (Feld-Screening, ~ms)
    "ffnn_do_hybrid": True,  # FFNN kurz (ffnn_hybrid_iter) ab best-of-N warm start
    "ffnn_hybrid_iter": 30,
    "simpeg_alpha_x": 0.02,  # faire SimPEG-Referenz (0.02 wie FFNN; 1.0 = alt)
    "grad_checkpoint": False, # rTE-Chunks per Recompute im Backward (spart ~3-4x VRAM, ~1.3x Zeit)
    "save_on_cpu": False,     # Activations in CPU-RAM auslagern (spart VRAM, ~2x Zeit)
    "inv_lr": 0.05,          # Lernrate im log10-sigma-Raum
    "reg_alpha_x": 0.02,      # Glaettung (log10-sigma-Differenzen) - sehr klein: fast reiner
                               # Misfit, sonst plattiert das Modell (wenig Sensitivitaet in der Tiefe)
    "reg_alpha_s": 0.0,       # Referenzmodell-Pull AUS (0 = kein Bias auf Hintergrund; Anomalien/Spruenge bleiben erhalten)
    "w_clip": 1e4,           # SNR^2-Gewichtung gedeckelt (nur bei ffnn_chan_weight="snr2")
    "ffnn_chan_weight": "equal",  # "equal" = alle nutzbaren Kanaele Gewicht 1 (spaete/deep-Kanaele
                                  # staerker, gut fuer Flöz in der Tiefe); "snr2" = (|d|/noise)^2
    "n_benchmark_random": 5,     # zusaetzliche Zufalls-Untergruende im Benchmark
                                 # (3 kanonisch + 7 zufaellig = 10 Diagramme)
    "early_stop_patience": 25,   # FFNN: Abbruch, wenn Misfit diese Iterationen
                                 # lang nicht um early_stop_tol sinkt
    "early_stop_tol": 5e-4,     # rel. Verbesserungsschwelle fuer Early Stop
    "ffnn_optimizer": "nadam",  # "nadam" (Nesterov) oder "adam" in der FFNN-Schleife
    "beta0": 50.0, "beta_cooling": 0.97, "beta_min": 1.0,  # Beta-Schedule der Reg
    # (wie SimPEG BetaSchedule: eff. alpha_x startet bei beta0*0.02=1.0 wie
    #  SimPEG und kuehlt auf 0.02 ab -> harte Spruenge in der Spaetphase)
    "reg_type": "l1",         # "l1" = smooth-L1 (kantenerhaltend) oder "l2"
    "warm_frac": 0.5,         # Anteil der Jitter-Starts um den Warm-Start (0 = kalt)
    "warm_jitter": 0.3,       # Jitter in dex (log10 sigma) um den Warm-Start
    # Tiefen-Fokus: Reg ausserhalb des Fensters staerker glaetten, Auswertung
    # (Faktor_focus) nur ueber Schichten im Fenster; Plot grau schattiert
    "focus_top_m": 25.0, "focus_bottom_m": 200.0, "focus_w_out": 4.0,
    "n_benchmark_realistic": 3,   # zusaetzliche "typische" Untergruende (glatter Trend)
    "n_check_forward": 5,     # Validierung torch-FF vs SimPEG
    # Benchmark
    "benchmark_noise": True,
    "klassische_inversion": True, "max_iter_simpeg": 150,
    "test_floez_z_top": 60.0, "test_floez_thickness": 1.0,
    "test_floez_sigma": 1.0, "test_floez_sigma_bg": 0.01,
}

FULL_CONFIG = {
    "z_multiplier": 1.25, "first_layer": 0.39, "z_max": 265.0,
    "n_layer": 24,   # 23 endliche Schichten + Halbraum, Rastertiefe exakt 265 m
    "n_times": 40, "t_max_s": 0.05,
    "n_samples": 500000, "seed": 42, "split": (0.6, 0.2, 0.2), "deterministic": True,
    "sigma_range": (1e-4, 10.0),
    "frac_realistic_train": 0.60,  # unbasiert-realistische Modelle (Trend 50/50)
    "frac_anomaly_train": 0.05,      # starke Anomalien (Floez-artig)
    "frac_jumpy_train": 0.10,        # harte Spruenge/blockig (make_jumpy_model); Rest = Zufall (25 %)
    "radius": (10.0, 100.0), "current": (1.0, 20.0), "n_workers": None,
    "radius_test": 20.0, "current_test": 5.0,
    "test_geometries": [(20.0, 5.0), (50.0, 5.0)],   # FULL: 20 m UND 50 m, jeweils I=5 A (DEV-vergleichbar)
    "inv_hidden_dims": [128, 128, 128, 128],   # FULL: Sweep(10k)-Empfehlung uebernommen (test_rmse 0.9597, eval 1.88); vorher [128]x8 vom 100k-Sweep
    "epochs": 300, "batch_size": 2048, "lr": 2e-3, "loss_type": "rms",
    "train_noise": True, "n_stacks_train": (256.0, 4096.0),
    "noise_floor_k": 3.0, "n_stacks": 1024,
    "n_starts": 8, "n_iter": 150, "inv_lr": 0.05,
    "ffnn_do_cold": False,   # FULL: kalter FFNN-Batch sparen (nur warm benchmarken)
    "ff_dtype": "complex64", # torch-FF in fp32 (rel. Fehler ~1e-6); exakt fp64 via "complex128"
    "nn_bestof_n": 10,        # best-of-N MC-Dropout-Kandidaten (Feld-Screening, ~ms)
    "ffnn_do_hybrid": True,  # FFNN kurz (ffnn_hybrid_iter) ab best-of-N warm start
    "ffnn_hybrid_iter": 30,
    "simpeg_alpha_x": 0.02,  # faire SimPEG-Referenz (0.02 wie FFNN; 1.0 = alt)
    "grad_checkpoint": False, # rTE-Chunks per Recompute im Backward (spart ~3-4x VRAM, ~1.3x Zeit)
    "save_on_cpu": False,     # Activations in CPU-RAM auslagern (spart VRAM, ~2x Zeit)
    "reg_alpha_x": 0.02, "reg_alpha_s": 0.0, "w_clip": 1e4,
    "ffnn_chan_weight": "equal",  # Kanalgewichtung im FFNN-Misfit: "equal" oder "snr2"
    "n_benchmark_random": 3, "early_stop_patience": 25, "early_stop_tol": 5e-4,
    "ffnn_optimizer": "nadam",
    "beta0": 50.0, "beta_cooling": 0.97, "beta_min": 1.0,
    "reg_type": "l1",
    "warm_frac": 0.5, "warm_jitter": 0.3,
    "focus_top_m": 25.0, "focus_bottom_m": 200.0, "focus_w_out": 4.0,
    "n_benchmark_realistic": 2,
    "n_check_forward": 5,
    "benchmark_noise": True,
    "klassische_inversion": True, "max_iter_simpeg": 150,
    "test_floez_z_top": 60.0, "test_floez_thickness": 1.0,
    "test_floez_sigma": 1.0, "test_floez_sigma_bg": 0.01,
}

CONFIG = DEV_CONFIG if DEV_MODE else FULL_CONFIG

LN10 = float(np.log(10.0))


# =============================================================================
# Exakter SimPEG-1D-Forward als torch-Funktion (GPU + autograd)
# =============================================================================
def build_simpeg_sim(thicknesses, times, src_location, rx_location,
                     radius, current):
    """ Baut die SimPEG-Simulation exakt wie m.run_1d_tdem_forward, gibt
    aber das sim-Objekt zurueck (zum Auslesen der Filter-Konstanten). """
    waveform = m.tdem.sources.StepOffWaveform(off_time=0.0)
    rx_list = [m.tdem.receivers.PointMagneticFluxTimeDerivative(
        rx_location, times, orientation="z")]
    src_list = [m.tdem.sources.CircularLoop(
        receiver_list=rx_list, location=src_location, waveform=waveform,
        radius=radius, current=current)]
    survey = m.tdem.Survey(src_list)
    # IdentityMap wie in m.run_1d_tdem_forward: Modell = sigma direkt (linear).
    # (Die extrahierten Konstanten haengen sowieso nur von Geometrie/Filtern ab;
    #  im torch-FF rechnen wir sig = exp(m_ln) = 10**log10(sigma).)
    sim = m.tdem.Simulation1DLayered(
        survey=survey, thicknesses=thicknesses,
        sigmaMap=m.maps.IdentityMap(nP=len(thicknesses) + 1))
    return sim


def extract_forward_constants(sim, device, dtype="complex128"):
    """ Zieht alle Konstanten des 1D-Forwards aus der SimPEG-Simulation und
    legt sie als torch-Tensoren auf `device`. Danach ist der Forward nur noch
    die rTE-Rekursion (modellabhaengig) + Matmuls mit diesen Konstanten.

    dtype: "complex128" (fp64, exakt, Validierung < 1e-6) oder "complex64"
    (fp32, rel. Fehler ~1e-6 - weit unter der Rauschdecke; auf Consumer-GPUs
    (RTX 4070: fp64 = 1/64 von fp32) um Groessenordnungen schneller)."""
    sim._compute_coefficients()  # baut _frequencies, _As, _lambs, _C0s, ...
    cdtype = getattr(torch, dtype)      # complex128 / complex64
    rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
    C = {
        "freqs": torch.as_tensor(np.asarray(sim._frequencies),
                                 dtype=rdtype, device=device),
        "lambs": torch.as_tensor(np.asarray(sim._unique_lambs),
                                 dtype=rdtype, device=device),
        "inv_lambs": torch.as_tensor(
            np.asarray(sim._inv_lambs).ravel(), dtype=torch.long, device=device),
        # komplex, damit die Matmuls mit rTE ohne dtype-Fehler laufen
        "C0s": torch.as_tensor(np.asarray(sim._C0s),
                              dtype=cdtype, device=device),
        "C1s": torch.as_tensor(np.asarray(sim._C1s),
                              dtype=cdtype, device=device),
        "j0": torch.as_tensor(np.asarray(sim._fhtfilt.j0),
                             dtype=cdtype, device=device),
        "j1": torch.as_tensor(np.asarray(sim._fhtfilt.j1),
                             dtype=cdtype, device=device),
        "W": torch.as_tensor(np.asarray(sim._W.toarray()),
                             dtype=cdtype, device=device),
        "As": torch.as_tensor(np.asarray(sim._As[0]),
                              dtype=rdtype, device=device),
        "thicknesses": torch.as_tensor(np.asarray(sim.thicknesses),
                                      dtype=rdtype, device=device),
        "mu0": float(m.MU_0),
    }
    C["omega"] = 2.0 * np.pi * C["freqs"]
    return C


def rTE_forward_torch(m_ln, C, grad_checkpoint=False):
    """ Port von geoana.kernels._rTE_forward nach torch, vektorisiert ueber Batch.

    m_ln: (B, n_layer) natürlicher Logarithmus von sigma (SimPEG-Modellraum,
        ExpMap). Rueckgabe rTE: (B, n_freq, n_ul) complex (dtype wie C["C0s"]).
    Frequenz-Chunking begrenzt den Speicher ((B, n_layer, cf, n_ul) complex).
    """
    B, n_layer = m_ln.shape
    n_freq = C["freqs"].shape[0]
    n_ul = C["lambs"].shape[0]
    sig = torch.exp(m_ln)                              # (B, n_layer) real
    omega, mu0, l2, th = C["omega"], C["mu0"], C["lambs"] ** 2, C["thicknesses"]
    cdt = C["C0s"].dtype                # complex128 (exakt) / complex64 (schnell)
    el = torch.empty((), dtype=cdt).element_size()   # 16 / 8 Bytes je Element
    chunk = max(1, min(n_freq, int(1.5e8 // max(1.0, B * n_layer * n_ul * el))))
    def _chunk(s):
        # ein Frequenz-Chunk: (B, n_layer, cf, n_ul)-Zwischenstufen
        w = omega[s:s + chunk]                          # (cf,)
        cf = w.shape[0]
        sig_c = sig[:, :, None].expand(B, n_layer, cf).to(cdt)
        k2 = -1j * w[None, None, :] * mu0 * sig_c        # (B, n_layer, cf)
        u = torch.sqrt(l2[None, None, None, :] - k2[:, :, :, None])
        Y = u / (1j * w * mu0)[None, None, :, None]     # (B, n_layer, cf, n_ul)
        tanh_ = torch.tanh(u[:, :-1] * th[None, :, None, None])
        Yh = Y[:, -1]                                   # (B, cf, n_ul)
        for k in range(n_layer - 2, -1, -1):
            Yk, tk = Y[:, k], tanh_[:, k]
            Yh = Yk * (Yh + Yk * tk) / (Yk + Yh * tk)
        Y0 = C["lambs"][None, :] / (1j * w * mu0)[:, None]   # (cf, n_ul)
        return (Y0[None] - Yh) / (Y0[None] + Yh)            # (B, cf, n_ul)

    parts = []
    for s in range(0, n_freq, chunk):
        if grad_checkpoint:
            # Recompute statt Speichern: spart den Grossteil des VRAM
            # (kostet ~1.3x Zeit im Backward)
            parts.append(torch.utils.checkpoint.checkpoint(
                _chunk, s, use_reentrant=False))
        else:
            parts.append(_chunk(s))
    return torch.cat(parts, dim=1)


def ff_forward_torch(m_ln, C, grad_checkpoint=False, tf32=False):
    """ Kompletter SimPEG-1D-TDEM-Forward in torch (identische Filter/Konstanten).

    m_ln: (B, n_layer) ln(sigma). Rueckgabe: dB/dt (B, n_times) real, autograd-
    faehig bzgl. m_ln. Entspricht sim.fields()/dpred() fuer Zentralschleife.

    tf32=True: Hankel-Matmuls laufen auf Tensor-Cores (TF32, 10-Bit-Mantisse,
    fp32-Akkumulator -> rel. Fehler ~1e-3 pro GEMM). Nur lokal um die Matmuls
    umgeschaltet; die rTE-Rekursion bleibt fp32. Fuer den log10-Misfit der
    Inversion unerheblich (Rauschdecke ~1e-2); validate_forward bleibt ohne TF32.
    """
    rTE = rTE_forward_torch(m_ln, C, grad_checkpoint=grad_checkpoint)   # (B, n_freq, n_ul), bleibt fp32
    rTEf = rTE[:, :, None, C["inv_lambs"]]                 # (B, n_freq, 1, n_b)
    _old_tf32 = torch.backends.cuda.matmul.allow_tf32
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        v = (C["C0s"] * rTEf) @ C["j0"] + (C["C1s"] * rTEf) @ C["j1"]
        v = v @ C["W"].T                                   # (B, n_freq, 1)
        # (B, n_times) = v_real (B, n_freq) @ As.T (n_freq, n_times)
        # ACHTUNG: einsum("tj,bf->bt") waere falsch (j != f -> Produkt der Summen);
        # matmul kontrahiert korrekt ueber die Frequenzachse.
        out = v[..., 0].real @ C["As"].T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = _old_tf32
    return out


def validate_forward(C, thicknesses, times, src_location, rx_location,
                     radius, current, n_check=5, seed=1, device="cuda",
                     out_prefix=None):
    """ Vergleicht den torch-FF mit SimPEG-dpred auf n_check Zufallsmodellen.
    Liefert max. relativen Fehler; assert auf starken Kanaelen (>1e-4 des Peaks,
    die den Misfit dominieren): complex128 tol=1e-6 (praktisch exakt),
    complex64 tol=1e-3 (fp32-Cancellation betrifft nur schwache Kanaele unter
    der Rauschdecke, deren max wird nur gedruckt).
    Mit out_prefix werden zwei Diagramme gespeichert: dB/dt-Kurven
    (SimPEG vs torch-FF, log-log) und relativer Fehler je Kanal.
    """
    np.random.seed(seed)
    # assert auf den STARKEN Kanaelen (> 1e-4 des Peaks - die dominieren den
    # Misfit): fp32 (complex64) hat durch Cancellation an schwachen Spaetkanaelen
    # (dort unter der Rauschdecke) rel. Fehler bis ~1e-2, die im Misfit nicht
    # zaehlen. Port-Bugs (falsche Kontraktion) liegen bei O(1) auf ALLEN Kanaelen
    # -> werden auf den starken Kanaelen sicher gefangen.
    tol = 1e-6 if C["C0s"].dtype == torch.complex128 else 1e-3
    worst = 0.0         # max rel. ueber Kanaele > 1e-8 Peak (nur Info)
    worst_strong = 0.0  # max rel. auf starken Kanaelen > 1e-4 Peak (assert)
    checks = []  # (mod, d_sp, d_ff)
    for i in range(n_check):
        mod = m.generate_random_1d_model(len(thicknesses) + 1, (1e-4, 10.0))
        d_sp = m.run_1d_tdem_forward(thicknesses, mod, times, src_location,
                                    rx_location, radius=radius, current=current)
        m_ln = torch.log(torch.as_tensor(mod, dtype=torch.float64,
                                         device=device)).unsqueeze(0)
        with torch.no_grad():
            d_ff = ff_forward_torch(m_ln, C).cpu().numpy()[0]
        scale = np.maximum(np.abs(d_sp).max(), 1e-300)
        keep = np.abs(d_sp) > 1e-8 * scale
        rel = np.abs(d_ff - d_sp)[keep] / np.abs(d_sp)[keep]
        strong = np.abs(d_sp) > 1e-4 * scale
        rel_s = (np.abs(d_ff - d_sp) / np.abs(d_sp))[strong]
        worst = max(worst, float(rel.max()))
        worst_strong = max(worst_strong, float(rel_s.max()))
        checks.append((mod, d_sp, d_ff))
    print(f"FF-Validierung: torch-FF vs SimPEG, max rel. Fehler = {worst:.3e} "
          f"(starke Kanaele >1e-4 Peak: {worst_strong:.3e}, assert tol={tol:g}) "
          f"({n_check} Modelle, R={radius} m, I={current} A)")
    if worst_strong >= tol:
        # Debug: Modell 0 Schritt fuer Schritt, um die Abweichung zu lokalisieren
        mod, d_sp, d_ff = checks[0]
        for k in ("freqs", "lambs", "inv_lambs", "C0s", "C1s", "j0", "j1",
                  "W", "As", "thicknesses"):
            t = C[k]
            print(f"  DEBUG C[{k!r}]: shape={tuple(t.shape)} "
                  f"absmax={float(t.abs().max()):.3e}")
        m_ln = torch.log(torch.as_tensor(mod, dtype=torch.float64,
                                         device=device)).unsqueeze(0)
        with torch.no_grad():
            rTE = rTE_forward_torch(m_ln, C)
            rTEf = rTE[:, :, None, C["inv_lambs"]]
            v = (C["C0s"] * rTEf) @ C["j0"] + (C["C1s"] * rTEf) @ C["j1"]
            v = v @ C["W"].T
            d_dbg = v[..., 0].real @ C["As"].T
        print(f"  DEBUG rTE absmax={float(rTE.abs().max()):.3e} "
              f"rTEf absmax={float(rTEf.abs().max()):.3e} "
              f"v absmax={float(v.abs().max()):.3e}")
        print("  DEBUG d_ff[:6]:", np.asarray(d_ff)[:6])
        print("  DEBUG d_sp[:6]:", np.asarray(d_sp)[:6])
        print("  DEBUG d_dbg[:6]:", d_dbg.cpu().numpy()[0, :6])
        with np.errstate(divide="ignore", invalid="ignore"):
            print("  DEBUG ratio[:6]:",
                  (np.asarray(d_ff)[:6] / np.asarray(d_sp)[:6]))
    assert worst_strong < tol, (
        f"torch-FF weicht von SimPEG ab auf STARKEN Kanaelen "
        f"(rel={worst_strong:.3e}, tol={tol:g}, dtype={C['C0s'].dtype}, "
        f"max ueber alle Kanaele={worst:.3e}) - Port/Filters stimmen nicht "
        f"ueberein!")
    if out_prefix:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
        ax = axes[0]
        for i, (mod, d_sp, d_ff) in enumerate(checks):
            ax.plot(times, np.abs(d_sp), "-", lw=1.6, label=f"SimPEG Modell {i}")
            ax.plot(times, np.abs(d_ff), "--", lw=1.2,
                    label=f"torch-FF Modell {i}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("t (s)"); ax.set_ylabel("|dB/dt| (T/s)")
        ax.set_title(f"Forward-Validierung: SimPEG vs torch-FF (R={radius} m, "
                     f"I={current} A)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=6, ncol=2)
        ax = axes[1]
        for i, (mod, d_sp, d_ff) in enumerate(checks):
            rel_ch = np.abs(d_ff - d_sp) / np.maximum(np.abs(d_sp), 1e-300)
            ax.plot(times, rel_ch, "o-", ms=3, lw=1, label=f"Modell {i}")
        ax.axhline(tol, color="r", ls="--", lw=1, label=f"assert {tol:g}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("t (s)"); ax.set_ylabel("rel. Fehler je Kanal")
        ax.set_title(f"max rel. Fehler gesamt = {worst:.2e}")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_prefix + ".png", dpi=150)
        fig.savefig(out_prefix + ".pdf")
        print(f"Forward-Validierungs-Plot: {out_prefix}.png/.pdf")
    return worst


# =============================================================================
# FFNN-Inversion: Adam-Schleife durch das torch-FF, Multi-Start als GPU-Batch
# =============================================================================
def invert_ffnn_multi(C, datas, times, radius, current, device,
                     dead_time=0.0, n_stacks=1024, noise_floor_k=3.0,
                     sigma_bounds=(1e-4, 10.0), n_starts=8, n_iter=300,
                     lr=0.05, reg_alpha_x=0.02, reg_alpha_s=0.001, w_clip=1e4,
                     m0_warm=None, seed=42, m_ref_log10=-2.0,
                     early_stop_patience=40, early_stop_tol=1e-4,
                     chan_weight="snr2",
                     optimizer="nadam", beta0=50.0, beta_cooling=0.97,
                     beta_min=1.0, reg_type="l1",
                     warm_frac=0.5, warm_jitter=0.3,
                     focus_top_m=0.0, focus_bottom_m=1e9, focus_w_out=1.0,
                     grad_checkpoint=False, save_on_cpu=False, tf32=False):
    """ FFNN-Inversion fuer M Sondierungen GLEICHER Geometrie in EINEM GPU-Batch.
    tf32=True: Hankel-Matmuls im FF auf Tensor-Cores (siehe ff_forward_torch).

    datas: (M, n_times) dB/dt. Alle M*n_starts Starts laufen parallel als eine
    (M*n_starts, n_layer)-Parametermatrix - ein FF-Durchlauf fuer alle.
    Gleiche Maske/Gewichtung wie invert_ffnn (Totzeit + Rauschdecke, SNR^2).
    m0_warm: (M, n_layer) optionale Warm-Starts (z. B. one-pass NN).

    Rueckgabe: Liste von M dicts (gleiches Schema wie invert_ffnn);
    runtime_s ist der Anteil am Batch (Gesamtzeit/M).
    """
    times = np.asarray(times, dtype=np.float64)
    S = int(n_starts)
    n_layer = C["thicknesses"].shape[0] + 1
    nd = m.compute_noise_dt(times, n_stacks=n_stacks)              # (n_times,)
    rdt = torch.float64 if C["C0s"].dtype == torch.complex128 else torch.float32
    if torch.is_tensor(datas):
        # datas liegt SCHON auf der GPU (Caller laedt einmalig hoch, Chunks sind
        # GPU-Slices): dobs/Maske/Gewichte komplett auf der GPU rechnen - kein
        # H2D/D2H pro Chunk. Maske identisch zu _build_inv_features:
        # t >= dead_time UND |dB/dt| >= noise_floor_k*noise_dt.
        d_raw = datas.detach().to(device=device, dtype=torch.float64)
        M = int(d_raw.shape[0])
        tt = torch.as_tensor(times, dtype=torch.float64, device=device)
        nd_t = torch.as_tensor(nd, dtype=torch.float64, device=device)
        mask_t = (tt >= dead_time)[None, :] & (
            d_raw.abs() >= noise_floor_k * nd_t[None, :])
        mask = mask_t.cpu().numpy()        # nur fuer n_usable_channels (einmalig, klein)
        dobs_t = torch.log10(d_raw.abs() + 1e-300).to(rdt)
        if str(chan_weight).lower() == "equal":
            w_t = mask_t.to(rdt)           # alle nutzbaren Kanaele gleich
        else:
            snr2 = (d_raw.abs() / torch.clamp(nd_t[None, :], min=1e-300)) ** 2
            w = torch.where(mask_t, torch.clamp(snr2, max=float(w_clip)),
                            torch.zeros_like(snr2))
            n_use = mask_t.sum(dim=1).clamp_min(1.0)
            w_mean = (w * mask_t).sum(dim=1) / n_use          # mittlere Gew. je Modell
            w_t = torch.where(mask_t, w / w_mean[:, None].clamp_min(1e-30),
                              torch.zeros_like(w)).to(rdt)
    else:
        datas = np.atleast_2d(np.asarray(datas, dtype=np.float64))
        M = datas.shape[0]
        nd_M = np.broadcast_to(nd[None, :], datas.shape)
        _, mask = m._build_inv_features(
            datas, times, radii=np.full(M, float(radius)),
            currents=np.full(M, float(current)), noise_dt=nd_M,
            noise_floor_k=noise_floor_k, dead_time=dead_time, return_mask=True)
        if str(chan_weight).lower() == "equal":
            # alle nutzbaren Kanaele gleich gewichten (nur Totzeit/Floor-Maske = 0)
            w = np.where(mask, 1.0, 0.0)
        else:
            # SNR^2-Gewichtung: starke (mittlere) Kanaele dominieren
            snr2 = (np.abs(datas) / np.maximum(nd_M, 1e-300)) ** 2
            w = np.where(mask, np.minimum(snr2, w_clip), 0.0)
            for i in range(M):  # pro Modell auf mittlere Gewichtung 1 normieren
                mi_ = mask[i]
                if w[i][mi_].size and w[i][mi_].mean() > 0:
                    w[i] = w[i] / w[i][mi_].mean()
        w_t = torch.as_tensor(w, dtype=rdt, device=device)    # (M, n_times)
        dobs_t = torch.as_tensor(np.log10(np.abs(datas) + 1e-300),
                                  dtype=rdt, device=device)
    m_ref = torch.as_tensor(m_ref_log10, dtype=rdt, device=device)

    # Tiefen-Fokus: Reg-Gewichte pro Schicht/Schichtgrenze - 1.0 im Fenster
    # [focus_top_m, focus_bottom_m], focus_w_out ausserhalb (dort staerker glaetten)
    th = C["thicknesses"].cpu().numpy()
    zb = np.concatenate(([0.0], np.cumsum(th)))        # n_layer+1 Grenzen
    ftop, fbot, w_out = (float(focus_top_m), float(focus_bottom_m),
                        float(focus_w_out))
    zc = 0.5 * (zb[:-1] + zb[1:])                        # n_layer-1 Schichtmitten
    zc = np.append(zc, zb[-1] + th[-1])                  # + Halbraum -> n_layer
    assert len(zc) == n_layer, (len(zc), n_layer)        # sonst crasht loss_r
    w_layer = np.where((zc > ftop) & (zc < fbot), 1.0, w_out)   # (n_layer,)
    bnd = zb[1:n_layer]                                 # n_layer-1 Schichtgrenzen
    assert len(bnd) == n_layer - 1
    w_bnd = np.where((bnd >= ftop) & (bnd <= fbot), 1.0, w_out)
    w_layer_t = torch.as_tensor(w_layer, dtype=rdt, device=device)
    w_bnd_t = torch.as_tensor(w_bnd, dtype=rdt, device=device)

    # Multi-Start: pro Modell Start 0 = warm (falls gegeben), Rest jitter/random
    rng = np.random.default_rng(seed)
    lo, hi = np.log10(sigma_bounds[0]), np.log10(sigma_bounds[1])
    init = rng.uniform(lo, hi, size=(M * S, n_layer))
    if m0_warm is not None:
        m0_all = np.clip(np.log10(np.atleast_2d(
            np.asarray(m0_warm, dtype=np.float64))), lo, hi)       # (M, n_layer)
        # Start 0 = warm exakt; warm_frac der Starts = warm + Jitter (warm_jitter
        # dex); Rest rein zufaellig -> warm_frac=0 entspricht kaltem Start
        n_jit = max(1, int(round(S * warm_frac)))
        for i in range(M):
            init[i * S] = m0_all[i]
            init[i * S + 1: i * S + n_jit] = np.clip(
                m0_all[i][None, :]
                + rng.normal(0.0, warm_jitter, (n_jit - 1, n_layer)), lo, hi)
    mv = torch.tensor(init, dtype=rdt, device=device,
                      requires_grad=True)

    if str(optimizer).lower() == "nadam":
        # Nesterov-Adam: konvergiert bei sprunghaften Modellen meist stabiler
        opt = torch.optim.NAdam([mv], lr=lr)
    else:
        opt = torch.optim.Adam([mv], lr=lr)
    t0 = time.time()
    w_rep = w_t.repeat_interleave(S, dim=0)          # (M*S, n_times)
    dobs_rep = dobs_t.repeat_interleave(S, dim=0)
    wsum_rep = w_rep.sum(dim=1).clamp_min(1e-30)
    # Loss-Historie + Early-Stop laufen komplett auf der GPU - KEIN loss.item()
    # pro Iteration (das waere D2H-Copy + Sync jeden Schritt). Host-Sync nur alle
    # sync_every Iterationen bzw. an den Print-Punkten (s. u.).
    # Sync nur noch zur Stop-Pruefung (alle patience Iter) + Print-Punkten (50);
    # Stop-Flag selbst wird pro Iter auf der GPU gerechnet (s. noimp_t/best_t)
    sync_every = max(1, int(early_stop_patience))
    hist_t = torch.empty(int(n_iter), dtype=rdt, device=device)
    best_t = torch.full((), float("inf"), dtype=rdt, device=device)
    noimp_t = torch.zeros((), dtype=torch.long, device=device)
    n_done = 0
    for it in range(n_iter):
        n_done = it + 1
        # Beta-Schedule wie SimPEG (BetaSchedule): erst stark glaetten (grosses
        # beta_t), dann abkuehlen -> harte Spruenge kommen in der Spaetphase raus
        beta_t = max(beta_min, beta0 * beta_cooling ** it)
        opt.zero_grad()
        if save_on_cpu:
            # Activations in den CPU-RAM auslagern, im Backward per PCIe
            # zurueckholen -> spart VRAM, kostet ~2x Zeit
            with torch.autograd.graph.save_on_cpu():
                dpred = ff_forward_torch(mv * LN10, C,
                                         grad_checkpoint=grad_checkpoint,
                                         tf32=tf32)
        else:
            dpred = ff_forward_torch(mv * LN10, C,
                                     grad_checkpoint=grad_checkpoint,
                                     tf32=tf32)
        res = torch.log10(dpred.abs() + 1e-30) - dobs_rep
        loss_d_all = (w_rep * res ** 2).sum(dim=1) / wsum_rep   # (M*S,)
        loss_d = loss_d_all.mean()
        dmv = torch.diff(mv, dim=1)
        if str(reg_type).lower() == "l1":
            # smooth-L1 (Huber-artig): ~|dmv| fuer grosse Spruenge (kantenerhaltend),
            # quadratisch fuer kleine (stabil, autograd-faehig)
            smooth = torch.sqrt(dmv ** 2 + 1e-6)
        else:
            smooth = dmv ** 2
        loss_r = beta_t * (reg_alpha_s * (w_layer_t * (mv - m_ref) ** 2).mean()
                           + reg_alpha_x * (w_bnd_t * smooth).mean())
        loss = loss_d + loss_r
        loss.backward()
        opt.step()
        with torch.no_grad():
            mv.clamp_(lo, hi)
        with torch.no_grad():
            ld = loss_d.detach()
            hist_t[it] = ld
            improved = ld < best_t * (1.0 - early_stop_tol)
            best_t = torch.where(improved, ld, best_t)
            noimp_t = torch.where(improved, torch.zeros_like(noimp_t),
                                  noimp_t + 1)
        if it == 0 or (it + 1) % 50 == 0 or (it + 1) % sync_every == 0:
            # EIN Sync-Punkt: Print-Werte + Stop-Pruefung in einem Rutsch holen
            ld_h, ni, bl = (float(hist_t[it].item()), int(noimp_t.item()),
                            float(best_t.item()))
            if it == 0 or (it + 1) % 50 == 0:
                print(f"    FFNN-Batch iter {it+1}/{n_iter}: Misfit(log, Mittel "
                      f"ueber {M*S} Starts)={ld_h:.4f}, beta={beta_t:.2f}")
            if ni >= early_stop_patience:
                print(f"    FFNN-Batch early stop nach iter {it+1}/{n_iter} "
                      f"(Misfit {bl:.4f})")
                break
    hist = hist_t[:n_done].cpu().tolist()        # eine D2H-Kopie am Ende
    runtime = time.time() - t0
    with torch.no_grad():
        dpred = ff_forward_torch(mv * LN10, C, grad_checkpoint=grad_checkpoint,
                                 tf32=tf32)
        res = torch.log10(dpred.abs() + 1e-30) - dobs_rep
        loss_starts_all = ((w_rep * res ** 2).sum(dim=1)
                           / wsum_rep).cpu().numpy().reshape(M, S)
        dpred_all = dpred.reshape(M, S, dpred.shape[-1])  # (M,S,n_times), bleibt GPU
    m_all = mv.detach().cpu().numpy().reshape(M, S, n_layer)   # log10 sigma
    dpred_np = dpred_all.cpu().numpy()          # EINE D2H-Kopie fuer das ganze Batch
    print(f"  FFNN-Batch fertig: {M} Modelle x {S} Starts = {M*S} Inversionen "
          f"in {runtime:.1f} s ({runtime/max(M,1)*1e3:.0f} ms pro Modell)")
    out = []
    for i in range(M):
        best = int(np.argmin(loss_starts_all[i]))
        log_all = m_all[i]
        out.append({
            "sigma_best": 10.0 ** m_all[i][best],
            "sigma_all": 10.0 ** m_all[i],
            "p16": 10.0 ** np.percentile(log_all, 16, axis=0),
            "p84": 10.0 ** np.percentile(log_all, 84, axis=0),
            "best_start": best,
            "loss_starts": loss_starts_all[i].tolist(),
            "dpred_best": dpred_np[i, best],   # FF(best) - im Batch auf GPU, eine D2H-Kopie
            "hist": hist,
            "runtime_s": runtime / max(M, 1),
            "n_usable_channels": int(mask[i].sum()),
        })
    return out


def invert_direct_bestof_multi(C, inv_model, inv_norm, datas, times,
                               radius, current, device,
                               dead_time=0.0, n_stacks=1024, noise_floor_k=3.0,
                               sigma_bounds=(1e-4, 10.0), n_bestof=10,
                               chan_weight="equal", w_clip=1e4, seed=42,
                               tf32=False):
    """Best-of-N one-pass: n_bestof MC-Dropout-Kandidaten des NN (EIN gebatchter
    Forward, nur Dropout an / BatchNorm eval), Physik-Score ALLER Kandidaten durch
    den torch-FF (wieder eine Batch, gleiche Maske/Gewichtung wie FFNN), dann
    argmin je Modell. ~ms pro Station -> schneller Feld-Default (Screening).

    Rueckgabe: Liste von M dicts: sigma_best (argmin Misfit), p16/p84 ueber alle
    Kandidaten, misfit_per_cand, best_idx, n_usable_channels, runtime_s.
    """
    times = np.asarray(times, dtype=np.float64)
    n_times = len(times)
    nd = m.compute_noise_dt(times, n_stacks=n_stacks)
    rdt = torch.float64 if C["C0s"].dtype == torch.complex128 else torch.float32
    x_gpu = None
    if torch.is_tensor(datas):
        # datas liegt SCHON auf der GPU (gpu_inv laedt einmalig hoch): Features,
        # Maske und Gewichte komplett auf der GPU - kein H2D/D2H pro Chunk.
        # Feature-Layout identisch zu _build_inv_features:
        # [log10|dB/dt| (n_times) | log10 t (n_times) | log10 R | log10 I]
        d_raw = datas.detach().to(device=device, dtype=torch.float64)
        M = int(d_raw.shape[0])
        tt = torch.as_tensor(times, dtype=torch.float64, device=device)
        nd_t = torch.as_tensor(nd, dtype=torch.float64, device=device)
        mask_t = (tt >= dead_time)[None, :] & (
            d_raw.abs() >= noise_floor_k * nd_t[None, :])
        mask = mask_t.cpu().numpy()          # nur fuer n_usable_channels (klein)
        x_raw = torch.cat([
            torch.log10(d_raw.abs() + 1e-30),
            torch.log10(tt)[None, :].expand(M, -1),
            torch.full((M, 1), np.log10(float(radius)), dtype=torch.float64,
                       device=device),
            torch.full((M, 1), np.log10(float(current)), dtype=torch.float64,
                       device=device),
        ], dim=1)
        mu_x = torch.as_tensor(inv_norm["mu_x"], dtype=torch.float64, device=device)
        std_x = torch.as_tensor(inv_norm["std_x"], dtype=torch.float64, device=device)
        x = (x_raw - mu_x) / std_x
        x[:, :n_times].masked_fill_(~mask_t, 0.0)   # wie numpy: x[:, :n_times][~mask]=0
        if str(chan_weight).lower() == "equal":
            w_t = mask_t.to(rdt)
        else:
            snr2 = (d_raw.abs() / torch.clamp(nd_t[None, :], min=1e-300)) ** 2
            w = torch.where(mask_t, torch.clamp(snr2, max=float(w_clip)),
                            torch.zeros_like(snr2))
            n_use = mask_t.sum(dim=1).clamp_min(1.0)
            w_mean = (w * mask_t).sum(dim=1) / n_use
            w_t = torch.where(mask_t, w / w_mean[:, None].clamp_min(1e-30),
                              torch.zeros_like(w)).to(rdt)
        dobs_t = torch.log10(d_raw.abs() + 1e-300).to(rdt)
        x_gpu = x.to(rdt)
    else:
        datas = np.atleast_2d(np.asarray(datas, dtype=np.float64))
        M = datas.shape[0]
        nd_M = np.broadcast_to(nd[None, :], datas.shape)
        x_raw, mask = m._build_inv_features(
            datas, times, radii=np.full(M, float(radius)),
            currents=np.full(M, float(current)), noise_dt=nd_M,
            noise_floor_k=noise_floor_k, dead_time=dead_time, return_mask=True)
        if str(chan_weight).lower() == "equal":
            w = np.where(mask, 1.0, 0.0)
        else:
            snr2 = (np.abs(datas) / np.maximum(nd_M, 1e-300)) ** 2
            w = np.where(mask, np.minimum(snr2, w_clip), 0.0)
            for i in range(M):
                mi_ = mask[i]
                if w[i][mi_].size and w[i][mi_].mean() > 0:
                    w[i] = w[i] / w[i][mi_].mean()
        x = (x_raw - inv_norm["mu_x"]) / inv_norm["std_x"]
        x[:, :n_times][~mask] = 0.0
        w_t = torch.as_tensor(w, dtype=rdt, device=device)
        dobs_t = torch.as_tensor(np.log10(np.abs(datas) + 1e-300),
                                 dtype=rdt, device=device)
    torch.manual_seed(int(seed))          # reproduzierbar
    inv_model.eval()
    for _mod in inv_model.modules():
        if isinstance(_mod, torch.nn.Dropout):
            _mod.train()                 # nur Dropout stochastisch, BN bleibt eval
    t0 = time.time()
    with torch.no_grad():
        if x_gpu is not None:
            xb = x_gpu.repeat_interleave(int(n_bestof), dim=0)   # schon auf GPU
        else:
            xb = torch.as_tensor(x, dtype=rdt, device=device).repeat_interleave(
                int(n_bestof), dim=0)
        y = inv_model(xb)             # (M*n_bestof, n_layer) normiert
    inv_model.eval()
    lo, hi = np.log10(sigma_bounds[0]), np.log10(sigma_bounds[1])
    n_b = int(n_bestof)
    # Physik-Score: ein FF-Batch ueber alle Kandidaten - bei GPU-datas komplett
    # auf der GPU, erst am Ende EINE D2H-Kopie (log_cand + misfit)
    with torch.no_grad():
        if x_gpu is not None:
            std_y = torch.as_tensor(inv_norm["std_y"], dtype=torch.float64,
                                    device=device)
            mu_y = torch.as_tensor(inv_norm["mu_y"], dtype=torch.float64,
                                   device=device)
            log_cand_t = torch.clamp(y.double() * std_y + mu_y,
                                     min=float(lo), max=float(hi))
            log_cand_t = log_cand_t.reshape(M, n_b, -1)
            dpred = ff_forward_torch(
                log_cand_t.reshape(-1, log_cand_t.shape[-1]).to(rdt) * LN10, C,
                tf32=tf32)
            res = torch.log10(dpred.abs() + 1e-30) - dobs_t.repeat_interleave(
                n_b, dim=0)
            w_rep = w_t.repeat_interleave(n_b, dim=0)
            misfit_t = ((w_rep * res ** 2).sum(dim=1)
                        / w_rep.sum(dim=1).clamp_min(1e-30)).reshape(M, n_b)
            log_cand = log_cand_t.cpu().numpy()     # eine D2H am Ende
            misfit = misfit_t.cpu().numpy()
        else:
            log_cand = y.cpu().numpy() * inv_norm["std_y"] + inv_norm["mu_y"]
            log_cand = np.clip(log_cand, lo, hi).reshape(M, n_b, -1)
            dpred = ff_forward_torch(
                torch.as_tensor(log_cand.reshape(-1, log_cand.shape[-1]),
                                dtype=rdt, device=device) * LN10, C,
                tf32=tf32)
            res = torch.log10(dpred.abs() + 1e-30) - dobs_t.repeat_interleave(
                n_b, dim=0)
            w_rep = w_t.repeat_interleave(n_b, dim=0)
            misfit = ((w_rep * res ** 2).sum(dim=1)
                      / w_rep.sum(dim=1).clamp_min(1e-30)).cpu().numpy().reshape(
                          M, n_b)
    runtime = time.time() - t0
    out = []
    for i in range(M):
        best = int(np.argmin(misfit[i]))
        out.append({
            "sigma_best": 10.0 ** log_cand[i][best],
            "p16": 10.0 ** np.percentile(log_cand[i], 16, axis=0),
            "p84": 10.0 ** np.percentile(log_cand[i], 84, axis=0),
            "misfit_per_cand": misfit[i].tolist(),
            "best_idx": best,
            "n_usable_channels": int(mask[i].sum()),
            "runtime_s": runtime / max(M, 1),
        })
    print(f"  Best-of-{int(n_bestof)} one-pass: Batch {M} Modelle in "
          f"{runtime:.2f} s ({runtime / max(M, 1) * 1e3:.1f} ms/Modell)")
    return out


def invert_ffnn(C, data, times, radius, current, device, **kw):
    """ Einzel-Sondierung (Wrapper um invert_ffnn_multi mit M=1). """
    return invert_ffnn_multi(C, np.asarray(data, dtype=np.float64)[None, :],
                             times, radius, current, device, **kw)[0]


# =============================================================================
# Benchmark + Hauptlauf
# =============================================================================
def _med_factor(sol, ref):
    return float(10 ** np.median(np.abs(np.log10(sol) - np.log10(ref))))


def _med_factor_window(sol, ref, thicknesses, top, bottom):
    """ Median-Faktor nur ueber Schichten, die das Fenster [top, bottom] m
    ueberlappen (Fokus-Auswertung, z. B. 25-200 m). Halbraum zaehlt dazu,
    wenn seine Oberkante < bottom liegt. Maske hat n_layer Eintraege. """
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))
    n_layer = len(thicknesses) + 1
    lo = zb[:n_layer]                    # Schichtunterkanten (n_layer,)
    hi = np.append(zb[1:], np.inf)       # Oberkanten (n_layer, Halbraum -> inf)
    in_win = (hi > top) & (lo < bottom)  # Schicht ueberlappt das Fenster
    if not in_win.any():
        return float("nan")
    return float(10 ** np.median(
        np.abs(np.log10(sol[in_win]) - np.log10(ref[in_win]))))


# make_realistic_model kommt jetzt aus main_clean_00 (m.make_realistic_model),
# damit Training (frac_realistic_train) und Benchmark dieselben Modelle nutzen.


def run_benchmark(cfg, C, inv_model, inv_norm, thicknesses, times,
                  src_location, rx_location, radius_test, current_test,
                  device, run_dir):
    """ Kanonische + Zufalls-Modelle: SimPEG-Forward (+Rauschen), dann
    one-pass NN pro Modell, FFNN kalt/warm als EIN GPU-Batch ueber alle
    Modelle (gleiche Geometrie -> gleiche Konstanten C), SimPEG-Ref gecached.
    """
    n_layer = len(thicknesses) + 1
    t_off = m.turnoff_exclusion_time(radius_test, current_test)
    te = float(t_off["t_excl"])
    n_stacks = cfg["n_stacks"]
    nfk = float(cfg["noise_floor_k"])
    ftop = float(cfg.get("focus_top_m", 0.0))
    fbot = float(cfg.get("focus_bottom_m", 1e9))
    nd = m.compute_noise_dt(times, n_stacks=n_stacks)
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))
    two_layer = np.full(n_layer, 0.01)
    two_layer[int(np.searchsorted(zb, 20.0)):] = 0.1
    floez = m.make_deep_floez_model(
        thicknesses, z_top_m=cfg["test_floez_z_top"],
        thickness_m=cfg["test_floez_thickness"],
        sigma_zone=cfg["test_floez_sigma"],
        sigma_background=cfg["test_floez_sigma_bg"])
    test_models = [
        ("Halbraum 0.01 S/m", np.full(n_layer, 0.01)),
        ("2-Schicht 0.01/0.1 ab 20 m", two_layer),
        (f"Floez z_top={cfg['test_floez_z_top']} m", floez),
    ]
    # zusaetzlich n_benchmark_random Zufalls-Untergruende (geseeded -> stabil)
    for i in range(int(cfg.get("n_benchmark_random", 7))):
        seed_i = int(cfg["seed"]) + 100 + i
        test_models.append((f"Zufall seed={seed_i}",
                            m.make_background_model(thicknesses, seed=seed_i)))
    # zusaetzlich n_benchmark_realistic "typische" Untergruende (glatter Trend,
    # wenige Anomalien) - Realitaets-Check ohne zig Spruenge
    for i in range(int(cfg.get("n_benchmark_realistic", 5))):
        seed_i = int(cfg["seed"]) + 200 + i
        test_models.append((f"Realistisch seed={seed_i}",
                            m.make_realistic_model(
                                thicknesses, seed=seed_i,
                                sigma_range=tuple(cfg["sigma_range"]))))
    # Defensiv: jedes Testmodell muss n_layer Werte haben (12 Schichten + Halbraum)
    for _nm, _tm in test_models:
        assert len(_tm) == n_layer, \
            f"Modell {_nm}: {len(_tm)} sigma-Werte != n_layer={n_layer} " \
            f"(alte Datei? bitte git pull im Repo-Ordner)"

    # Daten + one-pass NN pro Modell
    names, true_models, datas, field_datas, nn_models, t_nns = [], [], [], [], [], []
    for mi, (name, true_model) in enumerate(test_models):
        field_data = m.run_1d_tdem_forward(
            thicknesses, true_model, times, src_location, rx_location,
            radius=radius_test, current=current_test)
        data = field_data
        if cfg.get("benchmark_noise", True):
            data = m.add_receiver_noise(field_data.copy(), times,
                                        n_stacks=n_stacks, seed=cfg["seed"] + mi)
        t0 = time.time()
        nn_model = m.invert_direct(
            inv_model, inv_norm, data, times, radius=radius_test,
            current=current_test, device=device, dead_time=te,
            sigma_bounds=tuple(cfg["sigma_range"]), n_stacks=n_stacks,
            noise_floor_k=nfk)
        t_nn = time.time() - t0
        names.append(name); true_models.append(true_model)
        datas.append(data); field_datas.append(field_data)
        nn_models.append(nn_model); t_nns.append(t_nn)
    datas = np.array(datas)
    nn_models = np.array(nn_models)

    # FFNN kalt + warm als je EIN Batch ueber alle Modelle
    common = dict(dead_time=te, n_stacks=n_stacks, noise_floor_k=nfk,
                  sigma_bounds=tuple(cfg["sigma_range"]), n_starts=cfg["n_starts"],
                  n_iter=cfg["n_iter"], lr=cfg["inv_lr"],
                  reg_alpha_x=cfg["reg_alpha_x"], reg_alpha_s=cfg["reg_alpha_s"],
                  w_clip=cfg["w_clip"], seed=cfg["seed"],
                  early_stop_patience=cfg.get("early_stop_patience", 40),
                  early_stop_tol=cfg.get("early_stop_tol", 1e-4),
                  optimizer=cfg.get("ffnn_optimizer", "nadam"),
                  beta0=cfg.get("beta0", 50.0),
                  beta_cooling=cfg.get("beta_cooling", 0.97),
                  beta_min=cfg.get("beta_min", 1.0),
                  reg_type=cfg.get("reg_type", "l1"),
                  warm_frac=cfg.get("warm_frac", 0.5),
                  warm_jitter=cfg.get("warm_jitter", 0.3),
                  focus_top_m=ftop, focus_bottom_m=fbot,
                  focus_w_out=cfg.get("focus_w_out", 1.0),
                  chan_weight=cfg.get("ffnn_chan_weight", "snr2"),
                  grad_checkpoint=cfg.get("grad_checkpoint", False),
                  save_on_cpu=cfg.get("save_on_cpu", False))
    do_cold = bool(cfg.get("ffnn_do_cold", True))
    if do_cold:
        print(f"  FFNN kalt: Batch {len(names)} Modelle x {cfg['n_starts']} Starts ...")
        r_cold = invert_ffnn_multi(C, datas, times, radius_test, current_test,
                                  device, m0_warm=None, **common)
    else:
        r_cold = None
        print("  FFNN kalt: uebersprungen (ffnn_do_cold=False)")
    print(f"  FFNN warm: Batch {len(names)} Modelle x {cfg['n_starts']} Starts ...")
    r_warm = invert_ffnn_multi(C, datas, times, radius_test, current_test,
                              device, m0_warm=nn_models, **common)

    # Best-of-N one-pass (schneller Feld-Default) + FFNN-Hybrid (kurz ab best-of-N)
    n_bestof = int(cfg.get("nn_bestof_n", 10))
    r_best = invert_direct_bestof_multi(
        C, inv_model, inv_norm, datas, times, radius_test, current_test,
        device, dead_time=te, n_stacks=n_stacks, noise_floor_k=nfk,
        sigma_bounds=tuple(cfg["sigma_range"]), n_bestof=n_bestof,
        chan_weight=cfg.get("ffnn_chan_weight", "equal"),
        w_clip=cfg["w_clip"], seed=cfg.get("seed", 42))
    bestof_models = np.array([r["sigma_best"] for r in r_best])
    r_hyb = None
    if bool(cfg.get("ffnn_do_hybrid", True)):
        hyb_common = dict(common)
        hyb_common["n_iter"] = int(cfg.get("ffnn_hybrid_iter", 30))
        hyb_common["warm_frac"] = 1.0   # alle Starts = best-of-N + Jitter
        print(f"  FFNN hybrid: Batch {len(names)} Modelle x {cfg['n_starts']} Starts "
              f"(warm=best-of-N, n_iter={hyb_common['n_iter']}) ...")
        r_hyb = invert_ffnn_multi(C, datas, times, radius_test, current_test,
                                 device, m0_warm=bestof_models, **hyb_common)

    # SimPEG-Referenz pro Modell (gecached) + Ergebnisse assemblieren
    out = []
    for mi, name in enumerate(names):
        true_model = true_models[mi]
        sp_model, t_sp = None, None
        if cfg.get("klassische_inversion", True):
            skey = (f"ffnn:{name}:r{radius_test:.3f}:i{current_test:.3f}"
                    f":mi{cfg['max_iter_simpeg']}:st{n_stacks}"
                    f":te{te:.3e}:nk{nfk:.1f}")
            t0 = time.time()
            sp_model, _ = m.simpeg_inv_cached(
                thicknesses, times, datas[mi], radius_test, current_test, skey,
                noise_dt=nd, noise=True, max_iter=cfg["max_iter_simpeg"],
                dead_time=te, noise_floor_k=nfk,
                alpha_x=cfg.get("simpeg_alpha_x", 1.0))
            t_sp = time.time() - t0
        e = {
            "name": name, "radius_m": float(radius_test),
            "current_A": float(current_test),
            "true_model": true_model.tolist(),
            "data": datas[mi].tolist(), "field_data": field_datas[mi].tolist(),
            "t_excl_s": te, "n_usable_channels": r_warm[mi]["n_usable_channels"],
            "nn_model": nn_models[mi].tolist(),
            "nn_factor": _med_factor(nn_models[mi], true_model),
            "nn_factor_focus": _med_factor_window(nn_models[mi], true_model,
                                                  thicknesses, ftop, fbot),
            "nn_time_s": t_nns[mi],
            "nn_bestof_model": r_best[mi]["sigma_best"].tolist(),
            "nn_bestof_factor": _med_factor(r_best[mi]["sigma_best"], true_model),
            "nn_bestof_factor_focus": _med_factor_window(
                r_best[mi]["sigma_best"], true_model, thicknesses, ftop, fbot),
            "nn_bestof_time_s": r_best[mi]["runtime_s"],
            "ffnn_cold_factor": (_med_factor(r_cold[mi]["sigma_best"], true_model)
                                if r_cold is not None else None),
            "ffnn_warm_model": r_warm[mi]["sigma_best"].tolist(),
            "ffnn_warm_p16": r_warm[mi]["p16"].tolist(),
            "ffnn_warm_p84": r_warm[mi]["p84"].tolist(),
            "ffnn_warm_factor": _med_factor(r_warm[mi]["sigma_best"], true_model),
            "ffnn_warm_factor_focus": _med_factor_window(
                r_warm[mi]["sigma_best"], true_model, thicknesses, ftop, fbot),
            "ffnn_hybrid_model": (r_hyb[mi]["sigma_best"].tolist()
                                   if r_hyb is not None else None),
            "ffnn_hybrid_factor": (_med_factor(r_hyb[mi]["sigma_best"], true_model)
                                    if r_hyb is not None else None),
            "ffnn_hybrid_factor_focus": (_med_factor_window(
                r_hyb[mi]["sigma_best"], true_model, thicknesses, ftop, fbot)
                if r_hyb is not None else None),
            "ffnn_hybrid_time_s": (r_hyb[mi]["runtime_s"]
                                    if r_hyb is not None else None),
            "ffnn_cold_time_s": (r_cold[mi]["runtime_s"]
                                 if r_cold is not None else None),
            "ffnn_warm_time_s": r_warm[mi]["runtime_s"],
            "ffnn_hist": r_warm[mi]["hist"],
        }
        if sp_model is not None:
            e["simpeg_model"] = sp_model.tolist()
            e["simpeg_factor"] = _med_factor(sp_model, true_model)
            e["simpeg_factor_focus"] = _med_factor_window(
                sp_model, true_model, thicknesses, ftop, fbot)
            e["simpeg_time_s"] = t_sp
        out.append(e)
        line = (f"  [{name}] NN one-pass: Faktor {e['nn_factor']:.2f} "
                f"({t_nns[mi]*1e3:.1f} ms)")
        line += f" | best-of-{n_bestof}: {e['nn_bestof_factor']:.2f}"
        if r_cold is not None:
            line += f" | FFNN kalt: {e['ffnn_cold_factor']:.2f}"
        if r_hyb is not None:
            line += f" | hybrid: {e['ffnn_hybrid_factor']:.2f}"
        line += (f" | FFNN warm: {e['ffnn_warm_factor']:.2f} "
                 f"(Fokus {ftop:.0f}-{fbot:.0f} m: {e['ffnn_warm_factor_focus']:.2f}) "
                 f"(Batch-Anteil {r_warm[mi]['runtime_s']*1e3:.0f} ms)"
                 + (f" | SimPEG: {e['simpeg_factor']:.2f} ({t_sp:.1f} s)"
                    if sp_model is not None else ""))
        print(line)
    return out


def _draw_model_panel(ax, e, thicknesses, focus=None, log_depth=False):
    """ Ein Benchmark-Modell als Tiefenprofil-Panel: wahr / NN one-pass /
    FFNN warm (+ p16/p84-Band aus den Multi-Starts) / SimPEG.
    focus=(top, bottom): Bereich ausserhalb des Fokus-Fensters grau schattieren.
    log_depth=True: Tiefenachse logarithmisch (positive Tiefe, 0.5 m oben) -
    flache Strukturen besser sichtbar. """
    zbot = -(float(np.sum(thicknesses)) + 50.0)   # Profilende (negativ)
    zmax = -zbot                                   # Profilende positiv
    z_top_log = 0.5                                 # obere Grenze der log-Achse

    def prof(sig):
        z, s = m._model_to_depth_profile(np.array(sig), thicknesses)
        return (-z if log_depth else z), s

    if focus is not None and focus[1] < 1e8:
        if log_depth:
            ax.axhspan(z_top_log, focus[0], color="grey", alpha=0.15)
            ax.axhspan(focus[1], zmax, color="grey", alpha=0.15)
        else:
            ax.axhspan(-focus[0], 0.0, color="grey", alpha=0.15)
            ax.axhspan(-focus[1], zbot, color="grey", alpha=0.15)
    z, s = prof(e["true_model"])
    ax.plot(s, z, "k-", lw=2.5, label="wahr")
    z, s = prof(e["nn_model"])
    ax.plot(s, z, "g--", lw=1.5, label="NN one-pass")
    if e.get("nn_bestof_model") is not None:
        z, s = prof(e["nn_bestof_model"])
        ax.plot(s, z, color="darkorange", ls=":", lw=1.5,
                label="NN best-of-N")
    z, s = prof(e["ffnn_warm_model"])
    ax.plot(s, z, "r--", lw=1.5, label="FFNN warm")
    z, slo = prof(e["ffnn_warm_p16"])
    z, shi = prof(e["ffnn_warm_p84"])
    ax.fill_betweenx(z, slo, shi, color="r", alpha=0.2, label="FFNN p16-p84")
    if "simpeg_model" in e:
        z, s = prof(e["simpeg_model"])
        ax.plot(s, z, "b:", lw=1.5, label="SimPEG")
    ax.set_xscale("log")
    if log_depth:
        # positive Tiefe auf log-Skala; set_ylim(unten > oben) invertiert die
        # Achse -> kleine Tiefe (0.5 m) oben, grosse unten
        ax.set_yscale("log")
        ax.set_ylim(zmax * 1.03, z_top_log)
    else:
        # z negativ, KEIN invert_yaxis -> 0 m oben, Tiefe waechst nach unten.
        # Achse auf reale Modelltiefe begrenzen (sonst 10-km-Bereich leer)
        ax.set_ylim(zbot * 1.03, 5.0)
    ax.set_xlabel("sigma (S/m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)


def plot_benchmark(benchmark, thicknesses, C, times, radius_test, current_test,
                   device, out_prefix, n_stacks=1024, focus=None):
    import matplotlib.pyplot as plt
    n = len(benchmark)
    # Zwei Summaries ueber alle Modelle: linear-Tiefe + log-Tiefe
    # (flache Strukturen besser sichtbar) - KEINE Einzeldiagramme mehr
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))
    for log_depth, suffix in ((False, "_models"), (True, "_models_logdepth")):
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.4 * ncols, 5.2 * nrows), sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[n:]:
            ax.axis("off")
        for i, (ax, e) in enumerate(zip(axes, benchmark)):
            _draw_model_panel(ax, e, thicknesses, focus, log_depth=log_depth)
            ax.set_title(f"{i}: {e['name'][:26]}", fontsize=8)
        axes[0].set_ylabel("Tiefe (m)" + (" log" if log_depth else ""))
        fig.suptitle(f"FFNN-Benchmark ({n} Modelle, R={radius_test} m, "
                     f"I={current_test} A, "
                     f"{benchmark[0]['n_usable_channels']}/{len(times)} Kanaele "
                     f"nutzbar)" + (" - log-Tiefe" if log_depth else ""))
        fig.tight_layout()
        fig.savefig(out_prefix + suffix + ".png", dpi=150)
        fig.savefig(out_prefix + suffix + ".pdf")
        # fig NICHT schliessen: Spyder (inline) zeigt offene Figuren nach dem Lauf an
    print(f"Modell-Diagramme: {out_prefix}_models.(png/pdf) + "
          f"{out_prefix}_models_logdepth.(png/pdf) (log-Tiefe)")

    # Daten-Fit: EIN kleines Panel PRO Modell in EINEM Gesamtbild (nicht
    # ueberlagert -> uebersichtlich), letztes Panel = FFNN-Misfit-Verlauf.
    # FF-Rechnungen aller Modelle gebatcht in je EINEM GPU-Durchlauf.
    from matplotlib.lines import Line2D
    n = len(benchmark)
    ncols = 5
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.1 * ncols, 2.5 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n + 1:]:
        ax.axis("off")
    t = np.asarray(times)
    nd = m.compute_noise_dt(t, n_stacks=n_stacks)

    def _ff_batch(key):
        mods = np.array([e[key] for e in benchmark], dtype=np.float64)
        with torch.no_grad():
            m_ln = torch.log(torch.as_tensor(mods, dtype=torch.float64,
                                              device=device))
            return ff_forward_torch(m_ln, C).cpu().numpy()

    ff_warm = _ff_batch("ffnn_warm_model")
    ff_nn = _ff_batch("nn_model")
    has_sp = all("simpeg_model" in e for e in benchmark)
    ff_sp = _ff_batch("simpeg_model") if has_sp else None
    for i, (ax, e) in enumerate(zip(axes, benchmark)):
        ax.plot(t, np.abs(e["field_data"]), color="k", lw=1.2)
        ax.plot(t, np.abs(e["data"]), ".", color="0.75", ms=1.5)
        ax.plot(t, np.abs(ff_warm[i]), "-", color="tab:red", lw=1.2)
        ax.plot(t, np.abs(ff_nn[i]), "--", color="tab:green", lw=0.9)
        if ff_sp is not None:
            ax.plot(t, np.abs(ff_sp[i]), ":", color="tab:blue", lw=1.0)
        ax.plot(t, 3 * nd, "k--", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{i}: {e['name'][:22]}", fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("|dB/dt| (T/s)", fontsize=8)
    for ax in axes[-ncols:]:
        ax.set_xlabel("t (s)", fontsize=8)
    handles = [
        Line2D([], [], color="k", lw=1.2, label="wahre Forward (rauschfrei)"),
        Line2D([], [], marker=".", ls="", color="0.75", ms=3,
               label="beobachtet (verrauscht)"),
        Line2D([], [], color="tab:red", lw=1.2, label="FF(FFNN warm)"),
        Line2D([], [], color="tab:green", ls="--", lw=0.9, label="FF(NN one-pass)"),
        Line2D([], [], color="k", ls="--", lw=0.8, label="3*noise_dt (Floor)"),
    ]
    if ff_sp is not None:
        handles.insert(4, Line2D([], [], color="tab:blue", ls=":", lw=1.0,
                                  label="FF(SimPEG-Inv)"))
    fig.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    # letztes belegtes Panel: Misfit-Verlauf aller Modelle
    ax = axes[n]
    for e in benchmark:
        ax.plot(e["ffnn_hist"], lw=0.9)
    ax.set_xlabel("Adam-Iteration", fontsize=8)
    ax.set_ylabel("Datenmisfit (log10)", fontsize=8)
    ax.set_yscale("log"); ax.grid(True, alpha=0.3); ax.tick_params(labelsize=6)
    ax.set_title("FFNN-Misfit-Verlauf", fontsize=7)
    fig.suptitle(f"Daten-Fit pro Modell ({n} Panels) + FFNN-Misfit, "
                 f"R={radius_test} m, I={current_test} A", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_prefix + "_fit.png", dpi=150)
    fig.savefig(out_prefix + "_fit.pdf")
    print(f"Plots gespeichert: {out_prefix}_models.* / _fit.*")


def run_forward_only(cfg, run_dir, device, thicknesses, times,
                     src_location, rx_location, radius_test, current_test):
    """ Nur der Forward: torch-FF bauen, gegen SimPEG validieren (mit Plot)
    und Speed vergleichen (SimPEG CPU vs torch-FF GPU-Batch). """
    print("\n--- FORWARD-ONLY: exakter torch-FF (GPU) + Validierung + Speed ---")
    sim = build_simpeg_sim(thicknesses, times, src_location, rx_location,
                           radius_test, current_test)
    C = extract_forward_constants(sim, device,
                                  dtype=cfg.get("ff_dtype", "complex128"))
    print(f"  Konstanten: n_freq={C['freqs'].shape[0]}, "
          f"n_lambdas={C['lambs'].shape[0]}, n_times={C['As'].shape[0]}, "
          f"n_layer={C['thicknesses'].shape[0] + 1}, dtype={C['C0s'].dtype}")
    fwd_err = validate_forward(C, thicknesses, times, src_location,
                               rx_location, radius_test, current_test,
                               n_check=cfg["n_check_forward"], device=device,
                               out_prefix=os.path.join(
                                   run_dir, "ffnn_forward_validation"))
    # Speed: SimPEG (CPU, einzeln) vs torch-FF (GPU, Batch 32)
    np.random.seed(7)
    n_layer = len(thicknesses) + 1
    mods = 10 ** np.random.uniform(-4, 1, (32, n_layer))
    t0 = time.time()
    for i in range(8):
        sim.dpred(mods[i])
    t_sp = (time.time() - t0) / 8
    m_ln = torch.log(torch.as_tensor(mods, dtype=torch.float64, device=device))
    with torch.no_grad():
        ff_forward_torch(m_ln, C)  # warmup
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        ff_forward_torch(m_ln, C)
        if device == "cuda":
            torch.cuda.synchronize()
        t_ff = time.time() - t0
    print(f"  Speed: SimPEG {t_sp*1e3:.1f} ms/Modell (CPU) vs torch-FF "
          f"{t_ff*1e3:.2f} ms fuer Batch 32 (GPU)")
    summary = {"forward_only": True, "forward_max_rel_err": fwd_err,
               "simpeg_fwd_ms_per_model": t_sp * 1e3,
               "torch_ff_ms_batch32": t_ff * 1e3,
               "radius_m": radius_test, "current_A": current_test}
    with open(os.path.join(run_dir, "ffnn_forward_only.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  gespeichert: {os.path.join(run_dir, 'ffnn_forward_only.json')}")
    return summary


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Geraet: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    cfg = dict(CONFIG)
    m.apply_deterministic(cfg)
    mode = "DEV" if DEV_MODE else "FULL"
    # Benchmark-Geometrien: Liste von (R, I); Fallback = alte Einzel-Keys.
    # R wird auf 80 % des Trainingsbereichs geklemmt (wie bisher).
    geoms = cfg.get("test_geometries") or \
        [(cfg["radius_test"], cfg["current_test"])]
    rmax = 0.8 * cfg["radius"][1] if isinstance(cfg.get("radius"), (tuple, list)) \
        else float("inf")
    geoms = [(min(float(r), rmax), float(i)) for r, i in geoms]
    if any(r >= rmax - 1e-12 for r, _ in geoms) and np.isfinite(rmax):
        print(f"radius_test auf <= {rmax:.1f} m geklemmt (80 % von "
              f"{cfg['radius'][1]:.0f} m, innen im Trainingsbereich)")
    cfg["radius_test"], cfg["current_test"] = geoms[0]  # Fallback-Keys
    run_dir = m.make_run_dir()
    t0 = time.time()
    print("=" * 60)
    print(f"FFNN-Lauf ({mode}) - exakter torch-Forward + Adam-Schleife")
    print("=" * 60)

    n_layer = cfg["n_layer"]
    times = np.logspace(-5, np.log10(cfg["t_max_s"]), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    thicknesses = m.make_fixed_layer_mesh(
        z_multiplier=cfg["z_multiplier"], first_layer=cfg["first_layer"],
        z_max=cfg["z_max"])
    # Nur-Forward-Modus: --forward-only ueberspringt Datensatz/NN/Benchmark,
    # laeuft aber ueber ALLE Test-Geometrien
    if "--forward-only" in sys.argv:
        for r, i in geoms:
            run_forward_only(cfg, run_dir, device, thicknesses, times,
                             src_location, rx_location, r, i)
        return

    # --- Phase 1: Trainingsdaten (Cache -> kein SimPEG-Neulauf, wenn vorhanden)
    print(f"\n--- Phase 1: Datensatz ({cfg['n_samples']} Proben, Cache) ---")
    models, responses, radii, currents = m.generate_training_data_1d(
        n_samples=cfg["n_samples"], times=times,
        src_location=src_location, rx_location=rx_location,
        thicknesses=thicknesses, sigma_range=cfg["sigma_range"],
        radius=cfg["radius"], current=cfg["current"],
        n_workers=cfg["n_workers"], seed=cfg["seed"],
        output_file=os.path.join(run_dir, "tdem_ffnn_data.npz"),
        cache_json=m.training_cache_name(cfg["n_samples"], cfg["seed"],
                                        cfg["sigma_range"]),
        frac_realistic=cfg.get("frac_realistic_train", 0.0),
        frac_anomaly=cfg.get("frac_anomaly_train", 0.0),
        frac_jumpy=cfg.get("frac_jumpy_train", 0.0))

    # --- Phase 2: one-pass Inversions-NN (Warm-Start), 1 Mitglied
    print(f"\n--- Phase 2: one-pass NN (Warm-Start), {cfg['epochs']} Epochen ---")
    inv_model, losses, inv_norm, metrics = m.train_inversion_mlp(
        responses=responses, models=models, times=times,
        n_model_params=n_layer, n_time_channels=len(times),
        epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
        device=device, hidden_dims=cfg["inv_hidden_dims"],
        radii=radii, currents=currents, seed=cfg["seed"],
        split=tuple(cfg["split"]),
        train_noise=cfg["train_noise"], n_stacks_train=cfg["n_stacks_train"],
        noise_floor_k=cfg["noise_floor_k"], loss_type=cfg.get("loss_type", "mse"),
        checkpoint_file=os.path.join(run_dir, "tdem_inversion_checkpoint.pth"))
    torch.save(inv_model.state_dict(),
               os.path.join(run_dir, "inversion_mlp_final.pth"))
    print(f"  test-RMSE log10(sigma) = {metrics['test_rmse_log10_sigma']:.4f}")

    # --- Phase 3+4 PRO Test-Geometrie (FF-Konstanten C haengen von R/I ab!)
    # NN one-pass ist geometrie-unspecifisch (Features log10 R/I), daher nur 1x.
    benchmarks, fwd_errs = {}, {}
    for r, i in geoms:
        gkey = f"r{r:.1f}_i{i:.1f}"
        print(f"\n--- Phase 3+4: Geometrie R={r:.1f} m, I={i:.1f} A ---")
        sim = build_simpeg_sim(thicknesses, times, src_location, rx_location,
                              r, i)
        C = extract_forward_constants(sim, device,
                                    dtype=cfg.get("ff_dtype", "complex128"))
        print(f"  Konstanten: n_freq={C['freqs'].shape[0]}, "
              f"n_lambdas={C['lambs'].shape[0]}, n_times={C['As'].shape[0]}, "
              f"n_layer={C['thicknesses'].shape[0] + 1}, "
              f"dtype={C['C0s'].dtype}")
        fwd_err = validate_forward(
            C, thicknesses, times, src_location, rx_location, r, i,
            n_check=cfg["n_check_forward"], device=device,
            out_prefix=os.path.join(run_dir,
                                    f"ffnn_forward_validation_{gkey}"))
        fwd_errs[gkey] = fwd_err
        print("\n--- Phase 4: Benchmark (NN one-pass vs FFNN kalt/warm "
              "vs SimPEG) ---")
        benchmarks[gkey] = run_benchmark(
            cfg, C, inv_model, inv_norm, thicknesses, times,
            src_location, rx_location, r, i, device, run_dir)
        plot_benchmark(benchmarks[gkey], thicknesses, C, times, r, i, device,
                       os.path.join(run_dir, f"ffnn_{gkey}"),
                       n_stacks=cfg["n_stacks"],
                       focus=(cfg.get("focus_top_m", 0.0),
                              cfg.get("focus_bottom_m", 1e9)))

    first_key = f"r{geoms[0][0]:.1f}_i{geoms[0][1]:.1f}"
    summary = {
        "mode": mode, "config": {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in cfg.items()},
        "test_geometries": [[r, i] for r, i in geoms],
        "forward_validation_max_rel_err": fwd_errs,
        "inv_test_rmse_log10_sigma": metrics["test_rmse_log10_sigma"],
        "benchmarks": benchmarks,
        # abwaertskompatibel: "benchmark" = erste Geometrie
        "benchmark": benchmarks[first_key],
        "total_runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(run_dir, "ffnn_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"Ergebnisse: {os.path.join(run_dir, 'ffnn_results.json')} "
          f"(pro Geometrie: benchmarks['{first_key}'], ...)")
    print(f"\nGesamtlaufzeit: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
    # Figuren anzeigen, aber nur im interaktiven Betrieb (Spyder/inline);
    # beim normalen Skriptlauf (python main_FFNN_00.py) nicht blockieren
    import matplotlib
    _be = matplotlib.get_backend().lower()
    if "inline" in _be or "ipykernel" in _be or sys.flags.interactive:
        import matplotlib.pyplot as plt
        plt.show()
