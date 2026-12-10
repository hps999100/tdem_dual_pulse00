# -*- coding: utf-8 -*-
# =============================================================================
# TODO (noch NICHT programmiert):
# 1. xyz-Empfaengerpunkte: Messpunkte unabhaengig von der Quelle aufnehmbar
#    (Sender anfangs auf [0,0,0]), wie in SimPEG - d. h. rx_location als Liste
#    von xyz-Punkten statt nur ko-lokal [0,0,0.5]; mehrere Empfaenger je
#    Sondierung (Offset-Messungen) ins Surrogate/InvNet uebernehmen.
# 2. Dual-Pulse mit verringerter Stromstaerke: zweiter, schwaecherer Puls fuer
#    bessere Aufloesung in den oberen Bereichen (fruehe Zeiten); dazu
#    Puls-Parameter (z. B. zweiter Stromwert) als zusaetzliche Konditionierung
#    in Forward-NN und Inversions-NN.
# =============================================================================
"""
Created on Wed Sep 23 17:31:46 2026

@author: tonih
"""

# =============================================================================
# TDEM Surrogate-Modell - Code-Vorlagen (korrigierte Version)
# =============================================================================
# Dieses File enthaelt Vorlagen fuer alle drei Projektphasen:
#   Phase 1: Trainingsdatengenerierung mit SimPEG
#   Phase 2: Surrogate-Modell-Training mit PyTorch (Forward + Inversionsnetz)
#   Phase 3: Inversion (Surrogate-basiert und direkt per InvNet)
#
# Abhaengigkeiten:
#   pip install simpeg torch numpy scipy matplotlib
#
# Hardware: RTX 4070 Mobile (8 GB VRAM) oder Cloud-GPU
#
# Korrigierte Version mit folgenden Fixes:
#   - Klassenname TDEMSurrogateMLP (kein Leerzeichen)
#   - CircularLoop statt MagDipole fuer Simulation1DLayered
#   - use_inductive-Parameter entfernt (nicht in SimPEG API)
#   - Feste Schichtanzahl fuer einheitliche Modellgroesse
#   - Log-Parameterisierung in Inversion verhindert negative Leitfaehigkeit
# =============================================================================

import multiprocessing

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import matplotlib.pyplot as plt
from simpeg import maps
import simpeg.electromagnetics.time_domain as tdem

# =============================================================================
# HAUPT-EINSTELLUNGEN - ALLE WICHTIGEN SCHALTER UND HARDWARE-PARAMETER AN
# EINER STELLE. Darunter folgen DEV_CONFIG / FULL_CONFIG (Lauf-Parameter).
# =============================================================================

# --- Modus -------------------------------------------------------------------
# DEV_MODE = True  -> DEV_CONFIG (Schnelltest, Iterieren beim Entwickeln)
# DEV_MODE = False -> FULL_CONFIG (Produktionslauf)
DEV_MODE = True

# Klassische SimPEG-Referenz-Inversion (nur wenige Testfaelle am Ende,
# minutenlang). Fallback-Wert; in DEV_CONFIG/FULL_CONFIG ueber den Key
# "klassische_inversion" steuerbar (DEV: False = Lauf ganz ohne SimPEG).
KLASSISCHE_INVERSION = True

# --- Empfaenger (Rauschmodell) ------------------------------------------------
# FGM3D/75: 20 pT/sqrt(Hz). Cut-off: Standardversion 2 kHz, verwendete
# Geraeteversion 4 kHz. Wirkt auf die Fruehzeit-Kanaele (hoehe Bandbreite
# = mehr Rauschen, aber auch schnelleres Signal).
SENSOR_BW_HZ = 4000.0

# --- Sendeschleife / Turn-off (Totzeit-Schaetzung) ----------------------------
# Ramp-off ueber TVS + Parallelwiderstand: Beim Oeffnen des Schalters klemmt
# die TVS die induktive Spitze (~300 V), danach klingt der Schleifenstrom
# exponentiell ueber den Parallelwiderstand ab. Kanaele frueher als t_excl
# werden in der Inversion ausgeschlossen (Surrogate ist auf idealen
# Step-off trainiert).
# HINWEIS: LOOP_WIRE_RADIUS_M ist der DRAHTRADIUS (Querschnitt der Leitung),
# NICHT der Schleifenradius! Schleifenradius und -strom stehen in den
# CONFIGs unten ("radius", "current", z. B. 10-100 m).
LOOP_WIRE_RADIUS_M = 0.001        # Drahtradius (m); 1 mm ~ 3.1 mm^2 Kupferquerschnitt
LOOP_N_TURNS = 1                  # Windungszahl der Sendeschleife
TVS_CLAMP_VOLTAGE = 300.0         # Klemmspannung der TVS (V) - Spitze im Scope
R_PARALLEL_OHM = 2200.0           # Parallelwiderstand zur Schleife (Ohm, 2k2)
COPPER_RESISTIVITY_OHM_M = 1.68e-8  # Kupfer; nur fuer R_loop (gegen 2k2 klein)
MU_0 = 4.0e-7 * np.pi              # magnetische Feldkonstante


# =============================================================================
# LAUF-PARAMETER: DEV_CONFIG (DEV_MODE=True) / FULL_CONFIG (DEV_MODE=False)
# =============================================================================
# Geschaetzte Laufzeiten auf RTX 4070 Mobile (8 GB):
#   DEV_MODE  (500 Proben):  wenige Minuten
#   FULL_MODE (10000 Proben): ca. 2-4 h
#
# Hinweise zum Tuning:
#   - Surrogate-Test-RMSE (log10, Hold-out) unter 0.05 = brauchbar
#   - Bei konstantem Inversionsergebnis: mehr Proben/Epochen oder groesseres MLP
#   - Regularisierungsgewicht senken (0.001), wenn Kontraste zu stark geglaettet
# =============================================================================


# --- Parameter fuer DEV_MODE (Schnelltest, Iterieren beim Entwickeln) -------
# Anlagenkonfiguration: radius/current als BEREICH (min, max) -> das
# Surrogate wird konditioniert trainiert (je Probe log-uniform gezogen)
# und ist fuer alle Werte im Bereich einsetzbar. Skalar = fix (klassisch).
#   Zeiten 1e-5 bis 20e-3 s
DEV_CONFIG = {
    # Phase 0: Schichtraster (fix)
    "z_multiplier": 1.5,                     # Dicken-Wachstumsfaktor
    "first_layer": 1.0,                      # Dicke 1. Schicht (m)
    "z_max": 258.0,                          # max. Tiefe (m) -> 12 Schichten
    "n_layer": 13,                           # 12 Rasterschichten + Halbraum

    # Phase 1: Datengenerierung
    "n_samples": 500,                        # Trainingsproben (DEV: klein fuer schnelles Testen)
    "n_times": 25,                           # Zeitkanaele 1e-5 bis 20e-3 s
    "sigma_range": (1e-3, 10.0),             # Leitfaehigkeit S/m (log-uniform)
    "n_workers": None,                       # CPU-Kerne (None = automatisch)
    # Reproduzierbarkeit + Data Partitioning:
    "seed": 42,                              # Seed fuer Datengenerierung
                                             # und Learning/Val/Test-Split
    "split": (0.6, 0.2, 0.2),                # Learning / Validation / Testing
    "radius": (10.0, 100.0),                 # Schleifenradius-Bereich in m
                                             # (konditioniert; Skalar = fix)
    "current": (1.0, 20.0),                  # Sendestrom-Bereich in A
    "radius_test": 50.0,                     # Geometrie fuer die Phase-3-
    "current_test": 5.0,                     # Tests (Skalar, im Bereich)

    # Phase 2: Surrogate-Training
    "hidden_dims": [256, 512, 512, 256],          # MLP-Architektur (Forward)
    "epochs": 250,                           # Trainingsepochen
    "batch_size": 128,                        # Batch-Groesse
    "lr": 1e-3,                              # Lernrate
    "train_inversion_net": True,             # End-to-End-InvNet mittrainieren
    "inv_hidden_dims": [512, 512, 256],      # Architektur Inversionsnetz

    # Phase 3: Inversion / Multi-Test
    "n_stacks": 1024,                        # Stackings pro Sondierung
                                             # (Feldfall; Rauschen sinkt
                                             #  mit sqrt(n_stacks))
    "n_restarts": 1,                        # Multi-Start-Inversionen je
                                             # Station/Modell (1 = klassisch)
    "n_iterations": 500,                     # Inversions-Iterationen
    "inv_lr": 0.05,                          # Lernrate der Inversion
    "reg_weight": 0.001,                     # Tikhonov-Gewicht

    # Phase-3-Testmodell: tiefes Floez fuer Abbildung/Inversion
    "test_floez_z_top": 60.0,                # Oberkante Floez (m)
    "test_floez_thickness": 1.0,             # Maechtigkeit (m)
    "test_floez_sigma": 1.0,                 # Leitfaehigkeit Floez (S/m)
    "test_floez_sigma_bg": 0.01,             # Nebengestein (S/m)

    # Benchmark-Extras (schnell, schaltbar)
    "benchmark_noise": True,                 # Benchmark-Kurven mit FGM3D-Rauschen
    "speed_benchmark": True,                 # SimPEG-vs-Surrogate Speed-Vergleich
    "n_benchmark_models": 1,                 # Modelle im Speed-Benchmark

    # Phase 3D: Referenz-Inversion (SimPEG)
    "klassische_inversion": False,           # False = SimPEG-Referenz aus
                                             # (spart Minuten pro Lauf)
    "n_reference_models": 3,                 # SimPEG nur fuer wenige
                                             # Testfaelle am Ende (Phase 3E)
    "max_iter_simpeg": 150,                  # Iterationen der klassischen
                                             # Referenz-Inversion; sollte
                                             # bis zum TargetMisfit oder
                                             # Konvergenz laufen, nicht
                                             # ans Limit (STOP!-Grund im
                                             # Log pruefen)
}


# --- Parameter fuer FULL_MODE (Produktionslauf) ------------------------------
FULL_CONFIG = {
    # Phase 0: Schichtraster (fix)
    "z_multiplier": 1.5,
    "first_layer": 1.0,
    "z_max": 258.0,
    "n_layer": 13,

    # Phase 1: Datengenerierung
    "n_samples": 100000,
    "n_times": 25,
    "sigma_range": (1e-3, 10.0),
    "n_workers": None,
    "seed": 42,                              # Seed Datengenerierung + Split
    "split": (0.6, 0.2, 0.2),                # Learning / Validation / Testing
    "radius": (10.0, 100.0),                 # konditioniert (Bereich)
    "current": (1.0, 20.0),
    "radius_test": 20.0,                     # Geometrie fuer die Phase-3-
    "current_test": 5.0,                     # Tests (Skalar, im Bereich)

    # Phase 2: Surrogate-Training
    "hidden_dims": [256, 512, 512, 256],
    "epochs": 300,
    "batch_size": 128,
    "lr": 1e-3,
    "train_inversion_net": True,
    "inv_hidden_dims": [512, 512, 256],

    # Phase 3: Inversion / Multi-Test
    "n_stacks": 1024,                        # wie DEV-validiert (Feldfall)
    "n_restarts": 1,                         # Multi-Start-Inversionen je
                                             # Station/Modell. 1 = klassisch
                                             # (schnell, Zweck des Surrogates:
                                             # rasche Uebersicht). >1 nur fuer
                                             # Berichtslaeufe mit Unsicherheits-
                                             # band (ens_median/p16/p84)

    "n_iterations": 500,
    "inv_lr": 0.05,
    "reg_weight": 0.001,                     # Tikhonov-Gewicht

    # Phase-3-Testmodell: tiefes Floez fuer Abbildung/Inversion
    "test_floez_z_top": 60.0,
    "test_floez_thickness": 1.0,
    "test_floez_sigma": 1.0,
    "test_floez_sigma_bg": 0.01,
    "benchmark_noise": True,
    "speed_benchmark": True,
    "n_benchmark_models": 3,

    # Phase 3D: Referenz-Inversion (SimPEG)
    "klassische_inversion": True,            # True = Referenz-Inversion mit
                                             # SimPEG im Produktionslauf
    "n_reference_models": 3,                 # SimPEG nur fuer wenige
                                             # Testfaelle am Ende (Phase 3E)
    "max_iter_simpeg": 150,                  # s. DEV_CONFIG-Kommentar
}


CONFIG = DEV_CONFIG if DEV_MODE else FULL_CONFIG


# =============================================================================
# PHASE 1A: 1D-TDEM-Forward-Modellierung mit SimPEG
# =============================================================================
# Quelle: SimPEG Tutorials (docs.simpeg.xyz)
# Zweck: Generierung von Trainingsdaten fuer 1D-Surrogate-Modelle
# Ausfuehrbar auf: RTX 4070 Mobile (lokal)
# =============================================================================

def make_fixed_layer_mesh(z_multiplier=1.5, first_layer=1.0, z_max=258.0):
    """Erzeugt ein festes Schichtraster fuer die Inversion (Standard bei TDEM).

    Schichtdicken wachsen geometrisch: 1. Schicht first_layer dick,
    jede weitere z_multiplier mal so dick wie die vorige.
    Die 12. Schicht ist endlich; darunter folgt der Halbraum (13. Parameter).

    Bei z_multiplier=1.5, first_layer=1.0, z_max=258:
        Grenzen [m]: 1.0, 2.5, 4.75, 8.13, 13.19, 20.78, 32.17, 49.26,
                    74.89, 113.34, 171.01, 257.51
        -> 12 endliche Schichten + Halbraum = 13 Leitfaehigkeiten

    Rueckgabe:
        thicknesses: Array der 12 endlichen Schichtdicken
    """
    boundaries = [0.0]
    t = first_layer
    while boundaries[-1] + t <= z_max:
        boundaries.append(boundaries[-1] + t)
        t *= z_multiplier
    thicknesses = np.diff(boundaries)
    return thicknesses


def generate_random_1d_model(n_layer,
                              sigma_range=(1e-3, 10.0)):
    """Generiert ein zufaelliges Leitfaehigkeitsmodell auf festem Raster.

    Die Schichtdicken kommen NICHT als Parameter - sie sind durch das
    feste Schichtraster (make_fixed_layer_mesh) fuer alle Modelle gleich.

    Parameter:
        n_layer: Anzahl Schichten (aus make_fixed_layer_mesh)
        sigma_range: (min, max) Leitfaehigkeit in S/m (log-uniform)

    Rueckgabe:
        sigma_model: Array der Leitfaehigkeiten pro Schicht (n_layer Werte)
    """
    sigma_model = 10 ** np.random.uniform(
        np.log10(sigma_range[0]), np.log10(sigma_range[1]), n_layer
    )
    return sigma_model


def loop_inductance(radius_m, wire_radius_m=LOOP_WIRE_RADIUS_M,
                    n_turns=LOOP_N_TURNS):
    """Induktivitaet einer kreisfoermigen Sendeschleife (Henry).

    Einturnig: L = mu0 * a * (ln(8a/r_w) - 2). Mehrturnig naehert sich
    L ~ n_turns^2 * L_einturnig (enge Kopplung der Windungen).
    """
    l_single = MU_0 * radius_m * (np.log(8.0 * radius_m / wire_radius_m)
                                  - 2.0)
    return l_single * n_turns ** 2


def loop_resistance(radius_m, wire_radius_m=LOOP_WIRE_RADIUS_M,
                    n_turns=LOOP_N_TURNS):
    """Ohm'scher Widerstand der Sendeschleife (Kupferdraht, rund)."""
    wire_length = 2.0 * np.pi * radius_m * n_turns
    cross_section = np.pi * wire_radius_m ** 2
    return COPPER_RESISTIVITY_OHM_M * wire_length / cross_section


def turnoff_exclusion_time(radius_m, current_a,
                           clamp_voltage=TVS_CLAMP_VOLTAGE,
                           r_parallel=R_PARALLEL_OHM,
                           wire_radius_m=LOOP_WIRE_RADIUS_M,
                           n_turns=LOOP_N_TURNS,
                           residual_fraction=0.01):
    """Totzeit nach dem Ramp-off: auszuschliessende Fruehzeit (Sekunden).

    Zwei Phasen beim Abschalten (Schleife L, R_loop; TVS klemmt auf V_c;
    Parallelwiderstand R_p):
      1. Klempphase (TVS leitend): Strom faellt von I0 auf
         I* = V_c/R_p (danach sperrt die TVS), mit
         L*dI/dt = -(V_c + R_loop*I) geloest:
             t_clamp = (L/R_loop) * ln((V_c + R_loop*I0)
                                       / (V_c + R_loop*I*))
      2. Exponentialer Abfall ueber R_loop + R_p mit tau = L/(R_loop+R_p)
         bis auf residual_fraction von I*:
             t_tail = tau * ln(1/residual_fraction)

    Rueckgabe:
        dict mit L, R_loop, tau, i_star, t_clamp, t_excl (= t_clamp+t_tail),
        alle Zeiten in Sekunden. Faustformel: t_excl ~ L*I0/V_c, da
        tau << t_clamp (Totzeit wird von der Klempphase dominiert).
    """
    L = loop_inductance(radius_m, wire_radius_m, n_turns)
    R_loop = loop_resistance(radius_m, wire_radius_m, n_turns)
    tau = L / (R_loop + r_parallel)
    i_star = clamp_voltage / r_parallel
    if current_a > i_star and R_loop > 0.0:
        t_clamp = (L / R_loop) * np.log(
            (clamp_voltage + R_loop * current_a)
            / (clamp_voltage + R_loop * i_star)
        )
    else:
        t_clamp = 0.0
    t_excl = t_clamp + tau * np.log(1.0 / residual_fraction)
    return {"L": L, "R_loop": R_loop, "tau": tau, "i_star": i_star,
            "t_clamp": t_clamp, "t_excl": t_excl}


def run_1d_tdem_forward(thicknesses, sigma_model, times,
                         src_location, rx_location,
                         radius=56.4, current=10.0):
    """Fuehrt eine 1D-TDEM-Vorwaertsmodellierung mit SimPEG durch.

    Parameter:
        thicknesses: Schichtdicken (n_layer - 1 Werte)
        sigma_model: Leitfaehigkeiten pro Schicht (n_layer Werte)
        times: Zeitkanaele in Sekunden
        src_location: Quellposition [x, y, z]
        rx_location: Empfaengerposition [x, y, z]
        radius: Schleifenradius in m (flaechengleiches Kreis-Equivalent)
        current: Sendestrom in A

    Rueckgabe:
        dpred: Vorhergesagte EM-Antwort (dB/dt) pro Zeitkanal
    """
    # Step-off Wellenform
    waveform = tdem.sources.StepOffWaveform(off_time=0.0)

    # Empfaenger (dB/dt z-Komponente)
    # use_inductive ist KEIN gueltiger Parameter und wurde entfernt
    rx_list = [
        tdem.receivers.PointMagneticFluxTimeDerivative(
            rx_location, times, orientation="z"
        )
    ]

    # Quelle: CircularLoop (nicht MagDipole) fuer Simulation1DLayered
    # MagDipole ist nur fuer 3D-Simulationen gueltig
    src_list = [
        tdem.sources.CircularLoop(
            receiver_list=rx_list,
            location=src_location,
            waveform=waveform,
            radius=radius,
            current=current,
        )
    ]

    # Survey
    survey = tdem.Survey(src_list)

    # Mapping
    model_mapping = maps.IdentityMap(nP=len(sigma_model))

    # Simulation
    simulation = tdem.Simulation1DLayered(
        survey=survey,
        thicknesses=thicknesses,
        sigmaMap=model_mapping,
    )

    # Vorwaertsmodellierung
    dpred = simulation.dpred(sigma_model)
    return dpred


# --- Worker fuer Multi-Core-Datengenerierung (Modulebene, Windows-sicher) ---
_WORKER_ARGS = None


def _forward_worker(args):
    """Berechnet einen Block von Vorwaertsmodellierungen in einem Worker-Prozess.

    Wird von multiprocessing.Pool aufgerufen; alle noetigen Parameter
    kommen ueber args (Global _WORKER_ARGS wird von jedem Worker gesetzt).

    Trainingsmodelle: NUR zufaelliger Untergrund - alle Schichten
    unabhaengig log-uniform aus sigma_range (generate_random_1d_model).

    radius/current: wenn als Bereich (min, max) gegeben, wird JE PROBE
    ein Radius/Strom log-uniform gezogen (parametrisiertes Surrogate);
    bei einem Skalar bleibt der Wert fix.
    """
    import numpy as _np

    idx_block, seed = args
    if _WORKER_ARGS is None:
        raise RuntimeError("Worker-Argumente nicht initialisiert")
    (thicknesses, times, src_location, rx_location,
     sigma_range, radius_arg, current_arg, n_layer, block_size) = _WORKER_ARGS

    def _draw(param, rng):
        """Skalar -> fix; Tupel -> log-uniform aus dem Bereich."""
        if isinstance(param, (tuple, list)):
            return 10 ** rng.uniform(_np.log10(param[0]),
                                     _np.log10(param[1]))
        return float(param)

    # Jeder Worker hat eigenen Zufallsgenerator (reproduzierbar)
    rng = _np.random.default_rng(seed)

    models_block = []
    responses_block = []
    radii_block = []
    currents_block = []
    for _ in range(block_size):
        sigma_model = generate_random_1d_model(n_layer, sigma_range)
        radius = _draw(radius_arg, rng)
        current = _draw(current_arg, rng)
        try:
            dpred = run_1d_tdem_forward(
                thicknesses, sigma_model, times,
                src_location, rx_location,
                radius=radius, current=current
            )
            if _np.all(_np.isfinite(dpred)) and _np.all(_np.abs(dpred) > 0):
                models_block.append(sigma_model)
                responses_block.append(dpred)
                radii_block.append(radius)
                currents_block.append(current)
        except Exception:
            continue
    return models_block, responses_block, radii_block, currents_block


def _init_worker(worker_args):
    """Initialisiert globale Parameter in jedem Worker-Prozess."""
    global _WORKER_ARGS
    _WORKER_ARGS = worker_args


def generate_training_data_1d(n_samples, times, src_location, rx_location,
                               thicknesses,
                               sigma_range=(1e-3, 10.0),
                               radius=20.0, current=5.0,
                               n_workers=None, seed=42,
                               output_file="tdem_1d_training_data.npz",
                               cache_json=None):
    """Generiert einen 1D-Trainingsdatensatz auf festem Raster (multi-core).

    Trainingsmodelle: NUR zufaelliger Untergrund - jede Schicht unabhaengig
    log-uniform aus sigma_range (z. B. 0.001-10 S/m).

    Parameter:
        n_samples: Anzahl der Proben
        times: Zeitkanaele
        src_location: Quellposition
        rx_location: Empfaengerposition
        thicknesses: Feste Schichtdicken aus make_fixed_layer_mesh
        sigma_range: (min, max) Leitfaehigkeit in S/m (log-uniform)
        radius: Schleifenradius in m - Skalar (fix) ODER (min, max) fuer
            log-uniform je Probe (parametrisiertes Surrogate)
        current: Sendestrom in A - Skalar ODER (min, max)
        n_workers: Anzahl CPU-Kerne (None = automatisch, max. logische Kerne)
        seed: Seed fuer die reproduzierbare Datengenerierung
        output_file: Dateiname fuer Speicherung (.npz)
        cache_json: optionaler Pfad zu einer JSON-Cache-Datei; existiert sie,
            wird der Datensatz daraus geladen statt neu via SimPEG generiert
            (spart Minuten pro Lauf); beim Generieren wird sie zusaetzlich
            geschrieben

    Rueckgabe:
        models, responses, radii, currents: Arrays; radii/currents enthalten
        den je Probe verwendeten Radius/Strom (bei fester Konfiguration
        konstante Arrays). Speichert zusaetzlich alles als .npz-Datei
    """
    import json
    import os

    # JSON-Cache: vorhandene Daten laden statt neu via SimPEG generieren
    if cache_json is not None and os.path.exists(cache_json):
        with open(cache_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        print(f"Datensatz aus JSON-Cache geladen: {cache_json} "
              f"({len(d['models'])} Proben)")
        return (np.array(d["models"]), np.array(d["responses"]),
                np.array(d["radii"]), np.array(d["currents"]))

    import multiprocessing as mp

    n_layer = len(thicknesses) + 1  # Rasterschichten + Halbraum

    if n_workers is None:
        n_workers = max(1, os.cpu_count() - 1)  # 1 Kern fuer System frei

    # Spawn-sicher: Worker-Funktionen muessen aus einer echten Datei
    # importierbar sein. Laeuft das Skript nicht als gespeicherte Datei
    # (Konsole / unsaved Spyder-Zelle: __main__ ohne __file__), schlaegt
    # multiprocessing.spawn fehl -> automatisch seriell weiterrechnen.
    import sys
    if getattr(sys.modules.get("__main__"), "__file__", None) is None:
        if n_workers != 1:
            print("Hinweis: Skript laeuft nicht als gespeicherte Datei "
                  "(__main__ ohne __file__) - spawn-Multiprocessing nicht "
                  "moeglich, rechne seriell (n_workers=1). Zum Beschleunigen: "
                  "Datei speichern und als 'python main_clean_00.py' starten.")
        n_workers = 1

    # Bloecke bilden: grob 50 Bloecke pro Worker fuer gleichmaessige Last
    n_blocks = max(n_workers * 50, 100)
    block_size = int(np.ceil(n_samples / n_blocks))
    actual_blocks = int(np.ceil(n_samples / block_size))

    worker_args = (thicknesses, times, src_location, rx_location,
                   sigma_range, radius, current, n_layer, block_size)

    seeds = np.random.SeedSequence(seed).spawn(actual_blocks)
    block_args = [(i, int(s.generate_state(1)[0])) for i, s in enumerate(seeds)]

    print(f"Datengenerierung: {n_samples} Proben (nur zufaelliger Untergrund "
          f"{sigma_range[0]}-{sigma_range[1]} S/m, seed={seed}) auf "
          f"{n_workers} Worker-Prozessen ({actual_blocks} Bloecke)")

    if n_workers <= 1:
        _init_worker(worker_args)
        results = [_forward_worker(ba) for ba in block_args]
    else:
        ctx = mp.get_context("spawn")  # Windows/pytest-sicher
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(worker_args,),
        ) as pool:
            results = pool.map(_forward_worker, block_args)

    all_models = []
    all_responses = []
    all_radii = []
    all_currents = []
    for models_block, responses_block, radii_block, currents_block in results:
        all_models.extend(models_block)
        all_responses.extend(responses_block)
        all_radii.extend(radii_block)
        all_currents.extend(currents_block)

    # Auf Zielanzahl kuerzen (Bloecke koennen mehr liefern)
    all_models = np.array(all_models[:n_samples])
    all_responses = np.array(all_responses[:n_samples])
    all_radii = np.array(all_radii[:n_samples])
    all_currents = np.array(all_currents[:n_samples])

    np.savez(output_file,
             models=all_models,
             responses=all_responses,
             radii=all_radii,
             currents=all_currents,
             thicknesses=thicknesses,
             times=times)
    print(f"Datensatz gespeichert: {len(all_models)} Proben in {output_file}")
    if cache_json is not None:
        os.makedirs(os.path.dirname(cache_json) or ".", exist_ok=True)
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump({
                "models": all_models.tolist(),
                "responses": all_responses.tolist(),
                "radii": all_radii.tolist(),
                "currents": all_currents.tolist(),
                "thicknesses": np.asarray(thicknesses).tolist(),
                "times": np.asarray(times).tolist(),
            }, f)
        print(f"Datensatz zusaetzlich als JSON-Cache: {cache_json}")
    return all_models, all_responses, all_radii, all_currents


# =============================================================================
# PHASE 2A: Forward-NN (eigenes Netz #1)
# =============================================================================
# Zweck: Surrogate fuer 1D-TDEM-Vorwaertsmodellierung (sigma -> dB/dt).
# Wird NUR offline gebraucht (Aufbau/Validierung des Inversions-NNs);
# im Feld laeuft nur das Inversions-NN (Phase 2D).
# Getestet gegen SimPEG-Forward: die Hold-out-Testdaten (20 %) sind echte
# SimPEG-Forward-Antworten -> Test-RMSE ist direkt der Vergleich zu SimPEG.
# Input:  Leitfaehigkeitsmodell (sigma_model, log10-transformiert)
# Output: EM-Antwort (dB/dt pro Zeitkanal, log10-transformiert)
# Hardware: RTX 4070 Mobile (8 GB VRAM) - vollstaendig ausreichend
# =============================================================================

class TDEMSurrogateMLP(nn.Module):
    """Multilayer-Perceptron als Surrogate-Modell fuer 1D-TDEM-Forward.

    Input:  Leitfaehigkeitsmodell (log10-transformiert) plus optional
            2 Konditionierungseingaben (log10 Radius, log10 Strom),
            jeweils wie die Modellparameter normalisiert
    Output: EM-Antwort (log10-transformiert)
    """

    def __init__(self, n_model_params, n_time_channels,
                 hidden_dims=[256, 512, 512, 256], n_cond=2):
        super().__init__()
        self.n_cond = n_cond
        layers = []
        in_dim = n_model_params + n_cond
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.1),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_time_channels))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TDEMDataset(Dataset):
    """PyTorch Dataset fuer TDEM-Trainingsdaten auf festem Schichtraster.

    Eingabe: log10(sigma) je Schicht (z-Score-normalisiert)
    Ziel:    log10(|dB/dt|) je Zeitkanal (z-Score-normalisiert)

    Die Schichtdicken sind NICHT Teil der Eingabe - sie sind durch das
    feste Schichtraster (make_fixed_layer_mesh) fuer alle Modelle gleich.
    """

    def __init__(self, models, responses,
                 x_stats=None, y_stats=None):
        """Parameter:
            models: Leitfaehigkeiten (n_samples, n_layer), linearer Raum
            responses: Antworten (n_samples, n_times), linearer Raum
            x_stats, y_stats: optional vorgegebene Normalisierungsparameter
        """
        x = np.log10(models)
        y = np.log10(np.abs(responses) + 1e-30)

        if x_stats is None:
            self.mu_x, self.std_x = x.mean(axis=0), x.std(axis=0) + 1e-12
        else:
            self.mu_x, self.std_x = x_stats
        if y_stats is None:
            self.mu_y, self.std_y = y.mean(axis=0), y.std(axis=0) + 1e-12
        else:
            self.mu_y, self.std_y = y_stats

        self.x = (x - self.mu_x) / self.std_x
        self.y = (y - self.mu_y) / self.std_y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.x[idx]), torch.FloatTensor(self.y[idx])


def save_checkpoint(model, optimizer, scheduler, epoch, train_losses,
                    checkpoint_file="tdem_surrogate_checkpoint.pth"):
    """Speichert einen vollstaendigen Trainings-Checkpoint zum Fortsetzen.

    Enthaelt Modellgewichte, Optimizer- und Scheduler-Zustand sowie die
    bisherige Epochennummer und den Loss-Verlauf, sodass das Training
    exakt an derselben Stelle fortgesetzt werden kann.
    """
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "train_losses": train_losses,
    }, checkpoint_file)
    print(f"Checkpoint gespeichert: {checkpoint_file} (Epoche {epoch})")


def load_checkpoint(checkpoint_file, model, optimizer=None, scheduler=None,
                    device="cuda"):
    """Laedt einen Checkpoint und gibt die Startepode zurueck.

    Parameter:
        checkpoint_file: Pfad zur .pth-Datei
        model: TDEMSurrogateMLP-Instanz (Architektur muss identisch sein)
        optimizer: Optional, wird mit gespeichertem Zustand ueberschrieben
        scheduler: Optional, wird mit gespeichertem Zustand ueberschrieben
        device: "cuda" oder "cpu"

    Rueckgabe:
        (model, optimizer, scheduler, start_epoch, train_losses)
    """
    ckpt = torch.load(checkpoint_file, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    start_epoch = ckpt["epoch"] + 1
    train_losses = ckpt.get("train_losses", [])
    print(f"Checkpoint geladen: {checkpoint_file} "
          f"(weiter ab Epoche {start_epoch})")
    return model, optimizer, scheduler, start_epoch, train_losses


def train_surrogate_mlp(models, responses, n_model_params, n_time_channels,
                         times=None,
                         epochs=200, batch_size=64, lr=1e-3, device="cuda",
                         hidden_dims=[256, 512, 512, 256],
                         radii=None, currents=None,
                         seed=42, split=(0.6, 0.2, 0.2),
                         resume_file=None,
                         checkpoint_every=25,
                         checkpoint_file="tdem_surrogate_checkpoint.pth"):
    """Trainiert das 1D-Surrogate-MLP mit Data Partitioning.

    Parameter:
        models: Modelle (n_samples, n_model_params), linearer Raum
        responses: Antworten (n_samples, n_time_channels), linearer Raum
        n_model_params, n_time_channels: Dimensionen
        epochs, batch_size, lr, device, hidden_dims: wie bisher
        radii, currents: Optional (n_samples,) Arrays - Konditionierung
            (parametrisiertes Surrogate)
        seed: Seed fuer den reproduzierbaren Learning/Val/Test-Split
        split: (f_learn, f_val, f_test), Summe 1.0, z. B. (0.6, 0.2, 0.2)
        resume_file, checkpoint_every, checkpoint_file: wie bisher

    Rueckgabe:
        model, train_losses, norm_stats, metrics
        metrics enthaelt val_losses, best_epoch/best_val_loss (Best-Epoch
        nach Validation) und RMSE (log10-Raum) auf Learning-, Validation-
        und Testset - das Test-RMSE ist der echte Hold-out-Wert.
    """
    import copy

    conditioned = radii is not None and currents is not None
    if conditioned:
        # Eingabematrix im LINEAREN Raum: sigma | radius | current.
        # TDEMDataset wendet selbst log10 an - auch auf die
        # Konditionierungsspalten, was genau gewuenscht ist.
        x_raw = np.hstack([
            models,
            np.asarray(radii, dtype=np.float64)[:, None],
            np.asarray(currents, dtype=np.float64)[:, None],
        ])
        n_cond = 2
    else:
        x_raw = models
        n_cond = 0

    dataset = TDEMDataset(x_raw, responses)

    # Normalisierungsparameter fuer spaetere Anwendung aufbewahren
    if conditioned:
        norm_stats = {
            "mu_x": dataset.mu_x[:-2], "std_x": dataset.std_x[:-2],
            "mu_cond": dataset.mu_x[-2:], "std_cond": dataset.std_x[-2:],
            "mu_y": dataset.mu_y, "std_y": dataset.std_y,
        }
    else:
        norm_stats = {
            "mu_x": dataset.mu_x, "std_x": dataset.std_x,
            "mu_y": dataset.mu_y, "std_y": dataset.std_y,
        }

    # Kompletten Datensatz als Tensoren auf die GPU legen (klein genug).
    x_all = torch.FloatTensor(dataset.x).to(device)
    y_all = torch.FloatTensor(dataset.y).to(device)
    n_total = x_all.shape[0]

    # --- Data Partitioning: Learning / Validation / Testing ---
    f_learn, f_val, f_test = split
    assert abs(f_learn + f_val + f_test - 1.0) < 1e-9, \
        "split muss sich zu 1.0 summieren"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_learn = int(f_learn * n_total)
    n_val = int(f_val * n_total)
    idx_learn = torch.as_tensor(perm[:n_learn], device=device)
    idx_val = torch.as_tensor(perm[n_learn:n_learn + n_val], device=device)
    idx_test = torch.as_tensor(perm[n_learn + n_val:], device=device)
    x_learn, y_learn = x_all[idx_learn], y_all[idx_learn]
    x_val, y_val = x_all[idx_val], y_all[idx_val]
    x_test, y_test = x_all[idx_test], y_all[idx_test]
    print(f"Split (seed={seed}): learning {len(idx_learn)} / "
          f"validation {len(idx_val)} / testing {len(idx_test)}")

    model = TDEMSurrogateMLP(n_model_params, n_time_channels,
                             hidden_dims=hidden_dims,
                             n_cond=n_cond).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.MSELoss()

    # Mixed Precision fuer VRAM-Ersparnis
    scaler = GradScaler("cuda")

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    model.train()

    # Fortsetzen eines abgebrochenen Trainings
    start_epoch = 0
    if resume_file is not None:
        _, _, _, start_epoch, train_losses = load_checkpoint(
            resume_file, model, optimizer, scheduler, device=device
        )
        model.train()
        if start_epoch >= epochs:
            print("Checkpoint liegt bereits hinter der Zielepoche - "
                  "epochs erhoehen, um weiterzutrainieren.")

    for epoch in range(start_epoch, epochs):
        epoch_loss = 0.0
        # Zufaellige Batch-Indizes auf dem LEARNING-Split
        perm_b = torch.randperm(len(idx_learn), device=device)
        n_batches = (len(idx_learn) + batch_size - 1) // batch_size
        for batch_idx in range(n_batches):
            idx = perm_b[batch_idx * batch_size:(batch_idx + 1) * batch_size]
            model_input = x_learn[idx]
            target = y_learn[idx]

            optimizer.zero_grad()
            with autocast("cuda"):
                prediction = model(model_input)
                loss = criterion(prediction, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)

        # Validation-Loss auf dem Hold-out-Validation-Split
        # (Best-Epoch-Auswahl; kein Training auf diesen Daten)
        model.eval()
        with torch.no_grad():
            with autocast("cuda"):
                val_loss = criterion(model(x_val), y_val).item() \
                    if len(idx_val) > 0 else float("nan")
        model.train()
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6e} - "
                  f"Val: {val_loss:.6e} - "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # Periodischer Checkpoint (Absturzsicherung, Fortsetzen moeglich)
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == epochs:
            save_checkpoint(model, optimizer, scheduler, epoch,
                            train_losses, checkpoint_file)

    # Bestes Modell nach Validation-Loss laden
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- RMSE (log10-Raum) je Partition; Testset = echter Hold-out-Wert ---
    def _rmse_log10(x_part, idx_part):
        model.eval()
        with torch.no_grad():
            with autocast("cuda"):
                pred = model(x_part)
        pred_log = (pred.cpu().numpy() * norm_stats["std_y"]
                    + norm_stats["mu_y"])
        true_log = np.log10(
            np.abs(responses[idx_part.cpu().numpy()]) + 1e-30)
        return float(np.sqrt(np.mean((pred_log - true_log) ** 2)))

    metrics = {
        "seed": seed,
        "split": [f_learn, f_val, f_test],
        "n_learn": int(len(idx_learn)),
        "n_val": int(len(idx_val)),
        "n_test": int(len(idx_test)),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_losses": val_losses,
        "train_rmse_log10": _rmse_log10(x_learn, idx_learn),
        "val_rmse_log10": _rmse_log10(x_val, idx_val),
        "test_rmse_log10": _rmse_log10(x_test, idx_test),
    }
    print(f"RMSE log10: learning {metrics['train_rmse_log10']:.4f} | "
          f"validation {metrics['val_rmse_log10']:.4f} | "
          f"testing {metrics['test_rmse_log10']:.4f} "
          f"(best epoch {best_epoch + 1})")

    # RMSE pro Zeitkanal auf dem Testset (zeigt schwache Kanaele, z. B. Totzeit)
    model.eval()
    with torch.no_grad():
        with autocast("cuda"):
            pred_test = model(x_test)
    pred_log_t = (pred_test.cpu().numpy() * norm_stats["std_y"]
                  + norm_stats["mu_y"])
    true_log_t = np.log10(
        np.abs(responses[idx_test.cpu().numpy()]) + 1e-30)
    per_ch = np.sqrt(np.mean((pred_log_t - true_log_t) ** 2, axis=0))
    metrics["test_rmse_per_channel"] = per_ch.tolist()
    ich = int(np.argmax(per_ch))
    t_str = f", t={times[ich] * 1e3:.3f} ms" if times is not None else ""
    print(f"  RMSE pro Kanal (Test): max {per_ch.max():.4f} bei Kanal "
          f"{ich}{t_str}")

    # Normalisierungsparameter zusammen mit Checkpoint speichern
    torch.save(norm_stats, os.path.join(
        os.path.dirname(checkpoint_file), "norm_stats.pth"))

    return model, train_losses, norm_stats, metrics


# =============================================================================
# PHASE 2D: Inversions-NN (eigenes Netz #2, getrennt vom Forward-NN)
# =============================================================================
# Eigenes Netz fuer den Feldweg: Kurve -> sigma in EINEM Forward-Pass.
# Trainiert auf den (Kurve, wahres Modell)-Paaren aus Phase 1; getestet
# gegen das jeweilige WAHRE Untergrundmodell (Test-RMSE in log10-sigma auf
# dem Hold-out-Testset + Benchmark-Median-Faktor). Das Forward-NN (2A) wird
# dafuer nur zum Aufbau/Validieren gebraucht, im Feld nicht mehr.
# Ergaenzt die Surrogate-Inversion (Adam durch das Forward-NN, Phase 3).
# Kein SimPEG-Gegenpart noetig: die Trainingsdaten enthalten ja die wahren
# Untergruende (aus Phase 1). Wichtig: konsequente Logarithmierung -
# log10(sigma) als Ziel, log10|dB/dt| und log10(t) als Eingabe (die Zeitachse
# ist log-abgetastet), plus log10(radius)/log10(current) als Konditionierung.
# =============================================================================


class TDEMInversionMLP(nn.Module):
    """End-to-End-Inversionsnetz: Abklingkurve -> Leitfaehigkeitsmodell.

    Input:  [log10|dB/dt| je Kanal (n_times) | log10(t) je Kanal (n_times)
             | log10(radius) | log10(current)] - z-score-normalisiert
    Output: log10(sigma) je Schicht (n_model_params), z-score-normalisiert
    """

    def __init__(self, n_time_channels, n_model_params,
                 hidden_dims=(512, 512, 256), n_cond=2):
        super().__init__()
        in_dim = 2 * n_time_channels + n_cond
        layers = []
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.1),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_model_params))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def _build_inv_features(responses, times, radii=None, currents=None):
    """Eingabematrix fürs Inversionsnetz (log-Raum):
    log10|dB/dt| je Kanal + log10(t) je Kanal + optional log10(radius/current).
    responses: (n, n_times) oder (n_times,); times: (n_times,)
    """
    responses = np.atleast_2d(np.asarray(responses, dtype=np.float64))
    t_log = np.log10(np.asarray(times, dtype=np.float64))
    feats = [np.log10(np.abs(responses) + 1e-30),
             np.broadcast_to(t_log, responses.shape)]
    if radii is not None and currents is not None:
        feats.append(np.log10(np.asarray(radii, dtype=np.float64))[:, None])
        feats.append(np.log10(np.asarray(currents, dtype=np.float64))[:, None])
    return np.hstack(feats)


def train_inversion_mlp(responses, models, times, n_model_params,
                        n_time_channels,
                        epochs=200, batch_size=64, lr=1e-3, device="cuda",
                        hidden_dims=(512, 512, 256),
                        radii=None, currents=None,
                        seed=42, split=(0.6, 0.2, 0.2),
                        checkpoint_every=25,
                        checkpoint_file="tdem_inversion_checkpoint.pth"):
    """Trainiert das End-to-End-Inversionsnetz (Kurve -> log10 sigma).

    Nutzt dieselben (Kurve, Modell)-Paare wie das Forward-Surrogate und
    denselben seed/split -> identische Learning/Val/Test-Partition.
    Ziel: log10(sigma) je Schicht (nie negativ); Eingabe: log10|dB/dt|,
    log10(t) je Kanal und Konditionierung - alles z-score-normalisiert.

    Rueckgabe: model, train_losses, norm_stats, metrics
    (RMSE in log10-sigma-Raum je Partition; test = Hold-out)
    """
    import copy

    x_raw = _build_inv_features(responses, times, radii, currents)
    y_raw = np.log10(np.asarray(models, dtype=np.float64))
    mu_x, std_x = x_raw.mean(axis=0), x_raw.std(axis=0) + 1e-12
    mu_y, std_y = y_raw.mean(axis=0), y_raw.std(axis=0) + 1e-12
    norm_stats = {"mu_x": mu_x, "std_x": std_x, "mu_y": mu_y, "std_y": std_y}

    x_all = torch.FloatTensor((x_raw - mu_x) / std_x).to(device)
    y_all = torch.FloatTensor((y_raw - mu_y) / std_y).to(device)
    n_total = x_all.shape[0]

    # identischer Split wie beim Forward-Netz (gleicher seed)
    f_learn, f_val, f_test = split
    assert abs(f_learn + f_val + f_test - 1.0) < 1e-9, \
        "split muss sich zu 1.0 summieren"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_learn = int(f_learn * n_total)
    n_val = int(f_val * n_total)
    idx_learn = torch.as_tensor(perm[:n_learn], device=device)
    idx_val = torch.as_tensor(perm[n_learn:n_learn + n_val], device=device)
    idx_test = torch.as_tensor(perm[n_learn + n_val:], device=device)
    x_learn, y_learn = x_all[idx_learn], y_all[idx_learn]
    x_val, y_val = x_all[idx_val], y_all[idx_val]
    x_test = x_all[idx_test]

    n_cond = 2 if (radii is not None and currents is not None) else 0
    model = TDEMInversionMLP(n_time_channels, n_model_params,
                             hidden_dims=hidden_dims,
                             n_cond=n_cond).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    scaler = GradScaler("cuda")

    train_losses, val_losses = [], []
    best_val_loss, best_epoch, best_state = float("inf"), -1, None
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        perm_b = torch.randperm(len(idx_learn), device=device)
        n_batches = (len(idx_learn) + batch_size - 1) // batch_size
        for batch_idx in range(n_batches):
            idx = perm_b[batch_idx * batch_size:(batch_idx + 1) * batch_size]
            optimizer.zero_grad()
            with autocast("cuda"):
                loss = criterion(model(x_learn[idx]), y_learn[idx])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
        scheduler.step()
        train_losses.append(epoch_loss / n_batches)

        model.eval()
        with torch.no_grad():
            with autocast("cuda"):
                val_loss = criterion(model(x_val), y_val).item() \
                    if len(idx_val) > 0 else float("nan")
        model.train()
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0:
            print(f"InvNet Epoch {epoch+1}/{epochs} - "
                  f"Loss: {train_losses[-1]:.6e} - Val: {val_loss:.6e}")
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == epochs:
            save_checkpoint(model, optimizer, scheduler, epoch,
                            train_losses, checkpoint_file)

    if best_state is not None:
        model.load_state_dict(best_state)

    def _rmse(idx_part, x_part):
        model.eval()
        with torch.no_grad():
            with autocast("cuda"):
                pred = model(x_part)
        pred_log = pred.cpu().numpy() * std_y + mu_y
        true_log = y_raw[idx_part.cpu().numpy()]
        return float(np.sqrt(np.mean((pred_log - true_log) ** 2)))

    metrics = {
        "seed": seed,
        "split": [f_learn, f_val, f_test],
        "n_learn": int(len(idx_learn)),
        "n_val": int(len(idx_val)),
        "n_test": int(len(idx_test)),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_losses": val_losses,
        "train_rmse_log10_sigma": _rmse(idx_learn, x_learn),
        "val_rmse_log10_sigma": _rmse(idx_val, x_val),
        "test_rmse_log10_sigma": _rmse(idx_test, x_test),
    }
    print(f"InvNet RMSE log10(sigma): learning "
          f"{metrics['train_rmse_log10_sigma']:.4f} | validation "
          f"{metrics['val_rmse_log10_sigma']:.4f} | testing "
          f"{metrics['test_rmse_log10_sigma']:.4f} "
          f"(best epoch {best_epoch + 1})")

    torch.save(norm_stats, os.path.join(
        os.path.dirname(checkpoint_file), "inv_norm_stats.pth"))
    return model, train_losses, norm_stats, metrics


def invert_direct(inv_model, inv_norm, data, times, radius=None, current=None,
                  device="cuda", dead_time=0.0):
    """Direkte Inversion einer Abklingkurve mit dem trainierten InvNet.

    Parameter:
        inv_model, inv_norm: Rueckgabe von train_inversion_mlp
        data: dB/dt (n_times,)
        times: Zeitkanaele (s)
        radius, current: Konditionierung (falls trainiert)
        dead_time: Kanaele mit t < dead_time werden ausgeblendet
                   (Eingabe auf 0 gesetzt)

    Rueckgabe:
        sigma-Modell (n_layer,) in S/m
    """
    r_arr = np.array([radius], dtype=np.float64) if radius is not None else None
    c_arr = np.array([current], dtype=np.float64) if current is not None else None
    x_raw = _build_inv_features(np.asarray(data, dtype=np.float64)[None, :],
                                times, radii=r_arr, currents=c_arr)
    x = (x_raw - inv_norm["mu_x"]) / inv_norm["std_x"]
    n_times = len(times)
    if dead_time > 0.0:
        x[0, :n_times][np.asarray(times, dtype=np.float64) < dead_time] = 0.0
    inv_model.eval()
    with torch.no_grad():
        with autocast("cuda"):
            y = inv_model(torch.FloatTensor(x).to(device))
    sigma_log = y.cpu().numpy()[0] * inv_norm["std_y"] + inv_norm["mu_y"]
    return 10 ** sigma_log


# =============================================================================
# PHASE 3: Inversion mit Surrogate-Modell
# =============================================================================
# Variante A: Surrogate als Forward-Ersatz in klassischer Inversion
# Variante B: End-to-End DL-Inversion (direkte Anwendung auf Felddaten)
# =============================================================================

class SurrogateInversion:
    """Klassische Inversion mit Surrogate als Forward-Ersatz (Variante A).

    Verwendet das trainierte Surrogate-Modell anstelle der teuren
    physikalischen Vorwaertsmodellierung innerhalb der Inversionsschleife.

    WICHTIG: Die Inversion arbeitet im log10-Raum, um negative Leitfaehigkeiten
    zu verhindern. Das Surrogate-Modell wurde mit log10-transformierten Daten
    trainiert, daher ist diese Parameterisierung konsistent.
    """

    def __init__(self, surrogate_model, times, device="cuda",
                 norm_stats=None, sigma_bounds=(1e-3, 10.0),
                 radius=None, current=None, dead_time=None):
        self.surrogate = surrogate_model.to(device)
        self.surrogate.eval()
        self.times = times
        self.device = device
        # Zulaessiger Leitfaehigkeitsbereich (Trainingsbereich).
        # Die Inversion wird darauf projiziert - das Surrogate darf
        # nicht in seine Extrapolationszone getrieben werden.
        self.sigma_bounds = sigma_bounds
        # Normalisierungsparameter des Trainings (z-Score im log10-Raum)
        if norm_stats is None:
            raise ValueError(
                "norm_stats ist erforderlich (Rueckgabe von "
                "train_surrogate_mlp). Das Surrogate arbeitet mit "
                "normalisierten Ein-/Ausgaben."
            )
        self.norm_stats = norm_stats
        # Konditionierung (parametrisiertes Surrogate): radius/current
        # werden als fixe zusaetzliche Netzeingaben angehaengt.
        # Nur aktiv, wenn das Training konditioniert war (mu_cond
        # in norm_stats vorhanden) UND hier Werte uebergeben wurden.
        self.conditioned = (
            "mu_cond" in norm_stats
            and radius is not None and current is not None
        )
        if self.conditioned:
            cond_raw = np.array([np.log10(radius), np.log10(current)])
            self.cond_norm = (
                (cond_raw - norm_stats["mu_cond"])
                / norm_stats["std_cond"]
            ).astype(np.float32)
        else:
            self.cond_norm = None
        # Totzeit (Ramp-off via TVS + R_parallel): Kanaele mit t < dead_time
        # werden in invert() hart aus der Misfit-Gewichtung genommen
        # (Surrogate ist auf idealen Step-off trainiert; die Ramp-off-
        # Kontamination ist systematisch, keine Rauschgewichtung).
        # dead_time=None -> automatisch aus radius/current geschaetzt;
        # dead_time=0 -> deaktiviert.
        if dead_time is None and radius is not None and current is not None:
            dead_time = turnoff_exclusion_time(radius, current)["t_excl"]
        self.dead_time = 0.0 if dead_time is None else float(dead_time)
        self.n_excluded = int(np.sum(
            np.asarray(times, dtype=np.float64) < self.dead_time))
        if self.dead_time > 0.0 and self.n_excluded > 0:
            print(f"Totzeit {self.dead_time * 1e6:.1f} us: "
                  f"{self.n_excluded}/{len(times)} Kanaele ausgeschlossen")

    def _normalize_input(self, sigma_model):
        """Leitfaehigkeiten (S/m) -> normalisierte Netzeingabe."""
        x = np.log10(sigma_model)
        return (x - self.norm_stats["mu_x"]) / self.norm_stats["std_x"]

    def _append_cond(self, x_norm_tensor):
        """Haengt die normierte Konditionierung (radius, current) an
        die normalisierten Modelleingaben an (falls konditioniert)."""
        if self.cond_norm is None:
            return x_norm_tensor
        cond = torch.tensor(
            self.cond_norm, dtype=torch.float32, device=x_norm_tensor.device
        )
        # x_norm_tensor: (..., n_layer) -> (..., n_layer + 2)
        cond_batch = cond.expand(*x_norm_tensor.shape[:-1], 2)
        return torch.cat([x_norm_tensor, cond_batch], dim=-1)

    def _denormalize_output(self, pred_norm):
        """Normalisierte Netzausgabe -> log10-Antwort."""
        return (pred_norm * self.norm_stats["std_y"]
                + self.norm_stats["mu_y"])

    def forward_surrogate(self, sigma_model):
        """Surrogate-Vorwaertsaufruf: Modell -> EM-Antwort.

        Input:  sigma_model (Leitfaehigkeiten in S/m), auf festem Raster
        Output: EM-Antwort (numpy array, dB/dt)
        """
        with torch.no_grad():
            x_norm = torch.tensor(
                self._normalize_input(sigma_model),
                dtype=torch.float32
            ).to(self.device)
            pred_norm = self.surrogate(self._append_cond(x_norm.unsqueeze(0)))
            log_resp = self._denormalize_output(
                pred_norm.squeeze(0).cpu().numpy()
            )
            response = 10 ** log_resp
        return response

    def invert(self, observed_data, initial_model,
               n_iterations=100, lr=0.01, regularization_weight=0.1,
               noise_dt=None, verbose=True, n_restarts=1, seed=None):
        """Gradientenbasierte Inversion mit Surrogate auf festem Raster.

        Optimiert ausschliesslich die Leitfaehigkeiten; die Schichtdicken
        sind durch das feste Raster vorgegeben.

        Parameter:
            observed_data: Gemessene Felddaten (numpy array)
            initial_model: Startmodell (Leitfaehigkeiten, numpy array)
            n_iterations: Maximale Anzahl Iterationen
            lr: Lernrate / Schrittweite
            regularization_weight: Tikhonov-Regularisierungsgewicht
            noise_dt: dB/dt-Rauschen (1 Sigma) je Kanal (z. B. aus
                compute_noise_dt). Bei Angabe wird der Misfit mit der
                inversen Rauschvarianz gewichtet (Chi-Quadrat): Kanaele,
                deren Rauschen das Signal uebersteigt, tragen kaum bei
                und koennen nicht mehr durch tiefe Leiter "erklaert"
                werden. Ohne Angabe: ungewichtete Mittelung (bisheriges
                Verhalten, fuer rauschfreie Daten korrekt).
            verbose: Iterationsprotokoll ausgeben
            n_restarts: Multi-Start-Inversion. 1 = klassisch (nur das
                uebergebene Startmodell). >1 = zusaetzlich n_restarts-1
                zufaellige Startmodelle (log-uniform im Trainingsbereich);
                das Modell mit dem besten Misfit gewinnt. Das Ensemble
                aller Restart-Modelle steht danach in self.last_ensemble
                (n_restarts, n_layer) fuer Unsicherheitsstatistik
                (Median, Perzentile).
            seed: Zufallsseed fuer die Startmodelle (reproduzierbar)

        Rueckgabe:
            best_sigma: invertiertes Leitfaehigkeitsmodell (S/m)
        """
        n_layer = len(initial_model)
        rng = np.random.default_rng(seed)

        def _random_start():
            """Log-uniformes Zufalls-Startmodell im Trainingsbereich."""
            return 10 ** rng.uniform(
                np.log10(self.sigma_bounds[0]),
                np.log10(self.sigma_bounds[1]), n_layer,
            )

        starts = [np.array(initial_model, dtype=np.float64)]
        for _ in range(max(0, n_restarts - 1)):
            starts.append(_random_start())

        # Beobachtete Daten: log10-Raum -> normalisierter Zielraum
        observed = torch.tensor(
            (np.log10(np.abs(observed_data) + 1e-30)
             - self.norm_stats["mu_y"]) / self.norm_stats["std_y"],
            dtype=torch.float32, device=self.device
        )

        # Kanalgewichte aus Rauschmodell (Chi-Quadrat-Misfit):
        # dB/dt-Rauschen -> Rauschen im log10-Raum -> normalisiert.
        # Kanaele mit Signal unter dem Rauschfloor erhalten ~ Gewicht 0.
        if noise_dt is not None:
            noise_dt = np.asarray(noise_dt, dtype=np.float64)
            sigma_log = noise_dt / (np.log(10.0)
                                    * (np.abs(observed_data) + 1e-30))
            # normalisiertes Rauschen je Kanal, mit Untergrenze gegen
            # Division durch 0 bei extrem gutem SNR
            sigma_norm = np.maximum(
                sigma_log / self.norm_stats["std_y"], 1e-3
            )
            inv_var = torch.tensor(
                1.0 / sigma_norm ** 2,
                dtype=torch.float32, device=self.device,
            )
            # Normierung: Gewichte summieren auf Kanalanzahl
            inv_var = inv_var * (len(observed_data)
                                 / inv_var.sum().item())
        else:
            inv_var = None

        # Totzeit-Maske: Kanaele vor self.dead_time haben Gewicht 0
        if self.dead_time > 0.0:
            mask = torch.tensor(
                (np.asarray(self.times, dtype=np.float64) >= self.dead_time)
                .astype(np.float32),
                dtype=torch.float32, device=self.device,
            )
            inv_var = mask if inv_var is None else inv_var * mask

        # Begrenzung auf den Trainingsbereich des Surrogates:
        # log10(sigma) in [log10(sigma_min), log10(sigma_max)].
        # Ohne Begrenzung treibt Rauschen die Optimierung in die
        # Extrapolationszone des Netzes (unzulaessige Werte > 10 S/m).
        x_lo = torch.tensor(
            (np.log10(self.sigma_bounds[0]) - self.norm_stats["mu_x"])
            / self.norm_stats["std_x"],
            dtype=torch.float32, device=self.device,
        )
        x_hi = torch.tensor(
            (np.log10(self.sigma_bounds[1]) - self.norm_stats["mu_x"])
            / self.norm_stats["std_x"],
            dtype=torch.float32, device=self.device,
        )

        best_misfit = float("inf")
        best_sigma = np.array(initial_model, dtype=np.float64).copy()

        def _denorm(x):
            """normalisierter Vektor -> sigma."""
            x_lin = x * self.norm_stats["std_x"] + self.norm_stats["mu_x"]
            return 10 ** x_lin[:n_layer]

        # --- Multi-Start: ein Optimierungslauf je Startmodell ---
        ensemble = []
        for run_idx, start_model in enumerate(starts, start=1):
            x_opt = torch.tensor(
                self._normalize_input(start_model),
                dtype=torch.float32,
                requires_grad=True, device=self.device,
            )
            optimizer = torch.optim.Adam([x_opt], lr=lr)
            best_misfit_run = float("inf")
            best_sigma_run = start_model.copy()

            for iteration in range(n_iterations):
                optimizer.zero_grad()

                # Surrogate arbeitet vollstaendig im normalisierten Raum
                prediction = self.surrogate(
                    self._append_cond(x_opt.unsqueeze(0))
                ).squeeze(0)

                # Daten-Misfit (im normalisierten Zielraum)
                if inv_var is not None:
                    # Chi-Quadrat: gewichtete mittlere quadratische Abw.,
                    # normiert auf die Summe der Gewichte (bei Totzeit-Maske
                    # also Mittel ueber die verbleibenden Kanaele)
                    data_misfit = torch.sum(
                        inv_var * (prediction - observed) ** 2
                    ) / inv_var.sum().clamp_min(1e-12)
                else:
                    data_misfit = nn.functional.mse_loss(prediction,
                                                         observed)

                # Tikhonov-Regularisierung (Glattheit im log-Raum)
                reg = torch.mean(torch.diff(x_opt) ** 2)
                total_loss = data_misfit + regularization_weight * reg

                total_loss.backward()
                optimizer.step()

                # Projektion auf den Trainingsbereich (n. jedem Schritt)
                with torch.no_grad():
                    x_opt.clamp_(min=x_lo, max=x_hi)

                current_misfit = data_misfit.item()
                if current_misfit < best_misfit_run:
                    best_misfit_run = current_misfit
                    best_sigma_run = _denorm(
                        x_opt.detach().cpu().numpy()
                    )

                if verbose and (iteration + 1) % 10 == 0:
                    print(f"  Restart {run_idx}/{len(starts)} "
                          f"Iteration {iteration+1}/{n_iterations} - "
                          f"Misfit: {current_misfit:.6e}")

            ensemble.append(best_sigma_run)
            if best_misfit_run < best_misfit:
                best_misfit = best_misfit_run
                best_sigma = best_sigma_run

        # Ensemble fuer Unsicherheitsstatistik bereitstellen
        # (Median/P16/P84 je Schicht in den Testfunktionen)
        self.last_ensemble = np.array(ensemble)
        self.last_best_misfit = best_misfit

        if verbose:
            print(f"Inversion abgeschlossen ({len(starts)} Start(s)). "
                  f"Bester Misfit: {best_misfit:.6e}")
        return best_sigma


# =============================================================================
# ERGEBNIS-EXPORT: kurze Ergebnisdatei fuer Berichte
# =============================================================================
import json
import os
from datetime import datetime


def make_run_dir(base="tdem_results"):
    """Erstellt einen zeitstempel-benannten Ordner fuer einen Lauf.

    Beispiel: tdem_results/20260920_174500/
    Alle Ergebnisse eines Laufes (JSON, Grafiken, Checkpoints, Trainingsdaten)
    landen dort und werden nie ueberschrieben.

    Rueckgabe:
        Pfad des Laufordners
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, run_id)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Laufordner: {run_dir}")
    return run_dir


def save_results(results, output_file="tdem_results.json"):
    """Speichert die wichtigsten Ergebnisse als JSON-Datei fuer Berichte.

    Parameter:
        results: Dictionary mit Ergebniswerten (siehe run_pipeline)
        output_file: Dateiname der JSON-Ausgabedatei
    """
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"Ergebnisse gespeichert: {output_file}")


# =============================================================================
# VISUALISIERUNG: Vergleich wahres Modell / Surrogate-Inversion
# =============================================================================

def _model_to_depth_profile(sigma_model, thicknesses, z_max=None):
    """Wandelt Schichtmodell in Punktlisten fuer ein Stufen-Tiefenprofil um.

    Rueckgabe:
        z_vals: Tiefen der Polygonpunkte (negativ = nach unten)
        s_vals: Leitfaehigkeit an diesen Punkten
    """
    # Schichtgrenzen: 0, Summen der Dicken, Abschluss mit z_max
    boundaries = np.concatenate((
        [0.0], np.cumsum(thicknesses), [np.inf]
    ))
    if z_max is None:
        z_max = boundaries[-2] + 50.0
    boundaries[-1] = z_max

    # Pro Schicht zwei Punkte (Ober-/Unterkante) -> exakte Stufengeometrie
    n_layer = len(sigma_model)
    z_vals, s_vals = [], []
    for i in range(n_layer):
        z_vals.extend([-boundaries[i], -boundaries[i + 1]])
        s_vals.extend([sigma_model[i], sigma_model[i]])
    return np.array(z_vals), np.array(s_vals)


def plot_results(true_model, true_thicknesses, inverted_model,
                 inverted_thicknesses,
                 observed_data, surrogate_prediction, times,
                 train_losses=None, rmse=None,
                 output_prefix="tdem", meta=None):
    """Erstellt Vergleichsgrafiken fuer Berichte.

    Erzeugt drei Abbildungen in einer Figur:
      (1) Trainingsverlust des Surrogates
      (2) Wahres vs. invertiertes Leitfaehigkeitsmodell (Tiefenprofil)
      (3) Beobachtete Daten vs. Surrogate-Vorhersage (log-log)

    Speichert die Figur als PNG und PDF und zeigt sie an.

    Parameter:
        true_model: Wahres Leitfaehigkeitsmodell (S/m)
        true_thicknesses: Wahre Schichtdicken (m)
        inverted_model: Invertiertes Leitfaehigkeitsmodell (S/m)
        observed_data: Beobachtete / wahre EM-Antwort (dB/dt)
        surrogate_prediction: Surrogate-Vorhersage fuer invertiertes Modell
        times: Zeitkanaele (s)
        train_losses: Verlustverlauf (optional, None = Plot wird ausgelassen)
        rmse: Surrogate-RMSE im log10-Raum (optional, fuer Titel)
        output_prefix: Dateinamen-Praefix fuer PNG/PDF
        meta: optionales dict mit Eingangsdaten (z. B. Strom, Loop-Radius,
            Totzeit, Kanaele, Rauschen, seed/split) - wird als Textbox in den
            Modellvergleich-Panel geschrieben
    """
    n_panels = 3 if train_losses is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    axes = np.atleast_1d(axes)

    title_suffix = f" (RMSE log10: {rmse:.4f})" if rmse is not None else ""

    panel = 0

    # --- (1) Trainingsverlust ---
    if train_losses is not None:
        ax = axes[panel]
        ax.plot(train_losses, color="tab:blue")
        ax.set_yscale("log")
        ax.set_xlabel("Epoche")
        ax.set_ylabel("Loss (MSE, log10-Raum)")
        ax.set_title("Surrogate-Training" + title_suffix)
        ax.grid(True, alpha=0.3)
        panel += 1

    # --- (2) Modellvergleich: Tiefenprofil ---
    ax = axes[panel]
    z_true, s_true = _model_to_depth_profile(true_model, true_thicknesses)
    # Fuer invertiertes Modell: gleiche Schichtgrenzen annehmen
    z_inv, s_inv = _model_to_depth_profile(inverted_model,
                                           inverted_thicknesses)

    ax.plot(s_true, z_true, label="Wahres Modell",
            color="black", linewidth=2)
    ax.plot(s_inv, z_inv, label="Inversion (Surrogate)",
            color="tab:red", linewidth=2, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"Leitfaehigkeit $\sigma$ (S/m)")
    ax.set_ylabel("Tiefe (m)")
    ax.set_title("Modellvergleich" + title_suffix)
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)
    if meta:
        meta_txt = "Eingangsdaten:\n" + "\n".join(
            f"  {k}: {v}" for k, v in meta.items())
        ax.text(0.03, 0.03, meta_txt, transform=ax.transAxes, fontsize=7.5,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))
    panel += 1

    # --- (3) Datenvergleich: gemessen vs. vorhergesagt ---
    ax = axes[panel]
    ax.loglog(times, np.abs(observed_data), "o-", label="Beobachtete Daten",
              color="black", linewidth=1.5)
    ax.loglog(times, np.abs(surrogate_prediction), "s--",
              label="Surrogate-Vorhersage", color="tab:red", linewidth=1.5)
    ax.set_xlabel("Zeit (s)")
    ax.set_ylabel("|dB/dt| (T/s)")
    ax.set_title("Datenvergleich" + title_suffix)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{output_prefix}_results.png", dpi=300)
    fig.savefig(f"{output_prefix}_results.pdf")
    print(f"Grafiken gespeichert: {output_prefix}_results.png / .pdf")
    plt.show()


# =============================================================================
# MAIN: Beispiel-Aufruf fuer alle Phasen
# =============================================================================
# Zwei Modi:
#   DEV_MODE = True  -> run_quick_test():  ca. 5 min auf RTX 4070 Mobile
#   DEV_MODE = False -> run_full():        Produktionslauf (Cloud-GPU empfohlen)
# =============================================================================

def make_test_model(thicknesses, seed=None):
    """Erzeugt ein 1D-Proxy-Testmodell fuer steilstehende Graphitfloeze.

    Nebengestein: 0.001 - 0.1 S/m (widerstaendig)
    Graphitzone:  1.0 - 10.0 S/m (leitfaehig, starker Kontrast)

    Varianz: 1 oder 2 leitfaehige Zonen auf 1-3 benachbarten Rasterschichten,
    in zufaelliger Tiefe (flach bis tief, alle Tiefenbereiche).

    Rueckgabe:
        sigma_model: Leitfaehigkeiten (12 Rasterschichten + Halbraum)
    """
    rng = np.random.default_rng(seed)
    n_layer = len(thicknesses) + 1  # inkl. Halbraum

    # Nebengestein
    sigma_background = 10 ** rng.uniform(-3, -1)
    sigma_model = np.full(n_layer, sigma_background)

    # Halbraum = Nebengestein (Graphitfloez reicht "sehr tief", aber 1D-Proxy:
    # leitfaehige Zonen nur in endlichen Schichten)
    # 1 oder 2 leitfaehige Zonen
    n_zones = rng.integers(1, 3)  # 1 oder 2
    used = set()
    for _ in range(n_zones):
        zone_len = int(rng.integers(1, 4))  # 1-3 Schichten pro Zone
        start = int(rng.integers(0, len(thicknesses) - zone_len + 1))
        # Ueberlappung mit bereits belegten Schichten vermeiden
        if any(s in used for s in range(start, start + zone_len)):
            continue
        sigma_zone = 10 ** rng.uniform(0, 1)  # 1-10 S/m
        sigma_model[start:start + zone_len] = sigma_zone
        used.update(range(start, start + zone_len))

    return sigma_model


def make_background_model(thicknesses, seed=None):
    """Erzeugt ein Hintergrund-Testmodell OHNE leitfaehige Zone.

    Gegenstueck zu make_test_model fuer die Geisterfloez-Diagnose:
    Gradation oder leichte Zufallsstruktur aus dem vollen
    Hintergrundbereich (1e-3 bis 0.1 S/m), aber keine Graphit-
    Signatur. Die Multi-Test-Auswertung muss hier den invertierten
    Peak als Fehlalarm zaehlen (Geisterpeak-Rate).

    Rueckgabe:
        sigma_model: Leitfaehigkeiten (n_layer Werte)
    """
    rng = np.random.default_rng(seed)
    n_layer = len(thicknesses) + 1

    # Variante 1 (50 %): glatte Gradation mit Zufallsknick
    # Variante 2 (50 %): unabhaengige Schichtwerte im Hintergrundbereich
    if rng.uniform() < 0.5:
        sigma_top = 10 ** rng.uniform(-3, -1)
        sigma_bottom = 10 ** rng.uniform(-3, -1)
        sigma_model = np.logspace(np.log10(sigma_top),
                                  np.log10(sigma_bottom), n_layer)
    else:
        sigma_model = 10 ** rng.uniform(-3, -1, n_layer)
    return sigma_model


def make_deep_floez_model(thicknesses, z_top_m=60.0, thickness_m=1.0,
                         sigma_zone=1.0, sigma_background=0.01):
    """Testmodell mit Floez definierter Lage: leitfaehige Zone
    [z_top, z_top+thickness] in widerstaendigem Nebengestein.

    Umrechnung auf das feste Schichtraster: flaechengewichtete
    Aequivalenzleitfaehigkeit je Zelle (arithmetisches Mittel in sigma,
    gewichtet mit der Ueberlappung). Beispiel: 1 m Floez mit 1 S/m in
    einer 25.6 m dicken Zelle mit 0.01 S/m Hintergrund ergibt
    (1*1.0 + 24.6*0.01)/25.6 ~ 0.049 S/m in dieser Zelle - NICHT volle
    1 S/m (das waere ein 25 m maechtiger Leiter). Liegt die Zone ganz
    unterhalb des Rasters, erhaelt der Halbraum sigma_zone.

    Rueckgabe: sigma_model (n_layer,) in S/m
    """
    boundaries = np.concatenate(([0.0], np.cumsum(thicknesses)))
    n_layer = len(thicknesses) + 1
    sigma_model = np.full(n_layer, sigma_background)
    lo, hi = z_top_m, z_top_m + thickness_m
    for j in range(len(thicknesses)):
        z0, z1 = boundaries[j], boundaries[j + 1]
        overlap = max(0.0, min(hi, z1) - max(lo, z0))
        frac = overlap / (z1 - z0)
        if frac > 0.0:
            sigma_model[j] = (frac * sigma_zone
                              + (1.0 - frac) * sigma_background)
    # Halbraum, falls die Zone ganz unterhalb des Rasters liegt
    if lo > boundaries[-1]:
        sigma_model[-1] = sigma_zone
    return sigma_model


def add_receiver_noise(responses, times, n_stacks=32,
                        noise_density_pt=20.0, sensor_bw_hz=None,
                        gain_error=0.002, seed=None):
    """Fuegt Empfaengerrauschen auf dB/dt-Daten hinzu (FGM3D/75-Modell).

    Physikalisches Modell (Fluxgate misst absolutes B-Feld):
        - Der FGM3D misst B inkl. Erdmagnetfeld (~50.000 nT); das TDEM-
          Sekundaersignal wird durch Differenzbildung gegen den stabilen
          Untergrund-Level gewonnen. Offset-Drift und DC-Feld fallen dabei
          heraus -> KEIN signalproportionaler Zufallsterm.
        - Relevant ist das absolute Sensorrauschen im Tor-Bandpass:
          Rauschdichte ~20 pT/sqrt(Hz) (FGM3D Standard).
        - Torbreite = t_i / 4 (log-gated); effektive Bandbreite
          min(1/(2*Torbreite), Sensorbandbreite).
        - Rauschen pro Tor = Dichte * sqrt(Bandbreite) / sqrt(n_stacks).
        - dB/dt-Rauschen = B-Rauschen / Torbreite.
        - Zusaetzlich ein SYSTEMATISCHER Kalibrierfehler der Gesamt-
          empfindlichkeit (0.2%), pro Sondierung konstant (kein Rauschen):
          wird als fester Skalenfaktor auf alle Kanaele angewendet.

    Parameter:
        responses: (n_times,) oder (n, n_times) dB/dt-Daten
        times: Zeitkanaele
        n_stacks: Anzahl Stackings
        noise_density_pt: Rauschdichte in pT/sqrt(Hz)
        sensor_bw_hz: Sensorbandbreite in Hz (FGM3D: 2-6 kHz)
        gain_error: systematische Kalibrierunsicherheit (relativ)
        seed: Zufallsseed (reproduzierbar)

    Rueckgabe:
        Verrauschte Kopie von responses
    """
    rng = np.random.default_rng(seed)
    responses = np.atleast_2d(np.asarray(responses, dtype=np.float64))
    times = np.asarray(times, dtype=np.float64)

    # Torbreiten und effektive Bandbreiten pro Kanal
    # sensor_bw_hz=None -> globale Konstante SENSOR_BW_HZ (4 kHz)
    if sensor_bw_hz is None:
        sensor_bw_hz = SENSOR_BW_HZ
    gate = times / 4.0
    bw = np.minimum(1.0 / (2.0 * gate), sensor_bw_hz)

    # B-Rauschen pro Tor nach Stacking (pT -> T)
    sigma_b = (noise_density_pt * 1e-12) * np.sqrt(bw) / np.sqrt(n_stacks)

    # dB/dt-Rauschen pro Kanal
    noise_dt = sigma_b / gate

    # Zufallsrauschen (absolut, kanalabhaengig)
    noise = rng.normal(0.0, 1.0, responses.shape)
    noisy = responses + noise * noise_dt[None, :]

    # Systematischer Kalibrierfehler: fester Faktor pro Sondierung
    scale = 1.0 + rng.normal(0.0, gain_error)
    noisy = noisy * scale

    return noisy if noisy.shape[0] > 1 else noisy[0]


def compute_noise_dt(times, n_stacks=32, noise_density_pt=20.0,
                     sensor_bw_hz=None):
    """dB/dt-Rauschen (1 Sigma) pro Kanal fuer das FGM3D/75-Modell.

    Identische Rechnung wie in add_receiver_noise, getrennt exportiert,
    damit die Inversion die Kanalgewichtung daraus ableiten kann.
    sensor_bw_hz=None -> globale Konstante SENSOR_BW_HZ (4000 Hz,
    Geraeteversion mit 4-kHz-Cut-off; Normalversion: 2000 Hz).
    """
    if sensor_bw_hz is None:
        sensor_bw_hz = SENSOR_BW_HZ
    gate = np.asarray(times) / 4.0
    bw = np.minimum(1.0 / (2.0 * gate), sensor_bw_hz)
    sigma_b = (noise_density_pt * 1e-12) * np.sqrt(bw) / np.sqrt(n_stacks)
    return sigma_b / gate


# =============================================================================
# PHASE 3E: Referenz-Inversion mit SimPEG (Validierung des Surrogates)
# =============================================================================
# Beantwortet die Frage: Wie viel Genauigkeit verliert man durch das
# Surrogate? Dazu wird dieselbe Sondung (a) klassisch mit SimPEG
# (L-BFGS, sensibilitaetsbasiert, teuer) und (b) mit dem Surrogate
# invertiert; die Differenz der Loesungen ist der reine Surrogate-
# fehler, gemessen am Ende der gesamten Kette - nicht nur am Forward.
# Bewusst als STANDALONE-Funktion: nicht in run_quick_test/run_full
# integriert, sondern bei Bedarf manuell aufzurufen, z. B.:
#   run_reference_inversion(model=model, norm_stats=norm_stats,
#       thicknesses=thicknesses, times=times, run_dir=run_dir)
# nach einem abgeschlossenen DEV/FULL-Lauf (model/norm_stats liegen
# dann im Namensraum der Konsole).
# =============================================================================

def invert_simpeg_1d(thicknesses, times, observed_data,
                     radius=20.0, current=5.0, noise_dt=None,
                     noise=True, max_iter=50):
    """Klassische SimPEG-Inversion einer 1D-TDEM-Sondung.

    Wird von der Referenz-Inversion UND dem Profil-Test verwendet
    (identische Einstellungen, damit beide vergleichbar bleiben).

    Rueckgabe:
        (simpeg_model, simpeg_dpred): invertierte Leitfaehigkeiten
        (n_layer,) und die dazugehoerige Vorwaertsantwort (dpred);
        (None, None), wenn die Inversion numerisch scheitert.
    """
    from simpeg import (
        data as sp_data, maps as sp_maps, regularization, data_misfit,
        optimization, inversion, inverse_problem, directives,
    )
    from discretize import TensorMesh

    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    n_layer = len(thicknesses) + 1

    waveform = tdem.sources.StepOffWaveform(off_time=0.0)
    rx_list = [tdem.receivers.PointMagneticFluxTimeDerivative(
        rx_location, times, orientation="z"
    )]
    src_list = [tdem.sources.CircularLoop(
        receiver_list=rx_list, location=src_location,
        waveform=waveform, radius=radius, current=current,
    )]
    survey = tdem.Survey(src_list)
    sim = tdem.Simulation1DLayered(
        survey=survey, thicknesses=thicknesses,
        sigmaMap=sp_maps.ExpMap(nP=n_layer),
    )
    data_obj = sp_data.Data(
        survey, dobs=observed_data,
        standard_deviation=np.maximum(
            noise_dt, 1e-2 * np.abs(observed_data)
        ) if noise else 1e-4 * np.abs(observed_data),
    )
    # Tikhonov/Smoothness auf log-Sigma; echtes 1D-TensorMesh aus den
    # Schichtdicken (+ zusaetzliche unterste Zelle fuer den Halbraum)
    h = list(np.diff(np.concatenate(([0.0],
                                     np.cumsum(thicknesses)))))
    h.append(h[-1])
    mesh = TensorMesh([h])
    m_start = np.log(np.array([1e-2] * n_layer))
    reg = regularization.WeightedLeastSquares(
        mesh, mapping=sp_maps.ExpMap(nP=n_layer),
        alpha_s=1e-3, alpha_x=1.0, reference_model=np.exp(m_start),
    )
    dmis = data_misfit.L2DataMisfit(data=data_obj, simulation=sim)
    # Beschraenkter Optimierer mit Modellgrenzen im log-Raum:
    # sigma in [1e-3, 10] (Trainingsbereich des Surrogates).
    # SimPEG bietet KEINEN L-BFGS-B; ProjectedGradient ist der
    # einzige bound-constrained Optimierer. Das fruehere Bound-
    # Zickzack (Checkerboard 10/0.001) kam vom unregularisierten
    # Regime (beta0_ratio=1e-2 ohne Schedule) - behoben durch
    # beta0=1.0 plus BetaSchedule unten, NICHT durch den Optimierer.
    opt = optimization.ProjectedGradient(
        maxIter=max_iter, maxIterLS=20,
        lower=np.log(1e-3), upper=np.log(10.0),
    )
    inv_prob = inverse_problem.BaseInvProblem(dmis, reg, opt)
    # beta0=1 (statt 1e-2): geglaettet starten, dann per Schedule
    # schrittweise lockern - verhindert das Startschiessen in die
    # Bounds im unregularisierten Regime.
    directives_list = [
        directives.BetaEstimate_ByEig(beta0_ratio=1.0),
        directives.BetaSchedule(coolingFactor=2.0, coolingRate=1),
        directives.TargetMisfit(chifact=1.0),
    ]
    inv = inversion.BaseInversion(inv_prob, directives_list)
    try:
        m_rec = inv.run(m_start)
        simpeg_model = np.exp(m_rec)
        simpeg_dpred = np.asarray(sim.dpred(m_rec))
        return simpeg_model, simpeg_dpred
    except Exception as e:
        print(f"  SimPEG-Inversion fehlgeschlagen "
              f"({type(e).__name__}: {e})")
        return None, None


def run_reference_inversion(model, norm_stats, thicknesses, times,
                            radius=20.0, current=5.0, device="cuda",
                            n_reference_models=3, seed_start=100,
                            n_stacks=1024, noise=True,
                            n_iterations_surrogate=500, inv_lr=0.05,
                            reg_weight=0.001, n_restarts=1,
                            max_iter_simpeg=50, output_file=None,
                            plot=True):
    """Vergleichsinversion: klassische SimPEG- vs. Surrogate-Inversion.

    Fuer n_reference_models Testmodelle (aus make_test_model, gleiche
    Seeds wie im Multi-Test) wird jeweils:
      1. mit SimPEG eine synthetische Sondung gerechnet (Vorwaerts),
      2. darauf das Empfaengerrauschmodell gelegt (Feldsimulation),
      3. einmal klassisch invertiert: SimPEG Inversion (L-BFGS) auf
         demselben festen Schichtraster, log-mapping, Tikhonov-
         Regularisierung (Smoothness in log10-Sigma), Chi-Quadrat-
         Datenmisfit mit demselben Rauschmodell,
      4. einmal mit dem Surrogate invertiert (SurrogateInversion,
         identisches Raster, identische Rauschgewichtung),
      5. beide Loesungen gegen das wahre Modell ausgewertet.

    Kennzahlen je Modell (JSON + Konsole):
      - Tiefenlage des Leitfaehigkeitspeaks (wahr/SimPEG/Surrogate)
      - Peak-Leitfaehigkeit (wahr/SimPEG/Surrogate)
      - relativer Fehler beider Loesungen je Schicht (Median)
      - Differenz SimPEG vs. Surrogate (der reine Surrogate-Anteil)

    Hinweise:
      - Die SimPEG-Inversion ist MINUTEN schnell je Modell (nicht
        Millisekunden wie das Surrogate) - das ist ja der Punkt.
        max_iter_simpeg begrenzt die Kosten.
      - Beide Inversionen nutzen dasselbe feste Raster und dieselben
        Rauschgewichte; Unterschiede sind damit zunaechst auf den
        Forward-Ersatz (Netz vs. Physik) zurueckzufuehren, plus
        unterschiedliche Optimierer (L-BFGS vs. Adam).
      - SimPEG-Inversion via Inversion-Objekt mit directives;
        Regularisierung auf log10-Sigma (exp-mapping auf Werte um 1),
        damit positive Leitfaehigkeiten garantiert sind.

    Rueckgabe:
        summary: dict mit allen Kennzahlen (auch als JSON gespeichert)
    """
    import os
    import time
    from simpeg import (
        data as sp_data, maps as sp_maps, regularization, data_misfit,
        optimization, inversion, inverse_problem, directives,
    )

    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    n_layer = len(thicknesses) + 1
    boundaries = np.concatenate(([0.0], np.cumsum(thicknesses)))
    noise_dt = compute_noise_dt(times, n_stacks=n_stacks) if noise else None

    # Surrogate-Inverter (konditioniert, falls mu_cond vorliegt)
    inverter = SurrogateInversion(
        model, times, device=device, norm_stats=norm_stats,
        radius=radius, current=current,
    )

    summary = {"n_reference_models": n_reference_models,
               "radius_m": radius, "current_A": current,
               "n_stacks": n_stacks, "noise": noise,
               "hinweis": "erste Haelfte Flloezmodelle, zweite Haelfte "
                          "Hintergrundmodelle (Geisterfloez-Diagnose)",
               "models": []}

    for k in range(n_reference_models):
        seed = seed_start + k
        # Erste Haelfte Flözmodelle, zweite Haelfte Hintergrundmodelle
        # (Geisterfloez-Diagnose auch im Dreiervergleich wahr/klassisch/
        # Surrogate). n_reference_models=3 -> 2 Flöze + 1 Hintergrund.
        n_floez = (n_reference_models + 1) // 2
        if k < n_floez:
            true_model = make_test_model(thicknesses, seed=seed)
            model_class = "floez"
        else:
            true_model = make_background_model(thicknesses, seed=seed)
            model_class = "background"
        t0 = time.time()

        # --- Synthetische Sondung + Rauschen (identisch fuer beide) ---
        field_data = run_1d_tdem_forward(
            thicknesses, true_model, times,
            src_location, rx_location, radius=radius, current=current,
        )
        observed_data = field_data.copy()
        if noise:
            observed_data = add_receiver_noise(
                observed_data, times, n_stacks=n_stacks, seed=seed + 10000
            )

        # --- 1) Klassische SimPEG-Inversion (Referenz) ---
        simpeg_model, simpeg_dpred = invert_simpeg_1d(
            thicknesses, times, observed_data,
            radius=radius, current=current,
            noise_dt=noise_dt, noise=noise,
            max_iter=max_iter_simpeg,
        )

        # --- 2) Surrogate-Inversion (identische Daten/Gewichte) ---
        inv_model = inverter.invert(
            observed_data=observed_data,
            initial_model=np.array([1e-2] * n_layer),
            n_iterations=n_iterations_surrogate, lr=inv_lr,
            regularization_weight=reg_weight,
            noise_dt=noise_dt, verbose=False,
            n_restarts=n_restarts, seed=seed,
        )
        t_el = time.time() - t0

        # --- Auswertung (Modelle + Datenkurven fuer die Grafik) ---
        true_peak_l = int(np.argmax(true_model))
        res_k = {"seed": seed, "runtime_s": round(t_el, 1),
                 "model_class": model_class}
        res_k["true_model"] = true_model.tolist()
        if simpeg_model is not None:
            res_k["simpeg_model"] = simpeg_model.tolist()
            res_k["simpeg_dpred"] = simpeg_dpred.tolist()
        res_k["surrogate_model"] = inv_model.tolist()
        res_k["observed_data"] = observed_data.tolist()
        res_k["true_dpred"] = field_data.tolist()
        res_k["surrogate_dpred"] = inverter.forward_surrogate(
            inv_model).tolist()
        res_k["true_peak_layer"] = true_peak_l
        res_k["true_peak_depth_m"] = float(boundaries[true_peak_l])
        res_k["true_peak_sigma"] = float(true_model[true_peak_l])

        for name, sol in [("simpeg", simpeg_model),
                          ("surrogate", inv_model)]:
            if sol is None:
                res_k[f"{name}_peak_layer"] = None
                res_k[f"{name}_peak_depth_m"] = None
                res_k[f"{name}_peak_sigma"] = None
                res_k[f"{name}_median_rel_err_pct"] = None
                continue
            pl = int(np.argmax(sol))
            res_k[f"{name}_peak_layer"] = pl
            res_k[f"{name}_peak_depth_m"] = float(boundaries[pl])
            res_k[f"{name}_peak_sigma"] = float(sol[pl])
            # Mittlerer relativer Fehler IM LOG-RAUM (Faktorfehler,
            # symmetrisch: Faktor 2 nach oben = Faktor 2 nach unten).
            # Fuer Hintergrundmodelle die Haupt-Kennzahl: keine Peak-
            # Lokalisierung noetig, sondern wie gut der gesammte
            # Untergrund (alle Schichten) rekonstruiert wird.
            log_err = np.abs(np.log10(sol) - np.log10(true_model))
            res_k[f"{name}_median_log_err"] = float(np.median(log_err))
            res_k[f"{name}_mean_log_err"] = float(np.mean(log_err))
            res_k[f"{name}_median_factor"] = float(
                10 ** np.median(log_err))
            res_k[f"{name}_median_rel_err_pct"] = float(np.median(
                np.abs(sol - true_model) / true_model * 100
            ))

        # Differenz SimPEG vs. Surrogate (reiner Surrogate-Anteil)
        if simpeg_model is not None:
            res_k["surrogate_vs_simpeg_peak_layer_diff"] = (
                res_k["surrogate_peak_layer"]
                - res_k["simpeg_peak_layer"]
            )
            res_k["surrogate_vs_simpeg_median_rel_diff_pct"] = float(
                np.median(np.abs(inv_model - simpeg_model)
                          / simpeg_model * 100)
            )
            # Faire Gegenueberstellung auf dem Gesamtraster:
            # Median-Log-Fehler beider Loesungen gegeneinander
            # (Wert < 1 -> Surrogate naeher am wahren Modell).
            res_k["surrogate_vs_simpeg_log_err_ratio"] = float(
                res_k["surrogate_median_log_err"]
                / res_k["simpeg_median_log_err"]
            ) if res_k.get("simpeg_median_log_err") else None
        summary["models"].append(res_k)

        # --- Konsolausgabe ---
        print(f"Modell {k+1}/{n_reference_models} (seed {seed}, "
              f"{model_class}):")
        if model_class == "floez":
            print(f"  wahr:      Peak {res_k['true_peak_sigma']:.2f} S/m "
                  f"in Schicht {true_peak_l} "
                  f"({res_k['true_peak_depth_m']:.1f} m)")
            if simpeg_model is not None:
                print(f"  SimPEG:    Peak {res_k['simpeg_peak_sigma']:.2f} "
                      f"S/m in Schicht {res_k['simpeg_peak_layer']} "
                      f"({res_k['simpeg_peak_depth_m']:.1f} m)")
            print(f"  Surrogate: Peak {res_k['surrogate_peak_sigma']:.2f} "
                  f"S/m in Schicht {res_k['surrogate_peak_layer']} "
                  f"({res_k['surrogate_peak_depth_m']:.1f} m)")
        else:
            # Hintergrundmodell: Untergrund-Rekonstruktion bewerten
            print(f"  wahr:      Untergrund "
                  f"{true_model.min():.4f}-{true_model.max():.4f} S/m")
            if simpeg_model is not None:
                print(f"  SimPEG:    Median-Faktor "
                      f"{res_k['simpeg_median_factor']:.2f} "
                      f"(Log-Fehler {res_k['simpeg_median_log_err']:.3f})")
            print(f"  Surrogate: Median-Faktor "
                  f"{res_k['surrogate_median_factor']:.2f} "
                  f"(Log-Fehler {res_k['surrogate_median_log_err']:.3f})")
            if res_k.get("surrogate_vs_simpeg_log_err_ratio"):
                v = res_k["surrogate_vs_simpeg_log_err_ratio"]
                print(f"  Fair: Surrogate/SimPEG-Log-Fehler-Verhaeltnis "
                      f"{v:.2f} "
                      f"({'Surrogate besser' if v < 1 else 'SimPEG besser'})")
        print(f"  Laufzeit: {t_el:.1f} s")

    # --- Gesamtstatistik ---
    both = [m for m in summary["models"]
            if m["simpeg_peak_layer"] is not None]
    floez_models = [m for m in both if m.get("model_class") == "floez"]
    bg_models = [m for m in both if m.get("model_class") == "background"]

    if floez_models:
        layer_agree = sum(
            1 for m in floez_models
            if abs(m["simpeg_peak_layer"] - m["surrogate_peak_layer"])
            <= 1
        )
        summary["floez_layer_agreement_within_1_percent"] = round(
            100.0 * layer_agree / len(floez_models), 1
        )

    if bg_models:
        # Fairer Vergleich auf Hintergrundmodellen: mittlerer
        # Log-Fehler je Verfahren (Faktorfehler, symmetrisch) und
        # wie oft das Surrogate naeher am wahren Untergrund lag.
        sim_errs = [m["simpeg_median_log_err"] for m in bg_models]
        surr_errs = [m["surrogate_median_log_err"] for m in bg_models]
        summary["background"] = {
            "n_models": len(bg_models),
            "simpeg_median_log_err": float(np.median(sim_errs)),
            "surrogate_median_log_err": float(np.median(surr_errs)),
            "simpeg_mean_log_err": float(np.mean(sim_errs)),
            "surrogate_mean_log_err": float(np.mean(surr_errs)),
            # Faktor-Interpretation: 10**log_err = mittlerer Faktor,
            # um den die Rekonstruktion vom wahren Wert abweicht
            "simpeg_median_factor": float(10 ** np.median(sim_errs)),
            "surrogate_median_factor": float(10 ** np.median(surr_errs)),
            "surrogate_better_count": sum(
                1 for m in bg_models
                if m["surrogate_median_log_err"]
                < m["simpeg_median_log_err"]
            ),
        }
        print("\n--- Hintergrund-Rekonstruktion (fair, Log-Fehler) ---")
        b = summary["background"]
        print(f"  SimPEG:    Median-Faktor {b['simpeg_median_factor']:.2f} "
              f"(Log {b['simpeg_median_log_err']:.3f})")
        print(f"  Surrogate: Median-Faktor {b['surrogate_median_factor']:.2f} "
              f"(Log {b['surrogate_median_log_err']:.3f})")
        print(f"  Surrogate besser in {b['surrogate_better_count']}"
              f"/{b['n_models']} Faellen")

    if both:
        summary["median_surrogate_vs_simpeg_rel_diff_pct"] = float(
            np.median([m["surrogate_vs_simpeg_median_rel_diff_pct"]
                       for m in both])
        )
        print("\n--- Gesamtstatistik ---")
        if floez_models:
            print(f"  Schicht-Uebereinstimmung (+-1, Flöze): "
                  f"{summary['floez_layer_agreement_within_1_percent']}%")
        print(f"  Median Differenz Surrogate vs. SimPEG: "
              f"{summary['median_surrogate_vs_simpeg_rel_diff_pct']:.1f}%")

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False,
                      default=str)
        print(f"Referenz-Inversion gespeichert: {output_file}")

    # --- Visualisierung: je Modell 3 Zeilen ---
    # Zeile 1: Modellvergleich wahr/SimPEG/Surrogate (Tiefenprofil)
    # Zeile 2: Datenvergleich (beobachtete Daten + Vorwaertsantworten
    #          beider Loesungen gegen die wahre Antwort)
    # Zeile 3: Floezverfolgung (Peak-Tiefe wahr/SimPEG/Surrogate)
    if plot:
        n_cols = len(summary["models"])
        fig, axes = plt.subplots(3, n_cols,
                                 figsize=(4.5 * n_cols, 12),
                                 sharey="row")
        if n_cols == 1:
            axes = axes.reshape(3, 1)
        for j, m_entry in enumerate(summary["models"]):
            ax_m, ax_d, ax_t = axes[0, j], axes[1, j], axes[2, j]
            seed = m_entry["seed"]
            m_class = m_entry.get("model_class", "floez")

            # Zeile 1: Modellvergleich
            ax_m.step(m_entry["true_model"], boundaries, "k-",
                      where="post", label="wahr")
            if "simpeg_model" in m_entry:
                ax_m.step(m_entry["simpeg_model"], boundaries, "b--",
                          where="post", label="SimPEG (klassisch)")
            ax_m.step(m_entry["surrogate_model"], boundaries, "r-",
                      where="post", label="Surrogate")
            ax_m.set_xscale("log")
            ax_m.set_xlabel("Leitfaehigkeit (S/m)")
            cls_label = ("Flloezmodell" if m_class == "floez"
                         else "Hintergrundmodell")
            # Median-Faktor je Verfahren im Titel (faire Kennzahl)
            title = (f"{cls_label} - seed {seed}\n"
                     f"Median-Faktor: SimPEG "
                     f"{m_entry.get('simpeg_median_factor', float('nan')):.2f}"
                     f" | Surrogate "
                     f"{m_entry.get('surrogate_median_factor', float('nan')):.2f}")
            ax_m.set_title(title, fontsize=10)
            ax_m.legend(fontsize=8)
            ax_m.grid(True, alpha=0.3)

            # Zeile 2: Datenvergleich
            obs = np.abs(np.array(m_entry["observed_data"]))
            ax_d.loglog(times * 1e3, obs, "k.", label="beobachtet")
            ax_d.loglog(times * 1e3,
                        np.abs(m_entry["true_dpred"]), "k-",
                        alpha=0.4, label="wahres Modell")
            if "simpeg_dpred" in m_entry:
                ax_d.loglog(times * 1e3,
                            np.abs(m_entry["simpeg_dpred"]), "b--",
                            label="SimPEG dpred")
            ax_d.loglog(times * 1e3,
                        np.abs(m_entry["surrogate_dpred"]), "r-",
                        label="Surrogate dpred")
            ax_d.set_xlabel("Zeit (ms)")
            ax_d.set_title(f"Datenvergleich - seed {seed}")
            ax_d.legend(fontsize=8)
            ax_d.grid(True, which="both", alpha=0.3)

            # Zeile 3: Flöz-/Peakverfolgung — nur für Flözmodelle
            # sinnvoll; bei Hintergrundmodellen stattdessen
            # Untergrundprofil-Verstärkung (Geist-Anzeige)
            if m_class == "floez":
                ax_t.plot([0], [m_entry["true_peak_depth_m"]], "ko",
                          label="wahr")
                if m_entry.get("simpeg_peak_depth_m") is not None:
                    ax_t.plot([1], [m_entry["simpeg_peak_depth_m"]], "bs",
                              label="SimPEG")
                ax_t.plot([2], [m_entry["surrogate_peak_depth_m"]], "r^",
                          label="Surrogate")
                ax_t.set_xticks([0, 1, 2])
                ax_t.set_xticklabels(["wahr", "SimPEG", "Surrogate"])
                ax_t.set_title(f"Floezposition - seed {seed}",
                               fontsize=10)
            else:
                # Geisterfloez-Diagnose im Profil: wahres gegen
                # invertiertes Hintergrundmodell (Log-Skalierung
                # zeigt Uebertreibungen als Abweichung nach rechts)
                inv = np.array(m_entry["surrogate_model"])
                true = np.array(m_entry["true_model"])
                ax_t.step(true, boundaries, "k-", where="post",
                          label="wahr")
                ax_t.step(inv, boundaries, "r-", where="post",
                          label="Surrogate")
                if "simpeg_model" in m_entry:
                    ax_t.step(m_entry["simpeg_model"], boundaries,
                              "b--", where="post", label="SimPEG")
                ax_t.set_xscale("log")
                ax_t.set_xlabel("Leitfaehigkeit (S/m)")
                ax_t.set_title(f"Untergrund-Rekonstruktion - seed {seed}"
                               f"\n(kein Floez erwartet)", fontsize=10)
                ax_t.legend(fontsize=8)
            ax_t.grid(True, alpha=0.3)
        axes[0, 0].set_ylabel("Tiefe (m)")
        axes[0, 0].invert_yaxis()
        axes[1, 0].set_ylabel("|dB/dt| (T/s)")
        # Zeile 3: bei Flloezmodellen Peak-Tiefe (Kategorien), bei
        # Hintergrundmodellen Leitfaehigkeitsprofil - einheitliche
        # Tiefenachse, Beschriftung neutral halten
        axes[2, 0].set_ylabel("Tiefe (m)")
        axes[2, 0].invert_yaxis()
        for j, m_entry in enumerate(summary["models"]):
            if m_entry.get("model_class", "floez") != "floez":
                axes[2, j].set_ylabel("Tiefe (m)")
                axes[2, j].invert_yaxis()
                axes[2, j].tick_params(axis="x", labelsize=8)
        plt.suptitle("Referenz-Inversion: wahr vs. klassisch (SimPEG) "
                     "vs. Surrogate", fontsize=12)
        plt.tight_layout()
        # Grafik neben die JSON ins Laufverzeichnis speichern
        if output_file:
            png_path = output_file.replace(".json",
                                           "_models.png")
            pdf_path = png_path.replace(".png", ".pdf")
        else:
            png_path = "reference_inversion_models.png"
            pdf_path = "reference_inversion_models.pdf"
        plt.savefig(png_path, dpi=150)
        plt.savefig(pdf_path)
        print(f"Grafik gespeichert: {png_path}")

    return summary


def plot_comparisons(benchmark, thicknesses, times, output_prefix="tdem"):
    """Vergleichs-Abbildungen aus dem Benchmark:
    (1) Forward: SimPEG- vs Surrogate-Kurve je Modell (gleiche Modelle)
    (2) Inversion: wahr vs Surrogate-Inv vs NN-direkt vs (optional) SimPEG-Inv,
        beide Inversionen auf Surrogate-Forward-Daten (fairer Vergleich)
    """
    n = len(benchmark)
    axes1 = np.atleast_1d(plt.subplots(1, n, figsize=(5 * n, 4),
                                       sharey=True)[1])
    for ax, e in zip(axes1, benchmark):
        ax.loglog(np.asarray(times) * 1e3, np.abs(np.asarray(e["simpeg_data"])),
                  "k.-", label="SimPEG")
        ax.loglog(np.asarray(times) * 1e3,
                  np.abs(np.asarray(e["surrogate_data"])),
                  "r--", label="Surrogate")
        ax.set_title(e["name"], fontsize=9)
        ax.set_xlabel("Zeit (ms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    axes1[0].set_ylabel("|dB/dt| (T/s)")
    axes1[0].figure.suptitle("Forward-Vergleich: SimPEG vs Surrogate")
    axes1[0].figure.tight_layout()
    axes1[0].figure.savefig(f"{output_prefix}_forward_compare.png", dpi=200)
    axes1[0].figure.savefig(f"{output_prefix}_forward_compare.pdf")

    axes2 = np.atleast_1d(plt.subplots(1, n, figsize=(5 * n, 5))[1])
    for ax, e in zip(axes2, benchmark):
        z, s = _model_to_depth_profile(np.array(e["true_model"]), thicknesses)
        ax.plot(s, z, "k-", lw=2, label="wahr")
        z, s = _model_to_depth_profile(
            np.array(e["surrogate_model_on_surr_data"]), thicknesses)
        ax.plot(s, z, "r--", label="Surrogate-Inv (Surr-Daten)")
        if e.get("direct_model") is not None:
            z, s = _model_to_depth_profile(np.array(e["direct_model"]),
                                           thicknesses)
            ax.plot(s, z, ":", color="orange", label="NN-direkt")
        if e.get("simpeg_model_on_surr_data") is not None:
            z, s = _model_to_depth_profile(
                np.array(e["simpeg_model_on_surr_data"]), thicknesses)
            ax.plot(s, z, "b--", label="SimPEG-Inv (Surr-Daten)")
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_title(e["name"], fontsize=9)
        ax.set_xlabel("sigma (S/m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes2[0].set_ylabel("Tiefe (m)")
    axes2[0].figure.suptitle("Inversions-Vergleich auf Surrogate-Forward-Daten")
    axes2[0].figure.tight_layout()
    axes2[0].figure.savefig(f"{output_prefix}_inv_compare.png", dpi=200)
    axes2[0].figure.savefig(f"{output_prefix}_inv_compare.pdf")
    print(f"Vergleichs-Plots: {output_prefix}_forward_compare.* / "
          f"{output_prefix}_inv_compare.*")


def run_speed_benchmark(model, norm_stats, inv_model, inv_norm_stats,
                        thicknesses, times, src_location, rx_location,
                        radius, current, device="cuda", n_models=1,
                        n_iterations=500, inv_lr=0.05, reg_weight=0.001,
                        max_iter_simpeg=20, seed=42, output_prefix="speed"):
    """Speed-Benchmark (schaltbar): Surrogate/NN vs. SimPEG - Forward und
    Inversion auf n_models Zufalls-Untergruenden. Ausgabe: Konsole + JSON +
    Balken-Plot (log). SimPEG-Inversion nur mit wenigen Iterationen
    (max_iter_simpeg), damit der Test schnell bleibt.
    """
    import time
    n_layer = len(thicknesses) + 1
    inverter = SurrogateInversion(model, times, device=device,
                                  norm_stats=norm_stats, radius=radius,
                                  current=current)
    rows = []
    for k in range(n_models):
        m = generate_random_1d_model(n_layer, (1e-3, 10.0))
        t0 = time.time()
        d = run_1d_tdem_forward(thicknesses, m, times, src_location,
                                rx_location, radius=radius, current=current)
        t_fwd_sp = time.time() - t0
        t0 = time.time()
        _ = inverter.forward_surrogate(m)
        t_fwd_su = time.time() - t0
        t0 = time.time()
        _ = inverter.invert(d, np.full(n_layer, 1e-2),
                            n_iterations=n_iterations, lr=inv_lr,
                            regularization_weight=reg_weight, verbose=False)
        t_inv_su = time.time() - t0
        t0 = time.time()
        if inv_model is not None:
            _ = invert_direct(inv_model, inv_norm_stats, d, times,
                              radius=radius, current=current, device=device,
                              dead_time=inverter.dead_time)
        t_inv_nn = time.time() - t0
        t0 = time.time()
        invert_simpeg_1d(thicknesses, times, d, radius=radius, current=current,
                         noise=False, max_iter=max_iter_simpeg)
        t_inv_sp = time.time() - t0
        rows.append({"model": k, "simpeg_forward_s": t_fwd_sp,
                     "surrogate_forward_s": t_fwd_su,
                     "surrogate_inversion_s": t_inv_su,
                     "nn_direct_inversion_s": t_inv_nn,
                     "simpeg_inversion_s": t_inv_sp})
        print(f"  Modell {k+1}/{n_models}: Forward SimPEG {t_fwd_sp*1e3:.1f} ms "
              f"vs Surrogate {t_fwd_su*1e3:.2f} ms | Inversion SimPEG "
              f"{t_inv_sp:.1f} s vs Surrogate {t_inv_su:.2f} s vs NN-direkt "
              f"{t_inv_nn*1e3:.1f} ms")
    keys = ["simpeg_forward_s", "surrogate_forward_s", "simpeg_inversion_s",
            "surrogate_inversion_s", "nn_direct_inversion_s"]
    summary = {"n_models": n_models, "radius_m": radius, "current_A": current,
               "rows": rows,
               "median_s": {k: float(np.median([r[k] for r in rows]))
                            for k in keys}}
    with open(f"{output_prefix}_benchmark.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    labels = ["SimPEG\nForward", "Surrogate\nForward", "SimPEG\nInversion",
              "Surrogate\nInversion", "NN direkt\nInversion"]
    vals = [summary["median_s"][k] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, vals)
    ax.set_yscale("log")
    ax.set_ylabel("Zeit (s, log)")
    ax.set_title(f"Speed-Benchmark SimPEG vs Surrogate vs NN-direkt "
                 f"(R={radius} m, I={current} A, {n_models} Modell(e))")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_benchmark.png", dpi=200)
    fig.savefig(f"{output_prefix}_benchmark.pdf")
    print(f"Speed-Benchmark gespeichert: {output_prefix}_benchmark.(png/pdf/json)")
    return summary


def run_pipeline(device="cuda"):
    """Kompletter Lauf (DEV oder FULL), gesteuert ueber CONFIG.

    DEV_MODE = True  -> Parameter aus DEV_CONFIG  (Schnelltest)
    DEV_MODE = False -> Parameter aus FULL_CONFIG (Produktionslauf)

    Der Ablauf ist identisch; nur die Parametergroessen (Proben,
    Epochen, Iterationen, Restarts) unterscheiden sich. Frueher waren
    dies zwei Funktionen (run_quick_test/run_full) mit dupliziertem
    Code - zusammengefuehrt, da run_full ohnehin dieselben Phasen
    durchlief.
    """
    import time
    t0 = time.time()

    cfg = CONFIG
    mode = "DEV MODE - Schnelltest" if DEV_MODE else "FULL MODE - Produktionslauf"
    klassisch = cfg.get("klassische_inversion", KLASSISCHE_INVERSION)
    # Tests innen im trainierten Radius-Bereich halten (Interpolation statt
    # Extrapolation): radius_test auf hoechstens 80 % des oberen Rands klemmen
    cfg = dict(cfg)
    if isinstance(cfg.get("radius"), (tuple, list)):
        cfg["radius_test"] = min(cfg.get("radius_test", cfg["radius"][0]),
                                 0.8 * cfg["radius"][1])
        print(f"radius_test auf {cfg['radius_test']:.1f} m geklemmt "
              f"(80 % von {cfg['radius'][1]:.0f} m, innen im Trainingsbereich)")

    # Eigener zeitstempel-benannter Ordner fuer diesen Lauf
    run_dir = make_run_dir()

    print("=" * 60)
    print(f"{mode} ({cfg['n_samples']} Proben, "
          f"{cfg['epochs']} Epochen)")
    print("=" * 60)

    # --- Gemeinsame Parameter aus CONFIG ---
    n_layer = cfg["n_layer"]
    # Zeiten bis 20 ms
    times = np.logspace(-5, np.log10(0.02), cfg["n_times"])
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])

    # Festes Schichtraster: 12 endliche Schichten + Halbraum
    thicknesses = make_fixed_layer_mesh(
        z_multiplier=cfg["z_multiplier"],
        first_layer=cfg["first_layer"],
        z_max=cfg["z_max"],
    )
    assert len(thicknesses) + 1 == n_layer, (
        f"Raster ({len(thicknesses)}+1) passt nicht zu n_layer={n_layer}"
    )

    # --- Phase 1: Trainingsdaten generieren (multi-core) ---
    print(f"\n--- Phase 1: Datengenerierung ({cfg['n_samples']} Proben) ---")
    data_file = os.path.join(run_dir, "tdem_1d_dev_data.npz")
    models, responses, radii, currents = generate_training_data_1d(
        n_samples=cfg["n_samples"],
        times=times,
        src_location=src_location,
        rx_location=rx_location,
        thicknesses=thicknesses,
        sigma_range=cfg["sigma_range"],
        radius=cfg["radius"],                 # Tupel = konditioniert, Skalar = fix
        current=cfg["current"],
        n_workers=cfg["n_workers"],
        seed=cfg.get("seed", 42),
        output_file=data_file,
        cache_json=os.path.join(
            "tdem_results",
            f"training_data_n{cfg['n_samples']}_s{cfg.get('seed', 42)}.json"),
    )
    print(f"Phase 1 abgeschlossen ({time.time() - t0:.1f}s)")

    # --- Phase 2: Surrogate trainieren ---
    print(f"\n--- Phase 2: Surrogate-Training ({cfg['epochs']} Epochen) ---")
    data = np.load(data_file, allow_pickle=True)
    models = data["models"]
    responses = data["responses"]
    radii = data["radii"] if "radii" in data else None
    currents = data["currents"] if "currents" in data else None
    n_model_params = models.shape[1]
    n_time_channels = len(times)

    model, losses, norm_stats, metrics = train_surrogate_mlp(
        models=models,
        responses=responses,
        times=times,
        n_model_params=n_model_params,
        n_time_channels=n_time_channels,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        device=device,
        hidden_dims=cfg["hidden_dims"],
        radii=radii, currents=currents,   # konditioniert, falls vorhanden
        seed=cfg.get("seed", 42),
        split=tuple(cfg.get("split", (0.6, 0.2, 0.2))),
        # Zum Fortsetzen eines Trainings Checkpoint-Datei angeben:
        # resume_file=os.path.join("tdem_results", "<lauf-id>",
        #                          "tdem_surrogate_checkpoint.pth"),
        checkpoint_file=os.path.join(run_dir,
                                     "tdem_surrogate_checkpoint.pth"),
    )
    print(f"Phase 2 abgeschlossen ({time.time() - t0:.1f}s)")
    print(f"  Finaler Loss: {losses[-1]:.6e}")

    # Finales Modell separat speichern (nur Gewichte, fuer Inferenz)
    torch.save(model.state_dict(),
               os.path.join(run_dir, "surrogate_mlp_final.pth"))

    # --- Surrogate-Qualitaet: RMSE je Partition (Testset = Hold-out) ---
    # Faustregel: Test-RMSE (log10-Raum) < 0.05 = brauchbar fuer Inversion
    rmse = metrics["test_rmse_log10"]
    print(f"  Split {metrics['split']} (learn/val/test = "
          f"{metrics['n_learn']}/{metrics['n_val']}/{metrics['n_test']}, "
          f"seed={metrics['seed']}), best epoch {metrics['best_epoch'] + 1}")
    print(f"  RMSE log10: learning {metrics['train_rmse_log10']:.4f} | "
          f"validation {metrics['val_rmse_log10']:.4f} | "
          f"test {rmse:.4f} "
          f"{'(OK)' if rmse < 0.05 else '(zu hoch - Parameter erhoehen!)'}")

    # --- Phase 2D: End-to-End-Inversionsnetz trainieren (gleicher Split) ---
    inv_model = inv_norm_stats = inv_metrics = None
    if cfg.get("train_inversion_net", True):
        print(f"\n--- Phase 2D: InvNet-Training ({cfg['epochs']} Epochen) ---")
        inv_model, _, inv_norm_stats, inv_metrics = train_inversion_mlp(
            responses=responses, models=models, times=times,
            n_model_params=n_model_params, n_time_channels=n_time_channels,
            epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
            device=device,
            hidden_dims=cfg.get("inv_hidden_dims", [512, 512, 256]),
            radii=radii, currents=currents,
            seed=cfg.get("seed", 42),
            split=tuple(cfg.get("split", (0.6, 0.2, 0.2))),
            checkpoint_file=os.path.join(run_dir,
                                         "tdem_inversion_checkpoint.pth"),
        )
        torch.save(inv_model.state_dict(),
                   os.path.join(run_dir, "inversion_mlp_final.pth"))

    # --- Phase 3: Benchmark ueber kanonische Testmodelle ---
    # Standard-Test fuer ein TDEM-Surrogate: wenige kanonische Modelle
    # (Halbraum, 2-Schicht, duennes tiefes Floez). Je Modell:
    # SimPEG-Forward + Surrogate-Inversion + direkte NN-Inversion,
    # Vergleich mit dem wahren Modell (Median-Faktor 10^median|dlog10|).
    print(f"\n--- Phase 3: Benchmark ({cfg['n_iterations']} Iterationen je Inversion) ---")

    # Totzeit (Ramp-off) fuer die Test-Geometrie; SurrogateInversion
    # rechnet dieselbe Totzeit automatisch aus radius_test/current_test
    t_off = turnoff_exclusion_time(
        cfg.get("radius_test", cfg["radius"]),
        cfg.get("current_test", cfg["current"]),
    )
    print(f"Totzeit Ramp-off (R={cfg.get('radius_test', cfg['radius'])} m, "
          f"I={cfg.get('current_test', cfg['current'])} A): "
          f"t_excl={t_off['t_excl'] * 1e6:.1f} us "
          f"(t_clamp={t_off['t_clamp'] * 1e6:.1f} us, "
          f"tau={t_off['tau'] * 1e6:.2f} us, "
          f"L={t_off['L'] * 1e3:.3f} mH) -> "
          f"{int(np.sum(times < t_off['t_excl']))}/{len(times)} Kanaele "
          f"vor {t_off['t_excl'] * 1e6:.1f} us betroffen")

    inverter = SurrogateInversion(
        model, times, device=device, norm_stats=norm_stats,
        radius=cfg.get("radius_test", 20.0),
        current=cfg.get("current_test", 5.0),
    )
    initial_model = np.array([1e-2] * n_layer)
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))

    # kanonische Testmodelle: Halbraum, 2-Schicht, tiefes Floez (aus CONFIG)
    two_layer = np.full(n_layer, 0.01)
    two_layer[int(np.searchsorted(zb, 20.0)):] = 0.1
    floez_model = make_deep_floez_model(
        thicknesses,
        z_top_m=cfg.get("test_floez_z_top", 60.0),
        thickness_m=cfg.get("test_floez_thickness", 1.0),
        sigma_zone=cfg.get("test_floez_sigma", 1.0),
        sigma_background=cfg.get("test_floez_sigma_bg", 0.01),
    )
    test_models = [
        ("Halbraum 0.01 S/m", np.full(n_layer, 0.01)),
        ("2-Schicht 0.01/0.1 S/m ab 20 m", two_layer),
        (f"Floez z_top={cfg.get('test_floez_z_top', 60.0)} m, "
         f"t={cfg.get('test_floez_thickness', 1.0)} m, "
         f"sigma={cfg.get('test_floez_sigma', 1.0)} S/m", floez_model),
    ]

    benchmark = []
    n_stacks_b = cfg.get("n_stacks", 1024)
    for name, true_model in test_models:
        field_data = run_1d_tdem_forward(
            thicknesses, true_model, times,
            src_location, rx_location,
            radius=cfg.get("radius_test", cfg["radius"]),
            current=cfg.get("current_test", cfg["current"]),
        )
        # Forward-Konsistenz: Surrogate-Forward des wahren Modells vs SimPEG
        fwd_pred = inverter.forward_surrogate(true_model)
        fwd_rmse = float(np.sqrt(np.mean(
            (np.log10(np.abs(fwd_pred) + 1e-30)
             - np.log10(np.abs(field_data) + 1e-30)) ** 2)))
        simpeg_data = field_data.copy()  # un verrauscht fuer Plots
        # leichtes Rausch-Robustness (geseeded, ohne zusaetzlichen SimPEG-Lauf)
        noise_dt = None
        if cfg.get("benchmark_noise", False):
            field_data = add_receiver_noise(
                field_data, times, n_stacks=n_stacks_b,
                seed=cfg.get("seed", 42))
            noise_dt = compute_noise_dt(times, n_stacks=n_stacks_b)
        result = inverter.invert(
            observed_data=field_data,
            initial_model=initial_model,
            n_iterations=cfg["n_iterations"],
            lr=cfg["inv_lr"],
            regularization_weight=cfg["reg_weight"],
            noise_dt=noise_dt,
        )
        direct_result = None
        if inv_model is not None:
            direct_result = invert_direct(
                inv_model, inv_norm_stats, field_data, times,
                radius=cfg.get("radius_test", 20.0),
                current=cfg.get("current_test", 5.0),
                device=device, dead_time=inverter.dead_time,
            )
        # Fairer Inversions-Vergleich: BEIDE Inversionen auf Daten aus dem
        # Surrogate-Forward (kein Forward-Mismatch im Vergleich)
        result_sd = inverter.invert(
            observed_data=fwd_pred,
            initial_model=initial_model,
            n_iterations=cfg["n_iterations"],
            lr=cfg["inv_lr"],
            regularization_weight=cfg["reg_weight"],
            verbose=False,
        )
        simpeg_sd = None
        if klassisch:  # teure SimPEG-Inversion nur wenn eingeschaltet
            simpeg_sd, _ = invert_simpeg_1d(
                thicknesses, times, fwd_pred,
                radius=cfg.get("radius_test", 20.0),
                current=cfg.get("current_test", 5.0),
                noise=False, max_iter=cfg.get("max_iter_simpeg", 150),
            )

        def _med_factor(sol, ref):
            return float(10 ** np.median(
                np.abs(np.log10(sol) - np.log10(ref))))

        entry = {
            "name": name,
            "true_model": true_model.tolist(),
            "surrogate_model": result.tolist(),
            "direct_model": (direct_result.tolist()
                             if direct_result is not None else None),
            "surrogate_median_factor": _med_factor(result, true_model),
            "direct_median_factor": (_med_factor(direct_result, true_model)
                                     if direct_result is not None else None),
            "surrogate_peak_layer": int(np.argmax(result)),
            "true_peak_layer": int(np.argmax(true_model)),
            "forward_rmse_log10_vs_simpeg": fwd_rmse,
            "simpeg_data": simpeg_data.tolist(),
            "surrogate_data": fwd_pred.tolist(),
            "surrogate_model_on_surr_data": result_sd.tolist(),
            "surrogate_median_factor_on_surr_data": _med_factor(
                result_sd, true_model),
            "simpeg_model_on_surr_data": (simpeg_sd.tolist()
                                          if simpeg_sd is not None else None),
            "simpeg_median_factor_on_surr_data": (
                _med_factor(simpeg_sd, true_model)
                if simpeg_sd is not None else None),
        }
        benchmark.append(entry)
        line = (f"  [{name}] Surrogate: Faktor "
                f"{entry['surrogate_median_factor']:.2f}, Peak Schicht "
                f"{entry['surrogate_peak_layer']} (wahr "
                f"{entry['true_peak_layer']})")
        if direct_result is not None:
            line += (f" | NN-direkt: Faktor "
                     f"{entry['direct_median_factor']:.2f}")
        line += (f" | Inv auf Surr-Daten: Surrogate "
                 f"{entry['surrogate_median_factor_on_surr_data']:.2f}")
        if entry.get("simpeg_median_factor_on_surr_data") is not None:
            line += (f", SimPEG "
                     f"{entry['simpeg_median_factor_on_surr_data']:.2f}")
        print(line)

    plot_comparisons(benchmark, thicknesses, times,
                     output_prefix=os.path.join(
                         run_dir, "tdem_dev" if DEV_MODE else "tdem_full"))

    print(f"\nPhase 3 abgeschlossen ({time.time() - t0:.1f}s)")

    # --- Speed-Benchmark (schaltbar): SimPEG vs Surrogate vs NN-direkt ---
    speed = None
    if cfg.get("speed_benchmark", False):
        print("\n--- Speed-Benchmark (SimPEG vs Surrogate vs NN) ---")
        speed = run_speed_benchmark(
            model, norm_stats, inv_model, inv_norm_stats, thicknesses, times,
            src_location, rx_location,
            radius=cfg.get("radius_test", 20.0),
            current=cfg.get("current_test", 5.0),
            device=device, n_models=cfg.get("n_benchmark_models", 1),
            n_iterations=cfg["n_iterations"], inv_lr=cfg["inv_lr"],
            reg_weight=cfg["reg_weight"], max_iter_simpeg=20,
            seed=cfg.get("seed", 42),
            output_prefix=os.path.join(run_dir, "speed"),
        )

    # --- Ergebnis-Export und Visualisierung ---
    surrogate_pred = inverter.forward_surrogate(result)
    rel_error = np.abs(result - true_model) / true_model * 100

    results = {
        "timestamp": datetime.now().isoformat(),
        "mode": "DEV" if DEV_MODE else "FULL",
        "config": cfg,
        "surrogate_rmse_log10": rmse,
        "surrogate_metrics": metrics,
        "inversion_net_metrics": inv_metrics,
        "direct_inverted_model": (direct_result.tolist()
                                  if direct_result is not None else None),
        "final_train_loss": losses[-1],
        "turnoff": {k: float(v) for k, v in t_off.items()},
        "benchmark": benchmark,
        "speed_benchmark": speed,
        "true_model": true_model.tolist(),
        "layer_boundaries": np.cumsum(thicknesses).tolist(),
        "inverted_model": result.tolist(),
        "relative_error_percent": rel_error.tolist(),
        "total_runtime_s": round(time.time() - t0, 1),
    }
    save_results(results, os.path.join(
        run_dir, "tdem_dev_results.json" if DEV_MODE
        else "tdem_full_results.json"))
    plot_results(
        true_model=true_model,
        true_thicknesses=thicknesses,
        inverted_model=result,
        inverted_thicknesses=thicknesses,
        observed_data=field_data,
        surrogate_prediction=surrogate_pred,
        times=times,
        train_losses=losses,
        rmse=rmse,
        output_prefix=os.path.join(run_dir, "tdem_dev"),
        meta={
            "Geometrie": f"Zentralschleife, src=rx=[0,0,0.5] m, "
                         f"R={cfg.get('radius_test')} m, I={cfg.get('current_test')} A",
            "Totzeit": f"t_excl={t_off['t_excl']*1e6:.1f} us "
                       f"(Kanaele darunter ausgeschlossen)",
            "Zeitkanaele": f"{len(times)} log., {times[0]*1e6:.1f} us bis "
                           f"{times[-1]*1e3:.2f} ms",
            "Rauschen": f"benchmark_noise={cfg.get('benchmark_noise')}, "
                        f"n_stacks={cfg.get('n_stacks')} (FGM3D/75, 20 pT/sqrt(Hz))",
            "Seed/Split": f"seed={cfg.get('seed')}, split={cfg.get('split')}",
            "Testmodell": "tiefes Floez "
                          f"z_top={cfg.get('test_floez_z_top')} m, "
                          f"t={cfg.get('test_floez_thickness')} m, "
                          f"sigma={cfg.get('test_floez_sigma')} S/m",
        },
    )

    # --- Vergleich ---
    print("\n" + "=" * 60)
    print("ERGEBNISSE")
    print("=" * 60)
    print(f"Wahres Modell:       {true_model}")
    print(f"Invertiertes Modell: {result}")
    print(f"Relativer Fehler:    "
          f"{np.abs(result - true_model) / true_model * 100}")
    print(f"\nGesamtzeit: {time.time() - t0:.1f}s")
    print("=" * 60)

    print("\n" + "=" * 60)
    print(f"GESAMTLAUFZEIT PROZESS: {time.time() - t0:.1f} s "
          f"({(time.time() - t0) / 60:.1f} min)")
    print("=" * 60)

    # --- Phase 3E (optional): Klassische SimPEG-Referenz-Inversion ---
    # Vergleicht Surrogate- gegen SimPEG-Inversion auf denselben Daten
    # (Trennung von Surrogate-Fehler und Inversionsverhalten).
    if klassisch:
        print("\n" + "=" * 60)
        print("KLASSISCHE REFERENZ-INVERSION (SimPEG vs. Surrogate)")
        print("=" * 60)
        t_ref = time.time()
        run_reference_inversion(
            model=model, norm_stats=norm_stats,
            thicknesses=thicknesses, times=times,
            radius=cfg.get("radius_test", 20.0),
            current=cfg.get("current_test", 5.0),
            device=device,
            output_file=os.path.join(run_dir, "reference_inversion.json"),
            n_reference_models=cfg.get("n_reference_models", 3),
            max_iter_simpeg=cfg.get("max_iter_simpeg", 150),
            plot=True,  # Modell-/Datenvergleich + Floezverfolgung je Modell
        )
        print(f"\nGesamtlaufzeit Referenz-Inversion: "
              f"{time.time() - t_ref:.1f} s "
              f"({(time.time() - t_ref) / 60:.1f} min)")
    


if __name__ == "__main__":
    # Windows/multiprocessing: Spawn-Schutz. Worker-Funktionen muessen aus
    # einer gespeicherten Datei importierbar sein - NICHT aus der Konsole
    # oder einer ungespeicherten Spyder-Zelle starten (sonst kann spawn
    # _init_worker/_forward_worker nicht pickeln). generate_training_data_1d
    # faellt in dem Fall automatisch auf seriell zurueck.
    multiprocessing.freeze_support()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Verfuegbares Geraet: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {vram_gb:.1f} GB")

    # DEV_MODE entscheidet nur noch, welche CONFIG run_pipeline nutzt
    run_pipeline(device=device)