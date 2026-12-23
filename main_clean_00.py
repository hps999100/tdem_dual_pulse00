# -*- coding: utf-8 -*-
# =============================================================================
# TODO (offen; bereits umgesetzte Punkte sind markiert):
# 1. xyz-Empfaengerpunkte: Messpunkte unabhaengig von der Quelle aufnehmbar
#    (Sender anfangs auf [0,0,0]), wie in SimPEG - d. h. rx_location als Liste
#    von xyz-Punkten statt nur ko-lokal [0,0,0.5]; mehrere Empfaenger je
#    Sondierung (Offset-Messungen) ins Inversions-NN uebernehmen.
# 2. Dual-Pulse mit verringerter Stromstaerke: zweiter, schwaecherer Puls fuer
#    bessere Aufloesung in den oberen Bereichen (fruehe Zeiten); dazu
#    Puls-Parameter (z. B. zweiter Stromwert) als zusaetzliche Konditionierung
#    im Inversions-NN.
# 3. Felddaten einlesen: txt/CSV-Datei mit gemessener Kurve - das FGM3D
#    liefert B/dt (= dB/dt, T/s); Einheit beim Einlesen pruefen und nach
#    T/s umrechnen (nT/s -> /1e9, pT/s -> /1e12).
#    (Zeit + dB/dt-Spalten, ggf. mehrere Stationen/Dateien je Lauf) plus
#    Geometrie (Loop-Radius, Strom) -> invert_direct auf die Kurve;
#    Totzeit-Kanaele (t < t_excl) dabei maskieren.
#    Bei vielen Stationen: Batch-Variante von invert_direct (alle Kurven
#    als Matrix in EINEN GPU-Durchlauf) statt einzeln pro Station.
# 4. Darstellung/Umgang mit Unsicherheit (Rauschen/Konfidenz):
#    - Daten-Unsicherheit ist analytisch bekannt (compute_noise_dt) ->
#      Fehlerbalken im Daten-Plot, im JSON reporten
#    - UMGESETZT: MC-Dropout statt K-Ensemble (1 Netz, mc_dropout_n
#      stochastische Durchlaeufe mit Dropout an) -> Median + p16/p84
#      als Konfidenzband im Tiefenprofil + JSON-Export
#    - UMGESETZT: Noise-Augmentation im Training (train_noise +
#      n_stacks_train, on-the-fly geseeded auf die SimPEG-Kurven, plus
#      Noise-Floor-Cut k*noise_dt) -> NN lernt verrauschte Feldkurven
# 5. Stacking/Rauschen im NN als INPUT-Features (offen; derzeit nur
#    Noise-Augmentation + Kanalmaske, NICHT noise_dt/SNR als Feature):
#    - noise_dt je Kanal (oder SNR) als zusaetzliche Input-Features
#      (damit das Netz lernt, welche Zeiten/Channels vertrauenswuerdig
#      sind - Totzeit unten, Rauschdecke oben)
# 6. UMGESETZT: Totzeit-Maske konsistent im TRAINING (train_noise=True):
#    pro Trainingsprobe werden die Kanaele t < turnoff_exclusion_time(R_i, I_i)
#    in _build_inv_features maskiert (auf 0 gesetzt, normalisierter Raum) -
#    Training und Inferenz (invert_direct) sehen dieselbe Maske.
# 7. Dual-Domain-Loss im FFNN (Deep-TEMNet, Remote Sens. 17:264 2025;
#    GJI 246(3) 2025): loss_d = MSE(log10|dB/dt|) + lambda*MSE(linear) -
#    balanciert schwache Spaetkanaele. Config-Switch loss_domain log/dual.
# 8. Realistische fehlende Gates im Training (Kirkby & Miller, GJI 247(1)
#    2026, ggag344): zusaetzlich zur Totzeit-Maske zufaellige Kanaele (auch
#    gebuendelt am Ende = Rauschdecke) maskieren -> Netz lernt Umgang mit
#    unvollstaendigen Feldkurven.
# 9. Early Stopping strikt auf Validation + laengeres Training (Literatur:
#    500-1000 Epochen, Plateau nach ~800 Epochen; derzeit feste Epochenzahl
#    + best-epoch-Checkpoint ueber Validation).
# =============================================================================
# =============================================================================
# REFERENZEN (ML/NN-Inversion & Surrogate fuer TDEM/AEM):
# - Wu et al. 2022: AEM-1D-Inversion per NN (Kurve + Hoehe -> 1D-Profil),
#   ein Durchlauf (wie unser invert_direct)
# - Wu, Huang, Zhao 2024, GJI 238(3):1774, doi:10.1093/gji/ggae244 (PGNN):
#   Physik-Misfit in der Loss + vortrainierter Forward-Approximator;
#   2.7e6 AEM-Sondierungen in Minuten auf normalem PC
# - Yu, Zhang, Yu 2024, Appl. Sci. 14:8883, doi:10.3390/app14198883:
#   CNN-1D-Inversion airborne TDEM, Training aus 2 Modellgeneratoren
# - Deleersnyder, Dudal, Hermans 2024, Comput. Geosci. (arXiv:2311.13998):
#   AI-Surrogate als 3D-Korrektur des 1D-AEM-Modells (nur ~5090 Proben)
# - Bording et al. 2021: NN-Fast-Forward fuer bodengebundenes TDEM,
#   Faktor ~13 schneller, 98 % innerhalb 3 % rel. Fehler
# - GJI 247(1) ggag344, doi:10.1093/gji/ggag344: realistische Rausch-/
#   Trainingsdaten (inkl. Rauschen/Luecken) wichtig fuer NN-AEM-Inversion;
#   RMS-Loss besser als MSE (weniger Oberflaechen-Oszillationen) -> TODO 4/5
# - arXiv:2503.01221: bootstrapped AEM-NN-Inversion mit Netz fuer variable
#   Akquisitionsparameter (vgl. unsere log10(R)/log10(I)-Konditionierung)
# - Qu et al. 2025, Remote Sens. 17:264 (Deep-TEMNet): Dual-Domain-Loss
#   (log+linear) ueber 7 Groessenordnungen dB/dt -> TODO 7
# - Sensors 26:5099 2026 (GGIE): geschlossener Loop GN-Inversion + U-Net,
#   Datenmisfit -71.7 % vs PINN -> Aequivalent: Warm-Start + FFNN-Schleife
# - Shi et al. 2024, GJI 239(1):173 (ggae253): CNN-BiLSTM-Inversion schlaegt
#   Occam bei Schichtdicke/-widerstand
# - JGE 23(4) 2025 (gxag038): Multi-Scale-CNN + Transformer fuer 1D-TEM
# --- TDEM-Geschichte & Detektionsgrenzen (Klassiker) ---
# - Wait 1951/1982: erste transient-EM-Arbeiten (Base-Metal); kommerziell
#   durch Geonics (McNeill). Kaufman & Keller 1983, 'Frequency- and
#   Time-domain Electromagnetic Sounding': Sowjet-TDEM (ZSBZ) der 1960er,
#   Nahfeld-Sondierung; 1D-Forward/Inversion ab 1950-60er fertig.
# - Verma & Malik 1979, Geophysics 44:1862: koinzidente Schleife erkennt
#   leitfaehige Duennschicht bis ~1/14 der Deckschicht-Dicke (SNR-limitiert)
# - Spies 1998 / ASEG 2010 (geotech.ca): Rauschpegel halbieren ==
#   Dipolmoment verdoppeln; Detectability = f(Rauschen, Ziel-Tiefe/-Dicke)
# - Klassik seit den 60ern (EPA/USGS TDEM-Beschreibung): fruehe Gates
#   eng (Totzeit), spaete Gates breit (SNR), tausende Pulse stacken,
#   spaetes t^-5/2-Signal verschwindet im Systemrauschen -> max. Erkundungstiefe
#   = Rauschdecke des jeweiligen Systems (bei uns: k*noise_dt + t_excl)
# - SPEICHER/SPIELRAUM BEI GPU-INVERSION (Checkpointing, batching):
#   * Griewank & Walther 2000 (SIAM J. Sci. Comput. 22:1257, Algorithm 799
#     'Revolve'): optimales Checkpointing im Adjoint-Mode - nur jeden N-ten
#     Zustand speichern, Rest im Backward recomputen (Trade Speicher<->Rechenzeit)
#   * Chen et al. 2016, arXiv:1604.06174: gradient checkpointing fuer NN,
#     O(n)->O(sqrt(n)) Aktivierungs-Speicher bei ~30% mehr Zeit
#   * Kukreja et al. 2022, GMD 15:3815 (Devito/FWI): lossy checkpoint
#     compression (ZFP), Kompressionsfaktor bis 100 mit geringem Einfluss
#     auf Konvergenz/Loesung; AD-FWI braucht Graph-Speicher -> disk-checkpointing
#   * Yang et al. 2014, GJI 196:1492: 3D-AEM-Inversion parallelisiert ueber
#     Sondierungen + lokales Mesh + adaptive soundings (weniger Parameter)
#   * Wu, Huang, Zhao 2024 (PGNN, s.o.): 2.7e6 AEM-Sondierungen in Minuten auf
#     normalem PC (gebatchte NN-Inversion); Chung et al. 2026 (arXiv):
#     neural-operator surrogate: 2.1e6 Sondierungen in 24.9 s auf einer GPU
# =============================================================================
"""
Created on Wed Sep 23 17:31:46 2026

@author: tonih
"""

# =============================================================================
# TDEM Surrogate-Modell - Code-Vorlagen (korrigierte Version)
# =============================================================================
# Dieses File enthaelt Vorlagen fuer alle drei Projektphasen:
#   Phase 1: Trainingsdaten mit SimPEG (Forward: Zufalls-Untergrund
#            -> dB/dt-Kurven) - das Feldgeraet misst spaeter nur die Kurve
#   Phase 2: Inversions-NN trainieren (PyTorch): dB/dt -> Untergrund
#   Phase 3: Benchmark + optional SimPEG-Referenz-Inversion (Vergleich)
#
# Abhaengigkeiten:
#   pip install simpeg torch numpy scipy matplotlib
#
# Hardware: RTX 4070 Mobile (8 GB VRAM) oder Cloud-GPU
#
# Korrigierte Version mit folgenden Fixes:
#   - Netz: TDEMInversionMLP (Inversions-NN, Kurve -> log10 sigma)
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
DEV_MODE = False  # FULL-Produktionslauf (DEV_MODE=True fuer Schnelltest)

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
#   Zeiten 1e-5 bis 50e-3 s (t_max_s)
DEV_CONFIG = {
    # Phase 0: Schichtraster (fix)
    "z_multiplier": 1.25,                    # Dicken-Wachstumsfaktor
    "first_layer": 0.39,  # Dicke 1. Schicht (m)
    "z_max": 265.0,                          # max. Tiefe (m) -> 23 Schichten, 265 m
    "n_layer": 24,                           # 23 Rasterschichten + Halbraum

    # Phase 1: Datengenerierung
    "n_samples": 500,                        # Trainingsproben (DEV: klein fuer schnelles Testen)
    "n_times": 40,                           # Zeitkanaele 1e-5 bis 50e-3 s
    "t_max_s": 0.05,                         # letzte Zeitkanal (s)
    "sigma_range": (1e-4, 10.0),             # Leitfaehigkeit S/m (log-uniform; 1e-4 kommt in der Natur vor)
    "frac_realistic_train": 0.60,         # unbasiert-realistische Modelle (Trend 50/50)
    "frac_anomaly_train": 0.05,           # starke Anomalien (Floez-artig)
    "frac_jumpy_train": 0.10,             # harte Spruenge/blockig (make_jumpy_model); Rest = Zufall (25 %)
    "n_workers": None,                       # CPU-Kerne (None = automatisch)
    # Reproduzierbarkeit + Data Partitioning:
    "seed": 42,                              # Seed fuer Datengenerierung
    "deterministic": True,                  # bit-genaue Reproduzierbarkeit (gleiche GPU/torch)
                                             # und Learning/Val/Test-Split
    "split": (0.6, 0.2, 0.2),                # Learning / Validation / Testing
    "radius": (10.0, 100.0),                 # Schleifenradius-Bereich in m
                                             # (konditioniert; Skalar = fix)
    "current": (1.0, 20.0),                  # Sendestrom-Bereich in A
    "radius_test": 50.0,                     # Geometrie fuer die Phase-3-
    "current_test": 5.0,                     # Tests (Skalar, im Bereich)

    # Phase 2: Inversions-NN trainieren (Kurve -> Untergrund)
    "inv_hidden_dims": [128, 128, 128, 128],      # DEV+Sweep(10k): Empfehlung [128]x4 (test_rmse 0.9597, eval 1.88),
                                             # Sweep siehe sweep_hidden_dims.py
    "use_mc_dropout": True,                 # 1 Netz + mc_dropout_n stochastische
                                             # Durchlaeufe (Dropout an) statt K-Ensemble
    "mc_dropout_n": 32,                      # MC-Dropout-Durchlaeufe fuer p16/p84
    "epochs": 250,                           # Trainingsepochen
    "batch_size": 256,                        # Batch-Groesse (DEV klein)
    "lr": 1e-3,                              # Lernrate
    "loss_type": "rms",                      # "rms" = sqrt(MSE) (Kirkby & Miller 2026:
                                             # weniger Oszillationen) oder "mse"

    # Rauschen / Noise-Floor (FGM3D-Modell, SENSOR_BW_HZ oben; TODO 5/6):
    "train_noise": True,                     # Noise-Augmentation im Training:
                                             # SimPEG-Kurven on-the-fly verrauschen
    "n_stacks_train": (256.0, 4096.0),       # n_stacks je Trainingsprobe
                                             # (Skalar fix oder (min, max) log-uniform)
    "noise_floor_k": 3.0,                    # Cut: Kanaele mit |dB/dt| < k*noise_dt
                                             # werden in NN + SimPEG maskiert

    # Phase 3: Inversion / Multi-Test
    "n_stacks": 1024,                        # Stackings pro Sondierung
                                             # (Feldfall; Rauschen sinkt
                                             #  mit sqrt(n_stacks))

    # Phase-3-Testmodell: tiefes Floez fuer Abbildung/Inversion
    "test_floez_z_top": 60.0,                # Oberkante Floez (m)
    "test_floez_thickness": 1.0,             # Maechtigkeit (m)
    "test_floez_sigma": 1.0,                 # Leitfaehigkeit Floez (S/m)
    "test_floez_sigma_bg": 0.01,             # Nebengestein (S/m)

    # Benchmark-Extras (schnell, schaltbar)
    "benchmark_noise": True,                 # zusaetzlich verrauschte Benchmark-Variante
                                             # (FGM3D-Rauschen); clean wird immer gerechnet
    "speed_benchmark": True,                 # SimPEG-vs-NN Speed-Vergleich
    "n_benchmark_models": 1,                 # Modelle im Speed-Benchmark

    # Phase 3D: Referenz-Inversion (SimPEG)
    "klassische_inversion": False,           # False = SimPEG-Referenz aus
                                             # (spart Minuten pro Lauf)
    "n_reference_models": 3,                 # SimPEG nur fuer wenige
                                             # Testfaelle am Ende (Phase 3E)
    "max_iter_simpeg": 150,                  # Iterationen der klassischen
    "simpeg_alpha_x": 0.02,               # fairere SimPEG-Referenz: Glaettung
                                             # alpha_x=0.02 wie FFNN (1.0 = alt, ueber-glaettet)
                                             # Referenz-Inversion; sollte
                                             # bis zum TargetMisfit oder
                                             # Konvergenz laufen, nicht
                                             # ans Limit (STOP!-Grund im
                                             # Log pruefen)
}


# --- Parameter fuer FULL_MODE (Produktionslauf) ------------------------------
FULL_CONFIG = {
    # Phase 0: Schichtraster (fix)
    "z_multiplier": 1.25,
    "first_layer": 0.39,
    "z_max": 265.0,
    "n_layer": 24,

    # Phase 1: Datengenerierung
    "n_samples": 500000,                   # 500k: bessere Tail-Abdeckung
    "n_times": 40,
    "t_max_s": 0.05,
    "sigma_range": (1e-4, 10.0),
    "frac_realistic_train": 0.60,         # unbasiert-realistische Modelle
    "frac_anomaly_train": 0.05,           # starke Anomalien
    "frac_jumpy_train": 0.10,             # harte Spruenge/blockig; Rest = Zufall (25 %)
    "n_workers": None,
    "seed": 42,                              # Seed Datengenerierung + Split
    "deterministic": True,                  # bit-genaue Reproduzierbarkeit (gleiche GPU/torch)
    "split": (0.6, 0.2, 0.2),                # Learning / Validation / Testing
    "radius": (10.0, 100.0),                 # konditioniert (Bereich)
    "current": (1.0, 20.0),
    "radius_test": 50.0,                     # wie DEV: 50 m / 5 A (Benchmark-
                                             # Geometrie); FFNN-FULL testet zusaetzlich
                                             # 20 m via test_geometries
    "current_test": 5.0,                     # Tests (Skalar, im Bereich)

    # Phase 2: Inversions-NN trainieren
    "inv_hidden_dims": [128, 128, 128, 128],      # FULL: Sweep(10k, n_mc-Eval) empfiehlt [128]x4: bestes test_rmse 0.9537, Rec [128]x4 (0.9597, eval_score 1.88, holdout-Faktor 2.10) -> uebernommen
    "use_mc_dropout": True,                 # 1 Netz + mc_dropout_n stochastische
                                             # Durchlaeufe (Dropout an) statt K-Ensemble
    "mc_dropout_n": 32,                      # MC-Dropout-Durchlaeufe fuer p16/p84
    "epochs": 300,
    "batch_size": 2048,                       # grosszuegig auf der 4070 moeglich
    "lr": 2e-3,                             # Lernrate (linear mit Batch skaliert)
    "loss_type": "rms",                      # "rms" = sqrt(MSE) (Kirkby & Miller 2026:
                                             # weniger Oszillationen) oder "mse"

    # Rauschen / Noise-Floor (FGM3D-Modell, SENSOR_BW_HZ oben; TODO 5/6):
    "train_noise": True,                     # Noise-Augmentation im Training
    "n_stacks_train": (256.0, 4096.0),       # n_stacks je Trainingsprobe (log-uniform)
    "noise_floor_k": 3.0,                    # Cut: |dB/dt| < k*noise_dt -> maskiert

    # Phase 3: Inversion / Multi-Test
    "n_stacks": 1024,                        # wie DEV-validiert (Feldfall)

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
    "n_reference_models": 10,                 # SimPEG nur fuer wenige
                                             # Testfaelle am Ende (Phase 3E)
    "max_iter_simpeg": 150,                  # s. DEV_CONFIG-Kommentar
    "simpeg_alpha_x": 0.02,               # wie DEV: alpha_x=0.02 (statt 1.0)
}


CONFIG = DEV_CONFIG if DEV_MODE else FULL_CONFIG


# =============================================================================
# PHASE 1A: 1D-TDEM-Forward-Modellierung mit SimPEG
# =============================================================================
# Quelle: SimPEG Tutorials (docs.simpeg.xyz)
# Zweck: Generierung von Trainingsdaten fuer 1D-Surrogate-Modelle
# Ausfuehrbar auf: RTX 4070 Mobile (lokal)
# =============================================================================

def make_fixed_layer_mesh(z_multiplier=1.25, first_layer=0.39, z_max=265.0):
    """Erzeugt ein festes Schichtraster fuer die Inversion (Standard bei TDEM).

    Schichtdicken wachsen geometrisch: 1. Schicht first_layer dick,
    jede weitere z_multiplier mal so dick wie die vorige.
    Die letzte Schicht ist endlich; darunter folgt der Halbraum (n_layer Parameter).

    Bei z_multiplier=1.25, first_layer=0.39, z_max=265:
        -> 23 endliche Schichten + Halbraum = 24 Leitfaehigkeiten
        (Rastertiefe exakt 265 m; Zelle bei ~60 m ca. 14 m dick,
         1. Schicht 0.39 m -> feine Aufloesung oben)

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
                              sigma_range=(1e-4, 10.0)):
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


def make_realistic_model(thicknesses, seed=None, sigma_range=(1e-4, 10.0)):
    """Realistischer Untergrund (wenige/keine harten Spruenge): glatter
    log10-sigma-Trend ueber die Tiefe + kleine glatte Schwankungen (~0.3 dex)
    + 0-2 duenne Anomalien (Floez-artig) ab ~8 m Tiefe.
    Trendrichtung (oben->unten) per Zufall 50/50 -> unbasiert.
    Rueckgabe: (n_layer,) inkl. Halbraum, geclippt auf sigma_range."""
    rng = np.random.default_rng(seed)
    zb = np.concatenate(([0.0], np.cumsum(thicknesses)))
    zc = 0.5 * (zb[:-1] + zb[1:])                    # Schichtmitten (n_layer-1)
    zc = np.append(zc, zb[-1] + thicknesses[-1])     # + Halbraum -> n_layer
    s_top = 10 ** rng.uniform(-3.0, 0.5)
    s_bot = 10 ** rng.uniform(-3.0, 0.5)
    if rng.uniform() < 0.5:  # unbasiert: 50 % Trend aufwaerts, 50 % abwaerts
        s_top, s_bot = s_bot, s_top
    log_s = np.log10(s_top) + (np.log10(s_bot) - np.log10(s_top)) * zc / zc[-1]
    smooth = np.cumsum(rng.normal(0.0, 0.15, len(zc)))
    smooth -= np.linspace(smooth[0], smooth[-1], len(zc))
    log_s = log_s + np.clip(smooth, -0.5, 0.5)
    n_an = int(rng.integers(0, 3))                   # 0-2 duenne Anomalien
    for _ in range(n_an):
        k = int(rng.integers(3, len(zc) - 1))
        log_s[k] += rng.uniform(0.5, 1.5)           # +0.5..1.5 dex lokal
    return np.clip(10 ** log_s, sigma_range[0], sigma_range[1])


def make_anomaly_model(thicknesses, seed=None, sigma_range=(1e-4, 10.0)):
    """Realistischer Hintergrund + 2-4 STAERKERE Anomalien (z. B. Graphit-Floez):
    +-0.8..2.5 dex lokal, leitfaehig oder widerstaendig.
    Rueckgabe: (n_layer,) inkl. Halbraum, geclippt auf sigma_range."""
    rng = np.random.default_rng(seed)
    base = make_realistic_model(thicknesses, seed=seed, sigma_range=sigma_range)
    log_s = np.log10(base)
    n_an = int(rng.integers(2, 5))              # 2-4 starke Anomalien
    for _ in range(n_an):
        k = int(rng.integers(2, len(log_s) - 1))
        log_s[k] += rng.uniform(0.8, 2.5) * rng.choice([-1.0, 1.0])
    return np.clip(10 ** log_s, sigma_range[0], sigma_range[1])


def make_jumpy_model(thicknesses, seed=None, sigma_range=(1e-4, 10.0)):
    """Sprunghafter Untergrund (harte Kanten): log-uniform-Hintergrund je
    Schicht + k=1..4 scharfe Spruenge (+-0.8..2.5 dex) an zufaelligen
    Schichtgrenzen (blockig, z. B. mehrfach 2-Schicht-artig). Ziel:
    one-pass NN auf starke Spruenge trainieren.
    Rueckgabe: (n_layer,) inkl. Halbraum, geclippt auf sigma_range."""
    rng = np.random.default_rng(seed)
    log_s = rng.uniform(np.log10(sigma_range[0]), np.log10(sigma_range[1]),
                        size=len(thicknesses) + 1)
    n_j = int(rng.integers(1, 5))               # 1-4 Spruenge
    for _ in range(n_j):
        k = int(rng.integers(1, len(log_s)))  # Sprung ab Schicht k
        log_s[k:] += rng.uniform(0.8, 2.5) * rng.choice([-1.0, 1.0])
    return np.clip(10 ** log_s, sigma_range[0], sigma_range[1])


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

    Array-sicher: radius_m/current_a als Arrays -> t_excl als Array
    (je Probe eigene Geometrie, z. B. Totzeit-Maske im Training, TODO 6).
    """
    L = loop_inductance(radius_m, wire_radius_m, n_turns)
    R_loop = loop_resistance(radius_m, wire_radius_m, n_turns)
    tau = L / (R_loop + r_parallel)
    i_star = clamp_voltage / r_parallel
    # array-sicher (radius_m/current_a duerfen Arrays sein, TODO 6):
    ca = np.asarray(current_a, dtype=np.float64)
    rl = np.asarray(R_loop, dtype=np.float64)
    over = (ca > i_star) & (rl > 0.0)
    t_clamp = np.where(
        over,
        (L / rl) * np.log((clamp_voltage + rl * ca)
                          / (clamp_voltage + rl * i_star)),
        0.0,
    )
    t_excl = t_clamp + tau * np.log(1.0 / residual_fraction)

    def _sc(v):  # Skalar -> float, Array bleibt Array
        a = np.asarray(v, dtype=np.float64)
        return float(a) if a.ndim == 0 else a

    return {"L": _sc(L), "R_loop": _sc(R_loop), "tau": _sc(tau),
            "i_star": _sc(i_star), "t_clamp": _sc(t_clamp),
            "t_excl": _sc(t_excl)}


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

    Trainingsmodelle: u<frac_anomaly -> make_anomaly_model (starke Anomalien),
    u<frac_anomaly+frac_jumpy -> make_jumpy_model (harte Spruenge/blockig),
    u<...+frac_realistic -> make_realistic_model, sonst rein
    zufaellig log-uniform je Schicht (generate_random_1d_model).

    radius/current: wenn als Bereich (min, max) gegeben, wird JE PROBE
    ein Radius/Strom log-uniform gezogen (parametrisiertes Surrogate);
    bei einem Skalar bleibt der Wert fix.
    """
    import numpy as _np

    idx_block, seed = args
    if _WORKER_ARGS is None:
        raise RuntimeError("Worker-Argumente nicht initialisiert")
    (thicknesses, times, src_location, rx_location,
     sigma_range, radius_arg, current_arg, n_layer, block_size,
     frac_realistic, frac_anomaly, frac_jumpy) = _WORKER_ARGS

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
        u = rng.uniform()
        if frac_anomaly > 0.0 and u < frac_anomaly:
            # starke Anomalien (Floez-artig): Hintergrund + 2-4x +-0.8..2.5 dex
            sigma_model = make_anomaly_model(
                thicknesses, seed=int(rng.integers(1 << 31)),
                sigma_range=sigma_range)
        elif frac_jumpy > 0.0 and u < frac_anomaly + frac_jumpy:
            # harte Spruenge (blockig, mehrfach 2-Schicht-artig)
            sigma_model = make_jumpy_model(
                thicknesses, seed=int(rng.integers(1 << 31)),
                sigma_range=sigma_range)
        elif u < frac_anomaly + frac_jumpy + frac_realistic:
            sigma_model = make_realistic_model(
                thicknesses, seed=int(rng.integers(1 << 31)),
                sigma_range=sigma_range)
        else:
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


def training_cache_name(n_samples, seed, sigma_range):
    """Dateiname des Trainings-JSON-Cache. Enthaelt n, seed UND sigma_range,
    damit nach einer Aenderung des sigma-Bereichs keine alten Daten geladen
    werden (vor jedem Lauf wird geprueft, ob passende Daten existieren)."""
    return os.path.join(
        "tdem_results",
        f"training_data_n{n_samples}_s{seed}"
        f"_sig{sigma_range[0]:g}-{sigma_range[1]:g}.json")


def _training_meta(n_samples, seed, sigma_range, radius, current, times,
                   src_location, rx_location, thicknesses, frac_realistic=0.0,
                   frac_anomaly=0.0, frac_jumpy=0.0):
    """Header (meta) eines Trainings-Cache: alle Eingabeparameter, damit beim
    automatischen Laden geprueft werden kann, ob die Datei zum aktuellen Lauf
    passt (Mismatch -> neu generieren statt falsch laden)."""
    def _rng(v):
        return list(v) if isinstance(v, (tuple, list)) else float(v)
    return {
        "n_samples": int(n_samples), "seed": int(seed),
        "sigma_range": [float(sigma_range[0]), float(sigma_range[1])],
        "frac_realistic": float(frac_realistic),
        "frac_anomaly": float(frac_anomaly),
        "frac_jumpy": float(frac_jumpy),
        "model_gen": 4,               # v4: zusaetzlich harte Spruenge (frac_jumpy, make_jumpy_model)
        "radius": _rng(radius), "current": _rng(current),
        "n_times": int(len(times)),
        "t_max_s": float(np.asarray(times)[-1]),
        "src_location": np.asarray(src_location).tolist(),
        "rx_location": np.asarray(rx_location).tolist(),
        "thicknesses": np.asarray(thicknesses).tolist(),
        "created": datetime.now().isoformat(),
    }


def _meta_matches(old, new, keys=("n_samples", "seed", "sigma_range", "radius",
                                 "current", "n_times", "frac_realistic",
                                 "frac_anomaly", "frac_jumpy", "model_gen",
                                 "t_max_s")):
    """True, wenn der Cache-Header `old` zu den aktuellen Parametern `new` passt."""
    for k in keys:
        if k not in old:
            return False
        a, b = old[k], new[k]
        if isinstance(b, list):
            if [float(x) for x in a] != [float(x) for x in b]:
                return False
        elif a != b:
            return False
    return True


def generate_training_data_1d(n_samples, times, src_location, rx_location,
                               thicknesses,
                               sigma_range=(1e-4, 10.0),
                               radius=20.0, current=5.0,
                               n_workers=None, seed=42,
                               output_file="tdem_1d_training_data.npz",
                               cache_json=None, frac_realistic=0.0, frac_anomaly=0.0,
                               frac_jumpy=0.0):
    """Generiert einen 1D-Trainingsdatensatz auf festem Raster (multi-core).

    Trainingsmodelle: frac_realistic als 'realistische' Modelle (glatter
    Trend 50/50 + wenige Anomalien, make_realistic_model), frac_anomaly als
    Modelle mit starken Anomalien (make_anomaly_model), frac_jumpy als
    sprunghafte/blockige Modelle mit harten Kanten (make_jumpy_model),
    Rest rein zufaellig log-uniform je Schicht aus sigma_range
    (generate_random_1d_model).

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

    # JSON-Cache: vorhandene Daten laden statt neu via SimPEG generieren.
    # Header (meta) wird gegen die aktuellen Eingabeparameter geprueft; bei
    # Mismatch wird neu generiert statt falsch zu laden.
    meta_now = _training_meta(n_samples, seed, sigma_range, radius, current,
                              times, src_location, rx_location, thicknesses,
                              frac_realistic=frac_realistic,
                              frac_anomaly=frac_anomaly, frac_jumpy=frac_jumpy)
    if cache_json is not None and os.path.exists(cache_json):
        with open(cache_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        if _meta_matches(d.get("meta", {}), meta_now):
            print(f"Datensatz aus JSON-Cache geladen (Header OK): {cache_json} "
                  f"({len(d['models'])} Proben)")
            return (np.array(d["models"]), np.array(d["responses"]),
                    np.array(d["radii"]), np.array(d["currents"]))
        print(f"Cache {cache_json}: Header passt nicht zu den aktuellen "
              f"Parametern -> wird neu generiert")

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
                   sigma_range, radius, current, n_layer, block_size,
                   frac_realistic, frac_anomaly, frac_jumpy)

    seeds = np.random.SeedSequence(seed).spawn(actual_blocks)
    block_args = [(i, int(s.generate_state(1)[0])) for i, s in enumerate(seeds)]

    print(f"Datengenerierung: {n_samples} Proben "
          f"({1-frac_realistic-frac_anomaly-frac_jumpy:.0%} Zufall / "
          f"{frac_realistic:.0%} realistisch / {frac_anomaly:.0%} Anomalie / "
          f"{frac_jumpy:.0%} Spruenge, {sigma_range[0]}-{sigma_range[1]} S/m, "
          f"seed={seed}) auf "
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
             times=times,
             meta_json=np.array(json.dumps(meta_now)))
    print(f"Datensatz gespeichert: {len(all_models)} Proben in {output_file}")
    if cache_json is not None:
        os.makedirs(os.path.dirname(cache_json) or ".", exist_ok=True)
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump({
                "meta": meta_now,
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
# PHASE 2: Inversions-NN (das einzige Netz: Abklingkurve -> Untergrund)
# =============================================================================
# Das Feldgeraet liefert nur eine dB/dt-Kurve - die Inversion ist damit ein
# reines NN-Problem: Kurve -> sigma in EINEM Forward-Pass (kein Optimierungs-
# loop, kein SimPEG zur Laufzeit). Forward-Modelle kommen ausschliesslich
# aus Phase 1 (SimPEG).
# Trainiert auf den (Kurve, wahres Modell)-Paaren aus Phase 1; getestet
# gegen das jeweilige WAHRE Untergrundmodell (Test-RMSE in log10-sigma auf
# dem Hold-out-Testset + Benchmark-Median-Faktor in Phase 3).
# Wichtig: konsequente Logarithmierung - log10(sigma) als Ziel, log10|dB/dt|
# und log10(t) als Eingabe (Zeitachse log-abgetastet), plus log10(radius)/
# log10(current) als Konditionierung.
# =============================================================================


def save_checkpoint(model, optimizer, scheduler, epoch, train_losses,
                    checkpoint_file="tdem_inversion_checkpoint.pth"):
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
        model: TDEMInversionMLP-Instanz (Architektur muss identisch sein)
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


def _build_inv_features(responses, times, radii=None, currents=None,
                        noise_dt=None, noise_floor_k=0.0, dead_time=0.0,
                        return_mask=False):
    """Eingabematrix fürs Inversionsnetz (log-Raum):
    log10|dB/dt| je Kanal + log10(t) je Kanal + optional log10(radius/current).
    responses: (n, n_times) oder (n_times,); times: (n_times,)

    Maske (return_mask=True -> Rueckgabe (x, mask), mask (n, n_times)):
    Kanal nutzbar, wenn t >= dead_time UND |dB/dt| >= noise_floor_k*noise_dt
    (Rauschdecke; nur wenn noise_floor_k > 0 und noise_dt gegeben).
    dead_time: Skalar oder (n,); noise_dt: (n_times,) oder (n, n_times).
    """
    responses = np.atleast_2d(np.asarray(responses, dtype=np.float64))
    times = np.asarray(times, dtype=np.float64)
    t_log = np.log10(times)
    feats = [np.log10(np.abs(responses) + 1e-30),
             np.broadcast_to(t_log, responses.shape)]
    if radii is not None and currents is not None:
        feats.append(np.log10(np.asarray(radii, dtype=np.float64))[:, None])
        feats.append(np.log10(np.asarray(currents, dtype=np.float64))[:, None])
    x = np.hstack(feats)
    if not return_mask:
        return x
    te = np.asarray(dead_time, dtype=np.float64)
    if te.ndim == 0:
        mask = times[None, :] >= float(te)
    else:
        mask = times[None, :] >= np.atleast_1d(te)[:, None]
    mask = np.broadcast_to(mask, responses.shape)
    if noise_floor_k > 0.0 and noise_dt is not None:
        nd = np.asarray(noise_dt, dtype=np.float64)
        if nd.ndim == 1:
            nd = np.broadcast_to(nd[None, :], responses.shape)
        mask = mask & (np.abs(responses) >= noise_floor_k * nd)
    return x, mask


def train_inversion_mlp(responses, models, times, n_model_params,
                        n_time_channels,
                        epochs=200, batch_size=64, lr=1e-3, device="cuda",
                        hidden_dims=(512, 512, 256),
                        radii=None, currents=None,
                        seed=42, split=(0.6, 0.2, 0.2),
                        checkpoint_every=25,
                        checkpoint_file="tdem_inversion_checkpoint.pth",
                        train_noise=False, n_stacks_train=1024,
                        noise_floor_k=3.0, loss_type="mse"):
    """Trainiert das End-to-End-Inversionsnetz (Kurve -> log10 sigma).

    Nutzt die (Kurve, Modell)-Paare aus Phase 1 (SimPEG-Forward)
    mit festem seed/split -> reproduzierbare 60/20/20-Partition.
    Ziel: log10(sigma) je Schicht (nie negativ); Eingabe: log10|dB/dt|,
    log10(t) je Kanal und Konditionierung - alles z-score-normalisiert.

    train_noise=True: Noise-Augmentation (TODO 5/6) - jede Kurve on-the-fly
    mit FGM3D-Rauschen verrauschen (n_stacks_train: Skalar oder (min, max)
    log-uniform je Probe); Kanaele unter der Totzeit (t_excl aus R_i, I_i)
    bzw. unter der Rauschdecke (noise_floor_k * noise_dt) werden in den
    Features auf 0 gesetzt (normalisierter Raum) - Training und Inferenz
    sehen dieselbe Maske.

    loss_type="rms": RMS-Loss sqrt(MSE) statt MSE - der Gradient wird durch
    den Loss-Wert geteilt, grosse Einzelfehler werden relativ schwaecher
    gewichtet -> weniger Oszillationen (Kirkby & Miller, GJI 247(1) 2026,
    ggag344).

    Rueckgabe: model, train_losses, norm_stats, metrics
    (RMSE in log10-sigma-Raum je Partition; test = Hold-out)
    """
    import copy

    responses = np.atleast_2d(np.asarray(responses, dtype=np.float64))
    if train_noise:
        # Noise-Augmentation + Maske (TODO 5/6): FGM3D-Rauschen on-the-fly,
        # n_stacks je Probe (Skalar oder (min, max) log-uniform)
        rng_n = np.random.default_rng(seed + 777)
        ns = n_stacks_train
        if isinstance(ns, (tuple, list)):
            ns_arr = 10 ** rng_n.uniform(np.log10(float(ns[0])),
                                        np.log10(float(ns[1])),
                                        responses.shape[0])
        else:
            ns_arr = np.full(responses.shape[0], float(ns))
        nd_all = compute_noise_dt(times, n_stacks=ns_arr)
        resp_in = responses + rng_n.normal(0.0, 1.0, responses.shape) * nd_all
        # Totzeit je Probe aus R_i, I_i (TODO 6) - array-sicher
        if radii is not None and currents is not None:
            te_arr = np.atleast_1d(turnoff_exclusion_time(
                np.asarray(radii, dtype=np.float64),
                np.asarray(currents, dtype=np.float64))["t_excl"])
        else:
            te_arr = 0.0
        x_raw, mask = _build_inv_features(
            resp_in, times, radii, currents,
            noise_dt=nd_all, noise_floor_k=noise_floor_k, dead_time=te_arr,
            return_mask=True)
        print(f"  Noise-Augmentation: n_stacks_train={n_stacks_train}, "
              f"noise_floor_k={noise_floor_k} -> im Mittel "
              f"{mask.mean() * len(times):.1f}/{len(times)} Kanaele nutzbar")
    else:
        x_raw, mask = _build_inv_features(responses, times, radii, currents,
                                          return_mask=True)
    y_raw = np.log10(np.asarray(models, dtype=np.float64))
    mu_x, std_x = x_raw.mean(axis=0), x_raw.std(axis=0) + 1e-12
    mu_y, std_y = y_raw.mean(axis=0), y_raw.std(axis=0) + 1e-12
    norm_stats = {"mu_x": mu_x, "std_x": std_x, "mu_y": mu_y, "std_y": std_y}

    # Maske auf die normalisierten Features anwenden: ungueltige Kanaele
    # (Totzeit/Rauschdecke) in den ersten n_time_channels Spalten (log10|dB/dt|)
    # auf 0 setzen - identisch zu invert_direct bei der Inferenz
    x_norm = (x_raw - mu_x) / std_x
    x_norm[:, :n_time_channels][~mask] = 0.0
    x_all = torch.FloatTensor(x_norm).to(device)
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
    if loss_type == "rms":
        # RMS-Loss = sqrt(MSE) (Kirkby & Miller 2026): weniger Oszillationen
        def criterion(pred, target):
            return torch.sqrt(torch.mean((pred - target) ** 2) + 1e-12)
    else:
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


def _inv_input_matrix(inv_norm, data, times, radius=None, current=None,
                      dead_time=0.0, n_stacks=1024, noise_floor_k=3.0):
    """Feature-Matrix (1, n_feat) fuer invert_direct / MC-Dropout - inkl.
    Inferenz-Maske (Totzeit + Rauschdecke auf 0 im normalisierten Raum)."""
    r_arr = np.array([radius], dtype=np.float64) if radius is not None else None
    c_arr = np.array([current], dtype=np.float64) if current is not None else None
    d_arr = np.asarray(data, dtype=np.float64)[None, :]
    nd = (compute_noise_dt(times, n_stacks=n_stacks)
          if noise_floor_k > 0.0 else None)
    x_raw, mask = _build_inv_features(
        d_arr, times, radii=r_arr, currents=c_arr,
        noise_dt=nd, noise_floor_k=noise_floor_k, dead_time=dead_time,
        return_mask=True)
    x = (x_raw - inv_norm["mu_x"]) / inv_norm["std_x"]
    n_times = len(times)
    # Totzeit- + Rauschdecken-Kanaele auf 0 setzen (normalisierter Raum),
    # identisch zum Training (train_noise)
    x[0, :n_times][~mask[0]] = 0.0
    return x


def invert_direct(inv_model, inv_norm, data, times, radius=None, current=None,
                  device="cuda", dead_time=0.0, sigma_bounds=(1e-4, 10.0),
                  n_stacks=1024, noise_floor_k=3.0):
    """Direkte Inversion einer Abklingkurve mit dem trainierten InvNet.

    Parameter:
        inv_model, inv_norm: Rueckgabe von train_inversion_mlp
        data: dB/dt (n_times,)
        times: Zeitkanaele (s)
        radius, current: Konditionierung (falls trainiert)
        dead_time: Kanaele mit t < dead_time werden ausgeblendet
                   (Eingabe auf 0 gesetzt)
        n_stacks / noise_floor_k: Rauschdecke - Kanaele mit
                   |dB/dt| < noise_floor_k * noise_dt(n_stacks) werden
                   zusaetzlich ausgeblendet (auf 0 gesetzt); identisch zum
                   Training (train_noise) und zur SimPEG-Inversion
        sigma_bounds: (min, max) S/m - das Ergebnis wird darauf geklemmt
                   (i. d. R. das Trainings-sigma_range; das NN darf nicht
                   ausserhalb seines Trainingsbereichs erfinden)

    Rueckgabe:
        sigma-Modell (n_layer,) in S/m
    """
    x = _inv_input_matrix(inv_norm, data, times, radius=radius,
                          current=current, dead_time=dead_time,
                          n_stacks=n_stacks, noise_floor_k=noise_floor_k)
    inv_model.eval()
    with torch.no_grad():
        with autocast("cuda"):
            y = inv_model(torch.FloatTensor(x).to(device))
    sigma_log = y.cpu().numpy()[0] * inv_norm["std_y"] + inv_norm["mu_y"]
    return np.clip(10 ** sigma_log, sigma_bounds[0], sigma_bounds[1])


def invert_direct_mc_dropout(inv_model, inv_norm, data, times, radius=None,
                             current=None, device="cuda", dead_time=0.0,
                             sigma_bounds=(1e-4, 10.0), n_stacks=1024,
                             noise_floor_k=3.0, n_mc=32, seed=None):
    """MC-Dropout-Inversion EINES Netzes: n_mc stochastische Durchlaeufe
    (nur Dropout an, BatchNorm bleibt eval -> laufende Statistik; Eingabe
    wird n_mc-fach getilt -> EIN gebatchter GPU-Durchlauf).

    Rueckgabe: (median, p16, p84) in S/m - Quantile in log10-sigma (TODO 4).
    """
    x = _inv_input_matrix(inv_norm, data, times, radius=radius,
                          current=current, dead_time=dead_time,
                          n_stacks=n_stacks, noise_floor_k=noise_floor_k)
    inv_model.eval()
    for _mod in inv_model.modules():
        if isinstance(_mod, nn.Dropout):
            _mod.train()          # nur Dropout stochastisch schalten
    if seed is not None:
        torch.manual_seed(int(seed))   # MC-Dropout reproduzierbar
    with torch.no_grad():
        with autocast("cuda"):
            xb = torch.FloatTensor(x).to(device).repeat(int(n_mc), 1)
            y = inv_model(xb)
    inv_model.eval()
    logS = y.cpu().numpy() * inv_norm["std_y"] + inv_norm["mu_y"]
    logS = np.clip(logS, np.log10(sigma_bounds[0]), np.log10(sigma_bounds[1]))
    return (10 ** np.median(logS, axis=0),
            10 ** np.percentile(logS, 16, axis=0),
            10 ** np.percentile(logS, 84, axis=0))


def invert_direct_ensemble(inv_models, inv_norm, data, times, radius=None,
                           current=None, device="cuda", dead_time=0.0,
                           sigma_bounds=(1e-4, 10.0), n_stacks=1024,
                           noise_floor_k=3.0, n_mc=1, seed=None):
    """Unsicherheits-Inversion: (median, p16, p84) in S/m - Quantile in
    log10-sigma (Median = Schaetzung, p16/p84 = Konfidenzband, TODO 4).

    n_mc > 1 mit EINEM Netz in der Liste -> MC-Dropout
    (invert_direct_mc_dropout); sonst K-Ensemble ueber die Liste
    (je ein Durchlauf, ms-schnell).
    """
    if n_mc > 1 and len(inv_models) == 1:
        return invert_direct_mc_dropout(
            inv_models[0], inv_norm, data, times, radius=radius,
            current=current, device=device, dead_time=dead_time,
            sigma_bounds=sigma_bounds, n_stacks=n_stacks,
            noise_floor_k=noise_floor_k, n_mc=n_mc, seed=seed)
    S = np.stack([invert_direct(mm, inv_norm, data, times, radius=radius,
                                current=current, device=device,
                                dead_time=dead_time, sigma_bounds=sigma_bounds,
                                n_stacks=n_stacks, noise_floor_k=noise_floor_k)
                  for mm in inv_models])
    logS = np.log10(S)
    return (10 ** np.median(logS, axis=0),
            10 ** np.percentile(logS, 16, axis=0),
            10 ** np.percentile(logS, 84, axis=0))


# =============================================================================
# PHASE 3: Benchmark, Auswertung und Plots
# =============================================================================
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
                 observed_data, times, predicted_data=None,
                 train_losses=None, rmse=None,
                 output_prefix="tdem", meta=None,
                 inverted_p16=None, inverted_p84=None):
    """Erstellt Vergleichsgrafiken fuer Berichte.

    Erzeugt drei Abbildungen in einer Figur:
      (1) Trainingsverlust des Surrogates
      (2) Wahres vs. invertiertes Leitfaehigkeitsmodell (Tiefenprofil)
      (3) Beobachtete Daten vs. Vorwaertsantwort des invertierten Modells

    Speichert die Figur als PNG und PDF und zeigt sie an.

    Parameter:
        true_model: Wahres Leitfaehigkeitsmodell (S/m)
        true_thicknesses: Wahre Schichtdicken (m)
        inverted_model: Invertiertes Leitfaehigkeitsmodell (S/m)
        observed_data: Beobachtete / wahre EM-Antwort (dB/dt)
        predicted_data: Vorwaertsantwort des invertierten Modells (optional)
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
        ax.set_title("Inversions-NN-Training" + title_suffix)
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
    ax.plot(s_inv, z_inv, label="Inversion (NN)",
            color="tab:red", linewidth=2, linestyle="--")
    if inverted_p16 is not None and inverted_p84 is not None:
        # p16/p84 sind pro Schicht (n_layer) -> als Tiefenprofil aufblaehen
        # wie z_inv (2*n_layer), sonst Shape-Mismatch in fill_betweenx
        z_p, s_p16 = _model_to_depth_profile(np.array(inverted_p16),
                                             inverted_thicknesses)
        _, s_p84 = _model_to_depth_profile(np.array(inverted_p84),
                                          inverted_thicknesses)
        ax.fill_betweenx(z_p, s_p16, s_p84,
                         color="tab:red", alpha=0.2, label="NN p16-p84")
    ax.set_xscale("log")
    ax.set_xlabel(r"Leitfaehigkeit $\sigma$ (S/m)")
    ax.set_ylabel("Tiefe (m)")
    ax.set_title("Modellvergleich" + title_suffix)
    ax.legend()
    ax.grid(True, alpha=0.3)
    if meta:
        meta_txt = "Eingangsdaten:\n" + "\n".join(
            f"  {k}: {v}" for k, v in meta.items())
        ax.text(0.03, 0.03, meta_txt, transform=ax.transAxes, fontsize=7.5,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))
    panel += 1

    # --- (3) Datenvergleich: gemessen vs. Forward des invertierten Modells ---
    ax = axes[panel]
    ax.loglog(times, np.abs(observed_data), "o-", label="Beobachtete Daten",
              color="black", linewidth=1.5)
    if predicted_data is not None:
        ax.loglog(times, np.abs(predicted_data), "s--",
                  label="SimPEG-Forward(inv. Modell)", color="tab:red",
                  linewidth=1.5)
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
    Hintergrundbereich (1e-4 bis 0.1 S/m), aber keine Graphit-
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

    n_stacks als Array (n,) -> vektorisiert: Rueckgabe (n, n_times),
    eine Zeile je Probe mit eigenem n_stacks (Noise-Augmentation Training).
    """
    if sensor_bw_hz is None:
        sensor_bw_hz = SENSOR_BW_HZ
    gate = np.asarray(times, dtype=np.float64) / 4.0
    bw = np.minimum(1.0 / (2.0 * gate), sensor_bw_hz)
    ns = np.asarray(n_stacks, dtype=np.float64)
    if ns.ndim == 0:
        sigma_b = (noise_density_pt * 1e-12) * np.sqrt(bw) / np.sqrt(ns)
        return sigma_b / gate
    # vektorisiert ueber Proben: n_stacks (n,) -> (n, n_times)
    sigma_b = ((noise_density_pt * 1e-12) * np.sqrt(bw)[None, :]
               / np.sqrt(ns)[:, None])
    return sigma_b / gate[None, :]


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
                     noise=True, max_iter=50, dead_time=0.0,
                     noise_floor_k=3.0, alpha_x=1.0):
    """Klassische SimPEG-Inversion einer 1D-TDEM-Sondung.

    dead_time: Kanaele mit t < dead_time bekommen Gewicht 0 im Misfit
    (std -> 1e30), identisch zur Totzeit-Maske des Inversions-NN -
    damit SimPEG und NN auf GENAU denselben Daten/Annahmen invertieren.
    noise_floor_k: zusaetzlich Kanaele mit |dB/dt| < k*noise_dt bekommen
    Gewicht 0 (std -> 1e30) - identisch zum Noise-Floor-Cut des NN.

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
    std = (np.maximum(noise_dt, 1e-2 * np.abs(observed_data))
           if noise else 1e-4 * np.abs(observed_data))
    if dead_time and dead_time > 0.0:
        # Totzeit-Kanaele maskieren (Gewicht 0), wie beim Inversions-NN
        std = np.where(np.asarray(times) >= dead_time, std, 1e30)
    if noise_floor_k > 0.0 and noise_dt is not None:
        # Rauschdecke: Kanaele unter k*noise_dt maskieren (Gewicht 0),
        # identisch zum Noise-Floor-Cut des Inversions-NN
        nd = np.asarray(noise_dt, dtype=np.float64)
        std = np.where(np.abs(observed_data) >= noise_floor_k * nd, std, 1e30)
    data_obj = sp_data.Data(survey, dobs=observed_data, standard_deviation=std)
    # Tikhonov/Smoothness auf log-Sigma; echtes 1D-TensorMesh aus den
    # Schichtdicken (+ zusaetzliche unterste Zelle fuer den Halbraum)
    h = list(np.diff(np.concatenate(([0.0],
                                     np.cumsum(thicknesses)))))
    h.append(h[-1])
    mesh = TensorMesh([h])
    m_start = np.log(np.array([1e-2] * n_layer))
    reg = regularization.WeightedLeastSquares(
        mesh, mapping=sp_maps.ExpMap(nP=n_layer),
        alpha_s=1e-3, alpha_x=alpha_x, reference_model=np.exp(m_start),
    )
    dmis = data_misfit.L2DataMisfit(data=data_obj, simulation=sim)
    # Beschraenkter Optimierer mit Modellgrenzen im log-Raum:
    # sigma in [1e-4, 10] (Trainingsbereich des Inversions-NN).
    # SimPEG bietet KEINEN L-BFGS-B; ProjectedGradient ist der
    # einzige bound-constrained Optimierer. Das fruehere Bound-
    # Zickzack (Checkerboard 10/0.001) kam vom unregularisierten
    # Regime (beta0_ratio=1e-2 ohne Schedule) - behoben durch
    # beta0=1.0 plus BetaSchedule unten, NICHT durch den Optimierer.
    opt = optimization.ProjectedGradient(
        maxIter=max_iter, maxIterLS=20,
        lower=np.log(1e-4), upper=np.log(10.0),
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


def simpeg_inv_cache_load(cache_file):
    if cache_file and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def simpeg_inv_cached(thicknesses, times, observed_data, radius, current,
                       key,
                       cache_file=os.path.join("tdem_results",
                                                "simpeg_inv_cache.json"),
                       noise_dt=None, noise=True, max_iter=50, dead_time=0.0,
                       noise_floor_k=3.0, alpha_x=1.0):
    """SimPEG-Inversion mit JSON-Cache. Vor dem Lauf wird geprueft, ob fuer
    `key` schon ein Ergebnis vorliegt (dann KEIN SimPEG-Lauf); sonst wird
    invertiert und das Ergebnis gespeichert."""
    cache = simpeg_inv_cache_load(cache_file)
    params = {"radius": float(radius), "current": float(current),
              "max_iter": int(max_iter), "noise": bool(noise),
              "noise_dt_present": noise_dt is not None,
              "dead_time": float(dead_time),
              "noise_floor_k": float(noise_floor_k),
              "alpha_x": float(alpha_x),
              "n_times": int(len(times)),
              "t_max_s": float(np.asarray(times)[-1])}
    hit = cache.get(key)
    if (hit is not None and hit.get("simpeg_model") is not None
            and hit.get("params") == params):
        print(f"  SimPEG-Inv aus Cache (kein SimPEG-Lauf, Header OK): {key}")
        return np.array(hit["simpeg_model"]), np.array(hit["simpeg_dpred"])
    if hit is not None:
        print(f"  SimPEG-Cache-Eintrag {key}: Header/Params abweichend "
              f"-> wird neu gerechnet")
    model, dpred = invert_simpeg_1d(
        thicknesses, times, observed_data, radius=radius, current=current,
        noise_dt=noise_dt, noise=noise, max_iter=max_iter, dead_time=dead_time,
        noise_floor_k=noise_floor_k, alpha_x=alpha_x)
    cache[key] = {
        "params": params,
        "simpeg_model": None if model is None else model.tolist(),
        "simpeg_dpred": None if dpred is None else dpred.tolist(),
    }
    cache["_meta"] = {"created": datetime.now().isoformat(),
                      "hinweis": "SimPEG-Inversions-Cache; jeder Eintrag traegt "
                                 "'params' (Header) - wird vor dem Laden geprueft"}
    if cache_file:
        os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, default=str)
    return model, dpred


def run_reference_inversion(inv_model, inv_norm_stats, thicknesses, times,
                            radius=20.0, current=5.0, device="cuda",
                            n_reference_models=3, seed_start=100,
                            n_stacks=1024, noise=True, dead_time=0.0,
                            max_iter_simpeg=50, output_file=None, plot=True,
                            special_geoms=((80.0, 10.0), (10.0, 2.0)),
                            noise_floor_k=3.0, n_mc=1, alpha_x=1.0):
    """Referenz-Vergleich: klassische SimPEG-Inversion vs. Inversions-NN.

    Fuer n_reference_models Testmodelle (erste Haelfte Floez, zweite Haelfte
    Hintergrund) wird mit SimPEG eine synthetische Sondung gerechnet
    (+ Empfaengerrauschen), darauf invertieren BEIDE Verfahren auf denselben
    Daten: SimPEG (ProjectedGradient, max_iter_simpeg) und das Inversions-NN
    (invert_direct, ein Durchlauf, ms-schnell). Auswertung gegen das wahre
    Modell: Peak-Schicht, Median-Faktor (10^median|dlog10|).

    Geometrie je Modell: Modell 0 mit (radius, current); Modelle 1 und 2
    mit special_geoms[0] bzw. [1] (default: (80 m, 10 A) und (10 m, 2 A));
    alle uebrigen wieder (radius, current). Totzeit t_excl wird pro Geometrie
    neu gerechnet (ausser special_geoms leer -> dead_time-PARAM).
    n_mc > 1: MC-Dropout statt K-Ensemble (ein Netz, n_mc stochastische
    Durchlaeufe) fuer Median + p16/p84.
    """
    import time
    src_location = np.array([0.0, 0.0, 0.5])
    rx_location = np.array([0.0, 0.0, 0.5])
    n_layer = len(thicknesses) + 1
    noise_dt = compute_noise_dt(times, n_stacks=n_stacks) if noise else None
    inv_list = inv_model if isinstance(inv_model, (list, tuple)) else [inv_model]

    geoms = [(float(radius), float(current))] * n_reference_models
    for j, g in enumerate(special_geoms or []):
        if j + 1 < n_reference_models:
            geoms[j + 1] = (float(g[0]), float(g[1]))
    summary = {"n_reference_models": n_reference_models,
               "radius_m": radius, "current_A": current,
               "geometries": geoms,
               "n_stacks": n_stacks, "noise": noise, "dead_time_s": dead_time,
               "noise_floor_k": noise_floor_k,
               "models": []}
    for k in range(n_reference_models):
        seed = seed_start + k
        n_floez = (n_reference_models + 1) // 2
        if k < n_floez:
            true_model = make_test_model(thicknesses, seed=seed)
            model_class = "floez"
        else:
            true_model = make_background_model(thicknesses, seed=seed)
            model_class = "background"
        r_k, c_k = geoms[k]
        te_k = (turnoff_exclusion_time(r_k, c_k)["t_excl"]
                if special_geoms else dead_time)
        t0 = time.time()
        field_data = run_1d_tdem_forward(
            thicknesses, true_model, times,
            src_location, rx_location, radius=r_k, current=c_k)
        observed_data = field_data.copy()
        if noise:
            observed_data = add_receiver_noise(
                observed_data, times, n_stacks=n_stacks, seed=seed + 10000)

        # 1) klassische SimPEG-Inversion (Referenz, minuten-schnell);
        #    Ergebnis-Cache: vor dem Lauf pruefen, ob schon gerechnet
        skey = (f"ref:seed{seed}:r{r_k:.3f}:i{c_k:.3f}"
                f":mi{max_iter_simpeg}:n{int(noise)}:st{n_stacks}"
                f":te{te_k:.3e}:nk{noise_floor_k:.1f}")
        simpeg_model, _ = simpeg_inv_cached(
            thicknesses, times, observed_data, r_k, c_k, skey,
            noise_dt=noise_dt, noise=noise, max_iter=max_iter_simpeg,
            dead_time=te_k, noise_floor_k=noise_floor_k, alpha_x=alpha_x)
        # 2) Inversions-NN (Ensemble: Median + p16/p84, K Durchlaeufe a ~ms)
        nn_model, nn_p16, nn_p84 = invert_direct_ensemble(
            inv_list, inv_norm_stats, observed_data, times,
            radius=r_k, current=c_k, device=device,
            dead_time=te_k, n_stacks=n_stacks, noise_floor_k=noise_floor_k,
            n_mc=n_mc, seed=seed)
        t_el = time.time() - t0

        def _med_factor(sol):
            return float(10 ** np.median(
                np.abs(np.log10(sol) - np.log10(true_model))))

        res_k = {"seed": seed, "runtime_s": round(t_el, 1),
                 "model_class": model_class,
                 "radius_m": r_k, "current_A": c_k, "t_excl_s": te_k,
                 "true_model": true_model.tolist(),
                 "nn_model": nn_model.tolist(),
                 "nn_p16": nn_p16.tolist(),
                 "nn_p84": nn_p84.tolist(),
                 "nn_median_factor": _med_factor(nn_model),
                 "nn_peak_layer": int(np.argmax(nn_model)),
                 "true_peak_layer": int(np.argmax(true_model)),
                 "observed_data": observed_data.tolist(),
                 "true_dpred": field_data.tolist()}
        if simpeg_model is not None:
            res_k["simpeg_model"] = simpeg_model.tolist()
            res_k["simpeg_median_factor"] = _med_factor(simpeg_model)
            res_k["simpeg_peak_layer"] = int(np.argmax(simpeg_model))
        summary["models"].append(res_k)
        line = (f"Modell {k+1}/{n_reference_models} (seed {seed}, "
                f"{model_class}, R={r_k:.0f} m, I={c_k:.1f} A): "
                f"NN Faktor {res_k['nn_median_factor']:.2f}, "
                f"Peak {res_k['nn_peak_layer']} "
                f"(wahr {res_k['true_peak_layer']})")
        if simpeg_model is not None:
            line += (f" | SimPEG Faktor {res_k['simpeg_median_factor']:.2f}, "
                     f"Peak {res_k['simpeg_peak_layer']}")
        line += f" | {t_el:.1f} s"
        print(line)

    both = [m for m in summary["models"] if "simpeg_model" in m]
    if both:
        nn_f = [m["nn_median_factor"] for m in both]
        sp_f = [m["simpeg_median_factor"] for m in both]
        summary["median_nn_factor"] = float(np.median(nn_f))
        summary["median_simpeg_factor"] = float(np.median(sp_f))
        print(f"\nMedian-Faktor ueber alle Referenzmodelle: "
              f"NN {summary['median_nn_factor']:.2f} vs SimPEG "
              f"{summary['median_simpeg_factor']:.2f}")

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        print(f"Referenz-Inversion gespeichert: {output_file}")
        # kompakte Review-Dateien (flach, ohne Arrays) zum Durchgeben/Weiterverarbeiten
        base = output_file[:-5] if output_file.endswith(".json") else output_file
        review = {
            "meta": {"created": datetime.now().isoformat(),
                     "n_reference_models": n_reference_models,
                     "seed_start": seed_start, "radius_m": radius,
                     "current_A": current, "geometries": geoms,
                     "n_stacks": n_stacks,
                     "noise": noise, "dead_time_s": dead_time,
                     "noise_floor_k": noise_floor_k,
                     "max_iter_simpeg": max_iter_simpeg,
                     "median_nn_factor": summary.get("median_nn_factor"),
                     "median_simpeg_factor": summary.get("median_simpeg_factor")},
            "models": [{
                "seed": mm["seed"], "model_class": mm["model_class"],
                "runtime_s": mm["runtime_s"],
                "radius_m": mm["radius_m"], "current_A": mm["current_A"],
                "t_excl_s": mm["t_excl_s"],
                "true_peak_layer": mm["true_peak_layer"],
                "nn_peak_layer": mm["nn_peak_layer"],
                "nn_median_factor": mm["nn_median_factor"],
                "simpeg_peak_layer": mm.get("simpeg_peak_layer"),
                "simpeg_median_factor": mm.get("simpeg_median_factor"),
            } for mm in summary["models"]],
        }
        with open(base + "_review.json", "w", encoding="utf-8") as f:
            json.dump(review, f, indent=2, ensure_ascii=False)
        import csv
        with open(base + "_review.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "model_class", "radius_m", "current_A",
                        "t_excl_s", "runtime_s", "true_peak_layer",
                        "nn_peak_layer", "nn_median_factor",
                        "simpeg_peak_layer", "simpeg_median_factor"])
            for r in review["models"]:
                w.writerow([r["seed"], r["model_class"], r["radius_m"],
                            r["current_A"], f"{r['t_excl_s']:.3e}",
                            r["runtime_s"],
                            r["true_peak_layer"], r["nn_peak_layer"],
                            f"{r['nn_median_factor']:.3f}",
                            r["simpeg_peak_layer"],
                            None if r["simpeg_median_factor"] is None
                            else f"{r['simpeg_median_factor']:.3f}"])
        print(f"Review-Export (flach, zum Durchgeben): {base}_review.json / "
              f"{base}_review.csv")

    if plot:
        import matplotlib.pyplot as plt
        n = len(summary["models"])
        ncols = min(n, 5)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(4.5 * ncols, 5 * nrows),
                                  sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[n:]:
            ax.axis("off")
        for ax, mm in zip(axes, summary["models"]):
            z, s = _model_to_depth_profile(np.array(mm["true_model"]),
                                           thicknesses)
            ax.plot(s, z, "k-", lw=2, label="wahr")
            if "simpeg_model" in mm:
                z, s = _model_to_depth_profile(
                    np.array(mm["simpeg_model"]), thicknesses)
                ax.plot(s, z, "b--", label="SimPEG-Inv")
            z, s = _model_to_depth_profile(np.array(mm["nn_model"]),
                                           thicknesses)
            ax.plot(s, z, "r--", label="NN-Inv")
            ax.set_xscale("log")
            ax.set_title(f"seed {mm['seed']} ({mm['model_class']}, "
                         f"R={mm['radius_m']:.0f} m, I={mm['current_A']:.1f} A)",
                         fontsize=8)
            ax.set_xlabel("sigma (S/m)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Tiefe (m)")
        fig.suptitle("Referenz-Inversion: SimPEG vs Inversions-NN")
        fig.tight_layout()
        out_dir = os.path.dirname(output_file) if output_file else "."
        png_path = os.path.join(out_dir, "reference_inversion_models.png")
        plt.savefig(png_path, dpi=150)
        plt.savefig(os.path.join(out_dir, "reference_inversion_models.pdf"))
        print(f"Grafik gespeichert: {png_path}")
    return summary


def plot_comparisons(benchmark, thicknesses, output_prefix="tdem"):
    """Inversions-Vergleich je Benchmark-Modell:
    wahr vs NN-Inv vs (optional) SimPEG-Inv - alle auf denselben
    SimPEG-Forward-Daten (fairer Vergleich)."""
    n = len(benchmark)
    axes = np.atleast_1d(plt.subplots(1, n, figsize=(5 * n, 5))[1])
    for ax, e in zip(axes, benchmark):
        z, s = _model_to_depth_profile(np.array(e["true_model"]), thicknesses)
        ax.plot(s, z, "k-", lw=2, label="wahr")
        z, s = _model_to_depth_profile(np.array(e["nn_model"]), thicknesses)
        ax.plot(s, z, "r--", label="NN-Inv (clean)")
        if e.get("nn_p16") is not None:
            z, s_lo = _model_to_depth_profile(np.array(e["nn_p16"]),
                                              thicknesses)
            _, s_hi = _model_to_depth_profile(np.array(e["nn_p84"]),
                                             thicknesses)
            ax.fill_betweenx(z, s_lo, s_hi, color="tab:red", alpha=0.2,
                             label="NN p16-p84")
        if e.get("nn_model_noisy") is not None:
            z, s = _model_to_depth_profile(np.array(e["nn_model_noisy"]),
                                           thicknesses)
            ax.plot(s, z, ":", color="tab:orange", label="NN-Inv (verrauscht)")
        if e.get("simpeg_model") is not None:
            z, s = _model_to_depth_profile(np.array(e["simpeg_model"]),
                                           thicknesses)
            ax.plot(s, z, "b--", label="SimPEG-Inv")
        ax.set_xscale("log")
        ax.set_title(e["name"], fontsize=9)
        ax.set_xlabel("sigma (S/m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Tiefe (m)")
    axes[0].figure.suptitle("Inversions-Vergleich (SimPEG-Forward-Daten)")
    axes[0].figure.tight_layout()
    axes[0].figure.savefig(f"{output_prefix}_inv_compare.png", dpi=200)
    axes[0].figure.savefig(f"{output_prefix}_inv_compare.pdf")
    print(f"Vergleichs-Plot: {output_prefix}_inv_compare.*")


def run_speed_benchmark(inv_model, inv_norm_stats, thicknesses, times,
                        src_location, rx_location, radius, current,
                        device="cuda", n_models=1, max_iter_simpeg=20,
                        seed=42, dead_time=0.0, output_prefix="speed"):
    """Speed-Benchmark (schaltbar): SimPEG (Forward + Inversion) vs
    Inversions-NN (ein Durchlauf) auf n_models Zufalls-Untergruenden.
    SimPEG-Inversion nur mit wenigen Iterationen (max_iter_simpeg),
    damit der Test schnell bleibt. Ausgabe: Konsole + JSON + Balken-Plot.
    """
    import time
    n_layer = len(thicknesses) + 1
    if dead_time is None:
        dead_time = turnoff_exclusion_time(radius, current)["t_excl"]
    rows = []
    for k in range(n_models):
        m = generate_random_1d_model(n_layer, (1e-4, 10.0))
        t0 = time.time()
        d = run_1d_tdem_forward(thicknesses, m, times, src_location,
                                rx_location, radius=radius, current=current)
        t_fwd_sp = time.time() - t0
        t0 = time.time()
        invert_simpeg_1d(thicknesses, times, d, radius=radius, current=current,
                         noise=False, max_iter=max_iter_simpeg,
                         dead_time=dead_time)
        t_inv_sp = time.time() - t0
        t0 = time.time()
        _ = invert_direct(inv_model, inv_norm_stats, d, times,
                          radius=radius, current=current, device=device,
                          dead_time=dead_time)
        t_inv_nn = time.time() - t0
        rows.append({"model": k, "simpeg_forward_s": t_fwd_sp,
                     "simpeg_inversion_s": t_inv_sp,
                     "nn_inversion_s": t_inv_nn})
        print(f"  Modell {k+1}/{n_models}: Forward SimPEG "
              f"{t_fwd_sp*1e3:.1f} ms | Inversion SimPEG {t_inv_sp:.1f} s "
              f"vs NN {t_inv_nn*1e3:.2f} ms")
    keys = ["simpeg_forward_s", "simpeg_inversion_s", "nn_inversion_s"]
    summary = {"n_models": n_models, "radius_m": radius, "current_A": current,
               "rows": rows,
               "median_s": {k: float(np.median([r[k] for r in rows]))
                            for k in keys}}
    with open(f"{output_prefix}_benchmark.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    labels = ["SimPEG\nForward", "SimPEG\nInversion", "NN\nInversion"]
    vals = [summary["median_s"][k] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(labels, vals)
    ax.set_yscale("log")
    ax.set_ylabel("Zeit (s, log)")
    ax.set_title(f"Speed-Benchmark SimPEG vs Inversions-NN "
                 f"(R={radius} m, I={current} A, {n_models} Modell(e))")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_benchmark.png", dpi=200)
    fig.savefig(f"{output_prefix}_benchmark.pdf")
    print(f"Speed-Benchmark gespeichert: {output_prefix}_benchmark.(png/pdf/json)")
    return summary


def apply_deterministic(cfg):
    """Bit-genaue Reproduzierbarkeit auf gleicher GPU/torch-Version:
    deterministische CUDA-Algorithmen + CUBLAS-Workspace-Config (muss vor der
    ersten CUDA-Matmul gesetzt sein). Config-Key "deterministic": True."""
    if not cfg.get("deterministic", False):
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    print("Deterministischer Modus aktiv: torch.use_deterministic_algorithms(True), "
          "CUBLAS_WORKSPACE_CONFIG=:4096:8")


def run_pipeline(device="cuda"):
    """Kompletter Lauf (DEV oder FULL), gesteuert ueber CONFIG.

    DEV_MODE = True  -> Parameter aus DEV_CONFIG  (Schnelltest)
    DEV_MODE = False -> Parameter aus FULL_CONFIG (Produktionslauf)

    Ablauf:
      Phase 1: SimPEG generiert die Trainingsdaten (Zufalls-Untergruende
               -> dB/dt-Kurven, multi-core, JSON-Cache vermeidet Neu-Rechnung)
      Phase 2: Inversions-NN trainieren: dB/dt (+log10 t, log10 R, log10 I)
               -> log10(sigma); 60/20/20 Split, Hold-out-Test-RMSE;
               optional Noise-Augmentation + Noise-Floor-Cut (train_noise,
               noise_floor_k) - Maske in Training UND Inferenz identisch
      Phase 3: Benchmark auf kanonischen Modellen (Halbraum, 2-Schicht,
               tiefes Floez): SimPEG-Forward -> NN-Inversion -> Vergleich
               mit dem wahren Modell; optional Rauschen; optional SimPEG-
               Referenz-Inversion; Speed-Benchmark; JSON + Plots
      Phase 3E (optional): SimPEG-Referenz-Inversion auf wenigen Modellen
    """
    import time
    t0 = time.time()

    cfg = CONFIG
    mode = "DEV MODE - Schnelltest" if DEV_MODE else "FULL MODE - Produktionslauf"
    klassisch = cfg.get("klassische_inversion", KLASSISCHE_INVERSION)
    # Tests innen im trainierten Radius-Bereich halten (Interpolation statt
    # Extrapolation): radius_test auf hoechstens 80 % des oberen Rands klemmen
    cfg = dict(cfg)
    apply_deterministic(cfg)
    if isinstance(cfg.get("radius"), (tuple, list)):
        cfg["radius_test"] = min(cfg.get("radius_test", cfg["radius"][0]),
                                 0.8 * cfg["radius"][1])
        print(f"radius_test auf {cfg['radius_test']:.1f} m geklemmt "
              f"(80 % von {cfg['radius'][1]:.0f} m, innen im Trainingsbereich)")
    radius_test = cfg.get("radius_test", 20.0)
    current_test = cfg.get("current_test", 5.0)

    # Eigener zeitstempel-benannter Ordner fuer diesen Lauf
    run_dir = make_run_dir()

    print("=" * 60)
    print(f"{mode} ({cfg['n_samples']} Proben, "
          f"{cfg['epochs']} Epochen)")
    print("=" * 60)

    # --- Gemeinsame Parameter aus CONFIG ---
    n_layer = cfg["n_layer"]
    # Zeiten bis 20 ms
    times = np.logspace(-5, np.log10(cfg["t_max_s"]), cfg["n_times"])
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

    # --- Phase 1: Trainingsdaten generieren (SimPEG, multi-core) ---
    print(f"\n--- Phase 1: Datengenerierung SimPEG ({cfg['n_samples']} Proben) ---")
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
        cache_json=training_cache_name(cfg["n_samples"], cfg.get("seed", 42),
                                       cfg["sigma_range"]),
        frac_realistic=cfg.get("frac_realistic_train", 0.0),
        frac_anomaly=cfg.get("frac_anomaly_train", 0.0),
        frac_jumpy=cfg.get("frac_jumpy_train", 0.0),
    )
    print(f"Phase 1 abgeschlossen ({time.time() - t0:.1f}s)")

    # --- Phase 2: Inversions-NN trainieren ---
    # (models/responses/radii/currents kommen direkt aus Phase 1 - auch wenn
    #  sie aus dem JSON-Cache geladen wurden, liegt hier keine .npz vor)
    use_mc = bool(cfg.get("use_mc_dropout", True))
    n_ens = 1 if use_mc else int(cfg.get("n_ensemble", 1))
    n_mc = int(cfg.get("mc_dropout_n", 32)) if (use_mc and n_ens == 1) else 1
    print(f"\n--- Phase 2: Inversions-NN-Training ({cfg['epochs']} Epochen, "
          + (f"MC-Dropout n_mc={n_mc}" if n_mc > 1 else f"Ensemble K={n_ens}")
          + (", train_noise=True (Noise-Augmentation + Floor-Cut)"
             if cfg.get("train_noise", False) else "")
          + f", loss_type={cfg.get('loss_type', 'mse')}) ---")
    n_model_params = models.shape[1]
    n_time_channels = len(times)

    inv_models = []
    metrics_list = []
    losses = None
    for k in range(n_ens):
        # neues Init je Mitglied (reproduzierbar), GLEICHER Split (seed-Param)
        torch.manual_seed(int(cfg.get("seed", 42)) + 1000 * k)
        inv_k, losses_k, inv_norm_stats, metrics_k = train_inversion_mlp(
            responses=responses,
            models=models,
            times=times,
            n_model_params=n_model_params,
            n_time_channels=n_time_channels,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            device=device,
            hidden_dims=cfg["inv_hidden_dims"],
            radii=radii, currents=currents,   # konditioniert, falls vorhanden
            seed=cfg.get("seed", 42),
            split=tuple(cfg.get("split", (0.6, 0.2, 0.2))),
            train_noise=cfg.get("train_noise", False),
            n_stacks_train=cfg.get("n_stacks_train", cfg.get("n_stacks", 1024)),
            noise_floor_k=cfg.get("noise_floor_k", 3.0),
            loss_type=cfg.get("loss_type", "mse"),
            checkpoint_file=os.path.join(
                run_dir, f"tdem_inversion_checkpoint_ens{k}.pth"),
        )
        inv_models.append(inv_k)
        metrics_list.append(metrics_k)
        if k == 0:
            losses = losses_k
        torch.save(inv_k.state_dict(),
                   os.path.join(run_dir, f"inversion_mlp_final_ens{k}.pth"))
        print(f"  Ensemble {k+1}/{n_ens}: test-RMSE log10(sigma)="
              f"{metrics_k['test_rmse_log10_sigma']:.4f}")
    inv_model = inv_models[0]   # Kompatibilitaet (einzeln, z. B. Speed-Benchmark)
    metrics = metrics_list[0]
    print(f"Phase 2 abgeschlossen ({time.time() - t0:.1f}s)")
    print(f"  Ensemble-Mittel test-RMSE log10(sigma): "
          f"{float(np.mean([m['test_rmse_log10_sigma'] for m in metrics_list])):.4f}")

    # Finales Modell separat speichern (nur Gewichte, fuer Inferenz/Feld)
    torch.save(inv_model.state_dict(),
               os.path.join(run_dir, "inversion_mlp_final.pth"))

    # --- Netz-Qualitaet: RMSE je Partition (Testset = Hold-out) ---
    # Faustregel: Test-RMSE (log10-sigma) < 0.05 = brauchbar
    rmse = metrics["test_rmse_log10_sigma"]
    print(f"  Split {metrics['split']} (learn/val/test = "
          f"{metrics['n_learn']}/{metrics['n_val']}/{metrics['n_test']}, "
          f"seed={metrics['seed']}), best epoch {metrics['best_epoch'] + 1}")
    print(f"  RMSE log10(sigma): learning {metrics['train_rmse_log10_sigma']:.4f} | "
          f"validation {metrics['val_rmse_log10_sigma']:.4f} | "
          f"test {rmse:.4f} "
          f"{'(OK)' if rmse < 0.05 else '(zu hoch - mehr Proben/Parameter!)'}")

    # --- Phase 3: Benchmark ueber kanonische Testmodelle ---
    # Standard-Test: wenige kanonische Modelle (Halbraum, 2-Schicht, duennes
    # tiefes Floez). Je Modell: SimPEG-Forward (+ optional Rauschen) ->
    # NN-Inversion -> Vergleich mit dem wahren Modell (Median-Faktor).
    print("\n--- Phase 3: Benchmark (kanonische Modelle, NN-Inversion) ---")

    # Totzeit (Ramp-off) fuer die Test-Geometrie
    t_off = turnoff_exclusion_time(radius_test, current_test)
    print(f"Totzeit Ramp-off (R={radius_test} m, I={current_test} A): "
          f"t_excl={t_off['t_excl'] * 1e6:.1f} us "
          f"(t_clamp={t_off['t_clamp'] * 1e6:.1f} us, "
          f"tau={t_off['tau'] * 1e6:.2f} us, "
          f"L={t_off['L'] * 1e3:.3f} mH) -> "
          f"{int(np.sum(times < t_off['t_excl']))}/{len(times)} Kanaele "
          f"vor {t_off['t_excl'] * 1e6:.1f} us betroffen")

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

    def _med_factor(sol, ref):
        return float(10 ** np.median(np.abs(np.log10(sol) - np.log10(ref))))

    benchmark = []
    n_stacks_b = cfg.get("n_stacks", 1024)
    nfk = float(cfg.get("noise_floor_k", 3.0))
    nd_b = compute_noise_dt(times, n_stacks=n_stacks_b)
    for mi, (name, true_model) in enumerate(test_models):
        field_data = run_1d_tdem_forward(
            thicknesses, true_model, times,
            src_location, rx_location,
            radius=radius_test, current=current_test,
        )
        simpeg_data = field_data.copy()  # unverrauscht fuer Plots
        if mi == 0:
            # nutzbares Fenster (Totzeit + Rauschdecke) am 1. Modell loggen
            _, mw = _build_inv_features(
                field_data[None, :], times,
                radii=np.array([radius_test]),
                currents=np.array([current_test]),
                noise_dt=nd_b, noise_floor_k=nfk,
                dead_time=t_off["t_excl"], return_mask=True)
            use = mw[0]
            if use.any():
                print(f"Nutzbares Fenster (R={radius_test} m, I={current_test} A, "
                      f"n_stacks={n_stacks_b}, k={nfk:g}): "
                      f"{int(use.sum())}/{len(times)} Kanaele, "
                      f"t = {times[use][0]*1e6:.1f} us .. "
                      f"{times[use][-1]*1e3:.2f} ms "
                      f"(maskiert: Totzeit t<{t_off['t_excl']*1e6:.1f} us und "
                      f"Rauschdecke |dB/dt|<{nfk:g}*noise_dt)")
            else:
                print("Nutzbares Fenster: KEIN Kanal oberhalb Totzeit+Rauschdecke!")
        # NN-Inversion (Ensemble: Median + p16/p84) auf dem sauberen
        # SimPEG-Forward (reiner Modellfehler)
        nn_model, nn_p16, nn_p84 = invert_direct_ensemble(
            inv_models, inv_norm_stats, field_data, times,
            radius=radius_test, current=current_test,
            device=device, dead_time=t_off["t_excl"],
            sigma_bounds=tuple(cfg["sigma_range"]),
            n_stacks=n_stacks_b, noise_floor_k=nfk, n_mc=n_mc,
            seed=cfg.get("seed", 42) + mi,
        )
        # zusaetzlich verrauschte Variante (Feldrealitaet, geseeded)
        nn_model_noisy = None
        field_data_noisy = None
        if cfg.get("benchmark_noise", False):
            field_data_noisy = add_receiver_noise(
                field_data.copy(), times, n_stacks=n_stacks_b,
                seed=cfg.get("seed", 42))
            nn_model_noisy, _, _ = invert_direct_ensemble(
                inv_models, inv_norm_stats, field_data_noisy, times,
                radius=radius_test, current=current_test,
                device=device, dead_time=t_off["t_excl"],
                sigma_bounds=tuple(cfg["sigma_range"]),
                n_stacks=n_stacks_b, noise_floor_k=nfk, n_mc=n_mc,
                seed=cfg.get("seed", 42) + 5000 + mi,
            )
        # SimPEG-Referenz auf der Feld-Kurve (ggf. verrauscht)
        simpeg_model = None
        if klassisch:  # teure SimPEG-Inversion nur wenn eingeschaltet (Cache!)
            skey = (f"bench:{name}:r{radius_test:.3f}:i{current_test:.3f}"
                    f":mi{cfg.get('max_iter_simpeg', 150)}"
                    f":noise{int(field_data_noisy is not None)}"
                    f":te{t_off['t_excl']:.3e}:nk{nfk:.1f}")
            simpeg_model, _ = simpeg_inv_cached(
                thicknesses, times,
                field_data_noisy if field_data_noisy is not None
                else field_data,
                radius_test, current_test, skey,
                noise=False, max_iter=cfg.get("max_iter_simpeg", 150),
                dead_time=t_off["t_excl"], noise_dt=nd_b,
                noise_floor_k=nfk, alpha_x=cfg.get("simpeg_alpha_x", 1.0))
        entry = {
            "name": name,
            "true_model": true_model.tolist(),
            "simpeg_data": simpeg_data.tolist(),
            "nn_model": nn_model.tolist(),
            "nn_p16": nn_p16.tolist(),
            "nn_p84": nn_p84.tolist(),
            "nn_median_factor": _med_factor(nn_model, true_model),
            "nn_peak_layer": int(np.argmax(nn_model)),
            "true_peak_layer": int(np.argmax(true_model)),
            "nn_model_noisy": (nn_model_noisy.tolist()
                               if nn_model_noisy is not None else None),
            "nn_median_factor_noisy": (
                _med_factor(nn_model_noisy, true_model)
                if nn_model_noisy is not None else None),
            "simpeg_model": (simpeg_model.tolist()
                             if simpeg_model is not None else None),
            "simpeg_median_factor": (_med_factor(simpeg_model, true_model)
                                     if simpeg_model is not None else None),
        }
        benchmark.append(entry)
        line = (f"  [{name}] NN: Faktor {entry['nn_median_factor']:.2f} (clean), "
                f"Peak Schicht {entry['nn_peak_layer']} "
                f"(wahr {entry['true_peak_layer']})")
        if entry["nn_median_factor_noisy"] is not None:
            line += (f" | verrauscht: Faktor "
                     f"{entry['nn_median_factor_noisy']:.2f}")
        if entry["simpeg_median_factor"] is not None:
            line += f" | SimPEG: Faktor {entry['simpeg_median_factor']:.2f}"
        print(line)

    plot_comparisons(benchmark, thicknesses,
                     output_prefix=os.path.join(
                         run_dir, "tdem_dev" if DEV_MODE else "tdem_full"))
    print(f"\nPhase 3 abgeschlossen ({time.time() - t0:.1f}s)")

    # --- Speed-Benchmark (schaltbar): SimPEG vs Inversions-NN ---
    speed = None
    if cfg.get("speed_benchmark", False):
        print("\n--- Speed-Benchmark (SimPEG vs Inversions-NN) ---")
        speed = run_speed_benchmark(
            inv_model, inv_norm_stats, thicknesses, times,
            src_location, rx_location,
            radius=radius_test, current=current_test,
            device=device, n_models=cfg.get("n_benchmark_models", 1),
            max_iter_simpeg=20, seed=cfg.get("seed", 42),
            dead_time=t_off["t_excl"],
            output_prefix=os.path.join(run_dir, "speed"),
        )

    # --- Ergebnis-Export und Visualisierung (letztes Benchmark-Modell = Floez) ---
    result = nn_model
    predicted_data = run_1d_tdem_forward(
        thicknesses, result, times, src_location, rx_location,
        radius=radius_test, current=current_test)
    rel_error = np.abs(result - true_model) / true_model * 100

    results = {
        "timestamp": datetime.now().isoformat(),
        "mode": "DEV" if DEV_MODE else "FULL",
        "config": cfg,
        "inversion_rmse_log10_sigma": rmse,
        "inversion_net_metrics": metrics,
        "n_ensemble": n_ens,
        "use_mc_dropout": use_mc,
        "mc_dropout_n": n_mc if n_mc > 1 else None,
        "loss_type": cfg.get("loss_type", "mse"),
        "ensemble_test_rmse_log10_sigma": [
            m["test_rmse_log10_sigma"] for m in metrics_list],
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
        inverted_p16=nn_p16,
        inverted_p84=nn_p84,
        inverted_thicknesses=thicknesses,
        observed_data=(field_data_noisy if field_data_noisy is not None
                         else field_data),
        predicted_data=predicted_data,
        times=times,
        train_losses=losses,
        rmse=rmse,
        output_prefix=os.path.join(run_dir, "tdem_dev"),
        meta={
            "Geometrie": f"Zentralschleife, src=rx=[0,0,0.5] m, "
                         f"R={radius_test} m, I={current_test} A",
            "Totzeit": f"t_excl={t_off['t_excl']*1e6:.1f} us "
                       f"(Kanaele darunter maskiert)",
            "Zeitkanaele": f"{len(times)} log., {times[0]*1e6:.1f} us bis "
                           f"{times[-1]*1e3:.2f} ms",
            "Rauschen": f"benchmark_noise={cfg.get('benchmark_noise')}, "
                        f"n_stacks={cfg.get('n_stacks')}, "
                        f"noise_floor_k={cfg.get('noise_floor_k')} "
                        f"(FGM3D/75, 20 pT/sqrt(Hz))",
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
    # Vergleicht NN-Inv gegen SimPEG-Inversion auf denselben Daten.
    if klassisch:
        print("\n" + "=" * 60)
        print("KLASSISCHE REFERENZ-INVERSION (SimPEG vs. Inversions-NN)")
        print("=" * 60)
        t_ref = time.time()
        run_reference_inversion(
            inv_model=inv_models, inv_norm_stats=inv_norm_stats,
            thicknesses=thicknesses, times=times,
            radius=radius_test, current=current_test,
            device=device,
            output_file=os.path.join(run_dir, "reference_inversion.json"),
            n_reference_models=cfg.get("n_reference_models", 3),
            max_iter_simpeg=cfg.get("max_iter_simpeg", 150),
            n_stacks=cfg.get("n_stacks", 1024),
            noise_floor_k=cfg.get("noise_floor_k", 3.0),
            dead_time=t_off["t_excl"],
            n_mc=n_mc,
            alpha_x=cfg.get("simpeg_alpha_x", 1.0),
            plot=True,
        )
        print(f"\nGesamtlaufzeit Referenz-Inversion: "
              f"{time.time() - t_ref:.1f} s "
              f"({(time.time() - t_ref) / 60:.1f} min)")


if __name__ == "__main__":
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