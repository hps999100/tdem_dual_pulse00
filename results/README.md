# results/ — fertige Auswertungsergebnisse (nur zum Anschauen/Weitergeben)

Hier koennen Ergebnis-JSONs aus einem Run-Ordner abgelegt werden, z. B.:

    results/gpu_inv_synth40_r50_i5.json      (aus tdem_results/<timestamp>/...json)

Damit kann jemand das ZIP laden und die Ergebnisse direkt lesen, OHNE selbst zu
rechnen. Zum Anschauen der Plots (Profil/Fit/Sektion) die PNG/PDF aus dem Run-Ordner
mitkopieren (z. B. results/gpu_inv_synth40_r50_i5_profile.png ...).

**Wichtig:** das spart NICHT die SimPEG-Referenz beim SELBER-Rechnen. Dafuer:
- Feld-Neudaten: `"do_simpeg": False` in main_gpu_inv_00.py (gar keine SimPEG-Linie)
- identische Synth-Stationen: `data/simpeg_inv_cache.json` mitliefern (Cache-Treffer)

**Groesse:** JSON mit 40 Stationen ist klein (einige 100 KB) — passt ins ZIP.
Bei 1000+ Stationen nur eine Auswahl oder das NPZ (kompakter) mitnehmen (<50 MB).
