# models/ — fertige one-pass Inversions-NN (ready to run)

Lege hier das trainierte Inversions-NN ab, dann läuft `main_gpu_inv_00.py` nach dem
ZIP-Download **sofort mit Warmstart** (Default `nn_ckpt="models"`):

| Datei (Pflicht) | Inhalt |
|---|---|
| `inversion_mlp_final.pth` | `state_dict` des NN (`TDEMInversionMLP`) |
| `inv_norm_stats.pth` | Normierungs-Statistik (`mu_x/std_x/mu_y/std_y`) — ohne geht nichts |

Erwartete Architektur (muss zu `nn_hidden_dims` in `main_gpu_inv_00.py` passen,
aktuell Sweep-Empfehlung): **`[128, 128, 128, 128]`**, `n_times=40`, `n_layer=24`,
Input 82 Features (2×40 + log10 R + log10 I). Größe: nur ~0,3 MB — passt problemlos ins GitHub-ZIP.

**Erzeugen:** entweder Sweep (`python sweep_hidden_dims.py` schreibt die Empfehlung
hierher: `tdem_results/sweep_hidden_dims/inversion_mlp_final.pth` + `inv_norm_stats.pth`)
oder erster Lauf von `main_gpu_inv_00.py` ohne vorhandenes NN (trainiert und speichert
nach `tdem_results/gpu_inv_nn_final.pth` + `inv_norm_stats.pth`).

**Ins Repo kopieren:** Dateien aus `tdem_results/sweep_hidden_dims/` (oder `tdem_results/`)
hierher kopieren, dann `git add models && git commit && git push` — danach ist das
NN im GitHub-ZIP enthalten. SHA1 der `.pth`-Dateien notieren (Versionskontrolle).

Andere Architekturen: `nn_hidden_dims` in `main_gpu_inv_00.py` anpassen (Loader warnt
bei Mismatch und trainiert sonst neu).
