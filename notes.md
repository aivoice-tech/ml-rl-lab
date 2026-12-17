
## Run Comparison: High LR Instability (`worldly-plasma-3` vs `lively-pyramid-2`)
- **Hypothesis:** Raising the learning rate will cause step overshooting, visible as spikes in `val_loss` and dips in `val_acc` compared to the smooth baseline (`lively-pyramid-2`).
- **Setup:** `train_baseline.py`, `seed=42`, `epochs=200`, `batch_size=64` (comparing `worldly-plasma-3` against `lively-pyramid-2`).
- **Observation:** `worldly-plasma-3` shows repeated `val_loss` spikes up to ~0.75, noisier `train_loss`, and `val_acc` drops down to ~0.60, whereas `lively-pyramid-2` remains low in loss and near ~0.99 in accuracy.
- **Root Cause & Next Step:** Large `AdamW` updates overshoot the basin; test an intermediate learning rate (e.g., `lr = 0.05` or `1e-3`) or try the unshuffled-batch experiment next and compare.
