# Lessons Learned

## 1. Loss alone was not enough

`val_loss` was useful within a single experiment family, but it became less reliable across versions because loss functions changed. Actual-grid metrics gave a clearer comparison.

## 2. Sparse occupancy needed direct pressure

AIS traffic grids are sparse. A model can look acceptable under dense regression loss while still predicting traffic in the wrong cells. BCE-style occupancy pressure and gated outputs helped address this.

## 3. Spatial structure mattered

Flattened or heavily pooled approaches lost too much spatial detail. Spatial U-Net variants improved the model's ability to preserve route geometry and traffic-map structure.

## 4. More data helped, but architecture still mattered

The 365-file experiments improved stability, but the gated spatial U-Net remained important. Scaling data alone did not solve sparse occupancy or structural similarity.

## 5. Monitoring metric changed model selection

`v16` monitored `val_ssim` rather than only loss. That aligned training selection with the goal of preserving traffic-map structure, and it produced the best R2 and SSIM.

## 6. The final choice was a tradeoff

`v15` had the best occupancy F1. `v16` had the best R2 and SSIM while staying close on F1. For a production candidate, the stronger overall structural fit made `v16` the preferred model.
