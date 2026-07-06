# Lessons Learned

## 1. Loss alone was not enough

`val_loss` was useful within a single experiment family, but it became less reliable across versions because loss functions changed. Actual-grid metrics gave a clearer comparison.

This became clear once BCE, Tversky, false-positive volume penalties, and gated outputs entered the experiment set. Each loss function emphasized a different failure mode. Comparing raw loss across those versions would have rewarded the objective definition rather than the quality of the predicted traffic map.

## 2. Sparse occupancy needed direct pressure

AIS traffic grids are sparse. A model can look acceptable under dense regression loss while still predicting traffic in the wrong cells. BCE-style occupancy pressure and gated outputs helped address this.

The practical failure mode was easy to miss from aggregate MAE: the model could produce small values across many cells, or blur traffic near the route, and still appear numerically reasonable. Occupancy F1 made that visible. The two-head design was a response to this: first decide whether traffic should exist, then estimate the amount.

## 3. Spatial structure mattered

Flattened or heavily pooled approaches lost too much spatial detail. Spatial U-Net variants improved the model's ability to preserve route geometry and traffic-map structure.

The 66x66 grid is not just a matrix of independent cells. Neighboring cells form route corridors, turning areas, and recurring movement patterns. The U-Net family helped because it could widen the receptive field without discarding local details.

## 4. More data helped, but architecture still mattered

The 365-file experiments improved stability, but the gated spatial U-Net remained important. Scaling data alone did not solve sparse occupancy or structural similarity.

The larger data regime reduced some instability from the early 14-file experiments, but it also made architectural weaknesses more visible. A model that did not preserve spatial structure could still struggle even with more samples.

## 5. Monitoring metric changed model selection

`v16` monitored `val_ssim` rather than only loss. That aligned training selection with the goal of preserving traffic-map structure, and it produced the best R2 and SSIM.

This was a meaningful shift in how "best" was defined. The goal was not merely to minimize scalar error; it was to produce a map that looked and behaved like the actual AIS traffic map. SSIM pushed model selection closer to that goal.

## 6. The final choice was a tradeoff

`v15` had the best occupancy F1. `v16` had the best R2 and SSIM while staying close on F1. For a production candidate, the stronger overall structural fit made `v16` the preferred model.

That tradeoff is worth keeping visible. `v15` is not a failed model. It is evidence that the gated U-Net family was working. `v16` simply moved the balance toward stronger global and structural agreement while retaining most of the occupancy gain.
