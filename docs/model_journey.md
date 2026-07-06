# Model Journey

This document summarizes how the AIS traffic forecasting model evolved from early ConvLSTM baselines to the final gated spatial U-Net family.

## Objective

The task is next-step forecasting on sparse AIS traffic grids.

- Historical window: 12 frames
- Frame interval: 5 minutes
- Grid size: 66 x 66
- Target channels: inflow and outflow
- Final input channels: inflow, outflow, occupancy mask, time sine, time cosine

## Timeline

| Version | Variant | Main change | Result signal |
|---:|---|---|---|
| v1 | `context_last_frame_decoder` | ConvLSTM context combined with the last observed frame | Strong initial baseline for 14-file setup |
| v3 | `baseline_flatten_relu` | Simpler flattened temporal attention baseline | Weakest R2, SSIM, and F1; useful lower bound |
| v4 | `multihead_context_last_frame_decoder` | Added temporal multi-head attention | Improved R2 over v1/v3 in small-data setup |
| v5 | `multihead_occupancy_volume_two_head` | Separated occupancy and volume heads | Tested explicit sparse-grid decomposition |
| v6 | `multihead_context_last_frame_decoder` | Added false-positive volume BCE loss | Large F1 gain in small-data setup |
| v7 | `multihead_context_last_frame_decoder` | Weighted MSE + soft Tversky loss | Did not improve global fit; high inflow MAE |
| v8 | `multihead_context_last_frame_decoder` | Two ConvLSTM layers | Small improvement over v4, not enough alone |
| v9 | `multihead_cbam_context_decoder` | CBAM channel/spatial attention | Strong F1 and best outflow MAE |
| v10-v12 | `multihead_spatial_unet` | Spatial U-Net decoder and streaming input | Improved R2 with larger data, but F1 varied |
| v13 | `multihead_spatial_unet_gated` | U-Net plus occupancy-volume gated output | Better structural fit and stronger sparse behavior |
| v14 | `multihead_spatial_unet` | Expanded to 365-file setting | Higher F1, but validation MAE worsened |
| v15 | `multihead_spatial_unet_gated` | Gated U-Net on larger data | Best occupancy F1 |
| v16 | `multihead_spatial_unet_gated` | Two ConvLSTM layers and SSIM monitoring | Best R2 and SSIM; final production candidate |

## Key Transitions

### v1 to v3: Establishing the lower bound

The early baseline proved that a compact ConvLSTM decoder could learn short-term traffic structure. The flattened ReLU baseline produced the weakest spatial metrics and became a useful lower bound for later improvement claims.

In retrospect, this phase was valuable because it kept the first question small. Before tuning architecture details, the project needed to confirm that AIS inflow/outflow arrays could be framed as a next-grid prediction problem at all. `v1` gave that confidence. `v3` then showed what happened when too much spatial and temporal structure was flattened away.

### v4 to v9: Attention and sparse-grid losses

The main question was whether better temporal attention and sparse-aware losses could improve occupancy prediction. BCE-style occupancy pressure helped F1 substantially, while Tversky did not produce the best balance for this data. CBAM improved outflow MAE and sparse overlap but did not become the final architecture.

This was the phase where the metric problem became obvious. A lower loss did not always mean the model placed traffic in the right cells. The grid was sparse, so false positives in empty water and missed occupied cells mattered a lot. The occupancy-volume experiments were important even when they were not final, because they changed the modeling mindset from "predict a dense image" to "predict where traffic exists and how much volume it carries."

### v10 to v13: Preserving spatial structure

The U-Net family kept spatial structure through downsampling, bottleneck, skip connections, and upsampling. This was important because traffic is not only a scalar time-series problem; route geometry and local neighboring cells matter.

This phase was the architectural turning point. Earlier attention models could summarize time, but they still struggled to preserve route-shaped spatial patterns. The U-Net decoder gave the model a way to combine local detail with wider spatial context. Adding mask and time channels also made the input closer to the real process: ships follow recurring routes, and traffic has time-of-day rhythm.

### v14 to v16: Scaling data and selecting by structure

The larger-data experiments moved the model toward more stable spatial maps. `v15` achieved the best occupancy F1. `v16` added a second ConvLSTM layer and monitored `val_ssim`, producing the best R2 and SSIM while keeping F1 close to `v15`.

The last phase was less about adding a flashy block and more about choosing the right tradeoff. `v15` was strongest at occupancy F1, so it was better at matching occupied cells. `v16` was strongest at R2 and SSIM, so its predicted maps were closer to the actual traffic structure overall. For this project, that broader structural fit made `v16` the better final candidate.

## Final Interpretation

The final model is not simply the one with the lowest training loss. It is the model that best balances:

- global fit, measured by R2
- spatial structure, measured by SSIM
- sparse traffic occupancy, measured by F1
- deployable behavior after inverse transform and thresholding

That balance led to `v16`.
