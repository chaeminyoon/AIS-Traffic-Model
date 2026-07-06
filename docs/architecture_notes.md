# Architecture Notes

## Model Factory

All architecture variants are created through `create_short_term_model` in `src/ais_traffic/models/short_term.py`.

The factory keeps experiment configs compact:

```yaml
model:
  variant: multihead_spatial_unet_gated
  sequence_length: 12
  grid_height: 66
  grid_width: 66
  channels: 2
  convlstm_filters: 24
  convlstm_layers: 2
  num_heads: 4
  key_dim: 4
  loss: false_positive_volume_bce
```

## Main Blocks

### ConvLSTM encoder

ConvLSTM layers encode recent AIS traffic movement while keeping the 2D grid layout. Later versions increased capacity from one ConvLSTM layer to two layers.

### Temporal attention

Early models used pooled temporal attention. Later spatial-temporal variants compute temporal weights while preserving per-cell spatial information, avoiding the loss of detail caused by global pooling.

### Last-frame conditioning

The last observed traffic frame is concatenated with the learned temporal context. This gives the decoder a strong short-term reference and helps the model avoid drifting away from recent traffic state.

### Spatial U-Net decoder

The U-Net decoder expands the receptive field through downsampling and restores local detail through skip connections. This helped the model reason about route-scale patterns instead of treating each cell independently.

### Occupancy-volume gated output

The gated variants use two heads:

- `occupancy_head`: predicts whether a cell should contain traffic
- `volume_head`: predicts traffic magnitude

The final output multiplies occupancy and positive volume excess, then adds the scaler zero point back. This makes sparse occupancy part of the learning target rather than only a post-processing rule.

## Loss Functions

| Loss | Purpose |
|---|---|
| `mse` | Basic dense regression baseline |
| `weighted_mse` | Upweight positive traffic cells |
| `false_positive_volume_mse` | Penalize false traffic in empty cells and total volume mismatch |
| `false_positive_volume_bce` | Add soft occupancy classification pressure |
| `weighted_mse_tversky` | Encourage sparse overlap through soft Tversky |
| `weighted_huber` | Robust regression alternative |

## Final v16 Configuration

`v16` combines:

- `multihead_spatial_unet_gated`
- 24 ConvLSTM filters
- 2 ConvLSTM layers
- 4 attention heads
- route occupancy mask
- time-of-day sine/cosine channels
- `false_positive_volume_bce`
- `val_ssim` as the monitored metric

This configuration produced the best R2 and SSIM in the exported result set.
