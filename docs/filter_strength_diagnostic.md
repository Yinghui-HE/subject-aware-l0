# Why the comparison thumbnails can look similar

Cirque 01 diagnostic uses the corrected arm mask and the saved 640-pixel input.
The mask occupies 1.50% of image pixels. Crops are enlarged with nearest-neighbour sampling; no enhancement or new detail is added.

| Method | Subject MAE vs input | Background gradient reduction |
| --- | ---: | ---: |
| global_l0 | 0.0395 | 68.2% |
| weighted_l0_hard | 0.0164 | 68.2% |
| weighted_l0_soft | 0.0109 | 68.2% |
| composite_l0 | 0.0000 | 68.2% |
| bilateral | 0.0133 | 34.1% |
| tvl1_per_channel | 0.0120 | 41.5% |

Subject MAE is deviation from the input within the supplied editing mask, not ground-truth quality. Composite L0 has zero deviation there by construction.

The four L0 variants use the same background penalty (0.02). Weighted hard/soft use foreground penalty 0.001, a twenty-fold difference. They are expected to agree in distant background regions; the hard/soft difference is concentrated near the subject boundary. Composite L0 reuses the same global background and retains original subject pixels.

Bilateral uses diameter 19, colour sigma 0.15 and spatial sigma 6; TV-L1 uses fidelity 1.0 and 100 iterations. Their parameters do not share the L0 lambda scale, and strengths have not been matched. The measured reductions differ appreciably despite similar thumbnails.

## Global L0 sensitivity

| Lambda | Subject MAE | Background gradient reduction |
| ---: | ---: | ---: |
| 0.005 | 0.0153 | 38.5% |
| 0.02 | 0.0395 | 68.2% |
| 0.08 | 0.0885 | 86.8% |

This single-image sweep is exploratory and does not freeze parameters or select evaluation images. Each scalar run uses beta_init=2*lambda, as in the existing demo, so continuation also changes. The lambda=0.02 array is bit-for-bit identical to the six-method global output.

## Reproduce the numerical sweep

```sh
python scripts/run_global_l0.py outputs/exploratory_arm_fix/outdoor_cirque_du_soleil_01/original.png --max-side 640 --padding 0 --lambdas 0.005 0.02 0.08 --output outputs/cirque_lambda_diagnostic_repeat
```

Saved figures and exact crop boxes: `outputs/cirque_lambda_diagnostic/six_method_crops.png`, `lambda_crops.png`, and `crop_diagnostic.json`. Crops are cut from the recorded full-frame output arrays after filtering, never filtered separately.

Next: inspect subject, boundaries and background at the same scale; tune on development route groups; compare methods at similar background reduction. Include cases where global L0 is already adequate. Larger visible differences alone do not imply better results.
