# Model Comparison Summary

| Model | Dataset | Seeds | Hidden Size | Layers | Activation | Test Accuracy | Test Macro-F1 | Test Loss |
|---|---|---:|---:|---:|---|---:|---:|---:|
| CfC | irregular | 1,2,3 | 32 | 2 | relu | 0.941 +/- 0.046 | 0.937 +/- 0.049 | 0.291 +/- 0.146 |
| CfC AutoNCP | irregular | 1,2,3 | 64 | 1 | autoncp_wiring | 0.993 +/- 0.006 | 0.993 +/- 0.006 | 0.759 +/- 0.098 |
| LNN prototype | irregular | 1,2,3 | 32 | 2 | relu | 0.956 +/- 0.048 | 0.959 +/- 0.042 | 0.247 +/- 0.068 |
| GRU | irregular | 1,2,3 | 32 | 2 | gru_internal | 0.981 +/- 0.023 | 0.981 +/- 0.025 | 0.303 +/- 0.093 |
| GRU interpolated | interpolated | 1,2,3 | 32 | 2 | gru_internal | 0.996 +/- 0.006 | 0.996 +/- 0.006 | 0.275 +/- 0.159 |
