# Strong Irregular Model Comparison

| Model | Dataset | Hidden Size | Layers | Activation | Test Accuracy | Test Macro-F1 | Test Loss |
|---|---|---:|---:|---|---:|---:|---:|
| CfC | irregular | 32 | 2 | relu | 0.833 +/- 0.058 | 0.830 +/- 0.036 | 0.307 +/- 0.021 |
| CfC AutoNCP | irregular | 64 | 1 | autoncp_wiring | 0.852 +/- 0.082 | 0.833 +/- 0.111 | 0.885 +/- 0.141 |
| LNN prototype | irregular | 32 | 2 | relu | 0.930 +/- 0.039 | 0.930 +/- 0.036 | 0.189 +/- 0.079 |
| GRU | irregular | 32 | 2 | gru_internal | 0.933 +/- 0.059 | 0.925 +/- 0.074 | 0.456 +/- 0.048 |
| GRU interpolated | interpolated | 32 | 2 | gru_internal | 0.878 +/- 0.113 | 0.848 +/- 0.167 | 0.587 +/- 0.247 |
