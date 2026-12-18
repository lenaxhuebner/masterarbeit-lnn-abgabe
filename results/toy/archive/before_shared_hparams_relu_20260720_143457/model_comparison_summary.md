# Model Comparison Summary

| Model | Dataset | Seeds | Hidden Size | Test Accuracy | Test Macro-F1 | Test Loss |
|---|---|---:|---:|---:|---:|---:|
| CfC | irregular | 1,2,3 | 256 | 0.922 +/- 0.011 | n/a | 0.386 +/- 0.116 |
| LNN prototype | irregular | 1,2,3 | 128 | 1.000 +/- 0.000 | n/a | 0.115 +/- 0.066 |
| GRU | irregular | 1,2,3 | 256 | 0.993 +/- 0.006 | n/a | 0.071 +/- 0.052 |
| GRU interpolated | interpolated | 1,2,3 | 256 | 1.000 +/- 0.000 | n/a | 0.053 +/- 0.008 |
