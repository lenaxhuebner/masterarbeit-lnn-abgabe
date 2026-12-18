# EHUNAM six-day bucketed training queue

All configurations use the selected two-layer MLP encoder, full training data,
batch size 8, and length bucketing with a bucket-size multiplier of 10. Each
training has an upper limit of 100 epochs and uses early stopping with a
patience of 15 epochs.

The main queue first runs complete LSTM LOSO with seeds 1--3. It then screens
CfC, CfC-AutoNCP, and LTC on held-out subjects A, D, and F using seed 1.
Reserve stages add seeds 2 and 3 for the three continuous-time models, so the
queue intentionally lasts longer than six days.

The temporal model sizes were chosen to approximately match the 32,908
trainable parameters of the LSTM configuration:

- LSTM: 32,908 parameters (`hidden_size=39`, two layers)
- CfC: 33,958 parameters (`hidden_size=32`, two layers)
- CfC-AutoNCP: 33,464 parameters (`hidden_size=82`, sparsity 0.2)
- LTC: 32,816 parameters (`hidden_size=39`, two layers)

Run the queue from the repository root with:

```bash
bash scripts/run_ehunam_6day_bucketed_queue.sh
```

Every stage writes its own log and completion marker below
`results/ehunam/runs/longrun_6d`. Re-running the script skips stages with a
completion marker.
