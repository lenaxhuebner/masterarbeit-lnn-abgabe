# NFS-Fi training manifests

## Native feature-cache folds

`samples.csv` indexes all valid samples in the 56 raw subject domains. The
feature cache preserves the native packet timing and contains 354 values per
packet: 3 RSSI values plus amplitude, cosine phase, and sine phase for the 117
ratios between the two CSI streams.

`group_test_sample_validation_90_10/` contains 19 evaluation folds. NFS-Fi was
recorded in fixed groups of 2–4 people, so every test group is held out in full.
For each remaining subject and activity, complete samples are split about 90/10
between training and validation with a fixed seed.

The pilot fold `fold_test_group_36_37.csv` contains subjects 36 and 37 in the
test set. Its normalization parameters were calculated from training packets
only and are stored under
`data/processed/nfs_fi/normalization/group_test_sample_validation_90_10/`.

## Fixed splits for the official-demo comparisons

`official_demo_fixed_splits/target_01.json` through `target_05.json` contain
the five distinct fixed splits used by the GRU/CfC comparisons based on the
official demo. These are separate from the 19 group-held-out folds above.
Each JSON retains the original sample order, labels and sample hashes.

The former copies named `results/nfs_fi/.../splits.json` are relative symbolic
links to these files. Existing experiment paths and file-content checksums
remain valid. `official_demo_fixed_splits/provenance.json` records the SHA256
and all corresponding experiment paths for each split. Treat the shared
files as fixed inputs; a new split needs a new filename.

## Official-demo data verification

The saved runs share byte-identical `data_verification.json` reports via hard
links. The reports record the sample count, timestamp mapping and deviation
from the published time embedding for each domain. Rerunning verification
replaces the report at that run's path.
