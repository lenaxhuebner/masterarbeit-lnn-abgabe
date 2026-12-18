# CSI-Bench: A Comprehensive Benchmark for WiFi Sensing

CSI-Bench is a large-scale, in-the-wild benchmark dataset for WiFi sensing. It contains CSI data and metadata for multiple sensing tasks, including:

- Human Activity Recognition
- Fall Detection
- Breathing Detection
- Localization
- Human Identification
- Motion Source Recognition
- Proximity Recognition

The CSI-Bench paper has been accepted to **NeurIPS 2025**. The dataset is available on Kaggle: [CSI-Bench](https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench).

## Resources

- **Project page**: [CSI-Bench Project](https://ai-iot-sensing.github.io/projects/project.html)
- **Plug-and-play code**: [CSI-Bench GitHub Repository](https://github.com/guozhen-jenn-zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark)
- **NeurIPS 2025 page**: [CSI-Bench NeurIPS Poster](https://neurips.cc/virtual/2025/loc/san-diego/poster/121605)
- **Dataset**: [CSI-Bench on Kaggle](https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench)

## Dataset Updates

We are continuously improving CSI-Bench based on data validation and user feedback. We previously identified a data reshaping issue affecting the Multitask, Breathing Detection, and Localization subsets.

This release specifically updates the Breathing Detection and Localization datasets. Together with datasets of Multitask, Fall Detection and Motion Source Recognition, all the dataset have been updated and are correct now. The Multitask subset has been corrected and reorganized to make the dataset easier to navigate and to better support downstream benchmarking.


In addition to the processed H5 files, we are also adding the corresponding raw CSI files in `.mat` format for **Multitask** to improve usability for researchers interested in phase information, CSI preprocessing, and alternative signal-processing pipelines.

## Dataset Structure

The dataset is organized by task, with each task stored in its own directory:

```text
CSI-Bench/
├── Multitask/
├── FallDetection/
├── BreathingDetection/
├── Localization/
├── MotionSourceRecognition/
└── RawContinuousRecording/
```


## Multitask Structure

The updated Multitask subset is organized by benchmark task, metadata/split files, and file format:

```text
Multitask/
├── HumanActivityRecognition/
│   ├── splits/
│   └── metadata/
├── ProximityRecognition/
│   ├── splits/
│   └── metadata/
├── ...
├── sub_human_h5/
└── sub_human_mat/

```

### Directory Descriptions

- `HumanActivityRecognition/`, `ProximityRecognition/`, etc.: task-specific folders containing the metadata and dataset splits for each benchmark task in the Multitask subset.
- `splits/`: predefined train/validation/test splits for reproducible benchmarking.
- `metadata/`: task metadata, sample descriptions, and label information.
- `H5/`: processed CSI data stored in HDF5 format.
- `MAT/`: raw CSI files stored in MATLAB `.mat` format. These files are provided to support analysis of phase-related information and custom CSI preprocessing methods.

## General Task Structure

For non-Multitask subsets, each task directory follows the general structure below:

```text
TaskName/
├── sub_Human/                    # Contains all user data
│   ├── user_U01/                 # Data for a specific user
│   │   ├── act_ActivityName/     # Data for a specific activity
│   │   │   ├── env_E01/          # Data from a specific environment
│   │   │   │   ├── device_DeviceName/  # Data from a specific device
│   │   │   │   │   └── session_TIMESTAMP__freqFREQ.h5  # Individual CSI recording
│   ├── user_U02/
│   └── ...
├── metadata/                     # Metadata for the task
│   ├── sample_metadata.csv       # Detailed information about each sample
│   └── label_mapping.json        # Maps labels to indices
└── splits/                       # Dataset splits for experiments
    ├── train_id.json             # Training set IDs
    ├── val_id.json               # Validation set IDs
    ├── test_id.json              # Test set IDs
    ├── test_easy.json            # Easy difficulty test set
    ├── test_medium.json          # Medium difficulty test set
    └── test_hard.json            # Hard difficulty test set
```

Continuous CSI recordings with both phase and amplitude information are stored under the `RawContinuousRecording/` folder.

## File Formats

- **H5 (`.h5`)**: processed CSI recordings intended for standard model training and benchmark evaluation.
- **MAT (`.mat`)**: raw CSI files intended for users who want to explore phase information, compare preprocessing methods, or build custom signal-processing pipelines.

## Usage

This dataset is intended for research purposes only. When using CSI-Bench, please cite the CSI-Bench paper and indicate the dataset version used in your experiments.

For reproducible evaluation, we recommend using the provided metadata and split files rather than creating new random splits. Plug-and-play code for loading data, running benchmarks, and reproducing experiments is available in the GitHub repository linked above.

## Citation

If you use CSI-Bench in your research, please cite:

```bibtex
@article{zhu2026csi,
  title={CSI-Bench: A large-scale in-the-wild dataset for multi-task WiFi sensing},
  author={Zhu, Guozhen and Hu, Yuqian and Gao, Weihang and Wang, Wei-Hsiang and Wang, Beibei and Liu, K},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  year={2026}
}
```

## License

This dataset is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), which means:

- **BY** - Attribution is required
- **NC** - Commercial use is not permitted
- **ND** - No derivatives or adaptations are allowed

## Contact

For questions regarding the dataset, updates, or benchmark usage, please contact the dataset maintainers.
