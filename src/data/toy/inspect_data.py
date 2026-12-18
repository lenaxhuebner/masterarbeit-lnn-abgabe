from pathlib import Path
import sys

from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.data.toy.dataset import ToyHARDataset


DATASET_PATH = Path("data/processed/toy/toy_dataset.npz")


def print_sample_summary(dataset: ToyHARDataset) -> None:
    """Print basic information about one sample from the PyTorch Dataset."""
    sample = dataset[0]

    print("Dataset")
    print("-------")
    print(f"Length: {len(dataset)}")
    print(f"Channels: {', '.join(dataset.channel_names)}")
    print()

    print("First sample")
    print("------------")
    print(f"times:       {tuple(sample['times'].shape)} {sample['times'].dtype}")
    print(
        f"delta_times: {tuple(sample['delta_times'].shape)} "
        f"{sample['delta_times'].dtype}"
    )
    print(f"signals:     {tuple(sample['signals'].shape)} {sample['signals'].dtype}")
    print(f"label:       {int(sample['label'])}")
    print()


def print_batch_summary(dataset: ToyHARDataset, batch_size: int = 32) -> dict:
    """Create a DataLoader batch and print the shapes seen by a model."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    batch = next(iter(loader))

    print("DataLoader batch")
    print("----------------")
    print(f"signals:     {tuple(batch['signals'].shape)} {batch['signals'].dtype}")
    print(
        f"delta_times: {tuple(batch['delta_times'].shape)} "
        f"{batch['delta_times'].dtype}"
    )
    print(f"labels:      {tuple(batch['label'].shape)} {batch['label'].dtype}")
    print()

    return batch


def main() -> None:
    dataset = ToyHARDataset(DATASET_PATH)

    print_sample_summary(dataset)
    print_batch_summary(dataset)


if __name__ == "__main__":
    main()
