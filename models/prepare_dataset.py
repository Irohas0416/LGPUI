import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data_preparation", "processed")

FEATURE_FILES = {
    "face_orientation": {
        "features": "face_orientation_features.npy",
        "labels": "face_orientation_labels.npy",
    },
    "eye_behaviour": {
        "features": "eye_behaviour_features.npy",
        "labels": "eye_behaviour_labels.npy",
    },
}

SYNTHETIC_CONFIG = {
    "face_orientation": {"num_samples": 500, "num_features": 12, "num_classes": 2},
    "eye_behaviour": {"num_samples": 500, "num_features": 8, "num_classes": 2},
}


class FeatureVectorDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def _load_real_data(model_name: str):
    file_cfg = FEATURE_FILES.get(model_name)
    if file_cfg is None:
        return None

    feat_path = os.path.join(DATA_DIR, file_cfg["features"])
    label_path = os.path.join(DATA_DIR, file_cfg["labels"])

    if os.path.exists(feat_path) and os.path.exists(label_path):
        features = np.load(feat_path)
        labels = np.load(label_path)
        print(f"[DATA] Loaded real data for '{model_name}': {features.shape[0]} samples, {features.shape[1]} features")
        return features, labels

    return None


def _generate_synthetic_data(model_name: str):
    cfg = SYNTHETIC_CONFIG.get(model_name, SYNTHETIC_CONFIG["face_orientation"])
    n = cfg["num_samples"]
    d = cfg["num_features"]
    c = cfg["num_classes"]

    rng = np.random.RandomState(42)
    features = rng.randn(n, d).astype(np.float32)
    labels = rng.randint(0, c, size=n).astype(np.int64)

    print(f"[DATA] Using synthetic data for '{model_name}': {n} samples, {d} features, {c} classes")
    return features, labels


def get_dataloaders(model_name: str, batch_size: int = 32, split_ratios=(0.7, 0.15, 0.15), seed: int = 42):
    data = _load_real_data(model_name)
    if data is None:
        data = _generate_synthetic_data(model_name)

    features, labels = data
    num_features = features.shape[1]
    num_classes = int(labels.max()) + 1

    dataset = FeatureVectorDataset(features, labels)
    total = len(dataset)
    train_n = int(total * split_ratios[0])
    val_n = int(total * split_ratios[1])
    test_n = total - train_n - val_n

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset, [train_n, val_n, test_n], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"[DATA] Split: train={train_n}, val={val_n}, test={test_n}")
    return train_loader, val_loader, test_loader, num_features, num_classes
