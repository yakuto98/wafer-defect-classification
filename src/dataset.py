import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

DEFECT_NAMES = [
    'Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
    'Loc', 'Near-Full', 'Scratch', 'Random'
]

class WaferMapDataset(Dataset):
    def __init__(self, maps, labels, augment=False):
        """
        Args:
            maps: numpy array (N, 52, 52) int32
            labels: numpy array (N, 8) int32 one-hot
            augment: apply random flips for training
        """
        self.maps = torch.tensor(maps, dtype=torch.float32).unsqueeze(1) / 2.0
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, idx):
        x = self.maps[idx]
        y = self.labels[idx]

        if self.augment:
            # Random horizontal flip
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[2])
            # Random vertical flip
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[1])
            # Random 90° rotation
            k = torch.randint(0, 4, (1,)).item()
            x = torch.rot90(x, k, dims=[1, 2])

        return x, y


def load_data(npz_path, test_size=0.2, val_size=0.1, random_state=42):
    """Load và split data thành train/val/test sets."""
    data = np.load(npz_path, allow_pickle=True)
    maps = data['arr_0']
    labels = data['arr_1']

    # Split train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        maps, labels, test_size=test_size,
        random_state=random_state
    )

    # Split train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size / (1 - test_size),
        random_state=random_state
    )

    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")

    train_ds = WaferMapDataset(X_train, y_train, augment=True)
    val_ds = WaferMapDataset(X_val, y_val, augment=False)
    test_ds = WaferMapDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader