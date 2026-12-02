from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import IMAGE_DIR
from src.preprocess import preprocess_thermal


class SolarThermalDataset(Dataset):

    def __init__(self, csv_path, use_clahe=False, train=False):
        self.data = pd.read_csv(csv_path, skipinitialspace=True)

        # Normalize CSV headers and text fields
        self.data.columns = self.data.columns.str.strip()
        self.data["path"] = self.data["path"].str.strip()
        self.data["anomaly_class"] = self.data["anomaly_class"].str.strip()

        self.use_clahe = use_clahe
        self.train = train

        required = {"path", "y"}
        if not required.issubset(self.data.columns):
            raise ValueError(f"Missing columns: {required - set(self.data.columns)}")

        self.paths = [self._resolve_path(p) for p in self.data["path"]]

    @staticmethod
    def _resolve_path(raw_path):
        path = Path(raw_path)
        if path.exists():
            return str(path)
        fallback = IMAGE_DIR / path.name
        if fallback.exists():
            return str(fallback)
        raise FileNotFoundError(f"Unable to read: {raw_path} (checked {fallback})")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        img_path = self.paths[index]

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Unable to read: {img_path}")

        image = preprocess_thermal(
            image,
            use_clahe=self.use_clahe
        )

        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        if self.train:
            if np.random.rand() < 0.5:
                image = torch.flip(image, dims=[2])

            if np.random.rand() < 0.5:
                image = torch.flip(image, dims=[1])

        return image, int(row["y"])