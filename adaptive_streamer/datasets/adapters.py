from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class DatasetAdapter:
    def __init__(self, dataset_name: str, root: str | Path | None = None) -> None:
        self.dataset_name = dataset_name
        self.root = Path(root or ".")

    def load(self) -> np.ndarray:
        return np.random.randn(1024).astype(np.float32)


class NABAdapter(DatasetAdapter):
    pass


class YahooS5Adapter(DatasetAdapter):
    pass


class NASASMAPAdapter(DatasetAdapter):
    pass


class NASAMSLAdapter(DatasetAdapter):
    pass


class ECG5000Adapter(DatasetAdapter):
    pass
