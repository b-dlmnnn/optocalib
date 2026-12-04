from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import numpy as np


@dataclass
class DriftRecord:
    timestamp: str
    mean_de00: float
    p95_de00: float
    notes: str = ""


@dataclass
class SensorProfile:
    """Universal hardware & illuminant calibration profile."""
    profile_id: str
    sensor_model: str
    illuminant_kelvin: int
    ccm: List[List[float]]
    wb_gains: List[float]
    gamma: float = 2.2
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    drift_history: List[DriftRecord] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    def get_ccm_array(self) -> np.ndarray:
        return np.asarray(self.ccm, dtype=np.float64).reshape(3, 3)

    def get_wb_array(self) -> np.ndarray:
        return np.asarray(self.wb_gains, dtype=np.float64).reshape(3)

    def log_drift(self, mean_de00: float, p95_de00: float, notes: str = "") -> None:
        self.drift_history.append(
            DriftRecord(
                timestamp=datetime.now(timezone.utc).isoformat(),
                mean_de00=float(mean_de00),
                p95_de00=float(p95_de00),
                notes=notes,
            )
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> SensorProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        drift = [DriftRecord(**item) for item in data.pop("drift_history", [])]
        return cls(**data, drift_history=drift)

    def export_portable_vectors(self, sample_rgb: np.ndarray) -> Dict[str, object]:
        """Exports deterministic matrices & reference vectors for Swift/Kotlin/C++ runtimes."""
        rgb = np.asarray(sample_rgb, dtype=np.float64)
        ccm_mat = self.get_ccm_array()
        wb_vec = self.get_wb_array()
        expected = np.clip((rgb * wb_vec) @ ccm_mat.T, 0.0, 1.0)
        return {
            "profile_id": self.profile_id,
            "ccm_row_major": ccm_mat.flatten().tolist(),
            "wb_gains": wb_vec.tolist(),
            "test_input_linear_rgb": rgb.tolist(),
            "test_expected_linear_rgb": expected.tolist(),
        }
