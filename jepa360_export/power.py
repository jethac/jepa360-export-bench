# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Live GPU telemetry sampler using nvidia-smi for Watts and hardware metadata."""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Any, Dict, List, Optional


def query_gpu_info() -> Dict[str, Any]:
    """Query static GPU properties from nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "memory_total_mib": float(parts[1]),
            "driver_version": parts[2],
            "compute_capability": parts[3],
            "power_limit_watts": None if parts[4] in ("[N/A]", "N/A", "") else float(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def read_gpu_power_watts() -> Optional[float]:
    """Read instantaneous GPU board power draw in Watts via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
        val = out.splitlines()[0].strip()
        if val in ("[N/A]", "N/A", ""):
            return None
        return float(val)
    except Exception:
        return None


class GpuPowerMonitor:
    """Background nvidia-smi power sampler for timed GPU benchmark sections."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples_watts: List[float] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            w = read_gpu_power_watts()
            if w is not None:
                self.samples_watts.append(w)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuPowerMonitor":
        self.samples_watts = []
        w0 = read_gpu_power_watts()
        if w0 is not None:
            self.samples_watts.append(w0)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def mean_watts(self) -> Optional[float]:
        if not self.samples_watts:
            return None
        return sum(self.samples_watts) / len(self.samples_watts)

    @property
    def max_watts(self) -> Optional[float]:
        if not self.samples_watts:
            return None
        return max(self.samples_watts)
