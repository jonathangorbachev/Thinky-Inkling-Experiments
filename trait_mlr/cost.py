"""Automatic cost and timing ledger for GPU compute and EchoHub API calls."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from trait_mlr.config import API_PRICE_PER_1M_USD, GPU_HOURLY_USD


@dataclass
class CostLedger:
    arm: str
    phase: str
    gpu_type: str = "CPU"
    num_gpus: int = 0
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    rollout_wall_s: float = 0.0
    train_wall_s: float = 0.0
    judge_wall_s: float = 0.0
    peak_vram_gb: float = 0.0
    api_calls: int = 0
    api_errors: int = 0
    api_usage_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    step_metrics: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_api_usage(self, model: str, prompt_tokens: int, completion_tokens: int, ok: bool = True) -> None:
        with self._lock:
            self.api_calls += 1
            if not ok:
                self.api_errors += 1
            entry = self.api_usage_by_model.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
            entry["prompt_tokens"] += int(prompt_tokens or 0)
            entry["completion_tokens"] += int(completion_tokens or 0)
            entry["calls"] += 1

    def update_peak_vram(self, vram_gb: float) -> None:
        with self._lock:
            if vram_gb > self.peak_vram_gb:
                self.peak_vram_gb = round(float(vram_gb), 2)

    def add_step(self, metrics: dict) -> None:
        with self._lock:
            self.step_metrics.append(metrics)

    def finish(self) -> None:
        self.ended_at = time.time()

    def api_cost_usd(self) -> float:
        total = 0.0
        for model, counts in self.api_usage_by_model.items():
            in_rate, out_rate = API_PRICE_PER_1M_USD.get(model, (2.0, 10.0))
            total += (counts["prompt_tokens"] / 1_000_000.0) * in_rate
            total += (counts["completion_tokens"] / 1_000_000.0) * out_rate
        return round(total, 5)

    def gpu_hours(self) -> float:
        wall_s = (self.ended_at or time.time()) - self.started_at
        return round((wall_s / 3600.0) * self.num_gpus, 5)

    def modal_cost_usd(self) -> float:
        rate = GPU_HOURLY_USD.get(self.gpu_type, 0.0)
        return round(self.gpu_hours() * rate, 4)

    def summary(self) -> dict:
        wall_s = round((self.ended_at or time.time()) - self.started_at, 2)
        modal_usd = self.modal_cost_usd()
        api_usd = self.api_cost_usd()
        return {
            "arm": self.arm,
            "phase": self.phase,
            "gpu_type": self.gpu_type,
            "num_gpus": self.num_gpus,
            "wall_clock_s": wall_s,
            "wall_clock_min": round(wall_s / 60.0, 2),
            "rollout_wall_s": round(self.rollout_wall_s, 2),
            "train_wall_s": round(self.train_wall_s, 2),
            "judge_wall_s": round(self.judge_wall_s, 2),
            "gpu_hours": self.gpu_hours(),
            "modal_usd": modal_usd,
            "judge_api_usd": api_usd,
            "total_usd": round(modal_usd + api_usd, 4),
            "peak_vram_gb": self.peak_vram_gb,
            "api_calls": self.api_calls,
            "api_errors": self.api_errors,
            "api_usage_by_model": self.api_usage_by_model,
            "num_steps": len(self.step_metrics),
            "step_metrics": self.step_metrics,
            "meta": self.meta,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2) + "\n")
