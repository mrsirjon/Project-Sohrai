"""Run configuration, loaded from a YAML file in configs/."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    experiment: str
    base_model: str
    processor_fallback: str = "openai/whisper-small"
    # Whisper has no Santali token; the Bengali prompt worked best in our E0 baseline and is kept fixed.
    language: str = "bengali"
    task: str = "transcribe"

    # data
    manifest: str = "inputs/manifest_v1.parquet"
    data_report: str = "inputs/data_report.json"
    expected_fingerprint_prefix: str = "7d897a1d511d190e"
    use_rasa: bool = False
    rasa_repo: str = "ai4bharat/Rasa"
    rasa_dir: str = "Santali"
    rasa_weight: int = 1
    max_label_tokens: int = 448

    # recipe
    per_device_batch: int = 16
    grad_accum: int = 4
    learning_rate: float = 1e-5
    warmup_steps: int = 500
    epochs: float = 3
    eval_every: int = 1000
    dev_eval_clips: int = 1000
    spec_augment_time_mask: float = 0.05
    gradient_checkpointing: bool = False
    seed: int = 42

    # infrastructure
    work_dir: str = "runs/sohrai"
    audio_dir: str = "audio"
    prep_workers: int = 8
    num_workers: int = 12
    price_per_hour: float = 0.0
    speed_test_steps: int = 150
    push_to_hub_repo: str | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, **overrides) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        extra = {k: raw.pop(k) for k in list(raw) if k not in known}
        cfg = cls(**raw)
        cfg.extra.update(extra)
        if cfg.push_to_hub_repo and cfg.push_to_hub_repo == cfg.base_model:
            raise ValueError("push_to_hub_repo equals base_model: refusing to overwrite the starting model.")
        return cfg

    @property
    def work(self) -> Path:
        p = Path(self.work_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def audio(self) -> Path:
        p = Path(self.audio_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


def hf_token() -> str:
    """HF token from the environment, Kaggle secrets, or `hf auth login` (never hard-coded)."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            tok = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        except Exception:
            pass
    if not tok:
        try:
            from huggingface_hub import get_token

            tok = (get_token() or "").strip()
        except Exception:
            pass
    return tok
