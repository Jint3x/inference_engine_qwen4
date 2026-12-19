"""Offline bit-exactness verification dataset, golden generator, and streaming snapshot tool."""
from __future__ import annotations

from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
PROMPTS_PATH = VERIFICATION_DIR / "prompts.json"
GOLDEN_PATH = VERIFICATION_DIR / "golden.npz"
