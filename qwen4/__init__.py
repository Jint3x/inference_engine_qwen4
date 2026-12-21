"""Qwen4-35B-A3B CPU inference engine.

Prevent OpenBLAS (NumPy) and GNU OpenMP (qwen4.kernels) from oversubscribing
CPU cores when interleaved inside the forward pass. Respects explicit user
environment overrides via `setdefault`.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
