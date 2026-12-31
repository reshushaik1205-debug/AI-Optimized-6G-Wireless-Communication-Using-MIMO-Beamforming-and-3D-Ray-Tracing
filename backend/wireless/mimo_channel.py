"""MIMO wireless channel generation, gain analysis, and log-det capacity calculations.

Implements complex-valued MIMO channels:
    y = H * x + n

Channel Models:
    1. Rayleigh: Independent i.i.d. complex Gaussian entries CN(0, 1).
    2. Rician: Deterministic rank-1 LoS component + Rayleigh NLoS component
       weighted by configurable K-factor (linear K = 10^(K_dB / 10)).
    3. AWGN: Deterministic orthogonal reference channel normalized so
       ||H||_F^2 = N_r * N_t (reduces to H = [1] for SISO 1x1).
"""

from __future__ import annotations

import math

import numpy as np

from backend.wireless.channel_model import _validate_positive_scalar
from backend.wireless.constants import db_to_linear

VALID_CHANNEL_MODELS = ("Rayleigh", "Rician", "AWGN")


def validate_antenna_count(count: int, name: str) -> int:
    """Validate strictly positive integer antenna count (rejecting bools/floats)."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {count!r}.")
    val = int(count)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}.")
    return val


def generate_mimo_channel_matrix(
    num_rx: int,
    num_tx: int,
    channel_model: str = "Rayleigh",
    k_factor_db: float = 6.0,
    seed: int = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a complex-valued (num_rx x num_tx) MIMO channel matrix H.

    Normalized so that E[|h_{i,j}|^2] = 1 across entries (E[||H||_F^2] = num_rx * num_tx).
    """
    nr = validate_antenna_count(num_rx, "num_rx")
    nt = validate_antenna_count(num_tx, "num_tx")
    if channel_model not in VALID_CHANNEL_MODELS:
        raise ValueError(
            f"Unsupported channel_model {channel_model!r}. Expected one of {VALID_CHANNEL_MODELS}."
        )
    if isinstance(k_factor_db, bool) or not math.isfinite(float(k_factor_db)):
        raise ValueError(f"k_factor_db must be a finite number, got {k_factor_db}.")

    generator = rng if rng is not None else np.random.default_rng(seed)

    if channel_model == "AWGN":
        if nr == 1 and nt == 1:
            return np.ones((1, 1), dtype=np.complex128)
        # Orthonormal DFT submatrix scaled so ||H||_F^2 = nr * nt
        n_max = max(nr, nt)
        dft = np.fft.fft(np.eye(n_max, dtype=np.complex128)) / math.sqrt(n_max)
        sub = dft[:nr, :nt]
        # Re-orthonormalize rectangular slice via reduced QR/SVD so columns or rows are orthogonal
        u, _, vh = np.linalg.svd(sub, full_matrices=False)
        ortho = u @ vh
        return ortho * math.sqrt(max(nr, nt))

    h_nlos = (
        generator.standard_normal((nr, nt)) + 1j * generator.standard_normal((nr, nt))
    ) / math.sqrt(2.0)

    if channel_model == "Rayleigh":
        return h_nlos.astype(np.complex128)

    # Rician fading: H = sqrt(K/(K+1)) * H_LoS + sqrt(1/(K+1)) * H_NLoS
    k_lin = float(db_to_linear(float(k_factor_db)))
    rx_idx = np.arange(nr, dtype=float)[:, None]
    tx_idx = np.arange(nt, dtype=float)[None, :]
    # Deterministic far-field LoS steering phases with |H_LoS[i,j]| = 1
    theta_r = math.radians(15.0)
    theta_t = math.radians(22.0)
    h_los = np.exp(1j * math.pi * (rx_idx * math.sin(theta_r) - tx_idx * math.sin(theta_t)))
    return math.sqrt(k_lin / (k_lin + 1.0)) * h_los + math.sqrt(1.0 / (k_lin + 1.0)) * h_nlos


def analyze_mimo_channel(H: np.ndarray) -> dict[str, float | np.ndarray]:
    """Compute Frobenius gain, average per-element gain, singular values, and condition number."""
    if not isinstance(H, np.ndarray) or H.ndim != 2 or H.size == 0:
        raise ValueError("H must be a non-empty 2D NumPy array.")
    if not np.all(np.isfinite(H)):
        raise ValueError("Channel matrix H must contain only finite entries.")

    nr, nt = H.shape
    fro_sq = float(np.sum(np.abs(H) ** 2))
    avg_element_gain = fro_sq / (nr * nt)
    singular_values = np.linalg.svd(H, compute_uv=False)
    s_max = float(singular_values[0])
    s_min = float(singular_values[-1])
    cond_num = float(s_max / s_min) if s_min > 1e-12 else float("inf")

    return {
        "frobenius_norm_sq": fro_sq,
        "avg_element_gain_linear": avg_element_gain,
        "singular_values": singular_values,
        "condition_number": cond_num,
        "effective_rank": float(np.sum(singular_values > 1e-6 * s_max)) if s_max > 0 else 0.0,
    }


def compute_mimo_capacity_bps(
    H: np.ndarray,
    bandwidth_mhz: float,
    snr_linear: float,
) -> float:
    """Compute Gaussian MIMO channel capacity using numerically stable slogdet.

    Formula:
        C = B * log2 det(I_Nr + (SNR / Nt) * H * H^H)
    """
    if not isinstance(H, np.ndarray) or H.ndim != 2 or H.size == 0:
        raise ValueError("H must be a non-empty 2D NumPy array.")
    if not np.all(np.isfinite(H)):
        raise ValueError("Channel matrix H must contain only finite entries.")
    bw_mhz = _validate_positive_scalar(bandwidth_mhz, "bandwidth_mhz")
    if isinstance(snr_linear, bool) or not math.isfinite(float(snr_linear)) or float(snr_linear) < 0.0:
        raise ValueError(f"snr_linear must be finite and >= 0, got {snr_linear}.")

    nr, nt = H.shape
    snr_val = float(snr_linear)
    gram = np.eye(nr, dtype=np.complex128) + (snr_val / nt) * (H @ H.conj().T)
    # Enforce exact Hermiticity to suppress tiny floating-point asymmetry
    gram = 0.5 * (gram + gram.conj().T)
    sign, logdet_nat = np.linalg.slogdet(gram)
    if sign.real <= 0.0:
        raise ValueError("Channel capacity matrix failed positive-definiteness check.")

    spectral_efficiency = max(0.0, float(logdet_nat / math.log(2.0)))
    return float(bw_mhz * 1e6 * spectral_efficiency)


def apply_mimo_channel(
    H: np.ndarray,
    tx_symbols: np.ndarray,
    snr_linear: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Propagate transmitted matrix X (Nt x K) through y = Hx + n.

    Assumes E[|x_{j,k}|^2] = 1 / Nt so total Tx power per channel use is normalized to 1,
    and n ~ CN(0, sigma_n^2 I_Nr) with sigma_n^2 = 1 / snr_linear.
    Returns (y, noise, noise_variance_per_rx).
    """
    if not isinstance(H, np.ndarray) or H.ndim != 2:
        raise ValueError("H must be a 2D array.")
    if not isinstance(tx_symbols, np.ndarray) or tx_symbols.ndim != 2:
        raise ValueError("tx_symbols must be a 2D array of shape (Nt, num_symbols).")
    nr, nt = H.shape
    if tx_symbols.shape[0] != nt:
        raise ValueError(
            f"Dimension mismatch: H has Nt={nt} columns, but tx_symbols has {tx_symbols.shape[0]} rows."
        )
    snr_val = _validate_positive_scalar(snr_linear, "snr_linear")

    noise_var = 1.0 / snr_val
    noise_std = math.sqrt(noise_var / 2.0)
    num_slots = tx_symbols.shape[1]
    noise = noise_std * (
        rng.standard_normal((nr, num_slots)) + 1j * rng.standard_normal((nr, num_slots))
    )
    y = H @ tx_symbols + noise
    return y, noise, noise_var
