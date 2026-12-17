from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def compute_channel_bounds(
    df: pd.DataFrame, sensor_cols: List[str]
) -> Dict[str, Tuple[float, float]]:
    """Υπολογίζει το εύρος (min, max) κάθε αισθητήρα για το Full-Scale Range του ADC."""
    bounds: Dict[str, Tuple[float, float]] = {}
    for col in sensor_cols:
        values = df[col].to_numpy(dtype=float)
        bounds[col] = (float(np.nanmin(values)), float(np.nanmax(values)))
    return bounds


def add_gaussian_noise(
    df: pd.DataFrame,
    sensor_cols: List[str],
    snr_db: float,
    random_state: int = 42,
) -> pd.DataFrame:
    """Προσθέτει λευκό γκαουσιανό θόρυβο (AWGN) βάσει SNR σε dB."""
    degraded = df.copy()
    rng = np.random.default_rng(random_state)

    for col in sensor_cols:
        values = degraded[col].to_numpy(dtype=float)
        # Υπολογισμός AC ισχύος σήματος (διακύμανση) ώστε να μη μας επηρεάζει το DC offset
        signal_power = float(np.nanvar(values))
        if signal_power <= 0.0:
            continue

        # Μετατροπή SNR (dB) σε τυπική απόκλιση θορύβου και πρόσθεση στο σήμα
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(loc=0.0, scale=np.sqrt(noise_power), size=len(values))
        degraded[col] = values + noise

    return degraded


def simulate_adc(
    df: pd.DataFrame,
    sensor_cols: List[str],
    bits: int,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Προσομοιώνει κβάντιση N-bit ADC σε 2^N διακριτά επίπεδα."""
    degraded = df.copy()
    levels = 2 ** int(bits)

    for col in sensor_cols:
        values = degraded[col].to_numpy(dtype=float)
        if bounds is not None and col in bounds:
            v_min, v_max = bounds[col]
        else:
            v_min, v_max = float(np.nanmin(values)), float(np.nanmax(values))

        if v_max <= v_min or levels < 2:
            continue

        # Υπολογισμός βήματος (LSB), κορεσμός στα όρια (clip) και στρογγυλοποίηση σε σκαλοπάτια
        step = (v_max - v_min) / (levels - 1)
        clipped = np.clip(values, v_min, v_max)
        degraded[col] = np.round((clipped - v_min) / step) * step + v_min

    return degraded


def apply_imperfections(
    df: pd.DataFrame,
    sensor_cols: List[str],
    use_noise: bool = False,
    snr_db: float = 20.0,
    use_adc: bool = False,
    adc_bits: int = 8,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Εφαρμόζει τις ατέλειες με τη φυσική σειρά κυκλώματος: Θόρυβος -> ADC."""
    result = df.copy()

    if use_noise:
        result = add_gaussian_noise(
            result, sensor_cols=sensor_cols, snr_db=snr_db, random_state=random_state
        )

    if use_adc:
        result = simulate_adc(
            result, sensor_cols=sensor_cols, bits=adc_bits, bounds=bounds
        )

    return result