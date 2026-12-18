import numpy as np


def compute_channel_bounds(df, sensor_cols):
    bounds = {}
    for col in sensor_cols:
        values = df[col].to_numpy(dtype=float)
        bounds[col] = (float(values.min()), float(values.max()))
    return bounds


def add_gaussian_noise(df, sensor_cols, snr_db, random_state=42):
    degraded = df.copy()
    rng = np.random.default_rng(random_state)

    for col in sensor_cols:
        values = degraded[col].to_numpy(dtype=float)
        signal_power = float(values.var())
        if signal_power == 0:
            continue

        # AC ισχύς (διακύμανση) ώστε ο θόρυβος να μην επηρεάζεται από DC offset
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=len(values))
        degraded[col] = values + noise

    return degraded


def simulate_adc(df, sensor_cols, bits, bounds=None):
    degraded = df.copy()
    levels = 2 ** int(bits)

    for col in sensor_cols:
        values = degraded[col].to_numpy(dtype=float)
        if bounds and col in bounds:
            v_min, v_max = bounds[col]
        else:
            v_min, v_max = float(values.min()), float(values.max())

        if v_max <= v_min or levels < 2:
            continue

        step = (v_max - v_min) / (levels - 1)
        clipped = np.clip(values, v_min, v_max)
        degraded[col] = np.round((clipped - v_min) / step) * step + v_min

    return degraded


def apply_imperfections(
    df,
    sensor_cols,
    use_noise=False,
    snr_db=20.0,
    use_adc=False,
    adc_bits=8,
    bounds=None,
    random_state=42,
):
    result = df.copy()

    # Πρώτα θόρυβος, μετά κβάντιση στον ADC
    if use_noise:
        result = add_gaussian_noise(result, sensor_cols, snr_db, random_state)
    if use_adc:
        result = simulate_adc(result, sensor_cols, adc_bits, bounds)

    return result