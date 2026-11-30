import os

import numpy as np
import pandas as pd
from numpy.fft import fft, fftfreq, ifft

mic_file = "data/array.xlsx"
center_freq = 533
clean_file = "data/clean.xlsx"
align_clean = True
output_dir = "output"

n_mics = 16
sample_rate = 48000
sound_speed = 343.0
freq_tolerance = 3.0
wideband_range = [0.0, 10000.0]
noise_freqs = np.array(
    [100, 300, 500, 700, 900, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
)

mic_distances = np.array([
    0.78, 0.786, 0.81, 0.83, 0.86, 0.89, 0.92, 0.935,
    0.941, 0.935, 0.92, 0.89, 0.86, 0.83, 0.81, 0.786,
])


def compute_fft(signal, sample_rate):
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / sample_rate)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[:n // 2])


def energy_in_range(signal, sample_rate, freq_range):
    xf, yf = compute_fft(signal, sample_rate)
    mask = (xf >= freq_range[0]) & (xf <= freq_range[1])
    return float(np.sum(yf[mask] ** 2))


def energy_at_freqs(signal, sample_rate, target_freqs):
    xf, yf = compute_fft(signal, sample_rate)
    amplitudes = np.interp(target_freqs, xf, yf)
    return float(np.sum(amplitudes ** 2))


def snr_db(signal_energy, noise_energy):
    if noise_energy <= 0:
        return np.inf
    return 10.0 * np.log10(signal_energy / noise_energy)


def bandpass(signal, sample_rate, freq_range):
    signal = np.asarray(signal, dtype=float)
    spectrum = fft(signal)
    freqs = fftfreq(len(signal), 1.0 / sample_rate)
    keep = (np.abs(freqs) >= freq_range[0]) & (np.abs(freqs) <= freq_range[1])
    return np.real(ifft(spectrum * keep))


def load_clean_signal(path, sample_rate):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        from scipy.io import wavfile
        from scipy.signal import resample

        file_rate, data = wavfile.read(path)
        data = np.asarray(data, dtype=float)
        if data.ndim == 2:
            data = data[:, 0]
        if int(file_rate) != int(sample_rate):
            new_length = int(round(len(data) * float(sample_rate) / float(file_rate)))
            data = resample(data, new_length)
        return data
    if ext in (".xlsx", ".xls"):
        table = pd.read_excel(path)
        return table.iloc[:, 0].to_numpy(dtype=float)
    if ext == ".csv":
        table = pd.read_csv(path)
        return table.iloc[:, 0].to_numpy(dtype=float)
    raise ValueError("clean signal must be wav, xlsx, xls, or csv")


def align_clean_signal(reference, anchor):
    from scipy.signal import correlate, correlation_lags

    reference = np.asarray(reference, dtype=float)
    anchor = np.asarray(anchor, dtype=float)
    ref_centered = reference - np.mean(reference)
    anchor_centered = anchor - np.mean(anchor)
    correlation = correlate(anchor_centered, ref_centered, mode="full")
    lags = correlation_lags(len(anchor_centered), len(ref_centered), mode="full")
    lag = int(lags[int(np.argmax(correlation))])

    aligned = np.zeros(len(anchor), dtype=float)
    if lag >= 0:
        copy_length = min(len(reference), len(anchor) - lag)
        if copy_length > 0:
            aligned[lag:lag + copy_length] = reference[:copy_length]
    else:
        start = -lag
        copy_length = min(len(reference) - start, len(anchor))
        if copy_length > 0:
            aligned[:copy_length] = reference[start:start + copy_length]
    if copy_length <= 0:
        raise ValueError("clean signal does not overlap the array recording")
    return aligned, lag, copy_length


def si_sdr(estimate, reference):
    estimate = np.asarray(estimate, dtype=float)
    reference = np.asarray(reference, dtype=float)
    estimate = estimate - np.mean(estimate)
    reference = reference - np.mean(reference)
    reference_energy = float(np.dot(reference, reference))
    if reference_energy == 0.0:
        return -np.inf
    alpha = float(np.dot(estimate, reference) / reference_energy)
    target = alpha * reference
    distortion = estimate - target
    distortion_energy = float(np.dot(distortion, distortion))
    if distortion_energy == 0.0:
        return np.inf
    return 10.0 * np.log10(float(np.dot(target, target)) / distortion_energy)


def evaluate_recording(path, freq_range, clean_path):
    data = pd.read_excel(path)
    channels = np.column_stack([
        data.iloc[:, i].to_numpy(dtype=float) for i in range(n_mics)
    ])

    delays = (mic_distances / sound_speed * sample_rate).astype(int)
    aligned = np.column_stack([
        np.roll(channels[:, i], int(delays[i])) for i in range(n_mics)
    ])

    snapshot = aligned.T
    covariance = np.cov(snapshot)
    steering = np.ones(n_mics)
    covariance_inv = np.linalg.inv(covariance)
    weights = covariance_inv @ steering / (steering @ covariance_inv @ steering)
    mvdr = np.real(weights @ snapshot)

    signal_before = np.mean([
        energy_in_range(channels[:, i], sample_rate, freq_range) for i in range(n_mics)
    ])
    noise_before = np.mean([
        energy_at_freqs(channels[:, i], sample_rate, noise_freqs) for i in range(n_mics)
    ])
    signal_after = energy_in_range(mvdr, sample_rate, freq_range)
    noise_after = energy_at_freqs(mvdr, sample_rate, noise_freqs)
    snr_gain = snr_db(signal_after, noise_after) - snr_db(signal_before, noise_before)

    anchor = np.mean(aligned, axis=1)
    clean_lag = 0
    clean_overlap = len(anchor)
    if clean_path:
        clean = load_clean_signal(clean_path, sample_rate)
        if align_clean:
            reference, clean_lag, clean_overlap = align_clean_signal(clean, anchor)
        elif len(clean) != len(anchor):
            copy_length = min(len(clean), len(anchor))
            reference = np.zeros(len(anchor), dtype=float)
            reference[:copy_length] = clean[:copy_length]
            clean_overlap = copy_length
        else:
            reference = clean
        reference_name = os.path.basename(clean_path)
    else:
        reference = bandpass(anchor, sample_rate, freq_range)
        reference_name = "array_average_target_band"
    si_sdr_before = float(np.mean([
        si_sdr(aligned[:, i], reference) for i in range(n_mics)
    ]))
    si_sdr_after = si_sdr(mvdr, reference)
    si_sdr_gain = si_sdr_after - si_sdr_before

    def residual_energy(signal):
        total = energy_in_range(signal, sample_rate, wideband_range)
        target = energy_in_range(signal, sample_rate, freq_range)
        return max(total - target, 0.0)

    residual_before = float(np.mean([
        residual_energy(channels[:, i]) for i in range(n_mics)
    ]))
    residual_after = residual_energy(mvdr)
    if residual_after <= 0 or residual_before <= 0:
        residual_attenuation = np.inf
    else:
        residual_attenuation = 10.0 * np.log10(residual_before / residual_after)

    return {
        "snr_before_db": snr_db(signal_before, noise_before),
        "snr_after_db": snr_db(signal_after, noise_after),
        "snr_gain_db": snr_gain,
        "si_sdr_before_db": si_sdr_before,
        "si_sdr_after_db": si_sdr_after,
        "si_sdr_gain_db": si_sdr_gain,
        "residual_before": residual_before,
        "residual_after": residual_after,
        "residual_attenuation_db": residual_attenuation,
        "reference_name": reference_name,
        "clean_lag_samples": clean_lag,
        "clean_overlap_samples": clean_overlap,
    }


def main():
    if center_freq not in (400, 533):
        raise ValueError("center_freq must be 400 or 533")

    freq_range = [center_freq - freq_tolerance, center_freq + freq_tolerance]
    os.makedirs(output_dir, exist_ok=True)
    if clean_file and not os.path.isfile(clean_file):
        raise FileNotFoundError(clean_file)

    metrics = evaluate_recording(mic_file, freq_range, clean_file)
    file_name = os.path.splitext(os.path.basename(mic_file))[0]

    print(file_name)
    print(metrics["reference_name"])
    if clean_file:
        print(metrics["clean_lag_samples"], metrics["clean_overlap_samples"])
    print(f"{freq_range[0]:.0f}-{freq_range[1]:.0f} Hz")
    print(metrics["snr_before_db"], metrics["snr_after_db"], metrics["snr_gain_db"])
    print(metrics["si_sdr_before_db"], metrics["si_sdr_after_db"], metrics["si_sdr_gain_db"])
    print(metrics["residual_attenuation_db"])

    result = pd.DataFrame({
        "file": [file_name],
        "center_freq_hz": [center_freq],
        "target_band_hz": [f"{freq_range[0]:.0f}-{freq_range[1]:.0f}"],
        "reference": [metrics["reference_name"]],
        "clean_lag_samples": [metrics["clean_lag_samples"]],
        "clean_overlap_samples": [metrics["clean_overlap_samples"]],
        "snr_before_db": [metrics["snr_before_db"]],
        "snr_after_db": [metrics["snr_after_db"]],
        "snr_gain_db": [metrics["snr_gain_db"]],
        "si_sdr_before_db": [metrics["si_sdr_before_db"]],
        "si_sdr_after_db": [metrics["si_sdr_after_db"]],
        "si_sdr_gain_db": [metrics["si_sdr_gain_db"]],
        "residual_before": [metrics["residual_before"]],
        "residual_after": [metrics["residual_after"]],
        "residual_attenuation_db": [metrics["residual_attenuation_db"]],
    })
    output_path = os.path.join(output_dir, f"{file_name}_si_sdr_{center_freq}Hz.xlsx")
    result.to_excel(output_path, index=False)
    print(output_path)


if __name__ == "__main__":
    main()
