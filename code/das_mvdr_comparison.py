import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq

plt.rcParams["font.sans-serif"] = ["STFangsong", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

mic_file = "data/array.xlsx"
output_dir = "output"
file_tag = "recording"

n_mics = 16
sample_rate = 48000
sound_speed = 343

mic_distances = {
    "mic1": 0.78, "mic2": 0.786, "mic3": 0.81, "mic4": 0.83,
    "mic5": 0.86, "mic6": 0.89, "mic7": 0.92, "mic8": 0.935,
    "mic9": 0.941, "mic10": 0.935, "mic11": 0.92, "mic12": 0.89,
    "mic13": 0.86, "mic14": 0.83, "mic15": 0.81, "mic16": 0.786,
}

center_freq = 400
freq_tolerance = 3
target_freq_range = [center_freq - freq_tolerance, center_freq + freq_tolerance]
noise_freqs = np.array(
    [100, 300, 500, 700, 900, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
)


def compute_fft(signal, sample_rate):
    signal = np.asarray(signal)
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / sample_rate)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[:n // 2])


def calculate_energy_in_freq_range(signal, sample_rate, freq_range):
    xf, yf = compute_fft(signal, sample_rate)
    freq_mask = (xf >= freq_range[0]) & (xf <= freq_range[1])
    return float(np.sum(yf[freq_mask] ** 2))


def calculate_energy_at_target_freqs(signal, sample_rate, target_freqs):
    xf, yf = compute_fft(signal, sample_rate)
    interpolated_amplitudes = np.interp(target_freqs, xf, yf)
    return float(np.sum(interpolated_amplitudes ** 2))


def safe_snr_calc(signal_energy, noise_energy):
    if noise_energy == 0:
        return np.inf, np.inf
    linear_snr = signal_energy / noise_energy
    db_snr = 10 * np.log10(linear_snr)
    return linear_snr, db_snr


def main():
    os.makedirs(output_dir, exist_ok=True)

    data = pd.read_excel(mic_file)
    print(data.head())

    mic_data = {f"mic{i}": data.iloc[:, i - 1].to_numpy(dtype=float) for i in range(1, n_mics + 1)}

    sample_delay = {
        f"mic{i}": int(mic_distances[f"mic{i}"] / sound_speed * sample_rate)
        for i in range(1, n_mics + 1)
    }
    X = np.vstack([np.roll(mic_data[f"mic{i}"], sample_delay[f"mic{i}"]) for i in range(1, n_mics + 1)])

    d = np.ones(n_mics, dtype=float)

    w_das = d / np.dot(d, d)
    das_signal = w_das @ X

    R = np.cov(X)
    R_inv = np.linalg.inv(R)
    w_mvdr = R_inv @ d / (d.T @ R_inv @ d)
    mvdr_signal = np.real(w_mvdr @ X)

    energy_mic_signal = {
        f"mic{i}": calculate_energy_in_freq_range(mic_data[f"mic{i}"], sample_rate, target_freq_range)
        for i in range(1, n_mics + 1)
    }
    energy_mic_noise = {
        f"mic{i}": calculate_energy_at_target_freqs(mic_data[f"mic{i}"], sample_rate, noise_freqs)
        for i in range(1, n_mics + 1)
    }
    avg_signal = float(np.mean(list(energy_mic_signal.values())))
    avg_noise = float(np.mean(list(energy_mic_noise.values())))

    das_signal_energy = calculate_energy_in_freq_range(das_signal, sample_rate, target_freq_range)
    das_noise_energy = calculate_energy_at_target_freqs(das_signal, sample_rate, noise_freqs)
    mvdr_signal_energy = calculate_energy_in_freq_range(mvdr_signal, sample_rate, target_freq_range)
    mvdr_noise_energy = calculate_energy_at_target_freqs(mvdr_signal, sample_rate, noise_freqs)

    snr_lin_before, snr_db_before = safe_snr_calc(avg_signal, avg_noise)
    snr_lin_das, snr_db_das = safe_snr_calc(das_signal_energy, das_noise_energy)
    snr_lin_mvdr, snr_db_mvdr = safe_snr_calc(mvdr_signal_energy, mvdr_noise_energy)

    def noise_reduction_rate(noise_after):
        return (avg_noise - noise_after) / avg_noise * 100

    def signal_retention_rate(signal_after):
        return signal_after / avg_signal * 100

    print(target_freq_range[0], target_freq_range[1], avg_signal, das_signal_energy, mvdr_signal_energy)
    print(noise_freqs.tolist(), avg_noise, das_noise_energy, mvdr_noise_energy)
    print(snr_lin_before, snr_db_before, snr_lin_das, snr_db_das, snr_lin_mvdr, snr_db_mvdr)

    wave_path = os.path.join(output_dir, f"{file_tag}_das_mvdr_waveform.xlsx")
    pd.DataFrame({
        "das_signal": das_signal,
        "mvdr_signal": mvdr_signal,
    }).to_excel(wave_path, index=False)

    snr_table = pd.DataFrame({
        "stage": ["before", "das", "mvdr", "das_gain", "mvdr_gain", "mvdr_vs_das"],
        "signal_energy": [avg_signal, das_signal_energy, mvdr_signal_energy, "-", "-", "-"],
        "noise_energy": [avg_noise, das_noise_energy, mvdr_noise_energy, "-", "-", "-"],
        "signal_retention_pct": [100.0, signal_retention_rate(das_signal_energy), signal_retention_rate(mvdr_signal_energy), "-", "-", "-"],
        "noise_reduction_pct": [0.0, noise_reduction_rate(das_noise_energy), noise_reduction_rate(mvdr_noise_energy), "-", "-", "-"],
        "snr_linear": [snr_lin_before, snr_lin_das, snr_lin_mvdr, snr_lin_das - snr_lin_before, snr_lin_mvdr - snr_lin_before, snr_lin_mvdr - snr_lin_das],
        "snr_db": [snr_db_before, snr_db_das, snr_db_mvdr, snr_db_das - snr_db_before, snr_db_mvdr - snr_db_before, snr_db_mvdr - snr_db_das],
    })

    mic_names = [f"mic{i}" for i in range(1, n_mics + 1)]
    energy_table = pd.DataFrame({
        "microphone": mic_names + ["avg_mics", "das_output", "mvdr_output"],
        f"energy_{target_freq_range[0]}-{target_freq_range[1]}hz": (
            list(energy_mic_signal.values()) + [avg_signal, das_signal_energy, mvdr_signal_energy]
        ),
        "energy_noise_freqs": (
            list(energy_mic_noise.values()) + [avg_noise, das_noise_energy, mvdr_noise_energy]
        ),
    })

    weight_table = pd.DataFrame({
        "microphone": mic_names,
        "delay_samples": [sample_delay[name] for name in mic_names],
        "w_das": w_das,
        "w_mvdr_real": np.real(w_mvdr),
        "w_mvdr_imag": np.imag(w_mvdr),
    })

    compare_path = os.path.join(output_dir, f"{file_tag}_das_mvdr_snr.xlsx")
    with pd.ExcelWriter(compare_path) as writer:
        snr_table.to_excel(writer, sheet_name="snr", index=False)
        energy_table.to_excel(writer, sheet_name="channel_energy", index=False)
        weight_table.to_excel(writer, sheet_name="weights", index=False)

    print(wave_path)
    print(compare_path)

    n = len(das_signal)
    t_idx = np.arange(n)
    xf_das, yf_das = compute_fft(das_signal, sample_rate)
    xf_mvdr, yf_mvdr = compute_fft(mvdr_signal, sample_rate)
    channel_spectra = [
        compute_fft(mic_data[f"mic{i}"], sample_rate)[1]
        for i in range(1, n_mics + 1)
    ]
    xf_ref, _ = compute_fft(mic_data["mic1"], sample_rate)
    yf_ref = np.mean(channel_spectra, axis=0)

    fig_t, ax_t = plt.subplots(figsize=(16, 4))
    ax_t.plot(t_idx, das_signal, linewidth=0.8, label="DAS", alpha=0.85)
    ax_t.plot(t_idx, mvdr_signal, linewidth=0.8, label="MVDR", alpha=0.85)
    ax_t.set_title("DAS and MVDR (time domain)")
    ax_t.set_xlabel("sample index")
    ax_t.set_ylabel("amplitude")
    ax_t.grid(True)
    ax_t.legend()
    fig_t.tight_layout()
    time_fig = os.path.join(output_dir, f"{file_tag}_das_mvdr_time.png")
    fig_t.savefig(time_fig, dpi=150)

    fig_f, ax_f = plt.subplots(figsize=(16, 4))
    ax_f.plot(xf_ref, yf_ref, linewidth=0.7, label="Average", alpha=0.6)
    ax_f.plot(xf_das, yf_das, linewidth=0.9, label="DAS")
    ax_f.plot(xf_mvdr, yf_mvdr, linewidth=0.9, label="MVDR")
    ax_f.axvspan(target_freq_range[0], target_freq_range[1], color="green", alpha=0.15, label="target band")
    ax_f.set_xlim(0, 8000)
    ax_f.set_title("DAS and MVDR (magnitude spectrum, 0-8000 Hz)")
    ax_f.set_xlabel("frequency (Hz)")
    ax_f.set_ylabel("amplitude")
    ax_f.grid(True)
    ax_f.legend()
    fig_f.tight_layout()
    freq_fig = os.path.join(output_dir, f"{file_tag}_das_mvdr_spectrum.png")
    fig_f.savefig(freq_fig, dpi=150)

    fig_s, ax_s = plt.subplots(figsize=(8, 4))
    labels = ["before", "DAS", "MVDR"]
    values = [snr_db_before, snr_db_das, snr_db_mvdr]
    bars = ax_s.bar(labels, values, color=["#8d99ae", "#4cc9f0", "#f72585"])
    ax_s.set_ylabel("SNR (dB)")
    ax_s.set_title(f"SNR comparison | MVDR exceeds DAS by {snr_db_mvdr - snr_db_das:.2f} dB")
    ax_s.grid(True, axis="y")
    for bar, value in zip(bars, values):
        ax_s.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}",
                  ha="center", va="bottom")
    fig_s.tight_layout()
    snr_fig = os.path.join(output_dir, f"{file_tag}_das_mvdr_snr.png")
    fig_s.savefig(snr_fig, dpi=150)
    plt.close("all")

    print(time_fig)
    print(freq_fig)
    print(snr_fig)


if __name__ == "__main__":
    main()
