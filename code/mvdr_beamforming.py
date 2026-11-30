import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

plt.rcParams["font.family"] = "STFangsong"

mic_file = "data/array.xlsx"
sample_rate = 48000
sound_speed = 343
noise_freqs = np.array([100, 300, 500, 700, 900, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000])
target_freqs = np.array([533])
mic_distances = {
    "mic1": 0.78, "mic2": 0.786, "mic3": 0.81, "mic4": 0.83, "mic5": 0.86, "mic6": 0.89, "mic7": 0.92, "mic8": 0.935,
    "mic9": 0.941, "mic10": 0.935, "mic11": 0.92, "mic12": 0.89, "mic13": 0.86, "mic14": 0.83, "mic15": 0.81,
    "mic16": 0.786
}


def compute_fft(signal, sample_rate):
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / sample_rate)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[0:n // 2])


def compute_energy(signal):
    return np.sum(signal ** 2)


def calculate_energy_at_target_freqs(signal, sample_rate, freqs):
    xf, yf = compute_fft(signal, sample_rate)
    interpolated_amplitudes = np.interp(freqs, xf, yf)
    return np.sum(interpolated_amplitudes ** 2)


def main():
    data = pd.read_excel(mic_file)
    print(data.head())

    mic_data = {}
    for i in range(1, 17):
        mic_data[f"mic{i}"] = data.iloc[:, i - 1]

    delay_mic = {f"mic{i}": mic_distances[f"mic{i}"] / sound_speed for i in range(1, 17)}
    sample_delay_mic = {f"mic{i}": int(delay_mic[f"mic{i}"] * sample_rate) for i in range(1, 17)}

    mic_delayed_data = {}
    for i in range(1, 17):
        mic_delayed_data[f"mic{i}"] = np.roll(mic_data[f"mic{i}"], sample_delay_mic[f"mic{i}"])

    X = np.vstack([mic_delayed_data[f"mic{i}"] for i in range(1, 17)])
    R = np.cov(X)
    d = np.array([1] * 16)
    R_inv = np.linalg.inv(R)
    w_mvdr = R_inv @ d / (d.T @ R_inv @ d)
    mvdr_signal = w_mvdr @ X

    xf_mic = {}
    yf_mic = {}
    for i in range(1, 17):
        xf_mic[f"mic{i}"], yf_mic[f"mic{i}"] = compute_fft(mic_data[f"mic{i}"].values, sample_rate)
    xf_mvdr, yf_mvdr = compute_fft(mvdr_signal, sample_rate)

    energy_mic = {f"mic{i}": compute_energy(mic_data[f"mic{i}"].values) for i in range(1, 17)}
    energy_mvdr = compute_energy(mvdr_signal)

    n = len(mic_data["mic1"])
    t_idx = np.arange(n)

    fig1, axes1 = plt.subplots(4, 4, figsize=(18, 12))
    axes1 = axes1.flatten()
    for i in range(1, 17):
        ax = axes1[i - 1]
        sig = mic_data[f"mic{i}"].values
        ax.plot(t_idx, sig, linewidth=0.8)
        ax.set_title(f"Mic{i} time  E={energy_mic[f'mic{i}']:.3f}", fontsize=10)
        ax.set_xlabel("sample index")
        ax.set_ylabel("amplitude")
        ax.grid(True)
    fig1.suptitle("16-channel microphone signals (time domain)", fontsize=16)
    fig1.tight_layout(rect=[0, 0, 1, 0.95])

    fig2, axes2 = plt.subplots(4, 4, figsize=(18, 12))
    axes2 = axes2.flatten()
    for i in range(1, 17):
        ax = axes2[i - 1]
        ax.plot(xf_mic[f"mic{i}"], yf_mic[f"mic{i}"], linewidth=0.8)
        ax.set_title(f"Mic{i} spectrum", fontsize=10)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("amplitude")
        ax.grid(True)
    fig2.suptitle("16-channel microphone signals (magnitude spectrum)", fontsize=16)
    fig2.tight_layout(rect=[0, 0, 1, 0.95])

    fig3 = plt.figure(figsize=(16, 4))
    plt.plot(t_idx, mvdr_signal.real, linewidth=0.9, label="MVDR output (real)")
    plt.title(f"MVDR output (time domain)  E={energy_mvdr:.2e}")
    plt.xlabel("sample index")
    plt.ylabel("amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    fig4 = plt.figure(figsize=(16, 4))
    plt.plot(xf_mvdr, yf_mvdr, linewidth=0.9, label="MVDR spectrum")
    plt.title("MVDR output (magnitude spectrum)")
    plt.xlabel("frequency (Hz)")
    plt.ylabel("amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    os.makedirs("output", exist_ok=True)
    output_filename = "output/mvdr_signal.xlsx"
    mvdr_df = pd.DataFrame(mvdr_signal.real, columns=["mvdr_signal"])
    mvdr_df.to_excel(output_filename, index=False)
    print(output_filename)

    energy_mic_noise = {}
    for i in range(1, 17):
        energy_mic_noise[f"mic{i}"] = calculate_energy_at_target_freqs(
            mic_data[f"mic{i}"].values,
            sample_rate,
            noise_freqs
        )
    energy_mvdr_noise = calculate_energy_at_target_freqs(mvdr_signal.real, sample_rate, noise_freqs)

    energy_mic_target = {}
    for i in range(1, 17):
        energy_mic_target[f"mic{i}"] = calculate_energy_at_target_freqs(
            mic_data[f"mic{i}"].values,
            sample_rate,
            target_freqs
        )
    energy_mvdr_target = calculate_energy_at_target_freqs(mvdr_signal.real, sample_rate, target_freqs)
    energy_avg_target = float(np.mean(list(energy_mic_target.values())))

    print(target_freqs)
    print(energy_avg_target)
    print(energy_mvdr_target)

    results = pd.DataFrame({
        "microphone": [f"mic{i}" for i in range(1, 17)] + ["average", "mvdr_output"],
        "energy_target_hz": list(energy_mic_target.values()) + [energy_avg_target, energy_mvdr_target]
    })
    energy_output_filename = "output/mvdr_target_freq_energy.xlsx"
    results.to_excel(energy_output_filename, index=False)
    print(energy_output_filename)

    energy_avg_noise = float(np.mean(list(energy_mic_noise.values())))
    print(noise_freqs)
    print(energy_avg_noise)
    print(energy_mvdr_noise)
    noise_results = pd.DataFrame({
        "microphone": [f"mic{i}" for i in range(1, 17)] + ["average", "mvdr_output"],
        "energy_noise_freqs": list(energy_mic_noise.values()) + [energy_avg_noise, energy_mvdr_noise]
    })
    noise_results.to_excel("output/mvdr_noise_freq_energy.xlsx", index=False)
    plt.show()


if __name__ == "__main__":
    main()
