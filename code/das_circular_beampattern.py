import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "STFangsong", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

n_mics = 16
diameter = 0.17
sound_speed = 343.0
look_direction_deg = 0.0
frequencies = [500, 1000, 2000, 5000]

db_min = -30.0
a4_width_mm = 210.0
word_margin_mm = 25.4
n_cols = 2
save_dpi = 1000
output_dir = os.path.dirname(os.path.abspath(__file__))
output_name = "das_beampattern.png"


def circular_array_angles(n_mics):
    return np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False)


def das_beampattern_db(scan_deg, frequency, radius, angles, look_deg, sound_speed):
    k = 2.0 * np.pi * frequency / sound_speed
    phi = np.deg2rad(scan_deg)[:, None]
    theta = angles[None, :]
    phi0 = np.deg2rad(look_deg)
    phase = k * radius * (np.cos(theta - phi) - np.cos(theta - phi0))
    response = np.abs(np.mean(np.exp(1j * phase), axis=1))
    response = np.maximum(response, 1e-12)
    return 20.0 * np.log10(response)


def pattern_note(k_radius, n_mics):
    if k_radius > n_mics / 2.0:
        return "spatial aliasing"
    if k_radius < 1.0:
        return "wide main lobe"
    return "sidelobes visible"


def main():
    radius = diameter / 2.0
    angles = circular_array_angles(n_mics)
    scan_deg = np.linspace(0.0, 360.0, 721)
    scan_rad = np.deg2rad(scan_deg)

    n_freq = len(frequencies)
    n_rows = int(np.ceil(n_freq / n_cols))
    fig_width_in = (a4_width_mm - 2.0 * word_margin_mm) / 25.4
    fig_height_in = fig_width_in / n_cols * n_rows * 1.12
    fig, axes = plt.subplots(
        n_rows, n_cols,
        subplot_kw={"projection": "polar"},
        figsize=(fig_width_in, fig_height_in),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, frequency in zip(axes, frequencies):
        k_radius = 2.0 * np.pi * frequency / sound_speed * radius
        pattern_db = das_beampattern_db(
            scan_deg, frequency, radius, angles, look_direction_deg, sound_speed
        )
        pattern_plot = np.maximum(pattern_db, db_min)

        ax.fill(scan_rad, pattern_plot, color="#d9e6f2", zorder=2)
        ax.plot(scan_rad, pattern_plot, color="#1f4e79", linewidth=1.6, zorder=5)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_thetagrids(np.arange(0, 360, 45), labels=[""] * 8)
        ax.set_rlim(db_min, 0.0)
        ax.set_rticks([-20, -10, 0])
        ax.set_yticklabels([])
        ax.tick_params(axis="both", labelleft=False, labelbottom=False, width=0.7, length=3.0)
        ax.grid(False)
        ax.spines["polar"].set_color("#1a202c")
        ax.spines["polar"].set_linewidth(0.85)
        ring = np.linspace(0.0, 2.0 * np.pi, 361)
        for level in (-20, -10):
            ax.plot(ring, np.full_like(ring, level), color="#2d3748", linewidth=0.45, zorder=3)
        for degree in range(0, 360, 45):
            ax.plot(
                [np.deg2rad(degree), np.deg2rad(degree)],
                [db_min, 0.0],
                color="#2d3748",
                linewidth=0.45,
                zorder=3,
            )
        ax.set_title(
            f"{frequency:g} Hz (kR={k_radius:.2f}; {pattern_note(k_radius, n_mics)})",
            pad=8,
            fontsize=8,
        )
        print(
            f"{frequency:g} Hz: kR={k_radius:.2f}, "
            f"0 deg={pattern_db[0]:.2f} dB, "
            f"180 deg={pattern_db[np.argmin(np.abs(scan_deg - 180))]:.2f} dB"
        )

    for ax in axes[n_freq:]:
        ax.set_visible(False)

    fig.suptitle(
        f"{n_mics}-element UCA theoretical DAS beampattern "
        f"(far-field plane wave, look {look_direction_deg:g} deg, diameter {diameter:g} m)",
        fontsize=9,
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.04, wspace=0.32, hspace=0.42)

    output_path = os.path.join(output_dir, output_name)
    fig.savefig(output_path, dpi=save_dpi)
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
