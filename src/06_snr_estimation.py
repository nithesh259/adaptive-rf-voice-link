
"""
Experiment 06: Independent SNR Estimation

Aim:
Estimate the channel SNR directly from the received AM signal
without using the actual SNR label or saved noise samples.

Method:
1. Calculate the received signal's frequency spectrum.
2. Identify the AM signal band around the carrier.
3. Estimate the noise spectral level from out-of-band regions.
4. Estimate total noise power across the sampled bandwidth.
5. Estimate signal power by removing in-band noise.
6. Compare estimated SNR with actual SNR for validation.

Assumption:
The channel noise is approximately white across the sampled bandwidth.

Important:
Saved noise arrays are used only for validation, never as
inputs to the SNR estimation function.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

INPUT_FILE = RESULTS_DIR / "experiment_03_awgn_data.npz"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. LOAD EXPERIMENT 03 DATA
# ==================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Experiment 03 data not found: {INPUT_FILE}"
    )

data = np.load(INPUT_FILE)

sample_rate = float(data["sample_rate"])
carrier_frequency = float(data["carrier_frequency"])

transmitted_signal = data["transmitted_signal"]

received_signals = {
    20: data["received_20db"],
    10: data["received_10db"],
    0: data["received_0db"],
}

# Used only after estimation for validation.
validation_noise = {
    20: data["noise_20db"],
    10: data["noise_10db"],
    0: data["noise_0db"],
}

snr_values = data["snr_values"]

if sample_rate <= 0:
    raise ValueError("Invalid sampling frequency.")

if len(transmitted_signal) != len(received_signals[20]):
    raise ValueError("Signal lengths do not match.")

if not np.all(np.isin(snr_values, [20, 10, 0])):
    raise ValueError("Unexpected SNR values.")


# ==================================================
# 3. FREQUENCY BAND CONFIGURATION
# ==================================================

# The AM signal contains a carrier at 50 kHz and
# sidebands around the carrier.

SIGNAL_BANDWIDTH = 2000

signal_band_low = (
    carrier_frequency - SIGNAL_BANDWIDTH
)

signal_band_high = (
    carrier_frequency + SIGNAL_BANDWIDTH
)

# Noise estimation bands outside the AM signal band.

noise_band_1 = (40000, 45000)
noise_band_2 = (55000, 60000)


# ==================================================
# 4. INDEPENDENT SNR ESTIMATION FUNCTION
# ==================================================

def estimate_snr(received_signal, fs, fc):

    """
    Estimate SNR using only the received signal.

    Parameters:
        received_signal : Received noisy AM signal
        fs              : Sampling frequency
        fc              : Carrier frequency

    Returns:
        Estimated SNR and intermediate spectrum data.
    """

    number_of_samples = len(received_signal)

    # ----------------------------------------------
    # A. Calculate FFT
    # ----------------------------------------------

    fft_values = np.fft.rfft(received_signal)

    frequencies = np.fft.rfftfreq(
        number_of_samples,
        d=1.0 / fs
    )

    # ----------------------------------------------
    # B. Calculate one-sided power spectrum
    # ----------------------------------------------

    power = (
        np.abs(fft_values) ** 2
        / number_of_samples ** 2
    )

    if number_of_samples % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    # ----------------------------------------------
    # C. Identify AM signal band
    # ----------------------------------------------

    signal_mask = (
        (frequencies >= fc - SIGNAL_BANDWIDTH)
        &
        (frequencies <= fc + SIGNAL_BANDWIDTH)
    )

    # ----------------------------------------------
    # D. Identify noise estimation bands
    # ----------------------------------------------

    noise_mask_1 = (
        (frequencies >= noise_band_1[0])
        &
        (frequencies <= noise_band_1[1])
    )

    noise_mask_2 = (
        (frequencies >= noise_band_2[0])
        &
        (frequencies <= noise_band_2[1])
    )

    noise_mask = noise_mask_1 | noise_mask_2

    if not np.any(signal_mask):
        raise ValueError("AM signal band contains no FFT bins.")

    if not np.any(noise_mask):
        raise ValueError("Noise estimation bands contain no FFT bins.")

    # ----------------------------------------------
    # E. Estimate noise spectral level
    # ----------------------------------------------

    estimated_noise_per_bin = np.mean(
        power[noise_mask]
    )

    # ----------------------------------------------
    # F. Estimate noise power inside AM signal band
    # ----------------------------------------------

    signal_band_bin_count = np.count_nonzero(
        signal_mask
    )

    estimated_noise_inband = (
        estimated_noise_per_bin
        * signal_band_bin_count
    )

    # ----------------------------------------------
    # G. Estimate total noise power
    # ----------------------------------------------

    # Positive-frequency interior bins represent
    # the complete one-sided noise power after
    # the FFT power scaling above.

    total_noise_bins = np.count_nonzero(
        (frequencies > 0)
        &
        (frequencies < fs / 2)
    )

    estimated_noise_power = (
        estimated_noise_per_bin
        * total_noise_bins
    )

    # ----------------------------------------------
    # H. Estimate signal power
    # ----------------------------------------------

    total_inband_power = np.sum(
        power[signal_mask]
    )

    estimated_signal_power = max(
        total_inband_power - estimated_noise_inband,
        np.finfo(float).tiny
    )

    estimated_noise_power = max(
        estimated_noise_power,
        np.finfo(float).tiny
    )

    # ----------------------------------------------
    # I. Calculate SNR
    # ----------------------------------------------

    estimated_snr_db = 10 * np.log10(
        estimated_signal_power
        / estimated_noise_power
    )

    return {
        "estimated_snr_db": estimated_snr_db,
        "estimated_signal_power": estimated_signal_power,
        "estimated_noise_power": estimated_noise_power,
        "frequencies": frequencies,
        "power_spectrum": power,
        "signal_mask": signal_mask,
        "noise_mask": noise_mask,
    }


# ==================================================
# 5. RUN SNR ESTIMATION
# ==================================================

results = []

print("\nEXPERIMENT 06: INDEPENDENT SNR ESTIMATION")
print("=" * 65)

for target_snr in [20, 10, 0]:

    received = received_signals[target_snr]

    # Estimation receives only the noisy signal.
    estimate = estimate_snr(
        received_signal=received,
        fs=sample_rate,
        fc=carrier_frequency
    )

    estimated_snr = estimate["estimated_snr_db"]

    # ----------------------------------------------
    # Actual SNR calculation for validation only
    # ----------------------------------------------

    actual_noise = validation_noise[target_snr]

    actual_signal_power = np.mean(
        transmitted_signal ** 2
    )

    actual_noise_power = np.mean(
        actual_noise ** 2
    )

    measured_actual_snr = 10 * np.log10(
        actual_signal_power / actual_noise_power
    )

    estimation_error = (
        estimated_snr - measured_actual_snr
    )

    results.append({
        "target_snr_db": target_snr,
        "measured_actual_snr_db": measured_actual_snr,
        "estimated_snr_db": estimated_snr,
        "estimation_error_db": estimation_error,
        "estimated_signal_power": estimate["estimated_signal_power"],
        "estimated_noise_power": estimate["estimated_noise_power"],
        "actual_noise_power": actual_noise_power,
    })

    print(f"\nTarget SNR: {target_snr} dB")

    print(
        f"Measured actual SNR: "
        f"{measured_actual_snr:.4f} dB"
    )

    print(
        f"Estimated SNR:       "
        f"{estimated_snr:.4f} dB"
    )

    print(
        f"Estimation error:    "
        f"{estimation_error:.4f} dB"
    )


# ==================================================
# 6. SAVE RESULTS TO CSV
# ==================================================

csv_file = (
    RESULTS_DIR / "experiment_06_snr_estimation.csv"
)

column_names = list(results[0].keys())

with open(csv_file, "w", encoding="utf-8") as file:

    file.write(",".join(column_names) + "\n")

    for row in results:

        file.write(
            ",".join(
                f"{row[column]:.8f}"
                for column in column_names
            )
            + "\n"
        )


# ==================================================
# 7. PLOT FREQUENCY SPECTRUM
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 11)
)

for ax, target_snr in zip(
    axes,
    [20, 10, 0]
):

    estimate = estimate_snr(
        received_signal=received_signals[target_snr],
        fs=sample_rate,
        fc=carrier_frequency
    )

    frequencies = estimate["frequencies"]
    power = estimate["power_spectrum"]

    plot_mask = (
        (frequencies >= 40000)
        &
        (frequencies <= 60000)
    )

    spectrum_db = 10 * np.log10(
        np.maximum(
            power,
            np.finfo(float).tiny
        )
    )

    ax.plot(
        frequencies[plot_mask] / 1000,
        spectrum_db[plot_mask],
        linewidth=0.6
    )

    ax.axvspan(
        signal_band_low / 1000,
        signal_band_high / 1000,
        alpha=0.15,
        label="AM signal band"
    )

    ax.axvspan(
        noise_band_1[0] / 1000,
        noise_band_1[1] / 1000,
        alpha=0.10,
        label="Noise estimation band"
    )

    ax.axvspan(
        noise_band_2[0] / 1000,
        noise_band_2[1] / 1000,
        alpha=0.10
    )

    ax.set_title(
        f"Received Signal Spectrum - {target_snr} dB"
    )

    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Power per FFT bin (dB)")

    ax.grid(True)
    ax.legend()


plt.tight_layout()

spectrum_file = (
    FIGURES_DIR / "experiment_06_snr_estimation.png"
)

plt.savefig(
    spectrum_file,
    dpi=300
)

plt.close()


# ==================================================
# 8. ACTUAL VS ESTIMATED SNR GRAPH
# ==================================================

target_values = [
    row["target_snr_db"]
    for row in results
]

actual_values = [
    row["measured_actual_snr_db"]
    for row in results
]

estimated_values = [
    row["estimated_snr_db"]
    for row in results
]

plt.figure(figsize=(9, 5))

plt.plot(
    target_values,
    actual_values,
    "o-",
    label="Measured actual SNR"
)

plt.plot(
    target_values,
    estimated_values,
    "s--",
    label="Estimated SNR"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("SNR (dB)")

plt.title(
    "Experiment 06: Actual vs Estimated SNR"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

comparison_file = (
    FIGURES_DIR / "experiment_06_snr_comparison.png"
)

plt.savefig(
    comparison_file,
    dpi=300
)

plt.close()


# ==================================================
# 9. FINAL STATUS
# ==================================================

print("\n" + "=" * 65)
print("EXPERIMENT 06 COMPLETED")
print("=" * 65)

print(f"CSV results: {csv_file}")
print(f"Spectrum plot: {spectrum_file}")
print(f"SNR comparison plot: {comparison_file}")
