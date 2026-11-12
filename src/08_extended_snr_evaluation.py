
"""
Experiment 08: Extended SNR Evaluation

Objective:
Evaluate conventional, oracle-assisted, and practical adaptive
AM receivers across an extended range of channel SNR values.

Outputs:
    results/experiment_08_metrics.csv
    results/experiment_08_extended_data.npz

    figures/experiment_08_correlation.png
    figures/experiment_08_rmse.png
    figures/experiment_08_snr_estimation.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, hilbert


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Load Experiment 02 data
# --------------------------------------------------

print("Experiment 08: Extended SNR Evaluation")
print("----------------------------------------")

am_data = np.load(
    RESULTS_DIR / "experiment_02_am_data.npz"
)

time = am_data["time"]

message = am_data["message"]

sample_rate = int(am_data["sample_rate"])

carrier_frequency = float(
    am_data["carrier_frequency"]
)

modulation_index = float(
    am_data["modulation_index"]
)

# Normalize the original message
reference = message / np.max(
    np.abs(message)
)

# Reconstruct the AM transmitted signal
transmitted_signal = (
    1 + modulation_index * reference
) * np.cos(
    2 * np.pi * carrier_frequency * time
)

print(f"Sample rate: {sample_rate} Hz")
print(f"Carrier frequency: {carrier_frequency} Hz")
print(f"Modulation index: {modulation_index}")


# --------------------------------------------------
# 3. SNR estimation
# --------------------------------------------------

def estimate_snr(received_signal, fs, carrier_frequency):

    n = len(received_signal)

    spectrum = np.abs(
        np.fft.rfft(received_signal)
    ) ** 2

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / fs
    )

    # AM signal occupies the carrier region
    signal_band = (
        (frequencies >= carrier_frequency - 2000)
        & (frequencies <= carrier_frequency + 2000)
    )

    # Estimate noise using regions outside the AM signal band
    noise_band = (
        (
            (frequencies >= 40000)
            & (frequencies <= 45000)
        )
        |
        (
            (frequencies >= 55000)
            & (frequencies <= 60000)
        )
    )

    if not np.any(signal_band) or not np.any(noise_band):
        raise ValueError(
            "SNR estimation bands contain no FFT bins."
        )

    # Correct one-sided FFT weights for real signals
    weights = np.full(len(spectrum), 2.0)

    weights[0] = 1.0

    if n % 2 == 0:
        weights[-1] = 1.0

    # Average noise power per FFT bin
    noise_per_bin = np.mean(
        spectrum[noise_band]
    )

    # Total estimated signal-band power
    signal_power = np.sum(
        weights[signal_band]
        * spectrum[signal_band]
    )

    # Remove expected noise contribution in signal band
    signal_noise_bins = np.sum(
        weights[signal_band]
    )

    signal_power -= (
        noise_per_bin * signal_noise_bins
    )

    # Estimate total broadband noise power
    noise_power = (
        noise_per_bin * np.sum(weights)
    )

    signal_power = max(
        signal_power,
        1e-15
    )

    noise_power = max(
        noise_power,
        1e-15
    )

    estimated_snr = 10 * np.log10(
        signal_power / noise_power
    )

    return estimated_snr


# --------------------------------------------------
# 4. Adaptive cutoff selection
# --------------------------------------------------

def select_cutoff(snr_db):

    if snr_db < 5:
        return 1600

    elif snr_db < 15:
        return 1800

    else:
        return 2000


# --------------------------------------------------
# 5. AM demodulation and recovery
# --------------------------------------------------

def recover_message(received_signal, fs, cutoff):

    # Envelope detection
    envelope = np.abs(
        hilbert(received_signal)
    )

    # Remove DC component
    recovered = envelope - np.mean(
        envelope
    )

    # Butterworth low-pass filter
    normalized_cutoff = cutoff / (fs / 2)

    b, a = butter(
        5,
        normalized_cutoff,
        btype="low"
    )

    filtered = filtfilt(
        b,
        a,
        recovered
    )

    # Normalize recovered message
    peak = np.max(
        np.abs(filtered)
    )

    if peak > 0:
        filtered = filtered / peak

    return filtered


# --------------------------------------------------
# 6. Performance metrics
# --------------------------------------------------

def calculate_metrics(reference_signal, recovered_signal):

    correlation = np.corrcoef(
        reference_signal,
        recovered_signal
    )[0, 1]

    rmse = np.sqrt(
        np.mean(
            (reference_signal - recovered_signal) ** 2
        )
    )

    return correlation, rmse


# --------------------------------------------------
# 7. Extended SNR test points
# --------------------------------------------------

snr_values = [
    -10, -5, 0, 5, 10,
    15, 20, 25, 30
]

rng = np.random.default_rng(42)

metrics = []

saved_data = {
    "target_snr_db": [],
    "actual_snr_db": [],
    "estimated_snr_db": [],
    "conventional_correlation": [],
    "oracle_correlation": [],
    "adaptive_correlation": [],
    "conventional_rmse": [],
    "oracle_rmse": [],
    "adaptive_rmse": [],
    "oracle_cutoff_hz": [],
    "adaptive_cutoff_hz": []
}

print("\nRunning SNR evaluation...")
print("----------------------------------------")


# --------------------------------------------------
# 8. Run receiver comparison
# --------------------------------------------------

for target_snr in snr_values:

    # Calculate transmitted signal power
    signal_power = np.mean(
        transmitted_signal ** 2
    )

    # Calculate required noise power
    noise_power = signal_power / (
        10 ** (target_snr / 10)
    )

    # Generate AWGN
    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(transmitted_signal)
    )

    # Received signal
    received_signal = (
        transmitted_signal + noise
    )

    # Actual SNR: simulation validation only
    actual_snr = 10 * np.log10(
        np.mean(transmitted_signal ** 2)
        / np.mean(noise ** 2)
    )

    # Estimate SNR from received waveform
    estimated_snr = estimate_snr(
        received_signal,
        sample_rate,
        carrier_frequency
    )

    # --------------------------------------------------
    # Conventional receiver
    # --------------------------------------------------

    conventional_output = recover_message(
        received_signal,
        sample_rate,
        2000
    )

    conventional_corr, conventional_rmse = (
        calculate_metrics(
            reference,
            conventional_output
        )
    )

    # --------------------------------------------------
    # Oracle-assisted receiver
    # --------------------------------------------------

    oracle_cutoff = select_cutoff(
        target_snr
    )

    oracle_output = recover_message(
        received_signal,
        sample_rate,
        oracle_cutoff
    )

    oracle_corr, oracle_rmse = (
        calculate_metrics(
            reference,
            oracle_output
        )
    )

    # --------------------------------------------------
    # Practical adaptive receiver
    # --------------------------------------------------

    adaptive_cutoff = select_cutoff(
        estimated_snr
    )

    adaptive_output = recover_message(
        received_signal,
        sample_rate,
        adaptive_cutoff
    )

    adaptive_corr, adaptive_rmse = (
        calculate_metrics(
            reference,
            adaptive_output
        )
    )

    # --------------------------------------------------
    # Store results
    # --------------------------------------------------

    row = {
        "target_snr_db": target_snr,
        "actual_snr_db": actual_snr,
        "estimated_snr_db": estimated_snr,

        "conventional_correlation": conventional_corr,
        "oracle_correlation": oracle_corr,
        "adaptive_correlation": adaptive_corr,

        "conventional_rmse": conventional_rmse,
        "oracle_rmse": oracle_rmse,
        "adaptive_rmse": adaptive_rmse,

        "oracle_cutoff_hz": oracle_cutoff,
        "adaptive_cutoff_hz": adaptive_cutoff
    }

    metrics.append(row)

    for key in saved_data:
        saved_data[key].append(row[key])

    print(
        f"Target: {target_snr:6.1f} dB | "
        f"Actual: {actual_snr:7.3f} dB | "
        f"Estimated: {estimated_snr:7.3f} dB | "
        f"Adaptive correlation: {adaptive_corr:.5f} | "
        f"Adaptive RMSE: {adaptive_rmse:.5f}"
    )


# --------------------------------------------------
# 9. Save metrics CSV
# --------------------------------------------------

df = pd.DataFrame(metrics)

csv_path = (
    RESULTS_DIR / "experiment_08_metrics.csv"
)

df.to_csv(
    csv_path,
    index=False,
    float_format="%.8f"
)

print("\nCSV saved:", csv_path)


# --------------------------------------------------
# 10. Save numerical experiment data
# --------------------------------------------------

npz_path = (
    RESULTS_DIR / "experiment_08_extended_data.npz"
)

np.savez_compressed(
    npz_path,
    **{
        key: np.asarray(value)
        for key, value in saved_data.items()
    }
)

print("NPZ saved:", npz_path)


# --------------------------------------------------
# 11. Plot correlation comparison
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    df["target_snr_db"],
    df["conventional_correlation"],
    marker="o",
    label="Conventional Receiver"
)

plt.plot(
    df["target_snr_db"],
    df["oracle_correlation"],
    marker="s",
    label="Oracle-Assisted Receiver"
)

plt.plot(
    df["target_snr_db"],
    df["adaptive_correlation"],
    marker="^",
    label="Adaptive Receiver"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("Correlation")

plt.title(
    "Experiment 08: Receiver Correlation Comparison"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

correlation_path = (
    FIGURES_DIR / "experiment_08_correlation.png"
)

plt.savefig(
    correlation_path,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. Plot RMSE comparison
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    df["target_snr_db"],
    df["conventional_rmse"],
    marker="o",
    label="Conventional Receiver"
)

plt.plot(
    df["target_snr_db"],
    df["oracle_rmse"],
    marker="s",
    label="Oracle-Assisted Receiver"
)

plt.plot(
    df["target_snr_db"],
    df["adaptive_rmse"],
    marker="^",
    label="Adaptive Receiver"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("RMSE")

plt.title(
    "Experiment 08: Receiver RMSE Comparison"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

rmse_path = (
    FIGURES_DIR / "experiment_08_rmse.png"
)

plt.savefig(
    rmse_path,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. Plot SNR estimation comparison
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    df["target_snr_db"],
    df["target_snr_db"],
    linestyle="--",
    label="Target SNR"
)

plt.plot(
    df["target_snr_db"],
    df["actual_snr_db"],
    marker="o",
    label="Actual SNR"
)

plt.plot(
    df["target_snr_db"],
    df["estimated_snr_db"],
    marker="s",
    label="Estimated SNR"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("SNR (dB)")

plt.title(
    "Experiment 08: SNR Estimation Performance"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

snr_path = (
    FIGURES_DIR / "experiment_08_snr_estimation.png"
)

plt.savefig(
    snr_path,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. Final summary
# --------------------------------------------------

print("\n----------------------------------------")
print("EXPERIMENT 08 COMPLETED")
print("----------------------------------------")

print("\nGenerated files:")

print("1.", csv_path)
print("2.", npz_path)
print("3.", correlation_path)
print("4.", rmse_path)
print("5.", snr_path)

print("\nSNR estimation results:")

print(
    df[
        [
            "target_snr_db",
            "actual_snr_db",
            "estimated_snr_db"
        ]
    ].to_string(index=False)
)

print("\nAll experiment outputs saved successfully.")
