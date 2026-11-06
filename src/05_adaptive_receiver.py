
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Load the noisy AM signals from Experiment 03.
channel_data = np.load(RESULTS_DIR / "experiment_03_awgn_data.npz")

# Load the original message and sampling information from Experiment 02.
am_data = np.load(RESULTS_DIR / "experiment_02_am_data.npz")

sample_rate = float(am_data["sample_rate"])
message = np.asarray(am_data["message"], dtype=float)

snr_cases = {
    20: "received_20db",
    10: "received_10db",
    0: "received_0db",
}

# Conventional receiver uses the same cutoff for every SNR.
FIXED_CUTOFF = 2000.0

# Experimental adaptive settings.
# These use known simulation SNR labels, not an estimated SNR.
ADAPTIVE_CUTOFFS = {
    20: 2000.0,
    10: 1800.0,
    0: 1600.0,
}


def recover_message(received_signal, cutoff_hz):
    """Recover an AM message using envelope detection and low-pass filtering."""

    analytic_signal = hilbert(received_signal)
    envelope = np.abs(analytic_signal)

    # Remove the DC component.
    envelope = envelope - np.mean(envelope)

    # Low-pass filter the recovered envelope.
    sos = butter(
        5,
        cutoff_hz,
        btype="lowpass",
        fs=sample_rate,
        output="sos",
    )

    recovered = sosfiltfilt(sos, envelope)

    # Normalize the recovered message.
    peak = np.max(np.abs(recovered))
    if peak > 0:
        recovered = recovered / peak

    return recovered


def calculate_metrics(reference, recovered):
    """Calculate correlation and root mean square error."""

    correlation = np.corrcoef(reference, recovered)[0, 1]
    rmse = np.sqrt(np.mean((reference - recovered) ** 2))

    return float(correlation), float(rmse)


# Normalize the original reference message.
message_peak = np.max(np.abs(message))
if message_peak == 0:
    raise ValueError("Original message contains only zero values.")

reference = message / message_peak

metrics = {}
recovered_signals = {}

for snr_db, data_key in snr_cases.items():

    if data_key not in channel_data:
        raise KeyError(
            f"Missing '{data_key}' in Experiment 03 output. "
            f"Available keys: {list(channel_data.files)}"
        )

    received = np.asarray(channel_data[data_key], dtype=float)

    if len(received) != len(reference):
        raise ValueError(
            f"Length mismatch at {snr_db} dB: "
            f"received={len(received)}, reference={len(reference)}"
        )

    # Conventional fixed-cutoff receiver.
    conventional = recover_message(received, FIXED_CUTOFF)

    # Adaptive-cutoff receiver.
    adaptive_cutoff = ADAPTIVE_CUTOFFS[snr_db]
    adaptive = recover_message(received, adaptive_cutoff)

    conventional_corr, conventional_rmse = calculate_metrics(
        reference, conventional
    )
    adaptive_corr, adaptive_rmse = calculate_metrics(
        reference, adaptive
    )

    metrics[snr_db] = {
        "conventional_correlation": conventional_corr,
        "adaptive_correlation": adaptive_corr,
        "conventional_rmse": conventional_rmse,
        "adaptive_rmse": adaptive_rmse,
        "adaptive_cutoff_hz": adaptive_cutoff,
    }

    recovered_signals[snr_db] = (conventional, adaptive)

    print(f"\nSNR: {snr_db} dB")
    print(f"Adaptive cutoff: {adaptive_cutoff:.0f} Hz")
    print(f"Conventional correlation: {conventional_corr:.6f}")
    print(f"Adaptive correlation:     {adaptive_corr:.6f}")
    print(f"Conventional RMSE:        {conventional_rmse:.6f}")
    print(f"Adaptive RMSE:            {adaptive_rmse:.6f}")


# Plot 1: Compare recovered waveforms at each SNR.
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

time = np.arange(len(reference)) / sample_rate

for axis, snr_db in zip(axes, [20, 10, 0]):
    conventional, adaptive = recovered_signals[snr_db]

    axis.plot(time, reference, label="Original message", linewidth=1)
    axis.plot(time, conventional, label="Conventional receiver", alpha=0.8)
    axis.plot(time, adaptive, label="Adaptive receiver", alpha=0.8)

    axis.set_title(f"Receiver comparison at {snr_db} dB SNR")
    axis.set_ylabel("Amplitude")
    axis.grid(True)
    axis.legend()

axes[-1].set_xlabel("Time (seconds)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "experiment_05_adaptive_receiver.png", dpi=300)
plt.close(fig)


# Plot 2: Compare correlation and RMSE.
snr_order = [20, 10, 0]

conventional_corr = [
    metrics[s]["conventional_correlation"] for s in snr_order
]
adaptive_corr = [
    metrics[s]["adaptive_correlation"] for s in snr_order
]

conventional_rmse = [
    metrics[s]["conventional_rmse"] for s in snr_order
]
adaptive_rmse = [
    metrics[s]["adaptive_rmse"] for s in snr_order
]

positions = np.arange(len(snr_order))
width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    positions - width / 2,
    conventional_corr,
    width,
    label="Conventional",
)
axes[0].bar(
    positions + width / 2,
    adaptive_corr,
    width,
    label="Adaptive",
)
axes[0].set_title("Correlation comparison")
axes[0].set_ylabel("Correlation")
axes[0].set_xticks(positions, [f"{s} dB" for s in snr_order])
axes[0].legend()
axes[0].grid(axis="y")

axes[1].bar(
    positions - width / 2,
    conventional_rmse,
    width,
    label="Conventional",
)
axes[1].bar(
    positions + width / 2,
    adaptive_rmse,
    width,
    label="Adaptive",
)
axes[1].set_title("RMSE comparison")
axes[1].set_ylabel("RMSE")
axes[1].set_xticks(positions, [f"{s} dB" for s in snr_order])
axes[1].legend()
axes[1].grid(axis="y")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "experiment_05_performance_metrics.png", dpi=300)
plt.close(fig)


# Save metrics as CSV.
csv_path = RESULTS_DIR / "experiment_05_metrics.csv"

header = (
    "snr_db,adaptive_cutoff_hz,"
    "conventional_correlation,adaptive_correlation,"
    "conventional_rmse,adaptive_rmse"
)

rows = []
for snr_db in snr_order:
    item = metrics[snr_db]
    rows.append(
        [
            snr_db,
            item["adaptive_cutoff_hz"],
            item["conventional_correlation"],
            item["adaptive_correlation"],
            item["conventional_rmse"],
            item["adaptive_rmse"],
        ]
    )

np.savetxt(
    csv_path,
    np.asarray(rows),
    delimiter=",",
    header=header,
    comments="",
    fmt=["%d", "%.0f", "%.8f", "%.8f", "%.8f", "%.8f"],
)

# Save numerical results.
np.savez(
    RESULTS_DIR / "experiment_05_adaptive_data.npz",
    reference=reference,
    **{
        f"conventional_{snr}db": recovered_signals[snr][0]
        for snr in snr_order
    },
    **{
        f"adaptive_{snr}db": recovered_signals[snr][1]
        for snr in snr_order
    },
)

print("\nExperiment 05 completed.")
print("Saved waveform comparison plot.")
print("Saved performance metrics plot.")
print("Saved metrics CSV and numerical data.")
print(
    "Note: Adaptive cutoff selection uses known simulation SNR labels, "
    "not an independent SNR estimator."
)
