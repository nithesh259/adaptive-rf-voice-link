
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scipy.signal import butter, sosfiltfilt, hilbert


# --------------------------------------------------
# Experiment 04: AM Receiver and Demodulation
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load Experiment 03 data
# --------------------------------------------------

input_file = RESULTS_DIR / "experiment_03_awgn_data.npz"

if not input_file.exists():
    raise FileNotFoundError(
        "Experiment 03 data not found. "
        "Run Experiment 03 first."
    )

data = np.load(input_file)

time = data["time"]
transmitted_signal = data["transmitted_signal"]

received_20db = data["received_20db"]
received_10db = data["received_10db"]
received_0db = data["received_0db"]

sample_rate = int(data["sample_rate"])
carrier_frequency = float(data["carrier_frequency"])

# Original message from Experiment 02
am_data = np.load(RESULTS_DIR / "experiment_02_am_data.npz")

original_message = am_data["message"]

print("Experiment 04: AM Receiver and Demodulation")
print("--------------------------------------------")


# --------------------------------------------------
# 2. Design low-pass Butterworth filter
# --------------------------------------------------

cutoff_frequency = 2000

sos = butter(
    5,
    cutoff_frequency,
    btype="lowpass",
    fs=sample_rate,
    output="sos"
)


# --------------------------------------------------
# 3. AM demodulation function
# --------------------------------------------------

def demodulate_am(received_signal):

    # Extract signal envelope using Hilbert transform
    analytic_signal = hilbert(received_signal)

    envelope = np.abs(analytic_signal)

    # Remove DC component
    envelope_without_dc = envelope - np.mean(envelope)

    # Low-pass filtering
    recovered_signal = sosfiltfilt(
        sos,
        envelope_without_dc
    )

    # Normalize recovered message
    recovered_signal = (
        recovered_signal / np.max(np.abs(recovered_signal))
    )

    return envelope, recovered_signal


# --------------------------------------------------
# 4. Demodulate signals at different SNR levels
# --------------------------------------------------

envelope_20, recovered_20 = demodulate_am(received_20db)

envelope_10, recovered_10 = demodulate_am(received_10db)

envelope_0, recovered_0 = demodulate_am(received_0db)


# --------------------------------------------------
# 5. Calculate correlation with original message
# --------------------------------------------------

def calculate_correlation(original, recovered):

    return np.corrcoef(
        original,
        recovered
    )[0, 1]


# --------------------------------------------------
# 6. Plot original and recovered messages
# --------------------------------------------------

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 12)
)

axes[0].plot(
    time,
    original_message,
    label="Original message"
)

axes[0].set_title("Original Message Signal")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)


axes[1].plot(
    time,
    recovered_20,
    label="Recovered message"
)

axes[1].set_title("Recovered Message - 20 dB SNR")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True)


axes[2].plot(
    time,
    recovered_10
)

axes[2].set_title("Recovered Message - 10 dB SNR")
axes[2].set_ylabel("Amplitude")
axes[2].grid(True)


axes[3].plot(
    time,
    recovered_0
)

axes[3].set_title("Recovered Message - 0 dB SNR")
axes[3].set_ylabel("Amplitude")
axes[3].set_xlabel("Time (seconds)")
axes[3].grid(True)


plt.tight_layout()

figure_path = FIGURES_DIR / "experiment_04_am_receiver.png"

plt.savefig(figure_path, dpi=300)

plt.show()


# --------------------------------------------------
# 7. Calculate recovery correlation
# --------------------------------------------------

print("\nMessage Recovery Results")
print("--------------------------------------------")

for snr, recovered in [
    (20, recovered_20),
    (10, recovered_10),
    (0, recovered_0)
]:

    correlation = calculate_correlation(
        original_message,
        recovered
    )

    print(
        f"SNR: {snr:2d} dB | "
        f"Correlation: {correlation:.4f}"
    )


# --------------------------------------------------
# 8. Save receiver output
# --------------------------------------------------

output_file = RESULTS_DIR / "experiment_04_receiver_data.npz"

np.savez(
    output_file,
    time=time,
    original_message=original_message,
    recovered_20db=recovered_20,
    recovered_10db=recovered_10,
    recovered_0db=recovered_0,
    envelope_20db=envelope_20,
    envelope_10db=envelope_10,
    envelope_0db=envelope_0,
    sample_rate=sample_rate,
    cutoff_frequency=cutoff_frequency
)


# --------------------------------------------------
# 9. Completion message
# --------------------------------------------------

print("\nFiles saved:")
print(figure_path)
print(output_file)

print("\nExperiment 04 completed successfully.")
