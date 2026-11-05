
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# Experiment 03: AWGN Noise Channel Simulation
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load AM signal from Experiment 02
# --------------------------------------------------

input_file = RESULTS_DIR / "experiment_02_am_data.npz"

if not input_file.exists():
    raise FileNotFoundError(
        "Experiment 02 data not found. "
        "Run Experiment 02 first."
    )

data = np.load(input_file)

time = data["time"]
transmitted_signal = data["modulated_signal"]

sample_rate = int(data["sample_rate"])
carrier_frequency = float(data["carrier_frequency"])

print("Experiment 03: AWGN Channel Simulation")
print("---------------------------------------")

print(f"Sampling rate: {sample_rate} Hz")
print(f"Carrier frequency: {carrier_frequency} Hz")


# --------------------------------------------------
# 2. Calculate signal power
# --------------------------------------------------

signal_power = np.mean(transmitted_signal ** 2)

print(f"Transmitted signal power: {signal_power:.6f}")


# --------------------------------------------------
# 3. Generate AWGN for different SNR values
# --------------------------------------------------

snr_values = [20, 10, 0]

received_signals = {}

noise_signals = {}

for snr_db in snr_values:

    # Convert SNR from dB to linear scale
    snr_linear = 10 ** (snr_db / 10)

    # Calculate required noise power
    noise_power = signal_power / snr_linear

    # Generate zero-mean Gaussian noise
    noise = np.random.normal(
        loc=0,
        scale=np.sqrt(noise_power),
        size=len(transmitted_signal)
    )

    # Add noise to transmitted signal
    received_signal = transmitted_signal + noise

    received_signals[snr_db] = received_signal
    noise_signals[snr_db] = noise

    print(
        f"SNR: {snr_db:2d} dB | "
        f"Noise power: {noise_power:.6f}"
    )


# --------------------------------------------------
# 4. Plot transmitted and received signals
# --------------------------------------------------

display_samples = int(sample_rate * 0.002)

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 12)
)

axes[0].plot(
    time[:display_samples],
    transmitted_signal[:display_samples]
)

axes[0].set_title("Original Transmitted AM Signal")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)


for index, snr_db in enumerate(snr_values, start=1):

    axes[index].plot(
        time[:display_samples],
        received_signals[snr_db][:display_samples]
    )

    axes[index].set_title(
        f"Received Signal with AWGN - SNR {snr_db} dB"
    )

    axes[index].set_ylabel("Amplitude")
    axes[index].grid(True)


axes[-1].set_xlabel("Time (seconds)")

plt.tight_layout()

figure_path = (
    FIGURES_DIR / "experiment_03_awgn_channel.png"
)

plt.savefig(figure_path, dpi=300)

plt.show()


# --------------------------------------------------
# 5. Save received signals and noise data
# --------------------------------------------------

output_file = RESULTS_DIR / "experiment_03_awgn_data.npz"

np.savez(
    output_file,
    time=time,
    transmitted_signal=transmitted_signal,
    received_20db=received_signals[20],
    received_10db=received_signals[10],
    received_0db=received_signals[0],
    noise_20db=noise_signals[20],
    noise_10db=noise_signals[10],
    noise_0db=noise_signals[0],
    sample_rate=sample_rate,
    carrier_frequency=carrier_frequency,
    snr_values=snr_values
)


# --------------------------------------------------
# 6. Calculate actual measured SNR
# --------------------------------------------------

print("\nMeasured SNR Results")
print("---------------------------------------")

for snr_db in snr_values:

    noise = noise_signals[snr_db]

    measured_noise_power = np.mean(noise ** 2)

    measured_snr = 10 * np.log10(
        signal_power / measured_noise_power
    )

    print(
        f"Target SNR: {snr_db:2d} dB | "
        f"Measured SNR: {measured_snr:.2f} dB"
    )


# --------------------------------------------------
# 7. Display output
# --------------------------------------------------

print("\nFiles saved:")
print(figure_path)
print(output_file)

print("\nExperiment 03 completed successfully.")
