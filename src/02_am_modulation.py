
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample_poly


# --------------------------------------------------
# Experiment 02: Amplitude Modulation
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load Experiment 01 message signal
# --------------------------------------------------

input_file = RESULTS_DIR / "experiment_01_signal.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Experiment 01 CSV file not found. "
        "Run Experiment 01 first."
    )

data = np.loadtxt(input_file, delimiter=",", skiprows=1)

time_original = data[:, 0]
message_original = data[:, 1]

original_sample_rate = round(
    1 / (time_original[1] - time_original[0])
)

print("Experiment 02: AM Modulation")
print("--------------------------------")

print(f"Original sample rate: {original_sample_rate} Hz")


# --------------------------------------------------
# 2. Increase sampling rate for carrier simulation
# --------------------------------------------------

upsampling_factor = 25

message = resample_poly(
    message_original,
    upsampling_factor,
    1
)

sample_rate = original_sample_rate * upsampling_factor

time = np.arange(len(message)) / sample_rate

print(f"Simulation sample rate: {sample_rate} Hz")


# --------------------------------------------------
# 3. Normalize message signal
# --------------------------------------------------

message_normalized = message / np.max(np.abs(message))


# --------------------------------------------------
# 4. Generate carrier signal
# --------------------------------------------------

carrier_frequency = 50000
carrier_amplitude = 1.0

carrier = carrier_amplitude * np.cos(
    2 * np.pi * carrier_frequency * time
)


# --------------------------------------------------
# 5. Perform Amplitude Modulation
# --------------------------------------------------

modulation_index = 0.7

modulated_signal = (
    carrier_amplitude
    * (1 + modulation_index * message_normalized)
    * np.cos(2 * np.pi * carrier_frequency * time)
)


# --------------------------------------------------
# 6. Frequency spectrum analysis
# --------------------------------------------------

fft_values = np.abs(rfft(modulated_signal))

frequencies = rfftfreq(
    len(modulated_signal),
    1 / sample_rate
)

fft_values = fft_values / len(modulated_signal)


# --------------------------------------------------
# 7. Plot results
# --------------------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Original message
axes[0].plot(time_original, message_original)

axes[0].set_title("Original Message Signal")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)


# AM waveform
display_samples = int(sample_rate * 0.008)

axes[1].plot(
    time[:display_samples],
    modulated_signal[:display_samples]
)

axes[1].set_title("Amplitude Modulated Signal")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True)


# Frequency spectrum
axes[2].plot(frequencies, fft_values)

axes[2].set_xlim(45000, 55000)

axes[2].set_title("AM Frequency Spectrum")
axes[2].set_xlabel("Frequency (Hz)")
axes[2].set_ylabel("Magnitude")
axes[2].grid(True)


plt.tight_layout()

figure_path = FIGURES_DIR / "experiment_02_am_modulation.png"

plt.savefig(figure_path, dpi=300)

plt.show()


# --------------------------------------------------
# 8. Save simulation data
# --------------------------------------------------

output_file = RESULTS_DIR / "experiment_02_am_data.npz"

np.savez(
    output_file,
    time=time,
    message=message_normalized,
    carrier=carrier,
    modulated_signal=modulated_signal,
    sample_rate=sample_rate,
    carrier_frequency=carrier_frequency,
    modulation_index=modulation_index
)


# --------------------------------------------------
# 9. Display experiment summary
# --------------------------------------------------

print("\nAM Modulation Parameters")
print("--------------------------------")
print(f"Carrier frequency: {carrier_frequency} Hz")
print(f"Carrier amplitude: {carrier_amplitude}")
print(f"Modulation index: {modulation_index}")
print(f"Nyquist frequency: {sample_rate / 2} Hz")

print("\nExpected sideband frequencies:")

message_frequencies = [300, 700, 1200]

for frequency in message_frequencies:
    print(f"{carrier_frequency - frequency} Hz")
    print(f"{carrier_frequency + frequency} Hz")

print("\nFiles saved:")
print(figure_path)
print(output_file)

print("\nExperiment 02 completed successfully.")
