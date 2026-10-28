
"""
Experiment 01: Audio signal generation and frequency analysis.

This is a synthetic test signal, not recorded human speech.
It establishes the signal-analysis baseline for the RF project.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq

# Project directories
ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Signal configuration
sample_rate = 16000
duration = 2.0
time = np.arange(int(sample_rate * duration)) / sample_rate

# Synthetic test signal: three audio-frequency components
signal = (
    0.60 * np.sin(2 * np.pi * 300 * time)
    + 0.30 * np.sin(2 * np.pi * 700 * time)
    + 0.15 * np.sin(2 * np.pi * 1200 * time)
)

# Calculate the frequency spectrum
spectrum = np.abs(rfft(signal))
frequencies = rfftfreq(len(signal), d=1 / sample_rate)

# Find the strongest frequency components
peak_indices = np.argsort(spectrum[1:])[-3:] + 1
peak_indices = peak_indices[np.argsort(spectrum[peak_indices])[::-1]]

print("EXPERIMENT 01: SIGNAL ANALYSIS")
print(f"Sample rate: {sample_rate} Hz")
print(f"Duration: {duration:.1f} seconds")
print(f"Number of samples: {len(signal)}")
print("Strongest frequency components:")

for index in peak_indices:
    print(f"  {frequencies[index]:.1f} Hz")

# Plot the waveform and frequency spectrum
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(time[:800], signal[:800])
axes[0].set_title("Synthetic Audio Signal - Time Domain")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

axes[1].plot(frequencies, spectrum)
axes[1].set_title("Frequency Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude")
axes[1].set_xlim(0, 2000)
axes[1].grid(True)

fig.tight_layout()

output_path = FIGURES_DIR / "experiment_01_signal_analysis.png"
fig.savefig(output_path, dpi=150)

# Save the generated signal for later experiments
np.savetxt(
    RESULTS_DIR / "experiment_01_signal.csv",
    np.column_stack((time, signal)),
    delimiter=",",
    header="time_seconds,amplitude",
    comments="",
)

print(f"\nPlot saved to: {output_path}")
print("Signal data saved to results/experiment_01_signal.csv")

plt.show()
