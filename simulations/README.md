# Simulation Environment

## Project

Adaptive RF Voice Link - Simulation-Based AM Voice Communication System.

## Purpose

This directory documents the simulation environment and workflow used to evaluate the adaptive AM voice communication system.

## Simulation Platform

- Programming language: Python
- Signal processing: NumPy and SciPy
- Visualization: Matplotlib
- Input: Voice audio WAV file
- Sampling frequency: 16 kHz for the real-audio input

## Simulation Workflow

1. Load or generate the message signal.
2. Analyze the message in the time and frequency domains.
3. Generate an amplitude-modulated carrier.
4. Simulate channel noise using Additive White Gaussian Noise (AWGN).
5. Demodulate the received AM signal.
6. Apply receiver low-pass filtering.
7. Estimate simulated channel SNR using the known transmitted reference.
8. Select receiver filter settings based on estimated SNR.
9. Evaluate fixed, global-adaptive and segment-adaptive receiver configurations.
10. Compare recovered signals using correlation and RMSE.

## Channel Conditions

The simulations investigate:

- Different fixed SNR values.
- Intermediate SNR values.
- Gradually changing SNR.
- Abruptly changing SNR.
- Different SNR transition speeds.
- Random segment-wise SNR conditions.

## Receiver Configurations

- Fixed receiver: uses a fixed filter configuration.
- Global-adaptive receiver: selects filtering based on an overall channel estimate.
- Segment-adaptive receiver: selects filtering separately for signal segments.
- Oracle receiver: uses known simulated channel conditions as a reference benchmark.

## Evaluation Metrics

- Actual and estimated SNR.
- Correlation between reference and recovered signals.
- Root Mean Square Error (RMSE).
- Adaptive and reference filter-selection agreement.

## Implementation Structure

- `src/`: Python experiment scripts.
- `data/`: Input audio data.
- `results/`: Generated numerical results and audio outputs.
- `figures/`: Generated plots.
- `experiments/`: Experiment descriptions and log.

## Important Limitations

- This is a software-based simulation, not a demonstrated physical RF communication link.
- The SNR estimation method uses the known transmitted reference signal.
- The oracle receiver uses known simulated channel conditions.
- Simulated results do not establish real-world RF hardware performance.
- Physical transmitter, receiver, antenna and over-the-air testing remain outside the current implementation.

## Experiment Count

The project contains 22 completed simulation experiments, documented in `experiments/experiment_log.md`.
