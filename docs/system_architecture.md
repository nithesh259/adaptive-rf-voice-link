# System Architecture

## 1. System Overview

The project implements a simulation-based Adaptive AM Voice Communication System.

The system consists of four main stages:

1. Voice signal generation and preparation.
2. AM modulation and transmission simulation.
3. Noisy channel simulation.
4. Adaptive reception, demodulation and audio recovery.

## 2. System Block Diagram

```text
        Input Voice Signal
                |
                v
       Audio Pre-processing
                |
                v
         AM Modulator
                |
                v
       Modulated AM Signal
                |
                v
       AWGN Channel Model
                |
                v
       Received Noisy Signal
                |
                v
          SNR Estimation
                |
                v
       Adaptive Filter Selection
                |
                v
         AM Demodulation
                |
                v
        Audio Reconstruction
                |
                v
        Recovered Voice Signal
                |
                v
       Performance Evaluation
       (Correlation and RMSE)
```

## 3. Transmitter Section

### 3.1 Voice Input

The input voice signal is loaded from an audio file and prepared for processing.

### 3.2 AM Modulation

Amplitude Modulation is used to represent the voice signal on a carrier signal.

The modulated signal is generated using the message signal, carrier frequency and modulation index.

## 4. Channel Section

### 4.1 AWGN Channel

The simulated communication channel introduces Additive White Gaussian Noise (AWGN) into the modulated signal.

Different SNR conditions are evaluated to study their effect on received signal quality.

### 4.2 Time-Varying Channel Conditions

The project also investigates changing channel conditions, including:

- Gradual SNR variation.
- Abrupt SNR variation.
- Different transition speeds.
- Random SNR variation.

## 5. Receiver Section

### 5.1 SNR Estimation

The simulated receiver estimates the channel SNR using the transmitted reference signal and received signal.

This is a reference-assisted simulation method, not a blind practical RF receiver estimator.

### 5.2 Adaptive Filter Selection

The estimated SNR is used to select a low-pass filter cut-off frequency.

The implemented experiments compare filter choices, including 1500 Hz and 4000 Hz, according to the configured SNR decision threshold.

### 5.3 AM Demodulation and Audio Recovery

The received AM signal is demodulated and filtered to recover the original voice information.

For time-varying conditions, the segment-adaptive receiver processes separate signal segments using their corresponding filter selections.

## 6. Receiver Configurations

The project evaluates four receiver approaches:

### Fixed Receiver

Uses a fixed filter configuration regardless of channel SNR.

### Global Adaptive Receiver

Uses an overall SNR estimate to select one filter configuration for the complete signal.

### Segment Adaptive Receiver

Estimates SNR for individual segments and selects filtering conditions for each segment.

### Segment Oracle Receiver

Uses the known simulated channel conditions as a reference for selecting segment filters. It acts as a simulation benchmark and is not a practical receiver implementation.

## 7. Performance Evaluation

The recovered signal is compared with the original voice signal using:

- Correlation coefficient.
- Root Mean Square Error (RMSE).
- SNR estimation error.
- Filter-selection agreement.

These measurements are used to compare receiver configurations under different simulated channel conditions.

## 8. Implementation Scope

The current architecture is implemented in software using Python.

It represents a simulated communication chain. Physical RF transmission, antennas, RF front-end circuitry and hardware receiver testing are outside the current implementation.
