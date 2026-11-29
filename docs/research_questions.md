# Research Questions and Objectives

## 1. Research Problem

Voice communication systems can experience changing channel noise conditions. Noise can reduce the quality of the received voice signal and make accurate signal recovery difficult.

This project investigates a simulation-based adaptive receiver for an Amplitude Modulation (AM) voice communication system. The receiver evaluates channel Signal-to-Noise Ratio (SNR) and selects filtering conditions to improve recovered audio.

## 2. Aim

To design and evaluate an adaptive AM voice receiver that changes its filtering strategy according to estimated channel noise conditions.

## 3. Objectives

1. Generate and analyse voice signals for a simulated communication system.
2. Implement Amplitude Modulation (AM).
3. Simulate channel noise using Additive White Gaussian Noise (AWGN).
4. Implement AM demodulation and audio recovery.
5. Estimate SNR under different simulated channel conditions.
6. Develop an adaptive receiver that selects filter cut-off frequencies based on SNR.
7. Compare fixed, global-adaptive, segment-adaptive and oracle receiver approaches.
8. Evaluate performance using correlation and Root Mean Square Error (RMSE).
9. Investigate receiver behaviour under gradual, abrupt and random SNR variations.
10. Study the effect of segment length on adaptive receiver performance.

## 4. Research Questions

### RQ1: How does channel noise affect recovered voice quality?

Evaluate different AWGN levels using correlation and RMSE.

### RQ2: Can SNR-based filter selection improve receiver performance?

Compare fixed-filter and adaptive-filter receiver approaches.

### RQ3: How does segment-wise adaptation perform under time-varying channel conditions?

Compare global and segment-wise adaptation when channel SNR changes over time.

### RQ4: How does the speed of SNR transitions affect recovered audio quality?

Evaluate slow, medium and fast channel SNR variations.

### RQ5: How does receiver segment length affect adaptive filtering performance?

Compare different segment configurations and evaluate their effect on SNR estimation, filter selection and audio quality.

### RQ6: How does the adaptive receiver perform under random SNR variations?

Evaluate the receiver using randomly varying simulated channel SNR levels.

## 5. Scope

This project focuses on simulation and numerical evaluation of an adaptive AM voice communication system.

The scope includes:

- Voice signal processing.
- AM modulation and demodulation.
- AWGN channel simulation.
- SNR estimation in the simulated environment.
- Adaptive low-pass filter selection.
- Segment-wise receiver adaptation.
- Audio quality evaluation.
- Comparison of receiver configurations.

## 6. Limitations

- The current implementation is simulation-based.
- Physical RF transmitter and receiver hardware have not been implemented.
- The simulated channel does not represent every real-world RF propagation effect.
- The SNR estimation method uses knowledge of the transmitted reference signal in the simulation. It is not a blind practical receiver estimator.
- Simulation performance does not establish real-time hardware performance.

## 7. Expected Outcome

The project aims to demonstrate how adaptive filtering responds to changing simulated noise conditions and how segment-wise adaptation compares with fixed and global-adaptive receiver approaches.

Performance is evaluated using correlation, RMSE, SNR estimation accuracy and filter-selection agreement.
