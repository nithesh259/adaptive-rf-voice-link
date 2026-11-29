# Theoretical Background

## 1. Amplitude Modulation

Amplitude Modulation (AM) is a modulation technique in which the amplitude of a high-frequency carrier signal varies according to the message signal.

The AM signal is represented by:

\[
s(t)=A_c[1+\mu m(t)]\cos(2\pi f_c t)
\]

Where:

- \(s(t)\) is the modulated signal.
- \(A_c\) is the carrier amplitude.
- \(m(t)\) is the normalized message signal.
- \(\mu\) is the modulation index.
- \(f_c\) is the carrier frequency.
- \(t\) is time.

For conventional AM operation with a normalized message signal, the modulation index is generally kept between 0 and 1 to avoid overmodulation.

## 2. Additive White Gaussian Noise

A communication channel may introduce noise into the transmitted signal.

This project models channel noise using Additive White Gaussian Noise (AWGN).

The received signal is:

\[
r(t)=s(t)+n(t)
\]

Where:

- \(r(t)\) is the received signal.
- \(s(t)\) is the transmitted AM signal.
- \(n(t)\) is the added Gaussian noise.

Different noise levels are simulated to evaluate receiver performance under different channel conditions.

## 3. Signal-to-Noise Ratio

Signal-to-Noise Ratio (SNR) represents the relationship between signal power and noise power.

It is expressed in decibels as:

\[
SNR_{dB}=10\log_{10}\left(\frac{P_s}{P_n}\right)
\]

Where:

- \(P_s\) is signal power.
- \(P_n\) is noise power.

A higher SNR indicates that the signal power is greater relative to the noise power. A lower SNR indicates stronger noise relative to the signal.

## 4. AM Demodulation

Demodulation is the process of recovering the original message information from a modulated carrier.

For conventional AM signals, the envelope contains the message information. Envelope detection or other suitable demodulation methods can be used to recover it.

The recovered signal is further processed to reduce unwanted high-frequency components and improve the reconstructed audio.

## 5. Low-Pass Filtering

A low-pass filter allows frequency components below its cut-off frequency to pass while attenuating higher-frequency components.

The cut-off frequency affects both noise reduction and the amount of useful audio information retained.

The experiments compare filter configurations that include:

- 1500 Hz cut-off frequency.
- 4000 Hz cut-off frequency.

The suitable filter depends on the channel condition and the configured receiver decision logic.

## 6. Adaptive Filtering

Adaptive filtering changes the receiver's filtering configuration according to estimated channel conditions.

Instead of using the same filter for every received signal, the receiver selects a filtering configuration based on the estimated SNR.

The experiments use a configured SNR decision threshold to compare filter-selection strategies.

### 6.1 Fixed Receiver

The fixed receiver uses one filter configuration for the entire signal, independent of the estimated SNR.

### 6.2 Global Adaptive Receiver

The global adaptive receiver uses one overall SNR estimate to select a filter configuration for the complete received signal.

This approach does not respond separately to local changes in channel conditions.

### 6.3 Segment-Adaptive Receiver

The segment-adaptive receiver divides the received signal into smaller sections.

Each section is evaluated separately, and its filter configuration is selected according to its estimated channel condition.

This approach is intended to respond more effectively when the simulated channel SNR changes over time.

### 6.4 Oracle Receiver

The oracle receiver uses known simulated channel conditions as a reference for filter selection.

It provides a benchmark for evaluating the adaptive receiver. It is not a practical receiver because real receivers do not normally have direct access to the exact noise conditions.

## 7. Performance Metrics

The project evaluates recovered audio using quantitative measurements.

### 7.1 Correlation Coefficient

Correlation measures the similarity between the original and recovered signals.

\[
\rho =
\frac{\operatorname{cov}(x,y)}
{\sigma_x\sigma_y}
\]

Where:

- \(x\) is the original signal.
- \(y\) is the recovered signal.
- \(\operatorname{cov}(x,y)\) is their covariance.
- \(\sigma_x\) and \(\sigma_y\) are their standard deviations.

A value closer to 1 indicates stronger positive similarity.

### 7.2 Root Mean Square Error

RMSE measures the difference between the original and recovered signals.

\[
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-y_i)^2}
\]

Where:

- \(N\) is the number of samples.
- \(x_i\) is an original signal sample.
- \(y_i\) is the corresponding recovered signal sample.

A lower RMSE indicates a smaller sample-wise error.

### 7.3 SNR Estimation Error

SNR estimation error measures the difference between the estimated SNR and the actual simulated SNR.

\[
E_{SNR}=SNR_{estimated}-SNR_{actual}
\]

A value closer to zero indicates a more accurate estimate.

### 7.4 Filter Selection Agreement

Filter selection agreement measures how often the adaptive receiver selects the same filter configuration as the reference selection.

It is calculated as:

\[
Agreement(\%)=
\frac{\text{Number of matching selections}}
{\text{Total number of segments}}\times100
\]

## 8. Scope and Limitations

The current project evaluates an adaptive AM voice communication chain using Python-based simulation.

The SNR estimation method uses the known transmitted reference signal to determine the simulated noise residual. Therefore, it is a reference-assisted simulation method rather than a blind SNR estimator for a practical receiver.

The oracle receiver also uses known simulated channel conditions and serves only as a benchmark.

The project does not currently demonstrate physical RF transmission, antenna operation, hardware-based reception or real-world RF channel testing. Results should therefore be interpreted within the limits of the simulation environment.
