# FIR & IIR Filters with Circular Buffers

Signal filtering demo built from scratch using circular buffers, as covered in **COE 306 – Embedded Systems**. Implements both a FIR and IIR filter sample-by-sample on a noisy sinusoidal signal and plots the results.

---

## Filters

### FIR – Finite Impulse Response (Moving Average)
Computes output as a weighted sum of the **current and past inputs only**:

```
y[n] = b[0]·x[n] + b[1]·x[n-1] + ... + b[N-1]·x[n-N+1]
```

This implementation uses a 5-tap uniform moving average (`b = [0.2, 0.2, 0.2, 0.2, 0.2]`).  
No feedback — simple, always stable, linear phase.

### IIR – Infinite Impulse Response (Butterworth)
Computes output using **current/past inputs AND past outputs** (feedback):

```
y[n] = b0·x[n] + b1·x[n-1] + b2·x[n-2] − a1·y[n-1] − a2·y[n-2]
```

This implementation uses a 2nd-order Butterworth low-pass filter (`Wc ≈ 0.2π`).  
Feedback lets it achieve the same noise rejection as FIR but with far fewer coefficients.

### Circular Buffer
Both filters are backed by a circular buffer (from the slides):

```python
pos = (pos + 1) % SIZE        # put()  — advance and overwrite oldest
index = (pos - i + SIZE) % SIZE  # get(i) — retrieve i steps back
```

---

## Why Is There a Delay?

Both filters are **causal** — they can only use present and past samples, never future ones. To smooth noise, they average over a window anchored at "now", which pulls the output toward where the signal *was*.

- **FIR (5-tap):** the center of the averaging window sits 2 samples in the past → fixed delay of ~2 samples.
- **IIR (Butterworth):** feedback helps it react faster, but it still can't see the future → nonzero, frequency-dependent delay.

This is called **group delay** and is unavoidable in any real-time causal filter.

---

## How Zero-Phase Fixes It (Offline Only)

Zero-phase filtering (`scipy.signal.sosfiltfilt`) runs the filter **twice**:

1. **Forward pass** — filter left to right (introduces delay)
2. **Backward pass** — flip the result, filter again, flip back (introduces equal opposite delay)

The two delays cancel → net delay = zero.

**The catch:** to run backwards you need the entire signal in memory first. This makes it **non-causal** and impossible in real-time embedded systems like the LPC1768. It is only valid for offline post-processing of recorded data.

---

## Output

The script generates a two-panel plot:

| Panel | Shows |
|-------|-------|
| Top | Causal FIR & IIR vs clean signal — delay visible |
| Bottom | Zero-phase IIR vs clean signal — no delay |


Output saved to `fir_iir_plot.png` in the current directory.
