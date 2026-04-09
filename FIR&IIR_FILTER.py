import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.signal import sosfiltfilt, butter

# ─────────────────────────────────────────────
# Circular Buffer (COE 306 slides)
# ─────────────────────────────────────────────
class CircularBuffer:
    def __init__(self, size):
        self.size   = size
        self.buffer = [0.0] * size
        self.pos    = size - 1

    def put(self, value):
        self.pos = (self.pos + 1) % self.size
        self.buffer[self.pos] = value

    def get(self, i):
        return self.buffer[(self.pos - i + self.size) % self.size]


def make_fir_filter(coeffs):
    buf = CircularBuffer(len(coeffs))
    def fir(x):
        buf.put(x)
        return sum(coeffs[i] * buf.get(i) for i in range(len(coeffs)))
    return fir


def make_iir_filter(b_coeffs, a_coeffs):
    order = len(a_coeffs) - 1
    buf   = CircularBuffer(order)
    def iir(x):
        aside = sum(-a_coeffs[i+1] * buf.get(i) for i in range(order))
        bside = sum( b_coeffs[i+1] * buf.get(i) for i in range(order))
        v0 = x + aside
        y  = b_coeffs[0] * v0 + bside
        buf.put(v0)
        return y
    return iir


# ─────────────────────────────────────────────
# Signal
# ─────────────────────────────────────────────
N     = 20
n     = np.arange(N)
clean = np.sin(2 * np.pi * n / (N * 0.6))

rng   = np.random.default_rng(42)
noisy = clean + rng.normal(0, 0.3, N)

# ─────────────────────────────────────────────
# Causal filters (have delay)
# ─────────────────────────────────────────────
fir_taps = 5
fir_b    = [1.0 / fir_taps] * fir_taps
fir      = make_fir_filter(fir_b)
fir_out  = np.array([fir(x) for x in noisy])

b_iir = [0.0675, 0.1349, 0.0675]
a_iir = [1.0, -1.1430, 0.4128]
iir   = make_iir_filter(b_iir, a_iir)
iir_out = np.array([iir(x) for x in noisy])

# ─────────────────────────────────────────────
# Zero-phase (offline only — non-causal)
# ─────────────────────────────────────────────
sos           = butter(2, 0.2, btype='low', output='sos')
iir_zerophase = sosfiltfilt(sos, noisy)


# ─────────────────────────────────────────────
# Plot — two stacked panels
# ─────────────────────────────────────────────
DARK_BG  = '#0f1117'
GRID_COL = '#1e2130'
TEXT_COL = '#c8ccd8'

C_CLEAN  = '#f0c040'
C_NOISY  = '#e05555'
C_FIR    = '#4fc3f7'
C_IIR    = '#ab47bc'
C_ZP     = '#66bb6a'

plt.rcParams.update({
    'font.family':       'monospace',
    'axes.facecolor':    DARK_BG,
    'figure.facecolor':  DARK_BG,
    'axes.edgecolor':    GRID_COL,
    'axes.labelcolor':   TEXT_COL,
    'xtick.color':       TEXT_COL,
    'ytick.color':       TEXT_COL,
    'text.color':        TEXT_COL,
    'axes.grid':         True,
    'grid.color':        GRID_COL,
    'grid.linewidth':    0.8,
    'legend.framealpha': 0.25,
    'legend.edgecolor':  '#444',
})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
fig.subplots_adjust(hspace=0.08)

# ── Panel 1: causal filters ──────────────────
ax1.plot(n, clean,   color=C_CLEAN, lw=1.6, ls='--',
         label='Clean Signal (reference)', zorder=1)
ax1.plot(n, noisy,   color=C_NOISY, lw=1.3, ls='-', alpha=0.75,
         marker='x', ms=6, label='Noisy Input', zorder=2)
ax1.plot(n, fir_out, color=C_FIR,   lw=2.2, ls='-',
         marker='o', ms=5, label=f'FIR – {fir_taps}-tap Moving Avg  ← delayed', zorder=3)
ax1.plot(n, iir_out, color=C_IIR,   lw=2.2, ls='-',
         marker='s', ms=5, label='IIR – Butterworth 2nd-order  ← delayed', zorder=4)

ax1.set_title('Causal Filters (real-time, embedded-safe) — group delay is unavoidable',
              fontsize=11, color=TEXT_COL, pad=8)
ax1.set_ylabel('Amplitude', fontsize=11)
ax1.legend(loc='upper right', fontsize=9)
ax1.set_ylim(-2.0, 2.0)

# ── Panel 2: zero-phase ──────────────────────
ax2.plot(n, clean,         color=C_CLEAN, lw=1.6, ls='--',
         label='Clean Signal (reference)', zorder=1)
ax2.plot(n, noisy,         color=C_NOISY, lw=1.3, ls='-', alpha=0.75,
         marker='x', ms=6, label='Noisy Input', zorder=2)
ax2.plot(n, iir_zerophase, color=C_ZP,   lw=2.4, ls='-',
         marker='D', ms=5, label='IIR – Zero-Phase (filtfilt, offline only)', zorder=3)

ax2.set_title('Zero-Phase Filtering (non-causal, offline post-processing only) — no delay',
              fontsize=11, color=TEXT_COL, pad=8)
ax2.set_xlabel('Sample Index  n', fontsize=11)
ax2.set_ylabel('Amplitude', fontsize=11)
ax2.legend(loc='upper right', fontsize=9)
ax2.set_ylim(-2.0, 2.0)
ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))

fig.suptitle(f'FIR & IIR Filters with Circular Buffers  —  {N} Samples',
             fontsize=14, fontweight='bold', color=TEXT_COL, y=0.98)

# ── Save to current directory ────────────────
plt.savefig('fir_iir_plot.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print("Saved: fir_iir_plot.png")
plt.show()