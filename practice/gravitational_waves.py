"""Signals of two merging black holes, the noise of the LIGO detectors, and the data of GW150914.

The wave is IMRPhenomB (Ajith et al., Phys. Rev. Lett. 106, 241101 (2011), Eq. 1 and Table I) for two equal black holes without spin. All data are
whitened: every frequency is divided by the typical noise of the detector at this frequency. Data: https://gwosc.org.
"""

from pathlib import Path

import numpy as np

RATE, LENGTH, BEFORE = 1024, 410, 307  # Hz, samples of a measurement (0.4 s), samples before the time of the event (0.3 s)
TIME = (np.arange(LENGTH) - BEFORE) / RATE  # s, time zero is the time of the event in the catalog
BINS = np.arange(120, 1421)  # terms of a Fourier series of 4 s: the band from 30 to 355 Hz
FREQ = np.float32(BINS / 4)  # Hz
SUN = 4.925490947e-6  # s, the solar mass in units of time

with np.load(Path(__file__).resolve().parent / "gw150914.npz") as file:
    x_observed = file["event"].astype(np.float32)  # the measurement [detector, time], first Hanford and then Livingston
    _noise = {"training": file["noise"].astype(np.float32), "test": file["noise_test"].astype(np.float32)}  # before and after the event
    _whitening = file["whitening"].astype(np.float32)


def waves(theta, rng):
    """Return the waves [simulation, detector, time] of black holes with the chirp masses ``theta``, without noise.

    All waves have the same strength (a signal-to-noise ratio of one). They arrive at a random time, with a random delay between the
    detectors. The numbers are complex: the real part of ``wave * exp(1j * phase)`` is the wave with this phase.
    """
    theta = np.asarray(theta, np.float32)
    arrival = rng.uniform(-0.05, 0.05, len(theta)).astype(np.float32)  # s
    delay = rng.uniform(-0.010, 0.010, len(theta)).astype(np.float32)  # s, light needs 10 ms from one detector to the other
    out = np.empty((len(theta), 2, LENGTH), np.complex64)
    for i in np.array_split(np.arange(len(theta)), -(-len(theta) // 500)):
        wave = waveform(theta[i])
        for detector, time in enumerate((arrival[i], arrival[i] + delay[i])):
            spectrum = np.zeros((len(i), 4 * RATE), np.complex64)
            spectrum[:, BINS] = wave * _whitening[detector] * np.exp(-2j * np.pi * FREQ * (time + BEFORE / RATE)[:, None])
            spectrum /= np.sqrt(0.5 * np.sum(np.abs(spectrum) ** 2, 1, keepdims=True) / (4 * RATE))
            out[i, detector] = np.fft.ifft(spectrum)[:, :LENGTH]
    return out


def noise(n, rng, kind="training"):
    """Return ``n`` random pieces of real detector noise [piece, detector, time], recorded before the event, or after it for ``kind="test"``."""
    record = _noise[kind]
    start = rng.integers(0, record.shape[1] - LENGTH, (n, 2, 1))
    return record[np.arange(2)[:, None], start + np.arange(LENGTH)]


def waveform(theta):
    """Return the Fourier series [chirp mass, frequency] of the wave, with the merger at time zero."""
    eta = 0.25  # two equal masses
    total = SUN * eta**-0.6 * theta[:, None]  # total mass in seconds
    table_psi = {  # value for a small mass ratio, and the coefficients of eta, eta^2, eta^3
        2: (3715 / 756, -920.9, 6742, -1.34e4),
        3: (-16 * np.pi, 1.702e4, -1.214e5, 2.386e5),
        4: (15293365 / 508032, -1.254e5, 8.735e5, -1.694e6),
        6: (0, -8.898e5, 5.981e6, -1.128e7),
        7: (0, 8.696e5, -5.838e6, 1.089e7),
    }
    table_f = (  # end of the inspiral, ringdown, width of the ringdown
        (1 - 4.455 + 3.521, 0.6437, -0.05822, -7.092),
        ((1 - 0.63) / 2, 0.1469, -0.0249, 2.325),
        ((1 - 0.63) / 4, -0.4098, 1.829, -2.87),
    )
    powers = np.array([1, eta, eta**2, eta**3])
    f1, f2, width = (float(np.dot(row, powers)) / (np.pi * total) for row in table_f)
    psi = {k: float(np.dot(row, powers)) for k, row in table_psi.items()}

    def phase(f):
        v = (np.pi * total * f) ** (1 / 3)
        return 3 / (128 * eta * v**5) * (1 + sum(psi[k] * v**k for k in psi))

    def inspiral(f):
        v = (np.pi * total * f) ** (1 / 3)
        return (f / f1) ** (-7 / 6) * (1 + (-323 / 224 + 451 * eta / 168) * v**2)

    def merger(f):
        v = (np.pi * total * f) ** (1 / 3)
        return (f / f1) ** (-2 / 3) * (1 - 1.8897 * v + 1.6557 * v**2)

    scale = inspiral(f1) / merger(f1)  # the three parts of the amplitude join without a step
    ringdown = scale * merger(f2) / (1 + (2 * (FREQ - f2) / width) ** 2)
    amplitude = np.select([FREQ < f1, FREQ < f2], [inspiral(FREQ), scale * merger(FREQ)], ringdown)
    delay = (phase(f2 + 0.5) - phase(f2 - 0.5)) * FREQ  # puts the start of the ringdown to time zero
    return amplitude * np.exp(1j * (delay - phase(FREQ)))
