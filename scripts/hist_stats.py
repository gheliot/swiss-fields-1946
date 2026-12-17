"""Image statistics used to compare modern (greyscale) tiles with SWISSIMAGE HIST 1946.

- radial power spectrum (sharpness / effective resolution, grain)
- Immerkaer noise sigma (fast estimate of pixel noise / film grain)
- intensity mean, std, percentiles (exposure, contrast)
"""
import numpy as np
from scipy.signal import convolve2d

LUMA = np.array([0.299, 0.587, 0.114], np.float32)   # ITU-R BT.601


def to_gray(rgb_chw, weights=LUMA):
    return np.tensordot(weights, rgb_chw.astype(np.float32), axes=1)


def radial_spectrum(img, nbins=64):
    """Radially averaged power spectrum of a mean-removed, Hann-windowed image.
    Returns (freq in cycles/pixel [0, 0.5], power)."""
    a = img.astype(np.float64)
    a = a - a.mean()
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    ps = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2 / (win ** 2).sum()
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    p = np.bincount(idx[ok], ps.ravel()[ok], nbins) / np.maximum(np.bincount(idx[ok], minlength=nbins), 1)
    return (edges[:-1] + edges[1:]) / 2, p


def noise_sigma(img):
    """Immerkaer (1996) fast noise variance estimation."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    a = img.astype(np.float64)
    h, w = a.shape
    s = np.abs(convolve2d(a, k, mode="valid")).sum()
    return s * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2))


def intensity_stats(img):
    v = img.ravel()
    return dict(mean=float(v.mean()), std=float(v.std()), p1=float(np.percentile(v, 1)),
                p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)))
