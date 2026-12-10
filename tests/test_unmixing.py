#!/usr/bin/env python3
"""Spectral unmixing checked on simulated cells whose true dye amounts are
known.   python tests/test_unmixing.py

Simulated instrument: 32 detectors, 5 overlapping dyes, a broad
autofluorescence (AF) spectrum whose brightness varies from cell to cell,
and noise whose variance grows with the signal (photon counting) on top of
a fixed detector floor — the situation WLS and per-cell AF are for.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from flowpy.core import analysis as A

FAILS = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAILS.append(msg)


class Fake:
    """Just enough of a Sample: a name and columns."""
    def __init__(self, name, y, dets):
        self.name = name
        self._c = {d: y[:, i] for i, d in enumerate(dets)}

    def column(self, d):
        return self._c[d]


rng = np.random.default_rng(1)
ND = 32
DETS = [f"D{i}" for i in range(ND)]
x = np.arange(ND)
DYES = np.array([np.exp(-0.5 * ((x - c) / w) ** 2)
                 for c, w in ((6, 2.5), (9, 2.5), (16, 3), (22, 3), (27, 2))])
AF = 0.3 + np.exp(-0.5 * ((x - 10) / 8) ** 2)
AF /= AF.max()
FLOOR = 40.0                       # detector noise SD
GAIN = 4.0                         # Poisson variance per unit signal


def cells(amounts, af_amount):
    clean = amounts @ DYES + af_amount[:, None] * AF
    sd = np.sqrt(FLOOR ** 2 + GAIN * np.clip(clean, 0, None))
    return clean + rng.normal(0, 1, clean.shape) * sd


def sample(name, amounts, af_mean=300.0, af_cv=0.6):
    n = len(amounts)
    af = af_mean * rng.lognormal(0, af_cv, n) / np.exp(af_cv ** 2 / 2)
    return Fake(name, cells(amounts, af), DETS), af


n = 20000
unst, _ = sample("unstained", np.zeros((n, 5)))
controls = []
for j in range(5):
    a = np.zeros((n, 5))
    a[:, j] = rng.lognormal(np.log(8000), 0.5, n)
    controls.append(sample(f"single {j}", a)[0])
# test sample: dye 0 very bright, dye 1 (its neighbour) dim, others mixed
truth = np.column_stack([rng.lognormal(np.log(40000), .3, n),
                         rng.lognormal(np.log(300), .3, n),
                         rng.lognormal(np.log(2000), .5, n),
                         rng.uniform(0, 3000, n),
                         np.zeros(n)])
target, af_true = sample("sample", truth)

bg = A.background_spectrum(unst, DETS)
sigs = np.vstack([A.control_signature(c, DETS, bg) for c in controls])
check(np.allclose(sigs, DYES, atol=0.03),
      "signatures recovered from single-stain controls (±0.03)")
afsig = A.af_signature(unst, DETS)
check(np.allclose(afsig, AF, atol=0.03), "AF signature = unstained spectrum")

# scale: an abundance a_j of signature sigs_j (peak 1) means a_j at the peak
ols_new = A.unmix(target, DETS, sigs, bg, method=A.UNMIX_OLS)
from flowutils.compensate import compensate_spectral_ols
y = np.column_stack([target.column(d) for d in DETS]) - bg
ols_ref = compensate_spectral_ols(np.ascontiguousarray(y), sigs,
                                  list(range(ND)))[:, :5]
check(np.allclose(ols_new, ols_ref, rtol=1e-8, atol=1e-6),
      "OLS = FlowUtils compensate_spectral_ols (the previous version)")


def err(est):
    """RMS error per dye, after the per-dye scale of the signature."""
    return np.sqrt(np.mean((est[:, :5] - truth) ** 2, axis=0))


runs = {
    "OLS, AF subtracted (old)": A.unmix(target, DETS, sigs, bg),
    "WLS, AF subtracted": A.unmix(target, DETS, sigs, bg, A.UNMIX_WLS),
    "OLS, AF fitted": A.unmix(target, DETS, sigs, None, af=afsig),
    "WLS, AF fitted": A.unmix(target, DETS, sigs, None, A.UNMIX_WLS,
                              af=afsig),
}
print("\nRMS error per dye (dyes 0-4):")
E = {}
for k, v in runs.items():
    E[k] = err(v)
    print(f"  {k:26s} " + "  ".join(f"{e:7.1f}" for e in E[k]))
old, wls, aff, both = E.values()
check(both[1] < 0.8 * old[1],
      "WLS + AF fit: dim dye beside a bright one at least 20% closer to "
      f"the truth ({old[1]:.0f} -> {both[1]:.0f})")
# WLS assumes the model explains everything but noise. With cell-to-cell
# AF left unmodelled ("subtract") that is not true, and WLS alone is not
# reliably better — which is why the dialog pairs it with fitting AF.
print(f"  (WLS with AF only subtracted: dim dye {old[1]:.0f} -> {wls[1]:.0f})")

# WLS on its own: no autofluorescence and the exact signatures, so the
# model is complete and only the noise is left. (With estimated
# signatures, a ~0.4% signature error on a dye 130x brighter than its
# neighbour leaks into it whatever the weighting — that is a limit of
# the controls, not of the fit.)
clean, _ = sample("no AF", truth, af_mean=0.0)
e_ols = err(A.unmix(clean, DETS, DYES, None))
e_wls = err(A.unmix(clean, DETS, DYES, None, A.UNMIX_WLS))
print("\nNo AF:  OLS " + "  ".join(f"{e:7.1f}" for e in e_ols)
      + "\n        WLS " + "  ".join(f"{e:7.1f}" for e in e_wls))
check(e_wls[1] < 0.85 * e_ols[1], "complete model: WLS brings the dim dye "
      f"> 15% closer ({e_ols[1]:.0f} -> {e_wls[1]:.0f})")
check(np.all(e_wls <= e_ols * 1.02), "complete model: WLS no worse on any dye")
check(np.all(both <= old), "WLS + AF fit at least as good on every dye")
af_est = runs["WLS, AF fitted"][:, 5]
check(np.corrcoef(af_est, af_true)[0, 1] > 0.8,
      "the Autofluorescence channel follows each cell's true AF (r > 0.8)")

# strongly autofluorescent cells (bacteria, plant cells): AF 10x brighter
hi, hi_af = sample("bright AF", truth, af_mean=3000.0)
unst_hi = sample("unstained hi", np.zeros((n, 5)), af_mean=3000.0)[0]
bg_hi = A.background_spectrum(unst_hi, DETS)
af_hi = A.af_signature(unst_hi, DETS)
e_sub = err(A.unmix(hi, DETS, sigs, bg_hi, A.UNMIX_WLS))
e_fit = err(A.unmix(hi, DETS, sigs, None, A.UNMIX_WLS, af=af_hi))
print("\nBright AF, WLS:  subtract " + "  ".join(f"{e:7.1f}" for e in e_sub)
      + "\n                 fit      " + "  ".join(f"{e:7.1f}" for e in e_fit))
check(e_fit.mean() < 0.7 * e_sub.mean(),
      "bright, variable AF: fitting it per cell cuts the error by > 30% "
      f"({e_sub.mean():.0f} -> {e_fit.mean():.0f})")
check(runs["WLS, AF fitted"].shape == (n, 6), "AF adds one column")

# conventional cytometer: 3 detectors, 3 dyes -> the same as compensation
spill = np.array([[1, .2, .02], [.1, 1, .15], [0, .05, 1]])
amt = rng.uniform(0, 5000, (500, 3))
conv = Fake("conv", amt @ spill, ["FL1", "FL2", "FL3"])
for m in (A.UNMIX_OLS, A.UNMIX_WLS):
    est = A.unmix(conv, ["FL1", "FL2", "FL3"], spill, None, m)
    check(np.allclose(est, (amt @ spill) @ np.linalg.inv(spill)),
          f"conventional data, {m.upper()}: equals compensation "
          "(spillover inverse)")

# NaN events stay NaN, others unaffected
yb = np.column_stack([target.column(d) for d in DETS]).copy()
yb[5, 3] = np.nan
bad = Fake("nan", yb, DETS)
r = A.unmix(bad, DETS, sigs, bg, A.UNMIX_WLS)
check(np.isnan(r[5]).all() and np.isfinite(r[6]).all(),
      "an event with a missing value gives NaN, the rest are kept")

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
