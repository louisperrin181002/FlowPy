"""Computational analysis: dimensionality reduction (UMAP / t-SNE),
clustering (FlowSOM, k-means, Gaussian mixture), automatic gating with
Gaussian mixtures, and spectral unmixing from single-stain controls.

Built on established libraries — umap-learn, scikit-learn, the official
Python FlowSOM, FlowUtils' OLS unmixing — and free of Qt, so it can run in a
worker thread.
"""

from __future__ import annotations
import functools
import warnings
import numpy as np

from .transforms import apply_transform

SEED = 42


def _quiet(func):
    """numpy on macOS (Accelerate) emits spurious matmul RuntimeWarnings
    inside scikit-learn; results are unaffected."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", UserWarning)
            return func(*args, **kwargs)
    return wrapper


def _is_scatter(ch: str) -> bool:
    return any(p in ch.upper() for p in ("FSC", "SSC", "TIME"))


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------

def feature_matrix(sample, idx: np.ndarray, channels: list[str]) -> np.ndarray:
    """Events × channels matrix ready for ML: fluorescence on the Logicle
    scale, scatter linear, then every column standardised."""
    cols = []
    for ch in channels:
        v = sample.column(ch)[idx]
        if not _is_scatter(ch):
            v = apply_transform(v, "Logicle")
        cols.append(v)
    x = np.column_stack(cols).astype(np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    med = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), med, x)
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def subsample(idx: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

@_quiet
def run_umap(x: np.ndarray, n_neighbors: int = 15,
             min_dist: float = 0.1) -> np.ndarray:
    try:
        import umap
    except ImportError as exc:
        raise RuntimeError("UMAP needs the 'umap-learn' package "
                           "(pip install umap-learn)") from exc
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                     random_state=SEED).fit_transform(x)


@_quiet
def run_tsne(x: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=min(perplexity, len(x) / 4),
                init="pca", random_state=SEED).fit_transform(x)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

CLUSTER_METHODS = ["FlowSOM", "K-means", "Gaussian mixture"]


@_quiet
def cluster(x: np.ndarray, k: int, method: str = "FlowSOM",
            train_max: int = 100_000) -> np.ndarray:
    """Labels 0…k-1 for every row of *x*.

    FlowSOM uses the official Python implementation (saeyslab/FlowSOM_Python):
    a 10×10 self-organising map, consensus-clustered into *k* metaclusters.
    Models are trained on at most *train_max* events, then every event is
    assigned to its nearest node / cluster.
    """
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture

    rng = np.random.default_rng(SEED)
    train = x if len(x) <= train_max else x[rng.choice(len(x), train_max,
                                                       replace=False)]
    if method in ("FlowSOM", "FlowSOM-style"):
        from flowsom.models import FlowSOMEstimator
        try:
            from loguru import logger
            logger.disable("flowsom")
        except ImportError:
            pass
        som = FlowSOMEstimator(n_clusters=k, xdim=10, ydim=10, seed=SEED)
        som.fit(train)
        labels = np.asarray(som.predict(x), dtype=int)
    elif method == "K-means":
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=4) \
            .fit(train).predict(x)
    elif method == "Gaussian mixture":
        labels = GaussianMixture(n_components=k, random_state=SEED) \
            .fit(train).predict(x)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    return _relabel_by_size(labels, k)


def _relabel_by_size(labels: np.ndarray, k: int) -> np.ndarray:
    """Cluster 0 = biggest, so numbering is stable and meaningful."""
    sizes = np.bincount(labels, minlength=k)
    order = np.argsort(-sizes)
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[labels]


def cluster_profiles(sample, idx: np.ndarray, labels: np.ndarray,
                     channels: list[str], k: int) -> np.ndarray:
    """k × channels median expression (Logicle scale for fluorescence)."""
    prof = np.full((k, len(channels)), np.nan)
    for j, ch in enumerate(channels):
        v = sample.column(ch)[idx]
        if not _is_scatter(ch):
            v = apply_transform(v, "Logicle")
        for c in range(k):
            sel = v[labels == c]
            sel = sel[np.isfinite(sel)]
            if len(sel):
                prof[c, j] = np.median(sel)
    return prof


# ---------------------------------------------------------------------------
# Automatic gating (Gaussian mixture → rotated ellipse gates)
# ---------------------------------------------------------------------------

# Mahalanobis radius that contains this fraction of a 2-D Gaussian
COVERAGE = {"68%": 1.5096, "90%": 2.1460, "95%": 2.4477, "99%": 3.0349}


@_quiet
def auto_gate(x: np.ndarray, y: np.ndarray, n_components: int | None = None,
              coverage: str = "95%", min_fraction: float = 0.02,
              max_components: int = 6) -> list[dict]:
    """Find populations on a 2-D plot (display coordinates).

    n_components=None picks the number (1…max_components) by BIC.
    Returns ellipses as dicts (cx, cy, semi_x, semi_y, angle_deg, fraction),
    largest population first.
    """
    from sklearn.mixture import GaussianMixture

    pts = np.column_stack([x, y])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 50:
        raise ValueError("Too few events to find populations")
    pts = subsample_rows(pts, 30_000)

    if n_components is None:
        best, best_bic = None, np.inf
        for n in range(1, max_components + 1):
            gm = GaussianMixture(n, covariance_type="full",
                                 random_state=SEED).fit(pts)
            bic = gm.bic(pts)
            if bic < best_bic:
                best, best_bic = gm, bic
        gm = best
    else:
        gm = GaussianMixture(n_components, covariance_type="full",
                             random_state=SEED).fit(pts)

    r = COVERAGE[coverage]
    out = []
    for w, mu, cov in zip(gm.weights_, gm.means_, gm.covariances_):
        if w < min_fraction:
            continue
        vals, vecs = np.linalg.eigh(cov)          # ascending eigenvalues
        major = vecs[:, 1]
        out.append(dict(cx=float(mu[0]), cy=float(mu[1]),
                        semi_x=float(r * np.sqrt(vals[1])),
                        semi_y=float(r * np.sqrt(vals[0])),
                        angle_deg=float(np.degrees(np.arctan2(major[1],
                                                              major[0]))),
                        fraction=float(w)))
    return sorted(out, key=lambda e: -e["fraction"])


def subsample_rows(a: np.ndarray, n: int) -> np.ndarray:
    if len(a) <= n:
        return a
    return a[np.random.default_rng(SEED).choice(len(a), n, replace=False)]


# ---------------------------------------------------------------------------
# Spectral unmixing (OLS or WLS, autofluorescence fitted per cell)
# ---------------------------------------------------------------------------
#
# Each event's spectrum y (one value per detector) is modelled as
#     y = background + sum_j a_j * s_j  (+ a_AF * s_AF)
# with s_j the fluorochrome signatures from single-stain controls. The
# a_j are found by least squares:
#   OLS  every detector counts the same.
#   WLS  each detector is weighted by 1 / its expected variance, which
#        grows with the signal (photon counting is Poisson) on top of the
#        detector's own noise floor; both are learnt from the sample's
#        own OLS residuals.
#        Bright detectors are noisier in absolute terms, so letting them
#        dominate the fit (as OLS does) spreads that noise into the other
#        fluorochromes. This is the weighting SpectroFlo and FlowJo use.
# Autofluorescence (AF):
#   "fit"       the unstained spectrum becomes one more signature, fitted
#               per cell — cells with more AF get more subtracted, and the
#               amount is kept as its own channel.
#   "subtract"  one median unstained spectrum is subtracted from every cell.
#   "none"      no correction.

UNMIX_OLS, UNMIX_WLS = "ols", "wls"
AF_FIT, AF_SUBTRACT, AF_NONE = "fit", "subtract", "none"
AF_NAME = "Autofluorescence"


def _detector_matrix(sample, detectors: list[str]) -> np.ndarray:
    return np.column_stack([np.asarray(sample.column(d), dtype=np.float64)
                            for d in detectors])


def control_signature(control, detectors: list[str],
                      background: np.ndarray | None,
                      top_fraction: float = 0.05) -> np.ndarray:
    """Normalised emission signature of a single-stain control: median
    spectrum of its brightest events, minus the unstained background,
    scaled so the peak detector is 1."""
    y = _detector_matrix(control, detectors)
    y = y[np.all(np.isfinite(y), axis=1)]
    base = background if background is not None else np.zeros(len(detectors))
    total = (y - base).sum(axis=1)
    bright = y[total >= np.quantile(total, 1.0 - top_fraction)]
    sig = np.median(bright, axis=0) - base
    peak = np.max(np.abs(sig))
    if peak <= 0:
        raise ValueError(f"{control.name}: no signal above background")
    return sig / peak


def background_spectrum(unstained, detectors: list[str]) -> np.ndarray:
    y = _detector_matrix(unstained, detectors)
    return np.nanmedian(np.where(np.isfinite(y), y, np.nan), axis=0)


def af_signature(unstained, detectors: list[str]) -> np.ndarray:
    """Autofluorescence signature: the unstained median spectrum, scaled
    so its peak detector is 1."""
    sig = background_spectrum(unstained, detectors)
    peak = np.nanmax(np.abs(sig))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"{unstained.name}: no autofluorescence signal to "
                         "fit — choose 'Subtract' or 'None' instead.")
    return sig / peak


def noise_model(y: np.ndarray, S: np.ndarray, fit: np.ndarray,
                max_events: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """Per-detector noise, learnt from the data: variance = floor_d +
    gain_d * signal, fitted to the squared residuals of an OLS fit
    (*fit* = the OLS prediction). Photon counting makes the variance grow
    with the signal; the floor is the detector's own noise. Learning both
    from the sample needs no instrument calibration. Returns (floor, gain),
    both per detector and never negative; the floor never zero."""
    if len(y) > max_events:
        idx = np.random.default_rng(SEED).choice(len(y), max_events,
                                                 replace=False)
        y, fit = y[idx], fit[idx]
    # OLS residuals understate the noise by the share of it the fit
    # absorbs: (detectors - signatures) / detectors on average.
    nd, nf = S.shape[1], S.shape[0]
    r2 = (y - fit) ** 2 * nd / max(nd - nf, 1)
    from scipy.optimize import nnls
    f = np.clip(fit, 0, None)
    floor, gain = np.empty(nd), np.empty(nd)
    for d in range(nd):
        # Non-negative: a variance can't fall with the signal, and a
        # negative floor would give some events a zero variance, i.e.
        # an infinite weight.
        X = np.column_stack([np.ones(len(f)), f[:, d]])
        (c0, g), _ = nnls(X, r2[:, d])
        # The floor is never below a tenth of the detector's typical
        # squared residual, so no detector can take over the fit.
        floor[d] = max(c0, 0.1 * float(np.median(r2[:, d])), 1e-12)
        gain[d] = g
    return floor, gain


def _solve_wls(y: np.ndarray, S: np.ndarray, var: np.ndarray,
               chunk: int = 50_000) -> np.ndarray:
    """Per-event weighted least squares. y: events x detectors (background
    already removed), S: signatures x detectors, var: events x detectors,
    each detector's expected variance for that event."""
    out = np.empty((len(y), len(S)))
    for i in range(0, len(y), chunk):
        w = 1.0 / var[i:i + chunk]
        Am = np.einsum("fd,nd,gd->nfg", S, w, S)
        b = np.einsum("fd,nd,nd->nf", S, w, y[i:i + chunk])
        out[i:i + chunk] = np.linalg.solve(Am, b[..., None])[..., 0]
    return out


@_quiet
def unmix(sample, detectors: list[str], signatures: np.ndarray,
          background: np.ndarray | None, method: str = UNMIX_OLS,
          af: np.ndarray | None = None) -> np.ndarray:
    """Per-event abundance of each fluorochrome (events x signatures, plus
    one last column for autofluorescence when *af* is given).

    *background* is subtracted first (pass None when fitting AF: the
    unstained spectrum is then part of the model instead). *method*:
    UNMIX_OLS, or UNMIX_WLS — OLS first, then each detector's noise is
    learnt from the residuals (noise_model) and every event is refitted
    with weights 1 / variance, the variance taken from the OLS fit (not
    the raw reading, whose own noise would bias the weights)."""
    y = _detector_matrix(sample, detectors)
    if background is not None:
        y = y - background
    S = np.asarray(signatures, dtype=np.float64)
    if af is not None:
        S = np.vstack([S, af])
    bad = ~np.all(np.isfinite(y), axis=1)
    y[bad] = 0.0
    out, *_ = np.linalg.lstsq(S.T, y.T, rcond=None)
    out = out.T
    if method == UNMIX_WLS and len(y) > S.shape[0] + 1:
        fit = out @ S
        ok = ~bad
        floor, gain = noise_model(y[ok], S, fit[ok])
        var = floor + gain * np.clip(fit, 0, None)
        out = _solve_wls(y, S, var)
    out[bad] = np.nan
    return out
