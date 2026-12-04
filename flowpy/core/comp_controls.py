"""Calculating a spillover matrix from single-stain controls.

THE METHOD
----------
For each single-stain control, one row of the matrix. Within that one
tube, the stained cells are separated from the unstained ones and the
spillover into every other detector is the ratio of the two medians'
difference:

                 median_pos[j] − median_neg[j]
    S[i][j]  =  ───────────────────────────────
                 median_pos[i] − median_neg[i]

where *i* is the control's own (primary) channel and *j* runs over the
other channels. The diagonal is 1 by construction.

**The negative events come from the same tube as the positive ones.**
That is the point, and the reason this needs no separate unstained
control: subtracting the medians removes autofluorescence and the
detector's baseline *for those cells, stained that day, on that
instrument*. A universal-unstained tube cannot do that, because the
negative population of a brightly stained tube is not the same
population as an unstained tube — and spillover measured against the
wrong baseline is wrong by exactly that offset, which is what makes a
population bend upwards or downwards after compensation.

An unstained control is still accepted, and used only as a fallback for a
tube whose own negative population is too small to take a median of
(MIN_EVENTS), which happens with beads that are nearly all positive.

SPLITTING POSITIVE FROM NEGATIVE
--------------------------------
On a two-component Gaussian mixture fitted to the primary channel, on an
arcsinh scale — where the two populations of a single-stain control are
roughly symmetrical, which they are not on a linear scale (the positives
spread over three decades) and not on log either (the negatives sit on
and below zero, where log has nothing to say).

**When the fit finds only one population, no split is made.** There is no
quantile fallback, deliberately: cutting a single population at some
percentile manufactures a "negative" and a "positive" out of one cloud,
the ratio of their medians is then a measure of that cloud's own spread,
and the matrix comes out confidently wrong — with no warning, because
every count looks healthy. An unstained control is used as the baseline
instead if there is one (a tube of beads really can be 100% positive),
and otherwise the row is skipped and said to be skipped.

Gating the control yourself beats the automatic split, and is what
``population`` is for: the split is computed inside the population you
chose, so gating to the stained cells gives the unstained-baseline path
on purpose.
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass, field
import numpy as np

from .compensation import CompensationMatrix

#: Fewer events than this on either side of the split and the medians
#: are not worth taking.
MIN_EVENTS = 100

#: The arcsinh cofactor for the split. 150 is the usual choice for
#: fluorescence on a 262 144-range instrument: linear up to a couple of
#: hundred, logarithmic above, so the negatives stay a compact cloud
#: around zero instead of being smeared across a decade.
COFACTOR = 150.0

#: A spillover value above this almost certainly means the control's
#: primary channel is set to the wrong detector — the dye is brighter
#: somewhere else than in the channel it was assigned.
SUSPECT_SPILL = 1.0

#: Events used for the mixture fit. The split only needs the shape of
#: the distribution, and fitting two Gaussians to ten million events
#: takes a minute to tell you what twenty thousand already said.
FIT_EVENTS = 20_000

#: How far above the negatives the positives must sit before they count
#: as a stained population: this many robust standard deviations of the
#: negative population itself.
#:
#: A mixture fit alone is not enough. Autofluorescence is skewed, and two
#: Gaussians will happily describe one skewed cloud with their means
#: further apart than their widths — so an *unstained* tube can be split
#: into a confident-looking 43% / 57% and yield a whole row of spillover
#: measured on nothing. What actually distinguishes a stained population
#: is that it is brighter by decades, not by half a width. Five robust
#: SDs is far below any usable control (a dim one manages tens) and far
#: above the one or two that skew produces.
MIN_SEPARATION_SD = 5.0


@dataclass
class ControlReport:
    """What was measured in one control tube."""
    sample: str
    channel: str
    n_pos: int
    n_neg: int
    separation: float          # median_pos − median_neg, primary channel
    method: str                # "mixture", "quantile" or "unstained"
    max_spill: float = 0.0
    max_into: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class CompReport:
    matrix: CompensationMatrix | None = None
    controls: list[ControlReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    condition: float = 1.0


# ---------------------------------------------------------------------------
# Splitting a control into negative and positive events
# ---------------------------------------------------------------------------

def _asinh(x: np.ndarray) -> np.ndarray:
    return np.arcsinh(x / COFACTOR)


#: What split_positive concluded. "single" is not a failure: it is the
#: honest answer for a tube with one population, and the caller handles
#: it by reaching for the unstained control.
MIXTURE, SINGLE, TOO_FEW = "mixture", "single", "too few events"


def split_positive(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """(negative mask, positive mask, method) for one channel's values.

    Masks are over the *finite* entries of ``values``; non-finite events
    are in neither. With one population only, the method is SINGLE, the
    negative mask is empty and every event is positive — see the module
    docstring for why nothing is invented here.
    """
    finite = np.isfinite(values)
    neg = np.zeros(len(values), dtype=bool)
    pos = np.zeros(len(values), dtype=bool)
    x = values[finite]
    if len(x) < 2 * MIN_EVENTS:
        return neg, pos, TOO_FEW

    t = _asinh(x)
    cut = _mixture_cut(t)
    if cut is None:
        pos[finite] = True
        return neg, pos, SINGLE

    sub_neg, sub_pos = t <= cut, t > cut
    if (sub_neg.sum() < MIN_EVENTS or sub_pos.sum() < MIN_EVENTS
            or separation_sd(x[sub_neg], x[sub_pos]) < MIN_SEPARATION_SD):
        # A split so lopsided, or so slight, that it is not two
        # populations worth measuring.
        pos[finite] = True
        return neg, pos, SINGLE
    neg[np.flatnonzero(finite)[sub_neg]] = True
    pos[np.flatnonzero(finite)[sub_pos]] = True
    return neg, pos, MIXTURE


def robust_sd(x: np.ndarray) -> float:
    """Half the 15.87–84.13 percentile spread — the same robust SD
    FlowPy's statistics panel reports, and FlowJo's."""
    lo, hi = np.quantile(x, [0.1587, 0.8413])
    return float(hi - lo) / 2.0


def separation_sd(neg: np.ndarray, pos: np.ndarray) -> float:
    """Distance between two populations' medians, in robust SDs of the
    negative one. 0 if the negatives have no spread to measure against."""
    spread = robust_sd(neg)
    if not np.isfinite(spread) or spread <= 0:
        return 0.0
    return float(np.median(pos) - np.median(neg)) / spread


def _mixture_cut(t: np.ndarray) -> float | None:
    """The value between the two components of a 2-Gaussian mixture on
    *t*, or None if the data do not look like two populations."""
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError:
        return None
    fit = t
    if len(fit) > FIT_EVENTS:
        fit = np.random.default_rng(0).choice(fit, FIT_EVENTS, replace=False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm = GaussianMixture(2, covariance_type="full", n_init=2,
                                 random_state=0).fit(fit.reshape(-1, 1))
    except Exception:
        return None
    mu = gm.means_.ravel()
    sd = np.sqrt(gm.covariances_.ravel())
    w = gm.weights_.ravel()
    order = np.argsort(mu)
    mu, sd, w = mu[order], sd[order], w[order]
    # Two components a mixture fit always finds; two *populations* need
    # the means further apart than the spread that separates them, and
    # neither component vanishingly small.
    if mu[1] - mu[0] < (sd[0] + sd[1]) or w.min() < 0.005:
        return None
    # Midway in units of each component's own spread, so a tight
    # negative peak and a broad positive one are divided where they
    # actually cross rather than half way between their means.
    return float((mu[0] * sd[1] + mu[1] * sd[0]) / (sd[0] + sd[1]))


# ---------------------------------------------------------------------------
# Guessing which channel a control stains
# ---------------------------------------------------------------------------

def suggest_primary(sample, channels: list[str]) -> str:
    """The channel this control most likely stains.

    The file name first — a tube called "FITC control" says so plainly,
    and the name is the one piece of evidence the cytometer cannot get
    wrong. Failing that, the most clearly bimodal channel.
    """
    name = sample.name.lower()
    hits = [c for c in channels if _token(c) and _token(c) in name]
    if hits:
        # The longest match, so "PE-Cy7" wins over "PE" in one name.
        return max(hits, key=lambda c: len(_token(c)))
    best, best_score = channels[0] if channels else "", -np.inf
    for ch in channels:
        try:
            score = _bimodality(sample.column(ch))
        except Exception:
            continue
        if score > best_score:
            best, best_score = ch, score
    return best


def _token(channel: str) -> str:
    """The dye part of a channel name, lower case: "PE-A" -> "pe"."""
    base = channel.strip()
    for suffix in ("-A", "-H", "-W"):
        if base.upper().endswith(suffix):
            base = base[:-2]
            break
    return base.lower().strip()


def _bimodality(values: np.ndarray) -> float:
    """How clearly a channel holds a stained population: the separation
    in robust SDs, by the same split the matrix itself uses, so the
    channel suggested is one the calculation will accept. −inf when
    there is only one population."""
    neg, pos, method = split_positive(values)
    if method != MIXTURE:
        return -np.inf
    return separation_sd(values[neg], values[pos])


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

def matrix_from_controls(controls: list[tuple], channels: list[str],
                         unstained=None,
                         population: str = "All Events",
                         progress=None) -> CompReport:
    """Build a spillover matrix from single-stain controls.

    *controls*: (sample, primary_channel) pairs, one per fluorochrome.
    *channels*: every channel the matrix should cover, in order. Each
    control's primary channel must be one of them, and no two controls
    may claim the same one.
    *unstained*: optional sample, used only where a control has too few
    negative events of its own (see the module docstring).
    *population*: the population of each control to measure, if its
    gates define one.

    Channels with no control of their own keep an identity row: nothing
    was measured for them, and a row of zeros would claim their dye
    spills nowhere.
    """
    from .protocol import find_population

    if not controls:
        raise ValueError("No single-stain controls were marked.")
    primaries = [c for _, c in controls]
    if len(set(primaries)) != len(primaries):
        raise ValueError("Two controls are assigned the same channel.")
    missing = [c for c in primaries if c not in channels]
    if missing:
        raise ValueError(f"Not among the chosen channels: "
                         f"{', '.join(missing)}")

    rep = CompReport()
    n = len(channels)
    matrix = np.eye(n)
    base_unstained = None
    if unstained is not None:
        base_unstained = _medians(unstained, channels, population)

    for k, (s, primary) in enumerate(controls):
        if progress is not None and not progress((k + 1) / len(controls),
                                                 s.name):
            raise InterruptedError("Cancelled.")
        try:
            _gate, pop_mask = find_population(s, population)
        except KeyError:
            pop_mask = None
            rep.warnings.append(
                f"{s.name}: no population '{population}', used all events.")

        prim = s.column(primary)
        if pop_mask is not None:
            prim = np.where(pop_mask, prim, np.nan)
        neg, pos, method = split_positive(prim)

        warn: list[str] = []
        med_neg = None
        if neg.sum() < MIN_EVENTS:
            # One population in this tube. Its own baseline is unusable,
            # so either the unstained control supplies one or this
            # fluorochrome gets no row at all — never an invented split.
            if base_unstained is None:
                reason = ("only one population in " + primary
                          if method == SINGLE else
                          f"fewer than {MIN_EVENTS} negative events in "
                          + primary)
                rep.warnings.append(
                    f"{s.name}: {reason}, and no unstained control — row "
                    f"skipped. Mark an unstained control, or gate this "
                    f"tube's stained and unstained cells yourself.")
                rep.controls.append(ControlReport(
                    s.name, primary, int(pos.sum()), int(neg.sum()), 0.0,
                    method, warnings=["no negative population"]))
                continue
            med_neg = base_unstained
            method = "unstained"
            warn.append("no negative population of its own; "
                        "baseline from the unstained control")
        if pos.sum() < MIN_EVENTS:
            rep.warnings.append(
                f"{s.name}: fewer than {MIN_EVENTS} positive events in "
                f"{primary} — row skipped.")
            rep.controls.append(ControlReport(
                s.name, primary, int(pos.sum()), int(neg.sum()), 0.0, method,
                warnings=["not enough positive events"]))
            continue

        med_pos = np.array([_median(s.column(c)[pos]) for c in channels])
        if med_neg is None:
            med_neg = np.array([_median(s.column(c)[neg]) for c in channels])

        i = channels.index(primary)
        denom = med_pos[i] - med_neg[i]
        if not np.isfinite(denom) or denom <= 0:
            rep.warnings.append(
                f"{s.name}: {primary} is no brighter in the positive events "
                f"than in the negative ones — row skipped. Either this tube "
                f"is not stained, or its primary channel is not {primary}.")
            rep.controls.append(ControlReport(
                s.name, primary, int(pos.sum()), int(neg.sum()),
                float(denom) if np.isfinite(denom) else 0.0, method,
                warnings=["no separation"]))
            continue

        row = (med_pos - med_neg) / denom
        row[i] = 1.0
        # A negative spillover is not physical: a dye cannot remove
        # photons from another detector. Small negatives are measurement
        # noise around zero and are clamped; a large one means something
        # is wrong with the control, so it is reported.
        big_neg = [channels[j] for j in np.flatnonzero(row < -0.02) if j != i]
        if big_neg:
            warn.append("negative spillover into "
                        + ", ".join(big_neg[:4]) + " (set to 0)")
        row = np.clip(row, 0.0, None)
        row[i] = 1.0
        matrix[i] = row

        others = [j for j in range(n) if j != i]
        worst = max(others, key=lambda j: row[j]) if others else i
        cr = ControlReport(s.name, primary, int(pos.sum()), int(neg.sum()),
                           float(denom), method,
                           max_spill=float(row[worst]),
                           max_into=channels[worst], warnings=warn)
        if cr.max_spill > SUSPECT_SPILL:
            cr.warnings.append(
                f"spills {cr.max_spill:.0%} into {cr.max_into} — more than "
                f"into its own channel, so {primary} is probably not this "
                f"control's dye")
            rep.warnings.append(f"{s.name}: {cr.warnings[-1]}")
        rep.controls.append(cr)

    uncovered = [c for c in channels if c not in primaries]
    if uncovered:
        rep.warnings.append(
            f"No control for {', '.join(uncovered[:6])}"
            + (f" and {len(uncovered) - 6} more" if len(uncovered) > 6 else "")
            + " — those rows are left as identity (no spillover).")

    try:
        rep.condition = float(np.linalg.cond(matrix))
    except Exception:
        rep.condition = np.inf
    if not np.isfinite(rep.condition) or rep.condition > 1e6:
        raise ValueError(
            "The resulting matrix cannot be inverted — two controls are "
            "probably assigned to channels that measure the same dye.")
    if rep.condition > 100:
        rep.warnings.append(
            f"The matrix is poorly conditioned (condition number "
            f"{rep.condition:.0f}): some of these dyes are very hard to "
            f"separate, and compensating will add a lot of spread.")
    rep.matrix = CompensationMatrix(matrix, list(channels))
    return rep


def _median(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def _medians(sample, channels: list[str], population: str) -> np.ndarray:
    """Median of every channel of *sample*, in *population* if it has it."""
    from .protocol import find_population
    try:
        _gate, mask = find_population(sample, population)
    except KeyError:
        mask = None
    out = []
    for c in channels:
        col = sample.column(c)
        out.append(_median(col if mask is None else col[mask]))
    return np.array(out)
