"""Writing FCS files — gated populations saved as new FCS 3.1 files, and
several samples concatenated into one.

Both use FlowIO's writer, which produces FCS 3.1 list mode, $DATATYPE F
(32-bit float), little endian — the format FlowJo, FCS Express and FlowKit
all read without complaint.

WHICH KEYWORDS ARE CARRIED OVER, AND WHY SO FEW
-----------------------------------------------
Reading an FCS file is not a copy: FlowIO *preprocesses* the events, so
what FlowPy holds is no longer what was in the file. It has already

  * divided every channel by its gain ($PnG),
  * decoded log-amplified channels ($PnE) to linear values,
  * multiplied Time by $TIMESTEP.

Writing those keywords back out beside the already-corrected numbers
would make the next reader apply each correction a second time. So the
events go out as plain linear float with $PnE 0,0 and $PnG 1.0 (FlowIO's
writer insists on that anyway), and only keywords that describe the
acquisition rather than transform the data are copied — SAFE_KEYWORDS
below, plus $PnR, which is a display range and is remapped to the
channels actually written.

The same trap applies to the spillover matrix, which is why
*compensated* decides whether $SPILL is written at all: see write_fcs.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

#: The channel a concatenated file gains, holding 1, 2, 3… per source
#: sample. FlowJo calls it this too, so a concatenated file made here
#: splits apart the same way over there.
SAMPLE_ID = "SampleID"

#: Keywords worth keeping: they say what the run was, not how to decode
#: it. Lower case and without "$", which is how FlowIO hands them over.
SAFE_KEYWORDS = frozenset({
    "btim", "cells", "com", "cyt", "cytsn", "date", "etim", "exp", "fil",
    "inst", "lost", "op", "proj", "smno", "src", "sys", "vol", "wellid",
    "well id", "plateid", "platename", "tube name", "tubename",
})

#: FCS forbids the TEXT delimiter inside a keyword value. FlowIO writes
#: "/" as its delimiter, so any value carrying one would split the
#: segment in half and produce a file nothing can read.
_DELIM = "/"


# ---------------------------------------------------------------------------
# Writing one file
# ---------------------------------------------------------------------------

def write_fcs(path: str | Path, data: pd.DataFrame,
              pnn: list[str] | None = None,
              pns: list[str] | None = None,
              keywords: dict | None = None,
              spill: str | None = None) -> int:
    """Write *data* (one column per channel) as an FCS 3.1 file.

    *pnn* gives the $PnN names (defaults to the column names) and *pns*
    the optional $PnS markers; *keywords* extra TEXT keywords, already
    filtered. *spill* is a $SPILL string to attach, for data written
    **uncompensated** so that the reader can compensate it.

    Returns the number of events written. Non-finite values are written
    as they are: FCS 3.1 permits them in float data, and turning a NaN
    from an undefined ratio into a 0 would invent an event value.
    """
    import flowio

    cols = list(data.columns)
    if not cols:
        raise ValueError("No channels to write.")
    n = len(data)
    if n == 0:
        raise ValueError("No events to write.")

    pnn = list(pnn) if pnn else list(cols)
    if len(pnn) != len(cols):
        raise ValueError("pnn must name every column.")
    # A $PnS equal to its $PnN is noise; drop it so readers fall back to
    # the channel name rather than showing "FL1-A (FL1-A)".
    opt = None
    if pns:
        opt = ["" if (s or "") == n_ else str(s or "")
               for s, n_ in zip(pns, pnn)]
        if not any(opt):
            opt = None

    meta = dict(keywords or {})
    if spill:
        meta["SPILL"] = spill
    meta = {k: _clean_value(v) for k, v in meta.items()}

    # (events × channels) C-order float32, flattened event by event —
    # the order FlowIO's writer expects. float32 is what the instrument
    # recorded and what FlowPy holds, so this is not a precision loss.
    events = np.ascontiguousarray(
        data.to_numpy(dtype=np.float32, copy=False)).ravel()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written to a neighbouring temporary file and moved into place, so a
    # failure half way through cannot leave a truncated .fcs that looks
    # like a real export.
    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "wb") as fh:
            flowio.create_fcs(fh, events, pnn, opt_channel_names=opt,
                              metadata_dict=meta)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return n


def _clean_value(v) -> str:
    """A keyword value FCS can hold: one line, no TEXT delimiter, not
    empty (a zero-length value is invalid)."""
    s = re.sub(r"\s+", " ", str(v)).replace(_DELIM, "-").strip()
    return s or "-"


# ---------------------------------------------------------------------------
# What to carry over from a sample
# ---------------------------------------------------------------------------

def sample_keywords(sample, extra: dict | None = None) -> dict:
    """The safe keywords of *sample*, plus *extra*."""
    out = {}
    for k, v in sample.metadata.items():
        key = str(k).lstrip("$").lower()
        if key in SAFE_KEYWORDS and str(v).strip():
            out[key.upper()] = v
    out.update(extra or {})
    return out


def channel_ranges(sample, channels: list[str]) -> dict[str, str]:
    """{channel: $PnR} for *channels*, read from the source file's own
    keywords and keyed by name, so they survive reordering and subsetting.

    A channel FlowPy computed (a ratio, UMAP-1, a cluster id) has no
    range in the file; it is left out and the writer's default is used.
    """
    original = list(sample.metadata.get("_pnn_", [])) or list(sample.channels)
    # sample.channels are display names ($PnS where there was one), the
    # keywords are indexed by position in $PnN order.
    pos = {}
    for display, pnn_name in sample.pnn.items():
        if pnn_name in original:
            pos[display] = original.index(pnn_name) + 1
    out = {}
    for ch in channels:
        i = pos.get(ch)
        if i is None:
            continue
        val = sample.metadata.get(f"p{i}r") or sample.metadata.get(f"$P{i}R")
        if val:
            out[ch] = str(val)
    return out


def _pnr_keywords(ranges: dict[str, str], channels: list[str]) -> dict:
    """$PnR keywords for the channels as they will be written."""
    return {f"P{i}R": ranges[ch]
            for i, ch in enumerate(channels, start=1) if ch in ranges}


def spill_string(matrix, channels: list[str], pnn: dict[str, str]) -> str:
    """A $SPILL keyword value: N, the $PnN names, then the matrix by row.

    FCS names spillover channels by $PnN, never by marker, so the names
    are translated on the way out — a matrix written with marker names is
    silently ignored by most readers.
    """
    names = [pnn.get(c, c) for c in channels]
    vals = ",".join(f"{v:.6g}" for v in np.asarray(matrix).ravel())
    return f"{len(names)},{','.join(names)},{vals}"


def _spill_for(sample, channels: list[str]) -> str | None:
    """The sample's spillover, restricted to the channels being written,
    or None if it has none or they are not all present."""
    m = sample.comp_matrix
    if m is None:
        return None
    present = [c for c in m.channels if c in channels]
    if len(present) < 2:
        return None
    idx = [m.channels.index(c) for c in present]
    return spill_string(m.matrix[np.ix_(idx, idx)], present, sample.pnn)


# ---------------------------------------------------------------------------
# Exporting gated populations
# ---------------------------------------------------------------------------

def safe_filename(text: str) -> str:
    """A population path or sample name as a filename component."""
    text = str(text).replace(" / ", "_").replace("/", "_")
    text = re.sub(r"[^\w\-. ]+", "_", text).strip(" ._")
    return re.sub(r"\s+", " ", text) or "unnamed"


@dataclass
class ExportedFile:
    sample: str
    population: str
    path: str
    n_events: int


@dataclass
class ExportReport:
    written: list[ExportedFile] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def n_events(self) -> int:
        return sum(f.n_events for f in self.written)


def export_populations(samples, populations: list[str], out_dir: str | Path,
                       channels: list[str] | None = None,
                       compensated: bool = True,
                       template: str = "{sample}_{population}",
                       progress=None) -> ExportReport:
    """Write one FCS file per sample × population into *out_dir*.

    *channels*: the channels to include, in that order (default: every
    channel of each sample). *compensated*: write the compensated values
    (and no spillover keyword, so nothing compensates them twice), or the
    raw values with the sample's spillover attached for the reader to
    apply — the same choice FlowJo offers, and the only way the numbers
    can be made to mean one thing.

    An empty population is skipped, not written: an FCS file with zero
    events is invalid, and most readers refuse to open one.
    """
    from .protocol import find_population

    out_dir = Path(out_dir)
    report = ExportReport()
    total = max(1, len(samples) * max(1, len(populations)))
    step = 0
    for s in samples:
        if s.load_error:
            report.skipped.append(f"{s.name}: {s.load_error}")
            step += len(populations)
            continue
        data = s.data if compensated else s.raw_data
        for pop in populations:
            step += 1
            if progress is not None and not progress(step / total,
                                                     f"{s.name} — {pop}"):
                return report
            try:
                _gate, mask = find_population(s, pop)
            except KeyError:
                report.skipped.append(f"{s.name}: no population '{pop}'")
                continue
            cols = [c for c in (channels or s.channels) if c in data.columns]
            if not cols:
                report.skipped.append(
                    f"{s.name} / {pop}: none of the chosen channels")
                continue
            sub = data[cols] if mask is None else data.loc[mask, cols]
            if len(sub) == 0:
                report.skipped.append(f"{s.name} / {pop}: no events")
                continue
            name = template.format(sample=Path(s.name).stem,
                                   population=safe_filename(pop))
            path = out_dir / (safe_filename(name) + ".fcs")
            kw = sample_keywords(s, {
                "FIL": path.name,
                "COM": f"FlowPy: {pop} of {s.name}"
                       + ("" if compensated else " (uncompensated)"),
                "FLOWPY_POPULATION": pop,
                "FLOWPY_SOURCE": s.name,
            })
            kw.update(_pnr_keywords(channel_ranges(s, cols), cols))
            n = write_fcs(path, sub,
                          pnn=[s.pnn.get(c, c) for c in cols],
                          pns=cols,
                          keywords=kw,
                          spill=None if compensated else _spill_for(s, cols))
            report.written.append(ExportedFile(s.name, pop, str(path), n))
    return report


# ---------------------------------------------------------------------------
# Concatenation
# ---------------------------------------------------------------------------

@dataclass
class ConcatRow:
    sample_id: int
    sample: str
    population: str
    taken: int
    available: int


@dataclass
class ConcatReport:
    path: str = ""
    n_events: int = 0
    channels: list[str] = field(default_factory=list)
    rows: list[ConcatRow] = field(default_factory=list)
    dropped_channels: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def common_channels(samples) -> list[str]:
    """Channels present in every sample, in the first sample's order."""
    if not samples:
        return []
    return [c for c in samples[0].channels
            if all(c in s.channels for s in samples[1:])]


def concatenate(samples, path: str | Path, population: str = "All Events",
                channels: list[str] | None = None,
                compensated: bool = True,
                per_sample: int | None = None,
                add_sample_id: bool = True,
                seed: int = 0,
                progress=None) -> ConcatReport:
    """Write one FCS file holding *population* of every sample.

    *per_sample*: keep at most this many events from each (a random
    sample without replacement), so one sample with ten times the events
    cannot dominate a clustering — FlowJo's downsample-on-concatenate.
    None keeps everything.

    *add_sample_id*: append a ``SampleID`` channel numbering the sources
    1, 2, 3… in the order given, which is what makes the result
    separable again: gate or colour on it to get one sample back.

    Only channels common to every sample are written; the rest are
    reported in ``dropped_channels``. Compensation follows the same rule
    as export_populations, with one addition — the samples must agree.
    Mixing compensated and uncompensated events in one file would
    produce a column whose values mean two different things, so an
    uncompensated concatenation of samples with *different* spillover
    matrices refuses rather than attaching one of them.
    """
    from .protocol import find_population

    rep = ConcatReport()
    good = [s for s in samples if not s.load_error]
    rep.skipped = [f"{s.name}: {s.load_error}"
                   for s in samples if s.load_error]
    if len(good) < 2:
        raise ValueError("Concatenation needs at least two readable samples.")

    shared = common_channels(good)
    if channels:
        shared = [c for c in channels if c in shared]
    if not shared:
        raise ValueError("The samples share no channel with these names.")
    seen = {c for s in good for c in s.channels}
    rep.dropped_channels = sorted(c for c in seen if c not in shared)

    rng = np.random.default_rng(seed)
    frames, ids = [], []
    for i, s in enumerate(good, start=1):
        if progress is not None and not progress(i / (len(good) + 1), s.name):
            raise InterruptedError("Cancelled.")
        try:
            _gate, mask = find_population(s, population)
        except KeyError:
            rep.skipped.append(f"{s.name}: no population '{population}'")
            continue
        data = s.data if compensated else s.raw_data
        sub = data[shared] if mask is None else data.loc[mask, shared]
        available = len(sub)
        if available == 0:
            rep.skipped.append(f"{s.name}: no events in '{population}'")
            continue
        if per_sample is not None and available > per_sample:
            # positional, then sorted: keeping acquisition order means the
            # Time channel of the result still rises within each block.
            take = np.sort(rng.choice(available, per_sample, replace=False))
            sub = sub.iloc[take]
        frames.append(sub)
        ids.append(np.full(len(sub), float(i), dtype=np.float32))
        rep.rows.append(ConcatRow(i, s.name, population, len(sub), available))

    if len(frames) < 2:
        raise ValueError("Fewer than two samples had events to concatenate.")

    out = pd.concat(frames, ignore_index=True, copy=False)
    pnn = [good[0].pnn.get(c, c) for c in shared]
    pns = list(shared)
    if add_sample_id:
        out[SAMPLE_ID] = np.concatenate(ids)
        pnn.append(SAMPLE_ID)
        pns.append(SAMPLE_ID)

    spill = None
    if not compensated:
        spills = {_spill_for(s, shared) for s in good}
        if len(spills) == 1:
            spill = spills.pop()
        elif spills - {None}:
            raise ValueError(
                "These samples have different spillover matrices, so their "
                "uncompensated values cannot share one file. Concatenate "
                "them compensated instead.")

    path = Path(path)
    kw = sample_keywords(good[0], {
        "FIL": path.name,
        "COM": f"FlowPy: {len(rep.rows)} samples concatenated"
               + ("" if compensated else " (uncompensated)"),
        "FLOWPY_CONCAT": "; ".join(f"{r.sample_id}={r.sample}"
                                   for r in rep.rows),
        "FLOWPY_POPULATION": population,
    })
    ranges = channel_ranges(good[0], shared)
    if add_sample_id:
        # So a reader's default display range doesn't put sample 1 and
        # sample 12 in the same pixel at the bottom of the axis.
        ranges[SAMPLE_ID] = str(len(rep.rows) + 1)
    kw.update(_pnr_keywords(ranges, list(out.columns)))

    rep.n_events = write_fcs(path, out, pnn=pnn, pns=pns, keywords=kw,
                             spill=spill)
    rep.path = str(path)
    rep.channels = list(out.columns)
    return rep
