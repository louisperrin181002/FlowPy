"""Writing FCS files out: gated populations as new files, and several
samples concatenated into one.

Both dialogs are built the same way — checkable lists on the left of
what to include, a live summary underneath saying what will be written,
and one decision that deserves more care than its single line of UI
suggests: whether the values written are compensated. See
core.fcs_writer for why that matters.
"""

from __future__ import annotations
from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QLineEdit, QCheckBox, QComboBox, QSpinBox, QFileDialog, QMessageBox,
    QDialogButtonBox, QWidget, QProgressDialog, QApplication,
    QPlainTextEdit,
)
from PyQt6.QtCore import Qt, QTimer, QSettings

from ..core import fcs_writer
from ..core.protocol import population_path, _bfs
# The same checkable list, "All / None" row and section heading the data
# export uses; one definition so the three export dialogs look alike.
from .export_dialog import _CheckList, _all_none, _section
from .errors import show_error

#: The two ways event values can be written, and what each means.
COMP_AS_SHOWN = "Compensated — as FlowPy shows them"
COMP_RAW = "Uncompensated — with the spillover matrix attached"
COMP_CHOICES = [COMP_AS_SHOWN, COMP_RAW]

_COMP_HELP = {
    COMP_AS_SHOWN:
        "The values you have been looking at and gating on. No spillover "
        "keyword is written, so nothing compensates them a second time.",
    COMP_RAW:
        "The values as the cytometer recorded them, with this sample's "
        "spillover matrix in the file — FlowJo and FlowKit will then "
        "compensate them themselves.",
}

_SETTINGS = "fcs_export/"


def _populations(samples, current=None) -> list[str]:
    """Population paths across all samples, the current sample's first."""
    order = ([current] if current is not None else []) + \
        [s for s in samples if s is not current]
    out = ["All Events"]
    for s in order:
        for g in _bfs(s.gates):
            p = population_path(g)
            if p not in out:
                out.append(p)
    return out


def _channels(samples) -> list[str]:
    out = []
    for s in samples:
        for ch in s.channels:
            if ch not in out:
                out.append(ch)
    return out


def _count(sample, population: str) -> int | None:
    """Events of *population* in *sample*, or None if it has no such
    population (or cannot say yet)."""
    from ..core.protocol import find_population
    try:
        _g, mask = find_population(sample, population)
        return sample.n_events if mask is None else int(mask.sum())
    except Exception:
        # No such population, or its events are not read yet. Either way
        # there is no count to show, and the caller leaves it out of the
        # total rather than guessing one.
        return None


def _search_box(lst: _CheckList, placeholder: str) -> QLineEdit:
    """A filter over a checkable list: hides rows that don't match.

    Hiding rather than removing, so a channel that is ticked and then
    filtered out of sight is still ticked when the export runs.
    """
    box = QLineEdit()
    box.setPlaceholderText(placeholder)
    box.setClearButtonEnabled(True)

    def apply(text: str):
        t = text.strip().lower()
        for i in range(lst.count()):
            it = lst.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())
    box.textChanged.connect(apply)
    return box


def _progress_callback(dlg: QProgressDialog):
    """A progress function for the core, driving *dlg*; returns False
    once the user presses Cancel, which stops the writing."""
    def cb(fraction: float, label: str) -> bool:
        dlg.setValue(min(99, int(fraction * 100)))
        dlg.setLabelText(label)
        # The writing happens on the UI thread: without this the
        # progress dialog never repaints and Cancel is never seen.
        QApplication.processEvents()
        return not dlg.wasCanceled()
    return cb


# ---------------------------------------------------------------------------
# Export populations as FCS
# ---------------------------------------------------------------------------

class ExportFcsDialog(QDialog):
    """Pick samples × populations × channels; write one FCS file each."""

    def __init__(self, samples, current=None, population: str | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Populations as FCS")
        self.resize(820, 600)
        self._samples = samples
        self._current = current
        self._settings = QSettings("FlowPy", "FlowPy")

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Write the events of a gated population to a new FCS file — one "
            "file per sample and population, readable by FlowJo, FCS Express "
            "or anything else that opens FCS 3.1."))

        lists = QHBoxLayout()
        lists.setSpacing(14)

        # Samples
        col = QVBoxLayout()
        col.addWidget(_section("Samples"))
        self._samples_list = _CheckList()
        self._samples_list.fill([s.name for s in samples],
                                {s.name for s in samples})
        col.addWidget(self._samples_list, 1)
        col.addLayout(_all_none(self._samples_list))
        lists.addLayout(col, 1)

        # Populations
        col = QVBoxLayout()
        col.addWidget(_section("Populations"))
        self._pops_list = _CheckList()
        pops = _populations(samples, current)
        # The population being looked at, which is almost always the one
        # wanted; "All Events" when the caller named none.
        default = population if population in pops else "All Events"
        self._pops_list.fill(pops, {default})
        col.addWidget(self._pops_list, 1)
        col.addLayout(_all_none(self._pops_list))
        lists.addLayout(col, 1)

        # Channels
        col = QVBoxLayout()
        col.addWidget(_section("Channels"))
        chans = _channels(samples)
        self._chan_list = _CheckList()
        self._chan_list.fill(chans, set(chans))
        col.addWidget(_search_box(self._chan_list, "Search channels…"))
        col.addWidget(self._chan_list, 1)
        col.addLayout(_all_none(self._chan_list, visible_only=True))
        lists.addLayout(col, 1)

        lay.addLayout(lists, 1)

        form = QFormLayout()
        self._comp = QComboBox()
        self._comp.addItems(COMP_CHOICES)
        self._comp.currentTextChanged.connect(self._on_comp)
        form.addRow("Event values:", self._comp)
        self._comp_help = QLabel()
        self._comp_help.setWordWrap(True)
        self._comp_help.setStyleSheet("color: #64748b;")
        form.addRow("", self._comp_help)

        folder_row = QHBoxLayout()
        self._folder = QLineEdit(self._settings.value(
            _SETTINGS + "folder", str(Path.home() / "Documents")))
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_folder)
        folder_row.addWidget(self._folder, 1)
        folder_row.addWidget(browse)
        w = QWidget()
        w.setLayout(folder_row)
        form.addRow("Save into:", w)

        self._template = QLineEdit(self._settings.value(
            _SETTINGS + "template", "{sample}_{population}"))
        self._template.setToolTip(
            "{sample} and {population} are filled in; .fcs is added.")
        form.addRow("File names:", self._template)
        lay.addLayout(form)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        lay.addWidget(self._summary)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        self._ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Export")
        self._ok.setObjectName("Primary")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._refresh)
        for lst in (self._samples_list, self._pops_list, self._chan_list):
            lst.itemChanged.connect(lambda *_: self._timer.start())
        self._on_comp(self._comp.currentText())
        self._refresh()

    # ------------------------------------------------------------------

    def _on_comp(self, text: str):
        self._comp_help.setText(_COMP_HELP.get(text, ""))

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Save the FCS files into",
                                             self._folder.text())
        if d:
            self._folder.setText(d)

    def _chosen_samples(self):
        names = set(self._samples_list.checked())
        return [s for s in self._samples if s.name in names]

    def _refresh(self):
        """Say how many files and events will be written, or what is
        still missing — an empty preview should never be a mystery."""
        samples = self._chosen_samples()
        pops = self._pops_list.checked()
        chans = self._chan_list.checked()
        missing = ("a sample" if not samples else
                   "a population" if not pops else
                   "a channel" if not chans else "")
        if missing:
            self._summary.setText(f"Tick {missing} to export.")
            self._ok.setEnabled(False)
            return
        files = events = empty = 0
        for s in samples:
            for p in pops:
                n = _count(s, p)
                if n is None:
                    continue
                if n == 0:
                    empty += 1
                    continue
                files += 1
                events += n
        self._ok.setEnabled(files > 0)
        if not files:
            self._summary.setText(
                "Nothing to write: none of the ticked samples has events in "
                "the ticked populations.")
            return
        self._summary.setText(
            f"<b>{files} file(s)</b>, {events:,} events, "
            f"{len(chans)} channels each."
            + (f" {empty} empty population(s) will be skipped — an FCS file "
               f"with no events is invalid." if empty else ""))

    def _accept(self):
        folder = self._folder.text().strip()
        if not folder:
            QMessageBox.warning(self, "Export Populations",
                                "Choose a folder to save into.")
            return
        tpl = self._template.text().strip() or "{sample}_{population}"
        try:
            tpl.format(sample="a", population="b")
        except (KeyError, IndexError, ValueError):
            QMessageBox.warning(
                self, "Export Populations",
                "The file name pattern may only use {sample} and "
                "{population}.")
            return
        self._settings.setValue(_SETTINGS + "folder", folder)
        self._settings.setValue(_SETTINGS + "template", tpl)
        self._result = dict(
            samples=self._chosen_samples(),
            populations=self._pops_list.checked(),
            channels=self._chan_list.checked(),
            compensated=self._comp.currentText() == COMP_AS_SHOWN,
            out_dir=folder, template=tpl)
        self.accept()

    def params(self) -> dict:
        return self._result


# ---------------------------------------------------------------------------
# Concatenate
# ---------------------------------------------------------------------------

class ConcatDialog(QDialog):
    """Pick samples, a population and a per-sample event cap; write one
    file holding them all."""

    def __init__(self, samples, current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Concatenate Samples")
        self.resize(760, 600)
        self._samples = samples
        self._settings = QSettings("FlowPy", "FlowPy")

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Write one FCS file holding the events of several samples, with "
            "a <b>SampleID</b> channel numbering them — so a UMAP or a "
            "FlowSOM clustering can be computed across the whole experiment "
            "at once, and coloured or gated back into single samples "
            "afterwards."))

        lists = QHBoxLayout()
        lists.setSpacing(14)

        col = QVBoxLayout()
        col.addWidget(_section("Samples  (numbered in this order)"))
        self._samples_list = _CheckList()
        self._samples_list.fill([s.name for s in samples],
                                {s.name for s in samples})
        col.addWidget(self._samples_list, 1)
        col.addLayout(_all_none(self._samples_list))
        lists.addLayout(col, 1)

        col = QVBoxLayout()
        col.addWidget(_section("Channels  (shared by every sample)"))
        self._chan_list = _CheckList()
        col.addWidget(_search_box(self._chan_list, "Search channels…"))
        col.addWidget(self._chan_list, 1)
        col.addLayout(_all_none(self._chan_list, visible_only=True))
        self._dropped = QLabel()
        self._dropped.setWordWrap(True)
        self._dropped.setStyleSheet("color: #64748b;")
        col.addWidget(self._dropped)
        lists.addLayout(col, 1)

        lay.addLayout(lists, 1)

        form = QFormLayout()
        self._pop = QComboBox()
        self._pop.addItems(_populations(samples, current))
        self._pop.currentTextChanged.connect(lambda *_: self._timer.start())
        form.addRow("Population:", self._pop)

        cap_row = QHBoxLayout()
        self._cap_on = QCheckBox("At most")
        self._cap = QSpinBox()
        self._cap.setRange(100, 100_000_000)
        self._cap.setSingleStep(1000)
        self._cap.setGroupSeparatorShown(True)
        self._cap.setValue(int(self._settings.value(_SETTINGS + "cap", 10000)))
        self._cap.setEnabled(False)
        self._cap_on.toggled.connect(self._cap.setEnabled)
        self._cap_on.toggled.connect(lambda *_: self._timer.start())
        self._cap.valueChanged.connect(lambda *_: self._timer.start())
        cap_row.addWidget(self._cap_on)
        cap_row.addWidget(self._cap)
        cap_row.addWidget(QLabel("events from each sample"))
        cap_row.addStretch()
        w = QWidget()
        w.setLayout(cap_row)
        form.addRow("Events:", w)
        hint = QLabel(
            "Taken at random, without replacement. Worth capping before "
            "clustering: otherwise one sample with ten times the events "
            "contributes ten times the cells, and the clusters describe "
            "that sample.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b;")
        form.addRow("", hint)

        self._sample_id = QCheckBox("Add the SampleID channel")
        self._sample_id.setChecked(True)
        form.addRow("", self._sample_id)

        self._comp = QComboBox()
        self._comp.addItems(COMP_CHOICES)
        form.addRow("Event values:", self._comp)

        path_row = QHBoxLayout()
        self._path = QLineEdit(str(Path(self._settings.value(
            _SETTINGS + "folder", str(Path.home() / "Documents")))
            / "concatenated.fcs"))
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_path)
        path_row.addWidget(self._path, 1)
        path_row.addWidget(browse)
        w = QWidget()
        w.setLayout(path_row)
        form.addRow("Save as:", w)

        self._open_after = QCheckBox("Open it in this workspace afterwards")
        self._open_after.setChecked(True)
        form.addRow("", self._open_after)
        lay.addLayout(form)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        lay.addWidget(self._summary)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        self._ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Concatenate")
        self._ok.setObjectName("Primary")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._refresh)
        self._samples_list.itemChanged.connect(self._on_samples_changed)
        self._chan_list.itemChanged.connect(lambda *_: self._timer.start())
        self._on_samples_changed()

    # ------------------------------------------------------------------

    def _chosen_samples(self):
        names = set(self._samples_list.checked())
        return [s for s in self._samples if s.name in names]

    def _on_samples_changed(self, *_):
        """The channel list depends on which samples are ticked: only the
        ones they all have can be written."""
        chosen = self._chosen_samples()
        shared = fcs_writer.common_channels(chosen) if chosen else []
        keep = set(self._chan_list.checked()) or set(shared)
        self._chan_list.fill(shared, {c for c in shared if c in keep}
                             or set(shared))
        all_seen = {c for s in chosen for c in s.channels}
        extra = sorted(c for c in all_seen if c not in shared)
        self._dropped.setText(
            f"Not in every sample, so left out: {', '.join(extra[:8])}"
            + (f" and {len(extra) - 8} more" if len(extra) > 8 else "")
            if extra else "")
        self._refresh()

    def _choose_path(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the concatenated file", self._path.text(),
            "FCS files (*.fcs)")
        if path:
            self._path.setText(path)

    def _refresh(self):
        chosen = self._chosen_samples()
        chans = self._chan_list.checked()
        pop = self._pop.currentText()
        if len(chosen) < 2:
            self._summary.setText("Tick at least two samples.")
            self._ok.setEnabled(False)
            return
        if not chans:
            self._summary.setText("Tick at least one channel.")
            self._ok.setEnabled(False)
            return
        cap = self._cap.value() if self._cap_on.isChecked() else None
        total = kept = 0
        for s in chosen:
            n = _count(s, pop)
            if n is None:
                continue
            total += n
            kept += n if cap is None else min(n, cap)
        self._ok.setEnabled(kept > 0)
        if not kept:
            self._summary.setText(
                f"No events: none of these samples has '{pop}'.")
            return
        n_ch = len(chans) + (1 if self._sample_id.isChecked() else 0)
        self._summary.setText(
            f"<b>{kept:,} events</b> from {len(chosen)} samples × {n_ch} "
            f"channels ≈ {kept * n_ch * 4 / 1e6:.0f} MB"
            + (f" (capped from {total:,})" if cap and kept < total else ""))

    def _accept(self):
        path = self._path.text().strip()
        if not path:
            QMessageBox.warning(self, "Concatenate",
                                "Choose where to save the file.")
            return
        if not path.lower().endswith(".fcs"):
            path += ".fcs"
        self._settings.setValue(_SETTINGS + "folder", str(Path(path).parent))
        self._settings.setValue(_SETTINGS + "cap", self._cap.value())
        self._result = dict(
            samples=self._chosen_samples(),
            channels=self._chan_list.checked(),
            population=self._pop.currentText(),
            per_sample=self._cap.value() if self._cap_on.isChecked() else None,
            add_sample_id=self._sample_id.isChecked(),
            compensated=self._comp.currentText() == COMP_AS_SHOWN,
            path=path, open_after=self._open_after.isChecked())
        self.accept()

    def params(self) -> dict:
        return self._result


# ---------------------------------------------------------------------------
# What happened
# ---------------------------------------------------------------------------

class WroteFilesDialog(QDialog):
    """What was written, and what was skipped and why."""

    def __init__(self, title: str, summary: str, lines: list[str],
                 skipped: list[str], folder: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 440)
        lay = QVBoxLayout(self)
        head = QLabel(summary)
        head.setWordWrap(True)
        lay.addWidget(head)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        body = list(lines)
        if skipped:
            body += ["", f"Skipped ({len(skipped)}):"] + \
                [f"  {s}" for s in skipped]
        text.setPlainText("\n".join(body))
        lay.addWidget(text, 1)
        row = QHBoxLayout()
        if folder:
            show = QPushButton("Show in Finder")
            show.clicked.connect(lambda: _reveal(folder))
            row.addWidget(show)
        row.addStretch()
        close = QPushButton("Close")
        close.setObjectName("Primary")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)


def _reveal(path: str):
    """Show *path* in the system file manager."""
    import subprocess
    import sys
    p = Path(path)
    try:
        if sys.platform == "darwin":
            # -R selects the file in its folder; a folder just opens.
            subprocess.Popen(["open", "-R", str(p)] if p.is_file()
                             else ["open", str(p)])
        elif sys.platform.startswith("win"):
            subprocess.Popen(["explorer", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent if p.is_file() else p)])
    except Exception:
        pass
