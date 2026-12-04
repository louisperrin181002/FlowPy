"""Calculating a compensation matrix from single-stain controls.

Two panes: on the left what to measure — which tube is which control,
which channel each one stains, which channels the matrix should cover —
and on the right what was measured. Pressing Calculate fills the right
pane and leaves the left one alone, so a control whose primary channel
was guessed wrong can be corrected and the calculation repeated without
starting again.

The right pane is the point of the dialog. A spillover matrix is a
plausible-looking grid of numbers whatever it is built from, so the per-
control table beside it says how many events each row was measured on,
how far apart the stained and unstained cells were, and which channel
each dye spills into most — the three things that say whether the grid
means anything. See core.comp_controls for the method.
"""

from __future__ import annotations


from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
    QDialogButtonBox, QWidget, QSplitter, QPlainTextEdit, QAbstractItemView,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor

from ..core import comp_controls as cc
from .analysis_dialogs import ChannelChecklist, run_busy
from .errors import show_error

ROLE_IGNORE = "Ignore"
ROLE_UNSTAINED = "Unstained control"
ROLE_SINGLE = "Single stain"
ROLES = [ROLE_IGNORE, ROLE_UNSTAINED, ROLE_SINGLE]

#: Spillover above this is shaded: not an error, just where the matrix
#: is doing real work and is worth a look.
_NOTABLE = 0.05


def _guess_role(name: str) -> str:
    """A first guess from the tube's name, always correctable."""
    low = name.lower()
    if "unstain" in low:
        return ROLE_UNSTAINED
    if any(t in low for t in ("single", "control", "ctrl", "comp", "bead")):
        return ROLE_SINGLE
    return ROLE_IGNORE


class CompControlsDialog(QDialog):
    """Assign controls, calculate, review, apply."""

    def __init__(self, samples, current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compensation from Single-Stain Controls")
        self.resize(1040, 640)
        self._samples = samples
        self._report: cc.CompReport | None = None

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Each single-stain control gives one row of the spillover "
            "matrix: the stained and unstained cells <b>of that same tube</b> "
            "are separated automatically, and the spillover is the ratio of "
            "the difference between their medians."))

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_setup())
        split.addWidget(self._build_results())
        split.setSizes([460, 580])
        lay.addWidget(split, 1)

        row = QHBoxLayout()
        self._calc = QPushButton("Calculate")
        self._calc.setObjectName("Primary")
        self._calc.clicked.connect(self._calculate)
        row.addWidget(self._calc)
        row.addStretch()
        lay.addLayout(row)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        self._ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Apply to Samples…")
        self._ok.setEnabled(False)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self._channels_changed()

    # ------------------------------------------------------------------
    # Left: what to measure
    # ------------------------------------------------------------------

    def _build_setup(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 8, 0)

        lay.addWidget(QLabel("<b>Controls</b>"))
        self._table = QTableWidget(len(self._samples), 3)
        self._table.setHorizontalHeaderLabels(
            ["Tube", "Role", "Stains which channel"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self._roles, self._primaries = [], []
        for r, s in enumerate(self._samples):
            it = QTableWidgetItem(" " + s.name)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self._table.setItem(r, 0, it)
            role = QComboBox()
            role.addItems(ROLES)
            role.setCurrentText(_guess_role(s.name))
            role.currentTextChanged.connect(
                lambda _t, row=r: self._role_changed(row))
            self._table.setCellWidget(r, 1, role)
            primary = QComboBox()
            self._table.setCellWidget(r, 2, primary)
            self._roles.append(role)
            self._primaries.append(primary)
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self._table, 2)

        hint = QLabel(
            "An unstained control is optional: it is used only for a tube "
            "with no unstained cells of its own, such as fully stained "
            "beads.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b;")
        lay.addWidget(hint)

        lay.addWidget(QLabel("<b>Channels the matrix covers</b>"))
        chans = self._common_channels()
        fl = [c for c in chans
              if any(c in s.fluorescence for s in self._samples)]
        self._chan_list = ChannelChecklist(chans, fl or chans)
        self._chan_list.itemChanged.connect(
            lambda *_: self._channels_changed())
        lay.addWidget(self._chan_list, 1)

        form = QFormLayout()
        self._pop = QComboBox()
        self._pop.addItems(self._populations())
        form.addRow("Measure in:", self._pop)
        pop_hint = QLabel(
            "Gate your controls to single live cells first if you can — "
            "debris and doublets pull both medians about.")
        pop_hint.setWordWrap(True)
        pop_hint.setStyleSheet("color: #64748b;")
        form.addRow("", pop_hint)
        lay.addLayout(form)
        return w

    def _common_channels(self) -> list[str]:
        if not self._samples:
            return []
        return [c for c in self._samples[0].channels
                if all(c in s.channels for s in self._samples[1:])]

    def _populations(self) -> list[str]:
        from ..core.protocol import population_path, _bfs
        out = ["All Events"]
        for s in self._samples:
            for g in _bfs(s.gates):
                p = population_path(g)
                if p not in out:
                    out.append(p)
        return out

    def _role_changed(self, row: int):
        self._primaries[row].setEnabled(
            self._roles[row].currentText() == ROLE_SINGLE)

    def _channels_changed(self):
        """Refill every primary-channel box from the ticked channels, and
        pre-select the one each control most likely stains."""
        chans = self._chan_list.checked()
        for row, (s, box) in enumerate(zip(self._samples, self._primaries)):
            was = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(chans)
            if was in chans:
                box.setCurrentText(was)
            elif chans and self._roles[row].currentText() == ROLE_SINGLE:
                # Guessing needs the events; a sample still being read
                # falls back to the first channel and can be corrected.
                try:
                    box.setCurrentText(cc.suggest_primary(s, chans))
                except Exception:
                    pass
            box.blockSignals(False)
            self._role_changed(row)

    # ------------------------------------------------------------------
    # Right: what was measured
    # ------------------------------------------------------------------

    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 0, 0, 0)

        lay.addWidget(QLabel("<b>Spillover matrix</b>  "
                             "<span style='color:#64748b;'>rows: the dye — "
                             "columns: the detector it is seen in</span>"))
        self._matrix = QTableWidget(0, 0)
        self._matrix.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self._matrix, 2)

        lay.addWidget(QLabel("<b>Each control</b>"))
        self._controls = QTableWidget(0, 6)
        self._controls.setHorizontalHeaderLabels(
            ["Tube", "Channel", "Negative", "Positive", "Separation",
             "Spills most into"])
        self._controls.verticalHeader().setVisible(False)
        self._controls.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self._controls.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self._controls, 1)

        self._notes = QPlainTextEdit()
        self._notes.setReadOnly(True)
        self._notes.setPlaceholderText(
            "Press Calculate. Anything worth questioning about the result "
            "is reported here.")
        self._notes.setMaximumHeight(120)
        lay.addWidget(self._notes)
        return w

    # ------------------------------------------------------------------

    def _collect(self) -> tuple[list[tuple], object, list[str]]:
        controls, unstained = [], None
        for s, role, primary in zip(self._samples, self._roles,
                                    self._primaries):
            r = role.currentText()
            if r == ROLE_UNSTAINED:
                if unstained is not None:
                    raise ValueError("Mark only one unstained control.")
                unstained = s
            elif r == ROLE_SINGLE:
                if not primary.currentText():
                    raise ValueError(f"{s.name}: choose the channel it "
                                     f"stains.")
                controls.append((s, primary.currentText()))
        channels = self._chan_list.checked()
        if not controls:
            raise ValueError("Mark at least one single-stain control.")
        if not channels:
            raise ValueError("Tick the channels the matrix should cover.")
        return controls, unstained, channels

    def _calculate(self):
        try:
            controls, unstained, channels = self._collect()
        except ValueError as exc:
            QMessageBox.warning(self, "Compensation from Controls", str(exc))
            return
        population = self._pop.currentText()

        def work():
            return cc.matrix_from_controls(controls, channels,
                                           unstained=unstained,
                                           population=population)
        try:
            report = run_busy(self, "Measuring the controls…", work)
        except Exception as exc:
            show_error(self, "Compensation from Controls", exc)
            return
        self._report = report
        self._show_matrix(report)
        self._show_controls(report)
        self._show_notes(report)
        self._ok.setEnabled(report.matrix is not None)

    def _show_matrix(self, report: cc.CompReport):
        m = report.matrix
        chans = m.channels
        n = len(chans)
        self._matrix.setRowCount(n)
        self._matrix.setColumnCount(n)
        self._matrix.setHorizontalHeaderLabels(chans)
        self._matrix.setVerticalHeaderLabels(chans)
        measured = {c.channel for c in report.controls if c.separation > 0}
        for r in range(n):
            for c in range(n):
                v = m.matrix[r, c]
                it = QTableWidgetItem("1" if r == c else f"{v:.4f}")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if r == c:
                    it.setForeground(QBrush(QColor("#94a3b8")))
                elif chans[r] not in measured:
                    # No control for this dye: the row is identity
                    # because nothing was measured, not because the dye
                    # was found not to spill.
                    it.setForeground(QBrush(QColor("#64748b")))
                    it.setToolTip(f"No control for {chans[r]} — "
                                  f"not measured")
                elif v >= _NOTABLE:
                    it.setBackground(QBrush(QColor("#1e3a5f")))
                self._matrix.setItem(r, c, it)
        self._matrix.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)

    def _show_controls(self, report: cc.CompReport):
        self._controls.setRowCount(len(report.controls))
        for r, c in enumerate(report.controls):
            skipped = bool(c.warnings and c.separation <= 0)
            cells = [
                c.sample, c.channel, f"{c.n_neg:,}", f"{c.n_pos:,}",
                "—" if skipped else f"{c.separation:,.0f}",
                "—" if skipped else f"{c.max_into}  {c.max_spill:.1%}",
            ]
            for col, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if col >= 2:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if skipped:
                    it.setForeground(QBrush(QColor("#ef4444")))
                if c.warnings:
                    it.setToolTip("; ".join(c.warnings))
                self._controls.setItem(r, col, it)

    def _show_notes(self, report: cc.CompReport):
        lines = []
        for c in report.controls:
            for w in c.warnings:
                lines.append(f"{c.sample}: {w}")
        for w in report.warnings:
            if w not in lines:
                lines.append(w)
        if not lines:
            n = sum(1 for c in report.controls if c.separation > 0)
            lines = [f"{n} control(s) measured, nothing to report."]
        self._notes.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------

    def matrix(self):
        """The calculated matrix. Call after exec() == Accepted."""
        return self._report.matrix if self._report else None

    def report(self) -> cc.CompReport | None:
        return self._report


class ApplyMatrixDialog(QDialog):
    """Tick the samples the calculated matrix should be applied to.

    The controls themselves are offered too, and ticked: compensating a
    single-stain control is how you check the matrix — its spillover
    should collapse onto the other channels' baselines.
    """

    def __init__(self, samples, matrix, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Apply Compensation")
        self.resize(460, 480)
        self._samples = samples
        from PyQt6.QtWidgets import QListWidget, QListWidgetItem
        lay = QVBoxLayout(self)
        info = QLabel(
            f"Apply the {len(matrix.channels)}-channel matrix to the ticked "
            "samples.<br><span style='color:#64748b;'>This replaces whatever "
            "compensation they have now, including the matrix their file "
            "came with. Gate masks are recomputed, because the event values "
            "themselves change.</span>")
        info.setWordWrap(True)
        lay.addWidget(info)

        self._list = QListWidget()
        for i, s in enumerate(samples):
            missing = [c for c in matrix.channels if c not in s.channels]
            it = QListWidgetItem(s.name)
            it.setData(Qt.ItemDataRole.UserRole, i)
            if len(missing) == len(matrix.channels):
                # Not one of the matrix's channels: there is nothing here
                # to compensate, so the row is disabled rather than
                # merely unticked (Select all would otherwise arm it).
                it.setText(f"{s.name}   — none of these channels")
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                it.setCheckState(Qt.CheckState.Unchecked)
            else:
                if missing:
                    it.setText(f"{s.name}   — missing "
                               f"{', '.join(missing[:3])}"
                               + (f" +{len(missing) - 3}"
                                  if len(missing) > 3 else ""))
                    it.setToolTip("The channels it does have are "
                                  "compensated; the others are left alone.")
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked)
            self._list.addItem(it)
        lay.addWidget(self._list, 1)

        row = QHBoxLayout()
        for text, state in (("Select all", Qt.CheckState.Checked),
                            ("Select none", Qt.CheckState.Unchecked)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c, st=state: self._set_all(st))
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Apply")
        ok.setObjectName("Primary")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _set_all(self, state):
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it.flags() & Qt.ItemFlag.ItemIsEnabled:
                it.setCheckState(state)

    def selected_samples(self):
        return [self._samples[self._list.item(i).data(Qt.ItemDataRole.UserRole)]
                for i in range(self._list.count())
                if self._list.item(i).checkState() == Qt.CheckState.Checked]
