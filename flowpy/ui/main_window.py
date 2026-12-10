"""FlowPy — Main application window."""

# ---------------------------------------------------------------------------
# HOW THE WINDOW IS PUT TOGETHER
# ---------------------------------------------------------------------------
# One window is one workspace: a list of samples, each carrying its own
# gates, masks and undo stack. Several windows may be open at once, which
# is why _WINDOWS exists and why the session files below are numbered.
#
# The widgets and what they are fed:
#
#   SampleList     the samples; emits the one that was clicked
#   PlotWidget     the plot and the gate-drawing tools
#   GateTreeWidget the gating hierarchy with its counts
#   StatisticsWidget / GroupPlotWidget / LayoutEditor   the other tabs
#
# State lives on the *sample*, not on the window:
#
#   sample.gates        its gating tree
#   sample.gate_masks   {gate_id: boolean mask}, cached per sample
#   sample.undo_stack   snapshots of the tree, per sample
#
# The window's _root_gates and _gate_masks are properties that proxy
# through to the current sample, so switching sample switches all of it
# at once and nothing has to be copied.
#
# THE ONE RULE: every change to a gate goes through _checkpoint() first,
# then ends at _gates_changed(). That is what makes undo reliable and
# what keeps the tree, the masks, the plot and the statistics in step —
# see the "Changing gates" section, which exists solely to funnel them.
#
# Events are never read on the GUI thread. Samples open from their
# headers instantly; SampleLoader reads the events behind the scenes and
# anything needing them calls wait_for() first.
# ---------------------------------------------------------------------------

from __future__ import annotations
import json
import numpy as np
from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QToolBar,
    QFileDialog, QMessageBox, QStatusBar, QDockWidget, QTabWidget,
    QMenuBar, QMenu, QApplication, QDialog, QInputDialog, QToolButton,
    QFormLayout, QDoubleSpinBox, QDialogButtonBox, QProgressDialog,
)
from PyQt6.QtCore import Qt, QSettings, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QColor, QIcon, QDesktopServices

from .plot_widget import PlotWidget
from .gate_tree_widget import GateTreeWidget, _bfs
from .statistics_widget import StatisticsWidget
from .compensation_dialog import CompensationDialog
from .layout_editor import LayoutEditor
from .export_dialog import ExportDataDialog
from .derived_dialog import DerivedParameterDialog
from .sample_list import SampleList
from .sample_loader import SampleLoader
from .plate_dialog import PlateDialog
from .widgets import install_combo_fitter
from .metadata_dialog import MetadataDialog
from .group_plot import GroupPlotWidget
from ..core import groups as groups_core
from .batch_dialogs import (
    ApplyProtocolDialog, BatchStatisticsDialog, ExchangeReportDialog,
    PasteGatesDialog,
)
from .gate_editor import EditGateDialog, BooleanGateDialog
from .fcs_io_dialogs import (
    ExportFcsDialog, ConcatDialog, WroteFilesDialog, _progress_callback,
)
from .comp_controls_dialog import CompControlsDialog, ApplyMatrixDialog
from . import analysis_dialogs as adlg
from . import theme

from ..core.sample import Sample
from ..core.gates import (
    Gate, EllipseGate, RangeGate, BooleanGate, next_gate_color,
    can_refit, refit, refit_error,
)
from ..core import protocol, analysis, fcs_writer
from .errors import show_error

#: Snapshots kept per sample. Each is the gate tree as plain data, not
#: the events, so this is cheap even on a large file.
UNDO_LIMIT = 50
WORKSPACE_FILTER = "FlowPy Workspace (*.fpw)"

# Until a workspace has been saved under a name, autosave keeps a recovery
# copy of the session here (a regular workspace file)
SESSIONS_DIR = Path.home() / "Documents" / "FlowPy" / "sessions"

# Every open window (each holds its own workspace); kept here so they
# aren't garbage-collected
_WINDOWS: list = []


def open_window(workspace: str | None = None, fcs: list | None = None,
                near=None):
    """A new FlowPy window, optionally opening a workspace or FCS files in
    it. A workspace already open in a window brings that window forward."""
    # Compared resolved, so a symlink, a relative path and a path
    # through /private on macOS are all recognised as the same file —
    # the same workspace open twice in two windows would mean two sets
    # of edits silently overwriting each other on save.
    if workspace:
        target = Path(workspace).resolve()
        for w in _WINDOWS:
            if w._doc_path is not None and w._doc_path.resolve() == target:
                w.show()
                w.raise_()
                w.activateWindow()
                return w
    w = MainWindow()
    # Offset from the window that spawned it, so a new window does not
    # land exactly on top of the old one and look like the same one.
    if near is not None:
        g = near.geometry()
        w.setGeometry(g.translated(30, 30))
    # Shown before loading: a large workspace takes seconds to read, and
    # an empty window that then fills is better than no window at all.
    w.show()
    if workspace:
        w.load_workspace_file(workspace)
    if fcs:
        w.load_fcs_files(fcs)
    return w




def _fresh(sample) -> Sample:
    """A newly loaded copy of *sample*'s file (same compensation)."""
    s = Sample(sample.filepath)
    s.restore_comp_state(sample.comp_state())
    return s


def _cluster_colors(k: int) -> list[str]:
    import matplotlib
    cmap = matplotlib.colormaps["tab20" if k > 10 else "tab10"]
    return [matplotlib.colors.to_hex(cmap(i % cmap.N)) for i in range(k)]


SYNC_LOAD_BYTES = 16 * 2**20   # files this small open at once when clicked


def _file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _speed_note(done_bytes: int, total: int, seconds: float) -> str:
    """'  ·  4.1 of 26 GB  ·  9 MB/s  ·  about 40 min left' for big loads
    (a slow rate means the files are on a slow network share)."""
    if total < 2 * 2**30 or done_bytes == 0 or seconds < 2:
        return ""
    rate = done_bytes / seconds
    left = (total - done_bytes) / rate
    when = (f"about {left / 60:.0f} min left" if left >= 90
            else f"about {left:.0f} s left")
    note = (f"\n{done_bytes / 2**30:.1f} of {total / 2**30:.0f} GB  ·  "
            f"{rate / 2**20:.0f} MB/s  ·  {when}")
    if rate < 40 * 2**20:
        note += ("\nThe network drive is the limit here (a wired "
                 "connection on site is much faster than Wi-Fi or VPN).")
    return note


def _save_biex_params(params: dict) -> None:
    st = QSettings("FlowPy", "FlowPy")
    for k, v in params.items():
        st.setValue(f"biex/{k}", float(v))


def _load_biex_params() -> None:
    """Restore the Biex settings this machine was last using."""
    from ..core import transforms as T
    st = QSettings("FlowPy", "FlowPy")
    kw = {}
    for k in ("negative", "width", "positive", "max_value"):
        v = st.value(f"biex/{k}", None)
        if v is not None:
            try:
                kw[k] = float(v)
            except (TypeError, ValueError):
                pass
    if kw:
        T.set_biex_params(**kw)


class MainWindow(QMainWindow):
    """Top-level application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlowPy — Flow Cytometry Analysis")
        self.resize(1400, 900)
        # Before anything is plotted: a Biex scale set on this machine last
        # time has to be in place, or the first draw would use the defaults
        # and every gate on Biex would be shown in the wrong place until
        # something happened to redraw it.
        _load_biex_params()
        theme.apply_mpl_style()
        app = QApplication.instance()
        if app is not None and not hasattr(app, "_combo_fitter"):
            install_combo_fitter(app)
        self.setStyleSheet(theme.STYLESHEET)

        # Application state
        self._samples: list[Sample] = []
        # Sample metadata columns (values live in sample.annotations)
        self._meta_columns: list[str] = list(groups_core.DEFAULT_COLUMNS)
        self._current_sample: Sample | None = None
        self._selected_gate_id: str | None = None

        # The workspace file this window is editing (None = not saved yet).
        # Autosave writes to it; before it exists, to a recovery session.
        self._doc_path: Path | None = None
        self._dirty = False
        self._session_path: Path | None = None
        self._loading = False
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(self._autosave)

        # Samples open from their headers; their events are read in the
        # background (the one being looked at first)
        self._loader = SampleLoader(self)
        self._waiting_for: Sample | None = None

        self._build_menu()
        self._build_toolbar()
        self._build_central()
        self._build_statusbar()
        self._sample_list.set_busy_check(self._loader.is_busy)
        self._loader.started.connect(self._sample_started)
        self._loader.loaded.connect(self._sample_loaded)

        self._restore_geometry()
        self._update_title()
        _WINDOWS.append(self)

    # Each sample owns its gate tree and masks; these properties expose the
    # current sample's, so the rest of the window doesn't need to care.

    @property
    def _root_gates(self) -> list[Gate]:
        return self._current_sample.gates if self._current_sample else []

    @_root_gates.setter
    def _root_gates(self, roots: list[Gate]):
        if self._current_sample is not None:
            self._current_sample.gates = roots

    @property
    def _gate_masks(self) -> dict[str, np.ndarray]:
        return (self._current_sample.gate_masks if self._current_sample
                else {})

    @_gate_masks.setter
    def _gate_masks(self, masks: dict[str, np.ndarray]):
        if self._current_sample is not None:
            self._current_sample.gate_masks = masks

    # ------------------------------------------------------------------
    # Menu bar
    # ------------------------------------------------------------------

    def _build_menu(self):
        mb = self.menuBar()

        # File
        file_m = mb.addMenu("File")
        self._add_action(file_m, "New Window", lambda: open_window(near=self),
                         QKeySequence.StandardKey.New)
        self._add_action(file_m, "Open Workspace…", self._load_workspace,
                         QKeySequence("Ctrl+Shift+O"))
        self._add_action(file_m, "Clear This Window (new workspace here)",
                         self._new_workspace)
        file_m.addSeparator()
        self._add_action(file_m, "Open FCS…", self._open_fcs,
                         QKeySequence.StandardKey.Open)
        self._add_action(file_m, "Open FCS Folder…", self._open_folder)
        file_m.addSeparator()
        self._add_action(file_m, "Save", self._save_workspace,
                         QKeySequence.StandardKey.Save)
        self._add_action(file_m, "Save As…", self._save_workspace_as,
                         QKeySequence("Ctrl+Shift+S"))
        file_m.addSeparator()
        self._add_action(file_m, "Recover Last Unsaved Session",
                         self._restore_last_session)
        self._add_action(file_m, "Show Recovery Folder",
                         self._show_sessions_folder)
        file_m.addSeparator()
        file_m.addMenu(self._build_export_menu())
        file_m.addSeparator()
        self._add_action(file_m, "Quit", self.close,
                         QKeySequence.StandardKey.Quit)

        # Edit
        edit_m = mb.addMenu("Edit")
        self._undo_act = self._add_action(edit_m, "Undo", self._undo,
                                          QKeySequence.StandardKey.Undo)
        self._redo_act = self._add_action(edit_m, "Redo", self._redo,
                                          QKeySequence("Ctrl+Shift+Z"))
        edit_m.addSeparator()
        self._add_action(edit_m, "Copy Gates", lambda: self._copy_gates(None),
                         QKeySequence("Ctrl+Alt+C"))
        self._add_action(edit_m, "Paste Gates…", lambda: self._paste_gates(None),
                         QKeySequence("Ctrl+Alt+V"))
        edit_m.addSeparator()
        self._add_action(edit_m, "Compensation…", self._open_compensation)
        self._add_action(edit_m, "Calculate Compensation from Controls…",
                         self._comp_from_controls)
        self._add_action(edit_m, "Remove Compensation",
                         self._remove_compensation)

        # Gating protocols / batch
        gate_m = mb.addMenu("Gating")
        self._add_action(gate_m, "Edit Selected Gate…",
                         self._plot_edit_selected)
        self._add_action(gate_m, "New Boolean Gate (AND / OR / NOT)…",
                         self._new_boolean_gate)
        gate_m.addSeparator()
        self._add_action(gate_m, "Apply Gates to Other Samples…",
                         self._apply_gates_to_samples)
        gate_m.addSeparator()
        self._add_action(gate_m, "Save Gating Protocol…",
                         self._save_protocol)
        self._add_action(gate_m, "Load Gating Protocol…",
                         self._load_protocol)
        gate_m.addSeparator()
        self._add_action(gate_m, "Import FlowJo Workspace (.wsp)…",
                         self._import_wsp)
        self._add_action(gate_m, "Import Gating-ML 2.0…",
                         self._import_gatingml)
        self._add_action(gate_m, "Export to FlowJo (.wsp)…",
                         self._export_wsp)
        self._add_action(gate_m, "Export Gating-ML 2.0…",
                         self._export_gatingml)
        self._add_action(gate_m, "Verify Counts with FlowKit…",
                         self._verify_flowkit)
        gate_m.addSeparator()
        self._add_action(gate_m, "Batch Statistics…",
                         self._show_batch_stats)
        self._add_action(gate_m, "Export Data…", self._show_export_data)

        # Analysis
        an_m = mb.addMenu("Analysis")
        self._add_action(an_m, "Sample Metadata (Groups)…",
                         self._edit_metadata, QKeySequence("Ctrl+Shift+M"))
        self._add_action(an_m, "Plate Layout…", self._show_plate,
                         QKeySequence("Ctrl+Shift+P"))
        self._add_action(an_m, "Compare Groups",
                         lambda: self._tabs.setCurrentWidget(self._groups))
        an_m.addSeparator()
        self._add_action(an_m, "Derived Parameters (Ratios, Formulas)…",
                         self._derived_parameters)
        self._add_action(an_m, "Concatenate Samples…",
                         self._concatenate_samples)
        an_m.addSeparator()
        self._add_action(an_m, "UMAP / t-SNE…", self._run_dimred)
        self._add_action(an_m, "Clustering…", self._run_clustering)
        self._add_action(an_m, "Auto Gate on Current Plot…",
                         self._run_auto_gate)
        an_m.addSeparator()
        self._add_action(an_m, "Spectral Unmixing…", self._run_unmixing)

        # View
        view_m = mb.addMenu("View")
        self._add_action(view_m, "Zoom In", lambda: self._plot.zoom(1.5))
        self._add_action(view_m, "Zoom Out", lambda: self._plot.zoom(1 / 1.5))
        self._add_action(view_m, "Fit Plot (Reset Zoom)", self._reset_zoom)
        view_m.addSeparator()
        self._add_action(view_m, "Biex Scale…", self._edit_biex_scale)

        # Help
        help_m = mb.addMenu("Help")
        self._add_action(help_m, "About FlowPy", self._show_about)

    def _edit_biex_scale(self):
        """Adjust the Biex scale: how high it goes and how far below zero.

        FlowJo's own three parameters, under their own names, so a scale
        set to match a FlowJo workspace really does match it. The pair of
        numbers people actually want — the lowest and highest raw value
        the axis can show — cannot be set directly, because the lookup
        table is built from the parameters and not from its ends; so they
        are shown live instead, updating as the parameters move.
        """
        from ..core import transforms as T

        before = T.get_biex_params()
        dlg = QDialog(self)
        dlg.setWindowTitle("Biex scale")
        lay = QVBoxLayout(dlg)
        intro = QLabel(
            "Biex is linear near zero and logarithmic further out. These "
            "are FlowJo's own settings — matching them to a FlowJo "
            "workspace makes the two agree.")
        intro.setWordWrap(True)
        intro.setObjectName("Hint")
        lay.addWidget(intro)

        # The way people actually ask for a scale: the two ends. Offered
        # first, because the four parameters below are what the lookup
        # table is built from and not what anyone wants to think in.
        rng_box = QFormLayout()
        want_lo = QDoubleSpinBox()
        want_lo.setRange(-1e9, 0.0)
        want_lo.setDecimals(0)
        want_lo.setGroupSeparatorShown(True)
        want_lo.setValue(-1000.0)
        want_lo.setToolTip("The most negative value you want to see. "
                           "Biex cannot start above zero.")
        rng_box.addRow("Show from", want_lo)
        want_hi = QDoubleSpinBox()
        want_hi.setRange(10.0, 1e9)
        want_hi.setDecimals(0)
        want_hi.setGroupSeparatorShown(True)
        want_hi.setValue(1e9)
        rng_box.addRow("Show to", want_hi)
        lay.addLayout(rng_box)
        fit_btn = QPushButton("Set the scale to this range")
        fit_btn.setToolTip(
            "Works out the parameters below for you. The result is shown "
            "underneath — it is not always exactly what was asked for.")
        lay.addWidget(fit_btn)

        adv = QLabel("The parameters this range works out to:")
        adv.setObjectName("Hint")
        lay.addWidget(adv)

        form = QFormLayout()
        top = QDoubleSpinBox()
        top.setRange(1.0, 1e9)
        top.setDecimals(0)
        top.setGroupSeparatorShown(True)
        top.setValue(before["max_value"])
        top.setToolTip("Top of the scale — the largest raw value shown.")
        form.addRow("Maximum value", top)

        width = QDoubleSpinBox()
        width.setRange(-10000.0, -0.1)
        width.setDecimals(1)
        width.setValue(before["width"])
        width.setToolTip(
            "FlowJo's width basis. More negative widens the linear region "
            "around zero, which is what lets you see further below zero.")
        form.addRow("Width basis", width)

        extra = QDoubleSpinBox()
        extra.setRange(0.0, 10.0)
        extra.setDecimals(2)
        extra.setValue(before["negative"])
        extra.setToolTip("Extra decades of room below zero.")
        form.addRow("Extra negative decades", extra)

        decades = QDoubleSpinBox()
        decades.setRange(1.0, 10.0)
        decades.setDecimals(3)
        decades.setValue(before["positive"])
        decades.setToolTip("Decades of range above the linear region.")
        form.addRow("Positive decades", decades)
        lay.addLayout(form)

        shows = QLabel()
        shows.setWordWrap(True)
        lay.addWidget(shows)

        def preview():
            T.set_biex_params(max_value=top.value(), width=width.value(),
                              negative=extra.value(),
                              positive=decades.value())
            lo, hi = T.biex_range()
            shows.setText(
                f"<b>This scale shows raw values from {lo:,.0f} to "
                f"{hi:,.0f}.</b><br>Anything below {lo:,.0f} is drawn at "
                "the bottom of the axis and cannot be told apart.")

        for box in (top, width, extra, decades):
            box.valueChanged.connect(preview)

        def fit():
            """Solve for parameters, then show them in the four boxes."""
            T.fit_biex_range(want_lo.value(), want_hi.value())
            p = T.get_biex_params()
            for box, key in ((top, "max_value"), (width, "width"),
                             (extra, "negative"), (decades, "positive")):
                box.blockSignals(True)
                box.setValue(p[key])
                box.blockSignals(False)
            preview()

        fit_btn.clicked.connect(fit)
        preview()

        warn = QLabel(
            "A gate records which scale it was drawn on, not the settings "
            "that scale had at the time — so changing these moves every "
            "gate already drawn on Biex.")
        warn.setWordWrap(True)
        warn.setObjectName("Hint")
        lay.addWidget(warn)

        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults)
        lay.addWidget(bb)

        def restore():
            d = T.BIEX_DEFAULTS
            top.setValue(d["max_value"])
            width.setValue(d["width"])
            extra.setValue(d["negative"])
            decades.setValue(d["positive"])

        bb.button(QDialogButtonBox.StandardButton.RestoreDefaults
                  ).clicked.connect(restore)
        # Enter in a range box should fit, not dismiss the dialog.
        for box in (want_lo, want_hi):
            box.editingFinished.connect(lambda: None)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            preview()                       # whatever is in the boxes now
            _save_biex_params(T.get_biex_params())
            self._recompute_all_masks()     # gates on Biex have moved
            self._plot.refresh()
            lo, hi = T.biex_range()
            self._statusbar.showMessage(
                f"Biex now shows {lo:,.0f} to {hi:,.0f}", 6000)
        else:
            # The preview changed the live scale, so put it back.
            T.set_biex_params(**before)
            self._plot.refresh()

    def _add_action(self, menu: QMenu, label: str, slot,
                    shortcut=None) -> QAction:
        act = QAction(label, self)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    # ------------------------------------------------------------------
    # Toolbar
    # ------------------------------------------------------------------

    def _build_export_menu(self) -> QMenu:
        """One Export menu, shared by the File menu and the toolbar."""
        m = QMenu("Export", self)
        self._add_action(m, "Data — Statistics for All Samples…",
                         self._show_export_data, QKeySequence("Ctrl+E"))
        self._add_action(m, "Figure — Current Tab (PNG, PDF, SVG)…",
                         self._export_figure, QKeySequence("Ctrl+Shift+E"))
        res = m.addMenu("Figure Resolution (PNG)")
        from PyQt6.QtGui import QActionGroup
        grp = QActionGroup(res)
        for d in theme.DPI_CHOICES:
            a = res.addAction(f"{d} dpi" + {300: "", 600: "  (journals)",
                                            1200: "  (line art)"}[d])
            a.setCheckable(True)
            a.setChecked(d == theme.export_dpi())
            a.triggered.connect(lambda _c, d=d: theme.set_export_dpi(d))
            grp.addAction(a)
        res.addSeparator()
        res.addAction("PDF and SVG are vector: sharp at any size").setEnabled(False)
        m.addSeparator()
        self._add_action(m, "Populations as FCS Files…", self._export_fcs)
        self._add_action(m, "This Sample's Statistics Table (CSV)…",
                         self._export_stats)
        self._add_action(m, "FlowJo Workspace (.wsp)…", self._export_wsp)
        self._add_action(m, "Gating-ML 2.0…", self._export_gatingml)
        self._export_menu = m
        return m

    def _export_figure(self):
        """Export what the current tab shows."""
        w = self._tabs.currentWidget()
        if w is self._layout:
            self._layout._export()
        elif w is self._groups:
            self._groups._export_figure()
        else:
            self._plot.export_figure_dialog()

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        brand = QLabel("◆ FlowPy")
        brand.setStyleSheet(f"color: {theme.ACCENT}; font-size: 15px; "
                            "font-weight: 700; padding-right: 14px;")
        tb.addWidget(brand)

        open_act = QAction("＋ Open FCS", self)
        open_act.triggered.connect(self._open_fcs)
        tb.addAction(open_act)
        tb.widgetForAction(open_act).setObjectName("Primary")

        for label, slot, tip in (
                ("Save", self._save_workspace, "Save the workspace (⌘S)"),
                ("Apply Gates to Samples", self._apply_gates_to_samples,
                 "Copy this sample's gates to other samples"),
                ("Metadata", self._edit_metadata,
                 "Groups, conditions… of your samples (⇧⌘M)")):
            act = QAction(label, self)
            act.setToolTip(tip)
            act.triggered.connect(slot)
            tb.addAction(act)
        export_btn = QToolButton()
        export_btn.setText("Export  ▾")
        export_btn.setToolTip("Export data tables, figures, FlowJo / "
                              "Gating-ML files")
        export_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_btn.setStyleSheet("QToolButton::menu-indicator { image: none; "
                                 "width: 0px; }")
        export_btn.setMenu(self._export_menu)
        tb.addWidget(export_btn)

    # ------------------------------------------------------------------
    # Central widget layout
    # ------------------------------------------------------------------

    def _build_central(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 6, 10, 6)
        root_layout.setSpacing(0)

        # Main horizontal splitter: left panel | center plot | (future right)
        h_split = QSplitter(Qt.Orientation.Horizontal)

        # --- Left panel: samples above populations, resizable between ---
        left = QSplitter(Qt.Orientation.Vertical)
        left.setChildrenCollapsible(False)
        left.setMaximumWidth(720)
        left.setMinimumWidth(260)
        top = QWidget()
        left_layout = QVBoxLayout(top)
        left_layout.setContentsMargins(0, 0, 0, 4)
        left_layout.setSpacing(4)

        # Sample list
        sample_hdr = QLabel("SAMPLES")
        sample_hdr.setObjectName("SectionHeader")
        left_layout.addWidget(sample_hdr)

        self._sample_list = SampleList()
        self._sample_list.sample_selected.connect(self._select_sample)
        left_layout.addWidget(self._sample_list, 1)

        btn_row = QHBoxLayout()
        open_btn = QPushButton("＋ Open FCS")
        open_btn.clicked.connect(self._open_fcs)
        btn_row.addWidget(open_btn)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_sample)
        btn_row.addWidget(remove_btn)
        left_layout.addLayout(btn_row)
        left.addWidget(top)

        # Gate tree
        self._gate_tree = GateTreeWidget()
        self._gate_tree.gate_selected.connect(self._on_gate_tree_selected)
        self._gate_tree.gate_delete_requested.connect(self._delete_gate)
        self._gate_tree.gate_rename_requested.connect(self._rename_gate)
        self._gate_tree.gate_edit_requested.connect(self._edit_gate_dialog)
        self._gate_tree.refit_requested.connect(self._refit_gate)
        self._gate_tree.boolean_requested.connect(self._new_boolean_gate)
        self._gate_tree.copy_requested.connect(
            lambda gid: self._copy_gates(gid, whole=not gid))
        self._gate_tree.paste_requested.connect(
            lambda gid: self._paste_gates(gid or ""))
        left.addWidget(self._gate_tree)
        left.setStretchFactor(0, 1)
        left.setStretchFactor(1, 1)
        left.setSizes([380, 420])

        h_split.addWidget(left)

        # --- Center: plot + stats stacked ---
        center = QWidget()
        v_split = QSplitter(Qt.Orientation.Vertical)

        self._plot = PlotWidget()
        self._plot.gates_created.connect(self._on_gates_created)
        self._plot.gates_modified.connect(self._modify_gates)
        self._plot.gate_delete_requested.connect(self._delete_gate)
        self._plot.boolean_requested.connect(self._new_boolean_gate)
        self._plot.population_requested.connect(
            lambda gid: self._gate_tree.select_gate(gid))
        self._plot.add_to_layout.connect(self._on_add_to_layout)
        self._plot.axes_changed.connect(
            lambda ch: self._stats.set_plot_channels(ch))
        v_split.addWidget(self._plot)

        self._stats = StatisticsWidget()
        self._stats.setMaximumHeight(260)
        v_split.addWidget(self._stats)

        self._stats.setMinimumHeight(140)
        v_split.setStretchFactor(0, 3)
        v_split.setStretchFactor(1, 1)
        v_split.setSizes([620, 200])

        self._layout = LayoutEditor()
        self._layout.changed.connect(self._schedule_autosave)

        self._tabs = QTabWidget()
        self._tabs.addTab(v_split, "Gating")
        self._tabs.addTab(self._layout, "Layout")
        self._groups = GroupPlotWidget()
        self._groups.changed.connect(self._schedule_autosave)
        self._groups.edit_metadata.connect(self._edit_metadata)
        self._tabs.addTab(self._groups, "Compare Groups")

        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self._tabs)
        h_split.addWidget(center)

        h_split.setStretchFactor(0, 0)
        h_split.setStretchFactor(1, 1)
        h_split.setSizes([360, 1040])

        root_layout.addWidget(h_split)

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _build_statusbar(self):
        self._statusbar = QStatusBar()
        self.setStatusBar(self._statusbar)
        self._status_sample = QLabel("No sample loaded")
        self._status_gate   = QLabel("")
        self._status_loading = QLabel("")
        self._status_loading.setObjectName("Muted")
        self._statusbar.addWidget(self._status_sample)
        self._statusbar.addPermanentWidget(self._status_loading)
        self._statusbar.addPermanentWidget(self._status_gate)

    # ------------------------------------------------------------------
    # Sample management
    # ------------------------------------------------------------------

    def _add_or_new(self, what: str) -> str | None:
        """Opening FCS files while a workspace is open: add them to it, or
        open them in a new window (the open one stays as it is)? Returns
        "add", "new" or None (cancelled)."""
        # An empty window has nothing to protect, so it never asks.
        if not self._samples:
            return "add"
        name = self._doc_path.stem if self._doc_path else "this workspace"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Open FCS")
        box.setText(f"Add {what} to {name}, or open them in a new window?")
        box.setInformativeText("A new window starts a separate workspace; "
                               "this one stays open as it is.")
        new_btn = box.addButton("New Window",
                                QMessageBox.ButtonRole.AcceptRole)
        add_btn = box.addButton(f"Add to {name}",
                                QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        # New Window is the default: adding merges two sets of samples
        # into one workspace, which cannot be undone, whereas a new
        # window can simply be closed.
        box.setDefaultButton(new_btn)
        box.exec()
        # Compared by identity, not by text: the "Add to …" label
        # contains the workspace name, so there is no fixed string to
        # match against, and the standard-button enum does not cover
        # these two custom buttons.
        if box.clickedButton() is add_btn:
            return "add"
        if box.clickedButton() is new_btn:
            return "new"
        return None

    def _open_paths(self, paths: list, what: str):
        choice = self._add_or_new(what) if paths else None
        if choice == "add":
            self.load_fcs_files(paths)
        elif choice == "new":
            open_window(fcs=paths, near=self)

    def _open_fcs(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open FCS Files", "",
            "FCS Files (*.fcs);;All Files (*)")
        self._open_paths(paths, f"{len(paths)} file"
                         f"{'s' if len(paths) != 1 else ''}")

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open FCS Folder")
        if folder:
            self._open_paths(sorted(str(p) for p in Path(folder).glob("*")
                                    if p.suffix.lower() == ".fcs"),
                             f"the files of {Path(folder).name}")

    def _read_samples(self, paths: list, title: str = "Opening FCS "
                      "files…", loader=Sample, show_speed: bool = True
                      ) -> tuple[list, list[str]]:
        """Read FCS files, several at a time, with a progress bar (and
        Cancel). No screen updates per file. *loader(item)* builds one
        sample (default: Sample(path)). Returns (sample or None per item,
        error messages)."""
        # Imported here rather than at module level: this is the only
        # method that needs them, and keeping them out of the top of the
        # file takes them off the startup path of every launch.
        from concurrent.futures import ThreadPoolExecutor, wait, \
            FIRST_COMPLETED
        from PyQt6.QtWidgets import QProgressDialog
        n = len(paths)
        out: list = [None] * n
        errors: list[str] = []
        prog = QProgressDialog(title, "Cancel", 0, n, self)
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        # Nothing appears for the first 400 ms, so opening two small
        # files does not flash a progress dialog on and off screen.
        prog.setMinimumDuration(400)
        prog.setAutoClose(True)
        done = 0
        import os
        import time

        def size_of(item):
            try:
                return os.path.getsize(item["filepath"] if isinstance(
                    item, dict) else item)
            except (OSError, TypeError, KeyError):
                return 0
        # Byte totals, so the dialog can report MB/s rather than a file
        # count — files vary hugely in size, and "3 / 50" tells you
        # nothing about how long the remaining 47 will take.
        sizes = [size_of(p) for p in paths] if show_speed else [0] * n
        total, read_bytes, t0 = sum(sizes), 0, time.perf_counter()
        # Four at a time: reading FCS files is I/O- and numpy-bound, so
        # it does parallelise, but more threads than this only compete
        # for the same disk. min(4, n) avoids starting four workers to
        # read one file.
        with ThreadPoolExecutor(max_workers=min(4, n)) as ex:
            # future -> original index, so results can be put back in the
            # order the caller gave regardless of which finishes first.
            futs = {ex.submit(loader, p): i for i, p in enumerate(paths)}
            pending = set(futs)
            while pending:
                # A short timeout rather than waiting outright: the loop
                # has to come back every 50 ms to repaint the dialog and
                # to notice Cancel, even while every file is still being
                # read.
                finished, pending = wait(pending, timeout=0.05,
                                         return_when=FIRST_COMPLETED)
                for f in finished:
                    i = futs[f]
                    try:
                        out[i] = f.result()
                    except Exception as exc:
                        # One unreadable file must not abandon the other
                        # forty-nine: it is collected as a message and
                        # left as None in the results.
                        item = paths[i]
                        name = Path(item["filepath"] if isinstance(item, dict)
                                    else item).name
                        errors.append(f"{name}: {exc}")
                    done += 1
                    read_bytes += sizes[i]
                prog.setValue(done)
                prog.setLabelText(f"{title}  {done} / {n}" + _speed_note(
                    read_bytes, total, time.perf_counter() - t0))
                # The reading happens in threads, but this loop is on the
                # GUI thread; without pumping events by hand the dialog
                # would never repaint and Cancel would never register.
                QApplication.processEvents()
                if prog.wasCanceled():
                    # cancel() only stops files not yet started — a read
                    # already running cannot be interrupted, so the
                    # executor's __exit__ still waits for those.
                    for f in pending:
                        f.cancel()
                    errors.append(f"Cancelled — {n - done} file(s) not "
                                  "opened.")
                    break
        prog.close()
        return out, errors

    def load_fcs_files(self, paths: list[str]) -> list:
        """Open many FCS files at once: read them all (in parallel), then
        update the window once."""
        paths = [str(p) for p in paths]
        if not paths:
            return []
        import time
        t0 = time.perf_counter()
        # headers only (instant); events are read in the background
        # — lazy=True reads just the FCS text segment, so the channel
        # names and event count are known at once and a folder of large
        # files appears in the list immediately instead of after a
        # minute of reading.
        samples, errors = self._read_samples(
            paths, "Opening FCS files…",
            loader=lambda p: Sample(p, lazy=True), show_speed=False)
        loaded = [s for s in samples if s is not None]
        self._samples.extend(loaded)
        self._update_sample_labels()
        if loaded:
            # first= puts the sample about to be displayed at the head of
            # the queue, so the plot can be drawn without waiting for the
            # other forty-nine files to be read.
            self._loader.enqueue(loaded, first=loaded[0])
            self._sample_list.select_sample(loaded[0])
            self._schedule_autosave()
        self._statusbar.showMessage(
            f"Opened {len(loaded)} file(s) in "
            f"{time.perf_counter() - t0:.1f} s"
            + (" — reading their events in the background"
               if self._loader.pending() else ""), 8000)
        if errors:
            # Capped at thirty: pointing a folder-open at the wrong
            # directory can produce hundreds of errors, and a dialog
            # taller than the screen has no usable buttons.
            QMessageBox.warning(self, "Some files were not opened",
                                "\n".join(errors[:30]) +
                                (f"\n… and {len(errors) - 30} more"
                                 if len(errors) > 30 else ""))
        return loaded

    def load_fcs_file(self, filepath: str):
        """Load one FCS file (public API for CLI usage)."""
        try:
            sample = Sample(filepath)
            self._samples.append(sample)
            self._update_sample_labels()
            self._sample_list.select_sample(sample)
            self._status_sample.setText(
                f"Loaded: {sample.name} | "
                f"{sample.n_events:,} events | "
                f"{len(sample.channels)} channels"
            )
            self._schedule_autosave()
            return sample
        except Exception as exc:
            show_error(self, "Error Loading FCS", exc,
                       f"Could not load:\n{filepath}")
            return None

    def _remove_sample(self):
        s = self._sample_list.current_sample()
        if s is None or s not in self._samples:
            return
        self._samples.remove(s)
        self._loader.discard([s])
        self._sample_list.select_sample(None, emit=False)
        self._update_sample_labels()
        self._current_sample = None
        self._selected_gate_id = None
        self._plot.set_sample(None)
        self._stats.set_sample(None)
        self._refresh_after_gate_change()
        self._schedule_autosave()

    def _select_sample(self, sample):
        if sample is None or sample not in self._samples:
            return
        if not sample.is_loaded and not sample.load_error \
                and not self._loader.is_busy(sample) \
                and _file_size(sample.filepath) < SYNC_LOAD_BYTES:
            try:                       # small file: just read it now
                sample.load()
            except IOError:
                pass
        if not sample.is_loaded:
            # show it as soon as its events are read (they go first)
            self._waiting_for = sample
            self._current_sample = None
            self._plot.show_waiting(self._waiting_text(sample))
            self._stats.set_sample(None)
            self._refresh_after_gate_change()
            self._status_sample.setText(
                f"{sample.name} | {sample.n_events:,} events | "
                f"{len(sample.channels)} ch | reading…")
            if sample.load_error:
                # clicking it again tries again (network drives fail
                # for a moment sometimes)
                if getattr(self, "_failed_shown", None) is sample:
                    sample.retry()
                    self._sample_list.refresh_states()
                    self._plot.show_waiting(self._waiting_text(sample))
                else:
                    self._failed_shown = sample
            if not sample.load_error:
                self._loader.prioritize([sample])
            return
        self._waiting_for = None
        self._current_sample = sample
        # Stay on the same population if this sample has it (it does when
        # both got their gates from the same protocol)
        if self._gate_by_id(self._selected_gate_id) is None:
            self._selected_gate_id = None
        self._status_gate.setText("")

        self._plot.set_sample(sample)
        self._stats.set_sample(sample)
        self._refresh_after_gate_change()

        comp_info = ("Compensated" if sample.is_compensated
                     else "No compensation")
        self._status_sample.setText(
            f"{sample.name} | {sample.n_events:,} events | "
            f"{len(sample.channels)} ch | {comp_info}")

    def _waiting_text(self, sample) -> str:
        if sample.load_error:
            return (f"{sample.name} can't be read:\n{sample.load_error}"
                    "\n\nClick it again to try again.")
        size = ""
        try:
            size = f" ({Path(sample.filepath).stat().st_size / 2**20:,.0f} MB)"
        except OSError:
            pass
        ahead = self._loader.pending() - 1
        return (f"Reading {sample.name}{size}…\n\n"
                "It goes first; the other samples are read in the "
                "background" + (f" ({ahead} to go)." if ahead > 0 else "."))

    def _sample_started(self, sample):
        self._sample_list.refresh_states()
        self._status_loading.setText(
            f"Reading samples… {self._loader.pending()} to go")

    def _sample_loaded(self, sample):
        """A sample's events were read in the background."""
        # Arrives on the GUI thread via a Qt signal, so it is safe to
        # touch widgets here even though the reading happened elsewhere.
        self._sample_list.refresh_states()
        left = self._loader.pending()
        if left:
            self._status_loading.setText(f"Reading samples… {left} to go")
        else:
            self._status_loading.setText("")
        # Three tests, all needed: the user may have clicked another
        # sample, removed this one, or changed the selection while it
        # was being read — in each case its arrival must not yank the
        # plot away from whatever they are now looking at.
        if sample is self._waiting_for and sample in self._samples \
                and self._sample_list.current_sample() is sample:
            if sample.load_error:
                self._failed_shown = sample
                self._plot.show_waiting(self._waiting_text(sample))
                self._status_sample.setText(f"{sample.name} | can't be read")
            else:
                self._select_sample(sample)
        self._layout.sample_loaded(sample)
        self._groups.sample_loaded(sample)

    def _ensure_loaded(self, samples, title: str) -> bool:
        """Wait (with progress and Cancel) until *samples* have their
        events. Samples that can't be read are reported and left out."""
        # The one place the GUI deliberately blocks: an export or a
        # batch analysis cannot proceed on headers alone, so it waits
        # here with a progress dialog rather than producing a result
        # from samples that are only half read.
        if not self._loader.wait_for(samples, self, title):
            return False
        bad = [s for s in samples if s.load_error]
        if bad:
            QMessageBox.warning(
                self, "Some samples can't be read",
                "These are left out:\n\n" + "\n".join(
                    f"{s.name}: {s.load_error}" for s in bad[:20]))
        return True

    # ------------------------------------------------------------------
    # Gating
    # ------------------------------------------------------------------

    def _on_gates_created(self, gates: list[Gate]):
        """Receive newly drawn gate(s) from PlotWidget. They become children
        of the population currently shown."""
        if self._current_sample is None or not gates:
            return
        # A list, not one gate: drawing a quadrant produces four gates
        # that are one action to the user and so one undo step.
        self._checkpoint()
        # The selected population becomes the parent, which is what
        # makes gating hierarchical: whatever is shown in the plot is
        # what a new gate is drawn inside. No selection means a root
        # gate, applied to all events.
        parent_gate = self._gate_by_id(self._selected_gate_id)
        parent_mask = (self._gate_masks.get(parent_gate.gate_id)
                       if parent_gate else None)
        for gate in gates:
            if parent_gate is not None:
                parent_gate.add_child(gate)
            else:
                self._root_gates.append(gate)
            self._gate_masks[gate.gate_id] = protocol.gate_mask(
                self._current_sample, gate, self._gate_masks)

        self._refresh_after_gate_change()
        self._schedule_autosave()

        n_par = (int(parent_mask.sum()) if parent_mask is not None
                 else self._current_sample.n_events)
        parts = [f"{g.name}: {int(self._gate_masks[g.gate_id].sum()):,} "
                 f"({100.0 * self._gate_masks[g.gate_id].sum() / max(n_par, 1):.1f}%)"
                 for g in gates]
        self._status_gate.setText(" · ".join(parts))

    def _on_gate_tree_selected(self, gate_id: str):
        """User picked a population in the tree → show its events and
        its child gates (new gates are drawn inside it)."""
        gate = self._gate_by_id(gate_id)
        self._selected_gate_id = gate.gate_id if gate else None
        # Show the axes of this population's own gates, if it has any —
        # following a gating tree means each population is usually
        # looked at on the axes its children were drawn on, so jumping
        # there saves setting them by hand at every level.
        if gate is not None and gate.children:
            first = gate.children[0]
            # A gate with no y channel is one-dimensional, so the plot
            # has to be a histogram to show it at all; conversely a 2-D
            # gate cannot be drawn on a histogram, so switch back.
            if first.y_channel is None:
                self._plot.set_plot_type("Histogram")
            elif self._plot.is_histogram():
                self._plot.set_plot_type("Pseudocolor")
            self._plot.set_axes(first.x_channel, first.y_channel,
                                first.x_transform, first.y_transform)
        self._refresh_plot()
        self._tabs.setCurrentIndex(0)

        if self._current_sample is not None:
            n_total = self._current_sample.n_events
            mask = self._gate_masks.get(gate.gate_id) if gate else None
            n = int(mask.sum()) if mask is not None else n_total
            self._status_gate.setText(
                f"{gate.name if gate else 'All Events'}: {n:,} / "
                f"{n_total:,} events ({100. * n / max(n_total, 1):.1f}%)")

    # ------------------------------------------------------------------
    # Changing gates (all through here, so they can be undone)
    # ------------------------------------------------------------------
    # Every method below follows the same three steps, and the section
    # exists so that none of them can be written any other way:
    #
    #     self._checkpoint()      snapshot, for undo
    #     ...change the tree...
    #     self._gates_changed()   recompute masks, refresh, autosave
    #
    # A gate changed outside this funnel would leave the masks stale —
    # and a stale mask is not a visible bug, it is a plot and a count
    # that quietly disagree with the gate drawn on top of them.
    # ------------------------------------------------------------------

    def _gates_changed(self, message: str = ""):
        """Recompute masks and refresh after any change to the gate tree."""
        # The selected gate may have just been deleted, or replaced by
        # a new object after an undo; clear the selection rather than
        # leave it pointing at an id that is no longer in the tree.
        live = self._all_gate_ids()
        if self._selected_gate_id not in live:
            self._selected_gate_id = None
        self._recompute_all_masks()
        self._schedule_autosave()
        if message:
            self._statusbar.showMessage(message, 4000)

    def _delete_gate(self, gate_id: str):
        gate = self._gate_by_id(gate_id)
        if gate is None:
            return
        self._checkpoint()
        # A gate is either a child of another gate or a root; there is no
        # single container holding both, so the two cases are removed
        # differently. Deleting a parent takes its children with it,
        # which is what the gating hierarchy means.
        if gate.parent is not None:
            gate.parent.remove_child(gate)
        else:
            self._root_gates.remove(gate)
        self._plot.select_gate(None)
        # The message names the way back, because deleting a parent
        # silently removes a whole branch of the tree.
        self._gates_changed(f"Deleted '{gate.name}' — Edit → Undo "
                            "(Ctrl/⌘+Z) brings it back")

    def _rename_gate(self, gate_id: str, new_name: str):
        gate = self._gate_by_id(gate_id)
        # No change, no checkpoint: committing an unchanged edit would
        # push a useless entry onto the undo stack.
        if gate is None or gate.name == new_name:
            return
        self._checkpoint()
        gate.name = new_name
        self._gates_changed()

    def _modify_gates(self, changes: list):
        """Apply [(gate, {attribute: value})] from dragging or a dialog."""
        # Attribute changes rather than new gate objects, so a gate keeps
        # its identity: its id, its children and its place in the tree all
        # survive being dragged. One checkpoint for the whole list, since
        # a single drag that moves four quadrant gates is one action to
        # undo, not four.
        if not changes:
            return
        self._checkpoint()
        for gate, attrs in changes:
            for k, v in attrs.items():
                setattr(gate, k, v)
        self._gates_changed()

    def _refit_gate(self, gate_id: str):
        """Re-describe a gate on the scales now shown, same events.

        A gate is evaluated on the scales it was drawn on, so one drawn on
        a linear plot cannot be edited on a log one. This moves it across
        rather than making the user switch back, and says first how many
        events the approximation moves — usually a handful out of tens of
        thousands, but the user decides.
        """
        gate = self._gate_by_id(gate_id)
        if gate is None:
            return
        x_tr, y_tr = self._plot.x_transform(), self._plot.y_transform()
        if isinstance(gate, BooleanGate):
            QMessageBox.information(
                self, "Re-fit Gate",
                "A boolean gate has no shape of its own — re-fit the gates "
                "it combines instead.")
            return
        if not can_refit(gate, x_tr, y_tr):
            QMessageBox.information(
                self, "Re-fit Gate",
                f"'{gate.name}' is already on {x_tr}"
                + (f" / {y_tr}" if gate.y_channel else "") + ".")
            return

        new = refit(gate, x_tr, y_tr)
        moved, total = 0, 0
        s = self._current_sample
        if s is not None and gate.x_channel in s.channels:
            try:
                xs = s.column(gate.x_channel)
                ys = (s.column(gate.y_channel)
                      if gate.y_channel in s.channels else None)
                moved = refit_error(gate, new, xs, ys)
                total = len(xs)
            except Exception:
                moved = total = 0
        changed = (f"{moved:,} of {total:,} events change "
                   f"({100 * moved / total:.2f}%)" if total else
                   "the number of events moved could not be checked here")
        became = ("  It becomes a polygon, because an ellipse on one scale "
                  "is not an ellipse on another." if
                  gate.gate_type != new.gate_type else "")
        if QMessageBox.question(
                self, "Re-fit Gate",
                f"Describe '{gate.name}' on {x_tr}"
                + (f" / {y_tr}" if gate.y_channel else "")
                + f", the scales now shown?\n\nIt was drawn on "
                f"{gate.x_transform}"
                + (f" / {gate.y_transform}" if gate.y_channel else "")
                + f". The population is kept: {changed}.{became}\n\n"
                "Sub-gates keep their own scales and are not touched.",
                QMessageBox.StandardButton.Ok
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Ok
        ) != QMessageBox.StandardButton.Ok:
            return

        self._checkpoint()
        self._replace_gate(gate, new)
        self._gates_changed()
        self._statusbar.showMessage(
            f"'{new.name}' re-fitted to {x_tr}"
            + (f" / {y_tr}" if new.y_channel else "")
            + (f" — {moved:,} event(s) changed" if moved else
               " — the same events"), 8000)

    def _replace_gate(self, old: Gate, new: Gate):
        """Swap *old* for *new* in the tree, keeping its place and family."""
        new.parent = old.parent
        new.children = old.children
        for c in new.children:
            c.parent = new
        siblings = old.parent.children if old.parent else self._root_gates
        try:
            siblings[siblings.index(old)] = new
        except ValueError:
            siblings.append(new)
        old.children = []

    def _edit_gate_dialog(self, gate_id: str):
        gate = self._gate_by_id(gate_id)
        if gate is None:
            return
        siblings = (gate.parent.children if gate.parent
                    else self._root_gates)
        dlg = EditGateDialog(gate, siblings, _bfs(self._root_gates), self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._modify_gates(dlg.changes())

    def _plot_edit_selected(self):
        gid = self._plot._edit_gate_id
        if gid is None:
            QMessageBox.information(self, "Edit Gate",
                                    "Click a gate on the plot first.")
            return
        self._edit_gate_dialog(gid)

    def _new_boolean_gate(self):
        if self._current_sample is None:
            return
        gates = _bfs(self._root_gates)
        if not gates:
            QMessageBox.information(self, "Boolean Gate",
                                    "Draw some gates first.")
            return
        pop = self._gate_by_id(self._selected_gate_id)
        dlg = BooleanGateDialog(gates, pop.name if pop else "All Events",
                                self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            dlg.gate._color = next_gate_color()
            self._on_gates_created([dlg.gate])

    # ------------------------------------------------------------------
    # Undo / redo (per sample: snapshots of the gate tree)
    # ------------------------------------------------------------------

    def _snapshot(self, sample) -> tuple:
        """The gate tree as plain data, plus what was selected.

        Serialised rather than copied, so the snapshot cannot share a
        Gate object with the live tree and be mutated through it. The
        selection is included because undoing a gate's creation should
        also put the selection back where it was.
        """
        return (protocol.tree_to_dict(sample.gates), self._selected_gate_id)

    def _checkpoint(self, sample=None):
        """Remember the gate tree before a change."""
        sample = sample or self._current_sample
        if sample is None:
            return
        # Stored on the sample itself, through __dict__ so that no
        # attribute has to be declared on the Sample class: each sample
        # carries its own history, and switching sample switches which
        # history Cmd-Z walks.
        undo = sample.__dict__.setdefault("undo_stack", [])
        undo.append(self._snapshot(sample))
        # Trim from the front; the slice handles a short stack with no
        # length check.
        del undo[:-UNDO_LIMIT]
        # A new action abandons the redo branch.
        sample.__dict__["redo_stack"] = []
        self._mark_dirty()

    def _restore(self, snap: tuple):
        """Put a snapshot back and let everything redraw from it."""
        tree, selected = snap
        s = self._current_sample
        s.gates = protocol.tree_from_dict(tree)
        self._selected_gate_id = selected
        self._gates_changed()

    def _undo(self):
        s = self._current_sample
        undo = getattr(s, "undo_stack", None) if s else None
        if not undo:
            self._statusbar.showMessage("Nothing to undo", 2000)
            return
        s.redo_stack.append(self._snapshot(s))
        self._restore(undo.pop())
        self._statusbar.showMessage("Undone", 2000)

    def _redo(self):
        s = self._current_sample
        redo = getattr(s, "redo_stack", None) if s else None
        if not redo:
            self._statusbar.showMessage("Nothing to redo", 2000)
            return
        s.undo_stack.append(self._snapshot(s))
        self._restore(redo.pop())
        self._statusbar.showMessage("Redone", 2000)

    def _refresh_plot(self):
        self._plot.set_context(self._root_gates, self._gate_masks,
                               self._gate_by_id(self._selected_gate_id))

    def _refresh_after_gate_change(self):
        """Push the current gates out to every widget that shows them.

        The single place the five views are brought back into step —
        tree, plot, statistics, layout and the sample list's gate
        counts. Called from _gates_changed() and from anything else
        that alters the tree, so no caller has to remember the list.
        """
        n_total = (self._current_sample.n_events
                   if self._current_sample else 0)
        self._gate_tree.set_gates(self._root_gates, self._gate_masks, n_total)
        self._gate_tree.select_gate(self._selected_gate_id, emit=False)
        self._refresh_plot()
        self._stats.set_gates(self._root_gates, self._gate_masks)
        self._layout.set_context(self._samples, self._current_sample)
        self._groups.set_context(self._samples, self._meta_columns)
        self._update_sample_labels()

    def _update_sample_labels(self):
        """Regroup the sample list under whichever metadata column is used."""
        # grouped by the first metadata column that is filled in
        # — grouping by an empty column would put every sample under
        # one meaningless heading.
        col = next((c for c in self._meta_columns
                    if any(s.annotations.get(c) for s in self._samples)),
                   None)
        self._sample_list.set_samples(self._samples, col)

    def _on_add_to_layout(self, spec: dict):
        self._layout.add_item(spec)
        self._statusbar.showMessage(
            f"Added to layout ({self._layout.count()} plots) — "
            "see the Layout tab", 4000)

    def _gate_by_id(self, gate_id: str | None) -> Gate | None:
        """Find a gate in the current sample's tree by its id.

        Gates are referred to by id rather than by object throughout the
        window, because undo rebuilds the tree from a snapshot and every
        Gate object is then a new one — a stored reference would point
        at a gate that is no longer in the tree.
        """
        if gate_id is None:
            return None
        for g in _bfs(self._root_gates):
            if g.gate_id == gate_id:
                return g
        return None

    def _all_gate_ids(self) -> set[str]:
        """Every id in the current tree, for spotting stale references."""
        return {g.gate_id for g in _bfs(self._root_gates)}

    # ------------------------------------------------------------------
    # Compensation
    # ------------------------------------------------------------------

    def _open_compensation(self):
        if self._current_sample is None:
            QMessageBox.information(self, "No Sample",
                                    "Please load an FCS file first.")
            return
        dlg = CompensationDialog(
            self._current_sample.comp_matrix,
            self._current_sample.channels,
            self
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            matrix = dlg.get_matrix()
            # Compensation rewrites the event values themselves, so every
            # gate now sees different numbers and every mask has to be
            # computed again — a gate drawn before compensation keeps its
            # coordinates but no longer contains the same cells.
            self._current_sample.apply_compensation(matrix)
            self._recompute_all_masks()
            self._schedule_autosave()
            self._status_sample.setText(
                f"{self._current_sample.name} | "
                f"{self._current_sample.n_events:,} events | Compensated")

    def _remove_compensation(self):
        """Back to the uncompensated values, masks recomputed."""
        if self._current_sample is None:
            return
        self._current_sample.remove_compensation()
        self._recompute_all_masks()

    def _comp_from_controls(self):
        """Measure a spillover matrix from single-stain controls, review
        it, and apply it to the chosen samples."""
        if not self._samples:
            QMessageBox.information(
                self, "Compensation from Controls",
                "Load the single-stain controls first — one tube per "
                "fluorochrome, and an unstained control if you have one.")
            return
        # Every sample is offered as a possible control, so all of them
        # need their events before the dialog can guess which channel a
        # tube stains or measure anything.
        if not self._ensure_loaded(self._samples,
                                   "Reading the samples…"):
            return
        usable = [s for s in self._samples if not s.load_error]
        if not usable:
            return
        dlg = CompControlsDialog(usable, self._current_sample, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        matrix = dlg.matrix()
        if matrix is None:
            return
        pick = ApplyMatrixDialog(usable, matrix, self)
        if pick.exec() != QDialog.DialogCode.Accepted:
            return
        targets = pick.selected_samples()
        if not targets:
            return
        for s in targets:
            s.apply_compensation(matrix)
            # Every gate on the sample now sees different numbers, so the
            # masks it cached are stale — not only the current sample's.
            if s.gates:
                s.gate_masks = protocol.compute_masks(s, s.gates)
        self._recompute_all_masks()
        self._schedule_autosave()
        report = dlg.report()
        measured = sum(1 for c in report.controls if c.separation > 0)
        self._statusbar.showMessage(
            f"Compensation from {measured} control(s) applied to "
            f"{len(targets)} sample(s)", 8000)
        if report.warnings:
            QMessageBox.warning(
                self, "Compensation from Controls",
                "The matrix was applied. Worth knowing:\n\n"
                + "\n\n".join(report.warnings[:8]))

    # ------------------------------------------------------------------
    # Writing FCS files
    # ------------------------------------------------------------------

    def _export_fcs(self):
        """Write gated populations as new FCS files."""
        if not self._samples:
            QMessageBox.information(self, "Export Populations as FCS",
                                    "Load an FCS file first.")
            return
        # The population being looked at is the one almost always wanted,
        # so it is the one ticked when the dialog opens.
        shown = self._gate_by_id(self._selected_gate_id)
        dlg = ExportFcsDialog(self._samples, self._current_sample,
                              protocol.population_path(shown) if shown
                              else "All Events", self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        if not self._ensure_loaded(p["samples"], "Reading the samples…"):
            return
        samples = [s for s in p["samples"] if not s.load_error]
        if not samples:
            return
        prog = QProgressDialog("Writing…", "Cancel", 0, 100, self)
        prog.setWindowTitle("Export Populations as FCS")
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        try:
            rep = fcs_writer.export_populations(
                samples, p["populations"], p["out_dir"],
                channels=p["channels"], compensated=p["compensated"],
                template=p["template"],
                progress=_progress_callback(prog))
        except Exception as exc:
            prog.close()
            show_error(self, "Export Populations as FCS", exc)
            return
        prog.close()
        if not rep.written and not rep.skipped:
            return
        lines = [f"{f.path}    {f.n_events:,} events" for f in rep.written]
        WroteFilesDialog(
            "Export Populations as FCS",
            f"<b>{len(rep.written)} file(s)</b>, {rep.n_events:,} events, "
            + ("compensated." if p["compensated"]
               else "uncompensated, with the spillover matrix attached."),
            lines, rep.skipped, p["out_dir"], self).exec()
        self._statusbar.showMessage(
            f"Wrote {len(rep.written)} FCS file(s) to {p['out_dir']}", 8000)

    def _concatenate_samples(self):
        """Write several samples into one file, with a SampleID channel."""
        if len(self._samples) < 2:
            QMessageBox.information(
                self, "Concatenate Samples",
                "Load at least two samples to concatenate.")
            return
        dlg = ConcatDialog(self._samples, self._current_sample, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        if not self._ensure_loaded(p["samples"], "Reading the samples…"):
            return
        samples = [s for s in p["samples"] if not s.load_error]
        if len(samples) < 2:
            QMessageBox.warning(self, "Concatenate Samples",
                                "Fewer than two samples could be read.")
            return
        prog = QProgressDialog("Concatenating…", "Cancel", 0, 100, self)
        prog.setWindowTitle("Concatenate Samples")
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        try:
            rep = fcs_writer.concatenate(
                samples, p["path"], population=p["population"],
                channels=p["channels"], compensated=p["compensated"],
                per_sample=p["per_sample"],
                add_sample_id=p["add_sample_id"],
                progress=_progress_callback(prog))
        except InterruptedError:
            prog.close()
            return
        except Exception as exc:
            prog.close()
            show_error(self, "Concatenate Samples", exc)
            return
        prog.close()

        lines = [f"{r.sample_id:>4}   {r.sample}    {r.taken:,} of "
                 f"{r.available:,} events" for r in rep.rows]
        if rep.dropped_channels:
            lines += ["", "Channels left out (not in every sample): "
                      + ", ".join(rep.dropped_channels)]
        WroteFilesDialog(
            "Concatenate Samples",
            f"<b>{rep.n_events:,} events</b> from {len(rep.rows)} samples "
            f"written to<br>{rep.path}"
            + ("<br><br>Gate or colour on <b>SampleID</b> to get one sample "
               "back." if p["add_sample_id"] else ""),
            lines, rep.skipped, rep.path, self).exec()
        if p["open_after"]:
            self.load_fcs_files([rep.path])
        self._statusbar.showMessage(
            f"Concatenated {len(rep.rows)} samples into {rep.path}", 8000)

    def _recompute_all_masks(self):
        """Recompute all gate masks after compensation change."""
        if self._current_sample is None:
            return
        # compute_masks walks the tree from the roots down, so each
        # child is evaluated against its parent's mask rather than
        # against all events — that is what makes a gate hierarchy mean
        # "inside the parent" instead of just "inside this shape".
        self._gate_masks = protocol.compute_masks(self._current_sample,
                                                  self._root_gates)
        # The statistics are cached per population; they are now stale.
        self._stats.invalidate()
        self._refresh_after_gate_change()

    # ------------------------------------------------------------------
    # Workspace save / load
    # ------------------------------------------------------------------

    def _workspace_dict(self) -> dict:
        """The whole window as JSON-safe data.

        Used for both Save and autosave, so there is one definition of
        what a workspace contains and the recovery copy can never drift
        from the real file format. Note what is *not* here: the events.
        A workspace stores the path to each FCS file and the decisions
        made about it, so it stays a few kilobytes next to gigabytes of
        data — and so re-opening it re-reads the original files rather
        than trusting a copy of them.
        """
        return {
            # Bumped when the format changes; the loader branches on it.
            "version": 2,
            "saved": datetime.now().isoformat(timespec="seconds"),
            # each sample carries its own gate tree
            "samples": [{**s.to_dict(), **protocol.tree_to_dict(s.gates),
                         "derived": s.derived_to_dict(),
                         "annotations": s.annotations}
                        for s in self._samples],
            "metadata_columns": self._meta_columns,
            "group_plot": self._groups.to_dict(),
            "current_sample": (self._samples.index(self._current_sample)
                               if self._current_sample in self._samples
                               else -1),
            "selected_gate": self._selected_gate_id,
            "layout": self._layout.to_dict(),
        }

    def _write_workspace(self, path: Path):
        """Write the workspace, atomically."""
        # Same .tmp-then-replace as the autosave: a save interrupted
        # halfway must not destroy the previous good file, which may be
        # the only record of an afternoon's gating.
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self._workspace_dict(), f)
        tmp.replace(path)

    def _save_workspace(self) -> bool:
        """Save to the current workspace file, or ask for one."""
        if self._doc_path is None:
            return self._save_workspace_as()
        try:
            self._write_workspace(self._doc_path)
        except Exception as exc:
            show_error(self, "Save Error", exc)
            return False
        # The work is now in a file the user chose and can find again,
        # so the recovery copy has nothing left to recover.
        self._drop_recovery_copy()
        self._set_clean()
        self._statusbar.showMessage(f"Saved {self._doc_path.name}", 3000)
        return True

    def _drop_recovery_copy(self):
        """Delete this window's session file; there is nothing to recover."""
        self._autosave_timer.stop()
        if self._session_path is not None:
            self._session_path.unlink(missing_ok=True)
            self._session_path = None

    def _save_workspace_as(self) -> bool:
        start = str(self._doc_path or (Path.home() / "Documents" /
                                       "FlowPy analysis.fpw"))
        path, _ = QFileDialog.getSaveFileName(self, "Save Workspace As",
                                              start, WORKSPACE_FILTER)
        if not path:
            return False
        # The extension is added rather than assumed: the file dialog
        # does not append it on every platform, and a workspace saved
        # without it would not be offered by the Open dialog's filter.
        path = Path(path if path.lower().endswith(".fpw") else path + ".fpw")
        try:
            self._write_workspace(path)
        except Exception as exc:
            show_error(self, "Save Error", exc)
            return False
        # Save (⌘S) now writes to this file; the recovery copy is no
        # longer needed
        self._drop_recovery_copy()
        self._doc_path = path
        self._set_clean()
        self._statusbar.showMessage(f"Saved {path.name}", 5000)
        return True

    def _load_workspace(self):
        """Opens a workspace here if this window is empty, otherwise in a
        new window — the one open here stays as it is."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Workspace", str(self._doc_path.parent)
            if self._doc_path else "", WORKSPACE_FILTER)
        if not path:
            return
        # "Empty" means no samples AND no file: a window whose samples
        # were all removed is still that document, so opening a
        # workspace into it would quietly replace what it is.
        if self._samples or self._doc_path is not None:
            open_window(workspace=path, near=self)
        else:
            self.load_workspace_file(path)

    def _new_workspace(self):
        """Empty this window back to a fresh workspace."""
        if not self._confirm_discard():
            return
        # The background reader is stopped first and deliberately: it
        # holds references to samples that are about to be discarded,
        # and a file finishing after the clear would deliver its events
        # to a sample no longer in the window.
        self._autosave_timer.stop()
        self._loader.clear()
        self._waiting_for = None
        self._samples.clear()
        self._sample_list.set_samples([])
        self._current_sample = None
        self._selected_gate_id = None
        self._plot.set_sample(None)
        self._stats.set_sample(None)
        self._layout.load_dict({})
        # A fresh copy of the defaults, not the module's list itself —
        # the columns are edited in place, which would otherwise change
        # the defaults for every window opened afterwards.
        self._meta_columns = list(groups_core.DEFAULT_COLUMNS)
        self._groups.load_dict({})
        self._refresh_after_gate_change()
        self._doc_path = None
        self._session_path = None
        self._set_clean()

    # ------------------------------------------------------------------
    # Document state (title, unsaved changes)
    # ------------------------------------------------------------------

    def _update_title(self):
        """Window title, with the platform's unsaved-changes marker."""
        name = self._doc_path.name if self._doc_path else "Untitled"
        # "[*]" is a Qt placeholder, not literal text: it becomes the
        # host platform's own convention for an edited document — a dot
        # in the close button on macOS, an asterisk on Windows.
        self.setWindowTitle(f"{name}[*] — FlowPy")
        self.setWindowModified(self._dirty)

    def _mark_dirty(self):
        # The second half of the test is not just an optimisation: it
        # keeps the title from being rebuilt on every one of the
        # hundreds of changes a drag produces.
        if not self._loading and not self._dirty:
            self._dirty = True
            self._update_title()

    def _set_clean(self):
        self._dirty = False
        self._update_title()

    def _confirm_discard(self) -> bool:
        """Before replacing the analysis: offer to save unsaved changes."""
        # Returns True meaning "go ahead", so an empty or unmodified
        # window proceeds without a dialog.
        if not self._samples or not self._dirty:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Save Workspace?")
        if self._doc_path is not None:
            box.setText(f"Save the changes to {self._doc_path.name}?")
            box.setInformativeText(
                "If you don't, the file stays as it was last saved; the "
                "changes are kept in a recovery copy (File → Recover Last "
                "Unsaved Session).")
        else:
            box.setText("Save this analysis as a workspace file?")
            box.setInformativeText("If you don't, a recovery copy stays in "
                                   "the recovery folder (File → Recover "
                                   "Last Unsaved Session).")
        box.setStandardButtons(QMessageBox.StandardButton.Save |
                               QMessageBox.StandardButton.Discard |
                               QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            return self._save_workspace()
        if answer == QMessageBox.StandardButton.Discard:
            # Discard still writes the recovery copy. The user is saying
            # they don't want this in their file, not that they want it
            # gone beyond recall — which is why both dialog texts above
            # name File → Recover Last Unsaved Session.
            self._flush_autosave()
            return True
        return False

    def load_workspace_file(self, path: str):
        """Read a .fpw (or a recovery copy) into this window."""
        try:
            with open(path) as f:
                ws = json.load(f)
        except Exception as exc:
            show_error(self, "Load Error", exc)
            return
        path = Path(path)
        # Opening a recovery copy starts a new unsaved analysis from it;
        # opening a workspace makes it the file being edited
        recovered = SESSIONS_DIR in path.parents
        # A recovered session has no document path, so the next Save
        # asks where to put it. Saving straight back over the recovery
        # copy would leave the work in a folder nobody looks in.
        self._doc_path = None if recovered else path
        self._session_path = None
        # Suppresses _mark_dirty throughout: every set() below would
        # otherwise mark the workspace modified, so a file would appear
        # unsaved the instant it was opened.
        self._loading = True
        try:
            # Re-load samples, each with its own gates
            self._loader.clear()
            self._waiting_for = None
            self._samples.clear()
            self._sample_list.set_samples([])
            self._current_sample = None
            sds = ws.get("samples", [])
            notes: list[str] = []

            def restore(sd):
                """One sample with its compensation, computed channels,
                metadata and gates (runs in a worker thread)."""
                sample = Sample(sd["filepath"], lazy=True)
                if sd.get("name"):          # renamed in FlowPy
                    sample.name = sd["name"]
                try:
                    if "comp_matrix" in sd:
                        sample.restore_comp_state(sd["comp_matrix"])
                    sample.derived_from_dict(sd.get("derived", {}))
                    sample.annotations = dict(sd.get("annotations", {}))
                    if "gates" in sd:
                        # masks are computed once its events are read
                        sample.gates = protocol.tree_from_dict(sd)
                except Exception as exc:
                    notes.append(f"{sample.name}: gates not restored "
                                 f"({exc})")
                return sample

            loaded, errors = self._read_samples(
                sds, f"Opening {path.name}…", loader=restore,
                show_speed=False)
            self._samples.extend(s for s in loaded if s is not None)
            self._update_sample_labels()
            errors += notes
            if errors:
                QMessageBox.warning(
                    self, "Some samples were not restored",
                    "\n".join(errors[:30]) +
                    (f"\n… and {len(errors) - 30} more"
                     if len(errors) > 30 else ""))
            row = ws.get("current_sample", -1)
            # the saved row counts every sample, including any not found
            if 0 <= row < len(loaded) and loaded[row] is not None:
                row = self._samples.index(loaded[row])
            if not 0 <= row < len(self._samples):
                row = len(self._samples) - 1
            if self._samples:
                self._loader.enqueue(self._samples,
                                     first=self._samples[max(row, 0)])
            # Version-1 workspaces kept one gate tree, for the current sample
            if "gates" in ws and 0 <= row < len(self._samples):
                s0 = self._samples[row]
                s0.gates = protocol.tree_from_dict(ws)
                s0.gate_masks = protocol.compute_masks(s0, s0.gates)
            self._selected_gate_id = ws.get("selected_gate")
            if row >= 0:
                self._sample_list.select_sample(self._samples[row],
                                                emit=False)
                self._select_sample(self._samples[row])
            self._layout.load_dict(ws.get("layout", {}))
            self._meta_columns = list(ws.get(
                "metadata_columns", groups_core.DEFAULT_COLUMNS))
            self._groups.set_context(self._samples, self._meta_columns)
            self._groups.load_dict(ws.get("group_plot", {}))
            if self._current_sample is not None:
                self._plot.refresh_channels()
                self._stats.set_sample(self._current_sample)
            self._refresh_after_gate_change()
            self._statusbar.showMessage(
                f"Recovered session from {path.name} — use Save As to keep it"
                if recovered else f"Opened {path.name}", 5000)
        finally:
            self._loading = False
        if recovered:
            self._mark_dirty()
        else:
            self._set_clean()

    # ------------------------------------------------------------------
    # Gating protocols & batch analysis
    # ------------------------------------------------------------------

    def _apply_roots_to(self, roots: list[Gate], source=None,
                        title="Apply Gates", formulas: dict | None = None):
        """Ask which samples get *roots*, then apply them in one go.
        Derived parameters (*formulas*, default: the source sample's) are
        created in samples that lack them."""
        if formulas is None and source is not None:
            formulas = source.formula_specs()
        others = [s for s in self._samples if s is not source]
        if not others:
            QMessageBox.information(
                self, title, "Load more samples first (File → Open FCS "
                "Folder… loads a whole folder at once).")
            return
        dlg = ApplyProtocolDialog(self._samples, roots, source, title, self,
                                  formulas=formulas)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        targets = dlg.selected_samples()
        if not self._ensure_loaded(targets, "Reading the samples to gate…"):
            return
        targets = [s for s in targets if not s.load_error]
        failed = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for i, s in enumerate(targets, 1):
                self._statusbar.showMessage(
                    f"Applying gates… {i}/{len(targets)}: {s.name}")
                QApplication.processEvents()
                try:
                    self._checkpoint(s)
                    protocol.apply_protocol(s, roots, formulas)
                except Exception as exc:
                    failed.append(f"{s.name}: {exc}")
        finally:
            QApplication.restoreOverrideCursor()
        if self._current_sample in targets:
            self._stats.invalidate()
            if self._gate_by_id(self._selected_gate_id) is None:
                self._selected_gate_id = None
        self._refresh_after_gate_change()
        self._schedule_autosave()
        done = len(targets) - len(failed)
        self._statusbar.showMessage(
            f"Gates applied to {done} sample{'s' if done != 1 else ''}", 5000)
        if failed:
            QMessageBox.warning(self, title, "Not applied to:\n\n"
                                + "\n".join(failed))

    def _apply_gates_to_samples(self):
        if not self._root_gates:
            QMessageBox.information(
                self, "Apply Gates",
                "Draw some gates on this sample first, or use "
                "Gating → Load Gating Protocol….")
            return
        self._apply_roots_to(self._root_gates, source=self._current_sample,
                             title="Apply Gates to Other Samples")

    # ------------------------------------------------------------------
    # Copy / paste gates (system clipboard: works between workspaces and
    # between FlowPy windows)
    # ------------------------------------------------------------------

    def _copy_gates(self, gate_id=None, whole=False):
        """Copy the selected gate with its sub-gates (or every gate)."""
        s = self._current_sample
        if s is None or not s.gates:
            QMessageBox.information(self, "Copy Gates",
                                    "This sample has no gates to copy.")
            return
        gate = None if whole else self._gate_by_id(
            gate_id if gate_id is not None else self._selected_gate_id)
        roots = [gate] if gate is not None else list(s.gates)
        parent = (protocol.population_path(gate.parent)
                  if gate is not None and gate.parent is not None
                  else "All Events")
        text = protocol.gates_to_clip(roots, s.formula_specs(), s.name, parent)
        from PyQt6.QtCore import QMimeData
        mime = QMimeData()
        mime.setText(text)
        mime.setData(protocol.CLIP_MIME, text.encode())
        QApplication.clipboard().setMimeData(mime)
        n = len(_bfs(roots))
        what = f"'{gate.name}'" + (f" and {n - 1} sub-gate"
                                   f"{'s' if n > 2 else ''}" if n > 1 else "") \
            if gate is not None else f"all {n} gates"
        self._statusbar.showMessage(
            f"Copied {what} — paste into any sample or workspace with "
            "Edit → Paste Gates (⌥⌘V)", 8000)

    def _paste_gates(self, inside_gate_id=None):
        title = "Paste Gates"
        if not self._samples:
            QMessageBox.information(self, title, "Open some FCS files first.")
            return
        mime = QApplication.clipboard().mimeData()
        text = (bytes(mime.data(protocol.CLIP_MIME)).decode()
                if mime is not None and mime.hasFormat(protocol.CLIP_MIME)
                else QApplication.clipboard().text())
        try:
            clip = protocol.gates_from_clip(text)
        except ValueError as exc:
            QMessageBox.information(self, title, str(exc))
            return
        cur = self._current_sample
        pops = ["All Events"] + ([protocol.population_path(g)
                                  for g in _bfs(cur.gates)] if cur else [])
        inside = None
        if inside_gate_id:
            g = self._gate_by_id(inside_gate_id)
            inside = protocol.population_path(g) if g else None
        dlg = PasteGatesDialog(self._samples, cur, clip, inside, pops, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        targets = dlg.selected_samples()
        mode, where = dlg.placement()
        if not targets or not self._ensure_loaded(targets, "Reading the samples…"):
            return
        failed = []
        for t in [x for x in targets if not x.load_error]:
            self._checkpoint(t)
            try:
                protocol.paste_gates(t, clip["roots"], mode, where, clip["formulas"])
            except ValueError as exc:
                failed.append(f"{t.name}: {exc}")
        if self._current_sample in targets:
            self._stats.invalidate()
            self._plot.refresh_channels()
        self._refresh_after_gate_change()
        self._schedule_autosave()
        done = len(targets) - len(failed)
        self._statusbar.showMessage(
            f"Pasted {clip['n']} gate(s) into {done} sample(s) — Undo (⌘Z) "
            "takes them back", 8000)
        if failed:
            QMessageBox.warning(self, title, "Not pasted into:\n\n" + "\n".join(failed))

    def _save_protocol(self):
        if not self._root_gates:
            QMessageBox.information(self, "Save Gating Protocol",
                                    "There are no gates to save yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Gating Protocol", "gating_protocol.fpg",
            "FlowPy Gating Protocol (*.fpg)")
        if not path:
            return
        if not path.lower().endswith(".fpg"):
            path += ".fpg"
        try:
            protocol.save_protocol(path, self._root_gates,
                                   formulas=self._current_sample
                                   .formula_specs())
            self._statusbar.showMessage(f"Protocol saved: {path}", 4000)
        except Exception as exc:
            show_error(self, "Save Error", exc)

    def _load_protocol(self):
        if not self._samples:
            QMessageBox.information(self, "Load Gating Protocol",
                                    "Open your FCS files first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Gating Protocol", "",
            "FlowPy Gating Protocol (*.fpg);;FlowPy Workspace (*.fpw)")
        if not path:
            return
        try:
            roots = protocol.load_protocol(path)
            formulas = protocol.load_protocol_formulas(path)
        except Exception as exc:
            show_error(self, "Load Error", exc)
            return
        self._apply_roots_to(roots, title=f"Apply {Path(path).name}",
                             formulas=formulas)

    def _show_plate(self):
        if not self._samples:
            QMessageBox.information(self, "Plate Layout",
                                    "Open some FCS files first.")
            return
        dlg = getattr(self, "_plate_dlg", None)
        if dlg is None:
            dlg = PlateDialog(self._samples, self._meta_columns, self)
            dlg.sample_requested.connect(
                lambda s: self._sample_list.select_sample(s))
            dlg.metadata_changed.connect(self._plate_metadata_changed)
            self._plate_dlg = dlg
        else:
            dlg.set_samples(self._samples, self._meta_columns)
        dlg.show()
        dlg.raise_()

    def _plate_metadata_changed(self):
        self._meta_columns = list(self._plate_dlg.columns)
        self._groups.set_context(self._samples, self._meta_columns)
        self._update_sample_labels()
        self._schedule_autosave()

    def _edit_metadata(self):
        if not self._samples:
            QMessageBox.information(self, "Sample Metadata",
                                    "Open some FCS files first.")
            return
        dlg = MetadataDialog(self._samples, self._meta_columns, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._meta_columns = dlg.columns
        self._groups.set_context(self._samples, self._meta_columns)
        if getattr(self, "_plate_dlg", None) is not None:
            self._plate_dlg.set_samples(self._samples, self._meta_columns)
        self._update_sample_labels()
        self._schedule_autosave()

    def _show_export_data(self):
        if not self._samples:
            QMessageBox.information(self, "Export Data",
                                    "Open some FCS files first.")
            return
        if not self._ensure_loaded(self._samples,
                                   "Reading the samples to export…"):
            return
        ok = [s for s in self._samples if not s.load_error]
        ExportDataDialog(ok, self._current_sample, self,
                         meta_columns=self._meta_columns).exec()

    def _show_batch_stats(self):
        if not any(s.gates for s in self._samples):
            QMessageBox.information(
                self, "Batch Statistics",
                "No sample has gates yet. Gate one sample, then use "
                "Apply Gates to Samples.")
            return
        if not self._ensure_loaded([s for s in self._samples if s.gates],
                                   "Reading the gated samples…"):
            return
        BatchStatisticsDialog([s for s in self._samples
                               if not s.load_error], self).exec()

    # ------------------------------------------------------------------
    # FlowJo / Gating-ML exchange (via FlowKit)
    # ------------------------------------------------------------------

    def _gated_samples(self, title: str) -> list:
        gated = [s for s in self._samples if s.gates]
        if not gated:
            QMessageBox.information(self, title, "No sample has gates yet.")
            return []
        if not self._ensure_loaded(gated, "Reading the gated samples…"):
            return []
        return [s for s in gated if not s.load_error]

    def _import_wsp(self):
        title = "Import FlowJo Workspace"
        if not self._samples:
            QMessageBox.information(self, title, "Open the FCS files of "
                                    "that workspace first.")
            return
        path, _ = QFileDialog.getOpenFileName(self, title, "",
                                              "FlowJo Workspace (*.wsp)")
        if not path:
            return
        from ..core import flowjo_io
        try:
            result, report = adlg.run_busy(
                self, "Reading the FlowJo workspace…",
                lambda: flowjo_io.import_wsp(path, self._samples))
        except Exception as exc:
            show_error(
                self, title, exc,
                "Open Show Details and send the whole box — the message "
                "alone does not say which part of the workspace it came "
                "from.")
            return
        if not self._ensure_loaded(list(result), "Reading the samples…"):
            return
        for s, roots in result.items():
            if s.load_error:
                continue
            if s.gates and QMessageBox.question(
                    self, title, f"Replace the gates of {s.name}?") != \
                    QMessageBox.StandardButton.Yes:
                continue
            self._checkpoint(s)
            s.gates = roots
            s.gate_masks = protocol.compute_masks(s, roots)
        self._stats.invalidate()
        if self._gate_by_id(self._selected_gate_id) is None:
            self._selected_gate_id = None
        self._refresh_after_gate_change()
        self._schedule_autosave()
        ExchangeReportDialog(
            title, f"Imported gates for {len(result)} sample(s) from "
            f"<b>{Path(path).name}</b>. FlowKit gated the same data the "
            "way FlowJo does, for comparison:", report, self).exec()

    def _import_gatingml(self):
        title = "Import Gating-ML"
        if not self._samples:
            QMessageBox.information(self, title, "Open your FCS files first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, title, "", "Gating-ML (*.xml);;All files (*)")
        if not path:
            return
        from ..core import flowjo_io
        try:
            roots, report = flowjo_io.import_gatingml(
                path, self._current_sample)
        except Exception as exc:
            show_error(self, title, exc)
            return
        if report.notes:
            ExchangeReportDialog(title, "Notes on the conversion:", report,
                                 self).exec()
        self._apply_roots_to(roots, title=f"Apply {Path(path).name}")

    def _export_wsp(self):
        title = "Export to FlowJo"
        gated = self._gated_samples(title)
        if not gated:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, title, "FlowPy gates.wsp", "FlowJo Workspace (*.wsp)")
        if not path:
            return
        if not path.lower().endswith(".wsp"):
            path += ".wsp"
        from ..core import flowjo_io
        template = (self._current_sample if self._current_sample in gated
                    else gated[0])

        def work():
            report = flowjo_io.export_wsp(path, gated, template)
            # Read the file back the way FlowJo would; compare FlowKit's
            # counts with the ORIGINAL FlowPy gates (so a traced outline
            # shows up if it changes anything)
            check = flowjo_io.import_wsp(path, [_fresh(s) for s in gated])[1]
            fk_counts = {(c[0], c[1]): c[3] for c in check.counts}
            for s in gated:
                for g in _bfs(s.gates):
                    key = (s.name, " / ".join(
                        a.name for a in g.ancestors() + [g]))
                    if key in fk_counts and g.gate_id in s.gate_masks:
                        report.counts.append(
                            (*key, int(s.gate_masks[g.gate_id].sum()),
                             fk_counts[key]))
            report.notes += check.notes
            return report
        try:
            report = adlg.run_busy(self, "Writing the FlowJo workspace…",
                                   work)
        except Exception as exc:
            show_error(self, title, exc)
            return
        ExchangeReportDialog(
            title, f"Saved <b>{Path(path).name}</b> ({len(gated)} samples, "
            f"gates of {template.name}). It was then read back with FlowKit, "
            "which gates like FlowJo:", report, self).exec()

    def _export_gatingml(self):
        title = "Export Gating-ML"
        if not self._need_sample(title) or not self._root_gates:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, title, f"{Path(self._current_sample.name).stem} gates.xml",
            "Gating-ML (*.xml)")
        if not path:
            return
        from ..core import flowjo_io
        try:
            report = flowjo_io.export_gatingml(path, self._current_sample)
        except Exception as exc:
            show_error(self, title, exc)
            return
        ExchangeReportDialog(title, f"Saved <b>{Path(path).name}</b> "
                             "(Gating-ML 2.0).", report, self).exec()

    def _verify_flowkit(self):
        title = "Verify Counts with FlowKit"
        gated = self._gated_samples(title)
        if not gated:
            return
        from ..core import flowjo_io
        try:
            report = adlg.run_busy(self, "FlowKit is gating the samples…",
                                   lambda: flowjo_io.verify(gated))
        except Exception as exc:
            show_error(self, title, exc)
            return
        ExchangeReportDialog(
            title, "FlowKit (validated against the Gating-ML 2.0 compliance "
            "tests) recounted every population independently:", report,
            self).exec()

    # ------------------------------------------------------------------
    # Analysis: UMAP / t-SNE, clustering, auto gating, unmixing
    # ------------------------------------------------------------------

    def _population(self) -> tuple[Gate | None, np.ndarray, str]:
        """The population shown in the plot: (gate, event indices, name).

        The mask is checked against the sample it is about to index. A
        gate mask is stored on its own sample, so it cannot come from a
        different file — but it can outlive the event array it was built
        from, because compensation, unmixing, derived parameters and a
        re-read after a failed load all replace that array. When the new
        one is shorter, np.flatnonzero returns indices past its end, and
        the first thing to touch them fails with nothing more informative
        than "index 5860 is out of bounds for axis 0 with size 4097".

        Rather than hand those indices out, the masks are rebuilt once and
        the result is checked again; if it still does not fit, the whole
        sample is returned instead of a wrong subset. A population that
        silently became the wrong events would be worse than a visible
        loss of the gate.
        """
        s = self._current_sample
        pop = self._gate_by_id(self._selected_gate_id)
        mask = self._gate_masks.get(pop.gate_id) if pop else None
        if mask is not None and len(mask) != s.n_events:
            self._recompute_all_masks()
            mask = self._gate_masks.get(pop.gate_id) if pop else None
            if mask is not None and len(mask) != s.n_events:
                self._statusbar.showMessage(
                    f"{pop.name}: the gate no longer matches this sample's "
                    f"{s.n_events:,} events — using all events", 8000)
                mask = None
        idx = (np.flatnonzero(mask) if mask is not None
               else np.arange(s.n_events))
        return pop, idx, pop.name if pop else "All Events"

    def _need_sample(self, title: str) -> bool:
        if self._current_sample is None:
            QMessageBox.information(self, title, "Open an FCS file first.")
            return False
        return True

    def _derived_added(self):
        """Refresh everything after computed channels were added."""
        self._plot.refresh_channels()
        self._stats.set_sample(self._current_sample)
        self._recompute_all_masks()
        self._schedule_autosave()

    def _derived_parameters(self):
        if not self._need_sample("Derived Parameters"):
            return
        dlg = DerivedParameterDialog(self._samples, self._current_sample,
                                     self)
        dlg.exec()
        if dlg.changed:
            # a redefined formula moves events in every sample's gates
            for s in self._samples:
                # (unread samples get their masks once they are read)
                if s is not self._current_sample and s.gates \
                        and s.is_loaded:
                    s.gate_masks = protocol.compute_masks(s, s.gates)
            self._derived_added()
            self._layout.set_context(self._samples, self._current_sample)

    def _run_dimred(self):
        if not self._need_sample("UMAP / t-SNE"):
            return
        s = self._current_sample
        _pop, idx, name = self._population()
        if len(idx) < 50:
            QMessageBox.information(self, "UMAP / t-SNE",
                                    "This population has too few events.")
            return
        dlg = adlg.DimRedDialog(s, name, len(idx), self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        sub = analysis.subsample(idx, p["n"])
        umap = p["method"] == "UMAP"

        def work():
            x = analysis.feature_matrix(s, sub, p["channels"])
            return (analysis.run_umap(x, p["p1"], p["p2"]) if umap
                    else analysis.run_tsne(x, p["p1"]))
        try:
            emb = adlg.run_busy(self, f"Running {p['method']} on "
                                f"{len(sub):,} events…", work)
        except Exception as exc:
            show_error(self, p["method"], exc)
            return
        prefix = "UMAP" if umap else "tSNE"
        for j in (0, 1):
            col = np.full(s.n_events, np.nan)
            col[sub] = emb[:, j]
            s.add_derived(f"{prefix}-{j + 1}", col)
        self._derived_added()
        self._plot.set_plot_type("Pseudocolor")
        self._plot.set_axes(f"{prefix}-1", f"{prefix}-2", "Linear", "Linear")
        self._tabs.setCurrentIndex(0)
        self._statusbar.showMessage(
            f"{p['method']} done: channels {prefix}-1 / {prefix}-2 added "
            "(gate on them like any channel)", 6000)

    def _run_clustering(self):
        if not self._need_sample("Clustering"):
            return
        s = self._current_sample
        pop, idx, name = self._population()
        dlg = adlg.ClusterDialog(s, name, len(idx), self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        k, chans = p["k"], p["channels"]
        if len(idx) < k * 5:
            QMessageBox.information(self, "Clustering",
                                    "Too few events for that many clusters.")
            return

        def work():
            x = analysis.feature_matrix(s, idx, chans)
            labels = analysis.cluster(x, k, p["method"])
            return labels, analysis.cluster_profiles(s, idx, labels, chans, k)
        try:
            labels, profile = adlg.run_busy(
                self, f"Clustering {len(idx):,} events…", work)
        except Exception as exc:
            show_error(self, "Clustering", exc)
            return

        col = np.full(s.n_events, np.nan)
        col[idx] = labels + 1                       # clusters numbered 1…k
        s.add_derived("Cluster", col)
        colors = _cluster_colors(k)
        if p["make_gates"]:
            self._checkpoint()
            siblings = pop.children if pop else self._root_gates
            for g in [g for g in siblings if g.x_channel == "Cluster"]:
                siblings.remove(g)                  # replace an older run
                g.parent = None
            for c in range(k):
                g = RangeGate(f"Cluster {c + 1}", "Cluster", c + 0.5, c + 1.5)
                g._color = colors[c]
                if pop is not None:
                    pop.add_child(g)
                else:
                    self._root_gates.append(g)
            self._plot._color_gated_cb.setChecked(True)
        self._derived_added()
        for prefix in ("UMAP", "tSNE"):
            if f"{prefix}-1" in s.channels:
                self._plot.set_plot_type("Pseudocolor")
                self._plot.set_axes(f"{prefix}-1", f"{prefix}-2",
                                    "Linear", "Linear")
                break
        adlg.ClusterHeatmapDialog(profile, chans, np.bincount(labels,
                                  minlength=k), colors, self).exec()

    def _run_auto_gate(self):
        if not self._need_sample("Auto Gate"):
            return
        if self._plot.is_histogram():
            QMessageBox.information(self, "Auto Gate",
                                    "Auto gating works on a 2-D plot — "
                                    "switch the plot to Pseudocolor or Dot.")
            return
        s = self._current_sample
        _pop, idx, name = self._population()
        x_ch, y_ch = self._plot.x_channel(), self._plot.y_channel()
        x_tr, y_tr = self._plot.x_transform(), self._plot.y_transform()
        dlg = adlg.AutoGateDialog(x_ch, y_ch, name, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        from ..core.transforms import apply_transform
        x = apply_transform(s.column(x_ch)[idx], x_tr)
        y = apply_transform(s.column(y_ch)[idx], y_tr)
        try:
            found = adlg.run_busy(
                self, "Finding populations…",
                lambda: analysis.auto_gate(x, y, p["n"], p["coverage"],
                                           p["min_fraction"]))
        except Exception as exc:
            show_error(self, "Auto Gate", exc)
            return
        gates = []
        for i, e in enumerate(found, 1):
            g = EllipseGate(f"{p['name']} {i}", x_ch, y_ch, e["cx"], e["cy"],
                            e["semi_x"], e["semi_y"], e["angle_deg"])
            g.x_transform, g.y_transform = x_tr, y_tr
            g._color = next_gate_color()
            gates.append(g)
        self._on_gates_created(gates)
        self._statusbar.showMessage(
            f"Found {len(gates)} population{'s' if len(gates) != 1 else ''}"
            " — click one to adjust it, or Undo", 6000)

    def _run_unmixing(self):
        if len(self._samples) < 2:
            QMessageBox.information(
                self, "Spectral Unmixing",
                "Load the single-stain controls (and an unstained control) "
                "together with the samples to unmix.")
            return
        dlg = adlg.UnmixDialog(self._samples, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        p = dlg.params()
        dets = p["detectors"]
        used = [c for c, _ in p["controls"]] + list(p["targets"]) + \
            ([p["unstained"]] if p["unstained"] is not None else [])
        if not self._ensure_loaded(used, "Reading the samples to unmix…"):
            return
        if any(x.load_error for x in used):
            return

        def work():
            un = p["unstained"]
            bg = (analysis.background_spectrum(un, dets)
                  if un is not None else None)
            # Controls always lose the unstained background, so their
            # signatures hold the dye alone.
            sigs = np.vstack([analysis.control_signature(c, dets, bg)
                              for c, _ in p["controls"]])
            af = (analysis.af_signature(un, dets)
                  if p["af"] == analysis.AF_FIT else None)
            # Fitting AF: the unstained spectrum is in the model, so it is
            # not also subtracted from the samples.
            sample_bg = bg if p["af"] == analysis.AF_SUBTRACT else None
            return sigs, af, [(t, analysis.unmix(
                t, dets, sigs, sample_bg, method=p["method"], af=af))
                for t in p["targets"]]
        try:
            sigs, af, results = adlg.run_busy(self, "Unmixing…", work)
        except Exception as exc:
            show_error(self, "Spectral Unmixing", exc)
            return
        names = [n for _, n in p["controls"]] + \
            ([analysis.AF_NAME] if af is not None else [])
        for t, abund in results:
            for j, n in enumerate(names):
                t.add_derived(f"{n} (unmixed)", abund[:, j],
                              fluorescence=True)
        if self._current_sample is not None:
            self._derived_added()
        cond = np.linalg.cond(sigs if af is None else np.vstack([sigs, af]))
        how = ("weighted least squares" if p["method"] == analysis.UNMIX_WLS
               else "ordinary least squares")
        how += {analysis.AF_FIT: ", autofluorescence fitted per cell",
                analysis.AF_SUBTRACT: ", fixed autofluorescence subtracted",
                analysis.AF_NONE: ", no autofluorescence correction"}[p["af"]]
        QMessageBox.information(
            self, "Spectral Unmixing",
            f"Added {len(names)} unmixed channels to {len(results)} "
            f"sample(s) ({how}): "
            f"{', '.join(n + ' (unmixed)' for n in names)}."
            + ("\n\nWarning: some signatures are very similar (condition "
               f"number {cond:.0f}); those fluorochromes will be hard to "
               "separate." if cond > 100 else ""))

    # ------------------------------------------------------------------
    # Session autosave
    # ------------------------------------------------------------------

    def _schedule_autosave(self):
        """Something changed: mark it unsaved and restart the timer.

        The _loading guard matters — opening a workspace sets everything
        it contains, and without it the act of opening a file would mark
        it as modified.
        """
        if not self._loading:
            self._mark_dirty()
            self._autosave_timer.start()

    def _flush_autosave(self):
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
            self._autosave()

    def _autosave(self):
        """Keep a recovery copy of unsaved changes. The workspace file
        itself only changes on Save, so opening an old analysis and
        starting something else can never overwrite it."""
        if not self._samples or not self._dirty:
            return
        try:
            SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
            # One session file per window, chosen once and kept. The
            # loop below steps past both files already on disk and paths
            # claimed by another open window, since two windows opened
            # in the same second would otherwise share a name and
            # overwrite each other's recovery copy.
            if self._session_path is None:
                stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                n = 1                     # several windows: never the same file
                self._session_path = SESSIONS_DIR / f"session_{stamp}.fpw"
                while self._session_path.exists() or any(
                        w is not self and w._session_path == self._session_path
                        for w in _WINDOWS):
                    n += 1
                    self._session_path = SESSIONS_DIR / f"session_{stamp}_{n}.fpw"
            # Written to one side and moved into place. replace() is
            # atomic on every platform FlowPy runs on, so an autosave
            # interrupted halfway cannot leave a truncated recovery file
            # where the last good one used to be.
            tmp = self._session_path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                json.dump(self._workspace_dict(), f, indent=2)
            tmp.replace(self._session_path)
            self._statusbar.showMessage(
                f"Unsaved changes kept in a recovery copy — Save (⌘S) to "
                f"write them to {self._doc_path.name}" if self._doc_path
                else "Recovery copy saved — use File → Save As to name "
                "this workspace", 2500)
        except Exception as exc:
            # Never raise out of an autosave: it fires on a timer, so an
            # unwritable disk would otherwise interrupt the user
            # repeatedly while they are working.
            self._statusbar.showMessage(f"Autosave failed: {exc}", 5000)

    def _restore_last_session(self):
        sessions = sorted(
            (p for p in SESSIONS_DIR.glob("session_*.fpw")
             if p != self._session_path),
            key=lambda p: p.stat().st_mtime) if SESSIONS_DIR.exists() else []
        if not sessions:
            QMessageBox.information(self, "Nothing to Recover",
                                    "There is no unsaved session to recover.")
            return
        if self._confirm_discard():
            self.load_workspace_file(str(sessions[-1]))

    def _show_sessions_folder(self):
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(SESSIONS_DIR)))

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _export_stats(self):
        self._stats._export_csv()

    def _reset_zoom(self):
        self._plot.fit_view()

    def _show_about(self):
        QMessageBox.about(
            self, "About FlowPy",
            "<b>FlowPy 1.7.0</b> — Open-source Flow Cytometry Analysis<br><br>"
            "Features: FCS loading, interactive gating (polygon, rectangle, "
            "ellipse, quadrant, range), compensation matrix editor, "
            "hierarchical gate tree, statistics table with CSV export, "
            "pseudocolor / dot / histogram plots, logicle transform, "
            "layout editor with figure export, session autosave.<br><br>"
            "Built with Python · PyQt6 · matplotlib · numpy · fcsparser"
        )

    # ------------------------------------------------------------------
    # Window state persistence
    # ------------------------------------------------------------------

    def _restore_geometry(self):
        settings = QSettings("FlowPy", "FlowPy")
        geom = settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)

    def closeEvent(self, event):
        """Offer to save, remember the geometry, stop the reader."""
        # ignore() cancels the close, which is how Cancel in the
        # save prompt keeps the window open.
        if not self._confirm_discard():
            event.ignore()
            return
        settings = QSettings("FlowPy", "FlowPy")
        settings.setValue("geometry", self.saveGeometry())
        # The reader is stopped before the window goes: its thread
        # signals back into these widgets, and delivering a sample to a
        # destroyed window crashes rather than raising.
        self._loader.stop()
        # Dropping the last reference is what finally allows the window
        # to be collected — _WINDOWS is the only thing keeping it alive,
        # since nothing else holds a reference to a top-level window.
        if self in _WINDOWS:
            _WINDOWS.remove(self)
        super().closeEvent(event)
