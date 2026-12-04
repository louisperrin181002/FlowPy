#!/usr/bin/env python3
"""The three new features driven through the real window, offscreen.

    QT_QPA_PLATFORM=offscreen python tests/test_fcs_io_gui.py

Checks what the core tests cannot: that the dialogs offer the right
things, that the handlers wire them to the core, and that the numbers the
window produces match the ones the core produces on its own.

Modal message boxes are stubbed to record instead of show — a
QMessageBox offscreen waits for a button nobody can press, and the
recording is then itself the check that the right thing was refused.
"""

from __future__ import annotations
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import flowio
from PyQt6.QtWidgets import QApplication, QMessageBox, QDialog, QProgressDialog
from PyQt6.QtCore import Qt

from flowpy.ui.main_window import MainWindow
from flowpy.ui.fcs_io_dialogs import (
    ExportFcsDialog, ConcatDialog, WroteFilesDialog, COMP_AS_SHOWN, COMP_RAW,
)
from flowpy.ui.comp_controls_dialog import (
    CompControlsDialog, ApplyMatrixDialog, ROLE_SINGLE, ROLE_UNSTAINED,
    ROLE_IGNORE,
)
from flowpy.core.sample import Sample
from flowpy.core.gates import RectangleGate
from flowpy.core import protocol, fcs_writer, comp_controls

CH = ["FSC-A", "SSC-A", "FITC-A", "PE-A", "APC-A"]
FL = CH[2:]
S_TRUE = np.array([[1.00, 0.22, 0.05],
                   [0.11, 1.00, 0.18],
                   [0.02, 0.09, 1.00]])

checks: dict[str, bool] = {}
_boxes: list[tuple[str, str]] = []


def _record(kind):
    def f(_parent, title, text, *a, **k):
        _boxes.append((title, text))
        return QMessageBox.StandardButton.Ok
    return staticmethod(f)


QMessageBox.information = _record("info")
QMessageBox.warning = _record("warn")
QMessageBox.critical = _record("crit")
# A progress dialog offscreen would also wait to be shown.
QProgressDialog.show = lambda self: None
QProgressDialog.exec = lambda self: 0

# The "what was written" dialog is modal too. Recorded rather than shown,
# so what the handler reported back is itself checkable.
_reports: list[tuple[str, str, list[str]]] = []
_WroteInit = WroteFilesDialog.__init__


def _wrote_init(self, title, summary, lines, skipped, folder=None,
                parent=None):
    _reports.append((title, summary, list(lines) + list(skipped)))
    QDialog.__init__(self, parent)


WroteFilesDialog.__init__ = _wrote_init
WroteFilesDialog.exec = lambda self: QDialog.DialogCode.Accepted


def make(path, n, dye=None, frac_pos=0.5, bright=20000.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([
        rng.normal(50000, 8000, n),
        rng.normal(40000, 7000, n),
        np.abs(rng.normal(120, 60, n)),
        np.abs(rng.normal(90, 45, n)),
        np.abs(rng.normal(70, 35, n)),
    ])
    if dye is not None:
        j = CH.index(dye)
        pos = rng.random(n) < frac_pos
        x[pos, j] += rng.lognormal(np.log(bright), 0.25, pos.sum())
    x[:, 2:] = x[:, 2:] @ S_TRUE
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, x.astype(np.float32).ravel(), CH)
    return path


def gate_all(win):
    """One gate on every sample, so there is a population to export."""
    for s in win._samples:
        s.gates = [RectangleGate("Cells", "FSC-A", "SSC-A",
                                 40000, 60000, 30000, 50000)]
        s.gate_masks = protocol.compute_masks(s, s.gates)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    tmp = tempfile.mkdtemp(prefix="flowpy-fcsio-")

    paths = [make(os.path.join(tmp, f"sample{i}.fcs"), n, seed=i)
             for i, n in enumerate([4000, 6000, 2000])]
    win = MainWindow()
    win.load_fcs_files(paths)
    win._loader.wait_for(win._samples, win, "")
    gate_all(win)
    checks["window_loaded"] = len(win._samples) == 3

    # ---------------------------------------------------------- menu entries
    # Every action in the menu bar, submenus included — "Populations as
    # FCS Files" lives inside the Export submenu, not at the top level.
    def _actions(menu):
        out = []
        for a in menu.actions():
            out.append(a.text())
            if a.menu() is not None:
                out += _actions(a.menu())
        return out

    labels = _actions(win.menuBar())
    missing = [want for want in
               ("Populations as FCS Files", "Concatenate Samples",
                "Calculate Compensation from Controls")
               if not any(want in l for l in labels)]
    checks["menu_entries"] = not missing

    # ------------------------------------------------------- export dialog
    dlg = ExportFcsDialog(win._samples, win._samples[0], "Cells", win)
    checks["export_offers_pops"] = (
        dlg._pops_list.count() == 2                 # All Events + Cells
        and dlg._pops_list.checked() == ["Cells"])  # the one being viewed
    checks["export_offers_channels"] = dlg._chan_list.checked() == CH
    checks["export_default_comp"] = dlg._comp.currentText() == COMP_AS_SHOWN
    # the summary counts the events that will actually be written
    want = sum(int(s.gate_masks[s.gates[0].gate_id].sum())
               for s in win._samples)
    checks["export_summary"] = f"{want:,}" in dlg._summary.text()
    # a bad file-name pattern is refused, not formatted into nonsense
    before = len(_boxes)
    dlg._template.setText("{wrong}")
    dlg._accept()
    checks["export_bad_template"] = (len(_boxes) > before
                                     and dlg.result() != QDialog.DialogCode.Accepted)
    dlg._template.setText("{sample}_{population}")
    dlg._folder.setText(os.path.join(tmp, "out"))
    dlg._accept()
    p = dlg.params()
    checks["export_params"] = (p["populations"] == ["Cells"]
                               and p["compensated"] is True
                               and len(p["samples"]) == 3)

    # ------------------------------------------------------- export, for real
    rep = fcs_writer.export_populations(
        p["samples"], p["populations"], p["out_dir"],
        channels=p["channels"], compensated=p["compensated"],
        template=p["template"])
    written = sorted(Path(p["out_dir"]).glob("*.fcs"))
    checks["export_wrote"] = (len(written) == 3
                              and rep.n_events == want
                              and all(f.stat().st_size > 1000
                                      for f in written))
    back = Sample(str(written[0]))
    src = win._samples[0]
    mask = src.gate_masks[src.gates[0].gate_id]
    checks["export_roundtrip"] = (
        back.n_events == int(mask.sum())
        and back.channels == CH
        and np.allclose(back.column("PE-A"),
                        src.data.loc[mask, "PE-A"].to_numpy(), rtol=1e-6))

    # And the whole way through the window's own handler, uncompensated:
    # the two samples are given a spillover matrix first, so the file
    # must come back carrying it for the reader to apply itself.
    from flowpy.core.compensation import CompensationMatrix
    for s in win._samples[:2]:
        s.apply_compensation(CompensationMatrix(S_TRUE, FL))
    _patch_dialog(ExportFcsDialog, dict(
        samples=win._samples[:2], populations=["All Events"],
        channels=CH, compensated=False,
        out_dir=os.path.join(tmp, "out2"),
        template="{sample}_{population}"))
    win._export_fcs()
    after = sorted(Path(tmp, "out2").glob("*.fcs"))
    uncomp = Sample(str(after[0]))
    src2 = win._samples[0]
    checks["export_handler"] = (
        len(after) == 2
        and uncomp.comp_matrix is not None
        and np.allclose(uncomp.comp_matrix.matrix, S_TRUE, atol=1e-5)
        # reopened and compensated by the reader, it matches what FlowPy
        # was showing — the round trip through the keyword is lossless
        and np.allclose(uncomp.column("FITC-A"), src2.column("FITC-A"),
                        rtol=1e-4))
    for s in win._samples[:2]:
        s.remove_compensation()
    # the handler reported what it wrote, and said the values are raw
    checks["export_reported"] = bool(_reports) and (
        "2 file(s)" in _reports[-1][1]
        and "uncompensated" in _reports[-1][1]
        and len(_reports[-1][2]) == 2)
    _unpatch(ExportFcsDialog)

    # ---------------------------------------------------------- concatenate
    dlg = ConcatDialog(win._samples, win._samples[0], win)
    checks["concat_offers_shared"] = dlg._chan_list.checked() == CH
    checks["concat_needs_two"] = True
    dlg._samples_list.set_all(False)
    dlg._samples_list.item(0).setCheckState(Qt.CheckState.Checked)
    dlg._refresh()
    checks["concat_needs_two"] = not dlg._ok.isEnabled()
    dlg._samples_list.set_all(True)
    dlg._on_samples_changed()
    checks["concat_enabled"] = dlg._ok.isEnabled()
    dlg._pop.setCurrentText("Cells")
    dlg._cap_on.setChecked(True)
    dlg._cap.setValue(500)
    dlg._refresh()
    checks["concat_cap_summary"] = "1,500 events" in dlg._summary.text()

    cat = os.path.join(tmp, "cat.fcs")
    _patch_dialog(ConcatDialog, dict(
        samples=win._samples, channels=CH, population="Cells",
        per_sample=500, add_sample_id=True, compensated=True,
        path=cat, open_after=True))
    win._concatenate_samples()
    _unpatch(ConcatDialog)
    cs = Sample(cat)
    sid = cs.column("SampleID")
    checks["concat_handler"] = (cs.n_events == 1500
                                and "SampleID" in cs.channels
                                and [int((sid == i).sum())
                                     for i in (1, 2, 3)] == [500, 500, 500])
    checks["concat_opened"] = any(s.filepath == str(Path(cat).resolve())
                                  for s in win._samples)

    # ------------------------------------------------- compensation controls
    ctrl_paths = [make(os.path.join(tmp, f"{dye.split('-')[0]} control.fcs"),
                       20000, dye=dye, seed=10 + i)
                  for i, dye in enumerate(FL)]
    unst = make(os.path.join(tmp, "unstained.fcs"), 20000, seed=99)
    win2 = MainWindow()
    win2.load_fcs_files(ctrl_paths + [unst])
    win2._loader.wait_for(win2._samples, win2, "")

    dlg = CompControlsDialog(win2._samples, None, win2)
    roles = [r.currentText() for r in dlg._roles]
    checks["comp_roles_guessed"] = (roles[:3] == [ROLE_SINGLE] * 3
                                    and roles[3] == ROLE_UNSTAINED)
    checks["comp_primary_guessed"] = [b.currentText()
                                      for b in dlg._primaries[:3]] == FL
    checks["comp_primary_disabled"] = not dlg._primaries[3].isEnabled()
    checks["comp_channels_fluor"] = dlg._chan_list.checked() == FL
    checks["comp_ok_disabled"] = not dlg._ok.isEnabled()

    before = len(_boxes)
    dlg._roles[1].setCurrentText(ROLE_IGNORE)
    dlg._roles[0].setCurrentText(ROLE_IGNORE)
    dlg._roles[2].setCurrentText(ROLE_IGNORE)
    dlg._calculate()
    checks["comp_needs_controls"] = len(_boxes) > before and dlg.matrix() is None
    for r, role in zip(dlg._roles, [ROLE_SINGLE] * 3 + [ROLE_UNSTAINED]):
        r.setCurrentText(role)
    for b, ch in zip(dlg._primaries, FL):
        b.setCurrentText(ch)

    dlg._calculate()
    got = dlg.matrix()
    checks["comp_calculated"] = (got is not None
                                 and np.allclose(got.matrix, S_TRUE,
                                                 atol=0.02))
    checks["comp_ok_enabled"] = dlg._ok.isEnabled()
    checks["comp_matrix_shown"] = (dlg._matrix.rowCount() == 3
                                   and dlg._matrix.item(0, 1).text()
                                   .startswith("0.2"))
    checks["comp_control_rows"] = (
        dlg._controls.rowCount() == 3
        and all(dlg._controls.item(r, 0).text() for r in range(3)))
    checks["comp_notes"] = "nothing to report" in dlg._notes.toPlainText()

    pick = ApplyMatrixDialog(win2._samples, got, win2)
    checks["comp_apply_all_ticked"] = len(pick.selected_samples()) == 4

    # through the handler, which must also recompute the gate masks
    for s in win2._samples:
        s.gates = [RectangleGate("Cells", "FSC-A", "SSC-A",
                                 40000, 60000, 30000, 50000)]
        s.gate_masks = protocol.compute_masks(s, s.gates)
    _patch_calc(CompControlsDialog, got)
    _patch_dialog(ApplyMatrixDialog, None, selected=win2._samples)
    win2._comp_from_controls()
    _unpatch(CompControlsDialog)
    _unpatch(ApplyMatrixDialog)
    checks["comp_handler_applied"] = all(
        s.comp_matrix is not None
        and np.allclose(s.comp_matrix.matrix, S_TRUE, atol=0.02)
        for s in win2._samples)
    checks["comp_masks_kept"] = all(s.gate_masks for s in win2._samples)

    # the matrix really does flatten the spillover it measured
    s0 = win2._samples[1]                     # the PE control
    pe = s0.raw_data["PE-A"].to_numpy()
    fitc = s0.column("FITC-A")
    hi, lo = pe > np.quantile(pe, 0.9), pe < np.quantile(pe, 0.1)
    raw = s0.raw_data["FITC-A"].to_numpy()
    checks["comp_flattens"] = (
        abs(np.median(fitc[hi]) - np.median(fitc[lo]))
        < 0.2 * abs(np.median(raw[hi]) - np.median(raw[lo])))

    # Not closed: both windows hold unsaved changes, and closeEvent asks
    # about them with a modal box of its own that nothing offscreen can
    # answer. The process exits below instead.
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

    ok = all(checks.values())
    for k, v in checks.items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    print("guitest", "OK" if ok else "FAILED",
          f"({sum(checks.values())}/{len(checks)})")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Stubs: the handlers open modal dialogs, so the dialog is replaced by one
# that accepts immediately and returns fixed parameters.
# ---------------------------------------------------------------------------

_saved: dict = {}


def _patch_dialog(cls, params, selected=None):
    _saved[cls] = (cls.__init__, getattr(cls, "exec", None),
                   getattr(cls, "params", None),
                   getattr(cls, "selected_samples", None))
    cls.__init__ = lambda self, *a, **k: None
    cls.exec = lambda self: QDialog.DialogCode.Accepted
    if params is not None:
        cls.params = lambda self: params
    if selected is not None:
        cls.selected_samples = lambda self: selected


def _patch_calc(cls, matrix):
    """CompControlsDialog, already carrying a calculated matrix."""
    rep = comp_controls.CompReport(matrix=matrix)
    _saved[cls] = (cls.__init__, cls.exec, getattr(cls, "matrix", None),
                   getattr(cls, "report", None))
    cls.__init__ = lambda self, *a, **k: None
    cls.exec = lambda self: QDialog.DialogCode.Accepted
    cls.matrix = lambda self: matrix
    cls.report = lambda self: rep


def _unpatch(cls):
    init, ex, par, sel = _saved.pop(cls)
    cls.__init__ = init
    if ex is not None:
        cls.exec = ex
    if par is not None:
        if cls is CompControlsDialog:
            cls.matrix = par
        else:
            cls.params = par
    if sel is not None:
        if cls is CompControlsDialog:
            cls.report = sel
        else:
            cls.selected_samples = sel


if __name__ == "__main__":
    sys.exit(main())
