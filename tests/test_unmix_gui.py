#!/usr/bin/env python3
"""Spectral Unmixing driven through the real window, offscreen.

    QT_QPA_PLATFORM=offscreen python tests/test_unmix_gui.py

Writes simulated spectral FCS files (unstained, three single stains, one
sample with known dye amounts and variable autofluorescence), runs the
menu action with the dialog's defaults (WLS, AF fitted per cell) and
checks the channels it adds against the truth, and against OLS.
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

from flowpy.ui.main_window import MainWindow
from flowpy.ui import analysis_dialogs as adlg
from flowpy.core import analysis as A

msgs = []
QMessageBox.information = staticmethod(lambda *a, **k: msgs.append(a[2]))
QMessageBox.warning = staticmethod(lambda *a, **k: msgs.append(a[2]))
QMessageBox.critical = staticmethod(lambda *a, **k: msgs.append(a[2]))
QProgressDialog.show = lambda self: None
QProgressDialog.exec = lambda self: 0

CHOICE = {}


def _exec(self):
    if "method" in CHOICE:
        self._method.setCurrentIndex(self._method.findData(CHOICE["method"]))
    if "af" in CHOICE:
        self._af.setCurrentIndex(self._af.findData(CHOICE["af"]))
    self._accept()
    return QDialog.DialogCode.Accepted if self.result() else 0


adlg.UnmixDialog.exec = _exec

ND = 16
DET = [f"V{i}-A" for i in range(ND)]
CH = ["FSC-A", "SSC-A"] + DET
x = np.arange(ND)
DYES = np.array([np.exp(-0.5 * ((x - c) / 2.2) ** 2) for c in (4, 6, 11)])
AF = 0.3 + np.exp(-0.5 * ((x - 6) / 6) ** 2)
AF /= AF.max()
rng = np.random.default_rng(3)


def write(path, amounts, af_mean=2000.0):
    n = len(amounts)
    af = af_mean * rng.lognormal(0, 0.6, n)
    clean = amounts @ DYES + af[:, None] * AF
    y = clean + rng.normal(0, 1, clean.shape) * np.sqrt(
        30 ** 2 + 3 * np.clip(clean, 0, None))
    data = np.column_stack([rng.normal(5e4, 5e3, n), rng.normal(4e4, 4e3, n),
                            y])
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, data.astype(np.float32).ravel(), CH)
    return path


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    tmp = tempfile.mkdtemp(prefix="flowpy-unmix-")
    n = 8000
    paths = [write(os.path.join(tmp, "unstained.fcs"), np.zeros((n, 3)))]
    for j, nm in enumerate("ABC"):
        a = np.zeros((n, 3))
        a[:, j] = rng.lognormal(np.log(20000), 0.4, n)
        paths.append(write(os.path.join(tmp, f"single_{nm}.fcs"), a))
    truth = np.column_stack([rng.lognormal(np.log(30000), .3, n),
                             rng.lognormal(np.log(800), .3, n),
                             rng.uniform(0, 5000, n)])
    paths.append(write(os.path.join(tmp, "sample.fcs"), truth))

    win = MainWindow()
    win.load_fcs_files(paths)
    win._loader.wait_for(win._samples, win, "")
    fails = []

    def check(ok, msg):
        print(("  ok   " if ok else "  FAIL ") + msg)
        if not ok:
            fails.append(msg)

    def run(**choice):
        CHOICE.clear()
        CHOICE.update(choice)
        msgs.clear()
        win._run_unmixing()
        s = [s for s in win._samples if s.name.startswith("sample")][0]
        est = np.column_stack([s.column(f"single_{nm} (unmixed)")
                               for nm in "ABC"])
        return s, est

    s, wls = run()
    names = ("weighted least squares, autofluorescence fitted per cell")
    check(any(names in m for m in msgs), "defaults: WLS + AF fitted per cell"
          f" ({msgs[-1][:80] if msgs else 'no message'}…)")
    check("Autofluorescence (unmixed)" in s.channels,
          "an Autofluorescence (unmixed) channel is added")
    e_wls = np.sqrt(np.mean((wls - truth) ** 2, axis=0))
    s, ols = run(method=A.UNMIX_OLS, af=A.AF_SUBTRACT)
    check(any("ordinary least squares, fixed autofluorescence subtracted"
              in m for m in msgs), "old method still available")
    e_ols = np.sqrt(np.mean((ols - truth) ** 2, axis=0))
    print("   RMS error  OLS+subtract", e_ols.round(), " WLS+fit", e_wls.round())
    check(np.all(e_wls < e_ols) and e_wls.mean() < 0.5 * e_ols.mean(),
          "new defaults: better on every dye, mean error at least halved")
    # an unstained control is required for AF correction
    un = [x for x in win._samples if x.name.startswith("unstained")][0]
    dlg = adlg.UnmixDialog(win._samples, win)
    dlg._roles[win._samples.index(un)].setCurrentText(adlg.ROLE_IGNORE)
    try:
        dlg._collect()
        check(False, "AF correction without an unstained control refused")
    except ValueError as exc:
        check("unstained" in str(exc), "AF correction without an unstained "
              "control refused")
    print(f"unmix guitest {'OK' if not fails else 'FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
