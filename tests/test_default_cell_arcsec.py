"""Tests for the automatic image cell size.

Hand calculation: at 1498.96229 MHz the wavelength is 0.2 m. For umax = 1000 m,
0.5 * 0.2 / 1000 = 1e-4 rad = 20.62648 arcsec, and one fifth is 4.12530 arcsec.

Several (field, data description) groups count once each: windows at 1, 1 and
2.001 GHz average to 1.333667 GHz, which gives 4.63659 arcsec for umax = 1000 m.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from dsa110_continuum.imaging import cli_utils

FREQ_HZ = 1_498_962_290.0
EXPECTED_ARCSEC = 4.12530
EXPECTED_GROUPS_ARCSEC = 4.63659
NAN = float("nan")


def _import_or_skip(name):
    """Skip on any ImportError; importorskip differs between pytest 7.4 and 9."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        pytest.skip(f"cannot import {name}: {exc}")


def _uvw(umax=1000.0, nrow=4):
    uvw = np.zeros((nrow, 3))
    uvw[:, 0] = 10.0 if umax else 0.0
    uvw[-1] = [-umax, 2500.0, 50.0]
    return uvw


def _use_ms(monkeypatch, uvw, daskms, windows=((FREQ_HZ - 1e6, FREQ_HZ + 1e6),), groups=((0, 0),), spw_ids=None):
    """Stand in for x.ms, whose rows cycle through the (field, data description) groups."""
    rows = np.array([groups[i % len(groups)] for i in range(len(uvw))]).reshape(-1, 2)
    columns = {
        "x.ms": {"UVW": uvw, "FIELD_ID": rows[:, 0], "DATA_DESC_ID": rows[:, 1]},
        "x.ms::DATA_DESCRIPTION": {
            "SPECTRAL_WINDOW_ID": np.arange(len(windows)) if spw_ids is None else np.array(spw_ids)
        },
        "x.ms::SPECTRAL_WINDOW": {"CHAN_FREQ": [np.array(w) for w in windows]},
    }

    class Table:
        def __init__(self, path, readonly=True):
            if path not in columns:
                raise RuntimeError(f"unknown table {path}")
            self.columns = columns[path]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def nrows(self):
            return len(next(iter(self.columns.values())))

        def getcol(self, name, start=0, nrow=-1):
            values = self.columns[name][start : None if nrow < 0 else start + nrow]
            if len({np.shape(v) for v in values}) > 1:
                raise RuntimeError("shapes not conforming")
            return np.array(values)

        def getcell(self, name, row):
            if not 0 <= row < self.nrows():
                raise RuntimeError(f"no such row {row}")  # as casatools does
            return self.columns[name][row]

    def xds_from_ms(path, columns=None, chunks=None):
        if chunks is not None and "row" not in chunks:
            raise ValueError(f"No row chunking scheme found in {chunks}!")
        return [
            SimpleNamespace(
                UVW=SimpleNamespace(
                    data=SimpleNamespace(compute=lambda g=g: uvw[(rows == g).all(axis=1)])
                ),
                attrs={"FIELD_ID": g[0], "DATA_DESC_ID": g[1]},
            )
            for g in groups
        ]

    monkeypatch.setattr(cli_utils, "table", Table)
    monkeypatch.setitem(
        sys.modules, "daskms", SimpleNamespace(xds_from_ms=xds_from_ms) if daskms else None
    )


@pytest.mark.parametrize("daskms", [True, False])
@pytest.mark.parametrize("nrow", [4, 10_001])
def test_known_baseline(monkeypatch, caplog, daskms, nrow):
    """Both routes use every row and give the hand-calculated value."""
    _use_ms(monkeypatch, _uvw(nrow=nrow), daskms)
    assert cli_utils.default_cell_arcsec("x.ms") == pytest.approx(EXPECTED_ARCSEC, abs=1e-4)
    assert ("using CASA tables" in caplog.text) is not daskms


@pytest.mark.parametrize("daskms", [True, False])
@pytest.mark.parametrize(
    "windows",
    [
        pytest.param([(1e9, 1e9), (2.001e9, 2.001e9), (4e9, 4e9)], id="unused-window"),
        pytest.param([(1e9,), (2e9, 2.001e9, 2.002e9), (4e9,)], id="unequal-channels"),
        pytest.param([(1e9, NAN), (2.001e9, 2.001e9), (4e9, 4e9)], id="some-nan"),
    ],
)
def test_several_groups(monkeypatch, daskms, windows):
    """Each observed (field, data description) group counts once, whichever route reads it."""
    uvw = _uvw(nrow=9)
    uvw[0, 0] = NAN
    _use_ms(monkeypatch, uvw, daskms, windows, groups=[(0, 0), (1, 0), (0, 1)])
    assert cli_utils.default_cell_arcsec("x.ms") == pytest.approx(EXPECTED_GROUPS_ARCSEC, abs=1e-4)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("daskms", [True, False])
def test_all_nan_group_is_ignored(monkeypatch, daskms):
    """A group with no usable frequency or UVW does not affect the others."""
    uvw = _uvw(nrow=4)
    uvw[::2, 0] = NAN
    windows = [(NAN, NAN), (FREQ_HZ, FREQ_HZ)]
    _use_ms(monkeypatch, uvw, daskms, windows, groups=[(0, 0), (0, 1)])
    assert cli_utils.default_cell_arcsec("x.ms") == pytest.approx(EXPECTED_ARCSEC, abs=1e-4)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("daskms", [True, False])
@pytest.mark.parametrize(
    "path, umax, freq",
    [
        ("missing.ms", 1000.0, FREQ_HZ),
        ("x.ms", 0.0, FREQ_HZ),
        ("x.ms", NAN, FREQ_HZ),
        ("x.ms", 1000.0, NAN),
    ],
)
def test_failure_raises(monkeypatch, daskms, path, umax, freq):
    """An undetermined cell size is an error, not a guessed value."""
    _use_ms(monkeypatch, _uvw(umax=umax, nrow=1), daskms and path == "x.ms", [(freq,)])
    with pytest.raises(RuntimeError, match="Set cell_arcsec explicitly"):
        cli_utils.default_cell_arcsec(path)


@pytest.mark.parametrize("daskms", [True, False])
@pytest.mark.parametrize("bad_id", [-1, 99])
@pytest.mark.parametrize("column", ["DATA_DESC_ID", "SPECTRAL_WINDOW_ID"])
def test_id_out_of_range_raises(monkeypatch, daskms, column, bad_id):
    """An ID that points at no row is an error, not another row's frequency."""
    ids = {"groups": [(0, bad_id)]} if column == "DATA_DESC_ID" else {"spw_ids": [bad_id]}
    _use_ms(monkeypatch, _uvw(), daskms, **ids)
    with pytest.raises(RuntimeError, match="Set cell_arcsec explicitly"):
        cli_utils.default_cell_arcsec("x.ms")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_no_rows_raises(monkeypatch):
    """The CASA adapter returns a 1-D empty UVW for a table with no rows."""
    _use_ms(monkeypatch, np.array([]), daskms=False)
    with pytest.raises(RuntimeError, match="Set cell_arcsec explicitly"):
        cli_utils.default_cell_arcsec("x.ms")


def _choose_reader(monkeypatch, use_daskms):
    if use_daskms:
        _import_or_skip("daskms")
    else:
        monkeypatch.setitem(sys.modules, "daskms", None)


def _write_ms(casatools, tmp_path, windows, scans):
    """Simulate a two-antenna Measurement Set and give it the known UVW values."""
    path = str(tmp_path / "known.ms")
    sm, me = casatools.simulator(), casatools.measures()
    sm.open(path)
    sm.setconfig(
        telescopename="VLA",
        x=[0.0, 100.0],
        y=[0.0, 0.0],
        z=[0.0, 0.0],
        dishdiameter=[4.7, 4.7],
        mount=["alt-az"],
        antname=["A", "B"],
        coordsystem="local",
        referencelocation=me.position("ITRF", "-2409150.4m", "-4478573.1m", "3838617.3m"),
    )
    for i, (freq, nchan) in enumerate(windows):
        sm.setspwindow(
            spwname=f"S{i}",
            freq=f"{freq}Hz",
            deltafreq="1MHz",
            freqresolution="1MHz",
            nchannels=nchan,
            stokes="XX YY",
        )
    sm.setfeed("perfect X Y")
    for i in range(2):
        direction = me.direction("J2000", "10h0m0s", f"{37 + i}d0m0s")
        sm.setfield(sourcename=f"f{i}", sourcedirection=direction)
    sm.settimes(
        integrationtime="10s",
        usehourangle=True,
        referencetime=me.epoch("UTC", "2026/01/01/00:00:00"),
    )
    for i, (field, window) in enumerate(scans):
        sm.observe(f"f{field}", f"S{window}", starttime=f"{60 * i}s", stoptime=f"{60 * i + 40}s")
    sm.close()
    tb = casatools.table()
    tb.open(path, nomodify=False)
    tb.putcol("UVW", _uvw(nrow=tb.nrows()).T)
    tb.close()
    return path


@pytest.mark.parametrize("use_daskms", [True, False])
@pytest.mark.parametrize(
    "windows, scans, expected",
    [
        pytest.param([(FREQ_HZ, 1)], [(0, 0)], EXPECTED_ARCSEC, id="one-window"),
        pytest.param(
            [(1e9, 1), (2e9, 3), (4e9, 1)],
            [(0, 0), (1, 0), (0, 1)],
            EXPECTED_GROUPS_ARCSEC,
            id="unequal-and-unused-windows",
        ),
    ],
)
def test_real_ms(monkeypatch, caplog, tmp_path, use_daskms, windows, scans, expected):
    """Both readers give the hand-calculated value on a Measurement Set on disk."""
    casatools = _import_or_skip("casatools")
    _choose_reader(monkeypatch, use_daskms)
    path = _write_ms(casatools, tmp_path, windows, scans)
    assert cli_utils.default_cell_arcsec(path) == pytest.approx(expected, abs=1e-4)
    assert ("using CASA tables" in caplog.text) is not use_daskms


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("use_daskms", [True, False])
@pytest.mark.parametrize(
    "column, bad_id",
    [
        ("DATA_DESC_ID", -1),
        ("DATA_DESC_ID", 99),
        ("SPECTRAL_WINDOW_ID", -1),
        ("SPECTRAL_WINDOW_ID", 99),
        (None, None),
    ],
)
def test_real_ms_failure_raises(monkeypatch, tmp_path, use_daskms, column, bad_id):
    """Out-of-range IDs and a table with no rows raise on a Measurement Set on disk."""
    casatools = _import_or_skip("casatools")
    _choose_reader(monkeypatch, use_daskms)
    path = _write_ms(casatools, tmp_path, [(FREQ_HZ, 1)], [(0, 0)])
    tb = casatools.table()
    tb.open(f"{path}/DATA_DESCRIPTION" if column == "SPECTRAL_WINDOW_ID" else path, nomodify=False)
    if column:
        tb.putcol(column, np.full(tb.nrows(), bad_id))
    else:
        path = str(tmp_path / "empty.ms")
        tb.copy(path, deep=True, norows=True).close()
    tb.close()
    with pytest.raises(RuntimeError, match="Set cell_arcsec explicitly"):
        cli_utils.default_cell_arcsec(path)


AUTO_ARCSEC = 2.5924


@pytest.mark.parametrize(
    "tier, cell, expected, reads",
    [
        ("development", None, 4 * AUTO_ARCSEC, 1),
        ("development", "auto", 4 * AUTO_ARCSEC, 1),
        ("development", AUTO_ARCSEC, AUTO_ARCSEC, 0),
        ("development", 3.0, 3.0, 0),
        ("standard", "auto", AUTO_ARCSEC, 1),
        ("standard", 3.0, 3.0, 0),
    ],
)
def test_image_ms_cell_size(monkeypatch, tmp_path, tier, cell, expected, reads):
    """Only an automatic cell size is coarsened, and only it needs the UV data."""
    from dsa110_continuum.imaging import cli_imaging
    from dsa110_continuum.utils import runtime_safeguards, validation

    estimate = MagicMock(return_value=AUTO_ARCSEC)
    if cell == 3.0:
        estimate.side_effect = RuntimeError("unreadable UV data")
    run_wsclean = MagicMock()
    subtable = MagicMock()
    subtable.__enter__.return_value = SimpleNamespace(
        getcol=MagicMock(side_effect=KeyError("PHASE_DIR")), nrows=lambda: 1
    )
    monkeypatch.setattr(runtime_safeguards, "check_casa6_python", lambda: True)
    monkeypatch.setattr(validation, "validate_corrected_data_quality", lambda path: [])
    monkeypatch.setattr(cli_imaging, "validate_ms", MagicMock())
    monkeypatch.setattr(cli_imaging, "prepare_temp_environment", None)
    monkeypatch.setattr(cli_imaging, "detect_datacolumn", lambda path: "DATA")
    monkeypatch.setattr(cli_imaging, "derive_extent_deg", lambda: 3.5)
    monkeypatch.setattr(cli_imaging, "casatables", SimpleNamespace(table=lambda *a, **k: subtable))
    monkeypatch.setattr(cli_imaging, "default_cell_arcsec", estimate)
    monkeypatch.setattr(cli_imaging, "run_wsclean", run_wsclean)

    cli_imaging.image_ms(
        "x.ms", imagename=str(tmp_path / "img"), cell_arcsec=cell, quality_tier=tier
    )

    used = run_wsclean.call_args.kwargs
    assert used["cell_arcsec"] == pytest.approx(expected)
    assert 0 <= used["imsize"] - 3.5 * 3600 / expected < 2
    assert estimate.call_count == reads
