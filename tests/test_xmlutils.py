"""Tests for the pyrevs.xmlutils class."""

import datetime
import numpy as np
import pytest
import pyrevs.utils.xmlutils as pxml


def test_castTypes():
    """Test manual type casting of XML elements."""
    elem = pxml.new_element("test", 1)
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], int)
    elem = pxml.new_element("test", 1.0)
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], float)
    elem = pxml.new_element("test", complex(2, 1))
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], complex)
    elem = pxml.new_element("test", True)
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], bool)
    elem = pxml.new_element("test", "test")
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], str)
    elem = pxml.new_element("test", np.ones(2))
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], np.ndarray)
    elem = pxml.new_element("test", np.ones(5, dtype=int))
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], np.ndarray)
    elem = pxml.new_element("test", np.ones(5, dtype=bool))
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], np.ndarray)
    elem = pxml.new_element("test", {"key1": "val1", "key2": "val2", "key3": 1, "key4": 1.0})
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], dict)
    elem = pxml.new_element("test", datetime.datetime.now(tz=datetime.timezone.utc))
    casted_elem = pxml.manual_cast(elem)
    assert isinstance(casted_elem[1], datetime.datetime)
    elem = pxml.new_element("test", [1, 1])
    with pytest.raises(Exception):
        casted_elem = pxml.manual_cast(elem)


def test_castSnapshot():
    """Test casting of XML trajectory snapshot."""
    snap = pxml.make_xml_snapshot(1, 0.0, 1.0, 0.0, 10.0)
    time, score, noise, state = pxml.read_xml_snapshot(snap)
    assert time == 0.0
    assert score == 1.0
    assert noise == 0.0
    assert state == 10.0


def test_write_and_read_trajectory(tmp_path):
    """A written XML trajectory reads back identically, without leftover temporary file."""
    path = tmp_path / "traj.xml"
    params = {"step_size": 0.01, "sparse_freq": 2, "chkfile_format": "xml", "chkfile_dump_all": None}
    snaps = [(0.01 * k, 0.1 * k, np.array([k, -k], dtype=float), None if k % 2 else 0.5 * k) for k in range(4)]
    pxml.write_trajectory(path, "traj000001_0000", params, snaps)
    assert not (tmp_path / "traj.xml.tmp").exists()

    header, read = pxml.read_trajectory(path)
    assert header == {"id": "traj000001_0000", "params": params}
    assert len(read) == len(snaps)
    for (t, s, noise, state), (te, se, noisee, statee) in zip(read, snaps, strict=True):
        assert t == te
        assert s == se
        assert np.array_equal(noise, noisee)
        assert state == statee


def test_rewrite_trajectory(tmp_path):
    """Writing again replaces the whole XML trajectory."""
    path = tmp_path / "traj.xml"
    pxml.write_trajectory(path, "traj000001_0000", {}, [(0.0, 0.0, 0.0, 1.0), (0.1, 0.2, 0.0, None)])
    pxml.write_trajectory(path, "traj000001_0000", {}, [(0.0, 0.0, 0.0, 1.0)])
    header, read = pxml.read_trajectory(path)
    assert header["params"] == {}
    assert read == [(0.0, 0.0, 0.0, 1.0)]
