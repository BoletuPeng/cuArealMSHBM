"""test_read_gradient_emb.py — the one gradient reader for steps 2 and 3.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arealmshbm.data_io.fetch_data import read_gradient_emb


def test_reads_the_leading_components_as_fp32(tmp_path: Path):
    """An fp64 file comes back fp32: the reader converts, it does not
    pass the on-disk dtype through."""
    emb = np.random.default_rng(3).standard_normal((40, 8))
    assert emb.dtype == np.float64
    np.save(tmp_path / "g.npy", emb)
    a = read_gradient_emb(tmp_path / "g.npy", 5)
    assert a.shape == (40, 5)
    assert a.dtype == np.float32
    assert a.flags["C_CONTIGUOUS"]
    assert np.array_equal(a, emb[:, :5].astype(np.float32))


def test_a_path_that_is_not_npy_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match=r"must be the \.npy.*g\.dat"):
        read_gradient_emb(tmp_path / "g.dat", 5)


def test_missing_file_names_the_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match=r"g\.npy"):
        read_gradient_emb(tmp_path / "g.npy", 5)


def test_too_few_components(tmp_path: Path):
    np.save(tmp_path / "g.npy", np.zeros((4, 3), np.float32))
    with pytest.raises(ValueError, match=r"need >= 5"):
        read_gradient_emb(tmp_path / "g.npy", 5)
