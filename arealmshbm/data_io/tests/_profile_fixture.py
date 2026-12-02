"""_profile_fixture.py — write a synthetic binary ``(T, N, D)`` profile
for tests, through the production writer.

Packs each session with ``numpy.packbits(bitorder='little')`` (the
on-disk bit convention) and streams it into
:class:`~arealmshbm.data_io.profile_io.SubjectProfileStreamWriter`, so a
fixture file is exactly what step 1 writes.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from arealmshbm.data_io.profile_io import SubjectProfileStreamWriter


def write_binary_profile(path, arr_tnd) -> Path:
    """Write the binary ``(T, N, D)`` array ``arr_tnd`` (any dtype, every
    value 0 or 1) as a bitpacked ``.b2nd`` at ``path``."""
    arr = np.asarray(arr_tnd)
    if arr.ndim != 3:
        raise ValueError(f"expected (T, N, D); got shape {arr.shape}")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("a binary profile holds only 0 and 1")
    T, N, D = arr.shape
    packed = np.packbits(arr.astype(np.uint8), axis=-1, bitorder="little")
    with SubjectProfileStreamWriter(path, T=T, N=N, D_unpacked=D) as w:
        for t in range(T):
            w.write_session(t, packed[t])
    return Path(path)
