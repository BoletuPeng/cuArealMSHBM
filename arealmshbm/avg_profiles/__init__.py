"""avg_profiles

Step-1 leaf — average RSFC profiles across (subject × session): fold
every packed session's set bits into fp32 sums, divide by the number of
(subject, session) slabs folded in, and write the canonical avg_profile
pair.

Backends (``backend=`` on the supercall; the accumulator's class):
    cpu — numba in-place accum + scale kernels on host sums.
    gpu — RawKernel packed accumulate + cupy in-place scale on device
          sums; cupy imported lazily.

Public API (``module.name``; import each name from its module, e.g.
``from arealmshbm.avg_profiles.avg_profiles import
HostPackedProfileAccumulator`` -- on the package, ``avg_profiles`` is
the supercall function, not the module):
    avg_profiles.HostPackedProfileAccumulator(V_lh, V_rh, D, num_sess)
    avg_profiles_gpu.PackedProfileAccumulator(V_lh, V_rh, D, num_sess)
        — host / device ``(V_h, D)`` fp32 sums; ``.add(sess_index,
        packed)`` is the profile leaf's ``on_packed`` hook, so the
        step-1 chain folds every session in as it is packed, on either
        backend.
    avg_profiles.avg_profiles_from_host_accumulator(acc, out_dir,
                  save=True)
    avg_profiles_gpu.avg_profiles_from_accumulator(acc, out_dir,
                  save=True)
        — turn the sums into the cohort mean (on GPU also the device
        fp32 means for ``generate_ini_params_gpu``) plus a background
        ``.npy`` write handle (``result.writer.wait()``).
    avg_profiles(out_dir, num_sub, num_sess, backend='cpu' | 'gpu')
        — the same mean from the per-subject ``.b2nd`` files on disk;
        ids in ``1..num_sub`` without one are skipped.

Reads (``avg_profiles`` only):
    <out_dir>/profiles_raw/sub<S>/sub<S>.profile.b2nd

Writes:
    <out_dir>/profiles/avg_profile/{lh,rh}_avg_profile.npy
    (raw fp32 ``(V_h, D)`` C-contig — consumed only by
    :mod:`arealmshbm.ini_params`)

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""

from .avg_profiles import AvgProfilesResult, avg_profiles

__all__ = ["AvgProfilesResult", "avg_profiles"]
