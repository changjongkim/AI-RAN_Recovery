"""Run at the start of every Python process of a real-time run with 3-4 users per cell (N35; this directory first on
PYTHONPATH, run_slot.sh).  The slot runtime (airan_cloudlab/scripts_for_node/backstop_slot, read only) handles any
number of users per cell; two things are added here without changing its files:

1. The profiles nv_mu3 and nv_mu4: the two-user profile nv_mu2 with users on DMRS ports (0, 2, 1) and (0, 2, 1, 3),
   the ports of the NRx fine-tuned for four users (nrx_large_mu4.cfg).  ul_profiles of the runtime is loaded under its
   own name with the two profiles added, before any worker imports it.
2. With REC_LS_FACTOR set, mu_radio.MuNrxPath takes the factor of its "fast" channel estimate from that file
   (src/runtime/users/ls_factor.py) instead of fitting it to the pyAerial LS estimator.  The pyAerial estimator
   despreads the frequency OCC of two users in one CDM group, whereas the NRx was trained with y/p per pilot RE
   (the NVlabs code); with two users on ports 0 and 2 both are the same.
"""
import importlib.abc
import importlib.util
import os
import sys
from dataclasses import replace

_spec = importlib.util.spec_from_file_location("ul_profiles", "/backstop_slot/ul_profiles.py")
_profiles = importlib.util.module_from_spec(_spec)
sys.modules["ul_profiles"] = _profiles
_spec.loader.exec_module(_profiles)
_profiles.NV_MU3 = replace(_profiles.NV_MU2, name="nv_mu3", ue_dmrs_ports=(0, 2, 1))
_profiles.NV_MU4 = replace(_profiles.NV_MU2, name="nv_mu4", ue_dmrs_ports=(0, 2, 1, 3))
_profiles.PROFILES.update({p.name: p for p in (_profiles.NV_MU3, _profiles.NV_MU4)})


def _patch_mu_radio(module) -> None:
    path = os.environ.get("REC_LS_FACTOR")
    if not path:
        return
    original = module.MuNrxPath._ls_fast

    def _ls_fast(self, rx_slot, slot):
        if slot not in self.ls_factor:
            import cupy as cp
            import numpy as np
            factor = np.load(path)
            if factor.shape[2] != self.num_ue:
                raise ValueError(f"{path}: factor for {factor.shape[2]} users, the cell has {self.num_ue}")
            with self.stream:
                self.ls_factor[slot] = cp.asarray(factor)
            self.stream.synchronize()
        return original(self, rx_slot, slot)

    module.MuNrxPath._ls_fast = _ls_fast
    module.REC_LS_FACTOR = path


class _MuRadioFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "mu_radio":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _patch_mu_radio(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _MuRadioFinder())
