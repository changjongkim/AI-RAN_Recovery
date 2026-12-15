"""Run at the start of every Python process of a real-time run with 3-4 users per cell (N35; this directory first on
PYTHONPATH, run_slot.sh).  The slot runtime (airan_cloudlab/scripts_for_node/backstop_slot, read only) handles any
number of users per cell; two things are added here without changing its files:

1. The profiles nv_mu3 and nv_mu4: the two-user profile nv_mu2 with users on DMRS ports (0, 2, 1) and (0, 2, 1, 3),
   the ports of the NRx fine-tuned for four users (nrx_large_mu4.cfg).  ul_profiles of the runtime is loaded under its
   own name with the two profiles added, before any worker imports it.
3. N40: the two-user profiles nv_mu2_m4..m9 (QPSK rates of the MCS ladder), and with REC_QPSK_ENGINE set, a second
   TensorRT engine in mu_radio.MuNrxPath for the QPSK levels of link adaptation (the QPSK output of the published NRx
   trained for QPSK and 16QAM, src/engines/n33); the 16QAM levels keep the engine of the config.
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
_mcs = int(os.environ.get("REC_USERS_MCS", "14"))        # E4: the MCS of the cells with three and four users
_profiles.NV_MU3 = replace(_profiles.NV_MU2, name="nv_mu3", ue_dmrs_ports=(0, 2, 1), mcs_index=_mcs)
_profiles.NV_MU4 = replace(_profiles.NV_MU2, name="nv_mu4", ue_dmrs_ports=(0, 2, 1, 3), mcs_index=_mcs)
_profiles.PROFILES.update({p.name: p for p in (_profiles.NV_MU3, _profiles.NV_MU4)})
_profiles.PROFILES.update({f"nv_mu2_m{m}": replace(_profiles.NV_MU2, name=f"nv_mu2_m{m}", mcs_index=m) for m in range(4, 10)})


def _patch_qpsk(module) -> None:
    """MuNrxPath with a second engine for the QPSK levels: add_level records the modulation of each level, and use()
    switches the engine and the bits per symbol with the level (the padded LLR buffers hold up to eight bits)."""
    path = os.environ.get("REC_QPSK_ENGINE")
    if not path:
        return
    cls = module.MuNrxPath
    init, add_level, use = cls.__init__, cls.add_level, cls.use

    def __init__(self, engine_path, profile, tb_size, stream, *a, **kw):
        init(self, engine_path, profile, tb_size, stream, *a, **kw)
        self.engine_main, self.bits_main = self.engine, self.bits
        self.engine_qpsk = module.NvEngine(path, stream=stream)
        if self.engine_qpsk.meta["num_tx"] != self.num_ue or self.engine_qpsk.meta.get("num_bits_per_symbol") != 2:
            raise ValueError(f"{path}: not a QPSK engine for {self.num_ue} users")
        self.engine_qpsk.capture_graph()
        self.levels[self.current]["bits"] = self.bits_main

    def add_level_(self, profile, tb_size):
        add_level(self, profile, tb_size)
        self.levels[profile.name]["bits"] = self.bits
        self.bits = self.levels[self.current]["bits"] if "bits" in self.levels.get(self.current, {}) else self.bits

    def use_(self, name):
        use(self, name)
        bits = self.levels[name].get("bits", 4)
        self.bits = bits
        self.engine = self.engine_qpsk if bits == 2 else self.engine_main

    cls.__init__, cls.add_level, cls.use = __init__, add_level_, use_
    module.REC_QPSK_ENGINE = path


def _patch_mu_radio(module) -> None:
    _patch_qpsk(module)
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
