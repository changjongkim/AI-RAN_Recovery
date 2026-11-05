"""Run at the start of every Python process of a TDD pattern run (this directory first on PYTHONPATH, run_slot.sh).

The directory of the running script (/backstop_slot) comes before PYTHONPATH on sys.path, so the workers'
``from activity import activity_mask`` would find the runtime's own module.  This places activity.py of this
directory in sys.modules under the name ``activity`` first; every other import is unchanged.
"""
import importlib.util
import os
import sys

# N34: with REC_NRX_LOW_PRIORITY set, the recovery lanes (nrx_lane.py) connect to MPS at a lower client priority than
# the L1 workers, so the GPU runs the L1 kernels first.  The variable must be set before CUDA starts in the process.
if os.environ.get("REC_NRX_LOW_PRIORITY"):
    try:
        cmdline = open("/proc/self/cmdline", "rb").read().split(b"\0")
    except OSError:
        cmdline = []
    if any(part.endswith(b"nrx_lane.py") for part in cmdline):
        os.environ["CUDA_MPS_CLIENT_PRIORITY"] = "1"

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("activity", os.path.join(_here, "activity.py"))
_module = importlib.util.module_from_spec(_spec)
sys.modules["activity"] = _module
_spec.loader.exec_module(_module)
