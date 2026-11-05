"""Activity masks of the slot runtime with one more mode, ``pattern`` (Section 5.9 of the Reverb paper, UL-heavier TDD
patterns in the real-time runs).

``activity: {mode: pattern, pattern: DDSUU}`` makes period k active when character k mod len(pattern) is U, for every
cell (TDD cells are synchronized).  The run uses ``period_ms`` 0.5, one slot per period, so each uplink slot of the
pattern is released at its own time and the downlink and special slots carry no PUSCH.  DDDSU in this mode releases
one uplink slot every 2.5 ms, as the runs with ``period_ms`` 2.5.  Every other mode is the runtime's own module
(airan_cloudlab/scripts_for_node/backstop_slot/activity.py, read only, at /backstop_slot in the slot container).
src/runtime/pattern/run_slot.sh puts this directory first on PYTHONPATH, so the workers import this module.
"""

from __future__ import annotations

import importlib.util

import numpy as np

_spec = importlib.util.spec_from_file_location("activity_runtime", "/backstop_slot/activity.py")
_runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runtime)
step_levels = _runtime.step_levels


def activity_mask(config: dict) -> np.ndarray:
    spec = config.get("activity") or {}
    if spec.get("mode") == "pattern":
        pattern = str(spec["pattern"])
        cells, periods = len(config["cells"]), int(config["periods"])
        uplink = np.array([pattern[k % len(pattern)] == "U" for k in range(periods)], dtype=bool)
        return np.repeat(uplink[None, :], cells, axis=0)
    return _runtime.activity_mask(config)
