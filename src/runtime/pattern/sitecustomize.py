"""Run at the start of every Python process of a TDD pattern run (this directory first on PYTHONPATH, run_slot.sh).

The directory of the running script (/backstop_slot) comes before PYTHONPATH on sys.path, so the workers'
``from activity import activity_mask`` would find the runtime's own module.  This places activity.py of this
directory in sys.modules under the name ``activity`` first; every other import is unchanged.
"""
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("activity", os.path.join(_here, "activity.py"))
_module = importlib.util.module_from_spec(_spec)
sys.modules["activity"] = _module
_spec.loader.exec_module(_module)
