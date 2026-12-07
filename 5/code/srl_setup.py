"""
Shared setup for the Assignment 5 drivers.

* Puts the bundled copy of simple_rl (../simple_rl, cloned from github.com/neevparikh/simple_rl)
  on the import path.
* simple_rl dates from 2020 and calls time.clock(), which Python 3.8 removed; it is mapped
  to time.perf_counter() here so the library runs unmodified on Python 3.11.
* pygame runs head-less (SDL dummy video driver) so the visualizer's frames can be saved
  to PNG files instead of being shown in a window that waits for key presses.
"""

import os
import sys
import time
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRL = os.path.join(ROOT, "simple_rl")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

if not hasattr(time, "clock"):
    time.clock = time.perf_counter

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"
sys.path.insert(0, SRL)


def load_example(name):
    """Import one of simple_rl/examples/*.py as a module (to reuse its generate_MDP)."""
    path = os.path.join(SRL, "examples", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
