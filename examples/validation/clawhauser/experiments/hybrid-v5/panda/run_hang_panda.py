"""run_hybrid_hang.py (the fixed-action Clawhauser rod hang) with the Franka Panda standing in for the AIRBOT.

Same arguments as run_hybrid_hang.py. Only the ``arm_gripper`` module is swapped, as in simpact-panda/worker.py.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALIBRATION = Path("/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
sys.path[:0] = [str(HERE), str(CALIBRATION)]
import arm_gripper_panda  # noqa: E402

sys.modules["arm_gripper"] = arm_gripper_panda
sys.path.insert(0, str(HERE.parent / "simpact-panda"))
import fitted_per_part  # noqa: E402,F401  (per-part moduli in the live material check)
script = CALIBRATION / "run_hybrid_hang.py"
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
