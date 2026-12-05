"""Make ms-panda/transfer/render_replay_panda.py from hanson-genesis render_replay.py (Panda MJCF instead of AIRBOT URDF)."""
T = "/workspace/diagen/clawhauser-task"
G = f"{T}/hanson-genesis/examples/validation/clawhauser/transfer"
X = f"{T}/ms-panda/transfer"
src = open(f"{G}/render_replay.py").read()
src = src.replace(
    "HERE = Path(__file__).resolve().parent\nsys.path.insert(0, str(HERE.parent))\nimport arm as robot  # noqa: E402\n",
    f'HERE = Path("{G}")  # the hanson-genesis transfer dir (geometry helpers, task layout)\nsys.path.insert(0, str(HERE.parent))\n',
)
src = src.replace(
    "TASK = HERE.parents[4]\n",
    "TASK = HERE.parents[4]\n"
    'PANDA_MJCF = TASK / "simpact/part-aware-sim-control/assets/embodiments/panda/panda_standalone.xml"\n'
    'ARM_JOINTS = tuple(f"robot0_joint{k}" for k in range(1, 8))\n'
    'FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")\n',
)
a = src.index("    arm = scene.add_entity(\n        morph=gs.morphs.URDF(")
b = src.index("    statics = {s[")
src = src[:a] + (
    "    arm = scene.add_entity(\n"
    "        morph=gs.morphs.MJCF(file=str(PANDA_MJCF), collision=True, pos=tuple(base[:3]), quat=wxyz(base[3:])),\n"
    "        material=gs.materials.Rigid(),  # never stepped: posed with set_dofs_position only\n"
    "        surface=gs.surfaces.Default(vis_mode=\"visual\"),\n"
    '        name="arm",\n'
    "    )\n"
) + src[b:]
src = src.replace("robot.ARM_JOINTS + robot.FINGER_JOINTS", "ARM_JOINTS + FINGER_JOINTS")
src = src.replace('"Genesis full-FEM replay', '"Genesis full-FEM replay (Panda)')
assert "robot." not in src and "g2_" not in src
open(f"{X}/render_replay_panda.py", "w").write(src)
print("wrote", f"{X}/render_replay_panda.py")

# Render-only MJCF: Genesis draws MuJoCo collision geoms too (robosuite colours them green/blue), so drop them and
# point the asset dirs at the original folder.
import re
mjcf = f"{T}/simpact/part-aware-sim-control/assets/embodiments/panda"
xml = open(f"{mjcf}/panda_standalone.xml").read()
n = len(re.findall(r'<geom[^>]*name="[^"]*_collision"[^>]*/>', xml))
xml = re.sub(r'\s*<geom[^>]*name="[^"]*_collision"[^>]*/>', "", xml)
xml = xml.replace('meshdir="."', f'meshdir="{mjcf}"').replace('texturedir="."', f'texturedir="{mjcf}"').replace('assetdir="."', f'assetdir="{mjcf}"')
open(f"{X}/panda_render.xml", "w").write(xml)
src = open(f"{X}/render_replay_panda.py").read()
src = src.replace(
    'PANDA_MJCF = TASK / "simpact/part-aware-sim-control/assets/embodiments/panda/panda_standalone.xml"',
    f'PANDA_MJCF = Path("{X}/panda_render.xml")  # panda_standalone.xml without its {n} collision geoms',
)
open(f"{X}/render_replay_panda.py", "w").write(src)
print("render mjcf without", n, "collision geoms")
