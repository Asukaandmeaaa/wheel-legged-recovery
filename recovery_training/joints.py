"""Robot joint naming and standing pose used by the simulators."""
from .hardware import HARDWARE


ROBOT_LEGS = ("FL", "FR", "RL", "RR")
ROBOT_JOINT_NAMES = [f"{leg}_{joint}_joint" for leg in ROBOT_LEGS for joint in ("hip", "thigh", "calf", "foot")]
ROBOT_LEG_JOINT_NAMES = [name for name in ROBOT_JOINT_NAMES if "_foot_" not in name]
ROBOT_WHEEL_JOINT_NAMES = [f"{leg}_foot_joint" for leg in ROBOT_LEGS]

ROBOT_DEFAULT_JOINT_POS = HARDWARE["default_joint_pos"]
