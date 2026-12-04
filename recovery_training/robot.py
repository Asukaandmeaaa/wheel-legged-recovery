"""Robot articulation configured from the local hardware profile."""
import json
import math
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.utils import clone

from .robot_actuator import RobotActuatorCfg
from .collision_filters import filter_adjacent_links
from .hardware import ASSET_DIR, HARDWARE
from .joints import ROBOT_DEFAULT_JOINT_POS, ROBOT_JOINT_NAMES, ROBOT_LEGS, ROBOT_LEG_JOINT_NAMES, ROBOT_WHEEL_JOINT_NAMES


with (ASSET_DIR / HARDWARE["motor_curve_file"]).open(encoding="utf-8") as stream:
    _motor_data = json.load(stream)


def _motor_cfg(group, joint_names, stiffness, damping):
    motor = HARDWARE["actuators"][group]
    motor_name = motor["curve"]
    effort, speed = motor["effort_nm"], motor["speed_rad_s"]
    return RobotActuatorCfg(
        joint_names_expr=joint_names,
        stiffness=stiffness,
        damping=damping,
        effort_limit=effort,
        effort_limit_sim=effort,
        velocity_limit=speed,
        velocity_limit_sim=1.e9,  # No solver clamp at the motor's no-load speed during an impact.
        torque_speed_curve=[
            (rpm * math.pi / 30.0, torque)
            for rpm, torque in _motor_data["motors"][motor_name]["peak_curve_rpm_nm"]
        ],
        motor_profile=f"{_motor_data['profile']}:{motor_name}",
    )


@clone
def spawn_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    # Minimal headless Isaac experiences may omit the URDF importer dependency.
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.urdf")
    prim = sim_utils.spawn_from_urdf(prim_path, cfg, translation, orientation, **kwargs)
    joints = [j.get("name") for j in ET.parse(cfg.asset_path).getroot().findall("joint")
              if j.get("type") != "fixed"]
    count = filter_adjacent_links(prim, joints)
    print(f"[robot] Explicitly excluded {count} adjacent body collision pairs.")
    return prim


ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        func=spawn_robot, self_collision=True, fix_base=False, merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=str(ASSET_DIR / "urdf/robot.urdf"), activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.50), joint_pos=ROBOT_DEFAULT_JOINT_POS.copy(), joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": _motor_cfg("legs", [".*_(hip|thigh|calf)_joint"], 100.0, 2.0),
        "wheels": _motor_cfg("wheels", [".*_foot_joint"], 0.0, 1.0),
    },
)
