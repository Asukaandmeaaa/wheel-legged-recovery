"""Interactive MuJoCo sim-to-sim test of the trained robot standing policy."""
import argparse
import json
import math
import queue
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "references/go2w-supermimic")]
from recovery_training.hardware import ASSET_DIR, HARDWARE
from recovery_training.joints import ROBOT_DEFAULT_JOINT_POS, ROBOT_JOINT_NAMES, ROBOT_LEG_JOINT_NAMES, ROBOT_WHEEL_JOINT_NAMES
from recovery_training.standing_config import StandingConfig, apply_standing_impedance, clip_standing_action
from recovery_training.getup_policy import load_controller
from go2w_supermimic.core.policy import FRAME_DIM, frame, push_history

PHYSICS_DT = .005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
NAMES = ROBOT_LEG_JOINT_NAMES + ROBOT_WHEEL_JOINT_NAMES
TO_ENV = [NAMES.index(name) for name in ROBOT_JOINT_NAMES]
FALL_STARTS = {glfw.KEY_1: "left", glfw.KEY_2: "right", glfw.KEY_3: "back"}
DIRECTIONS = {glfw.KEY_UP: (1, 0), glfw.KEY_DOWN: (-1, 0),
              glfw.KEY_LEFT: (0, 1), glfw.KEY_RIGHT: (0, -1)}


def build_scene():
    urdf = ASSET_DIR / "urdf/robot.urdf"
    robot = ET.parse(urdf).getroot()
    # Remove robot visuals before the compiler sees any visual mesh paths.
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", discardvisual="false",
                  fusestatic="false", strippath="false", inertiafromgeom="false")
    for mesh in robot.iter("mesh"):
        mesh.set("filename", str((urdf.parent / mesh.get("filename")).resolve()))
    spec = mj.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    base = spec.body("base_link")
    base.add_freejoint(name="floating_base")
    base.pos = [0, 0, .5]
    for geom in spec.geoms:
        if geom.contype:
            geom.group = 0
            geom.friction = [.8, .005, .0001]
    spec.add_texture(name="daylight", type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.66,.80,.91],
                     rgb2=[.91,.94,.95], width=256, height=1536)
    spec.add_texture(name="tiles", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.68,.70,.71], rgb2=[.72,.74,.75], width=128, height=128)
    tiles = spec.add_material(name="floor_material", texrepeat=[1,1], texuniform=True, specular=.05)
    tiles.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0,0,.1],
                            material="floor_material", friction=[.8,.005,.0001])
    spec.visual.headlight.ambient[:] = [.30,.30,.30]
    spec.visual.headlight.diffuse[:] = [.30,.30,.30]
    spec.visual.rgba.fog[:] = [.86,.91,.94,1.]
    spec.visual.rgba.haze[:] = [.86,.91,.94,1.]
    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[2,-3,5], dir=[-.4,.55,-1],
                             diffuse=[.51,.50,.47], specular=[.12,.12,.12])
    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-2,3,3], dir=[.4,-.5,-1],
                             diffuse=[.16,.18,.21], specular=[.05,.05,.05], castshadow=False)
    model = spec.compile()
    for i in np.flatnonzero(model.geom_bodyid != 0):
        body = model.body(model.geom_bodyid[i]).name
        color = [.18,.44,.48] if body == "base_link" else [.42,.55,.60]
        model.geom_rgba[i,:3] = [.13,.15,.17] if body.endswith("_foot_Link") else color
    if (model.nq, model.nv) != (23, 22):
        raise ValueError("Expected a free trunk and 16 robot hinge joints")
    return model


class StandingTest:
    def __init__(self, checkpoint):
        self.model = build_scene()
        self.data = mj.MjData(self.model)
        self.base = self.model.body("base_link").id
        joints = [self.model.joint(name).id for name in NAMES]
        self.qpos = self.model.jnt_qposadr[joints]
        self.dofs = self.model.jnt_dofadr[joints]
        self.rest = np.array([next(value for pattern, value in ROBOT_DEFAULT_JOINT_POS.items()
                                   if re.fullmatch(pattern, name)) for name in NAMES])
        motors = json.loads((ASSET_DIR / HARDWARE["motor_curve_file"]).read_text())["motors"]
        self.curves = [np.array(motors[HARDWARE["actuators"][group]["curve"]]["peak_curve_rpm_nm"])
                       for group in ("legs", "wheels")]
        self.effort_limits = self.model.jnt_actfrcrange[joints, 1]
        self.actor = None
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.actor = load_controller(ckpt)
        self.settings = self.actor.standing_config if self.actor else StandingConfig()
        self.leg_kp, self.leg_kd, self.wheel_kd = self.settings.leg_kp, self.settings.leg_kd, self.settings.wheel_kd
        rest = torch.tensor(self.rest[:12], dtype=torch.float32)
        self.action_scale = self.settings.scales(rest)
        self.action_bounds = None
        self.leg_offset_bounds = None
        if self.settings.leg_soft_margin_deg:
            self.action_bounds = self.settings.action_bounds(rest, rest.new_tensor(self.model.jnt_range[joints[:12]]))
        if self.actor is not None and self.actor.leg_impedance:
            bounds = self.settings.action_bounds(rest, rest.new_tensor(self.model.jnt_range[joints[:12]]))
            self.leg_offset_bounds = tuple(bound * self.action_scale[:12] for bound in bounds)
        self.bias = torch.zeros(1, 12)
        self.command = torch.zeros(1, 3)
        self.wheel_bodies = [self.model.body(name.replace("_joint", "_Link")).id for name in ROBOT_WHEEL_JOINT_NAMES]
        self.wheel_cylinders = [self.model.geom(body.replace("_joint", "_Link_wheel_cylinder")).id
                                for body in ROBOT_WHEEL_JOINT_NAMES]
        self.floor = self.model.geom("floor").id
        self.push_height_m = .10
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos] = self.rest
        mj.mj_forward(self.model, self.data)
        self.action = torch.zeros(1, 16)
        self.physical_action = torch.zeros_like(self.action)
        self.encoder_anchor = None
        if self.actor is not None:
            self.history = torch.zeros(1, self.actor.history * FRAME_DIM)
        self.push = np.zeros(3)
        self.push_steps = 0
        self.push_profile = None
        self.step_index = 0
        self.origin = self.data.xpos[self.base,:2].copy()
        self.loads = np.zeros((DECIMATION, 4))
        self.stable_ticks = 0
        self.limit_unloaded_power = False

    def reset_fallen(self, side, jitter=0.):
        self.reset()
        roll = math.radians({"left": 90, "right": -90, "back": 180}[side] + jitter)
        self.data.qpos[2] = .70
        self.data.qpos[3:7] = [math.cos(roll / 2), math.sin(roll / 2), 0, 0]
        mj.mj_forward(self.model, self.data)
        for _ in range(round(2.0 / PHYSICS_DT)):
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.origin = self.data.xpos[self.base, :2].copy()

    @torch.inference_mode()
    def update_policy(self):
        d = self.data
        # A free joint stores angular velocity in body coordinates. The last
        # row of base-to-world rotation projects downward gravity into the body.
        s = np.zeros(38, dtype=np.float32)
        s[1:4] = -d.xmat[self.base].reshape(3,3)[2]
        s[7:10] = d.qvel[3:6]
        s[10:22] = d.qpos[self.qpos[:12]] - self.rest[:12]
        s[22:34] = d.qvel[self.dofs[:12]]
        latest = frame(torch.from_numpy(s)[None], self.action[:, TO_ENV], self.command, self.bias)
        self.history = push_history(self.history, latest, self.actor.history)
        action = clip_standing_action(self.actor(self.history), self.action_bounds)
        physical = action * self.action_scale
        if self.actor.wheel_hold or self.actor.leg_impedance:
            offset = None
            if self.actor.wheel_hold:
                wheels = torch.as_tensor(d.qpos[self.qpos[12:]], dtype=torch.float32)[None]
                margin = self.actor.wheel_hold["angle_window_rad"]
                offset = torch.zeros_like(wheels) if self.encoder_anchor is None else (self.encoder_anchor - wheels).clamp(-margin, margin)
                self.encoder_anchor = wheels + offset
            physical = apply_standing_impedance(
                physical, self.physical_action[:, :12], torch.from_numpy(s)[None],
                torch.tensor([np.linalg.norm(d.qvel[:2])], dtype=torch.float32),
                torch.as_tensor(self.loads.max(axis=0), dtype=torch.float32)[None], self.leg_offset_bounds,
                offset, self.actor.wheel_hold, self.actor.leg_impedance)
            action = physical / self.action_scale
        self.action, self.physical_action = action, physical

    def start_push(self, direction, force, duration, shape=None):
        self.push[:2] = np.asarray(direction) * force
        self.push_steps = max(1, round(duration / PHYSICS_DT))
        self.push_profile = None
        if (shape or getattr(self, "push_shape", "square")) == "half-sine":
            # Average the continuous force in each physics step so the impulse is exact.
            edges = np.linspace(0., np.pi, self.push_steps + 1)
            self.push_profile = -np.diff(np.cos(edges)) * (self.push_steps / np.pi)
        self.stable_ticks = 0

    def measure_loads(self):
        row = self.loads[self.step_index % len(self.loads)]
        row.fill(0)
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            g1, g2 = contact.geom
            if self.floor not in (g1, g2):
                continue
            body = self.model.geom_bodyid[g2 if g1 == self.floor else g1]
            if body in self.wheel_bodies:
                mj.mj_contactForce(self.model, self.data, i, wrench)
                world_z = contact.frame.reshape(3,3)[:,2] @ wrench[:3]
                row[self.wheel_bodies.index(body)] += world_z if g1 == self.floor else -world_z

    def step(self):
        d = self.data
        if self.actor is not None and self.step_index % DECIMATION == 0:
            self.update_policy()
        act = self.physical_action.numpy()[0]
        vel = d.qvel[self.dofs]
        tau = np.empty(16)
        tau[:12] = self.leg_kp * (self.rest[:12] + act[:12] - d.qpos[self.qpos[:12]]) - self.leg_kd * vel[:12]
        if self.limit_unloaded_power:
            # Bound active drive on unloaded joints. Retain dissipative torque.
            unloaded = np.repeat(self.loads[(self.step_index - 1) % DECIMATION] < 10., 3)
            driving = unloaded & (tau[:12] * vel[:12] >= 0.)
            limit = np.minimum(3., 8. / np.maximum(np.abs(vel[:12]), .01))
            tau[:12] = np.where(driving, np.clip(tau[:12], -limit, limit), tau[:12])
        tau[12:] = self.wheel_kd * (act[12:] - vel[12:])
        for slots, curve in zip((slice(0,12),slice(12,16)), self.curves):
            cap = np.interp(np.abs(vel[slots]) * 30 / np.pi, curve[:,0], curve[:,1])
            peak = self.effort_limits[slots]
            cap = np.minimum(cap, peak)
            forward = vel[slots] >= 0
            tau[slots] = np.clip(tau[slots], np.where(forward, -peak, -cap), np.where(forward, cap, peak))
        d.qfrc_applied.fill(0)
        d.qfrc_applied[self.dofs] = tau
        if self.push_steps:
            point = d.xipos[self.base] + [0., 0., self.push_height_m]
            force = self.push if self.push_profile is None else self.push * self.push_profile[-self.push_steps]
            mj.mj_applyFT(self.model, d, force, np.zeros(3), point, self.base, d.qfrc_applied)
            self.push_steps -= 1
        # The passive viewer independently writes mouse forces to xfrc_applied.
        mj.mj_step(self.model, d)
        self.measure_loads()
        self.step_index += 1
        if self.step_index % DECIMATION == 0:
            mj.mj_kinematics(self.model, d)
            supported = self.settings.settled_wheels(self.standing_loads).all()
            quiet = (self.tilt < 15 and np.linalg.norm(d.qvel[:2]) < .2 and np.linalg.norm(d.qvel[3:6]) < .5
                     and supported)
            self.stable_ticks = self.stable_ticks + 1 if quiet else 0

    @property
    def tilt(self):
        return np.degrees(np.arccos(np.clip(self.data.xmat[self.base,8], -1., 1.)))

    @property
    def standing_loads(self):
        return self.loads.mean(axis=0) if self.settings.high_impulse else self.loads.max(axis=0)

    @property
    def supported(self):
        return int((self.loads.max(axis=0) >= 10).sum())

    def wheel_geometry(self):
        centers = self.data.geom_xpos[self.wheel_cylinders]
        body = (centers - self.data.xpos[self.base]) @ self.data.xmat[self.base].reshape(3, 3)
        tracks = body[::2, 1] - body[1::2, 1]
        camber_sin = np.abs(self.data.geom_xmat[self.wheel_cylinders, 8]).max()
        camber = np.degrees(np.arcsin(np.clip(camber_sin, 0, 1)))
        return body, tracks, camber

    def wheel_stance_text(self):
        _, (front, rear), camber = self.wheel_geometry()
        return f"Track F/R {100*front:.1f}/{100*rear:.1f} cm    Max wheel camber {camber:.1f} deg"


def native_viewer(test, strength, duration):
    events = queue.SimpleQueue()
    m, d = test.model, test.data
    with mujoco.viewer.launch_passive(m, d, key_callback=events.put,
                                      show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            view.cam.lookat[:] = [0, 0, .30]
            view.cam.azimuth, view.cam.elevation, view.cam.distance = 130, -18, 2.1
        print("窗口已就绪。方向键施加脉冲， [ / ] 调力度，R 复位。鼠标左键双击机身后 Ctrl + 右键拖动，松开撤力。", flush=True)
        deadline = time.monotonic()
        while view.is_running():
            view.sync()
            while not events.empty():
                key = events.get()
                if key in DIRECTIONS:
                    test.start_push(DIRECTIONS[key], strength, duration)
                    print(f"t={d.time:.2f}s  水平推力 {test.push[:2]} N，持续 {test.push_steps * PHYSICS_DT:.3f} s", flush=True)
                elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    strength = max(0., strength + (10 if key == glfw.KEY_RIGHT_BRACKET else -10))
                elif key in FALL_STARTS:
                    test.reset_fallen(FALL_STARTS[key])
                elif key == glfw.KEY_R:
                    test.reset()
            for _ in range(DECIMATION):
                test.step()
            if test.step_index % 20 == 0:
                mouse = np.linalg.norm(d.xfrc_applied[:,:3], axis=1).max()
                drift = np.linalg.norm(d.xpos[test.base,:2] - test.origin)
                view.set_texts((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                                "Arrow keys: push    [ / ]: force    R: stand    1/2/3: left/right/back\nMouse: double-click trunk, Ctrl + right drag\n"
                                f"Pulse {strength:.0f} N x {duration:g} s    Mouse {mouse:.0f} N\n"
                                f"Tilt {test.tilt:.1f} deg    Speed {np.linalg.norm(d.qvel[:2]):.2f} m/s    Drift {drift:.2f} m\n"
                                f"Wheels loaded {test.supported}/4    Settled {test.stable_ticks * CONTROL_DT:.2f} s\n"
                                f"{test.wheel_stance_text()}", ""))
            deadline += CONTROL_DT
            time.sleep(max(0., deadline - time.monotonic()))
            deadline = max(deadline, time.monotonic() - CONTROL_DT)


def arrow_viewer(test, strength, duration, *, recovery=False):
    if not glfw.init():
        raise RuntimeError("Cannot open GLFW display")
    try:
        window = glfw.create_window(1100, 760, "MuJoCo : robot - Arrow Push", None, None)
        if window is None:
            raise RuntimeError("Cannot create MuJoCo window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        camera = mj.MjvCamera()
        camera.lookat[:] = [0, 0, .30]
        camera.azimuth, camera.elevation, camera.distance = 130, -18, 2.1
        if recovery:
            camera.distance = 2.7
        options = mj.MjvOption()
        scene = mj.MjvScene(test.model, maxgeom=1024)
        font = mj.mjtFontScale.mjFONTSCALE_200 if recovery else mj.mjtFontScale.mjFONTSCALE_150
        renderer = mj.MjrContext(test.model, font)
        drag_start = None
        aim = np.zeros(2)
        last_cursor = np.zeros(2)

        def fire(vector):
            magnitude = np.linalg.norm(vector)
            if magnitude:
                test.start_push(vector / magnitude, magnitude, duration)
                print(f"水平推力 {magnitude:.0f} N，世界坐标 XY {vector.round(1)} N，"
                      f"持续 {test.push_steps * PHYSICS_DT:.3f} s", flush=True)

        def update_aim(cursor):
            # Map screen right and up onto the horizontal plane at the robot.
            heading = np.radians(camera.azimuth)
            forward = np.array([np.cos(heading), np.sin(heading)])
            right = np.array([forward[1], -forward[0]])
            dx, dy = cursor - drag_start
            aim[:] = dx * right - dy * forward  # one newton per window pixel

        def mouse_button(window, button, action, mods):
            nonlocal drag_start, last_cursor
            last_cursor = np.array(glfw.get_cursor_pos(window))
            if button != glfw.MOUSE_BUTTON_RIGHT:
                return
            if action == glfw.PRESS:
                drag_start = last_cursor.copy()
                aim.fill(0)
            elif drag_start is not None:
                update_aim(last_cursor)
                if np.linalg.norm(aim) >= 3:
                    fire(aim)
                drag_start = None
                aim.fill(0)

        def motion(window, x, y):
            nonlocal last_cursor
            cursor = np.array([x, y])
            if drag_start is not None:
                update_aim(cursor)
            elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
                dx, dy = (cursor - last_cursor) / max(1, glfw.get_window_size(window)[1])
                mj.mjv_moveCamera(test.model, mj.mjtMouse.mjMOUSE_ROTATE_V, dx, dy, scene, camera)
            last_cursor = cursor

        def cancel_drag(window, focused):
            nonlocal drag_start
            if not focused:
                drag_start = None
                aim.fill(0)

        def keypress(window, key, scancode, action, mods):
            nonlocal strength
            if action != glfw.PRESS:
                return
            if key in DIRECTIONS:
                fire(np.array(DIRECTIONS[key]) * strength)
            elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                strength = max(0., strength + (10 if key == glfw.KEY_RIGHT_BRACKET else -10))
            elif key in FALL_STARTS:
                cancel_drag(window, False)
                test.reset_fallen(FALL_STARTS[key])
            elif key == glfw.KEY_R:
                cancel_drag(window, False)
                test.reset()
            elif key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)

        def scroll(window, dx, dy):
            mj.mjv_moveCamera(test.model, mj.mjtMouse.mjMOUSE_ZOOM, 0., -.05 * dy, scene, camera)

        glfw.set_mouse_button_callback(window, mouse_button)
        glfw.set_cursor_pos_callback(window, motion)
        glfw.set_key_callback(window, keypress)
        glfw.set_scroll_callback(window, scroll)
        glfw.set_window_focus_callback(window, cancel_drag)
        print("右键拖动瞄准，松开推一次。左键旋转视角，滚轮缩放，R 复位。", flush=True)
        deadline = time.monotonic()
        while not glfw.window_should_close(window):
            glfw.poll_events()
            vector = aim if drag_start is not None else test.push[:2]
            show_arrow = drag_start is not None or test.push_steps > 0
            for _ in range(DECIMATION):
                test.step()
            if recovery:
                camera.lookat[:2] += .45 * (test.data.qpos[:2] - camera.lookat[:2])
            mj.mjv_updateScene(test.model, test.data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
            if show_arrow and np.linalg.norm(vector) >= 3:
                start = test.data.xipos[test.base] + [0., 0., .22]
                tip = start + np.array([*vector, 0.]) * .002
                arrow = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(arrow, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), start,
                                np.eye(3).ravel(), np.array([1., .38, .04, 1.], dtype=np.float32))
                mj.mjv_connector(arrow, mj.mjtGeom.mjGEOM_ARROW, .018, start, tip)
                scene.ngeom += 1
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mjr_render(rect, scene, renderer)
            mode = "Aiming" if drag_start is not None else "Push"
            force = np.linalg.norm(vector) if show_arrow else 0.
            if recovery:
                # At 200% the longest status row (FALL_DAMPING) needs about 750 px.
                narrow = rect.width < 760
                gap = "\n" if narrow else "    "
                phase = test.phase.name if narrow else f"Controller: {test.phase.name}"
                hud = f"{phase}{gap}Tilt {test.tilt:.0f} deg    Wheels {test.supported}/4"
                controls = (f"{mode} {force:.0f} N{gap}Arrow keys {strength:.0f} N{gap}[ / ] adjust\n"
                            f"Right drag: push{gap}R: reset    1/2/3: release")
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, controls, "", renderer)
            else:
                drift = np.linalg.norm(test.data.xpos[test.base, :2] - test.origin)
                hud = (f"Right drag: aim   Release: push   Left drag: orbit   R: stand    1/2/3: left/right/back\n"
                       f"{mode} {force:.0f} N    Duration {duration:g} s    Arrow keys {strength:.0f} N  [ / ]\n"
                       f"Tilt {test.tilt:.1f} deg    Speed {np.linalg.norm(test.data.qvel[:2]):.2f} m/s    Drift {drift:.2f} m\n"
                       f"Wheels loaded {test.supported}/4    Settled {test.stable_ticks * CONTROL_DT:.2f} s\n"
                       f"{test.wheel_stance_text()}")
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, hud, "", renderer)
            glfw.swap_buffers(window)
            deadline += CONTROL_DT
            time.sleep(max(0., deadline - time.monotonic()))
            deadline = max(deadline, time.monotonic() - CONTROL_DT)
        renderer.free()
    finally:
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    controller = parser.add_mutually_exclusive_group()
    controller.add_argument("--checkpoint", type=Path, default=ROOT / "runs/stand_30k_s42/model_30000.pt")
    controller.add_argument("--nominal", action="store_true", help="hold the robot default stance with PD under gravity")
    parser.add_argument("--force", type=float, default=120, help="keyboard pulse magnitude in N")
    parser.add_argument("--duration", type=float, default=.2, help="keyboard pulse duration in seconds")
    parser.add_argument("--start", choices=("standing", "left", "right", "back"), default="standing")
    parser.add_argument("--native-mouse", action="store_true", help="use MuJoCo's native continuous mouse perturbation")
    args = parser.parse_args()
    if not (np.isfinite(args.force) and args.force >= 0 and np.isfinite(args.duration) and args.duration >= PHYSICS_DT):
        parser.error("Require finite force >= 0 and duration >= 0.005 s")
    torch.set_num_threads(1)
    viewer = native_viewer if args.native_mouse else arrow_viewer
    test = StandingTest(None if args.nominal else args.checkpoint)
    if args.start != "standing":
        test.reset_fallen(args.start)
    viewer(test, args.force, args.duration)


if __name__ == "__main__":
    main()
