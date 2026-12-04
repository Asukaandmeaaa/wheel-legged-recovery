"""Collect physically simulated, near-demonstration states for robot get-up imitation."""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_getup_references import measure_segment
from scripts.evaluate_getup_bc import record
from scripts.mujoco_getup_reference import GetupTest
from .recovery_controller import Phase
from scripts.mujoco_standing import CONTROL_DT, DECIMATION, NAMES, PHYSICS_DT, mj
from .getup_bc import Examples, clip_examples, leg_geometry
from .getup_reference_policy import TARGET_SLEW
from .getup_references import load_references


# The teacher is a recorded command sequence and has no recovery feedback of
# its own. Stop labeling as soon as the contact motion departs its local phase.
NEIGHBORHOOD = dict(orientation_deg=12., height_m=.05, leg_rad=.20,
                    angular_rad_s=1.5, linear_m_s=.75, leg_rad_s=4.)


def _deviation(test, clip, tick):
    root = clip['root_state'][tick]
    q = test.data.qpos[3:7]
    ref_q = root[3:7].astype(np.float64)
    ref_q /= np.linalg.norm(ref_q)
    ang_world = np.empty(3)
    mj.mju_rotVecQuat(ang_world, test.data.qvel[3:6], q)
    return dict(
        orientation_deg=np.degrees(2. * np.arccos(np.clip(abs(np.dot(q, ref_q)), 0., 1.))),
        height_m=abs(test.data.qpos[2] - root[2]),
        leg_rad=np.max(np.abs(test.data.qpos[test.qpos[:12]] - clip['joint_pos'][tick, :12])),
        angular_rad_s=np.linalg.norm(ang_world - root[10:13]),
        linear_m_s=np.linalg.norm(test.data.qvel[:3] - root[7:10]),
        leg_rad_s=np.max(np.abs(test.data.qvel[test.dofs[:12]] - clip['joint_vel'][tick, :12])),
    )


class _MixedRollout(GetupTest):
    @torch.inference_mode()
    def update_policy(self):
        previous_target = self.target
        super().update_policy()
        if self.mode != self.getup_mode:
            return  # The real controller owns the handoff and everything after it.
        reference = self.demo.action[self.tick:self.tick + 1]
        # Project the reference target from the command actually applied last
        # tick. Preserve the archived command bit-for-bit wherever reachable;
        # redundant round trips through tanh or floats change contact dynamics.
        desired = self.stance + reference[:, :12] * .25
        delta = desired - previous_target
        slew = TARGET_SLEW * CONTROL_DT
        target = (previous_target + delta.clamp(-slew, slew)).clamp(self.lower, self.upper)
        reachable = (delta.abs() <= slew) & (desired >= self.lower) & (desired <= self.upper)
        teacher = torch.cat((torch.where(reachable, reference[:, :12], (target - self.stance) * 4.),
                             reference[:, 12:]), dim=1)
        target = self.stance + teacher[:, :12] * .25
        if self.tick >= self.prefix_ticks:
            span = torch.where(target >= self.stance, self.upper - self.stance, self.stance - self.lower)
            bounded = torch.cat(((target - self.stance) / span, teacher[:, 12:]), dim=1)
            leg_scale = span * (1. - bounded[:, :12].square()).clamp_min(.05)
            self.rows.append(Examples(self.history, previous_target, teacher, bounded.clamp(-.999999, .999999).atanh(),
                                      leg_scale, self.demo.driven_history[self.tick:self.tick + 1]))
        fraction = 1. if self.tick < self.prefix_ticks else self.teacher_fraction
        if fraction == 1.:
            self.action, self.fsm.target = teacher, target
        elif fraction > 0.:
            self.action = torch.lerp(self.action, teacher, fraction)
            self.fsm.target = self.stance + self.action[:, :12] * .25
        self.fsm.action = self.action
        self.physical_action = self.action * self.fsm.getup_scale
        # At fraction zero preserve the viewer's decoded student action/target exactly.

    @torch.inference_mode()
    def rollout(self, clip, demo, prefix_ticks, teacher_fraction):
        self.demo, self.prefix_ticks, self.teacher_fraction = demo, prefix_ticks, teacher_fraction
        self.rows = []
        # Offline labels start from a measured state in the expert data.
        # The deployment and blind evaluation entry points never restore a clip.
        self.reset()
        state = clip["root_state"][0]
        self.data.qpos[:7] = state[:7]
        self.data.qvel[:3] = state[7:10]
        self.data.qpos[self.qpos] = clip["joint_pos"][0]
        self.data.qvel[self.dofs] = clip["joint_vel"][0]
        mj.mj_forward(self.model, self.data)
        self.data.qvel[3:6] = self.data.xmat[self.base].reshape(3,3).T @ state[10:13]
        mj.mj_forward(self.model, self.data)
        self.fsm.phase.fill_(Phase.GETUP)
        self.fsm.target = torch.tensor(clip["joint_pos"][:1,:12]).clamp(self.lower,self.upper)
        for _ in range(self.actor.history - 1):
            self.fsm.past = self.fsm.observation(self.measured_state())
        trace = np.empty((len(demo.action) * DECIMATION + 1, 62))
        wrench = np.empty(6)
        record(self, trace[0], wrench)
        reason = 'clip_end'
        for self.tick in range(len(self.demo.action)):
            error = _deviation(self, clip, self.tick)
            if any(not np.isfinite(value) for value in error.values()):
                raise RuntimeError(f"Nonfinite physical state in {clip['side']} at tick {self.tick}")
            outside = [key for key, bound in NEIGHBORHOOD.items() if error[key] > bound]
            if outside:
                reason = 'outside:' + ','.join(outside)
                break
            for _ in range(DECIMATION):
                self.step()
                record(self, trace[self.step_index], wrench)
            if self.mode != self.getup_mode:
                reason = 'handoff'
                break
        # Screen at 200 Hz with the same joint/contact/total rotation limits as
        # autonomous testing. Drop the violating interval and its entire suffix.
        # Even one unsafe substep can occur between two nearby 50 Hz samples.
        audit = measure_segment(trace[:self.step_index + 1], *self.joint_bounds.T,
                                self.motion_limits, PHYSICS_DT)
        violations = audit['first_violation_s']
        if violations:
            first_bad_step = round(min(violations.values()) / PHYSICS_DT)
            safe_ticks = max(0, first_bad_step - 1) // DECIMATION
            self.rows = self.rows[:max(0, safe_ticks - prefix_ticks)]
            reason = 'motion_limit'
        stats = dict(side=clip['side'], expert_prefix_ticks=prefix_ticks, teacher_fraction=teacher_fraction,
                     samples=len(self.rows), last_tick=self.tick, stopped=reason, first_motion_violations_s=violations,
                     final_deviation={key: float(value) for key, value in error.items()})
        return self.rows, stats


class RolloutCollector:
    """Labels are local open-loop references; side and tick never enter the actor input."""
    def __init__(self, checkpoint: Path, manifest: Path):
        self.test = _MixedRollout(checkpoint)
        ids = [self.test.model.joint(name).id for name in NAMES[:12]]
        self.test.joint_bounds = self.test.model.jnt_range[ids]
        self.test.motion_limits = json.loads(manifest.read_text())['screening']
        self.clips = [clip for clip in load_references(manifest) if clip['kind'] == 'full']
        geometry = leg_geometry()
        self.demos = [clip_examples(clip, *geometry) for clip in self.clips]

    @torch.no_grad()
    def collect(self, actor, teacher_fraction: float, rng: np.random.Generator):
        """Collect one blended release and one later branch per side using the latest actor."""
        if not 0. <= teacher_fraction <= 1.:
            raise ValueError('teacher_fraction must be in [0, 1]')
        self.test.getup.load_state_dict(actor.state_dict())
        by_side, stats = {}, []
        for clip, demo in zip(self.clips, self.demos):
            side = clip['side']
            rows = []
            prefix = int(rng.uniform(.18, .75) * len(demo.action))
            for start in (0, prefix):
                samples, summary = self.test.rollout(clip, demo, start, teacher_fraction)
                rows.extend(samples)
                stats.append(summary)
            if not rows:
                raise RuntimeError(f'No accepted states collected from the matched {side} release: {stats[-2:]}')
            # Regular tensors can safely be passed to autograd on the training side.
            by_side[side] = Examples(*(torch.cat(field) for field in zip(*rows)))
        return by_side, stats
