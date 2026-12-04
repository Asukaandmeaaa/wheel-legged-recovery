"""Flat robot dynamics with supervised endpoint wheel loads in FL/FR/RL/RR order."""
import torch
from torch import nn
from torch.nn import functional as F

from go2w_supermimic.core.replay import Replay
from go2w_supermimic.core.train import Learner, update
from go2w_supermimic.core.world_model import ACTION_DIM, STATE_DIM, Go2WWorldModel
from .checkpoint import policy_format
from .standing_actor import StandingActor


class StandingReplay(Replay):
    def __init__(self, length, num_envs, device, history_dim, lateral_replay=False):
        super().__init__(length, num_envs, device, history_dim)
        self.lateral_replay = lateral_replay
        self.data["wheel_loads_n"] = self.data["state"].new_zeros(length, num_envs, 4)

    def sample(self, batch, window, keys=None):
        if not self.lateral_replay or batch < 2:
            return super().sample(batch, window, keys)
        if not 1 <= window <= self.size:
            raise ValueError("Not enough transitions for a window")
        # Keep half of each batch uniform. For the rest, prefer windows starting
        # during, or shortly before, a strong lateral pulse in the same episode.
        n_focus = batch // 2
        device = self.data["context"].device
        count = batch - n_focus + 8 * n_focus
        start = torch.randint(self.size - window + 1, (count,), device=device)
        envs = torch.randint(self.data["context"].shape[1], (count,), device=device)
        oldest = self.cursor if self.size == self.length else 0
        start = (oldest + start) % self.length
        uniform = batch - n_focus
        ticks = (start[uniform:, None] + torch.arange(min(window, 10), device=device)) % self.length
        ids = envs[uniform:, None]
        valid = self.data["valid"][ticks, ids, 0].cumprod(1).bool()
        pulse = ((self.data["context"][ticks, ids, 1].abs() >= 400.) & valid).any(1)
        priority = pulse.float() + torch.rand(pulse.shape, device=device)
        selected = torch.cat((torch.arange(uniform, device=device), uniform + priority.topk(n_focus).indices))
        times = (start[selected, None] + torch.arange(window, device=device)) % self.length
        return {k: v[times, envs[selected, None]] for k, v in self.data.items() if keys is None or k in keys}

    def sample_world_model(self, batch, window):
        return self.sample(batch, window, ("state", "action", "previous", "context", "next",
                                           "pose", "valid", "wheel_loads_n"))


class StandingWorldModel(Go2WWorldModel):
    def __init__(self, hidden):
        super().__init__(hidden)
        self.load_head = nn.Sequential(nn.Linear(STATE_DIM + ACTION_DIM, 64), nn.SiLU(),
                                       nn.Linear(64, 4), nn.Softplus())

    def wheel_loads(self, state, action):
        # Endpoint kinematics and the held PD targets distinguish uneven static loading.
        x = torch.cat((state, action), -1)
        width = x.shape[-1]
        x = ((x - self.input_norm.mean[:width]) / self.input_norm.scale[:width]).clamp(-10, 10)
        return 50. * self.load_head(x)

    def checkpoint(self):
        return {"format": "standing-wheel-loads-v1", "hidden": self.hidden, "model": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        model = cls(checkpoint["hidden"]).to(device)
        weights = checkpoint["model"]
        # A flat dynamics checkpoint can initialize the shared 38D model alone.
        model.load_state_dict(weights, strict="load_head.0.weight" in weights)
        return model


class StandingLearner(Learner):
    checkpoint_format = staticmethod(policy_format)

    def __init__(self, args):
        super().__init__(args, actor_class=StandingActor)
        self.model_class = StandingWorldModel
        self.model = StandingWorldModel(args.wm_hidden).to(args.device)
        self.optimizers[0] = torch.optim.Adam(self.model.net.parameters(), lr=args.lr)
        self.optimizers.append(torch.optim.Adam(self.model.load_head.parameters(), lr=args.lr))
        self.load_loss = None

    def fit(self, batch):
        self.optimizers[3].zero_grad(set_to_none=True)
        loss = super().fit(batch)
        valid = batch["valid"].squeeze(-1).bool().cumprod(1).bool()
        if not valid.any():
            self.load_loss = None
            return loss
        loads = self.model.wheel_loads(batch["next"][valid], batch["action"][valid])
        # Softplus represents nonnegative newtons. Robust loss in 50 N units discounts short impacts.
        load_loss = F.smooth_l1_loss(loads / 50., batch["wheel_loads_n"][valid] / 50.)
        if update(self.optimizers[3], load_loss, self.model.load_head.parameters()):
            self.load_loss = load_loss.item()
        else:
            self.skipped_updates += 1
            self.load_loss = None
        return loss
