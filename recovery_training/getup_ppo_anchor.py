"""PPO on active get-up actions, with GAE and a critic over the full episode."""
import math
import torch


class GetupPPO:
    def __init__(self, ppo, env, total_updates, completed, target_kl):
        self.ppo, self.env = ppo, env
        self.total_updates, self.completed = total_updates, completed
        self.initial_lr = ppo.learning_rate
        self.target_kl = target_kl
        self.controlled = torch.zeros_like(ppo.storage.advantages, dtype=torch.bool)

    def __getattr__(self, name):
        return getattr(self.ppo, name)

    def process_env_step(self, rewards, dones, infos):
        self.controlled[self.storage.step, :, 0].copy_(self.env.applied_getup_action)
        self.ppo.process_env_step(rewards, dones, infos)

    def update(self):
        storage = self.storage
        adv = storage.returns - storage.values
        n = self.controlled.sum().clamp_min(1)
        mean = (adv * self.controlled).sum() / n
        centered = (adv - mean) * self.controlled
        std = (centered.square().sum() / n).sqrt().clamp_min(1e-8)
        storage.advantages = centered / std * (adv.numel() / n)
        t = min(1., self.completed / max(1, self.total_updates - 1))
        self.ppo.learning_rate = self.initial_lr * (.1 + .45 * (1. + math.cos(math.pi * t)))
        for group in self.optimizer.param_groups:
            group["lr"] = self.ppo.learning_rate
        # Saturated actions can hide large raw changes in an already trained
        # actor. Bound each update on the actual on-policy GETUP observations.
        mask = self.controlled.squeeze(-1)
        obs = storage.observations[mask]
        old_mu, old_sigma = storage.mu[mask], storage.sigma[mask]
        actor_params = [*self.policy.actor.parameters(), self.policy.log_std]
        old_params = [p.detach().clone() for p in actor_params]
        stats = self.ppo.update()
        with torch.no_grad():
            if obs.shape[0]:
                for attempt in range(12):
                    mu = self.policy.actor(obs)
                    sigma = self.policy.log_std.exp()
                    kl = ((sigma / old_sigma).log() + (old_sigma.square() + (old_mu - mu).square())
                          / (2 * sigma.square()) - .5).sum(-1).mean().item()
                    if kl <= self.target_kl:
                        break
                    for p, prior in zip(actor_params, old_params):
                        p.lerp_(prior, .5 if attempt < 11 else 1.)
                stats["actor_kl"] = kl if attempt < 11 or kl <= self.target_kl else 0.
        stats["getup_action_fraction"] = self.controlled.float().mean().item()
        self.completed += 1
        return stats
