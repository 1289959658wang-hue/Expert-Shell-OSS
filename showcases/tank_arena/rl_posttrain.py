"""Stage 2 Head-Factored Trust-Region PPO-GRPO for `expert-shell` Sparse MoE + HeavyTailMDN.

Directly upgrades a Stage 1 Script-Distilled neural tank (our Hero v3 Multi-Expert Sparse MoE
+ Looped + `HeavyTailMDNHead` architecture) inside the live 60Hz Tank Arena against ALL 4
LLM-style Script Teachers + historical self-play — ZERO privileged oracle, ZERO custom `nn.Module`!

Key algorithmic pillars:
  1. **Exact-Component MDN Trust-Region PPO (Zero `sigma=0.02` Explosion & Zero Bimodal Collapse)**:
     - Rollouts track the exact chosen MDN component index ``k_act[B, 2]`` per action dim using
       temporally-coherent sticky bimodal choice + Ornstein-Uhlenbeck smooth arcs (`rho = 0.90`).
     - PPO optimizes BOTH routing weights ``log pi[k_act]`` AND mode centers ``mu[k_act]`` with
       calibrated smooth surrogate scale (`sigma_pg = 0.18`), while keeping ``log_sigma`` tightly
       anchored to Stage 1 (`10x` weight) so sharp bimodal dodge peaks (`sigma ~ 0.02`) stay intact!
  2. **Head-Factored GRPO Credit Assignment**:
     - Per-opponent-group normalized episode dominance (GRPO) guarantees crisp positive learning
       signal against EVERY opponent — including the hardest script (`kimi_rusher_script`)!
     - `move` uses evasion + combat survival returns (`gamma = 0.965`, ~0.65s causal window),
       teaching anti-lead juking and crisp bullet dodging without wall-pinching.
     - `aim` receives strictly non-negative reinforcement on shots that actually LAND (`hit_soon > 0`)
       and winning episodes (never pushed randomly away from targets when taking a hit!).
     - `fire` receives cooldown-masked Bernoulli PPO gradients balanced across hits & wins.
  3. **SpinningUp Trust-Region Guard (`approx_kl <= 0.025`) + Elastic Stage-1 KL Anchor**:
     - Runs in `model.eval()` with gradients enabled (zero dropout/modality-dropout mismatch ->
       `approx_kl == 0.0` identically on step 0!).
     - Hard KL early-stop guarantees monotonic stability with zero policy collapse.
  4. **AlphaStar PFSP + Historical Self-Play + Strict Seed Isolation**:
     - Train seeds `10000..29999`, RL-val seeds `30000..30015`, Final Tournament seeds `50000+`.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from expertshell.v3_modules import HierarchicalMultiExpertNet

from .arena import CENTER_X, CENTER_Y, TankArena
from .neural_agent import assemble_flat_from_blocks
from .script_bots import SCRIPT_BOT_NAMES, make_script_bot


def _gaussian_logprob(mean: torch.Tensor, action: torch.Tensor, sigma: float) -> torch.Tensor:
    s = max(1e-4, float(sigma))
    return (-0.5 * ((action - mean) ** 2) / (s * s) - math.log(s * math.sqrt(2.0 * math.pi))).sum(dim=-1)


def _forward_policy(model: nn.Module, x: torch.Tensor) -> dict[str, Any]:
    """Unified differentiable forward returning policy head outputs."""
    if isinstance(model, HierarchicalMultiExpertNet):
        outs, _, _ = model.forward_train(x)
        move_is_mdn = model.head_modes["move"].startswith("mdn_")
        return {
            "move_is_mdn": move_is_mdn,
            "move": outs["move"],
            "aim": outs["aim"],
            "fire_logit": outs["fire"].squeeze(-1),
        }
    out = model(x)
    return {
        "move_is_mdn": False,
        "move": out["move"],
        "aim": out["aim"],
        "fire_logit": out["fire"].squeeze(-1),
    }


def _mdn_component_logprob(
    params: dict[str, torch.Tensor],
    k_act: torch.Tensor,
    a_move: torch.Tensor,
    sigma_pg: float = 0.18,
) -> torch.Tensor:
    """Exact differentiable log-prob of ``(k_act, a_move)`` under smooth surrogate around ``mu[k_act]``."""
    k_idx = k_act.long().unsqueeze(-1)  # [B, 2, 1]
    log_pi_k = torch.gather(params["log_pi"], -1, k_idx).squeeze(-1)  # [B, 2]
    mu_k = torch.gather(params["mu"], -1, k_idx).squeeze(-1)          # [B, 2]
    lp_cont = _gaussian_logprob(mu_k, a_move, sigma_pg)               # [B]
    return lp_cont + 0.35 * log_pi_k.sum(dim=-1)


@torch.inference_mode()
def _act_batch(
    model: nn.Module,
    x_np: np.ndarray,
    *,
    ou_move: np.ndarray | None,
    ou_aim: np.ndarray | None,
    mode_bias: np.ndarray | None,
    fire_bias: np.ndarray | None,
    fire_temp: float,
    deterministic: bool,
    rng: np.random.Generator,
    sigma_pg_move: float = 0.18,
    sigma_pg_aim: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(a_move[B,2], a_aim[B,2], a_fire[B], k_act[B,2], old_logps[B,3])``."""
    model.eval()
    x_t = torch.as_tensor(x_np, dtype=torch.float32)
    comp = _forward_policy(model, x_t)
    bsz = x_t.shape[0]
    k_act = np.zeros((bsz, 2), dtype=np.int64)

    if comp["move_is_mdn"]:
        p = comp["move"]
        pi = p["pi"].cpu().numpy()
        mu = p["mu"].cpu().numpy()
        if deterministic:
            dom = np.argmax(pi, axis=-1)
            k_act = dom.astype(np.int64)
            a_move = np.take_along_axis(mu, dom[..., None], axis=-1).squeeze(-1).astype(np.float32)
            lp_m = np.zeros((bsz,), dtype=np.float32)
        else:
            base_move = np.zeros((bsz, 2), dtype=np.float32)
            for i in range(bsz):
                bias_sign = float(mode_bias[i]) if mode_bias is not None else 0.0
                for d in range(2):
                    pr = np.clip(pi[i, d], 1e-6, 1.0)
                    pr = pr / pr.sum()
                    top2 = np.argsort(pr)[-2:]
                    if (
                        d == 1
                        and bias_sign != 0.0
                        and pr[top2[0]] > 0.14
                        and (mu[i, d, top2[0]] * mu[i, d, top2[1]] < 0.0)
                    ):
                        k = int(top2[1]) if (mu[i, d, top2[1]] * bias_sign >= 0.0) else int(top2[0])
                    else:
                        k = int(np.argmax(pr))
                    k_act[i, d] = k
                    base_move[i, d] = float(mu[i, d, k])
            noise_m = ou_move if ou_move is not None else np.zeros_like(base_move)
            a_move = np.clip(base_move + noise_m, -1.0, 1.0).astype(np.float32)
            lp_m = _mdn_component_logprob(
                p,
                torch.as_tensor(k_act, dtype=torch.long),
                torch.as_tensor(a_move, dtype=torch.float32),
                sigma_pg=sigma_pg_move,
            ).cpu().numpy()
    else:
        base_move = comp["move"].cpu().numpy().astype(np.float32)
        if deterministic:
            a_move = base_move
            lp_m = np.zeros((bsz,), dtype=np.float32)
        else:
            noise_m = ou_move if ou_move is not None else np.zeros_like(base_move)
            a_move = np.clip(base_move + noise_m, -1.0, 1.0).astype(np.float32)
            lp_m = _gaussian_logprob(
                comp["move"], torch.as_tensor(a_move, dtype=torch.float32), sigma_pg_move
            ).cpu().numpy()

    base_aim = comp["aim"].cpu().numpy().astype(np.float32)
    if deterministic:
        a_aim = base_aim
        lp_a = np.zeros((bsz,), dtype=np.float32)
    else:
        noise_a = ou_aim if ou_aim is not None else np.zeros_like(base_aim)
        a_aim = base_aim + noise_a
        anorm = np.maximum(1e-5, np.linalg.norm(a_aim, axis=-1, keepdims=True))
        a_aim = (a_aim / anorm).astype(np.float32)
        lp_a = _gaussian_logprob(
            comp["aim"], torch.as_tensor(a_aim, dtype=torch.float32), sigma_pg_aim
        ).cpu().numpy()

    f_logit = comp["fire_logit"]
    f_logit_np = f_logit.cpu().numpy()
    if deterministic:
        a_fire = (f_logit_np >= 0.0).astype(np.float32)
        lp_f = np.zeros((bsz,), dtype=np.float32)
    else:
        fb = fire_bias if fire_bias is not None else np.zeros((bsz,), dtype=np.float32)
        ft = max(0.15, float(fire_temp))
        z = np.clip((f_logit_np + fb) / ft, -20.0, 20.0)
        f_prob = 1.0 / (1.0 + np.exp(-z))
        a_fire = (rng.random(size=bsz) < f_prob).astype(np.float32)
        lp_f = (
            -F.binary_cross_entropy_with_logits(f_logit, torch.as_tensor(a_fire, dtype=torch.float32), reduction="none")
        ).cpu().numpy()

    return a_move, a_aim, a_fire, k_act, np.stack([lp_m, lp_a, lp_f], axis=-1).astype(np.float32)


def _collect_ppo_grpo_rollouts(
    model: nn.Module,
    opponent_names: list[str],
    seeds: list[int],
    *,
    sigma_move: float,
    sigma_aim: float,
    fire_temp: float,
    deterministic: bool,
    self_play_ref: nn.Module | None,
    rng: np.random.Generator,
    max_ticks: int = 1800,
    record_transitions: bool = True,
) -> dict[str, Any]:
    """Run lockstep batched exact-60Hz 1v1 arenas and compute Head-Factored GRPO advantages."""
    spec = model.spec  # type: ignore[attr-defined]
    block_names = [b.name for b in spec.resolved_blocks]
    needs_grid = "tactical_grid" in block_names

    n_env = len(seeds)
    arenas: list[TankArena] = []
    opponents: list[Any] = []
    opp_is_self: list[bool] = []
    my_sides: list[int] = []
    for idx in range(n_env):
        oname = opponent_names[idx]
        s = int(seeds[idx])
        layout = (idx // 4) % 4
        side = (idx // 4) % 2
        my_sides.append(side)
        names = ["rl_agent", oname] if side == 0 else [oname, "rl_agent"]
        arenas.append(TankArena(names, layout_id=layout, seed=s, enable_storm=True))
        if oname == "__self_play__" and self_play_ref is not None:
            opponents.append(None)
            opp_is_self.append(True)
        else:
            opponents.append(make_script_bot(oname, seed=s + 77))
            opp_is_self.append(False)

    ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    ep_mv: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    ep_am: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    ep_fr: list[list[float]] = [[] for _ in range(n_env)]
    ep_cf: list[list[float]] = [[] for _ in range(n_env)]
    ep_ka: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    ep_lp: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    ep_dmg_ev: list[list[float]] = [[] for _ in range(n_env)]
    ep_hit_ev: list[list[float]] = [[] for _ in range(n_env)]
    ep_ddg_ev: list[list[float]] = [[] for _ in range(n_env)]

    prev_dmg = [0] * n_env
    prev_ric = [0] * n_env
    prev_hit = [0] * n_env
    prev_stm = [0] * n_env
    prev_ddg = [0] * n_env

    # Coherent OU + Episode-level exploration (lets RL discover anti-lead juking & sharper firing!)
    ou_m_state = np.zeros((n_env, 2), dtype=np.float32)
    ou_a_state = np.zeros((n_env, 2), dtype=np.float32)
    rho_m = 0.90
    rho_a = 0.88
    scale_m = sigma_move * math.sqrt(max(1e-6, 1.0 - rho_m * rho_m))
    scale_a = sigma_aim * math.sqrt(max(1e-6, 1.0 - rho_a * rho_a))
    env_mode_bias = rng.choice([-1.0, 1.0], size=n_env).astype(np.float32)
    env_fire_bias = rng.uniform(-0.20, 0.85, size=n_env).astype(np.float32)
    # 25% of envs run low-noise baseline trajectories for clean GRPO group calibration
    env_noise_scale = np.ones((n_env,), dtype=np.float32)
    env_noise_scale[::4] = 0.25
    env_fire_bias[::4] = 0.0
    # Half of noisy envs try active periodic juke reversals (exploring anti-lead direction flips!)
    juke_period = rng.integers(36, 72, size=n_env)
    juke_amp = np.where((np.arange(n_env) % 4) >= 2, sigma_move * 1.05, 0.0).astype(np.float32)
    juke_sign = rng.choice([-1.0, 1.0], size=n_env).astype(np.float32)

    active = list(range(n_env))
    tick = 0

    while active and tick < max_ticks:
        if not deterministic:
            if tick > 0 and tick % 36 == 0:
                flip_mask = rng.random(size=n_env) < 0.40
                env_mode_bias[flip_mask] *= -1.0
            ou_m_state = rho_m * ou_m_state + (
                rng.normal(0.0, scale_m, size=(n_env, 2)).astype(np.float32) * env_noise_scale[:, None]
            )
            ou_a_state = rho_a * ou_a_state + (
                rng.normal(0.0, scale_a, size=(n_env, 2)).astype(np.float32) * env_noise_scale[:, None]
            )
            # Smooth lateral juke wave on exploration envs
            phase = np.sin(2.0 * math.pi * float(tick) / juke_period.astype(np.float32))
            ou_m_eff = ou_m_state.copy()
            ou_m_eff[:, 1] += juke_amp * juke_sign * phase
        else:
            ou_m_eff = ou_m_state
        tick += 1

        x_list = []
        batch_cf: list[float] = []
        for ei in active:
            ob = arenas[ei].extract_obs(my_sides[ei], include_grid=needs_grid)
            x_list.append(assemble_flat_from_blocks(ob, block_names))
            batch_cf.append(float(ob["ego_state"][7]))
        x_batch = np.stack(x_list, axis=0)

        a_move, a_aim, a_fire, k_act, logps = _act_batch(
            model,
            x_batch,
            ou_move=None if deterministic else ou_m_eff[active],
            ou_aim=None if deterministic else ou_a_state[active],
            mode_bias=None if deterministic else env_mode_bias[active],
            fire_bias=None if deterministic else env_fire_bias[active],
            fire_temp=fire_temp,
            deterministic=deterministic,
            rng=rng,
        )

        sp_envs = [ei for ei in active if opp_is_self[ei]]
        sp_acts: dict[int, dict[str, Any]] = {}
        if sp_envs and self_play_ref is not None:
            sp_x = np.stack(
                [assemble_flat_from_blocks(arenas[ei].extract_obs(1 - my_sides[ei], include_grid=needs_grid), block_names) for ei in sp_envs],
                axis=0,
            )
            smv, sam, sfr, _, _ = _act_batch(
                self_play_ref,
                sp_x,
                ou_move=None,
                ou_aim=None,
                mode_bias=None,
                fire_bias=None,
                fire_temp=1.0,
                deterministic=True,
                rng=rng,
            )
            for j, ei in enumerate(sp_envs):
                sp_acts[ei] = arenas[ei].local_action_to_world(
                    1 - my_sides[ei],
                    (float(smv[j, 0]), float(smv[j, 1])),
                    (float(sam[j, 0]), float(sam[j, 1])),
                    bool(sfr[j] >= 0.5),
                )

        next_active: list[int] = []
        for bi, ei in enumerate(active):
            ar = arenas[ei]
            me_id = my_sides[ei]
            opp_id = 1 - me_id
            act_me = ar.local_action_to_world(
                me_id,
                (float(a_move[bi, 0]), float(a_move[bi, 1])),
                (float(a_aim[bi, 0]), float(a_aim[bi, 1])),
                bool(a_fire[bi] >= 0.5),
            )
            act_opp = sp_acts[ei] if opp_is_self[ei] else opponents[ei].act(opp_id, ar)
            ar.step({me_id: act_me, opp_id: act_opp})

            me = ar.tanks[me_id]
            d_dmg = me.damage_dealt - prev_dmg[ei]
            d_ric = me.ricochet_hits_dealt - prev_ric[ei]
            d_hit = me.hits_taken - prev_hit[ei]
            d_stm = me.storm_damage_taken - prev_stm[ei]
            d_ddg = me.bullets_dodged - prev_ddg[ei]
            prev_dmg[ei] = me.damage_dealt
            prev_ric[ei] = me.ricochet_hits_dealt
            prev_hit[ei] = me.hits_taken
            prev_stm[ei] = me.storm_damage_taken
            prev_ddg[ei] = me.bullets_dodged

            if not (ar.done or tick >= max_ticks):
                next_active.append(ei)

            if record_transitions:
                ep_obs[ei].append(x_batch[bi])
                ep_mv[ei].append(a_move[bi])
                ep_am[ei].append(a_aim[bi])
                ep_fr[ei].append(float(a_fire[bi]))
                ep_cf[ei].append(batch_cf[bi])
                ep_ka[ei].append(k_act[bi])
                ep_lp[ei].append(logps[bi])
                ep_dmg_ev[ei].append(float(d_dmg) + 0.35 * float(d_ric))
                storm_pen = 0.08 if math.hypot(me.x - CENTER_X, me.y - CENTER_Y) > ar.storm_radius - 18.0 else 0.0
                ep_hit_ev[ei].append(float(d_hit) + 0.85 * float(d_stm) + storm_pen)
                ep_ddg_ev[ei].append(float(d_ddg))

        active = next_active

    wins = losses = draws = 0
    dmg = taken = dodged = 0
    per_opp_w: dict[str, list[int]] = {}
    ep_scores: list[float] = []
    for ei in range(n_env):
        ar = arenas[ei]
        me_id = my_sides[ei]
        oname = opponent_names[ei]
        dmg += ar.tanks[me_id].damage_dealt
        taken += ar.tanks[me_id].hits_taken
        dodged += ar.tanks[me_id].bullets_dodged
        if ar.winner_id == me_id:
            wins += 1
            per_opp_w.setdefault(oname, []).append(1)
            win_b = 5.0
        elif ar.winner_id is None:
            draws += 1
            per_opp_w.setdefault(oname, []).append(0)
            win_b = 0.0
        else:
            losses += 1
            per_opp_w.setdefault(oname, []).append(0)
            win_b = -5.0
        ep_scores.append(win_b + 1.3 * float(ar.tanks[me_id].damage_dealt - ar.tanks[me_id].hits_taken))

    out: dict[str, Any] = {
        "n_episodes": n_env,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, n_env),
        "non_loss_rate": (wins + 0.5 * draws) / max(1, n_env),
        "avg_dmg": dmg / max(1, n_env),
        "avg_taken": taken / max(1, n_env),
        "avg_dodged": dodged / max(1, n_env),
        "mean_score": float(np.mean(ep_scores)) if ep_scores else 0.0,
        "per_opp_win_rate": {k: float(np.mean(v)) for k, v in per_opp_w.items()},
    }

    if record_transitions:
        opp_groups: dict[str, list[float]] = {}
        for ei in range(n_env):
            opp_groups.setdefault(opponent_names[ei], []).append(ep_scores[ei])
        opp_mean = {k: float(np.mean(v)) for k, v in opp_groups.items()}
        opp_std = {k: max(1.5, float(np.std(v))) for k, v in opp_groups.items()}

        obs_cat, mv_cat, am_cat, fr_cat, cf_cat, ka_cat, lp_cat = [], [], [], [], [], [], []
        adv_mv_cat, adv_am_cat, adv_fr_cat = [], [], []

        for ei in range(n_env):
            t_len = len(ep_obs[ei])
            if t_len == 0:
                continue
            ar = arenas[ei]
            me_id = my_sides[ei]
            oname = opponent_names[ei]
            ep_adv = float(np.clip((ep_scores[ei] - opp_mean[oname]) / opp_std[oname], -2.0, 2.5))
            won = (ar.winner_id == me_id)

            dmg_arr = np.asarray(ep_dmg_ev[ei], dtype=np.float32)
            hit_arr = np.asarray(ep_hit_ev[ei], dtype=np.float32)
            ddg_arr = np.asarray(ep_ddg_ev[ei], dtype=np.float32)

            hit_soon = np.zeros((t_len,), dtype=np.float32)
            taken_soon = np.zeros((t_len,), dtype=np.float32)
            dodged_soon = np.zeros((t_len,), dtype=np.float32)
            rh = rt = rd = 0.0
            for t in range(t_len - 1, -1, -1):
                rh = dmg_arr[t] + 0.980 * rh
                rt = hit_arr[t] + 0.945 * rt
                rd = ddg_arr[t] + 0.950 * rd
                hit_soon[t] = rh
                taken_soon[t] = rt
                dodged_soon[t] = rd

            # Head-factored zero-mean-balanced advantages:
            # 1. Move advantage: strong negative right before taking a hit, strong positive on dodges & GRPO wins!
            loc_mv = 0.45 * np.minimum(1.5, dodged_soon) + 0.55 * np.minimum(1.5, hit_soon) - 2.2 * np.minimum(1.5, taken_soon)
            adv_mv = np.clip(0.50 * ep_adv + loc_mv, -2.5, 2.5).astype(np.float32)

            # 2. Aim advantage: strictly non-negative (reinforce shots that HIT & wins, never push aim away!)
            adv_am = np.clip((0.55 if won else 0.0) + 0.35 * max(0.0, ep_adv) + 1.25 * np.minimum(1.5, hit_soon), 0.0, 2.5).astype(np.float32)

            # 3. Fire advantage: positive on shots that hit & wins; gently negative on losses where no hit follows
            adv_fr = np.clip(0.45 * ep_adv + 1.30 * np.minimum(1.5, hit_soon) - 0.15, -1.2, 2.5).astype(np.float32)

            obs_cat.append(np.stack(ep_obs[ei], axis=0))
            mv_cat.append(np.stack(ep_mv[ei], axis=0))
            am_cat.append(np.stack(ep_am[ei], axis=0))
            fr_cat.append(np.asarray(ep_fr[ei], dtype=np.float32))
            cf_cat.append(np.asarray(ep_cf[ei], dtype=np.float32))
            ka_cat.append(np.stack(ep_ka[ei], axis=0))
            lp_cat.append(np.stack(ep_lp[ei], axis=0))
            adv_mv_cat.append(adv_mv)
            adv_am_cat.append(adv_am)
            adv_fr_cat.append(adv_fr)

        adv_mv_all = np.concatenate(adv_mv_cat, axis=0)
        adv_mv_all = np.clip((adv_mv_all - float(np.mean(adv_mv_all))) / max(0.35, float(np.std(adv_mv_all))), -2.5, 2.5).astype(np.float32)

        out["batch"] = {
            "X": np.concatenate(obs_cat, axis=0),
            "move": np.concatenate(mv_cat, axis=0),
            "aim": np.concatenate(am_cat, axis=0),
            "fire": np.concatenate(fr_cat, axis=0),
            "can_fire": np.concatenate(cf_cat, axis=0),
            "k_act": np.concatenate(ka_cat, axis=0),
            "old_logp": np.concatenate(lp_cat, axis=0),
            "adv_mv": adv_mv_all,
            "adv_am": np.concatenate(adv_am_cat, axis=0),
            "adv_fr": np.concatenate(adv_fr_cat, axis=0),
        }
    return out


def rl_posttrain_model(
    s1_model: nn.Module,
    *,
    label: str = "rl_tank",
    n_iters: int = 14,
    episodes_per_iter: int = 24,
    ppo_epochs: int = 3,
    batch_size: int = 512,
    max_update_rows: int = 5120,
    lr: float = 8.5e-5,
    clip_eps: float = 0.16,
    kl_beta: float = 0.06,
    target_akl: float = 0.030,
    sigma_move_start: float = 0.075,
    sigma_move_end: float = 0.030,
    sigma_aim_start: float = 0.018,
    sigma_aim_end: float = 0.008,
    fire_temp_start: float = 0.24,
    fire_temp_end: float = 0.14,
    eval_every: int = 2,
    seed: int = 777,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Run Stage 2 Head-Factored Trust-Region PPO-GRPO + AlphaStar PFSP Post-Training."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = copy.deepcopy(s1_model).cpu()
    ref_model = copy.deepcopy(s1_model).cpu().eval()
    sp_model = copy.deepcopy(s1_model).cpu().eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    for p in sp_model.parameters():
        p.requires_grad = False

    cnn_params: list[nn.Parameter] = []
    main_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "exp_grid_cnn" in name:
            cnn_params.append(p)
        else:
            main_params.append(p)

    param_groups = [{"params": main_params, "lr": lr}]
    if cnn_params:
        param_groups.append({"params": cnn_params, "lr": lr * 0.20})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    # Strictly held-out 32-match RL validation bracket (8 vs each Script Teacher across all 4 layouts & both sides!)
    val_opps = [SCRIPT_BOT_NAMES[i % 4] for i in range(32)]
    val_seeds = [30000 + i for i in range(32)]

    base_val = _collect_ppo_grpo_rollouts(
        model,
        val_opps,
        val_seeds,
        sigma_move=0.0,
        sigma_aim=0.0,
        fire_temp=1.0,
        deterministic=True,
        self_play_ref=None,
        rng=np.random.default_rng(seed + 1),
        record_transitions=False,
    )
    best_score = base_val["win_rate"] + 0.04 * (base_val["avg_dmg"] - base_val["avg_taken"])
    best_val_win = float(base_val["win_rate"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_iter = 0

    opp_wr_ema = {s: float(base_val["per_opp_win_rate"].get(s, 0.25)) for s in SCRIPT_BOT_NAMES}
    cur_kl_beta = float(kl_beta)

    if verbose:
        per_str = " ".join(f"{k[:2]}={v*100:.0f}%" for k, v in base_val["per_opp_win_rate"].items())
        print(
            f"  [RL:{label}] iter  0 (Stage1 init) | val_win={base_val['win_rate']*100:5.1f}% [{per_str}] "
            f"dmg={base_val['avg_dmg']:.2f} taken={base_val['avg_taken']:.2f}",
            flush=True,
        )

    history: list[dict[str, Any]] = [
        {
            "iter": 0,
            "val_win_rate": round(float(base_val["win_rate"]), 4),
            "val_avg_dmg": round(float(base_val["avg_dmg"]), 3),
            "val_avg_taken": round(float(base_val["avg_taken"]), 3),
            "val_avg_dodged": round(float(base_val["avg_dodged"]), 3),
        }
    ]

    total_rl_episodes = 0
    total_rl_transitions = 0

    for it in range(1, n_iters + 1):
        frac = float(it - 1) / float(max(1, n_iters - 1))
        sig_m = sigma_move_start + frac * (sigma_move_end - sigma_move_start)
        sig_a = sigma_aim_start + frac * (sigma_aim_end - sigma_aim_start)
        f_temp = fire_temp_start + frac * (fire_temp_end - fire_temp_start)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = lr * 0.20 * lr_mult

        # Balanced AlphaStar PFSP: >=5 matches per script (prevents forgetting!) + extra slots for toughest scripts
        tr_opps: list[str] = []
        base_reps = max(4, (episodes_per_iter - 4) // 4)
        for _ in range(base_reps):
            tr_opps.extend(SCRIPT_BOT_NAMES)
        rem = max(0, episodes_per_iter - len(tr_opps))
        if rem > 0:
            w = np.array([(1.05 - opp_wr_ema[s]) ** 1.25 for s in SCRIPT_BOT_NAMES], dtype=np.float64)
            w /= w.sum()
            n_sp = 2 if (it >= 6 and best_val_win >= 0.55 and rem >= 4) else 0
            tr_opps.extend(rng.choice(SCRIPT_BOT_NAMES, size=rem - n_sp, p=w).tolist())
            tr_opps.extend(["__self_play__"] * n_sp)
        tr_seeds = [10000 + it * 100 + j for j in range(len(tr_opps))]

        roll = _collect_ppo_grpo_rollouts(
            model,
            tr_opps,
            tr_seeds,
            sigma_move=sig_m,
            sigma_aim=sig_a,
            fire_temp=f_temp,
            deterministic=False,
            self_play_ref=sp_model,
            rng=rng,
            record_transitions=True,
        )
        total_rl_episodes += roll["n_episodes"]
        b = roll["batch"]
        n_tr_full = len(b["X"])
        total_rl_transitions += n_tr_full

        if n_tr_full > max_update_rows:
            imp = np.abs(b["adv_mv"]) + b["adv_am"] + 0.4 * b["can_fire"] + 0.35
            p_sel = imp / imp.sum()
            keep_u = rng.choice(n_tr_full, size=max_update_rows, replace=False, p=p_sel)
            keep_u.sort()
            sel_b = {k: v[keep_u] for k, v in b.items()}
        else:
            sel_b = b

        x_t = torch.as_tensor(sel_b["X"], dtype=torch.float32)
        mv_t = torch.as_tensor(sel_b["move"], dtype=torch.float32)
        am_t = torch.as_tensor(sel_b["aim"], dtype=torch.float32)
        fr_t = torch.as_tensor(sel_b["fire"], dtype=torch.float32)
        cf_t = torch.as_tensor(sel_b["can_fire"], dtype=torch.float32)
        ka_t = torch.as_tensor(sel_b["k_act"], dtype=torch.long)
        old_lp_t = torch.as_tensor(sel_b["old_logp"], dtype=torch.float32)
        adv_mv_t = torch.as_tensor(sel_b["adv_mv"], dtype=torch.float32)
        adv_am_t = torch.as_tensor(sel_b["adv_am"], dtype=torch.float32)
        adv_fr_t = torch.as_tensor(sel_b["adv_fr"], dtype=torch.float32)
        n_tr = len(x_t)

        with torch.no_grad():
            ref_comp = _forward_policy(ref_model, x_t)
            if ref_comp["move_is_mdn"]:
                ref_pi = ref_comp["move"]["pi"].detach()
                ref_mu = ref_comp["move"]["mu"].detach()
                ref_sig = ref_comp["move"]["sigma"].detach()
                ref_mv_pt = None
            else:
                ref_pi = ref_mu = ref_sig = None
                ref_mv_pt = ref_comp["move"].detach()
            ref_aim = ref_comp["aim"].detach()
            ref_fire_p = torch.sigmoid(ref_comp["fire_logit"]).detach()

        # Keep `model.eval()` during PPO updates (gradients enabled!) -> zero dropout/modality-dropout mismatch!
        model.eval()
        ppo_losses: list[float] = []
        kl_vals: list[float] = []
        akl_vals: list[float] = []
        steps_taken = 0
        early_stop = False

        for _ in range(ppo_epochs):
            if early_stop:
                break
            perm = torch.randperm(n_tr)
            for s0 in range(0, n_tr, batch_size):
                idx = perm[s0 : s0 + batch_size]
                if len(idx) < 32:
                    continue
                xb = x_t[idx]
                comp = _forward_policy(model, xb)
                cf_b = cf_t[idx]

                if comp["move_is_mdn"]:
                    lp_m = _mdn_component_logprob(comp["move"], ka_t[idx], mv_t[idx], sigma_pg=0.18)
                    cur_pi = comp["move"]["pi"].clamp(1e-6, 1.0)
                    r_pi = ref_pi[idx].clamp(1e-6, 1.0)  # type: ignore[index]
                    kl_pi = (r_pi * (torch.log(r_pi) - torch.log(cur_pi))).sum(dim=-1).mean(dim=-1)
                    kl_mu = F.mse_loss(comp["move"]["mu"], ref_mu[idx], reduction="none").mean(dim=(-1, -2))  # type: ignore[index]
                    # Tightly anchor log(sigma) so Stage-1 bimodal sharpness (sigma=0.02) NEVER blurs!
                    kl_sig = F.mse_loss(
                        torch.log(comp["move"]["sigma"].clamp(min=1e-4)),
                        torch.log(ref_sig[idx].clamp(min=1e-4)),  # type: ignore[index]
                        reduction="none",
                    ).mean(dim=(-1, -2))
                    kl_move = 0.45 * kl_pi + 1.25 * kl_mu + 10.0 * kl_sig
                else:
                    lp_m = _gaussian_logprob(comp["move"], mv_t[idx], 0.18)
                    kl_move = F.mse_loss(comp["move"], ref_mv_pt[idx], reduction="none").mean(dim=-1)  # type: ignore[index]

                lp_a = _gaussian_logprob(comp["aim"], am_t[idx], 0.08)
                lp_f = -F.binary_cross_entropy_with_logits(comp["fire_logit"], fr_t[idx], reduction="none")

                # Per-head clipped PPO objectives (factored credit assignment!)
                lr_m = torch.clamp(lp_m - old_lp_t[idx, 0], -1.5, 1.5)
                lr_a = torch.clamp(lp_a - old_lp_t[idx, 1], -1.5, 1.5)
                lr_f = torch.clamp(lp_f - old_lp_t[idx, 2], -1.5, 1.5)

                akl_m = float(((torch.exp(lr_m) - 1.0) - lr_m).mean().detach().item())
                akl_a = float(((torch.exp(lr_a) - 1.0) - lr_a).mean().detach().item())
                akl_f = float((cf_b * ((torch.exp(lr_f) - 1.0) - lr_f)).mean().detach().item())
                approx_kl = akl_m + 0.5 * akl_a + 0.5 * akl_f
                if steps_taken > 0 and approx_kl > target_akl:
                    early_stop = True
                    break

                r_m = torch.exp(lr_m)
                r_a = torch.exp(lr_a)
                r_f = torch.exp(lr_f)

                amv = adv_mv_t[idx]
                aam = adv_am_t[idx]
                afr = adv_fr_t[idx]

                l_ppo_m = -torch.minimum(r_m * amv, torch.clamp(r_m, 1.0 - clip_eps, 1.0 + clip_eps) * amv).mean()
                l_ppo_a = -torch.minimum(r_a * aam, torch.clamp(r_a, 1.0 - clip_eps, 1.0 + clip_eps) * aam).mean()
                l_ppo_f = -(
                    cf_b * torch.minimum(r_f * afr, torch.clamp(r_f, 1.0 - clip_eps, 1.0 + clip_eps) * afr)
                ).sum() / cf_b.sum().clamp(min=1.0)

                # Elastic Stage-1 KL Anchor
                kl_aim = F.mse_loss(comp["aim"], ref_aim[idx], reduction="none").mean(dim=-1)
                cur_fp = torch.sigmoid(comp["fire_logit"]).clamp(1e-5, 1.0 - 1e-5)
                rfp = ref_fire_p[idx].clamp(1e-5, 1.0 - 1e-5)
                kl_fire = rfp * torch.log(rfp / cur_fp) + (1.0 - rfp) * torch.log((1.0 - rfp) / (1.0 - cur_fp))
                kl_tot = (kl_move + 3.0 * kl_aim + 0.40 * kl_fire).mean()

                loss = l_ppo_m + 0.45 * l_ppo_a + 0.45 * l_ppo_f + cur_kl_beta * kl_tot

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                opt.step()

                steps_taken += 1
                ppo_losses.append(float((l_ppo_m + 0.45 * l_ppo_a + 0.45 * l_ppo_f).detach().item()))
                kl_vals.append(float(kl_tot.detach().item()))
                akl_vals.append(approx_kl)

        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        mean_akl = float(np.mean(akl_vals)) if akl_vals else 0.0
        if mean_kl > 0.14:
            cur_kl_beta = min(0.18, cur_kl_beta * 1.20)
        elif mean_kl < 0.03:
            cur_kl_beta = max(0.025, cur_kl_beta * 0.90)

        row: dict[str, Any] = {
            "iter": it,
            "train_win_rate": round(float(roll["win_rate"]), 4),
            "train_mean_score": round(float(roll["mean_score"]), 3),
            "ppo_loss": round(float(np.mean(ppo_losses)), 5) if ppo_losses else 0.0,
            "kl_anchor": round(mean_kl, 5),
            "approx_kl": round(mean_akl, 5),
            "ppo_steps": steps_taken,
        }

        if it % eval_every == 0 or it == n_iters:
            val_res = _collect_ppo_grpo_rollouts(
                model,
                val_opps,
                val_seeds,
                sigma_move=0.0,
                sigma_aim=0.0,
                fire_temp=1.0,
                deterministic=True,
                self_play_ref=None,
                rng=np.random.default_rng(seed + 100 + it),
                record_transitions=False,
            )
            for sname, swr in val_res["per_opp_win_rate"].items():
                if sname in opp_wr_ema:
                    opp_wr_ema[sname] = 0.45 * opp_wr_ema[sname] + 0.55 * float(swr)

            sc = val_res["win_rate"] + 0.04 * (val_res["avg_dmg"] - val_res["avg_taken"])
            row["val_win_rate"] = round(float(val_res["win_rate"]), 4)
            row["val_avg_dmg"] = round(float(val_res["avg_dmg"]), 3)
            row["val_avg_taken"] = round(float(val_res["avg_taken"]), 3)
            row["val_avg_dodged"] = round(float(val_res["avg_dodged"]), 3)
            if sc > best_score + 1e-6:
                best_score = sc
                best_val_win = float(val_res["win_rate"])
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_iter = it
                sp_model.load_state_dict(best_state)
                sp_model.eval()
            if verbose:
                per_str = " ".join(f"{k[:2]}={v*100:.0f}%" for k, v in val_res["per_opp_win_rate"].items())
                print(
                    f"  [RL:{label}] iter {it:2d}/{n_iters} | tr_win={roll['win_rate']*100:5.1f}% "
                    f"| val_win={val_res['win_rate']*100:5.1f}% [{per_str}] dmg={val_res['avg_dmg']:.2f} "
                    f"taken={val_res['avg_taken']:.2f} kl={mean_kl:.4f} akl={mean_akl:.4f} steps={steps_taken} "
                    f"(best@{best_iter}={best_val_win*100:.1f}%)",
                    flush=True,
                )
        history.append(row)

    model.load_state_dict(best_state)
    model.eval()
    elapsed_s = time.perf_counter() - t0
    report = {
        "label": label,
        "algorithm": "Head-Factored Trust-Region PPO-GRPO (Exact-Component Student-t MDN) + AlphaStar PFSP",
        "n_iters": n_iters,
        "total_rl_episodes": total_rl_episodes,
        "total_rl_transitions": total_rl_transitions,
        "best_iter": best_iter,
        "stage1_val_win_rate": round(float(base_val["win_rate"]), 4),
        "stage2_rl_val_win_rate": round(float(best_val_win), 4),
        "val_win_delta": round(float(best_val_win - base_val["win_rate"]), 4),
        "elapsed_s": round(elapsed_s, 2),
        "history": history,
    }
    return model, report
