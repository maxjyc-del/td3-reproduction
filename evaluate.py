"""학습된 정책을 불러와 평가한다.

사용법:
  python evaluate.py models/Hopper-v5_cdq1_tps1_d2/seed0              # TD3, 10 에피소드
  python evaluate.py models/Hopper-v5_ddpgorig_cdq0/seed0 --episodes 5
  python evaluate.py models/Hopper-v5_cdq1_tps1_d2/seed0 --render     # 화면에 표시 (로컬 실행 시)

실행 폴더에는 config.json과 actor_final.pt가 있어야 한다.
DDPG(--ddpg_orig 1)는 관측 정규화 통계가 필요하므로 policy_with_obs_norm.pt를 함께 쓴다.
"""
import argparse, json, os

import gymnasium as gym
import numpy as np
import torch

import td3


def load_policy(run_dir, device="cpu"):
    """실행 폴더에서 정책을 만들어 (행동 함수, 설정) 을 돌려준다. 행동 함수는 탐색 노이즈 없이 행동을 고른다."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    env = gym.make(cfg["env"])
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    env.close()
    hidden = cfg.get("hidden") or ([256, 256] if cfg.get("algo") == "sac" else [400, 300])

    if cfg.get("algo") == "sac":
        actor = td3.GaussianActor(obs_dim, act_dim, max_action, hidden)
    else:  # td3 계열, DDPG, DQ-AC (DQ-AC는 첫 번째 actor를 저장)
        actor = td3.Actor(obs_dim, act_dim, max_action, hidden)

    norm = None
    bundle_path = os.path.join(run_dir, "policy_with_obs_norm.pt")
    if cfg.get("ddpg_orig") and not cfg.get("fixed_actor"):
        bundle = torch.load(bundle_path, map_location=device, weights_only=False)
        actor.load_state_dict(bundle["actor"])
        rms = td3.RunningMeanStd(obs_dim)
        rms.load_state_dict(bundle["obs_rms"])
        mean, std = rms.torch_stats(device)
        norm = lambda s: ((s - mean) / std).clamp(-rms.clip, rms.clip)
    else:
        sd = torch.load(os.path.join(run_dir, "actor_final.pt"), map_location=device, weights_only=False)
        actor.load_state_dict(td3.convert_legacy_actor(sd) if cfg.get("algo") != "sac" else sd)
    actor.to(device).eval()

    @torch.no_grad()
    def act(s):
        st = torch.as_tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
        if norm is not None:
            st = norm(st)
        a = actor(st, deterministic=True)[0] if cfg.get("algo") == "sac" else actor(st)
        return a.cpu().numpy()[0]

    return act, cfg


def evaluate(run_dir, episodes=10, seed=100, render=False):
    act, cfg = load_policy(run_dir)
    env = gym.make(cfg["env"], render_mode="human" if render else None)
    returns = []
    for ep in range(episodes):
        s, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            s, r, terminated, truncated, _ = env.step(act(s))
            total += r
            done = terminated or truncated
        returns.append(total)
    env.close()
    return np.array(returns), cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", help="config.json과 actor_final.pt가 있는 실행 폴더 (예: models/Hopper-v5_cdq1_tps1_d2/seed0)")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=100, help="평가 환경의 시작 seed")
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    rets, cfg = evaluate(a.run_dir, a.episodes, a.seed, a.render)
    print(f"{cfg['env']} | {a.run_dir}")
    print(f"return: {rets.mean():.1f} ± {rets.std():.1f} (mean ± std, {len(rets)} episodes)")
