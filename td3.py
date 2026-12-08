"""
TD3 재현·검증 프로젝트 학습 코드
대상 논문: Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (ICML 2018)

하나의 파일에 세 알고리즘이 같은 인터페이스로 들어 있다.
  --algo td3   TD3 계열. 플래그 조합으로 TD3, AHE, DDPG, ablation, DDQN-AC, actor_q 변형을 표현
  --algo dqac  Double Q-learning actor-critic (논문 4.2절, actor 2개 + critic 2개, --tps·--delay 사용 가능)
  --algo sac   Soft Actor-Critic (α 고정 또는 자동 튜닝)

TD3 계열 플래그
  --cdq 1/0            Clipped Double Q-learning: 두 target critic 중 최소값을 목표값으로 (논문 식 10)
  --tps 1/0            Target Policy Smoothing: 목표 행동에 clip된 노이즈 (논문 식 14)
  --delay d            Delayed Policy Update: critic d번 업데이트마다 actor·target 1번 (논문 5.2절)
  --actor_q q1/min/mean  actor가 따르는 critic (TD3 원본은 q1, SAC 방식은 min)        [3-2]
  --target_actor target/current  목표값의 다음 행동을 target actor로 낼지 현재 actor로 낼지
                       current + cdq0 tps0 delay1 = DDQN-AC (논문 4.2절)              [1-3]
  --ddpg_orig 1        DDPG 설정 (논문 부록 C Table 3의 "DDPG" 열을 직접 구현, 세부는 OpenAI baselines를 따름):
                       critic은 행동을 둘째 층에 입력, actor lr 1e-4 / critic lr 1e-3, critic L2 1e-2,
                       τ 0.001, batch 64, 관측 정규화, OU 탐색 노이즈(θ 0.15, σ 0.2).
                       Table 3에 없는 세부는 baselines 기본값으로 가정: OU dt 0.01, 관측 정규화 clip ±5,
                       L2는 출력층을 뺀 가중치에만 1e-2·Σw²/2 (논문 표기 1e-2·‖θ‖², baselines는 ½을 곱함), 초기 무작위 행동 없음(batch 크기만큼 모이면 학습 시작),
                       출력층 가중치 U(−3e-3, 3e-3) (Lillicrap et al. 7절), 출력층 bias 0 (baselines 방식, Lillicrap은 bias도 U(±3e-3)). layer norm은 쓰지 않음
                       (baselines 기본값은 사용하지만 논문 부록 C의 구조·Table 3에 없음)

  TD3        --cdq 1 --tps 1 --delay 2
  AHE        --cdq 0 --tps 0 --delay 1
  DDPG       --ddpg_orig 1 --cdq 0 --tps 0 --delay 1   (Lillicrap et al., 논문 부록 C Table 3 설정)  [1-1, 1-4]
  DDPG + CDQ --ddpg_orig 1 --cdq 1 --tps 0 --delay 1   (Fig 1의 CDQ 곡선)
  DDQN-AC    --cdq 0 --tps 0 --delay 1 --target_actor current   (Fig 2 편향)
             --cdq 0 --tps 1 --delay 2 --target_actor current   (Table 2 성능, 논문 6.2절: TPS·DP 포함)
  DQ-AC      --algo dqac --tps 0 --delay 1 (Fig 2)  /  --algo dqac --tps 1 --delay 2 (Table 2)

공통 옵션
  --truncation_as_terminal 1   시간 제한 종료도 진짜 종료로 저장 (수업 ex020 방식)       [3-1]
  --qtrace 1                   평가 첫 에피소드의 시점별 Q값과 실제 할인 수익을 기록       [3-1]
  --fixed_actor PATH           (td3 전용) actor를 불러와 고정하고 critic만 학습            [1-4]
                               DDPG와 함께 쓰면 고정 actor에는 원래 관측, critic에는 정규화 관측을 넣는다
  --reward_noise σ             학습에 쓰는 보상에만 N(0, σ) 추가 (평가 수익에는 미적용)    [2-5]

실행 예
  python td3.py --env Hopper-v5 --seed 0 --cdq 1 --tps 1 --delay 2 --out runs
  python td3.py --algo sac --auto_alpha 1 --seed 0 --out runs

결과 폴더: <out>/<설정 이름>/seed<n>/
  config.json        인자(실제 적용값)
  sessions.jsonl     세션마다 실행 환경(버전, 장치, git 해시, 시작 step)
  log.csv            평가 시점별 요약
  eval_episodes.csv  평가 에피소드별 수익·길이·시작 상태 Q값
  qtrace.csv         (--qtrace 1) 시점별 Q값
  ckpt.pt            체크포인트 (세션이 끊기면 여기서 이어서 학습)
  actor_final.pt     학습이 끝난 정책 (이 파일이 있으면 실행을 건너뜀)
"""
import argparse, copy, csv, json, os, platform, random, subprocess, sys, time
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_FIELDS = ["step", "eval_return", "q_est", "q_true", "bias", "critic_loss", "time",
              "eval_return_std", "q_est_min", "alpha"]
EP_FIELDS = ["step", "episode", "return", "length", "q0", "q0_min", "g0"]
QTRACE_FIELDS = ["step", "t", "q", "q_min", "g", "terminated"]


# =============================================================================
# 설정
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="td3", choices=["td3", "dqac", "sac"])
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--seed", type=int, default=0)
    # TD3 계열
    p.add_argument("--cdq", type=int, default=1, choices=[0, 1])
    p.add_argument("--tps", type=int, default=1, choices=[0, 1])
    p.add_argument("--delay", type=int, default=2)
    p.add_argument("--actor_q", default="q1", choices=["q1", "min", "mean"])
    p.add_argument("--target_actor", default="target", choices=["target", "current"])
    p.add_argument("--ddpg_orig", type=int, default=0, choices=[0, 1])  # DDPG 설정 (부록 C Table 3)
    p.add_argument("--fixed_actor", default="")
    p.add_argument("--expl_noise", type=float, default=0.1)    # 탐색 노이즈 N(0, 0.1)
    p.add_argument("--policy_noise", type=float, default=0.2)  # TPS 노이즈 σ̃
    p.add_argument("--noise_clip", type=float, default=0.5)    # TPS clip c
    # SAC
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--auto_alpha", type=int, default=0, choices=[0, 1])
    # 공통 (None이면 알고리즘별 기본값: td3/dqac는 논문 6.1절, sac는 Haarnoja et al. 2018)
    p.add_argument("--hidden", type=int, nargs=2, default=None)
    p.add_argument("--lr", type=float, default=None)          # critic (td3·dqac는 actor도 같은 값)
    p.add_argument("--actor_lr", type=float, default=None)    # None이면 lr과 같음 (DDPG만 1e-4)
    p.add_argument("--critic_l2", type=float, default=None)   # None이면 0 (DDPG만 1e-2)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=None)         # None이면 0.005 (DDPG는 0.001)
    p.add_argument("--total_steps", type=int, default=300_000)
    p.add_argument("--start_steps", type=int, default=None)    # None이면 1,000 (논문: Hopper/Walker2d 1e3), DDPG는 0
    p.add_argument("--eval_freq", type=int, default=5_000)     # 논문: 5,000 step마다
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--ckpt_freq", type=int, default=20_000)
    p.add_argument("--reward_noise", type=float, default=0.0)
    p.add_argument("--truncation_as_terminal", type=int, default=0, choices=[0, 1])
    p.add_argument("--qtrace", type=int, default=0, choices=[0, 1])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)

    paper = dict(hidden=[400, 300], lr=1e-3, batch_size=100, tau=0.005, start_steps=1_000, critic_l2=0.0)  # TD3 논문 6.1절
    ddpg = dict(hidden=[400, 300], lr=1e-3, actor_lr=1e-4, batch_size=64, tau=0.001, start_steps=0,
                critic_l2=1e-2)                                                 # 논문 부록 C Table 3 (DDPG 열)
    sac = dict(hidden=[256, 256], lr=3e-4, batch_size=256, tau=0.005, start_steps=1_000, critic_l2=0.0)  # SAC 기본값
    preset = sac if a.algo == "sac" else (ddpg if a.ddpg_orig else paper)
    for k, v in preset.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.actor_lr is None:
        a.actor_lr = a.lr
    check_args(a)
    return a


def check_args(a):
    if a.algo == "td3":
        if a.cdq == 0 and a.actor_q != "q1":
            raise ValueError("--cdq 0이면 critic이 하나만 학습되므로 --actor_q는 q1이어야 합니다.")
        if a.delay < 1:
            raise ValueError("--delay는 1 이상이어야 합니다.")
        if a.ddpg_orig:
            bad = [k for k, d in [("tps", 0), ("delay", 1), ("actor_q", "q1"), ("target_actor", "target"),
                                  ("expl_noise", 0.1), ("policy_noise", 0.2),
                                  ("noise_clip", 0.5)] if getattr(a, k) != d]
            if bad:
                raise ValueError(f"--ddpg_orig 1은 --tps 0 --delay 1과 기본 노이즈 설정만 지원합니다 (CDQ, τ, --fixed_actor는 함께 쓸 수 있음): {bad}")
    else:
        only_td3 = [("cdq", 1), ("actor_q", "q1"), ("target_actor", "target"), ("fixed_actor", ""), ("ddpg_orig", 0)]
        if a.algo == "sac":
            only_td3 += [("tps", 1), ("delay", 2)]
        bad = [k for k, d in only_td3 if getattr(a, k) != d]
        if bad:
            raise ValueError(f"{bad} 옵션은 --algo {a.algo}에서 쓸 수 없습니다.")
        if a.algo == "dqac" and a.delay < 1:
            raise ValueError("--delay는 1 이상이어야 합니다.")
    if not a.ddpg_orig and (a.actor_lr != a.lr or a.critic_l2 != 0):
        raise ValueError("--actor_lr, --critic_l2는 --ddpg_orig 1에서만 바꿀 수 있습니다.")
    if a.algo != "sac" and (a.auto_alpha or a.alpha != 0.2):
        raise ValueError("--alpha, --auto_alpha는 --algo sac 전용입니다.")
    if a.fixed_actor and not os.path.exists(a.fixed_actor):
        raise FileNotFoundError(a.fixed_actor)


def fmt(x):
    return f"{x:g}"


def run_name(a):
    """결과 폴더 이름. 기본값이 아닌 설정만 접미사로 붙인다.
    (기존 코드로 돌린 TD3 계열 폴더 이름 'Hopper-v5_cdq1_tps1_d2'와 호환)"""
    if a.algo == "td3" and a.ddpg_orig:
        name = f"{a.env}_ddpgorig_cdq{a.cdq}"
        if a.fixed_actor:
            name += "_fixed"
    elif a.algo == "td3":
        name = f"{a.env}_cdq{a.cdq}_tps{a.tps}_d{a.delay}"
        if a.actor_q != "q1":
            name += f"_aq{a.actor_q}"
        if a.target_actor != "target":
            name += "_tacur"
        if a.policy_noise != 0.2:
            name += f"_pn{fmt(a.policy_noise)}"
        if a.noise_clip != 0.5:
            name += f"_nc{fmt(a.noise_clip)}"
        if a.expl_noise != 0.1:
            name += f"_en{fmt(a.expl_noise)}"
        if a.fixed_actor:
            name += "_fixed"
    elif a.algo == "dqac":
        name = f"{a.env}_dqac_tps{a.tps}_d{a.delay}"
        if a.policy_noise != 0.2:
            name += f"_pn{fmt(a.policy_noise)}"
        if a.expl_noise != 0.1:
            name += f"_en{fmt(a.expl_noise)}"
    else:
        name = f"{a.env}_sac_" + ("aauto" if a.auto_alpha else f"a{fmt(a.alpha)}")
    if a.tau != (0.001 if a.ddpg_orig else 0.005):  # 기본값과 다를 때만
        name += f"_tau{fmt(a.tau)}"
    if a.reward_noise > 0:
        name += f"_rn{fmt(a.reward_noise)}"
    if a.truncation_as_terminal:
        name += "_trunc"
    if a.tag:
        name += f"_{a.tag}"
    return os.path.join(name, f"seed{a.seed}")


def env_info(device):
    def git_hash():
        try:
            d = os.path.dirname(os.path.abspath(__file__))
            return subprocess.check_output(["git", "-C", d, "rev-parse", "--short", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    try:
        import mujoco
        mj = mujoco.__version__
    except Exception:
        mj = None
    return dict(time=datetime.now().isoformat(timespec="seconds"), python=platform.python_version(),
                torch=torch.__version__, gymnasium=gym.__version__, mujoco=mj,
                numpy=np.__version__, device=str(device),
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                cpu=platform.processor() or platform.machine(), git=git_hash())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Replay buffer
# =============================================================================
class ReplayBuffer:
    """(s, a, r, s', not_done)를 저장한다. 전체 이력을 저장한다 (논문 6.1절).
    MuJoCo 환경이면 qpos/qvel도 저장해 둔다 (버퍼 상태에서 롤아웃하는 논문 방식 편향 측정을 위해 남겨 둔 것으로, 현재 분석 코드에서는 쓰지 않음)."""

    def __init__(self, obs_dim, act_dim, size, qpos_dim=0, qvel_dim=0):
        self.s = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros((size, 1), np.float32)
        self.s2 = np.zeros((size, obs_dim), np.float32)
        self.nd = np.zeros((size, 1), np.float32)
        self.qpos = np.zeros((size, qpos_dim), np.float64)
        self.qvel = np.zeros((size, qvel_dim), np.float64)
        self.size, self.ptr, self.n = size, 0, 0

    def add(self, s, a, r, s2, terminal, qpos=None, qvel=None):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i] = s, a, r, s2
        self.nd[i] = 0.0 if terminal else 1.0
        if qpos is not None:
            self.qpos[i], self.qvel[i] = qpos, qvel
        self.ptr = (self.ptr + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, bs, device):
        idx = np.random.randint(0, self.n, size=bs)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.s), t(self.a), t(self.r), t(self.s2), t(self.nd)

    def state_dict(self):
        n = self.n
        return dict(s=self.s[:n], a=self.a[:n], r=self.r[:n], s2=self.s2[:n], nd=self.nd[:n],
                    qpos=self.qpos[:n], qvel=self.qvel[:n], ptr=self.ptr, n=n)

    def load_state_dict(self, d):
        n = d["n"]
        for k in ["s", "a", "r", "s2", "nd", "qpos", "qvel"]:
            getattr(self, k)[:n] = d[k]
        self.ptr, self.n = d["ptr"], n


# =============================================================================
# 네트워크
# =============================================================================
def mlp(inp, out, hidden):
    h1, h2 = hidden
    return nn.Sequential(nn.Linear(inp, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, out))


class Actor(nn.Module):
    """결정적 정책 μ(s). 출력층 tanh 후 행동 범위로 스케일 (논문 6.1절)."""

    def __init__(self, obs_dim, act_dim, max_action, hidden):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)
        self.max_action = max_action

    def forward(self, s):
        return self.max_action * torch.tanh(self.net(s))


class Critic(nn.Module):
    """Q(s, a). 첫 층에서 상태와 행동을 함께 입력받는다 (논문 6.1절)."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], 1))

    def l2_weights(self):  # 출력층을 뺀 가중치 (DDPG의 L2 정규화 대상)
        return [self.net[0].weight, self.net[2].weight]


class CriticDDPG(nn.Module):
    """DDPG의 critic (논문 부록 C): 상태만 첫 층에 넣고, 행동은 둘째 층에서 합친다.
    (state, 400) ReLU → (400 + action, 300) ReLU → (300, 1)"""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        h1, h2 = hidden
        self.l1 = nn.Linear(obs_dim, h1)
        self.l2 = nn.Linear(h1 + act_dim, h2)
        self.out = nn.Linear(h2, 1)

    def forward(self, s, a):
        x = F.relu(self.l1(s))
        x = F.relu(self.l2(torch.cat([x, a], 1)))
        return self.out(x)

    def l2_weights(self):
        return [self.l1.weight, self.l2.weight]


def init_output_layer(layer, bound=3e-3):
    """DDPG의 출력층 초기화: 가중치 U(−bound, bound), bias 0 (baselines의 tf.layers.dense 기본 bias 초기화).
    출력이 처음부터 0 근처에 있도록 해 tanh 포화와 큰 초기 Q값을 막는다."""
    with torch.no_grad():
        layer.weight.uniform_(-bound, bound)
        layer.bias.zero_()


class RunningMeanStd:
    """관측 정규화 (DDPG, OpenAI baselines 방식): 지금까지 본 관측의 평균·표준편차로
    (s − 평균) / 표준편차를 계산하고 [−clip, clip]으로 자른다. 분산 하한 1e-2 (baselines와 같음)."""

    def __init__(self, dim, clip=5.0):
        self.n, self.sum, self.sumsq, self.clip = 0, np.zeros(dim), np.zeros(dim), clip

    def update(self, x):
        x = np.asarray(x, np.float64)
        self.n += 1
        self.sum += x
        self.sumsq += x * x

    def torch_stats(self, device):
        mean = self.sum / max(self.n, 1)
        var = np.maximum(self.sumsq / max(self.n, 1) - mean ** 2, 1e-2)
        return (torch.as_tensor(mean, dtype=torch.float32, device=device),
                torch.as_tensor(np.sqrt(var), dtype=torch.float32, device=device))

    def state_dict(self):
        return dict(n=self.n, sum=self.sum.copy(), sumsq=self.sumsq.copy())

    def load_state_dict(self, d):
        self.n, self.sum, self.sumsq = d["n"], d["sum"].copy(), d["sumsq"].copy()


class OUNoise:
    """Ornstein-Uhlenbeck 탐색 노이즈 (DDPG): x ← x + θ(μ − x)dt + σ√dt·N(0, 1).
    θ 0.15, μ 0, σ 0.2 (논문 부록 C Table 3), dt 0.01 (baselines 기본값). 에피소드마다 0으로 초기화."""

    def __init__(self, dim, theta=0.15, sigma=0.2, dt=1e-2):
        self.dim, self.theta, self.sigma, self.dt = dim, theta, sigma, dt
        self.reset()

    def reset(self):
        self.x = np.zeros(self.dim)

    def sample(self):
        self.x = self.x + self.theta * (0.0 - self.x) * self.dt + self.sigma * np.sqrt(self.dt) * np.random.normal(size=self.dim)
        return self.x


class GaussianActor(nn.Module):
    """SAC 정책: tanh로 범위를 제한한 Gaussian (수업 슬라이드 29~30)."""

    def __init__(self, obs_dim, act_dim, max_action, hidden):
        super().__init__()
        self.body = mlp(obs_dim, 2 * act_dim, hidden)
        self.max_action = max_action

    def forward(self, s, deterministic=False):
        mu, log_std = self.body(s).chunk(2, dim=-1)
        log_std = log_std.clamp(-20, 2)
        if deterministic:
            return self.max_action * torch.tanh(mu), None
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)  # reparameterization trick
        a = torch.tanh(u)
        # log π(a|s): Gaussian log-prob에서 tanh와 스케일의 야코비안 보정
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        logp = logp - torch.log(self.max_action * (1 - a.pow(2)) + 1e-6).sum(-1, keepdim=True)
        return self.max_action * a, logp


def soft_update(net, target, tau):
    with torch.no_grad():
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.mul_(1 - tau).add_(tau * p)


# =============================================================================
# 에이전트 (공통 인터페이스)
#   act(s, explore)       환경에 보낼 행동 (numpy)
#   train_step(buf)       업데이트 1회, 손실 텐서 dict 반환 (.item()은 평가 때만 → GPU 동기화 최소화)
#   q_eval(s)             평가 정책의 행동에서 (Q1, min(Q1,Q2)) — 편향 측정용
#   policy_state_dict()   제출용 최종 정책
#   alpha                 SAC 온도 (그 외 None)
# =============================================================================
class TD3Agent:
    def __init__(self, obs_dim, act_dim, max_action, a, device):
        self.a, self.device, self.max_action, self.act_dim = a, device, max_action, act_dim
        self.actor = Actor(obs_dim, act_dim, max_action, a.hidden).to(device)
        if a.ddpg_orig:  # DDPG: 출력층 가중치를 U(−3e-3, 3e-3)로 초기화 (Lillicrap et al. 7절, baselines models.py)
            init_output_layer(self.actor.net[4])
        self.fixed = bool(a.fixed_actor)
        if self.fixed:  # [1-4] 학습된 정책을 고정하고 critic만 학습
            self.actor.load_state_dict(convert_legacy_actor(torch.load(a.fixed_actor, map_location="cpu")))
            self.actor.requires_grad_(False)
        self.actor_t = copy.deepcopy(self.actor)
        C = CriticDDPG if a.ddpg_orig else Critic
        self.q1 = C(obs_dim, act_dim, a.hidden).to(device)
        self.q2 = C(obs_dim, act_dim, a.hidden).to(device)  # cdq=0이면 학습하지 않음
        if a.ddpg_orig:
            init_output_layer(self.q1.out); init_output_layer(self.q2.out)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        critic_params = list(self.q1.parameters()) + (list(self.q2.parameters()) if a.cdq else [])
        self.critic_opt = torch.optim.Adam(critic_params, lr=a.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=a.actor_lr)
        self.it = 0
        self.alpha = None
        # DDPG 전용: 관측 정규화와 OU 노이즈 (그 외에는 None → 기존 동작과 동일)
        self.obs_rms = RunningMeanStd(obs_dim) if a.ddpg_orig else None
        self.ou = OUNoise(act_dim) if a.ddpg_orig else None

    def norm(self, s):
        """DDPG면 관측을 정규화한다 (actor·critic 입력 모두). 그 외에는 그대로."""
        if self.obs_rms is None:
            return s
        mean, std = self.obs_rms.torch_stats(s.device)
        return ((s - mean) / std).clamp(-self.obs_rms.clip, self.obs_rms.clip)

    def actor_in(self, s_raw, s_norm):
        """actor에 넣을 관측. 고정 actor(1-4)는 정규화 없이 학습된 TD3 정책이므로 원래 관측을 쓰고,
        그 외에는 critic과 같은 (DDPG면 정규화된) 관측을 쓴다. DDPG가 아니면 둘은 같다."""
        return s_raw if self.fixed else s_norm

    def observe(self, s):  # 버퍼에 저장하는 관측으로 정규화 통계 갱신 (baselines와 같음)
        if self.obs_rms is not None:
            self.obs_rms.update(s)

    def reset_noise(self):  # 에피소드 시작 시 OU 노이즈 초기화
        if self.ou is not None:
            self.ou.reset()

    @torch.no_grad()
    def act(self, s, explore):
        st = torch.as_tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
        act = self.actor(self.actor_in(st, self.norm(st))).cpu().numpy()[0]
        if explore:
            if self.ou is not None:  # DDPG: OU 노이즈
                act = act + self.ou.sample() * self.max_action
            else:
                act = act + np.random.normal(0, self.a.expl_noise * self.max_action, self.act_dim)
        return act.clip(-self.max_action, self.max_action)

    def train_step(self, buf):
        a = self.a
        self.it += 1
        s_raw, act, r, s2_raw, nd = buf.sample(a.batch_size, self.device)
        s, s2 = self.norm(s_raw), self.norm(s2_raw)  # DDPG가 아니면 그대로
        a_s2 = self.actor_in(s2_raw, s2)             # actor 입력 (고정 actor면 원래 관측)

        with torch.no_grad():
            # 목표값의 다음 행동: target actor (TD3·DDPG) 또는 현재 actor (DDQN-AC, 논문 4.2절)
            a2 = self.actor_t(a_s2) if a.target_actor == "target" else self.actor(a_s2)
            if a.tps:  # Target Policy Smoothing (논문 식 14)
                noise = (torch.randn_like(a2) * a.policy_noise * self.max_action).clamp(
                    -a.noise_clip * self.max_action, a.noise_clip * self.max_action)
                a2 = (a2 + noise).clamp(-self.max_action, self.max_action)
            q_next = self.q1_t(s2, a2)
            if a.cdq:  # Clipped Double Q-learning (논문 식 10)
                q_next = torch.min(q_next, self.q2_t(s2, a2))
            y = r + nd * a.gamma * q_next

        critic_loss = F.mse_loss(self.q1(s, act), y)
        if a.cdq:  # 두 critic 모두 같은 목표값 y로 학습 (Algorithm 1)
            critic_loss = critic_loss + F.mse_loss(self.q2(s, act), y)
        if a.critic_l2 > 0:  # DDPG: critic L2 정규화 (출력층 제외, baselines의 l2_regularizer = scale·Σw²/2)
            ws = self.q1.l2_weights() + (self.q2.l2_weights() if a.cdq else [])
            critic_loss = critic_loss + a.critic_l2 * 0.5 * sum((w ** 2).sum() for w in ws)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        out = {"critic_loss": critic_loss.detach()}

        if self.it % a.delay == 0:  # Delayed Policy Update (논문 5.2절)
            if not self.fixed:
                pi = self.actor(s)
                q1_pi = self.q1(s, pi)
                if a.actor_q == "q1":      # TD3 원본: Q1만 사용 (Algorithm 1, 슬라이드 23)
                    q_pi = q1_pi
                elif a.actor_q == "min":   # SAC 방식 (슬라이드 29)
                    q_pi = torch.min(q1_pi, self.q2(s, pi))
                else:
                    q_pi = 0.5 * (q1_pi + self.q2(s, pi))
                actor_loss = -q_pi.mean()
                self.actor_opt.zero_grad()
                actor_loss.backward()
                self.actor_opt.step()
                out["actor_loss"] = actor_loss.detach()
                soft_update(self.actor, self.actor_t, a.tau)
            soft_update(self.q1, self.q1_t, a.tau)
            if a.cdq:
                soft_update(self.q2, self.q2_t, a.tau)
        return out

    @torch.no_grad()
    def q_eval(self, st):
        sn = self.norm(st)
        pi = self.actor(self.actor_in(st, sn))
        q1 = self.q1(sn, pi)
        qmin = torch.min(q1, self.q2(sn, pi)) if self.a.cdq else q1
        return q1, qmin

    def policy_state_dict(self):
        return self.actor.state_dict()

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), actor_t=self.actor_t.state_dict(),
                    q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                    q1_t=self.q1_t.state_dict(), q2_t=self.q2_t.state_dict(),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(), it=self.it,
                    obs_rms=self.obs_rms.state_dict() if self.obs_rms else None)

    def load_state_dict(self, d):
        if "critic" in d:  # 이전 버전 td3.py로 만든 체크포인트
            d = convert_legacy_td3(d, self.a.cdq)
        for k in ["actor", "actor_t", "q1", "q2", "q1_t", "q2_t", "actor_opt", "critic_opt"]:
            getattr(self, k).load_state_dict(d[k])
        self.it = d["it"]
        if self.obs_rms is not None:
            self.obs_rms.load_state_dict(d["obs_rms"])

    def policy_bundle(self):
        """DDPG의 정책은 관측 정규화 통계까지 있어야 다시 쓸 수 있으므로 함께 저장한다."""
        return dict(actor=self.actor.state_dict(), obs_rms=self.obs_rms.state_dict()) if self.obs_rms else None


def convert_legacy_actor(sd):
    """이전 버전 td3.py의 Actor(l1/l2/l3) 가중치 이름을 현재 형식(net.0/net.2/net.4)으로 바꾼다.
    이미 현재 형식이면 그대로 돌려준다."""
    if "l1.weight" not in sd:
        return sd
    amap = {"l1": "net.0", "l2": "net.2", "l3": "net.4"}
    return {amap[k.split(".")[0]] + "." + k.split(".")[1]: v for k, v in sd.items()}


def convert_legacy_td3(d, cdq):
    """이전 버전(Actor: l1/l2/l3, Critic: q1/q2 Sequential 하나로 묶음) 체크포인트를 현재 형식으로 변환.
    이전 버전으로 시작해 중간에 끊긴 실행을 새 코드로 이어서 학습할 수 있게 한다."""
    conv_actor = convert_legacy_actor
    split = lambda sd, h: {"net." + k[len(h) + 1:]: v for k, v in sd.items() if k.startswith(h + ".")}
    critic_opt = copy.deepcopy(d["critic_opt"])
    if not cdq:  # 이전 버전은 cdq=0이어도 q2 파라미터가 옵티마이저에 들어 있었음 → q1의 6개만 남김
        critic_opt["state"] = {i: v for i, v in critic_opt["state"].items() if i < 6}
        critic_opt["param_groups"][0]["params"] = list(range(6))
    return dict(actor=conv_actor(d["actor"]), actor_t=conv_actor(d["actor_t"]),
                q1=split(d["critic"], "q1"), q2=split(d["critic"], "q2"),
                q1_t=split(d["critic_t"], "q1"), q2_t=split(d["critic_t"], "q2"),
                actor_opt=d["actor_opt"], critic_opt=critic_opt, it=d["it"])


class DQACAgent:
    """Double Q-learning actor-critic (논문 4.2절):
       actor π1, π2와 critic Q1, Q2를 따로 두고, π1은 Q1을, π2는 Q2를 최대화한다.
       y1 = r + γ Q2'(s', π1(s')),  y2 = r + γ Q1'(s', π2(s'))   (actor는 target network 없이 현재 actor 사용)
       --tps, --delay를 따른다: Fig 2(편향)는 AHE 기반(--tps 0 --delay 1, 논문에 명시가 없어 우리가 정한 가정),
       Table 2·Fig 8(성능)은 논문 6.2절대로 TPS·DP 포함(--tps 1 --delay 2).
       환경과의 상호작용과 평가는 π1로 한다."""

    def __init__(self, obs_dim, act_dim, max_action, a, device):
        self.a, self.device, self.max_action, self.act_dim = a, device, max_action, act_dim
        self.pi = [Actor(obs_dim, act_dim, max_action, a.hidden).to(device) for _ in range(2)]
        self.q = [Critic(obs_dim, act_dim, a.hidden).to(device) for _ in range(2)]
        self.q_t = [copy.deepcopy(q) for q in self.q]
        self.pi_opt = [torch.optim.Adam(p.parameters(), lr=a.lr) for p in self.pi]
        self.q_opt = [torch.optim.Adam(q.parameters(), lr=a.lr) for q in self.q]
        self.it = 0
        self.alpha = None

    @torch.no_grad()
    def act(self, s, explore):
        st = torch.as_tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
        act = self.pi[0](st).cpu().numpy()[0]
        if explore:
            act = act + np.random.normal(0, self.a.expl_noise * self.max_action, self.act_dim)
        return act.clip(-self.max_action, self.max_action)

    def train_step(self, buf):
        a = self.a
        self.it += 1
        s, act, r, s2, nd = buf.sample(a.batch_size, self.device)
        with torch.no_grad():
            y = []
            for i in range(2):
                a2 = self.pi[i](s2)
                if a.tps:
                    noise = (torch.randn_like(a2) * a.policy_noise * self.max_action).clamp(
                        -a.noise_clip * self.max_action, a.noise_clip * self.max_action)
                    a2 = (a2 + noise).clamp(-self.max_action, self.max_action)
                y.append(r + nd * a.gamma * self.q_t[1 - i](s2, a2))
        loss_sum = 0.0
        for i in range(2):
            loss = F.mse_loss(self.q[i](s, act), y[i])
            self.q_opt[i].zero_grad()
            loss.backward()
            self.q_opt[i].step()
            loss_sum = loss_sum + loss.detach()
        if self.it % a.delay == 0:
            for i in range(2):
                actor_loss = -self.q[i](s, self.pi[i](s)).mean()
                self.pi_opt[i].zero_grad()
                actor_loss.backward()
                self.pi_opt[i].step()
                soft_update(self.q[i], self.q_t[i], a.tau)
        return {"critic_loss": loss_sum}

    @torch.no_grad()
    def q_eval(self, st):
        q1 = self.q[0](st, self.pi[0](st))
        return q1, q1

    def policy_state_dict(self):
        return self.pi[0].state_dict()

    def state_dict(self):
        d = dict(it=self.it)
        for i in range(2):
            d.update({f"pi{i}": self.pi[i].state_dict(), f"q{i}": self.q[i].state_dict(),
                      f"q_t{i}": self.q_t[i].state_dict(), f"pi_opt{i}": self.pi_opt[i].state_dict(),
                      f"q_opt{i}": self.q_opt[i].state_dict()})
        return d

    def load_state_dict(self, d):
        for i in range(2):
            self.pi[i].load_state_dict(d[f"pi{i}"]); self.q[i].load_state_dict(d[f"q{i}"])
            self.q_t[i].load_state_dict(d[f"q_t{i}"]); self.pi_opt[i].load_state_dict(d[f"pi_opt{i}"])
            self.q_opt[i].load_state_dict(d[f"q_opt{i}"])
        self.it = d["it"]


class SACAgent:
    """Soft Actor-Critic (수업 슬라이드 26~33, ex021과 같은 목적함수).
       critic 목표값: y = r + γ (min Q'(s', ã') − α log π(ã'|s')),  ã' ~ π(·|s')
       actor: α log π(a|s) − min Q(s, a) 최소화
       --auto_alpha 1이면 목표 엔트로피 −|A|로 α를 자동 튜닝 (Haarnoja et al., arXiv:1812.05905)
       편향 측정 주의: SAC의 Q에는 미래 엔트로피 보너스가 포함되므로 실제 할인 수익과 직접 비교할 수 없다."""

    def __init__(self, obs_dim, act_dim, max_action, a, device):
        self.a, self.device, self.max_action = a, device, max_action
        self.pi = GaussianActor(obs_dim, act_dim, max_action, a.hidden).to(device)
        self.q1 = Critic(obs_dim, act_dim, a.hidden).to(device)
        self.q2 = Critic(obs_dim, act_dim, a.hidden).to(device)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.pi_opt = torch.optim.Adam(self.pi.parameters(), lr=a.lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=a.lr)
        self.log_alpha = torch.tensor(float(np.log(a.alpha)), device=device, requires_grad=bool(a.auto_alpha))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=a.lr) if a.auto_alpha else None
        self.target_entropy = -float(act_dim)
        self.it = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, s, explore):
        st = torch.as_tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
        act, _ = self.pi(st, deterministic=not explore)
        return act.cpu().numpy()[0]

    def train_step(self, buf):
        a = self.a
        self.it += 1
        s, act, r, s2, nd = buf.sample(a.batch_size, self.device)
        alpha = self.alpha.detach()
        with torch.no_grad():
            a2, logp2 = self.pi(s2)
            q_next = torch.min(self.q1_t(s2, a2), self.q2_t(s2, a2)) - alpha * logp2
            y = r + nd * a.gamma * q_next
        critic_loss = F.mse_loss(self.q1(s, act), y) + F.mse_loss(self.q2(s, act), y)
        self.q_opt.zero_grad()
        critic_loss.backward()
        self.q_opt.step()

        pi, logp = self.pi(s)
        actor_loss = (alpha * logp - torch.min(self.q1(s, pi), self.q2(s, pi))).mean()
        self.pi_opt.zero_grad()
        actor_loss.backward()
        self.pi_opt.step()

        if self.alpha_opt is not None:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        soft_update(self.q1, self.q1_t, a.tau)
        soft_update(self.q2, self.q2_t, a.tau)
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach()}

    @torch.no_grad()
    def q_eval(self, st):
        pi, _ = self.pi(st, deterministic=True)
        q1 = self.q1(st, pi)
        return q1, torch.min(q1, self.q2(st, pi))

    def policy_state_dict(self):
        return self.pi.state_dict()

    def state_dict(self):
        return dict(pi=self.pi.state_dict(), q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                    q1_t=self.q1_t.state_dict(), q2_t=self.q2_t.state_dict(),
                    pi_opt=self.pi_opt.state_dict(), q_opt=self.q_opt.state_dict(),
                    log_alpha=self.log_alpha.detach().clone(),
                    alpha_opt=self.alpha_opt.state_dict() if self.alpha_opt else None, it=self.it)

    def load_state_dict(self, d):
        for k in ["pi", "q1", "q2", "q1_t", "q2_t", "pi_opt", "q_opt"]:
            getattr(self, k).load_state_dict(d[k])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"])
        if self.alpha_opt is not None:
            self.alpha_opt.load_state_dict(d["alpha_opt"])
        self.it = d["it"]


AGENTS = {"td3": TD3Agent, "dqac": DQACAgent, "sac": SACAgent}


# =============================================================================
# 평가
# =============================================================================
@torch.no_grad()
def evaluate(agent, a, step, ep_writer=None, qtrace_writer=None):
    """평가 정책(탐색 노이즈 없음)으로 a.eval_episodes개 에피소드를 실행한다.
    편향 측정(간단한 방식): 각 에피소드 시작 상태 s0에서 critic의 Q(s0, π(s0))와
    그 에피소드에서 실제로 받은 할인 수익 G0를 비교한다. 평가용 seed는 학습과 겹치지 않게 고정."""
    env = gym.make(a.env)
    rets, lens, q0s, q0mins, g0s = [], [], [], [], []
    for ep in range(a.eval_episodes):
        s, _ = env.reset(seed=a.seed + 10_000 + ep)
        trace = qtrace_writer is not None and ep == 0
        qs, qmins, rewards = [], [], []
        done, term = False, False
        while True:
            if trace or not qs:  # 시작 상태는 항상, 시점별 기록 시에는 매 시점 Q 계산
                st = torch.as_tensor(s, dtype=torch.float32, device=agent.device).unsqueeze(0)
                q1, qmin = agent.q_eval(st)
                qs.append(q1.item()); qmins.append(qmin.item())
            if done:
                break
            s, r, term, trunc, _ = env.step(agent.act(s, explore=False))
            rewards.append(r)
            done = term or trunc
            if done and not trace:
                break
        # 할인 수익(return-to-go)을 뒤에서부터 계산
        g, gs = 0.0, np.zeros(len(rewards))
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + a.gamma * g
            gs[t] = g
        rets.append(float(np.sum(rewards))); lens.append(len(rewards))
        q0s.append(qs[0]); q0mins.append(qmins[0]); g0s.append(float(gs[0]))
        if ep_writer is not None:
            ep_writer.writerow(dict(step=step, episode=ep, **{"return": rets[-1]}, length=lens[-1],
                                    q0=qs[0], q0_min=qmins[0], g0=gs[0]))
        if trace:  # 마지막 상태(종료 후)의 Q는 제외하고 각 시점 t의 Q(s_t)와 G_t를 기록
            for t in range(len(rewards)):
                qtrace_writer.writerow(dict(step=step, t=t, q=qs[t], q_min=qmins[t], g=gs[t],
                                            terminated=int(term and t == len(rewards) - 1)))
    env.close()
    return dict(eval_return=float(np.mean(rets)), eval_return_std=float(np.std(rets)),
                q_est=float(np.mean(q0s)), q_est_min=float(np.mean(q0mins)), q_true=float(np.mean(g0s)))


# =============================================================================
# CSV 로그 (기존 파일의 열 구성을 유지하며 이어 쓰기)
# =============================================================================
class CSVLog:
    def __init__(self, path, fields, fresh):
        if fresh and os.path.exists(path):
            os.remove(path)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as f:
                fields = next(csv.reader(f))  # 이전 버전 코드로 만든 파일이면 그 열만 쓴다
            self.f = open(path, "a", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        else:
            self.f = open(path, "w", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
            self.w.writeheader()

    def writerow(self, row):
        self.w.writerow(row)

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()

    def truncate_after(self, path, step):
        """체크포인트 이후에 기록된 행(재개 시 다시 계산될 행)을 지운다."""
        self.f.close()
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        keep = [rows[0]] + [r for r in rows[1:] if r and float(r[0]) <= step]
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(keep)
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=keep[0], extrasaction="ignore")


# =============================================================================
# 체크포인트 (Colab 세션 끊김 대비)
# =============================================================================
def acquire_lock(out_dir):
    """같은 실행이 동시에 두 번 돌아가지 않게 한다 (예: 같은 셀을 두 번 실행하거나 두 노트북에서 같은 설정을 동시에 돌리는 경우).
    잠금 파일에 '호스트 이름 pid'를 적어 둔다. 같은 머신에서 그 pid가 아직 td3.py를 실행 중일 때만 '실행 중'으로 본다.
    (Colab 세션이 바뀌면 호스트가 달라지므로 남아 있던 잠금은 자동으로 넘겨받는다)"""
    path = os.path.join(out_dir, "run.lock")
    if os.path.exists(path):
        try:
            host, pid = open(path).read().split()
            pid = int(pid)
            cmd_path = f"/proc/{pid}/cmdline"
            alive = (host == platform.node() and pid != os.getpid() and os.path.exists(cmd_path)
                     and b"td3.py" in open(cmd_path, "rb").read())
        except Exception:
            alive = False
        if alive:
            print(f"[busy] 이미 실행 중 (pid {pid}): {out_dir}")
            return False
    with open(path, "w") as f:
        f.write(f"{platform.node()} {os.getpid()}")
    return True


def release_lock(out_dir):
    path = os.path.join(out_dir, "run.lock")
    if os.path.exists(path):
        os.remove(path)


def save_ckpt(path, agent, buf, step, elapsed, env):
    tmp = path + ".tmp"
    rng = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    torch.save(dict(agent=agent.state_dict(), buf=buf.state_dict(), step=step, elapsed=elapsed, rng=rng,
                    env_rng=env.unwrapped.np_random.bit_generator.state,
                    act_rng=env.action_space.np_random.bit_generator.state), tmp)
    os.replace(tmp, path)  # 저장 중 끊겨도 기존 체크포인트가 깨지지 않게


# =============================================================================
# 학습
# =============================================================================
def main(argv=None):
    a = get_args(argv)
    out_dir = os.path.join(a.out, run_name(a))
    final_path = os.path.join(out_dir, "actor_final.pt")
    if os.path.exists(final_path):
        print(f"[skip] 이미 끝난 실행: {out_dir}")
        return out_dir

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    torch.set_num_threads(1)  # 병렬 실행 시 프로세스끼리 CPU 코어를 나눠 쓰도록
    os.makedirs(out_dir, exist_ok=True)
    if not acquire_lock(out_dir):
        sys.exit(3)  # 노트북의 실행 셀에 '실패'로 표시되어, 같은 실행이 이미 돌고 있음을 알 수 있게
    cfg_path = os.path.join(out_dir, "config.json")
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    resuming = os.path.exists(ckpt_path)
    if not resuming:
        json.dump(vars(a), open(cfg_path, "w"), indent=2, ensure_ascii=False)
    else:  # 같은 폴더에 다른 설정으로 이어 쓰는 실수 방지
        old = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        diff = {k: (old[k], v) for k, v in vars(a).items()
                if k in old and old[k] != v and k not in ("out", "device", "total_steps", "ckpt_freq")}
        if diff:
            raise RuntimeError(f"기존 실행과 설정이 다릅니다: {diff}")

    set_seed(a.seed)
    env = gym.make(a.env)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    hi, lo = env.action_space.high, env.action_space.low
    assert np.allclose(hi, -lo) and np.allclose(hi, hi[0]), "행동 범위가 대칭이고 차원마다 같아야 합니다."
    max_action = float(hi[0])
    is_mujoco = hasattr(env.unwrapped, "data")
    qpos_dim = env.unwrapped.data.qpos.size if is_mujoco else 0
    qvel_dim = env.unwrapped.data.qvel.size if is_mujoco else 0

    agent = AGENTS[a.algo](obs_dim, act_dim, max_action, a, device)
    buf = ReplayBuffer(obs_dim, act_dim, a.total_steps, qpos_dim, qvel_dim)

    step, elapsed = 0, 0.0
    s, _ = env.reset(seed=a.seed)
    env.action_space.seed(a.seed)
    observe = getattr(agent, "observe", lambda s: None)      # DDPG: 관측 정규화 통계
    reset_noise = getattr(agent, "reset_noise", lambda: None)  # DDPG: OU 노이즈 초기화
    # 학습 시작 시점: 기존 실험은 start_steps 그대로. DDPG는 무작위 행동 없이 batch 크기만큼 모이면 시작
    learn_start = max(a.start_steps, a.batch_size) if a.ddpg_orig else a.start_steps
    if resuming:
        # CPU로 불러온다: 난수 상태(ByteTensor)는 CPU에 있어야 하고,
        # 네트워크·옵티마이저는 load_state_dict가 각 파라미터의 장치(GPU)로 알아서 옮긴다
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ck["agent"])
        buf.load_state_dict(ck["buf"])
        step, elapsed = ck["step"], ck.get("elapsed", 0.0)
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        if ck["rng"].get("cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
            except Exception:
                pass
        env.unwrapped.np_random.bit_generator.state = ck["env_rng"]
        env.action_space.np_random.bit_generator.state = ck["act_rng"]
        s, _ = env.reset()  # 진행 중이던 에피소드는 버리고 새 에피소드로 시작
        reset_noise()
        print(f"[resume] {out_dir} step {step}")

    with open(os.path.join(out_dir, "sessions.jsonl"), "a") as f:
        f.write(json.dumps(dict(env_info(device), start_step=step), ensure_ascii=False) + "\n")

    paths = {k: os.path.join(out_dir, k + ".csv") for k in ["log", "eval_episodes", "qtrace"]}
    log = CSVLog(paths["log"], LOG_FIELDS, fresh=not resuming)
    ep_log = CSVLog(paths["eval_episodes"], EP_FIELDS, fresh=not resuming)
    qlog = CSVLog(paths["qtrace"], QTRACE_FIELDS, fresh=not resuming) if a.qtrace else None
    if resuming:  # 체크포인트 이후 기록된 평가 결과는 다시 계산되므로 지운다
        log.truncate_after(paths["log"], step)
        ep_log.truncate_after(paths["eval_episodes"], step)
        if qlog:
            qlog.truncate_after(paths["qtrace"], step)

    t0, step0, last = time.time(), step, None
    while step < a.total_steps:
        qpos = env.unwrapped.data.qpos.copy() if is_mujoco else None
        qvel = env.unwrapped.data.qvel.copy() if is_mujoco else None

        if step < a.start_steps:
            act = env.action_space.sample()
        else:
            act = agent.act(s, explore=True)
        s2, r, term, trunc, _ = env.step(act)
        observe(s)
        r_train = r + np.random.normal(0, a.reward_noise) if a.reward_noise > 0 else r
        # 기본: 시간 제한(truncated)은 진짜 종료가 아니므로 bootstrap을 유지한다 (terminated만 종료로 저장)
        # [3-1] --truncation_as_terminal 1: 수업 ex020처럼 시간 제한도 종료로 저장
        terminal = term or (trunc and bool(a.truncation_as_terminal))
        buf.add(s, act, r_train, s2, terminal, qpos, qvel)
        s = s2
        step += 1
        if term or trunc:
            s, _ = env.reset()
            reset_noise()

        if step >= learn_start:
            last = agent.train_step(buf)

        if step % a.eval_freq == 0:
            res = evaluate(agent, a, step, ep_log, qlog)
            now = elapsed + time.time() - t0
            row = dict(step=step, time=round(now, 1), bias=res["q_est"] - res["q_true"],
                       critic_loss=last["critic_loss"].item() if last else float("nan"),
                       alpha=float(agent.alpha) if agent.alpha is not None else float("nan"), **res)
            log.writerow(row); log.flush(); ep_log.flush()
            if qlog:
                qlog.flush()
            print(f"step {step:7d} | return {res['eval_return']:8.1f} | Q_est {res['q_est']:8.1f} | "
                  f"Q_true {res['q_true']:8.1f} | {(step - step0) / max(time.time() - t0, 1e-9):.0f} it/s", flush=True)

        if step % a.ckpt_freq == 0 or step == a.total_steps:
            save_ckpt(ckpt_path, agent, buf, step, elapsed + time.time() - t0, env)

    bundle = getattr(agent, "policy_bundle", lambda: None)()
    if bundle is not None:  # DDPG: actor + 관측 정규화 통계를 따로 저장 (actor_final.pt는 형식을 유지)
        torch.save(bundle, os.path.join(out_dir, "policy_with_obs_norm.pt"))
    torch.save(agent.policy_state_dict(), final_path + ".tmp")
    os.replace(final_path + ".tmp", final_path)  # 이 파일이 있으면 '끝난 실행'으로 간주
    for lg in [log, ep_log, qlog]:
        if lg:
            lg.close()
    release_lock(out_dir)
    print("done:", out_dir)
    return out_dir


if __name__ == "__main__":
    main()
