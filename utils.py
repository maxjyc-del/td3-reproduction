"""
실행·분석 공통 함수 (챕터 노트북 ch1·ch2·ch3이 함께 사용)

실행
  make_jobs(variants, seeds)        {이름: 플래그} × seed → 작업 목록
  status(jobs)                      작업별 상태 (done / step N / todo)
  run_jobs(jobs, n_parallel)        td3.py를 병렬 실행. 끝난 실행은 건너뛰고 끊긴 실행은 이어서 함
불러오기
  load(flags, seeds)                {seed: log.csv DataFrame} (기본: 끝난 실행만)
  load_file(flags, seeds, name)     eval_episodes.csv, qtrace.csv 등
지표·통계
  final_return, max_return, iqm, ci_t, bootstrap_ci, compare
그래프·표
  plot_curve, plot_bias, summary_table, show_table, save_fig, save_table
"""
import glob, os, shlex, subprocess, sys, time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import td3

RUNS = "runs"
FIG_DIR = "figures"
LOG_DIR = "logs"

# 논문 수치 (Hopper-v1, 1M step, 10 seed)
PAPER_TABLE1_HOPPER = {  # Max Average Return (± 표준편차는 TD3만 보고됨)
    "TD3": 3564.07, "DDPG": 2020.46, "Our DDPG": 1860.02, "PPO": 2164.70,
    "TRPO": 2471.30, "ACKTR": 2428.39, "SAC": 2996.66}
PAPER_TABLE2_HOPPER = {  # 마지막 10회 평가 평균
    "TD3": 3304.75, "DDPG": 1731.94, "AHE": 1061.77,
    "AHE + DP": 1465.11, "AHE + TPS": 907.56, "AHE + CDQ": 1134.14,
    "TD3 - DP": 2407.42, "TD3 - TPS": 2392.59, "TD3 - CDQ": 1837.32,
    "DQ-AC": 1773.71, "DDQN-AC": 2155.75}


# =============================================================================
# 경로
# =============================================================================
def _args(flags, seed=0, runs=RUNS):
    return td3.get_args(shlex.split(flags) + ["--seed", str(seed), "--out", runs])


def run_dir(flags, seed, runs=RUNS):
    """td3.py와 똑같은 규칙으로 결과 폴더 경로를 만든다 (이름 규칙이 어긋날 일이 없음)."""
    a = _args(flags, seed, runs)
    return os.path.join(runs, td3.run_name(a))


def is_done(flags, seed, runs=RUNS):
    return os.path.exists(os.path.join(run_dir(flags, seed, runs), "actor_final.pt"))


# =============================================================================
# 실행
# =============================================================================
def make_jobs(variants, seeds):
    """variants: {이름: 플래그 문자열}, seeds: [0, 1, ...] 또는 {이름: [seed...]}"""
    jobs = []
    for name, flags in variants.items():
        for sd in (seeds[name] if isinstance(seeds, dict) else seeds):
            jobs.append(dict(name=name, flags=flags, seed=sd))
    return jobs


def _progress(flags, seed, runs=RUNS):
    d = run_dir(flags, seed, runs)
    if os.path.exists(os.path.join(d, "actor_final.pt")):
        return "done"
    log = os.path.join(d, "log.csv")
    if os.path.exists(log):
        try:
            df = pd.read_csv(log)
            if len(df):
                return f"step {int(df['step'].iloc[-1])}"
        except Exception:
            pass
        return "started"
    return "todo"


def status(jobs, runs=RUNS):
    rows = [dict(name=j["name"], seed=j["seed"], status=_progress(j["flags"], j["seed"], runs)) for j in jobs]
    df = pd.DataFrame(rows)
    if len(df):
        print(f"done {sum(df.status == 'done')} / {len(df)}")
    return df


def run_jobs(jobs, n_parallel=2, runs=RUNS, poll=60, python=sys.executable):
    """작업을 n_parallel개씩 동시에 실행하고 모두 끝날 때까지 기다린다.
    세션이 끊기면 같은 셀을 다시 실행하면 된다 (끝난 실행은 건너뛰고, 끊긴 실행은 체크포인트부터 이어서)."""
    todo = [j for j in jobs if not is_done(j["flags"], j["seed"], runs)]
    print(f"전체 {len(jobs)}개 중 실행할 작업 {len(todo)}개, 동시 실행 {n_parallel}개")
    os.makedirs(LOG_DIR, exist_ok=True)
    running, failed, t0 = [], [], time.time()
    td3_path = os.path.join(os.path.dirname(os.path.abspath(td3.__file__)), "td3.py")
    while todo or running:
        while todo and len(running) < n_parallel:
            j = todo.pop(0)
            tag = os.path.dirname(td3.run_name(_args(j["flags"], j["seed"], runs))).replace("/", "_")
            logf = os.path.join(LOG_DIR, f"{tag}_seed{j['seed']}.txt")
            cmd = [python, td3_path] + shlex.split(j["flags"]) + ["--seed", str(j["seed"]), "--out", runs]
            p = subprocess.Popen(cmd, stdout=open(logf, "a"), stderr=subprocess.STDOUT)
            running.append((p, j, logf))
            print(f"[start] {j['name']} seed{j['seed']}")
        time.sleep(poll if running else 0)
        still = []
        for p, j, logf in running:
            if p.poll() is None:
                still.append((p, j, logf))
            elif p.returncode == 0:
                print(f"[done ] {j['name']} seed{j['seed']}")
            else:
                failed.append(j)
                tail = open(logf).read().strip().splitlines()[-5:]
                print(f"[FAIL ] {j['name']} seed{j['seed']} (로그: {logf})\n  " + "\n  ".join(tail))
        running = still
        if running:
            prog = ", ".join(f"{j['name']}/s{j['seed']}: {_progress(j['flags'], j['seed'], runs)}" for _, j, _ in running)
            print(f"  [{(time.time() - t0) / 60:5.1f}분] {prog}")
    print(f"완료. 실패 {len(failed)}개")
    return failed


# =============================================================================
# 불러오기
# =============================================================================
def load_file(flags, seeds, name="log", runs=RUNS, only_done=True):
    out = {}
    for sd in seeds:
        d = run_dir(flags, sd, runs)
        path = os.path.join(d, name + ".csv")
        if not os.path.exists(path):
            continue
        if only_done and not os.path.exists(os.path.join(d, "actor_final.pt")):
            continue
        out[sd] = pd.read_csv(path)
    return out


def load(flags, seeds, runs=RUNS, only_done=True):
    """{seed: log.csv DataFrame}. only_done=False면 진행 중인 실행도 포함 (통계에는 끝난 실행만 쓰는 것을 권장)."""
    return load_file(flags, seeds, "log", runs, only_done)


def _stack(logs, col):
    """seed별 로그를 공통 step에 맞춰 (seed 수 × 시점 수) 배열로 만든다."""
    dfs = list(logs.values())
    common = set(dfs[0]["step"])
    for d in dfs[1:]:
        common &= set(d["step"])
    steps = np.array(sorted(common))
    Y = np.stack([d.set_index("step").loc[steps, col].to_numpy(dtype=float) for d in dfs])
    return steps, Y


# =============================================================================
# 지표와 통계
# =============================================================================
def final_return(df, k=10):
    """마지막 k회 평가의 평균 수익 (논문 Table 2 방식)"""
    return float(df["eval_return"].iloc[-k:].mean())


def max_return(df):
    """학습 중 최대 평균 수익 (논문 Table 1 방식 — 낙관적인 지표)"""
    return float(df["eval_return"].max())


METRICS = {"final": final_return, "max": max_return}


def per_seed(logs, metric="final"):
    f = METRICS[metric] if isinstance(metric, str) else metric
    return np.array([f(df) for df in logs.values()])


def iqm(x):
    """사분위 평균: 위아래 25%를 잘라낸 평균 (Agarwal et al., NeurIPS 2021)"""
    return float(stats.trim_mean(np.asarray(x, float), 0.25))


def ci_t(x, level=0.95):
    """t분포 신뢰구간 → (평균, 반폭). seed 1개면 반폭 nan."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def bootstrap_ci(x, stat=np.mean, level=0.95, n_boot=10_000, seed=0):
    """seed를 복원추출하는 percentile bootstrap → (통계량, 하한, 상한)"""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(stat(x)), float(lo), float(hi)


def compare(x, y):
    """두 변형의 seed별 점수 비교.
    p_improve: X에서 하나, Y에서 하나를 뽑았을 때 X가 더 클 확률 (동점은 1/2) — rliable의 probability of improvement
    welch_p: Welch t-검정 p값 (seed 수가 적으면 검정력이 낮다는 점에 유의)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    p_imp = float(np.mean([(xi > yj) + 0.5 * (xi == yj) for xi in x for yj in y]))
    welch = stats.ttest_ind(x, y, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else float("nan")
    return dict(p_improve=p_imp, welch_p=float(welch))


# =============================================================================
# 그래프
# =============================================================================
def _smooth(y, w):
    if w <= 1:
        return y
    k = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def plot_curve(ax, logs, col="eval_return", label=None, band="ci", smooth=1, color=None, ls="-"):
    """band: 'ci'(seed 간 95% t 신뢰구간) | 'halfstd'(표준편차의 절반 — 논문 Fig 5 방식) | 'none'
    smooth: 이동평균 창 크기 (논문 Fig 5는 균일 smoothing 적용)"""
    if not logs:
        return None
    steps, Y = _stack(logs, col)
    m = _smooth(Y.mean(0), smooth)
    n = Y.shape[0]
    if band == "ci" and n > 1:
        h = stats.t.ppf(0.975, n - 1) * Y.std(0, ddof=1) / np.sqrt(n)
    elif band == "halfstd" and n > 1:
        h = 0.5 * Y.std(0, ddof=1)
    else:
        h = None
    line, = ax.plot(steps, m, label=f"{label} (n={n})" if label else None, color=color, ls=ls)
    if h is not None:
        h = _smooth(h, smooth)
        ax.fill_between(steps, m - h, m + h, alpha=0.2, color=line.get_color())
    return line


def plot_bias(ax, logs, label, color=None, band="ci"):
    """논문 Fig 1·2 형식: 추정값(실선)과 실제 할인 수익(점선)을 같은 색으로"""
    line = plot_curve(ax, logs, "q_est", f"{label} estimate", band=band, color=color)
    if line is not None:
        plot_curve(ax, logs, "q_true", f"{label} true", band=band, color=line.get_color(), ls="--")


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name + ".png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved:", path)


# =============================================================================
# 표
# =============================================================================
def summary_table(variants, seeds, metric="final", paper=None, runs=RUNS):
    """변형별 seed 점수의 평균 ± 95% CI(t), 표준편차, IQM, (논문 수치)를 한 표로.
    variants: {이름: 플래그}, paper: {이름: 논문 수치} (선택)"""
    rows = []
    for name, flags in variants.items():
        sd = seeds[name] if isinstance(seeds, dict) else seeds
        logs = load(flags, sd, runs)
        x = per_seed(logs, metric) if logs else np.array([])
        mean, h = ci_t(x)
        rows.append(dict(variant=name, n=len(x), mean=mean, ci95=h,
                         std=float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
                         iqm=iqm(x) if len(x) else float("nan"),
                         **({"paper": paper.get(name, float("nan"))} if paper else {})))
    df = pd.DataFrame(rows).set_index("variant")
    if paper:  # 절댓값이 아니라 순위가 같은지 비교 (step 수·환경 버전이 다르므로)
        df["rank_ours"] = df["mean"].rank(ascending=False)
        df["rank_paper"] = df["paper"].rank(ascending=False)
    return df


def show_table(df, digits=1):
    """'평균 ± CI' 형식으로 보기 좋게"""
    out = df.copy()
    out["mean ± 95%CI"] = [f"{m:.{digits}f} ± {h:.{digits}f}" if h == h else f"{m:.{digits}f}"
                           for m, h in zip(df["mean"], df["ci95"])]
    cols = ["n", "mean ± 95%CI", "std", "iqm"] + [c for c in ["paper", "rank_ours", "rank_paper"] if c in df]
    return out[cols].round(digits)


def rank_agreement(df):
    """우리 결과와 논문 수치의 순위 상관 (Spearman). 둘 다 있는 행만 사용."""
    d = df.dropna(subset=["mean", "paper"])
    if len(d) < 3:
        return float("nan")
    return float(stats.spearmanr(d["mean"], d["paper"]).correlation)


def save_table(df, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name + ".csv")
    df.to_csv(path)
    print("saved:", path)
