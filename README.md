# TD3 재현과 검증

Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (ICML 2018, [arXiv:1802.09477](https://arxiv.org/abs/1802.09477))의 재현 프로젝트입니다. 강화학습개론 수업 과제로 진행했습니다.

| 장 | 질문 | 노트북 |
|---|---|---|
| 1장 재현 | 논문의 주장이 재현되는가 | [`notebooks/ch1_reproduction.ipynb`](notebooks/ch1_reproduction.ipynb) |
| 2장 검증 | 평가 방식과 실험 조건을 바꿔도 결론이 유지되는가 | [`notebooks/ch2_validation.ipynb`](notebooks/ch2_validation.ipynb) |
| 3장 추가 실험 | 논문이 실험 없이 정한 구현 방식을 바꾸면 결과가 달라지는가 | [`notebooks/ch3_extra.ipynb`](notebooks/ch3_extra.ipynb) |

## 폴더 구조

```
td3-reproduction/
├── README.md
├── requirements.txt
├── td3.py            학습 코드 (TD3, DDPG, AHE, ablation, DQ-AC, DDQN-AC, SAC)
├── utils.py          병렬 실행, 결과 로드, 통계, 그래프
├── evaluate.py       학습된 정책을 불러와 평가
├── notebooks/        장별 노트북 ch1 ~ ch3 (Colab, 출력 포함)
├── figures/          장별 그림과 CSV (chapter1 ~ 3)
└── models/           학습된 정책 132개 (약 77MB)
```

## 실행 방법

노트북은 Google Colab과 Google Drive를 기준으로 작성되어 있습니다.

1. Drive에 `MyDrive/td3_repro` 폴더를 만들고 `td3.py`, `utils.py`를 올립니다.
2. Colab에서 노트북을 열고 위에서부터 실행합니다. 학습 결과는 Drive의 `td3_repro/runs/`에, 그림은 `td3_repro/figures/`에 저장됩니다.
3. 실행 순서는 1장 → 2장 → 3장입니다. 2장과 3장은 1장의 결과 일부를 다시 사용합니다.

결과 폴더 이름은 설정에서 결정되므로, 같은 설정을 다시 실행하면 이미 끝난 실행은 건너뛰고 중단된 실행은 체크포인트에서 이어 갑니다.

`td3.py`는 단독으로도 실행할 수 있습니다.

```bash
pip install -r requirements.txt
python td3.py --env Hopper-v5 --seed 0                                     # TD3
python td3.py --env Hopper-v5 --seed 0 --cdq 0 --tps 0 --delay 1          # AHE (논문의 Our DDPG)
python td3.py --env Hopper-v5 --seed 0 --ddpg_orig 1 --cdq 0 --tps 0 --delay 1   # DDPG (부록 C Table 3)
python td3.py --help
```

## 학습된 모델

모든 실행(132개)의 최종 정책이 [`models/`](models/) 폴더에 들어 있습니다 (약 77MB). 저장소를 clone하거나 ZIP으로 내려받으면 함께 받아집니다.

`models/<설정 이름>/seed<N>/` 아래에 다음 파일이 있습니다.

| 파일 | 내용 |
|---|---|
| `actor_final.pt` | 학습이 끝난 actor(정책)의 가중치 |
| `config.json` | 그 실행의 전체 인자 (환경, 알고리즘, 하이퍼파라미터) |
| `policy_with_obs_norm.pt` | DDPG만: actor와 관측 정규화 통계 (DDPG는 이 파일로 평가) |

불러와서 평가하기:

```bash
python evaluate.py models/Hopper-v5_cdq1_tps1_d2/seed0              # TD3, 10 에피소드 평균 수익
python evaluate.py models/Hopper-v5_ddpgorig_cdq0/seed0             # DDPG
python evaluate.py models/Hopper-v5_cdq1_tps1_d2/seed0 --render     # 로컬에서 화면으로 보기
```

코드에서 직접 쓰려면 `evaluate.load_policy(실행 폴더)`가 관측을 받아 행동을 돌려주는 함수를 줍니다.

**폴더 이름 규칙**: 폴더 이름은 설정에서 자동으로 정해집니다 (`td3.py`의 `run_name`). 주요 설정은 다음과 같습니다.

| 폴더 이름 | 설정 |
|---|---|
| `Hopper-v5_cdq1_tps1_d2` | TD3 |
| `Hopper-v5_cdq0_tps0_d1` | AHE (Our DDPG) |
| `Hopper-v5_ddpgorig_cdq0` / `_cdq1` | DDPG / DDPG + CDQ |
| `Hopper-v5_cdq0_tps1_d2`, `_cdq1_tps0_d2`, `_cdq1_tps1_d1` | TD3 − CDQ, TD3 − TPS, TD3 − DP |
| `Hopper-v5_cdq0_tps0_d2`, `_cdq0_tps1_d1`, `_cdq1_tps0_d1` | AHE + DP, AHE + TPS, AHE + CDQ |
| `Hopper-v5_dqac_tps1_d2` / `Hopper-v5_cdq0_tps1_d2_tacur` | DQ-AC / DDQN-AC |
| `..._tau<τ>`, `..._fixed` | Fig 3 실험 (target 갱신 속도 τ, 정책 고정) |
| `Hopper-v5_cdq1_tps1_d4`, `_d8` / `Hopper-v5_cdq1_tps1_d2_pn<σ>` | 2장 policy delay d / TPS 노이즈 σ |
| `Hopper-v5_sac_a0.2` / `_sac_aauto` | SAC (α 고정 / 자동) |
| `..._rn<σᵣ>` | 2장 보상 노이즈 |
| `..._trunc`, `..._aqmin`, `..._aqmean`, `..._qtrace` | 3장 시간 제한 처리, actor 목적함수 |

정책 고정(`_fixed`) 실행의 actor는 1장에서 학습한 TD3 정책을 그대로 쓴 것이므로, 학습된 모델로는 TD3 폴더의 것을 쓰면 됩니다.

## 논문과 다른 점

| 항목 | 논문 | 본 프로젝트 |
|---|---|---|
| 환경 | Hopper-v1 외 6개 (mujoco-py) | Hopper-v5 (Gymnasium MuJoCo), 3장 일부는 Pendulum-v1 |
| 학습 길이 | 1M step | 300k step |
| seed | 10 | TD3, AHE, DDPG 5개, 나머지 3개 |
| 편향 측정 | 버퍼 상태 10,000개, 실제 값은 1,000 에피소드 | 평가 에피소드 시작 상태 10개 |

환경 버전이 달라 수치의 절댓값보다 순위와 방향을 비교했습니다. 논문에 명시되지 않아 가정한 조건은 1장 노트북 첫 셀에 정리했습니다.

용어: AHE는 논문 Table 2의 표기로, 논문이 다시 튜닝한 "Our DDPG"(TD3와 같은 구조, 하이퍼파라미터, 탐색에 세 구성요소 CDQ, TPS, DP만 없음)입니다. DDPG는 부록 C Table 3의 설정(OpenAI baselines)을 따릅니다.

## 주요 결과 (Hopper-v5, 300k step)

**1장 재현**

| 논문 주장 | 본 실험 결과 | 판정 |
|---|---|---|
| Fig 1: DDPG는 과대추정, CDQ가 줄임 | DDPG 편향 +122, DDPG + CDQ +26 (0과 구분 안 됨) | 재현 |
| Fig 2: DDQN-AC는 과대추정, DQ-AC도 완전히 없애지 못함 | DDQN-AC +199 (과대추정), DQ-AC +45 (0과 구분 안 됨) | 부분 재현 |
| Fig 3: 정책 고정 시 수렴, 학습 시 빠른 τ에서 발산 | 고정 시 수렴 (τ = 1만 약간 낮음), 학습 시 발산하지만 τ의 순서는 seed마다 다름 | 부분 재현 |
| Table 1, 2: TD3 > DDPG, Our DDPG | 최종 성능 2,621 vs 761, 1,605 (p < 0.001, p = 0.008) | 재현 |
| Table 1, 2 (Hopper): DDPG > Our DDPG | AHE > DDPG (1,605 vs 761, p = 0.002) | 재현 안 됨 |
| Table 2: 하나만 빼도 하락 | 모두 하락 경향, 최악은 TPS 제거 (유의하지 않음) | 부분 재현 |
| Table 2: 하나만 더해서는 부족 | AHE + 하나: 1,576 ~ 1,913 (TD3 2,621) | 재현 |

**2장 검증**

- 평가 지표: TD3 > AHE는 모든 지표에서 유지되지만, 격차는 지표에 따라 14.8% ~ 74.7%로 달라짐
- 그래프 표현: 논문 방식(±½ 표준편차 + smoothing)은 알고리즘이 깔끔히 분리돼 보이지만, 95% 신뢰구간으로는 대부분 구간에서 겹침
- 하이퍼파라미터: d = 8에서만 유의하게 하락 (p = 0.047), σ = 0은 경계 (p = 0.056)
- 최신 SAC: TD3 평균이 높지만 SAC의 seed 편차가 커 유의하지 않음
- 보상 노이즈: CDQ의 이득은 커지는 경향이지만 과대추정 크기는 그대로 (유의하지 않음)

**3장 추가 실험**

- 시간 제한을 종료로 처리: 성능 차이 없음, 가치가 전체적으로 약 5% 낮아지는 경향 (신뢰구간 겹침)
- actor 목적함수 (Q1, min(Q1, Q2), 평균): 차이가 재실행 편차보다 작아 우열을 가릴 수 없음

모든 수치는 마지막 10회 평가의 평균, ±는 seed 간 95% 신뢰구간(t 분포), p는 Welch t-검정입니다. 장별 수치는 `figures/`의 CSV에 있습니다.

## 참고

- 같은 설정과 seed라도 실행 장치(GPU, CPU)에 따라 결과가 크게 달라질 수 있습니다 (예: TD3 최종 2,854 vs 1,670).
- 저자 공식 구현: https://github.com/sfujim/TD3
