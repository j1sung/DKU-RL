# Cliff Walking 강화학습 프로젝트

Gymnasium의 `CliffWalking-v1`에서 Q-learning과 DQN의 학습 성능을 비교했다. 
Q-learning의 추락 보상을 -100에서 -10으로 바꿔 학습 결과와 이동 경로의 변화도 확인했다. 모든 조건은 원래 환경의 보상으로 평가했다.

## 실행 환경

- 학교 CPU 클라우드, VS Code
- Python 3.12.3
- Gymnasium 1.3.0
- NumPy 2.5.3
- PyTorch 2.15.0+cpu
- Matplotlib — 결과 시각화

## 설치 및 실행

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

python train.py --smoke
python run_experiments.py
python analyze.py --results results/reproduced --output analysis/reproduced
```

`train.py --smoke`는 환경 동작을 확인한다. `run_experiments.py`는 네 조건을 시드 다섯 개씩 총 20회 실행한다. ZIP에 포함된 기존 결과는 `python analyze.py`로 다시 집계할 수 있다.

## 실험 설정

| 조건 | 학습 중 추락 보상 | ε 감소 기간 |
| --- | ---: | ---: |
| Q-learning 기본 | -100 | 30,000스텝 |
| Q-learning 보상 변경 | -10 | 30,000스텝 |
| DQN 기본 | -100 | 30,000스텝 |
| DQN 탐험 대조 | -100 | 10,000스텝 |

- 공통 — 실행당 60,000스텝, 시드 42~46, 에피소드당 최대 200스텝
- 학습 — 할인율 0.99, ε은 1.0에서 0.05까지 선형 감소
- 평가 — 1,000스텝마다 탐험 없이 10회 실행
- Q-learning — 학습률 0.1
- DQN — 은닉층 32·32, Adam 학습률 0.001, 배치 크기 32, 경험 버퍼 10,000개. 경험 256개부터 4스텝마다 학습하고 타깃 신경망은 200스텝마다 갱신한다.

## 결과 파일

- `results/final/` — 학교 클라우드에서 기록한 시드별 평가·학습 로그
- `analysis/per_seed_summary.csv` — 시드별 결과 요약
- `analysis/learning.png`, `analysis/falls.png` — 학습 곡선과 누적 추락 그래프

[Gymnasium Cliff Walking 공식 문서](https://gymnasium.farama.org/environments/toy_text/cliff_walking/)
