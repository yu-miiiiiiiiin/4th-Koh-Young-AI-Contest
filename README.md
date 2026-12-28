# 4th-Koh-Young-AI-Contest
| PCB AOI 검사 최적화

ICCAS 2026 KohYoung AI Contest의 **Resource-Aware AOI Computation Time Optimization** 과제를 푸는 두 구현을 담았습니다. PCB 위 부품을 검사할 촬영 시야(FOV)를 배치하고, 촬영 순서와 검사 코어 수를 고려해 전체 검사 시간을 줄이는 문제입니다. [대회 페이지](https://iccas2026-kohyoung.github.io/contest/) · [문제 규칙](yumin_main/ICCAS_2026_CONTEST_RULES.html) · [입력 데이터 형식](yumin_main/ICCAS_2026_CONTEST_DATA_DESCRIPTION.html)

두 구현은 PCB 크기, 부품 좌표·종류·검사 시간, 높이 구간, 장비 설정을 CSV로 읽습니다. 각 솔버는 FOV 중심 좌표와 해당 FOV에서 검사할 부품 인덱스를 촬영 순서대로 `output_fov.csv`에 저장합니다. 채점기는 부품 커버와 검사 순서를 검증하고, 스테이지 이동·촬영·재구성·병렬 검사를 반영해 사이클 시간(CT)을 계산합니다.

## Yumin 알고리즘

[`yumin_main/`](yumin_main/)에는 격자 기반 FOV 배치에서 시작해 커버, 촬영 순서, 부품 배정, 탐색 예산을 단계적으로 개선한 일곱 버전이 있습니다. [개발 문서](yumin_main/README.md) · [알고리즘 시각화 HTML](yumin_main/algorithm-visualization.html)

| 버전 | 구현 내용 |
| --- | --- |
| [1 · yumin_solver](yumin_main/yumin_solver/README.md) | 격자 원점을 바꿔가며 FOV를 배치하고, Side·Barcode 촬영에 함께 들어오는 부품을 묶습니다. |
| [2 · yumin_solver_2](yumin_main/yumin_solver_2/README.md) | 부품별로 가능한 FOV 중심 범위를 사각형으로 표현하고, 여러 사각형을 한 점으로 덮는 Minimum Piercing 방식으로 촬영 위치를 고릅니다. |
| [3 · yumin_solver_3](yumin_main/yumin_solver_3/README.md) | POMO 방식의 다중 시작점 탐색과 회전·반전 후보를 사용해 촬영 순서를 개선합니다. FOV 안에서는 검사 시간이 긴 작업을 우선 배치합니다. |
| [4 · yumin_solver_4](yumin_main/yumin_solver_4/README.md) | 부품을 더 일찍 방문하는 호환 FOV에 재배정하고, 빈 FOV 제거와 중심 좌표 조정 후 촬영 순서를 다시 탐색합니다. |
| [5 · yumin_solver_5](yumin_main/yumin_solver_5/README.md) | PCB의 부품 수, 밀도, 검사 시간 등으로 탐색 예산을 선택합니다. 선택 기능으로 Exact Set Cover와 대규모 이웃 탐색(LNS)을 지원합니다. |
| [6 · yumin_solver_6](yumin_main/yumin_solver_6/README.md) | 4번의 초기 계획에서 짧은 구간의 검사 순서를 개선하고 Laguerre 기저 이차계획법(QP)으로 FOV 좌표를 보정합니다. |
| [7 · yumin_solver_7](yumin_main/yumin_solver_7/README.md) | 회귀 트리 모델로 부품 이동·교환·FOV 병합 후보의 우선순위를 매기고, 채점 시뮬레이터로 실제 개선 여부를 판단합니다. |

### 실행 및 점수 비교

```bash
cd yumin_main
python -m pip install -r requirements.txt
python 2_run.py --solver greedy
python 2_run.py --solver yumin_solver_5
python 4_score.py greedy yumin_solver_5
python 3_view.py --solver yumin_solver_5 --dataset S00_sparse_fast_001 --open
```

로컬 벤치마크는 공개 생성기의 8개 시나리오에서 구성한 **96회로 세트 8개**, 총 **768회로**에서 Greedy와 Yumin 1~5번을 비교했습니다. `4_score.py`의 기본 총점은 **CT 합 + 솔버 실행 시간 합 + 10 × 최적 코어 수 합**이며, 낮을수록 좋습니다. 5번은 Greedy 대비 세트 총점을 **52.98~57.33%** 낮췄고 검증 세트에서 최저 **12,695.36점**을 기록했습니다. [세트별 강건성 평가](yumin_main/robustness_results/README.md) · [회로별 결과 CSV](yumin_main/robustness_results/board_comparison.csv) · [규칙 재검증 CSV](yumin_main/robustness_results/validity_audit.csv)

## 4D-REPUBLIC 알고리즘

[`4D-REPUBLIC-main/4D-REPUBLIC/`](4D-REPUBLIC-main/4D-REPUBLIC/)은 FOV 배치를 집합 덮기 문제로 풀고, 완성된 촬영 계획을 검사 파이프라인 시뮬레이션으로 개선합니다. [솔버 진입점](4D-REPUBLIC-main/4D-REPUBLIC/solver.py) · [후처리와 순서 최적화](4D-REPUBLIC-main/4D-REPUBLIC/solvercore.py)

1. **초기 FOV 구성** · 큰 부품은 여러 FOV로 나눠 덮고, Fiducial에는 전용 FOV를 배정합니다. Side 부품부터 덮으면서 함께 촬영할 수 있는 Top 부품을 포함하고, 남은 Top 부품에 FOV를 추가합니다.
2. **커버 탐색과 정리** · 후보 FOV가 덮을 수 있는 부품 집합을 만들고, 덮이지 않은 부품에 가중치를 부여하며 조합을 탐색합니다. 이후 LNS로 일부 배치를 재구성하고, FOV 병합과 부품 재배정을 통해 중복 촬영을 줄입니다.
3. **촬영 순서와 좌표 보정** · 부품 종류와 높이 구간을 고려해 방문 순서 후보를 만든 뒤 `CT + 10 × 코어 수`로 비교합니다. 국소 탐색으로 촬영 순서를 바꾸고, 부품을 계속 덮을 수 있는 범위에서 FOV 중심을 조정합니다.

### 실행 및 결과 확인

```bash
cd 4D-REPUBLIC-main
python -m pip install -r requirements.txt
python 2_run.py --solver 4D-REPUBLIC
python 3_view.py --solver 4D-REPUBLIC --dataset S00_sparse_fast_001 --open
```

## 실행 결과 파일

- `simulation_data/<회로>/<솔버>/output_fov.csv`에 촬영 계획을 저장합니다.
- `summary_<솔버>.csv`에 회로별 FOV 수, 코어 수, 규칙 통과 여부, CT, 솔버 실행 시간을 기록합니다.
- `3_view.py`로 생성하는 `result.html`에서 PCB 배치와 검사 타임라인을 확인할 수 있습니다.
- 고영 참조 솔버 `--solver ky`는 저장소에 포함된 Windows x64용 CPython 3.12 바이너리를 사용합니다.
