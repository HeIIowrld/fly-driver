# Z4 경로 추종 진단을 FlyBrain에서 실행하기

FlyBrain이 선택한 열린 경로와 이후 차체 궤적을 같은 고정 전방·좌측 좌표계에서 비교한다. YCC 전달본의 선분 투영과 거리별 목표 속도 검증 방식을 NumPy로 구현했다. 설계 출처는 ycc-z4-controller-20261127 전달본의 `corner_feedback.OpenPath.project`와 `racing_plan.RacingPlan`이며 전달 manifest의 원본 커밋은 `84a3c0faaf35023795177f64916325fcc9d0e8df`다. 실행에는 FlyBrain과 NumPy만 필요하다.

저장소를 설치한 환경에서 다음 명령으로 Magione 분기의 틱별 결과를 JSON으로 출력한다.

```shell
python -m flybrain_drive.path_tracking_audit runs/magione-path-tracking-audit-20261128-01/recalled.npz
python -m flybrain_drive.path_tracking_audit runs/magione-path-tracking-audit-20261128-01/proposed.npz
```

입력 NPZ의 `points`는 선택 당시 고정 좌표계의 경로점 (전방 m, 좌측 m), `arc_m`은 누적 거리, `speed_mps`는 각 점의 계획 속도다. `trace_xy`와 `yaw_rad`는 같은 좌표계에서 얻은 시계열이며 좌회전이 양수다. 각 표본에서 가장 가까운 선분을 선택한다. 거리가 같으면 먼저 나온 선분을 사용한다. 출력 횡오차는 경로 왼쪽이 양수, 방향 오차는 경로 접선각에서 차체 방향각을 뺀 값이다. 투영점이 양 끝에 고정되고 차가 접선 방향으로 범위를 벗어나면 목표 속도는 null이다. 진행거리는 시작점부터 센다. 이 계산은 오프라인 채점에 사용한다.

## Magione 348,800틱 분기 검산

각 팔에서 분기 시점과 이후 6초의 차체 감각 2,001행으로 재구성한 궤적을 해당 팔의 경로에 투영했다. 속도 프로파일은 당시 분기 실행부와 같이 기억선의 계획 속도를 거리로 보간했다. 바퀴 통과 시각은 기존 공통 20m 단면 채점에서 가져왔다.

| 적용 경로 | 평균 절대 횡오차 | 최대 절대 횡오차 | 네 바퀴의 출구 통과 |
|---|---:|---:|---|
| 기억선 | 0.167 m | 0.266 m | 3.793초 |
| 변경 후보 112 | 0.003 m | 0.021 m | 앞바퀴만 통과 |

변경 후보에서는 차량 중심이 지정 경로에 더 가까이 머물렀지만 뒷바퀴가 출구에 도달하기 전에 차가 멈췄다. 따라서 경로 추종 오차와 구간 통과 결과를 함께 판독한다. 두 NPZ는 원본에서 추출한 재채점용 입력이다. 전체 물리 재실행이나 첫 랩 완주는 이번 검증 범위 밖이다. [결과와 원본 SHA-256](../runs/magione-path-tracking-audit-20261128-01/results.json) · [추출 코드](../runs/magione-path-tracking-audit-20261128-01/collect.py)
