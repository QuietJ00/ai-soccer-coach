# 결정 기록

공유 계약(spaces.py, transition.py, MDP_SPEC.md, pyproject.toml)을 바꿀 때 한 줄씩 추가한다.

| 날짜 | 에이전트 | 결정 | PR |
|---|---|---|---|
| 2026-11-24 | claude | 초기 State/Action/Reward 계약 정의 (5분 step, score_diff ±2, subs 0..5) | 초기 커밋 |
| 2026-11-25 | claude | CI가 `.[data,viz,dev]`를 설치해 데이터(pandas)·시각화(matplotlib) 테스트도 CI에서 실제로 돌게 함 (CI 설정만 변경, 의존성 목록은 그대로) | #29 |
| 2026-11-25 | claude | 사용자 결정: `orchestrate.py --auto`에서만 리뷰 APPROVE + CI 통과 PR 자동 머지, 할 일이 없으면 플래너가 다음 이슈 생성 | 이 PR |
