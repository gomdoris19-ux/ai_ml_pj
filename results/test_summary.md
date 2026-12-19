# 테스트·데모 결과 (내 영상, 학습에 쓰지 않음)

모델은 trainval 전체로 다시 학습한 `_final` 체크포인트. 창 단위는 검증과 같은 라벨 규칙.

| 모델 | 창 acc | 창 macro-F1 | 프레임 acc | 프레임 macro-F1 | 펀치 단위 acc | 데모 프레임 acc | 데모 펀치 acc |
|---|---|---|---|---|---|---|---|
| E12 | 0.760 | 0.546 | 0.759 | 0.523 | 0.469 | 0.631 | 0.273 |
| E0 | 0.267 | 0.207 | 0.276 | 0.203 | 0.297 | 0.223 | 0.182 |

## 클래스별 recall (창 단위)

- E12: guard 1.00, jab 0.31, cross 0.00, hook 0.69, uppercut 0.47
- E0: jab 0.02, cross 0.05, hook 0.44, uppercut 0.40

## 조건별 정확도 (창 단위)

- E12 view: front 0.76 / stance: orthodox 0.76
- E0 view: front 0.27 / stance: orthodox 0.27
