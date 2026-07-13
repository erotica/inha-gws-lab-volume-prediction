# 🏥 임상검사실 검사량 예측 시스템

**Clinical Lab Test Volume Prediction with Prophet + XGBoost Ensemble**

> 인하대병원 임상정보시스템 기반 검사량 예측 및 인력 배치 최적화 시스템

## 📋 개요

대학병원 임상검사실의 **시간대별/일별/주별 검사량을 예측**하여 검사실 근무자를 유동적으로 배치합니다.

### 예측 근거
- 🗓️ **환자 예약정보** — 시간대별 예약 건수 → 예상 검체 수
- 📋 **환자 과거 EMR 정보** — 재진/신규 비율, 연령대별 검사 패턴
- 🩺 **의사 검사 패턴** — 진료과/의사별 선호 검사, 시간대 분포

## 🛠 기술 스택

| 계층 | 기술 |
|:-----|:------|
| **ML** | Prophet, XGBoost, scikit-learn, Optuna |
| **Backend** | FastAPI + SQLAlchemy + PostgreSQL |
| **Frontend** | React + TypeScript + Recharts/D3.js |
| **Infra** | Docker + Docker Compose + APScheduler |

## 📂 프로젝트 구조

```
src/
├── data/          # EMR/LIS/예약 연동
├── features/      # 피처 엔지니어링
├── models/        # Prophet + XGBoost + 앙상블
└── api/           # FastAPI 서버
frontend/          # React 대시보드
tests/             # 테스트
```

## 📊 구현 계획 (10 Page 상세)

상세 계획은 `docs/plan-detailed.md` 참조

| Phase | 기간 | 내용 |
|:------|:----:|:------|
| Phase 1 | 2주 | DB 스키마, EMR 연동, 피처 엔지니어링 |
| Phase 2 | 2주 | Prophet + XGBoost + 앙상블 모델 |
| Phase 3 | 2주 | FastAPI + React 대시보드 |
| Phase 4 | 1주 | 스케줄러, Docker 배포, 테스트 |

## 🔍 유사 연구

해외 7개 연구 논문 분석 완료 (`docs/research-papers.md`)
- 🇨🇦 Mohammed & Naugler (2017) — 검사량 시계열 예측 오픈소스
- 🇺🇸 Zhang et al. (2026) — BERT 기반 응급실 검사 예측
- 외 5건

## 📄 License

MIT
