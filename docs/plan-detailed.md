# 임상검사실 검사량 예측 시스템 — 상세 구현 계획

> **프로젝트:** 인하대병원 임상정보시스템 검사량 예측 및 인력 배치 최적화
> **버전:** v1.0
> **작성일:** 2026-07-13

---

## 📖 Page 1/10: 프로젝트 개요 및 아키텍처

### 1.1 프로젝트 목표

대학병원 임상검사실(진단검사의학과)의 **시간대별/일별/주별 검사량을 예측**하여 검사실 근무자를 유동적으로 배치할 수 있는 시스템을 개발한다.

### 1.2 예측 근거 (3대 축)

| 축 | 데이터 출처 | 활용 방법 |
|:---|:-----------|:----------|
| 🗓️ **환자 예약정보** | EMR 예약 시스템 | 시간대별 예약 건수 → 예상 검체 수 |
| 📋 **환자 과거 EMR 정보** | 환자 차트 DB | 재진/신규 비율, 연령대별 검사 패턴 |
| 🩺 **의사 검사 패턴** | LIS/OCS 오더 내역 | 진료과/의사별 선호 검사, 시간대별 분포 |

### 1.3 전체 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Layer                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │  EMR DB  │  │ 예약 DB  │  │ LIS DB   │  │ 의사패턴 │   │
│  │(환자정보)│  │(예약정보)│  │(검사결과)│  │(오더내역)│   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
│       └──────────────┴─────────────┴──────────────┘         │
│                             ▼                               │
│  ┌────────────────────────────────────────────────────┐     │
│  │              Feature Engineering                    │     │
│  │  시간특성 │ 환자특성 │ 예약특성 │ 의사특성 │ 계절  │     │
│  └────────────────────┬───────────────────────────────┘     │
├────────────────────────┼────────────────────────────────────┤
│                    ML Layer                                 │
│  ┌────────────────────────────────────────────────────┐     │
│  │  ┌──────────┐     ┌──────────┐    ┌──────────┐    │     │
│  │  │ Prophet  │     │ XGBoost  │    │ Ensemble │    │     │
│  │  │ 시계열   │  +  │ 회귀     │ =  │ 앙상블   │    │     │
│  │  └──────────┘     └──────────┘    └──────────┘    │     │
│  └────────────────────┬───────────────────────────────┘     │
├────────────────────────┼────────────────────────────────────┤
│                   API & Dashboard Layer                      │
│  ┌────────────────────────────────────────────────────┐     │
│  │  FastAPI Server  ←→  React Dashboard               │     │
│  │  - 예측 API          - Line Chart                  │     │
│  │  - 인력배치 API       - Heatmap                    │     │
│  │  - 통계 API          - 인력배치 테이블              │     │
│  └────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

### 1.4 기술 스택

| 계층 | 기술 | 버전/비고 |
|:-----|:------|:----------|
| **Language** | Python 3.11+ | |
| **DB** | PostgreSQL | 시계열 최적화 |
| **ML** | Prophet, XGBoost, scikit-learn, Optuna | |
| **Backend** | FastAPI + SQLAlchemy + Alembic | |
| **Frontend** | React + TypeScript + Recharts/D3.js | |
| **Infra** | Docker + Docker Compose | |
| **Scheduler** | APScheduler | 예측 자동 갱신 |

### 1.5 디렉토리 구조

```
project-root/
├── src/
│   ├── __init__.py
│   ├── schema.py                    # DB 스키마 정의
│   ├── db_config.py                 # DB 연결 설정
│   ├── scheduler.py                 # 자동화 스케줄러
│   ├── data/
│   │   ├── emr_connector.py         # EMR 연동
│   │   ├── lis_connector.py         # LIS 연동
│   │   └── appointment_collector.py # 예약정보 수집
│   ├── features/
│   │   ├── builder.py               # 피처 통합 빌더
│   │   ├── time_features.py         # 시간 특성
│   │   └── clinical_features.py     # 임상 특성
│   └── models/
│       ├── base.py                  # 추상 모델 인터페이스
│       ├── prophet_model.py         # Prophet 예측
│       ├── xgb_model.py             # XGBoost 예측
│       ├── ensemble.py              # 앙상블
│       ├── evaluator.py             # 평가 지표
│       └── train_pipeline.py        # 학습 파이프라인
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Dashboard.tsx        # 메인 대시보드
│   │   │   ├── PredictionView.tsx   # 예측 상세
│   │   │   └── StaffingView.tsx     # 인력 배치
│   │   ├── components/
│   │   │   ├── TestVolumeChart.tsx  # 검사량 차트
│   │   │   ├── HourlyHeatmap.tsx    # 시간대 Heatmap
│   │   │   └── StaffingTable.tsx    # 인력표
│   │   └── utils/
│   │       └── api.ts              # API 클라이언트
│   └── package.json
├── tests/
│   ├── test_features.py
│   ├── test_models.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 📖 Page 2/10: 데이터 스키마 및 DB 설계

### 2.1 목적

검사량 예측에 필요한 모든 데이터를 저장할 **DB 테이블 구조**를 설계하고, 병원 EMR/LIS/예약 시스템과의 연동 인터페이스를 정의한다.

### 2.2 DB 테이블 설계

#### Table 1: `patient_info` — 환자 기본 정보

| 컬럼명 | 타입 | 설명 | 예시 |
|:-------|:-----|:-----|:-----|
| patient_id | VARCHAR(20) PK | 환자등록번호 | 12345678 |
| age_group | VARCHAR(10) | 연령대 (10대/20대/...) | 40대 |
| gender | CHAR(1) | 성별 (M/F) | F |
| dept_code | VARCHAR(10) | 진료과 코드 | IM |
| inout_type | VARCHAR(4) | 입원/외래 구분 | OP |
| created_at | TIMESTAMP | 정보 생성일 | 2026-01-01 |

#### Table 2: `appointments` — 예약 정보

| 컬럼명 | 타입 | 설명 | 예시 |
|:-------|:-----|:-----|:-----|
| apt_id | BIGINT PK | 예약ID | 100001 |
| patient_id | VARCHAR(20) FK | 환자ID | 12345678 |
| doctor_id | VARCHAR(20) | 의사ID | DOC001 |
| dept_code | VARCHAR(10) | 진료과 | IM |
| apt_date | DATE | 예약일 | 2026-07-13 |
| apt_time | TIME | 예약시간 | 09:30 |
| apt_type | VARCHAR(20) | 신규/재진/정기 | 재진 |
| status | VARCHAR(10) | 방문/취소/NoShow | 방문 |
| created_at | TIMESTAMP | 등록일 | |

#### Table 3: `test_orders` — 검사 오더

| 컬럼명 | 타입 | 설명 | 예시 |
|:-------|:-----|:-----|:-----|
| order_id | BIGINT PK | 오더ID | 500001 |
| patient_id | VARCHAR(20) FK | 환자ID | 12345678 |
| doctor_id | VARCHAR(20) | 처방의사 | DOC001 |
| test_code | VARCHAR(20) | 검사코드 | CBC |
| test_group | VARCHAR(50) | 검사분류 | 혈액학 |
| urgency | VARCHAR(10) | 긴급도 (Routine/STAT) | Routine |
| ordered_at | TIMESTAMP | 오더일시 | 2026-07-13 09:15 |
| collected_at | TIMESTAMP | 채혈시간 | 2026-07-13 09:30 |
| completed_at | TIMESTAMP | 결과완료시간 | 2026-07-13 10:45 |
| dept_code | VARCHAR(10) | 진료과 | IM |

#### Table 4: `predictions` — 예측 결과

| 컬럼명 | 타입 | 설명 |
|:-------|:-----|:-----|
| pred_id | BIGINT PK | 예측ID |
| pred_date | DATE | 예측 기준일 |
| pred_hour | INT | 예측 시간대 (0~23) |
| test_group | VARCHAR(50) | 검사분류 |
| pred_value | FLOAT | 예측 검사량 |
| pred_lower | FLOAT | 하한 (CI 80%) |
| pred_upper | FLOAT | 상한 (CI 80%) |
| model_used | VARCHAR(20) | 사용 모델 (prophet/xgb/ensemble) |
| actual_value | FLOAT NULL | 실제값 (사후 업데이트) |
| created_at | TIMESTAMP | 생성일시 |

#### Table 5: `staff_schedule` — 인력 배치

| 컬럼명 | 타입 | 설명 |
|:-------|:-----|:-----|
| schedule_id | BIGINT PK | 스케줄ID |
| work_date | DATE | 근무일 |
| shift | VARCHAR(10) | Day/Evening/Night |
| staff_count | INT | 배치 인원 |
| recommended_count | INT | 추천 인원 |
| actual_volume | INT | 실제 검사량 |
| created_at | TIMESTAMP | 생성일시 |

### 2.3 DB 연결 설정

```python
# src/db_config.py
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://user:password@localhost:5432/lab_predict"
)

engine = create_engine(DATABASE_URL, pool_size=10, max_overflow=20)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
```

### 2.4 EMR 연동 인터페이스

```python
# src/data/emr_connector.py
from abc import ABC, abstractmethod
import pandas as pd

class EMRConnector(ABC):
    """병원 EMR 시스템 추상화 인터페이스"""
    
    @abstractmethod
    def get_appointments(self, start_date: str, end_date: str) -> pd.DataFrame:
        """지정 기간 예약 정보 조회"""
    
    @abstractmethod
    def get_test_orders(self, start_date: str, end_date: str) -> pd.DataFrame:
        """지정 기간 검사 오더 조회"""
    
    @abstractmethod
    def get_doctor_patterns(self, doctor_id: str = None) -> pd.DataFrame:
        """의사별 검사 패턴 통계"""

class OracleEMRConnector(EMRConnector):
    """Oracle DB 기반 EMR 연동"""
    def __init__(self, connection_string: str):
        self.conn_str = connection_string
    
    def get_appointments(self, start_date, end_date):
        query = """
        SELECT a.pt_no, a.doc_cd, a.dept_cd, a.apt_date, a.apt_time,
               a.apt_type, a.status
        FROM appointments a
        WHERE a.apt_date BETWEEN :start AND :end
        """
        return pd.read_sql(query, self.conn_str, params={
            'start': start_date, 'end': end_date
        })
```

---

## 📖 Page 3/10: 데이터 수집 및 파이프라인

### 3.1 목적

EMR/LIS/예약 시스템에서 원시 데이터를 수집하고, 예측 모델에 적합한 형태로 **정제 및 변환**한다.

### 3.2 데이터 수집 방식

| 방식 | 주기 | 대상 데이터 | 설명 |
|:-----|:----:|:-----------|:------|
| **배치 수집** | 매일 00:00 | 전일 검사량, 예약 현황, 의사패턴 | 야간 정기 수집 |
| **증분 수집** | 5분 간격 | 당일 검사 오더, 완료 현황 | 실시간 업데이트 |
| **초기 적재** | 1회 | 과거 2년 전체 데이터 | 최초 모델 학습용 |

### 3.3 데이터 수집 스크립트

```python
# src/data/lis_connector.py
import pandas as pd
from datetime import datetime, timedelta

class LISConnector:
    """LIS(Laboratory Information System) 연동"""
    
    def __init__(self, db_session):
        self.session = db_session
    
    def get_daily_volume(self, date: str) -> pd.DataFrame:
        """일별 검사량 집계"""
        query = """
        SELECT 
            DATE(completed_at) as work_date,
            EXTRACT(HOUR FROM completed_at) as hour,
            test_group,
            COUNT(*) as test_count
        FROM test_orders
        WHERE DATE(completed_at) = :date
        GROUP BY work_date, hour, test_group
        ORDER BY hour, test_group
        """
        return pd.read_sql(query, self.session.bind, params={'date': date})
    
    def get_hourly_stats(self, start_date: str, end_date: str) -> pd.DataFrame:
        """시간대별 검사량 통계 (여러 날짜)"""
        query = """
        SELECT 
            EXTRACT(DOW FROM completed_at) as day_of_week,
            EXTRACT(HOUR FROM completed_at) as hour,
            COUNT(*) as avg_count
        FROM test_orders
        WHERE DATE(completed_at) BETWEEN :start AND :end
        GROUP BY day_of_week, hour
        ORDER BY day_of_week, hour
        """
        return pd.read_sql(query, self.session.bind, 
                          params={'start': start_date, 'end': end_date})
```

### 3.4 데이터 정제 규칙

1. **이상치 처리**: 검사량이 평균 ± 3σ 벗어난 날은 플래그 → 수동 검토
2. **결측치 처리**: 시간대별 결측 → 직전 3일 동시간대 평균으로 대체
3. **공휴일 처리**: 한국 공휴일 캘린더 매핑 (working_day = Y/N 플래그)
4. **검사 코드 표준화**: 병원 내부 코드 → 표준 분류 (CBC, LFT, BUN/Cr, ...)
5. **STAT vs Routine 분리**: 긴급 검사와 일반 검사 별도 집계

```python
# data cleaning 예시
def clean_test_data(df: pd.DataFrame) -> pd.DataFrame:
    """검사 데이터 정제"""
    # 1. 이상치 제거 (3-sigma)
    for group in df['test_group'].unique():
        mask = df['test_group'] == group
        mean = df.loc[mask, 'test_count'].mean()
        std = df.loc[mask, 'test_count'].std()
        df.loc[mask & (df['test_count'] > mean + 3*std), 'test_count'] = mean
    
    # 2. 결측치 채우기 (앞뒤 평균)
    df['test_count'] = df['test_count'].fillna(
        df.groupby(['day_of_week', 'hour'])['test_count']
        .transform('mean')
    )
    
    # 3. 공휴일 플래그
    holidays = get_korean_holidays()  # 한국 공휴일 목록
    df['is_holiday'] = df['date'].isin(holidays).astype(int)
    
    return df
```

### 3.5 데이터 검증

```python
# 수집 후 검증 로직
def validate_collection():
    checks = {
        "today_vs_yesterday": check_trend_continuity(),
        "null_ratio": check_null_percentage(max_allowed=0.05),
        "range_check": check_value_range(min=0, max=10000),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        send_alert(f"Data validation failed: {failed}")
```

---

## 📖 Page 4/10: 피처 엔지니어링

### 4.1 목적

원시 데이터에서 **예측 성능을 높이는 입력 특성(Feature)**을 생성한다. 시간/환자/예약/의사패턴/계절성의 5개 카테고리로 구성된다.

### 4.2 피처 카테고리별 상세

#### 4.2.1 시간 특성 (Time Features)

| 피처명 | 설명 | 생성 방식 |
|:-------|:-----|:----------|
| hour | 시간 (0~23) | extracted from timestamp |
| day_of_week | 요일 (0=Sun, 6=Sat) | extracted from date |
| is_weekend | 주말 여부 | 1 if day_of_week in (0,6) |
| is_holiday | 공휴일 여부 | 한국 공휴일 매핑 |
| month | 월 (1~12) | extracted |
| quarter | 분기 (1~4) | month → quarter |
| day_of_month | 일 (1~31) | extracted |
| week_of_year | 연중 주차 | isocalendar().week |
| is_month_end | 월말 여부 | day >= 25 |
| is_quarter_end | 분기말 여부 | quarter_end check |
| season | 계절 (봄/여름/가을/겨울) | month mapped to season |

```python
# src/features/time_features.py
import pandas as pd
from datetime import date

def build_time_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
    """시간 관련 피처 생성"""
    dates = pd.to_datetime(df[date_col])
    df['hour'] = dates.dt.hour
    df['day_of_week'] = dates.dt.dayofweek
    df['is_weekend'] = (dates.dt.dayofweek >= 5).astype(int)
    df['month'] = dates.dt.month
    df['quarter'] = dates.dt.quarter
    df['day_of_month'] = dates.dt.day
    df['is_month_end'] = (dates.dt.day >= 25).astype(int)
    
    # 한국 공휴일 처리
    from holidays.kr import KoreanHolidays
    cal = KoreanHolidays()
    df['is_holiday'] = dates.map(lambda d: d in cal).astype(int)
    
    return df
```

#### 4.2.2 환자 특성 (Clinical Features)

| 피처명 | 설명 | 생성 방식 |
|:-------|:-----|:----------|
| outpatient_count | 외래 환자 수 | 당일 예약 + NoShow 제외 |
| inpatient_count | 입원 환자 수 | 재원 환자 수 |
| new_patient_ratio | 신환 비율 | 신규/전체 환자 |
| age_group_dist | 연령대 분포 | 20대/30대/... 비율 |
| avg_tests_per_patient | 환자당 평균 검사 수 | 전체/진료과별 |
| revisit_ratio | 재진 환자 비율 | 재진/전체 |

```python
# src/features/clinical_features.py
def build_clinical_features(
    appointments: pd.DataFrame,
    test_orders: pd.DataFrame,
    date: str
) -> pd.DataFrame:
    """임상 특성 생성"""
    features = {}
    
    # 외래 환자 수
    op = appointments[
        (appointments['apt_date'] == date) & 
        (appointments['inout_type'] == 'OP')
    ]
    features['outpatient_count'] = len(op)
    features['new_patient_ratio'] = (op['apt_type'] == '신규').mean()
    
    # 진료과별 환자 분포
    dept_dist = op.groupby('dept_code').size()
    for dept in ['IM', 'GS', 'PD', 'OB']:  # 주요 진료과
        features[f'dept_{dept}_count'] = dept_dist.get(dept, 0)
    
    # 환자당 평균 검사 수
    test_per_patient = test_orders.groupby('patient_id').size()
    features['avg_tests_per_patient'] = test_per_patient.mean()
    
    return pd.DataFrame([features])
```

#### 4.2.3 의사 검사 패턴 (Doctor Pattern Features)

| 피처명 | 설명 | 생성 방식 |
|:-------|:-----|:----------|
| top_doctors_test_count | 상위 처방의사 검사량 | 과거 30일 기준 상위 10명 |
| avg_tests_per_doctor | 의사당 평균 검사 수 | 전체/진료과별 |
| dept_test_intensity | 진료과별 검사 강도 | 환자 1인당 검사 수 |
| pref_test_groups | 선호 검사 그룹 비율 | CBC/LFT/etc. 분포 |
| hourly_doctor_activity | 시간대별 의사 활동 패턴 | 24h profile |

```python
def build_doctor_pattern_features(
    test_orders: pd.DataFrame,
    lookback_days: int = 30
) -> pd.DataFrame:
    """의사 패턴 특성"""
    
    recent = test_orders[
        test_orders['ordered_at'] >= pd.Timestamp.now() - pd.Timedelta(days=lookback_days)
    ]
    
    # 의사별/시간대별 검사 패턴
    patterns = recent.groupby(['doctor_id', 'hour']).agg(
        test_count=('order_id', 'count'),
        pref_test=('test_code', lambda x: x.mode().iloc[0] if not x.empty else '')
    ).reset_index()
    
    return patterns
```

#### 4.2.4 예약 특성 (Appointment Features)

| 피처명 | 설명 | 생성 방식 |
|:-------|:-----|:----------|
| appointment_count | 시간대별 예약 수 | 1시간 단위 집계 |
| no_show_rate | NoShow 비율 | 과거 30일 평균 |
| dept_appointment_dist | 진료과별 예약 분포 | 각 진료과 예약 비율 |
| appointment_duration | 예약 간격 평균 | 평균 진료 시간 |
| overflow_count | 초과 예약 수 | 정원 대비 초과분 |

---

## 📖 Page 5/10: Prophet 기반 시계열 예측

### 5.1 목적

**Prophet(Facebook)** 모델을 활용하여 검사량의 **시계열 패턴(추세, 주기, 계절성)** 을 학습하고 기본 예측을 생성한다.

### 5.2 Prophet 모델 개요

- **비지도**: 시계열 데이터만으로 학습 가능 (외부 feature 없이도 기본 예측 가능)
- **강점**: 결측치/이상치에 강함, 직관적 Seasonality 분해
- **약점**: 복잡한 상호작용 표현 불가 → XGBoost와 앙상블로 보완

### 5.3 모델 구현

```python
# src/models/prophet_model.py
from prophet import Prophet
import pandas as pd
import numpy as np
from datetime import datetime

class TestVolumeProphet:
    """Prophet 기반 검사량 시계열 예측"""
    
    def __init__(self):
        self.model = Prophet(
            # 계절성 설정
            yearly_seasonality=True,      # 연간 패턴
            weekly_seasonality=True,      # 주간 패턴 (월~일)
            daily_seasonality=True,       # 일간 패턴 (시간대별)
            
            # 계절성 모드
            seasonality_mode='multiplicative',  # 변동폭이 증가하는 패턴에 적합
            
            # 한국 공휴일 반영
            holidays=self._get_korean_holidays(),
            
            # 변경점 감도
            changepoint_prior_scale=0.05,  # 기본값 0.05
            seasonality_prior_scale=10.0,  # 계절성 강도
            
            # 예측 구간
            interval_width=0.80,  # 80% 신뢰구간
        )
    
    def _get_korean_holidays(self):
        """한국 공휴일 캘린더"""
        import holidays
        kr_holidays = holidays.KR(years=range(2024, 2028))
        prophet_holidays = pd.DataFrame({
            'holiday': 'korean_holiday',
            'ds': list(kr_holidays.keys()),
            'lower_window': -1,   # 공휴일 전일 효과
            'upper_window': 1,    # 공휴일 익일 효과
        })
        return prophet_holidays
    
    def add_custom_seasonality(self):
        """병원 특화 계절성 추가"""
        # 월초/월말 효과 (보험 청구 등으로 검사량 증가)
        self.model.add_seasonality(
            name='monthly_boundary',
            period=30.5,
            fourier_order=3,
            prior_scale=5.0
        )
        
        # 분기말 효과
        self.model.add_seasonality(
            name='quarterly',
            period=91.25,
            fourier_order=5,
            prior_scale=5.0
        )
    
    def add_regressors(self, external_features: pd.DataFrame):
        """외부 피처 등록 (XGBoost의 예측값을 regressor로 활용)"""
        for col in external_features.columns:
            if col not in ['ds', 'y']:
                self.model.add_regressor(col)
    
    def fit(self, df: pd.DataFrame):
        """모델 학습"""
        # Prophet 입력 형식: 'ds'(date), 'y'(value)
        prophet_df = df.rename(columns={
            'datetime': 'ds',
            'test_count': 'y'
        })
        self.model.fit(prophet_df)
    
    def predict(self, periods: int = 168, freq: str = 'H') -> pd.DataFrame:
        """예측 수행 (기본 7일 × 24시간 = 168시간)"""
        future = self.model.make_future_dataframe(
            periods=periods,
            freq=freq
        )
        forecast = self.model.predict(future)
        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    
    def decompose(self) -> dict:
        """시계열 분해 결과 (trend, weekly, yearly, daily)"""
        return {
            'trend': self.model.seasonalities,
            'components': ['trend', 'weekly', 'yearly', 'daily',
                          'korean_holiday', 'monthly_boundary']
        }
```

### 5.4 학습 및 평가 스크립트

```python
# 학습 실행
prophet_model = TestVolumeProphet()
prophet_model.add_custom_seasonality()

# 과거 2년 데이터 로드
train_df = load_training_data(start='2024-01-01', end='2026-06-30')

# 외부 피처 등록 (선택)
external_features = load_external_features()
prophet_model.add_regressors(external_features)

# 학습
prophet_model.fit(train_df)

# 7일 예측
predictions = prophet_model.predict(periods=168)
print(predictions.head())

# 시계열 분해
decomp = prophet_model.decompose()
print(f"Seasonality components: {decomp['components']}")
```

### 5.5 Prophet만의 예측 한계

- 비선형 상호작용 포착 불가 → **XGBoost로 보완**
- 다중 출력(multi-test-group) 비효율 → **그룹별 모델 분리**
- 실시간 업데이트 어려움 → **증분 학습보다 전체 재학습**

---

## 📖 Page 6/10: XGBoost 회귀 모델

### 6.1 목적

**XGBoost** 기반 회귀 모델로 피처(feature)를 활용한 **고정밀 검사량 예측**을 수행한다.

### 6.2 XGBoost 모델 구조

- **입력**: Page 4의 모든 피처 (시간/환자/예약/의사/계절)
- **출력**: 시간대별 검사량 (연속값)
- **손실함수**: RMSE + Quantile Loss (분위수 예측)
- **최적화**: Optuna를 활용한 Bayesian Hyperparameter Tuning

### 6.3 모델 구현

```python
# src/models/xgb_model.py
import xgboost as xgb
import optuna
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

class TestVolumeXGBoost:
    """XGBoost 기반 검사량 예측"""
    
    def __init__(self):
        self.model = None
        self.feature_importance = None
        self.best_params = None
    
    def build_model(self, params: dict = None):
        """XGBoost Regressor 생성"""
        default_params = {
            'n_estimators': 500,
            'max_depth': 7,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.5,
            'reg_lambda': 1.0,
            'random_state': 42,
            'enable_categorical': True,
            'eval_metric': 'rmse',
        }
        if params:
            default_params.update(params)
        
        self.model = xgb.XGBRegressor(**default_params)
        return self.model
    
    def optimize_hyperparams(self, X_train, y_train, n_trials=50):
        """Optuna를 활용한 하이퍼파라미터 최적화"""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 200, 800),
                'max_depth': trial.suggest_int('max_depth', 4, 12),
                'learning_rate': trial.suggest_float('lr', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child', 1, 10),
                'reg_alpha': trial.suggest_float('alpha', 0, 2),
                'reg_lambda': trial.suggest_float('lambda', 0, 2),
            }
            
            # 시계열 교차 검증
            tscv = TimeSeriesSplit(n_splits=3)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model = xgb.XGBRegressor(**params)
                model.fit(X_tr, y_tr,
                         eval_set=[(X_val, y_val)],
                         verbose=False)
                
                from sklearn.metrics import mean_absolute_error
                pred = model.predict(X_val)
                scores.append(mean_absolute_error(y_val, pred))
            
            return np.mean(scores)
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        self.best_params = study.best_params
        return study.best_params, study.best_value
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """모델 학습"""
        if X_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
        
        # 피처 중요도 저장
        importance = self.model.feature_importances_
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def predict(self, X) -> np.ndarray:
        """예측"""
        return self.model.predict(X)
    
    def predict_interval(self, X, percentile=80) -> tuple:
        """분위수 기반 예측 구간"""
        # Quantile Regression으로 상/하한 추정
        preds = []
        for seed in range(10):  # 10회 앙상블
            self.model.random_state = seed
            preds.append(self.model.predict(X))
        
        preds = np.array(preds)
        lower = np.percentile(preds, (100 - percentile) / 2, axis=0)
        upper = np.percentile(preds, 100 - (100 - percentile) / 2, axis=0)
        mean = np.mean(preds, axis=0)
        
        return mean, lower, upper
```

### 6.4 SHAP 기반 설명

```python
def explain_prediction(model, X_sample):
    """SHAP을 활용한 예측 설명"""
    import shap
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Feature Importance 시각화
    shap.summary_plot(shap_values, X_sample)
    
    # 상위 5개 영향 피처 출력
    feature_impact = pd.DataFrame({
        'feature': X_sample.columns,
        'importance': np.abs(shap_values).mean(axis=0)
    }).sort_values('importance', ascending=False)
    
    return feature_impact.head(5)
```

### 6.5 Prophet + XGBoost 차이

| 비교 항목 | Prophet | XGBoost |
|:---------|:-------|:--------|
| 데이터 요구량 | 적음 (3개월+) | 많음 (1년+) |
| 외부 피처 | 제한적 | 자유로운 통합 |
| 계절성 | 자동 학습 | 수동 Feature Engineering |
| 이상치 대응 | 강함 | 보통 |
| 예측 구간 | 기본 제공 | Quantile Ensemble 필요 |
| 해석력 | 높음 (분해 가능) | SHAP 필요 |

---

## 📖 Page 7/10: 앙상블 및 평가

### 7.1 목적

Prophet의 시계열 강점 + XGBoost의 피처 활용 강점을 **결합**하여 최종 예측 성능을 극대화하고, **엄격한 평가 체계**로 신뢰성을 확보한다.

### 7.2 앙상블 전략

#### 7.2.1 Weighted Ensemble

```python
# src/models/ensemble.py
import numpy as np
from sklearn.metrics import mean_absolute_error

class TestVolumeEnsemble:
    """Prophet + XGBoost 앙상블"""
    
    def __init__(self, prophet_model, xgb_model):
        self.prophet = prophet_model
        self.xgb = xgb_model
        self.prophet_weight = 0.3  # 기본값 (검증 데이터로 최적화)
        self.xgb_weight = 0.7
        self.meta_model = None  # Stacking용 메타 모델
    
    def optimize_weights(self, X_val, y_val, prophet_pred, xgb_pred):
        """검증 데이터로 최적 앙상블 가중치 탐색"""
        best_mae = float('inf')
        best_w = 0.3
        
        for w in np.arange(0.1, 1.0, 0.05):
            pred = w * prophet_pred + (1 - w) * xgb_pred
            mae = mean_absolute_error(y_val, pred)
            if mae < best_mae:
                best_mae = mae
                best_w = w
        
        self.prophet_weight = best_w
        self.xgb_weight = 1 - best_w
        return best_w
    
    def predict(self, prophet_pred, xgb_pred) -> np.ndarray:
        """가중치 앙상블 예측"""
        return (self.prophet_weight * prophet_pred + 
                self.xgb_weight * xgb_pred)
    
    def predict_with_interval(self, prophet_pred, xgb_pred,
                              prophet_lower, prophet_upper,
                              xgb_lower, xgb_upper) -> dict:
        """앙상블 예측 + 신뢰구간"""
        ensemble_mean = self.predict(prophet_pred, xgb_pred)
        ensemble_lower = (self.prophet_weight * prophet_lower + 
                         self.xgb_weight * xgb_lower)
        ensemble_upper = (self.prophet_weight * prophet_upper + 
                         self.xgb_weight * xgb_upper)
        
        return {
            'mean': ensemble_mean,
            'lower': ensemble_lower,
            'upper': ensemble_upper,
            'prophet_weight': self.prophet_weight,
            'xgb_weight': self.xgb_weight,
        }
```

#### 7.2.2 Stacking Ensemble (고급)

```python
class StackingEnsemble:
    """Meta-learner를 활용한 Stacking"""
    
    def __init__(self):
        from sklearn.linear_model import Ridge
        self.meta_learner = Ridge(alpha=1.0)
    
    def fit(self, prophet_pred, xgb_pred, y_true):
        """메타 모델 학습"""
        # Prophet + XGBoost 예측값을 입력으로
        X_meta = np.column_stack([prophet_pred, xgb_pred])
        self.meta_learner.fit(X_meta, y_true)
    
    def predict(self, prophet_pred, xgb_pred):
        X_meta = np.column_stack([prophet_pred, xgb_pred])
        return self.meta_learner.predict(X_meta)
```

### 7.3 평가 지표

| 지표 | 목표 | 계산식 | 해석 |
|:-----|:----:|:-------|:-----|
| **MAE** | < 50건 | Σ\|예측-실제\|/n | 평균 오차 절대값 |
| **RMSE** | < 80건 | √(Σ(예측-실제)²/n) | 큰 오차에 패널티 |
| **MAPE** | < 10% | Σ\|\%오차\|/n | 상대 오차 비율 |
| **Peak MAPE** | < 15% | 오전 집중시간대 MAPE | 피크타임 특별 관리 |
| **R²** | > 0.85 | 1 - (SSres/SStot) | 설명력 |

```python
# src/models/evaluator.py
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

class ModelEvaluator:
    """모델 평가"""
    
    def evaluate(self, y_true, y_pred, peak_hours=(9, 10, 11)):
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': self._mape(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'peak_mape': self._peak_mape(y_true, y_pred, peak_hours),
        }
        return metrics
    
    def _mape(self, y_true, y_pred):
        """MAPE (0으로 나누기 방지)"""
        mask = y_true > 0
        return np.mean(np.abs(
            (y_true[mask] - y_pred[mask]) / y_true[mask]
        )) * 100
    
    def _peak_mape(self, y_true, y_pred, peak_hours):
        """피크타임 MAPE"""
        # peak_hours에 해당하는 인덱스만 필터
        peak_mask = np.isin(peak_hours, ...)
        return self._mape(y_true[peak_mask], y_pred[peak_mask])
    
    def accuracy_report(self, y_true, y_pred) -> str:
        """상세 평가 리포트 생성"""
        metrics = self.evaluate(y_true, y_pred)
        lines = [
            "=" * 50,
            "📊 예측 정확도 평가",
            "=" * 50,
            f"MAE  : {metrics['mae']:.1f} 건  (목표: < 50)  {'✅' if metrics['mae'] < 50 else '❌'}",
            f"RMSE : {metrics['rmse']:.1f} 건  (목표: < 80)  {'✅' if metrics['rmse'] < 80 else '❌'}",
            f"MAPE : {metrics['mape']:.1f} %   (목표: < 10%) {'✅' if metrics['mape'] < 10 else '❌'}",
            f"R²   : {metrics['r2']:.3f}     (목표: > 0.85) {'✅' if metrics['r2'] > 0.85 else '❌'}",
            f"Peak : {metrics['peak_mape']:.1f} %   (목표: < 15%) {'✅' if metrics['peak_mape'] < 15 else '❌'}",
        ]
        return '\n'.join(lines)
```

### 7.4 학습 파이프라인

```python
# src/models/train_pipeline.py
from datetime import datetime, timedelta

class TrainPipeline:
    """전체 학습 파이프라인"""
    
    def __init__(self):
        self.prophet = TestVolumeProphet()
        self.xgb = TestVolumeXGBoost()
        self.ensemble = TestVolumeEnsemble(
            prophet_model=self.prophet,
            xgb_model=self.xgb
        )
        self.evaluator = ModelEvaluator()
    
    def run(self, train_start='2024-01-01', train_end='2026-06-30'):
        """전체 파이프라인 실행"""
        
        # 1. 데이터 로드
        print("📥 Loading data...")
        data = load_training_data(train_start, train_end)
        features = build_all_features(data)
        
        # 2. Train/Val/Test 분할 (시간순)
        split_date_1 = '2026-04-01'
        split_date_2 = '2026-06-01'
        
        train = features[features['date'] < split_date_1]
        val = features[
            (features['date'] >= split_date_1) & 
            (features['date'] < split_date_2)
        ]
        test = features[features['date'] >= split_date_2]
        
        X_train = train.drop('test_count', axis=1)
        y_train = train['test_count']
        
        # 3. Prophet 학습
        print("🕐 Training Prophet...")
        self.prophet.fit(train)
        
        # 4. XGBoost 학습
        print("🌲 Training XGBoost...")
        self.xgb.build_model()
        self.xgb.optimize_hyperparams(X_train, y_train, n_trials=30)
        self.xgb.fit(X_train, y_train)
        
        # 5. 앙상블 가중치 최적화
        print("⚖️ Optimizing ensemble weights...")
        prophet_val = self.prophet.predict(val)
        xgb_val = self.xgb.predict(val)
        self.ensemble.optimize_weights(
            val.drop('test_count', axis=1),
            val['test_count'],
            prophet_val['yhat'].values,
            xgb_val
        )
        
        # 6. 최종 평가
        print("📊 Evaluating...")
        prophet_test = self.prophet.predict(test)
        xgb_test = self.xgb.predict(test)
        ensemble_test = self.ensemble.predict(
            prophet_test['yhat'].values,
            xgb_test
        )
        
        # 7. 리포트 생성
        report = self.evaluator.accuracy_report(
            test['test_count'].values,
            ensemble_test
        )
        print(report)
        
        return ensemble_test, report
```

---

## 📖 Page 8/10: FastAPI 백엔드 API

### 8.1 목적

ML 예측 결과를 **REST API**로 제공하고, **인력 배치 추천**을 계산하는 백엔드 서버를 구축한다.

### 8.2 API 엔드포인트 명세

#### GET /api/v1/predictions/weekly

주간 예측 검사량 + 인력 배치 추천

**Request:**
```
GET /api/v1/predictions/weekly?date=2026-07-13&test_group=CBC
```

**Response:**
```json
{
  "status": "success",
  "data": {
    "base_date": "2026-07-13",
    "test_group": "CBC",
    "predictions": [
      {
        "date": "2026-07-14",
        "total": 245,
        "hourly": [{"hour": 8, "count": 15}, {"hour": 9, "count": 42}, ...]
      }
    ],
    "staff_recommendation": {
      "day_shift": {"start": "08:00", "end": "18:00", "staff_needed": 5, "current": 4},
      "evening_shift": {"start": "18:00", "end": "22:00", "staff_needed": 3, "current": 3},
      "night_shift": {"start": "22:00", "end": "08:00", "staff_needed": 2, "current": 2}
    },
    "accuracy_metrics": {"mae": 28.5, "mape": 8.2}
  }
}
```

#### GET /api/v1/predictions/daily

일별 예측 (시간대별 상세)

```
GET /api/v1/predictions/daily?date=2026-07-13
```

#### GET /api/v1/staffing/recommend

인력 배치 추천

```
GET /api/v1/staffing/recommend?date=2026-07-13&shift=day
```

### 8.3 FastAPI 구현

```python
# src/api/main.py
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import date, datetime
import numpy as np

app = FastAPI(title="Lab Test Volume Predictor", version="1.0.0")

# CORS (React 접근 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 모델 인스턴스
from src.models.train_pipeline import TrainPipeline
pipeline = TrainPipeline()

@app.on_event("startup")
async def load_models():
    """서버 시작 시 최신 모델 로드"""
    # DB에서 최신 학습 모델 로드
    pass

@app.get("/api/v1/predictions/weekly")
def get_weekly_prediction(
    date: str = Query(..., description="기준일 (YYYY-MM-DD)"),
    test_group: str = Query("ALL", description="검사 그룹")
):
    """주간 예측 검사량"""
    try:
        result = prediction_service.get_weekly(date, test_group)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/predictions/daily")
def get_daily_prediction(
    date: str = Query(..., description="기준일"),
    test_group: str = Query("ALL")
):
    """일별 시간대별 예측"""
    result = prediction_service.get_daily(date, test_group)
    return {"status": "success", "data": result}

@app.get("/api/v1/staffing/recommend")
def get_staffing_recommendation(
    date: str = Query(...),
    shift: str = Query("day", regex="^(day|evening|night)$")
):
    """인력 배치 추천"""
    result = staffing_service.recommend(date, shift)
    return {"status": "success", "data": result}

@app.post("/api/v1/models/retrain")
def retrain_models():
    """모델 재학습"""
    import asyncio
    asyncio.create_task(pipeline.run())
    return {"status": "accepted", "message": "Training started"}
```

### 8.4 인력 배치 추천 로직

```python
# src/api/services/staffing_service.py
class StaffingService:
    """인력 배치 추천 서비스"""
    
    # 검사량 대비 필요 인력 기준 (병원 규모에 따라 조정)
    STAFF_PER_TESTS = {
        'day': {'base': 3, 'per_50_tests': 1},      # 주간: 기본 3명 + 50검사당 1명
        'evening': {'base': 2, 'per_40_tests': 1},   # 야간: 기본 2명 + 40검사당 1명
        'night': {'base': 1, 'per_30_tests': 1},     # 심야: 기본 1명 + 30검사당 1명
    }
    
    def recommend(self, date: str, shift: str) -> dict:
        predictions = self.get_predictions(date, shift)
        total_volume = sum(p['count'] for p in predictions)
        
        config = self.STAFF_PER_TESTS[shift]
        base_staff = config['base']
        extra_staff = total_volume // config['per_50_tests']
        recommended = base_staff + extra_staff
        
        return {
            'date': date,
            'shift': shift,
            'predicted_volume': total_volume,
            'staff_recommended': recommended,
            'staff_current': self.get_current_staff(date, shift),
            'gap': recommended - self.get_current_staff(date, shift),
            'hourly_breakdown': predictions,
        }
```

### 8.5 데이터베이스 저장

```python
# 예측 결과 DB 저장
def save_predictions(predictions: pd.DataFrame):
    """예측 결과를 predictions 테이블에 저장"""
    records = []
    for _, row in predictions.iterrows():
        records.append(Prediction(
            pred_date=row['date'],
            pred_hour=row['hour'],
            test_group=row['test_group'],
            pred_value=row['pred_mean'],
            pred_lower=row['pred_lower'],
            pred_upper=row['pred_upper'],
            model_used='ensemble',
        ))
    
    session = SessionLocal()
    session.bulk_save_objects(records)
    session.commit()
    session.close()
```

---

## 📖 Page 9/10: React 대시보드 프론트엔드

### 9.1 목적

검사량 예측 결과를 **시각화**하고, 인력 배치를 **직관적으로 확인**할 수 있는 React 대시보드를 구축한다.

### 9.2 화면 구성

#### 9.2.1 메인 대시보드 (Dashboard.tsx)

```
┌─────────────────────────────────────────────────────────────┐
│  [날짜 선택기]  [검사그룹 필터]  [갱신: 5분전]              │
├─────────────────────────────────────────────────────────────┤
│ ┌──────────────────────┐  ┌────────────────────────────┐   │
│ │  주간 검사량 추세    │  │  오늘 예측 vs 실제         │   │
│ │  (Line Chart)        │  │  (Bar Chart)               │   │
│ │                      │  │                            │   │
│ │  ┌──┐ ┌──┐           │  │  ██ 예측  ██ 실제         │   │
│ │  │  │ │  │           │  │  ┌──┐                      │   │
│ │  └──┘ └──┘           │  │  │  │                      │   │
│ │  월 화 수 목 금 토 일│  │  └──┘                      │   │
│ └──────────────────────┘  └────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│ ┌──────────────────────────────────────────────────────┐   │
│ │  시간대별 Heatmap (24h × 7days)                      │   │
│ │      08  09  10  11  12  13  14  15  16  17  18 ... │   │
│ │  월  ██  ██  ██  ██  ██  ██  ██  ██  ██  ██       │   │
│ │  화  ██  ██  ██  ██  ██  ██  ██  ██  ██  ██       │   │
│ │  ...                                                │   │
│ └──────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│ ┌──────────────────┐  ┌─────────────────────────────────┐  │
│ │  인력 배치 추천  │  │  정확도 통계                    │  │
│ │  오늘: 주간 5명  │  │  MAE: 28.3  MAPE: 8.2%        │  │
│ │  현재: 4명       │  │  R²: 0.91   Peak: 12.1%       │  │
│ │  ➡ 1명 부족      │  │  🟢 목표 달성                  │  │
│ └──────────────────┘  └─────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

#### 9.2.2 컴포넌트 구현

```tsx
// frontend/src/components/TestVolumeChart.tsx
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts';

interface Props {
  predictions: Array<{
    date: string;
    predicted: number;
    actual?: number;
    lower?: number;
    upper?: number;
  }>;
}

export default function TestVolumeChart({ predictions }: Props) {
  return (
    <div style={{ background: '#1a1a2e', borderRadius: 12, padding: 20 }}>
      <h3 style={{ color: '#fff', marginBottom: 16 }}>
        📈 주간 검사량 추세
      </h3>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={predictions}>
          <XAxis dataKey="date" stroke="#666" />
          <YAxis stroke="#666" />
          <Tooltip
            contentStyle={{
              background: 'rgba(26,26,46,0.95)',
              border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: 8,
              color: '#ddd',
            }}
          />
          <Legend />
          <Line
            type="monotone"
            dataKey="predicted"
            stroke="#4A90D9"
            strokeWidth={2}
            dot={false}
            name="예측"
          />
          {predictions[0]?.actual !== null && (
            <Line
              type="monotone"
              dataKey="actual"
              stroke="#4CAF50"
              strokeWidth={2}
              dot={false}
              name="실제"
            />
          )}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
```

#### 9.2.3 시간대별 Heatmap

```tsx
// frontend/src/components/HourlyHeatmap.tsx
interface HourlyData {
  day: string;
  hours: Record<number, number>;
}

export default function HourlyHeatmap({ data }: { data: HourlyData[] }) {
  const maxVal = Math.max(
    ...data.flatMap(d => Object.values(d.hours))
  );

  return (
    <div style={{ background: '#1a1a2e', borderRadius: 12, padding: 20 }}>
      <h3 style={{ color: '#fff', marginBottom: 16 }}>
        🔥 시간대별 검사량 Heatmap
      </h3>
      <div style={{ display: 'grid', gridTemplateColumns: '60px repeat(24, 1fr)', gap: 1 }}>
        {/* Header - 시간 */}
        <div /> {/* 빈 칸 */}
        {Array.from({ length: 24 }, (_, h) => (
          <div key={h} style={{ color: '#666', fontSize: 10, textAlign: 'center' }}>
            {h.toString().padStart(2, '0')}
          </div>
        ))}
        
        {/* Body - 요일별 */}
        {data.map((day) => (
          <>
            <div style={{ color: '#888', fontSize: 11, display: 'flex', alignItems: 'center' }}>
              {day.day}
            </div>
            {Array.from({ length: 24 }, (_, h) => {
              const val = day.hours[h] || 0;
              const intensity = maxVal > 0 ? val / maxVal : 0;
              return (
                <div
                  style={{
                    aspectRatio: 1,
                    borderRadius: 2,
                    background: `rgba(74, 144, 217, ${intensity})`,
                    border: '1px solid rgba(255,255,255,0.05)',
                  }}
                  title={`${day.day} ${h}:00 - ${val}건`}
                />
              );
            })}
          </>
        ))}
      </div>
    </div>
  );
}
```

### 9.3 API 클라이언트

```typescript
// frontend/src/utils/api.ts
const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export async function fetchWeeklyPrediction(date: string, testGroup = 'ALL') {
  const res = await fetch(
    `${API_BASE}/api/v1/predictions/weekly?date=${date}&test_group=${testGroup}`
  );
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export async function fetchStaffingRecommendation(date: string, shift = 'day') {
  const res = await fetch(
    `${API_BASE}/api/v1/staffing/recommend?date=${date}&shift=${shift}`
  );
  return res.json();
}
```

### 9.4 빌드 및 실행

```bash
# 프론트엔드
cd frontend
npm install
npm run dev -- --host 0.0.0.0

# 프로덕션 빌드
npm run build
```

---

## 📖 Page 10/10: 배포, 운영 및 테스트

### 10.1 테스트 전략

#### 단위 테스트

```python
# tests/test_features.py
import pytest
import pandas as pd
from src.features.time_features import build_time_features

def test_time_features_weekend():
    df = pd.DataFrame({'date': ['2026-07-13']})  # 2026-07-13 = Monday
    result = build_time_features(df)
    assert result['is_weekend'].iloc[0] == 0

def test_time_features_holiday():
    df = pd.DataFrame({'date': ['2026-08-15']})  # 광복절
    result = build_time_features(df)
    assert result['is_holiday'].iloc[0] == 1
```

```python
# tests/test_models.py
def test_prophet_prediction_range():
    model = TestVolumeProphet()
    train = generate_sample_data(days=90)
    model.fit(train)
    pred = model.predict(periods=24)
    assert len(pred) == 24
    assert (pred['yhat'] >= 0).all()

def test_xgboost_feature_importance():
    model = TestVolumeXGBoost()
    model.build_model()
    X, y = generate_sample_features()
    model.fit(X, y)
    assert model.feature_importance is not None
    assert len(model.feature_importance) == X.shape[1]
```

```python
# tests/test_api.py
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_weekly_prediction():
    response = client.get("/api/v1/predictions/weekly?date=2026-07-13")
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'success'
    assert len(data['data']['predictions']) == 7
```

### 10.2 Docker 배포

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# 시스템 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev && rm -rf /var/lib/apt/lists/*

# Python 패키지
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 소스 코드
COPY . .

# FastAPI 실행
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://user:pass@db:5432/lab_predict
    depends_on:
      - db

  frontend:
    build: frontend
    ports:
      - "5173:5173"
    environment:
      - VITE_API_URL=http://localhost:8000

  db:
    image: postgres:15
    environment:
      POSTGRES_DB: lab_predict
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
    volumes:
      - pgdata:/var/lib/postgresql/data

  scheduler:
    build: .
    command: python src/scheduler.py
    depends_on:
      - api
      - db

volumes:
  pgdata:
```

### 10.3 자동화 스케줄러

```python
# src/scheduler.py
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime

scheduler = BlockingScheduler()

@scheduler.scheduled_job('cron', hour=0, minute=30)
def daily_prediction():
    """매일 00:30 — 차기 7일 예측 갱신"""
    print(f"[{datetime.now()}] Running daily prediction...")
    from src.models.train_pipeline import TrainPipeline
    pipeline = TrainPipeline()
    predictions = pipeline.run()
    save_predictions(predictions)
    print(f"[{datetime.now()}] Prediction completed.")

@scheduler.scheduled_job('cron', day_of_week='sun', hour=2)
def weekly_retrain():
    """매주 일요일 02:00 — 모델 재학습"""
    print(f"[{datetime.now()}] Weekly retraining started...")
    pipeline = TrainPipeline()
    pipeline.run()
    print(f"[{datetime.now()}] Retraining completed.")

@scheduler.scheduled_job('interval', minutes=5)
def real_time_update():
    """5분 간격 — 당일 예측 업데이트"""
    update_today_predictions()

if __name__ == '__main__':
    scheduler.start()
```

### 10.4 운영 대시보드

| 항목 | 알림 조건 | 알림 방식 |
|:-----|:---------|:----------|
| 예측 오차 급증 | MAPE > 15% | Email + Discord |
| 데이터 수집 실패 | 30분 이상 갱신 없음 | SMS + Discord |
| 모델 정확도 저하 | MAE > 100 | Slack Alert |
| DB 연결 장애 | 연결 실패 3회 이상 | PagerDuty |

### 10.5 구현 로드맵

| Phase | 기간 | Tasks | 산출물 |
|:------|:----:|:------|:--------|
| **Phase 1** | 2주 | Task 1-3 | DB 스키마, EMR 연동, 피처 엔지니어링 |
| **Phase 2** | 2주 | Task 4-6 | Prophet + XGBoost + 앙상블 모델 |
| **Phase 3** | 2주 | Task 7-8 | FastAPI + React 대시보드 |
| **Phase 4** | 1주 | Task 9-10 | 스케줄러, Docker 배포, 테스트 |

**총 예상 기간: 7주**

---

## 🔍 유사 프로그램 검색 결과

상세 리서치 결과는 별도 파일로 저장됩니다. (검색 결과 도착 시 업데이트 예정)
