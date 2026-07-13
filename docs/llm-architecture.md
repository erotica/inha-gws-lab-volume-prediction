# LLM Agent 기반 검사량 예측 고도화 아키텍처

> 기존 Prophet + XGBoost 앙상블에 **LLM Agent**를 추가하여 예측 정확도와 해석력을 향상

---

## 1. 왜 LLM을 추가하는가?

| 기존 ML 모델의 한계 | LLM이 해결하는 방법 |
|:--------------------|:-------------------|
| 구조화된 수치 데이터만 처리 | 의사 기록, 진료 노트 등 **비정형 텍스트** 분석 가능 |
| 계절성 패턴 학습에 한계 | 뉴스, 질병 유행 정보, 공공보건 데이터 실시간 반영 |
| 예측 결과 설명 불가 | **Natural Language Explanation** 생성 |
| 이상치 탐지 후 수동 분석 필요 | 이상 패턴 자동 분석 및 보고서 생성 |
| 단일 시계열/회귀 접근 | 다중 소스 추론 + Context 이해 |

---

## 2. 시스템 아키텍처 (LLM 통합)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LLM Agent Layer                              │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    LLM Orchestrator                           │    │
│  │  (Claude Code CLI / Ollama / Local LLM)                      │    │
│  └──────────┬──────────┬──────────┬──────────┬─────────────────┘    │
│             │          │          │          │                       │
│     ┌───────▼──┐ ┌────▼───┐ ┌───▼────┐ ┌───▼────────┐              │
│     │ Feature  │ │ Pattern│ │Anomaly │ │ Report     │              │
│     │Extractor │ │Finder  │ │Detector│ │ Generator  │              │
│     └───────┬──┘ └────┬───┘ └───┬────┘ └───┬────────┘              │
│             │          │          │          │                       │
└─────────────┼──────────┼──────────┼──────────┼───────────────────────┘
              │          │          │          │
              ▼          ▼          ▼          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         ML Engine Layer                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                           │
│  │ Prophet  │  │ XGBoost  │  │Ensemble  │ ← LLM features 입력      │
│  └──────────┘  └──────────┘  └──────────┘                           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. LLM 활용 시나리오 4가지

### 시나리오 1: 비정형 데이터 피처 추출
의사 기록/진료 노트에서 검사 패턴 관련 Feature 추출

```
Input:  "내과 김교수는 금요일 오전에 갑상선 환자 집중 진료,
          CBC/T3/TSH 검사를 주로 처방함"
Output: {
  "doctor_id": "DOC001",
  "preferred_day": "금요일",
  "preferred_hour": "오전",
  "test_groups": ["CBC", "T3", "TSH"],
  "condition": "갑상선",
  "confidence": 0.85
}
```

**구현:**
```python
class LLMFeatureExtractor:
    def __init__(self, backend="claude"):
        self.backend = backend  # claude | ollama
    
    def extract_doctor_patterns(self, clinical_notes: str) -> dict:
        prompt = f"""
        다음 의사 진료 기록에서 검사 패턴을 분석해:
        {clinical_notes}
        
        JSON 형식으로 반환:
        {{"doctor_id", "preferred_days", "preferred_hours",
          "frequent_tests", "associated_conditions", "confidence"}}
        """
        return self._call_llm(prompt)
    
    def extract_seasonal_factors(self, news_articles: str) -> list:
        """질병 유행 정보 등 계절 요인 추출"""
        prompt = f"다음 뉴스에서 검사량 증가와 관련된 계절 요인을 추출해:\n{news_articles}"
        return self._call_llm(prompt)
```

### 시나리오 2: 패턴 발견 및 Feature Engineering
EMR 데이터에서 LLM이 발견한 패턴을 Feature로 추가

```python
class LLMPatternFinder:
    def find_hidden_patterns(self, historical_data: pd.DataFrame) -> pd.DataFrame:
        """데이터에서 LLM이 발견한 숨겨진 패턴을 Feature로 추가"""
        
        pattern_prompt = f"""
        다음 검사량 데이터에서 반복되는 패턴을 분석해:
        - 월별 검사량: {historical_data['monthly'].to_dict()}
        - 진료과별 분포: {historical_data['by_dept'].to_dict()}
        - 특이일(명절, 학회, etc): {historical_data['special_days'].to_dict()}
        
        발견된 패턴을 JSON 배열로 반환:
        [{{"pattern": "...", "impact": "+/-N%", "reason": "...", "confidence": 0.N}}]
        """
        
        patterns = self._call_llm(pattern_prompt)
        
        # 발견된 패턴을 Feature로 변환
        for p in patterns:
            feature_name = f"llm_pattern_{p['pattern'][:20]}"
            self._add_feature(historical_data, feature_name, p)
        
        return historical_data
```

### 시나리오 3: 이상 탐지 및 원인 분석
ML 모델이 발견한 이상치를 LLM이 분석하여 보고서 생성

```python
class LLMAnomalyDetector:
    def analyze_anomaly(self, 
                        predicted: float, actual: float,
                        context: dict) -> str:
        """예측 대비 실제 검사량 차이를 분석"""
        
        prompt = f"""
        검사량 예측 오차 분석:
        
        예측값: {predicted}건
        실제값: {actual}건
        오차: {actual - predicted}건 ({((actual-predicted)/predicted)*100:.1f}%)
        
        컨텍스트:
        - 날짜: {context['date']}
        - 요일: {context['day_of_week']}
        - 공휴일: {context['is_holiday']}
        - 전일 대비: {context['yesterday_delta']}%
        - 전년 동기 대비: {context['yoy_delta']}%
        
        다음을 포함한 분석 보고서를 한국어로 작성해:
        1. 오차의 주요 원인 추정
        2. 일회성 이벤트 가능성
        3. 모델 재학습 필요성
        """
        
        return self._call_llm(prompt)
```

### 시나리오 4: 자연어 예측 보고서 생성
대시보드에 표시할 자연어 요약 생성

```python
class LLMReportGenerator:
    def generate_daily_report(self, predictions: dict, actuals: dict) -> str:
        prompt = f"""
        일일 검사량 예측 리포트를 한국어로 작성해:
        
        예측 요약:
        - 오늘 예상 검사량: {predictions['total']}건
        - 피크 시간대: {predictions['peak_hour']}시 ({predictions['peak_volume']}건)
        - 가장 바쁜 진료과: {predictions['busiest_dept']}
        
        실제 현황:
        - 현재까지: {actuals['current']}건
        - 전일 동시간 대비: {actuals['vs_yesterday']}%
        
        인력 배치 추천:
        - 주간 필요 인원: {predictions['staff_day']}명
        - 야간 필요 인원: {predictions['staff_night']}명
        
        간결한 3문장 요약 리포트를 생성해.
        """
        
        return self._call_llm(prompt)
```

---

## 4. 로컬 LLM 옵션 비교

### 옵션 A: Claude Code CLI (OAuth) ⭐ 추천
**이미 설정 완료! 별도 설치 불필요**

| 항목 | 상태 |
|:-----|:------|
| 설치 | ✅ `/usr/local/bin/claude` v2.1.198 |
| 인증 | ✅ `eroica7@gmail.com` (Claude Pro) |
| 사용법 | `claude -p "prompt" --max-turns 3 --allowedTools ''` |
| RAM 사용 | 0MB (클라우드 API) |
| 속도 | 매우 빠름 |
| 비용 | Claude Pro 구독에 포함 |

### 옵션 B: Ollama + Phi-3 Mini (3.8B) ⭐ 경량
로컬에서 완전히 실행, 2.5GB RAM

```bash
# 설치
curl -fsSL https://ollama.com/install.sh | sh

# 모델 다운로드 (~2.3GB)
ollama pull phi3:mini

# 실행
ollama run phi3:mini

# API 호출
curl http://localhost:11434/api/generate -d '{
  "model": "phi3:mini",
  "prompt": "Analyze...",
  "stream": false
}'
```

### 옵션 C: Ollama + Qwen 2.5 7B (Q4) ⭐ 밸런스
더 강력한 추론, ~4GB RAM

```bash
ollama pull qwen2.5:7b
```

### 옵션 비교표

| 항목 | Claude Code CLI | Ollama + Phi-3 | Ollama + Qwen 7B |
|:-----|:--------------:|:--------------:|:----------------:|
| **설치 난이도** | ✅ 완료 | 중간 | 중간 |
| **RAM 사용** | 0 MB | ~2.5 GB | ~4.5 GB |
| **서버 여유 RAM** | 6.4 GB | ✅ 3.9 GB | ⚠️ 1.9 GB |
| **추론 속도** | ⚡ 매우 빠름 | 🐢 느림 (CPU) | 🐢 느림 (CPU) |
| **한국어** | ✅ 우수 | ⚠️ 제한적 | ✅ 우수 |
| **비용** | 구독 포함 | 무료 | 무료 |
| **오프라인** | ❌ | ✅ | ✅ |

---

## 5. LLM Agent 통합 구현

### 5.1 LLM 추상화 인터페이스

```python
# src/llm/base.py
from abc import ABC, abstractmethod

class LLMBackend(ABC):
    """LLM 백엔드 추상화"""
    
    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        pass
    
    @abstractmethod
    def generate_json(self, prompt: str, schema: dict) -> dict:
        """JSON 구조화 출력"""
        pass

class ClaudeCodeBackend(LLMBackend):
    """Claude Code CLI (OAuth)"""
    def generate(self, prompt, system=""):
        import subprocess
        cmd = f"""claude -p '{prompt}' --max-turns 1 --allowedTools '' --output-format json"""
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.stdout
    
    def generate_json(self, prompt, schema):
        cmd = f"""claude -p '{prompt}' --max-turns 1 --allowedTools '' --output-format json"""
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        import json
        return json.loads(result.stdout)

class OllamaBackend(LLMBackend):
    """Ollama 로컬 LLM"""
    def __init__(self, model="phi3:mini"):
        self.model = model
        self.api_url = "http://localhost:11434/api/generate"
    
    def generate(self, prompt, system=""):
        import requests
        resp = requests.post(self.api_url, json={
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False
        })
        return resp.json()["response"]
```

### 5.2 LLM Orchestrator

```python
# src/llm/orchestrator.py
class LLMOrchestrator:
    """LLM Agent 오케스트레이터"""
    
    def __init__(self, backend: LLMBackend):
        self.backend = backend
        self.extractor = LLMFeatureExtractor(backend)
        self.pattern_finder = LLMPatternFinder(backend)
        self.anomaly_detector = LLMAnomalyDetector(backend)
        self.report_generator = LLMReportGenerator(backend)
    
    def enhance_prediction(self, 
                          ml_prediction: dict,
                          clinical_notes: str = "",
                          news: str = "") -> dict:
        """ML 예측 + LLM 분석으로 예측 고도화"""
        
        enhanced = ml_prediction.copy()
        
        # 1. 비정형 데이터에서 Feature 추출
        if clinical_notes:
            patterns = self.extractor.extract_doctor_patterns(clinical_notes)
            enhanced['llm_features'] = patterns
        
        # 2. 계절 요인 분석
        if news:
            seasonal = self.extractor.extract_seasonal_factors(news)
            enhanced['seasonal_factors'] = seasonal
        
        # 3. 예측 조정 제안
        adjustment_prompt = f"""
        ML 모델 예측: {ml_prediction['predicted']}건
        LLM 발견 패턴: {patterns if clinical_notes else '없음'}
        계절 요인: {seasonal if news else '없음'}
        
        예측값 조정이 필요한가? 조정이 필요하면 새 값과 이유를 JSON으로:
        {{"adjusted": N, "reason": "...", "confidence": "high/medium/low"}}
        조정이 불필요하면: {{"adjusted": null, "reason": "no adjustment needed"}}
        """
        
        adjustment = self.backend.generate_json(adjustment_prompt, {})
        enhanced['llm_adjustment'] = adjustment
        
        return enhanced
```

---

## 6. 실행 로드맵

| 단계 | 내용 | 소요 시간 |
|:-----|:------|:---------|
| **1단계** | Claude Code LLM Feature Extractor 구현 | 1일 |
| **2단계** | Anomaly Detector + Report Generator 추가 | 1일 |
| **3단계** | (선택) Ollama 설치 및 Phi-3 모델 테스트 | 1일 |
| **4단계** | LLM + ML 앙상블 통합 및 평가 | 2일 |

---

## 7. 결론 및 추천

```
추천 구성 (지금 당장):
┌─────────────────────────────────────────┐
│  ML Engine (Prophet + XGBoost)          │ ← 주 예측
│  +                                       │
│  Claude Code CLI (OAuth) Agent           │ ← Feature 추출/보고서
│  =                                        │
│  하이브리드 예측 시스템                   │
└─────────────────────────────────────────┘

확장 옵션 (추후):
┌─────────────────────────────────────────┐
│  + Ollama + Qwen 2.5 7B (로컬)          │ ← 오프라인 대비
└─────────────────────────────────────────┘
```
