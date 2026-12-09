본 교육과정은 "Attention Is All You Need" 논문을 초심자가 독립적으로 완전히 이해할 수 있도록 구성되었습니다. 학습자는 하루 30분씩 투자하여 총 11일(강의당 약 30분)에 걸쳐 핵심 개념을 습득하게 됩니다.

---

# 1. 논문 개요
본 논문은 2017년 Google에서 발표한 기념비적인 연구로, 기존의 순차적 연산 모델(RNN, CNN)을 완전히 배제하고 오직 'Attention' 메커니즘만을 사용한 'Transformer' 아키텍처를 제안합니다. 이는 병렬 처리가 가능하여 학습 속도를 획기적으로 개선하고, 언어 번역(Machine Translation) 등 시퀀스 변환 작업에서 압도적인 성능을 보였습니다.

# 2. 최종 학습 목표
- Transformer의 핵심 아키텍처(Encoder-Decoder)를 도식화하고 설명할 수 있다.
- Scaled Dot-Product Attention의 수학적 원리와 의의를 설명할 수 있다.
- 기존 RNN 모델 대비 Transformer가 가지는 구조적, 성능적 이점을 명확히 비교할 수 있다.
- 논문의 실험 결과와 한계점, 기여도를 비판적으로 이해한다.

# 3. 필수 선수 지식
- **선형 대수학(기초):** 행렬 곱셈(Matrix Multiplication), 벡터 내적(Dot product).
- **신경망 기초:** 가중치(Weights), 활성화 함수(ReLU), 소프트맥스(Softmax)의 기본 개념.
- **NLP 기초:** 단어 임베딩(Embedding)의 개념.

# 4. 개념 간 의존 관계
[기본 배경: 시퀀스 변환 문제] → [한계점: RNN의 순차적 병목] → [대안: Attention의 직관] → [구현: Scaled Dot-Product Attention] → [확장: Multi-Head Attention] → [구조화: Encoder-Decoder] → [보완: Positional Encoding 및 Regularization]

# 5. 전체 교육과정 로드맵
1. **기초 도입:** 시퀀스 변환과 RNN의 한계 (1강)
2. **핵심 메커니즘:** Attention의 직관과 수학 (2~3강)
3. **Transformer 구조:** Encoder와 Decoder 구성 (4~6강)
4. **심화 구성 요소:** 위치 정보와 모델 최적화 (7~9강)
5. **결과 분석:** 실험 결과 및 결론 (10~11강)

---

# 6. 단계별 상세 강의 계획

### 1강: 번역의 정석, Sequence Transduction
- **학습 목표:** 시퀀스 변환(Sequence Transduction) 문제와 기존 접근법의 한계 이해
- **핵심 개념:** Sequence Transduction, Auto-regressive
- **내용:** 논문 2페이지 도입부. 입력 시퀀스를 출력 시퀀스로 바꾸는 문제 정의 및 RNN의 순차적 계산 문제(Parallelization 불가) 학습.
- **관련 페이지:** p.2, Section 1
- **난이도:** 1

### 2강: Attention의 직관 (Query, Key, Value)
- **학습 목표:** 왜 'Attention'인가?
- **핵심 개념:** Query, Key, Value, Compatibility function
- **내용:** p.3~4. 데이터베이스 검색에 비유하여 Attention의 개념(관련된 정보를 어떻게 찾는가) 이해.
- **관련 페이지:** p.3-4, Section 3.2
- **난이도:** 2

### 3강: Scaled Dot-Product Attention (수학적 구현)
- **학습 목표:** Attention 수식의 이해
- **핵심 개념:** Scaled Dot-Product Attention, Softmax, Scaling factor ($\sqrt{d_k}$)
- **내용:** p.4 수식 (1). 왜 내적을 하는가? 왜 $\sqrt{d_k}$로 나누는가? (Gradient 소실 방지)
- **관련 페이지:** p.4, Section 3.2.1
- **난이도:** 3

### 4강: Multi-Head Attention
- **학습 목표:** 다양한 관점에서의 정보 추출
- **핵심 개념:** Multi-Head Attention, Linear Projection, Concat
- **내용:** p.5. 왜 여러 개의 Head가 필요한가? 정보의 subspaces 이해.
- **관련 페이지:** p.5, Section 3.2.2
- **난이도:** 3

### 5강: Transformer의 뼈대 (Encoder-Decoder)
- **학습 목표:** Transformer의 전체적인 스택 구조 이해
- **핵심 개념:** Encoder stack, Decoder stack, Residual connection, LayerNorm
- **내용:** p.3 그림 1. 6개의 동일한 층이 쌓이는 구조와 잔차 연결(Residual connection)의 역할.
- **관련 페이지:** p.3, Section 3.1
- **난이도:** 2

### 6강: Decoder의 비밀 (Masking)
- **학습 목표:** 생성 모델의 자기회귀(Auto-regressive) 성질 보존
- **핵심 개념:** Masked Multi-Head Attention
- **내용:** p.3, p.5. 미래의 단어를 미리 보지 못하게 하는 마스킹 기법.
- **관련 페이지:** p.3, p.5, Section 3.2.3
- **난이도:** 3

### 7강: Positional Encoding (순서 정보 입력)
- **학습 목표:** RNN이 없는 모델이 단어의 순서를 아는 방법
- **핵심 개념:** Positional Encoding, Sin/Cos function
- **내용:** p.6. 왜 학습하지 않고 주기함수를 사용하는가?
- **관련 페이지:** p.6, Section 3.5
- **난이도:** 4

### 8강: Position-wise Feed-Forward Networks
- **학습 목표:** Attention 이후의 개별 연산 이해
- **핵심 개념:** FFN, ReLU activation
- **내용:** p.5 수식 (2). 각 위치별로 동일하게 적용되는 신경망의 역할.
- **관련 페이지:** p.5, Section 3.3
- **난이도:** 2

### 9강: 학습 전략 (Optimizer & Regularization)
- **학습 목표:** 모델을 안정적으로 수렴시키는 기법
- **핵심 개념:** Adam Optimizer, Warmup steps, Label Smoothing, Dropout
- **내용:** p.7-8. 학습률(Learning rate) 스케줄링의 이유.
- **관련 페이지:** p.7-8, Section 5.3, 5.4
- **난이도:** 3

### 10강: 성능 평가 및 결과 분석
- **학습 목표:** 논문의 실험 결과 해석
- **핵심 개념:** BLEU score, Training Cost, FLOPs
- **내용:** p.8-9. 표 2, 표 3 분석. 왜 이 모델이 기존 모델보다 우월한가?
- **관련 페이지:** p.8-9, Section 6
- **난이도:** 2

### 11강: 종합 리뷰 및 토론
- **학습 목표:** 논문의 전체 흐름 재구성
- **내용:** 시각화 자료(p.13-15)를 통해 Attention이 실제로 무엇을 보고 있는지 확인하고, 향후 연구 과제 논의.
- **관련 페이지:** p.13-15, Appendix/Conclusion
- **난이도:** 1

---

# 7. 종합 평가 계획
- **과제 1:** Scaled Dot-Product Attention 수식을 백지에 유도해 보기.
- **과제 2:** Transformer Encoder와 Decoder의 차이점을 3가지 이상 나열하기.
- **과제 3:** 시각화 페이지(Figure 3, 4, 5)를 보고, 왜 이 단어들에 높은 가중치가 부여되었는지 논리적으로 추론하기.

# 8. 논문 이해도 검증 기준
- **상(Mastery):** Transformer 아키텍처의 각 구성 요소가 수행하는 역할과 수학적 이유를 타인에게 설명할 수 있음.
- **중(Proficient):** 모델의 흐름을 이해하고, 각 수식(Attention, FFN)의 목적을 명확히 정의함.
- **하(Developing):** 전체적인 구조는 파악했으나, 세부 수식이나 Attention 메커니즘의 세부 구현에 의문이 남아 있음.