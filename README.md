# CI/HITL 파이프라인

반도체 웨이퍼 결함 이슈가 들어오면 **과거 유사 사례를 검색**하고, 그 검색 결과를
**얼마나 믿을 수 있는지 점수(Confidence Index)로 정량화**해, 신뢰도가 낮으면
LLM을 부르지 않고 **엔지니어에게 넘기는(HITL)** RAG 파이프라인.

검색은 언제나 top-k를 돌려준다. 그래서 `retrieved ≠ relevant`다.
이 저장소의 주제는 검색 자체가 아니라 **그 간극을 재서 기권(abstention)하는 법**이다.

학습(training)은 하지 않는다. 사전학습 bi-encoder를 추론 전용으로 쓰고,
지도학습 요소는 CI 가중치 3개의 hyperparameter selection뿐이다.

---

## 결과

| 지표 | 값 | 기준 |
|---|---|---|
| Retrieval precision@5 (라벨 누출 제거) | **0.583** | 무작위 0.146 |
| CI AUROC — 신규 유형 판별 (test 분할) | **0.856** | 원안 4요소 0.553 |
| 라우팅 정확도 (test 분할) | **0.821** | — |
| AUTO recall / ESCALATE recall | 0.842 / **0.750** | — |
| LLM 조치안 인용 검증 통과율 | **1.000** | 무효 인용 0건 (τ=0.6023 시점 20건) |
| 기하 특징 타당성 (RF 5-fold macro-F1) | 0.819 | 무작위 0.111 |

무작위 기준 0.146 은 측정과 **같은 조건**에서 구했다. precision@5 가 질의 자신을
후보에서 빼므로 기준값도 자기 자신을 뺀 `(같은 유형 수 - 1) / (전체 - 1)` 이다.
무작위 검색을 2000회 돌린 몬테카를로 결과(0.1463 ± 0.0070)와 일치한다.

데이터: WM-811K 공개 웨이퍼맵 중 층화 표본 680장 → 사례집 520건 + 홀드아웃 160건.

---

## 산출물 바로 보기

6단계가 만드는 최종 산출물. GitHub 은 .html 을 렌더링하지 않고 소스로 보여주므로,
아래 링크(htmlpreview)로 열면 실제 화면 그대로 보인다.

| 보고서 | 보기 | 내려받기 |
|---|---|---|
| 실제 LLM 20건 호출 결과 | [HTML로 보기](https://htmlpreview.github.io/?https://github.com/jjykaya0225/ci-hitl-pipeline/blob/main/reports/action_report_live_eval.html) | [action_report_live_eval.docx](reports/action_report_live_eval.docx) |
| API 키 없이 돌린 결과 | [HTML로 보기](https://htmlpreview.github.io/?https://github.com/jjykaya0225/ci-hitl-pipeline/blob/main/reports/action_report_mock.html) | [action_report_mock.docx](reports/action_report_mock.docx) |

리스크 등급, 근거 사례 ID, CI 하위 점수, 인용 검증 결과가 한 장에 들어 있다.

---

## 파이프라인

```
웨이퍼맵 이미지
   │  01_load.py / features.py      기하 특징 18종 (CNN 미사용)
   ▼
수치 테이블 (680 × 25)
   │  02_build_corpus.py / describe.py   수치 → 엔지니어가 읽는 리포트
   ▼
사례집 520건 + 홀드아웃 160건
   │  03_embed.py                   임베딩 → FAISS 색인
   ▼
벡터 색인
   │  04_retrieve.py                top-k 검색
   ▼
유사 사례 k건
   │  05_confidence.py              CI 산출 (수치 근거 중심)
   ▼
CI 점수
   │  06_answer.py                  CI ≥ τ → LLM 조치안 + 인용 검증
   │                                CI < τ → ESCALATE (LLM 호출 안 함)
   ▼
07_report.py                        리스크 스코어카드 (docx / html)
08_ablation.py                      구성요소 ablation + confusion matrix
```

---

## 설계 판단 세 가지

이 저장소에서 가장 볼 만한 부분. 전부 측정해서 바꿨다.

### 1. SECOM을 기각하고 WM-811K로 전환

SECOM에서 결함 유형 분류를 유도하려 했으나 데이터가 지지하지 않았다.

| 검증 | 결과 |
|---|---|
| fail 사례 군집 분리도 | silhouette 0.085 ~ 0.12 |
| 군집 ↔ 시간 종속성 | Cramér's V 0.59 — 군집이 곧 달력 |
| 최대 신호 S543 excursion | rolling baseline 적용 시 +7.00 → 0.00 (period effect) |
| 규칙 기반 지배 station | pass/fail 분포 차이 없음 (χ²=8.6, p=0.57) |

공개 baseline의 BER 33~40%와 정합. `src/secom/`에 그 과정을 남겨두었다.

### 2. 라벨 누출 제거와 검색 필드 분리 — precision@5 0.142 → 0.583

| 증상 | 원인 | 조치 | 효과 |
|---|---|---|---|
| precision@5 0.947 | 본문 선두에 `[결함 유형]`이 노출 | 질의에서 라벨 제거 후 재측정 | 0.947 → 0.142 (실제값) |
| 정성 서술을 넣어도 무개선 | `max_seq_length=128`, 문서 평균 273 token → 100% 절단 | 서술을 별도 필드로 | 0.151 → 0.223 |
| 여전히 낮음 | mean pooling에서 공통 수치 문장이 표현을 지배 | `search_text` 신설, 수치 문장 배제 | → **0.583** |

sentence-set Jaccard로 잰 상한이 0.567이었고 실측 0.558로 거의 도달했다.

### 3. CI에서 대표성·일관성 제외 — AUROC 0.553 → 0.856

원안은 대표성·일관성·근거 밀도·수치 일치 4요소였다. 개별 판별력을 재보니:

| 신호 | AUROC | 채택 |
|---|---|---|
| `num_min` 최근접 사례와의 표준화 수치 거리 | **0.851** | 채택 |
| `num_median` | 0.784 | 채택 |
| `decay_inv` 유사도 감쇠 역수 | 0.699 | 채택 |
| `sim_top` 최고 유사도 | 0.697 | 미채택 |
| 대표성 (type purity) | 0.475 | **역방향** |
| 일관성 (cause purity) | **0.365** | **역방향** |

대표성·일관성은 *retrieval confidence*를 재지 *query novelty*를 재지 않는다.
반례: 코퍼스에 없는 `Near-full` 질의가 `Random` 5/5를 끌어와 두 지표 모두 1.00.

```
CI = 0.7·num_min + 0.1·num_median + 0.2·decay_inv
```

수치 정보는 **검색에서는 빼야 하고(signal dilution), 신뢰도 판정에서는 필수**다.
`Near-full`(불량률 0.87)과 `Random`(0.47)은 어휘 공간에서 거의 같고 수치 공간에서 분리된다.

**정직하게 덧붙이면** — leave-one-out 결과 `num_median`(−0.001)과 `decay_inv`(−0.002)의
기여는 거의 없다. `num_min` 단독이 0.853으로 전체 CI(0.856)와 사실상 같다.
현재 CI는 실질적으로 단일 신호 점수다. (`08_ablation.py`가 이 표를 다시 만든다.)

### 4. 기준값을 비용 비대칭으로 다시 고름 — ESCALATE recall 0.588 → 0.750

τ를 균형정확도로 고르면 두 오류를 같은 값으로 친다. 품질 관리에서는 다르다.

| 오류 | 뜻 | 대가 |
|---|---|---|
| FN | 아는 결함을 사람에게 넘김 | 사람 손이 더 듦 |
| FP | **처음 보는 결함을 자동 처리** | **근거 없는 조치안이 현장에 나감** |

dev에서 `FN + c·FP`를 최소화하도록 바꾸고 c를 훑었다.

| 비용비 c | τ | accuracy | AUTO recall | ESC recall | FP | LLM 호출 |
|---|---|---|---|---|---|---|
| 2 (이전) | 0.6023 | 0.821 | 0.892 | 0.588 | 33 | 265 |
| **4 (채택)** | **0.6381** | **0.821** | 0.842 | **0.750** | **20** | **239** |
| 5 | 0.7018 | 0.609 | 0.519 | 0.900 | 8 | 143 |

c=4는 **정확도 손실 없이** 위험한 오류를 33→20건으로 줄이고 LLM 호출도 265→239회로
줄인다. c=5부터는 아는 결함까지 사람에게 넘겨 정확도가 0.609로 무너진다.
`08_ablation.py`가 이 표를 다시 만든다.

---

## 실행

```bash
pip install -r requirements.txt
```

### 데이터 받기

WM-811K는 라이선스가 명확하지 않아 이 저장소에 포함하지 않았다. 직접 받아야 한다.

```bash
# Kaggle: qingyi/wm811k-wafer-map  →  LSWMD.pkl (약 2GB)
python -c "import kagglehub; print(kagglehub.dataset_download('qingyi/wm811k-wafer-map'))"
```

적재에 RAM 4~8GB가 필요하다. 받은 경로를 `--pkl`로 가리키면 복사하지 않고 읽는다.

### 순서대로 실행

```bash
python src/wm811k/01_load.py --pkl "<LSWMD.pkl 경로>"   # 표본 680장 + 기하 특징
python src/wm811k/02_build_corpus.py                    # 사례집 520 + 홀드아웃 160
python src/wm811k/03_embed.py                           # 임베딩 + FAISS 색인
python src/wm811k/04_retrieve.py                        # 검색 데모
python src/wm811k/05_confidence.py --calibrate          # CI 산출 (최초 1회 보정)
python src/wm811k/06_answer.py --mock                   # 라우팅 + 조치안 (API 키 불필요)
python src/wm811k/07_report.py                          # 스코어카드 docx/html
python src/wm811k/08_ablation.py                        # ablation + confusion matrix
```

LLM을 실제로 호출하려면 `ANTHROPIC_API_KEY`를 환경변수로 두고
`python src/wm811k/06_answer.py --eval 20`. 키는 코드에 적지 않는다.

### 데모 대시보드

```bash
streamlit run app.py
```

질의를 고르면 검색 결과·CI·라우팅 판정·근거 수치 비교를 한 화면에서 볼 수 있다.
LLM 은 호출하지 않는다. 01~05 를 먼저 돌려 색인이 있어야 한다.

**CI가 기준을 넘으면 자동 처리**

![AUTO 판정 화면](reports/demo_auto.jpg)

**처음 보는 유형이면 기권하고 사람에게 넘긴다**

![ESCALATE 판정 화면](reports/demo_escalate.jpg)

위 화면의 `Donut`은 사례집에서 뺀 유형이다. 검색은 `Loc`·`Random`을 유사도 0.94~0.98로
자신 있게 끌어오지만 상위 5건 중 정답은 0건이다. CI 0.615가 기준 0.6381을 넘지 못해
ESCALATE로 분류되고, LLM은 호출되지 않는다. **이 한 장면이 이 프로젝트의 주제다.**

개별 검증:

```bash
python src/wm811k/features.py          # 합성 패턴 자가검증 11/11
python src/wm811k/eval_retrieval.py    # 검색 성능 채점
```

---

## 구조

```
src/wm811k/        메인 파이프라인 (01 → 08)
  features.py      웨이퍼맵 → 기하 특징 18종 + 자가검증
  describe.py      수치 → 서술 문장 규칙 (색인과 질의가 공유하는 단일 출처)
src/secom/         기각된 SECOM 시도 (실행 불필요, 판단 근거로 보존)
data/corpus/       사례집 520건
data/eval/         홀드아웃, 정답지, CI 점수, ablation 결과
data/index/        FAISS 색인, manifest, 보정값
reports/           생성된 스코어카드 (docx/html), 패턴 설명 그림
outputs/           사람이 바로 열어보는 사본 (csv/txt)
```

---

## 알려진 한계

1. **ESCALATE recall 0.750** — 비용 비대칭으로 τ를 다시 골라 0.588에서 올렸지만,
   처음 보는 유형의 25%는 여전히 자동 처리로 빠진다. 더 올리려면 c=5 이상이 필요한데
   그 지점에서 정확도가 0.609로 무너진다. CI 자체의 판별력(AUROC 0.856)을 높이지 않으면
   임계값 조정만으로는 여기가 한계다.
2. **인용 유형 일치율 0.688** — 인용 형식 검증은 20건 전부 통과(없는 사례를 지어내지 않음)
   하지만, 인용한 사례의 결함 유형이 실제와 다른 경우가 31%다. 형식과 내용을 분리해 봐야 한다.
3. **자유 입력 질의 취약** — 사용자가 직접 쓴 문장은 유사도 0.714, top-5 전부 오답.
   코퍼스가 서술 문장 23종의 조합이라 어휘 변이에 약하다. query expansion이나
   BM25 결합이 필요한 구간.
4. **검색은 dense 단독** — BM25/리랭커 없음. 3번 한계와 함께 보아야 한다.
5. **의도적으로 쓰지 않은 신호** — 질의 문장의 코퍼스 내 완전일치 여부가 AUROC 0.906으로
   가장 높았으나 쓰지 않았다. 템플릿 기반 합성 코퍼스의 artifact이며 실데이터에서
   성립하지 않는다.

---

## 데이터 출처

| 데이터 | 출처 | 용도 |
|---|---|---|
| WM-811K | MIR Lab / Kaggle `qingyi/wm811k-wafer-map` | 웨이퍼맵과 `failureType` 라벨 |
| SECOM | UCI ML Repository (CC BY 4.0) | 초기 시도, 기각 |

리포트의 공정단계·추정 원인·권장 조치는 **데이터에 없는 도메인 귀속 정보**다.
각 리포트의 `provenance` 필드가 측정값(`measured`)과 귀속값(`attributed`)을 구분해 명시한다.
