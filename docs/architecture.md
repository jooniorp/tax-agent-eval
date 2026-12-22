# 모듈 구조

> 이 문서의 **의존 그래프**(`gen:start`~`gen:end` 사이)만 `uv run python scripts/gen_arch.py`가 자동으로 다시 그린다. 나머지 설명은 손으로 쓴다.
> 새 모듈을 만들면 아래 "모듈별 역할" 표에 한 줄 추가한다 (빠뜨리면 스크립트가 알려 준다).

## 한눈에 보기

코드는 여섯 덩어리다.

1. **툴** (`tools`, `combined_tools`): 에이전트가 호출하는 함수들. 기본 에이전트는 `combined_tools`의 툴 1개(조회·데이터·계산을 한 번에)를 쓰고, `tools`의 단계별 툴 5개는 비교용 변형(`calculator`)이 쓴다.
2. **데이터 소스** (`datasource` + `mock_api.source` + `transactions`): 툴이 데이터를 가져오는 곳. 인터페이스, mock 구현, 본인 거래 내역에서 공제 입력을 만드는 구현으로 나뉜다.
3. **규칙 계산기** (`mock_api.deduction`·`mock_api.rent`·`mock_api.medical`): 카드 소득공제, 월세 세액공제, 의료비 세액공제를 규칙으로 계산한다. 평가의 정답을 만드는 코드이기도 하다.
4. **에이전트** (`agent` + `llm` + `cli`): LangGraph로 만든 모델-툴 루프(`agent`), LLM을 만드는 한 곳(`llm`), 명령줄 진입점(`cli`).
5. **트레이싱** (`tracing`): 실행을 Langfuse로 보낸다. 키가 없으면 꺼져 있다.
6. **평가** (`evaluation.scoring` + `evaluation.runner`): 문항 32개(기본 20 + 원 단위 6 + 길이 스윕 6)를 실제 모델로 돌리고 채점한다. `uv run eval`, 대조군은 `uv run eval --no-calculator`, 통합 툴 에이전트는 `uv run eval --variant combined`, 저장된 결과의 비교는 `uv run eval-compare`, 합성 사용자로 거래 분류를 재는 것은 `uv run sim-eval`, RAG 코퍼스를 만드는 것은 `uv run rag-ingest`, 거래에서 에이전트 답까지 재는 것은 `uv run sim-agent`, 데이터 결함이 집계·계산기에서 멈추는지 재는 것은 `uv run fault-eval`.

에이전트는 `build_agent(source, user_id)`로 만들고(기본은 통합 툴 변형), 어떤 데이터 소스를 쓸지는 호출하는 쪽이 넘긴다(아래 "어떻게 이어지나"). 실행은 `uv run tax-agent "질문" --user user_a`다. 실제 모델(`claude-haiku-5-5`)로 문항 1을 1회 돌려 `compute_deduction` 한 번에 5,300,000원(530만 원)이 나오는 것을 확인했다(2026-11-18, 토큰 입력/출력 2,433/968, 약 $0.0007, 7.5초. 처음 단계별 툴로 확인한 2026-11-07 값은 툴 3개, 4,095/942, 약 $0.0009, 6.8초). 1회 관찰이라 정확도 수치는 아니다. 테스트는 가짜 모델로 연결만 검증한다. 평가는 `uv run eval`이 `evals/dataset.jsonl`의 32문항을 실제 모델로 돌린다(아래 "평가 흐름").

## 의존 그래프

화살표 `A --> B`는 "A가 B를 import한다"는 뜻이다. 테스트와 `evals/`는 포함하지 않는다.

<!-- gen:start -->
```mermaid
graph LR
  tax_agent_agent["agent"]
  tax_agent_classify["classify"]
  tax_agent_cli["cli"]
  tax_agent_combined_tools["combined_tools"]
  tax_agent_datasource["datasource"]
  tax_agent_faults["faults"]
  tax_agent_llm["llm"]
  tax_agent_rules["rules"]
  tax_agent_simulation["simulation"]
  tax_agent_tools["tools"]
  tax_agent_tracing["tracing"]
  tax_agent_transactions["transactions"]
  tax_agent_validate["validate"]
  subgraph pkg_evaluation["evaluation/"]
    tax_agent_evaluation_classify_eval["classify_eval"]
    tax_agent_evaluation_compare["compare"]
    tax_agent_evaluation_fault_agent["fault_agent"]
    tax_agent_evaluation_fault_eval["fault_eval"]
    tax_agent_evaluation_judge["judge"]
    tax_agent_evaluation_runner["runner"]
    tax_agent_evaluation_scoring["scoring"]
    tax_agent_evaluation_sim_agent["sim_agent"]
    tax_agent_evaluation_timing["timing"]
  end
  subgraph pkg_mock_api["mock_api/"]
    tax_agent_mock_api_deduction["deduction"]
    tax_agent_mock_api_medical["medical"]
    tax_agent_mock_api_rent["rent"]
    tax_agent_mock_api_source["source"]
  end
  subgraph pkg_rag["rag/"]
    tax_agent_rag_corpus["corpus"]
  end
  tax_agent_agent --> tax_agent_combined_tools
  tax_agent_agent --> tax_agent_datasource
  tax_agent_agent --> tax_agent_llm
  tax_agent_agent --> tax_agent_rules
  tax_agent_agent --> tax_agent_tools
  tax_agent_classify --> tax_agent_llm
  tax_agent_classify --> tax_agent_transactions
  tax_agent_cli --> tax_agent_agent
  tax_agent_cli --> tax_agent_llm
  tax_agent_cli --> tax_agent_mock_api_source
  tax_agent_cli --> tax_agent_tracing
  tax_agent_combined_tools --> tax_agent_datasource
  tax_agent_combined_tools --> tax_agent_mock_api_deduction
  tax_agent_combined_tools --> tax_agent_mock_api_medical
  tax_agent_combined_tools --> tax_agent_mock_api_rent
  tax_agent_datasource --> tax_agent_mock_api_deduction
  tax_agent_datasource --> tax_agent_mock_api_medical
  tax_agent_datasource --> tax_agent_mock_api_rent
  tax_agent_evaluation_classify_eval --> tax_agent_classify
  tax_agent_evaluation_classify_eval --> tax_agent_llm
  tax_agent_evaluation_classify_eval --> tax_agent_mock_api_deduction
  tax_agent_evaluation_classify_eval --> tax_agent_mock_api_medical
  tax_agent_evaluation_classify_eval --> tax_agent_mock_api_rent
  tax_agent_evaluation_classify_eval --> tax_agent_simulation
  tax_agent_evaluation_classify_eval --> tax_agent_transactions
  tax_agent_evaluation_compare --> tax_agent_agent
  tax_agent_evaluation_compare --> tax_agent_evaluation_scoring
  tax_agent_evaluation_compare --> tax_agent_llm
  tax_agent_evaluation_fault_agent --> tax_agent_agent
  tax_agent_evaluation_fault_agent --> tax_agent_evaluation_classify_eval
  tax_agent_evaluation_fault_agent --> tax_agent_evaluation_fault_eval
  tax_agent_evaluation_fault_agent --> tax_agent_evaluation_runner
  tax_agent_evaluation_fault_agent --> tax_agent_evaluation_scoring
  tax_agent_evaluation_fault_agent --> tax_agent_evaluation_sim_agent
  tax_agent_evaluation_fault_agent --> tax_agent_faults
  tax_agent_evaluation_fault_agent --> tax_agent_llm
  tax_agent_evaluation_fault_agent --> tax_agent_simulation
  tax_agent_evaluation_fault_agent --> tax_agent_transactions
  tax_agent_evaluation_fault_agent --> tax_agent_validate
  tax_agent_evaluation_fault_eval --> tax_agent_evaluation_classify_eval
  tax_agent_evaluation_fault_eval --> tax_agent_faults
  tax_agent_evaluation_fault_eval --> tax_agent_simulation
  tax_agent_evaluation_fault_eval --> tax_agent_transactions
  tax_agent_evaluation_fault_eval --> tax_agent_validate
  tax_agent_evaluation_judge --> tax_agent_evaluation_compare
  tax_agent_evaluation_judge --> tax_agent_evaluation_scoring
  tax_agent_evaluation_judge --> tax_agent_llm
  tax_agent_evaluation_runner --> tax_agent_agent
  tax_agent_evaluation_runner --> tax_agent_evaluation_judge
  tax_agent_evaluation_runner --> tax_agent_evaluation_scoring
  tax_agent_evaluation_runner --> tax_agent_evaluation_timing
  tax_agent_evaluation_runner --> tax_agent_llm
  tax_agent_evaluation_runner --> tax_agent_mock_api_source
  tax_agent_evaluation_runner --> tax_agent_tracing
  tax_agent_evaluation_sim_agent --> tax_agent_agent
  tax_agent_evaluation_sim_agent --> tax_agent_classify
  tax_agent_evaluation_sim_agent --> tax_agent_evaluation_classify_eval
  tax_agent_evaluation_sim_agent --> tax_agent_evaluation_runner
  tax_agent_evaluation_sim_agent --> tax_agent_evaluation_scoring
  tax_agent_evaluation_sim_agent --> tax_agent_llm
  tax_agent_evaluation_sim_agent --> tax_agent_simulation
  tax_agent_evaluation_sim_agent --> tax_agent_transactions
  tax_agent_faults --> tax_agent_transactions
  tax_agent_mock_api_source --> tax_agent_datasource
  tax_agent_mock_api_source --> tax_agent_mock_api_deduction
  tax_agent_mock_api_source --> tax_agent_mock_api_medical
  tax_agent_mock_api_source --> tax_agent_mock_api_rent
  tax_agent_simulation --> tax_agent_datasource
  tax_agent_simulation --> tax_agent_transactions
  tax_agent_tools --> tax_agent_datasource
  tax_agent_tools --> tax_agent_mock_api_deduction
  tax_agent_tools --> tax_agent_mock_api_medical
  tax_agent_tools --> tax_agent_mock_api_rent
  tax_agent_transactions --> tax_agent_datasource
  tax_agent_transactions --> tax_agent_mock_api_deduction
  tax_agent_transactions --> tax_agent_mock_api_medical
  tax_agent_transactions --> tax_agent_mock_api_rent
  tax_agent_validate --> tax_agent_transactions
```
<!-- gen:end -->

## 모듈별 역할

| 모듈 | 역할 | 상태 |
|---|---|---|
| `tools` | 에이전트가 부르는 함수 5개(`get_user_profile`, `get_card_spending`, `get_rent_payments`, `get_medical_expenses`, `calc_deduction`)를 `build_tools(source)`로 만든다. 데이터 소스는 인자로 받는다 | 구현됨 |
| `combined_tools` | `build_combined_tools(source, warn=False)`: 툴 하나 `compute_deduction(user_id, item, gross_salary=None, homeless_household_head=None)`. 프로필 조회·데이터 조회·규칙 계산을 코드 안에서 다 하고 금액과 계산에 쓴 값(`inputs`)을 돌려준다. `warn=True`이고 소스에 `data_warnings`가 있으면 비어 있지 않을 때만 결과에 `data_warnings`를 덧붙이고 툴 설명에도 그 말을 넣는다(없는 소스는 그대로). 총급여나 무주택 여부가 프로필에 없으면 `missing` 목록을 돌려줘서 에이전트가 되묻게 한다. 모델 호출을 줄이려는 변형(단계별 툴은 최소 3번, 이쪽은 2번)이고, 대신 모델이 숫자를 한 툴에서 다른 툴로 옮기는 일이 없어져 "숫자가 중간에 바뀌는" 실패는 재지 못한다 | 구현됨 |
| `transactions` | 본인 거래 내역으로 만드는 데이터 소스. `Transaction`(날짜·금액·가맹점·결제수단·분류), 연도별 합산(`card_spending`, `rent_payments`, `medical_expenses`), 분류가 안 된 거래 목록(`unclassified`), `TransactionDataSource`(`DataSource` 구현). 거래가 어디서 오든(카드사·은행 내보내기 파일, 나중에 API) 어댑터가 `Transaction`만 만들면 뒤는 같다. 분류 안 된 거래와 공제 제외 거래는 어디에도 세지 않는다(추측으로 분류하면 공제액이 조용히 바뀐다). 취소는 음수로 같은 칸을 줄인다. 아직 없는 것: 의료비를 카드로 낸 경우의 카드 중복 적용 여부, 기부금(계산기 없음), 파일 어댑터와 가맹점 분류. 테스트는 가상 거래만 쓴다 | 구현됨 (가상 거래로 검증, 실데이터 미사용) |
| `simulation` | 합성 사용자. `simulate_user(seed)`가 가상 사용자의 총급여·무주택 여부와 1년치 거래(가맹점 이름은 지어낸 것)를 **정답 분류와 함께** 만든다. `SimUser.unlabeled()`는 내보내기 파일처럼 분류를 지운 거래다. `obscure_rate`는 특수 분류(의료·교통·전통시장·문화·제외·월세) 중 가맹점 이름만으로는 알 수 없는 것("봄날 건강센터")의 비율이다. 단순화: 의료비는 전부 본인분, 의료비는 카드 사용액으로 중복 계산하지 않음, 제외 업종은 상식 기준이라 국세청 책자 대조가 필요함 | 구현됨 |
| `classify` | 거래 분류기. 분류기는 거래 목록을 받아 분류를 채워 돌려주는 함수다. `classify_rules`는 가맹점 이름의 키워드로 정하는 기준선(키워드가 없으면 카드·현금영수증은 일반, 이체는 분류 안 됨)이고, `LLMClassifier`는 서로 다른 (가맹점, 결제수단)마다 한 번 모델에게 묻고 기억한다. 답은 **줄 번호를 키로** 받는다(위치로 받으면 모델이 한 줄만 빼도 뒤가 전부 밀린다). 없거나 이상한 답은 분류 안 됨이다 | 구현됨 |
| `evaluation.classify_eval` | `uv run sim-eval [--classifier rules|llm] [--users 50] [--obscure 0.15]`: 합성 사용자들의 거래를 분류기에 넣어 분류 정확도(분류별 재현율, 가장 많이 틀린 쌍)와, 틀린 분류가 카드 공제·월세·의료비 공제액에 주는 오차(원)를 잰다. 모델은 `--classifier llm`일 때만 부르고 실행 전에 예상 비용을 출력한다 | 구현됨 |
| `faults` | 데이터 결함 주입. `inject(fault, rows, topic, year, rng)`가 한 사용자의 거래 내역에 결함 **한 건**(행 누락, 중복 결제, 천원 단위 오기, 반영 안 된 환불, 전년도 행 혼입)을 넣어 돌려주고, 넣을 행이 없으면 None이다. 결함은 해당 주제(카드·월세·의료비) 계산기에 들어가는 행에만 넣고, 분류는 참값 그대로 둔다. 결함의 종류와 크기는 우리가 정한 것이라 실제 발생률을 말하지 않는다 | 구현됨 |
| `validate` | 거래 행 검사. `check_rows(rows, year)`가 집계 전에 사람이 행을 보면 알아챌 것을 경고(`Flag`)로 돌려준다. 검사 4개: 같은 결제가 두 번(`duplicate`, 두 번째부터), 귀속연도 밖 행(`out_of_year`, 집계는 말없이 버린다), 같은 사용자·같은 분류의 중앙값과 100배 넘게 다른 금액(`amount_outlier`, 분류에 5행 이상 필요), 매달 같은 날 반복되는 결제(같은 분류·금액·결제수단, 6개월 이상)에서 첫 달과 마지막 달 사이에 빠진 달(`recurring_gap`). 경고만 하고 행도 공제액도 바꾸지 않는다. `describe(flag, year)`는 경고를 한 문장으로, `topic_flags(rows, year, topic)`은 그 주제(카드·월세·의료비)의 행에 대한 경고만 돌려주고, `CheckedDataSource`는 `TransactionDataSource`와 숫자가 같되 `data_warnings(user_id, item, year)`로 그 경고를 덧붙여 준다(에이전트 변형 `checked`의 데이터 소스. 행을 버리거나 고치는 반응은 버렸다: 반복 결제가 실제 두 번 결제일 수 있다). 반복되지 않는 행의 누락과, 내보내지 않은 취소는 행만 봐서는 알 수 없다 | 구현됨 |
| `evaluation.fault_eval` | `uv run fault-eval [--users 50] [--faults ...] [--topics ...]`: 결함 한 건이 **집계(계산기 입력이 바뀌었나) → 계산기 규칙(공제액이 바뀌었나)** 중 어디서 멈추는지, 공제액까지 간 경우의 오차(원), 그 결함용 `validate` 검사가 깨끗한 내보내기에 없던 경고를 냈는지(감지)를 잰다. 깨끗한 내보내기에서 나는 경고는 오탐으로 따로 센다. 모델 호출이 없어 비용이 0이다. 결함 있는 내보내기를 만드는 `faulty_export`는 `fault_agent`도 쓴다 | 구현됨 |
| `evaluation.fault_agent` | `uv run fault-agent [--users 20] [--faults ...] [--model ID] [--variant combined|calculator|no_calculator|checked] [--false-alarm-users N] [--max-estimated-cost USD]`: 결함 사슬의 마지막 층. `fault_eval`에서 **공제액까지 간 사례만** 결함 있는 내보내기(`TransactionDataSource`)를 데이터로 준 기본 에이전트에게 묻는다(흡수된 사례는 툴이 참값을 주므로 `sim_agent`의 깨끗한 데이터 사례와 같아 묻지 않는다). 질문마다 T(참값)·C(결함이 반영된 툴 값)·A(답한 금액)를 비교해, 에이전트가 결함을 **그대로 전했는지**(A=C), 결함에도 맞았는지(A=T), 둘 다 아닌지를 센다. 에이전트는 합계만 보고 `validate`의 경고를 받지 않으므로, 경고가 있었던 사례 중 몇 건을 그대로 전했는지만 따로 센다. `--variant checked`(통합 툴이 `data_warnings`를 돌려주고 프롬프트가 그 경고를 어떻게 다룰지 말한다)이면 경고를 받은 질문에서 답이 데이터가 이상하다고 말하는지(`scoring.says_data_problem`, 키워드 판정)와, 깨끗한 내보내기인데 오탐 경고가 붙은 질문(`false_alarm_questions`)에서 참값을 답하면서 쓸데없이 경고하지 않는지를 센다. 다른 변형도 같은 열을 내고 거기서는 키워드 판정의 기준선(대조군)이 된다. `--variant no_calculator`(계산기 없이 에이전트가 합계로 직접 계산)와 `--model`로 같은 사례를 변형·모델별로 다시 물을 수 있고, 사례는 변형·모델과 무관하게 같다. 질문 1개 묻는 코드는 `sim_agent.ask_case`를 쓴다. 모델 호출이 있어 실행 전에 공제액까지 간 사례 수와 예상 비용을 출력하고, `--max-estimated-cost`를 넘으면 호출 없이 종료(상태 2)한다 | 구현됨 |
| `evaluation.sim_agent` | `uv run sim-agent [--classifier rules|llm] [--users 20]`: 합성 사용자의 거래를 분류기로 라벨링하고 `TransactionDataSource`로 기본 에이전트에 붙여 카드·월세·의료비를 묻는다. 질문마다 T(정답 공제액), C(분류된 거래로 계산한 툴 값), A(에이전트가 답한 금액)를 비교해 오류를 층별로 가른다(분류 오류 = C와 T, 에이전트 오류 = A와 C). 사용자 정보는 프로필에 있어 되묻는 일이 없어야 한다. 모델은 에이전트 질문마다 부르고 실행 전에 예상 비용을 출력한다 | 구현됨 |
| `evaluation.judge` | LLM-as-a-judge. `Judge`는 질문·정답 설명·최종 답변을 판정 모델에 주고 `{"correct": bool, "reason": ...}`를 받는다(깨진 응답은 판정 없음). `uv run eval-judge`는 판정 모델을 정규식과 비교해 잰다. A: 정답이 정해진 합성 사례(맞는 답의 금액 표기 바꾸기, 금액을 조금 틀리게 바꾸기, 다른 질문의 답 가져오기), B: 저장된 실제 답변에서 판정이 얼마나 어긋나는지와 어긋난 사례 목록. 판정 모델 기본은 답변 모델과 다른 `openai:gpt-6.2-sol`. `evaluation.runner`는 `--judge MODEL`일 때 정규식이 정답 불일치로 본 답변에만 이 판정을 불러 의견을 남긴다(합격 여부는 그대로) | 구현됨 |
| `rag.corpus` | RAG 평가의 코퍼스. `uv run rag-ingest`가 `docs/sources/`의 국세청 책자 PDF 두 개(신고안내 418쪽, 월세액 79쪽)를 쪽 단위 텍스트로 읽어 `data/corpus/pages.jsonl`(git 제외)에 쓴다. `Page`는 `pdf_page`(PDF 안의 위치, 1부터)와 `printed_page`(쪽에 인쇄된 번호, 표지·머리말·빈 쪽은 None)를 같이 가진다. 골드셋은 사람이 책자를 펴서 찾는 `printed_page`로 정답을 적고 `pdf_page`는 파일에서 찾는 용도다. `clean`(비표준 공백·깨진 글리프 제거), `split_header`(첫 4줄 안의 쪽번호 줄과 그 위의 러닝 헤더를 본문에서 뺀다. 번호는 `133`, `•• 35`, `34 ••` 형태), `is_readable`(글자가 깨진 표지 감지), `page_offset`(PDF 쪽 - 인쇄 쪽의 일정한 차이를 검증, 어긋난 쪽 목록). 텍스트 추출은 `pypdf` | 구현됨 |
| `datasource` | `DataSource` 인터페이스(Protocol)와 `UserProfile`. 툴과 데이터 출처 사이의 경계 | 구현됨 |
| `mock_api.source` | `MockDataSource`: 가상 사용자 29명(`user_a`\~`user_y`, `user_sw1`\~`user_sw6`)의 프로필·카드 사용액·월세·의료비. 사용자마다 평가 문항 하나를 위해 만들었다. 실연동 때 이 자리에 다른 구현이 들어온다 | 구현됨 (사용자 29명) |
| `mock_api.deduction` | `calc_card_deduction`: 카드 소득공제를 규칙으로 계산한다. `calc_deduction` 툴의 실체이자 평가의 정답 생성기. 국세청 2025 귀속 책자 133쪽 ⑥·136~138쪽 기준. 문턱 차감 순서와 한도 정보(`base_limit`, `extra_deduction`)까지 돌려준다 | 구현됨 (카드) |
| `mock_api.rent` | `calc_rent_credit`: 월세 세액공제. 총급여 8천만원 초과 또는 무주택 세대주가 아니면 대상 아님(`eligible=false`와 `reason`), 5,500만원 이하 17%·초과 15%, 월세 연 1,000만원 한도. 책자 202~203쪽 기준 | 구현됨 |
| `mock_api.medical` | `calc_medical_credit`: 의료비 세액공제. 총급여 3% 문턱을 '그 외 부양가족'(700만원 한도) 의료비부터 차감하고, 보험금으로 돌려받은 금액은 뺀다. 책자 173·176쪽 기준. 난임시술비·미숙아 구분은 범위 밖 | 구현됨 |
| `evaluation.scoring` | 채점 순수 함수. 금액 표기 정규화(`5,300,000원`·`530만 원`·`167만 8,011원`), 데이터 이상을 말했는지(`says_data_problem`, 키워드) · 정답 일치(금액·0원·대상 아님·여러 금액·지원 안 함·사용자 없음)와 규칙 검사 11종(`tool_called`, `args_relayed`, `answer_uses_tool_amount`, `asks_question` …), 문항별 점수. 데이터셋은 단계별 에이전트 기준으로 쓰여 있어서, `specs_for(specs, variant)`가 대조군은 계산기 전용 검사를 빼고 통합 툴 에이전트는 검사를 `compute_deduction`용으로 바꾼다(프로필 조회·순서·숫자 전달 검사는 뺀다). 모델을 부르지 않아 단위 테스트가 된다 | 구현됨 |
| `evaluation.runner` | `uv run eval [--variant calculator|no_calculator|combined] [--no-calculator] [--group basic|exact|sweep]`: 데이터셋을 읽어 문항마다 에이전트를 만들고(다중 턴 지원) 실행·채점하고, 실행 전에 예상 비용을 출력하며, 결과를 `evals/results/<시각>.json`에 저장한다. 문항마다 Langfuse trace `eval-<id>`가 생기고, 추론 토큰·모델 호출 수·모델 시간도 함께 저장한다 | 구현됨 |
| `evaluation.timing` | `CallTimer`: LangChain 콜백으로 모델 호출 하나하나의 시간과 툴 호출 시간을 따로 잰다. 계산기를 부르는 왕복(모델 호출 추가)과 모델이 생각하는 시간을 가르기 위한 것이다 | 구현됨 |
| `evaluation.compare` | `uv run eval-compare [--since …] [--group …] [--raw]`: 저장된 결과를 모델·그룹별로 모아 계산기 에이전트를 기준으로 대조군·통합 툴 에이전트의 토큰·추론 토큰·모델 호출 수·시간·비용 변화율과 주제별 변화율을 보여 준다. 문항별 평균의 합이라 "그룹을 한 번 돌린 값"이다. 기본으로 저장된 최종 답변을 현재의 정답 일치 규칙으로 다시 판정한다(채점 정규식을 고친 뒤 옛 결과가 틀린 판정으로 남지 않게). 바뀐 판정은 출력 첫 줄에 나오고 `--raw`는 저장된 판정을 그대로 쓴다. 툴 호출 규칙 검사는 기록이 없어 다시 돌리지 않는다 | 구현됨 |
| `agent` | `build_agent(source, user_id, model, variant="calculator")`: 모델 노드와 툴 노드가 도는 LangGraph 그래프를 만든다. `variant`는 넷 중 하나다. `calculator`는 단계별 툴과 계산기, `no_calculator`는 계산기 툴을 빼고 규칙을 프롬프트에 텍스트로 주는 대조군, `combined`는 `compute_deduction` 툴 하나다. `checked`는 그 툴이 소스의 `data_warnings`(행 검사가 그 주제의 행에서 알아챈 것)도 돌려주고 프롬프트에 그 경고를 다루는 규칙이 하나 더 있는 변형이다(기본 프롬프트는 그대로 둬서 eval 숫자가 재현된다). `ask(agent, question)`은 질문 하나를 실행하고 메시지 전체를 돌려준다. 한 질문당 최대 12 스텝. `history`로 후속 질문을 이어 갈 수 있고(되묻기 문항), `token_totals()`와 `reasoning_tokens()`도 여기 있다 | 구현됨 (평가셋 32문항으로 확인) |
| `llm` | `get_model()`: LLM을 만드는 유일한 곳. 모델 이름은 인자 → 환경변수 `TAX_AGENT_MODEL` → 기본값 `claude-haiku-5-5` 순으로 정한다. `estimate_cost_usd()`와 가격표도 여기 있다 | 구현됨 |
| `rules` | 세 공제의 규칙을 영어 텍스트(`RULES_TEXT`)로 적은 것. 대조군 프롬프트에만 쓰인다. 숫자와 반올림 규칙이 계산기와 같은지 `tests/test_rules.py`가 지킨다 | 구현됨 |
| `cli` | `tax-agent` 명령. `MockDataSource`를 골라 `build_agent`에 넘기고, 질문 하나를 실행해 툴 호출 순서·답변·소요 시간·토큰·추정 비용을 출력한다 | 구현됨 (실제 모델로 문항 1을 1회 확인) |
| `tracing` | `trace()`가 Langfuse 콜백 핸들러를 만들어 `ask(callbacks=...)`로 넘기게 하고, `flush()`가 종료 전에 전송한다. `LANGFUSE_PUBLIC_KEY`·`LANGFUSE_SECRET_KEY`가 둘 다 있을 때만 켜지고, 아니면 아무것도 import하지 않는다. `agent`는 이 모듈을 모른다. Anthropic SDK가 따로 내보내는 중복 스팬은 걸러 낸다(안 걸러 내면 비용·토큰이 2배로 잡힌다) | 구현됨 (Langfuse API 조회로 확인) |

## 마일스톤 13 시험대: `aihf_eval/` (별도 패키지, 위의 import 그래프에 없다)
`src/tax_agent`와 의존 관계가 없는 독립 패키지다. 평가 대상(ai-hedge-fund)이 Python 3.11 이상이라 3.10 세금 에이전트와 환경을 나눴고, 대상의 가상환경에서 `AIHF_DIR`로 대상 체크아웃을 `sys.path`에 올려 쓴다. `synthetic.py`는 대상의 `DataClient` 프로토콜을 구현한 가상 회사 데이터, `truth.py`는 대상의 정의를 독립적으로 다시 계산한 정답이다. `faults.py`의 `FaultyDataClient`는 깨끗한 세계를 감싸 한 행(또는 한 기록)을 망가뜨리는 래퍼(단위 오류·누락·공시 전 행·장애 삼킴·앞당긴 공시일)이고, `fault_eval.py`가 결함 하나를 수집 → `build_snapshot` → LLM이 읽는 글(층1), 수집 → PEAD 신호(층2)로 따라가며 계약 위반·미래 누수·신호 변화를 센다(`python -m aihf_eval.fault_eval`). `env.py`는 대상을 부르기 전에 3.11과 UTF-8 모드를 확인하고 임시 홈·키 변수 제거로 격리한다. 의존 방향은 `fault_eval → faults, synthetic, truth, env`이고 `truth`는 대상 코드를 부르지 않는다(대상의 정의를 따로 다시 계산한 정답이라서). `validate.py`는 수집 층이 돌려준 것만 보는 행 검사 8개(공시 전 행, 낡음, 빠진 분기, 단위 점프, 새 결측, 라벨과 숫자의 불일치 등)이고 `fault_eval`이 감지·조용한 오류·오탐을 센다. `llm_eval.py`는 대상의 `BuffettAgent`를 진짜 코드 경로로 돌리되 모델만 우리 어댑터(`ClaudeClient`, 대상의 `LLMClient` 프로토콜을 `claude-haiku-5-5`로 구현, 토큰 집계와 비용 상한)로 바꿔, 사례마다 깨끗한 글 2번과 결함 글 1번의 답을 비교한다(`python -m aihf_eval.llm_eval`, 호출 전에 예상 비용을 출력하고 `--dry-run`은 호출하지 않는다). API 키는 이 저장소의 `.env`에서만 읽고 대상 코드에는 환경변수로 넘기지 않는다. 의존 방향은 `llm_eval → fault_eval, faults, synthetic, env`이다.

**펀드 백테스트(마일스톤 14)**: `market.py`의 `MarketClient`가 가상 회사에 가상 일봉과 가상 지수를 붙이고(재무와 무관한 난수), `guard.py`의 `GuardedDataClient`가 `validate.py`의 경고에 따라 행을 숨기거나(`block`) 경고가 가리킨 부분만 뺀다(`repair`). `fund_eval.py`는 이들을 `가상 회사 → 주가 → 결함 → 검사기 → 대상의 backtest_fund` 순서로 겹쳐 대상의 예제 펀드를 돌리고, 깨끗한 실행과의 거리를 의견·확신·비중·장부·주문·평가액에서 잰다. 모델 답은 백테스트 전에 한 번만 받아 `AnswerStore`에 저장하고, 백테스트는 저장된 답만 읽는다. 대조군은 `AskedAgain`이 결함이 글을 바꾼 자리에서만 두 번째 답을 쓰게 해서 만든다. 의존 방향은 `fund_eval → guard, market, faults, llm_eval, synthetic, env`, `guard → validate`이다.

## 에이전트 그래프 (`agent.py`)

```mermaid
graph LR
  START --> model
  model -->|툴 호출이 있으면| tools
  tools --> model
  model -->|툴 호출이 없으면| END
```

`model`이 툴을 부르면 `tools`가 실행하고 그 결과를 들고 다시 `model`로 돌아온다. 툴 호출 없이 답이 나오면 끝난다. 툴이 예외를 던져도 실행이 죽지 않고 오류 메시지가 `model`에게 전달된다. 이 그림은 손으로 그렸으므로 `agent.py`의 그래프를 바꾸면 같이 고친다.

## 데이터 흐름: 평가 문항 1 (사용자 `user_a`, "카드 소득공제 얼마나 받아?")

기본 에이전트(통합 툴)는 `compute_deduction("user_a", "card")` 한 번을 부르고, 그 안에서 아래 세 단계가 코드로 이어진다. 모델 호출은 툴 요청과 결과 설명 2번이다. 단계별 변형(`calculator`)은 모델이 아래 세 단계를 직접 차례로 부른다.

1. `get_user_profile("user_a")` → 총급여 68,000,000원
2. `get_card_spending("user_a", 2025)` → 신용·체크·현금영수증·전통시장·대중교통·문화체육, 6개 카테고리(서로 겹치지 않음)
3. `calc_deduction("card", 총급여, 사용액)` → 공제액 5,300,000원 (530만원)

LLM은 어떤 툴을 언제 부를지 판단하고 결과를 설명할 뿐, 금액은 계산하지 않는다 (`decisions.md` 2026-10-28). 단계별 툴 3개가 맞게 동작하는지는 `tests/test_tools.py`가, 통합 툴이 같은 금액을 돌려주는지는 `tests/test_combined_tools.py`가, 에이전트 그래프가 호출을 실제로 연결해 주는지는 `tests/test_agent.py`(가짜 모델)가 확인한다. **실제 모델이 이 순서를 스스로 따르는지**는 테스트가 아니라 블록 B의 실행과 이후 평가셋이 확인한다.

## 평가 흐름 (`uv run eval`)

1. `evals/dataset.jsonl`에서 문항을 읽는다. 문항은 사용자, 질문(1~2턴), 기대 정답, 규칙 검사 목록으로 이루어진다.
2. 실행 전에 예상 비용을 출력한다.
3. 문항마다 그 사용자용 에이전트를 만들어 질문을 차례로 던진다(`ask`, 후속 질문은 `history`로 이어 감). 실행은 Langfuse trace `eval-<id>`로 남는다.
4. `scoring`이 메시지 기록을 두 가지로 채점한다. **정답 일치**: 최종 답변이 기대 금액(또는 "0원", "대상 아님")을 말하는가. **규칙**: 툴 호출 순서, 계산기에 넘긴 숫자가 데이터 툴 결과와 같은가, 답변 금액이 계산기 결과와 같은가, 되묻기 문항에서 필요한 정보를 받기 전에 계산하거나 공제액을 말하지 않았는가(이미 조회한 데이터를 되풀이하는 것은 허용). 두 방식을 모두 통과해야 문항 통과다.
5. 요약(정답 일치·규칙·전체 통과, 토큰, 시간, 추정 비용)을 출력하고 결과를 JSON으로 저장한다.

기대 정답은 데이터셋에 손으로 적어 두고, `tests/test_eval_dataset.py`가 계산기 결과와 같은지 매번 확인한다. 정답과 계산기가 어긋나면 테스트가 깨진다.

**통합 툴 에이전트** (`--variant combined`): `build_agent(..., variant="combined")`는 툴을 `compute_deduction` 하나만 주고 같은 행동 규칙(되묻기, 대상 아님, 숫자 지어내지 않기)을 프롬프트에 적는다. 단계별 에이전트가 프로필→데이터→계산기로 모델을 세 번 이상 부르는 것을 두 번(툴 요청, 결과 설명)으로 줄이는 변형이다. 채점은 같은 정답 일치에 검사를 바꿔 적용한다: "프로필을 조회했는가"는 "`compute_deduction`을 불렀는가"로, "계산기를 아직 안 불렀는가"는 "금액이 든 계산 결과를 아직 안 받았는가"(`no_deduction_result`)로 바뀌고, 호출 순서와 숫자 전달 검사는 단계가 없어 뺀다.

**대조군** (`--no-calculator`): `build_agent(..., variant="no_calculator")`로 같은 에이전트에서 `calc_deduction`만 빼고 같은 행동 규칙에 세 공제의 규칙 텍스트(`rules`)를 더한다. 모델이 규칙을 알아도 직접 계산하면 틀리는지를 재는 용도다. 채점은 같은 정답 일치에 계산기 전용이 아닌 규칙 검사만 적용한다. 문항은 `basic`(20)과 `exact`(원 단위 6) 그룹으로 나뉘어 `--group`으로 따로 돌릴 수 있고, 요약에도 그룹별로 나온다.

## 의존 방향과 규칙

- 방향은 `tools` → `datasource` ← `mock_api.source`다. `tools`는 `MockDataSource`를 import하지 않는다.

### `tools`와 데이터 소스는 어떻게 이어지나

연결은 import가 아니라 **호출하는 쪽이 객체를 인자로 넘기는 것**으로 이루어진다.

1. **자리 선언 (`tools.py`)**: `build_tools(source: DataSource)`는 `source` 자리에 올 것의 모양(메서드 `get_user_profile`, `get_card_spending`)만 적어 둔다. `DataSource`는 그 자리의 라벨이지, `tools`가 무언가를 넣는 것이 아니다.
2. **구현 선택 (호출하는 쪽)**: 어떤 구현을 쓸지는 호출부가 정해 `build_tools(MockDataSource())`처럼 넘긴다. 실제 실행의 호출부는 `cli.py`(`build_agent(MockDataSource(), ...)`)이고, 테스트들도 각자 구현을 골라 넘긴다. `build_agent(source, ...)`도 같은 방식으로 `source`를 받아 `build_tools`에 넘기므로, 에이전트도 데이터 출처를 모른다. `MockDataSource`가 코드에 등장하는 곳은 호출부와 `mock_api.source` 자신뿐이다.
3. **실제 연결 (실행할 때)**: `tools`가 `source.get_card_spending(...)`을 부르면, 넘어온 객체에서 이름이 같은 메서드가 실행된다. `MockDataSource`는 `DataSource`를 상속하지 않고, 메서드 이름과 인자가 같다는 것만으로 연결된다 (덕 타이핑).
4. **`DataSource`(Protocol)의 역할**: 실행할 때는 아무것도 검사하지 않는 규격서다. Pylance 같은 타입 검사기가 편집 중에 모양이 안 맞는 객체를 짚어 주고, 읽는 사람에게 "소스를 바꾸려면 이 메서드 두 개를 만들면 된다"를 알려 준다. 메서드가 없는 객체를 넘기면 `build_tools` 호출 때가 아니라 그 메서드를 실제로 부르는 순간 `AttributeError`가 난다.

`mock_api.source`는 `UserProfile` 타입을 쓰려고 `datasource`를 import하지만, "`MockDataSource`는 `DataSource`다"라는 선언(상속이나 등록)은 어디에도 없다.

### 규칙과 한계

- 실연동으로 바꿀 때는 같은 이름의 메서드를 가진 새 클래스를 만들고 호출부를 `build_tools(RealDataSource())`로 바꾸면 `tools`는 그대로다 (`decisions.md` 2026-10-28).
- **알려진 어긋남**: `datasource`와 `tools`가 `mock_api`의 계산기(`deduction`·`rent`·`medical`)를 import한다. 계산기와 그 입력 타입은 데이터가 아니라 규칙이라 실연동 후에도 남는데, 폴더 이름이 `mock_api/`라 어색하다. 실연동 전에 `mock_api/` 밖으로 옮기는 것이 후보이고, 아직 옮기지 않았다.
- 이 경계를 강제하는 타입 검사기는 없다. `tests/test_tools.py`의 가짜 소스 테스트가 지킨다.

## 설계 결정
전체 기록은 [`docs/decisions.md`](decisions.md)에 있다. 시간 순으로 "왜 그렇게 했는가"를 잇은 이력은 [`docs/devlog.md`](devlog.md), 겪은 문제와 고친 방법은 [`docs/troubleshooting.md`](troubleshooting.md)에 있다.

1. **공제액은 LLM이 아니라 코드가 계산한다.** 처음에는 "LLM은 다단계 산술(25% 문턱 이월, 한도 비교)에서 틀리기 쉽다"고 가정했다. 계산기 없는 대조군은 대부분 맞혔지만(240회 중 235회) 틀린 5회는 모두 대조군이었다. 그래서 계산기를 쓰는 이유는 ① 정확도(약한 근거: 5/240 대 0/240, 독립 표본이 아니다) ② 계산이 코드여야 정답이 결정적이라 평가와 회귀 테스트의 기준이 된다 ③ 계산기의 입력과 결과가 trace에 남아 틀렸을 때 "툴 선택 / 계산 / 설명" 중 어디가 문제인지 가른다 ④ 계산이 길수록 토큰과 시간이 적다(카드). 반대로 짧은 계산(월세·의료비)에서는 계산기를 부르는 왕복 때문에 오히려 더 든다.
2. **평가는 두 방식을 모두 통과해야 통과다.** 금액만 비교하면 "툴을 안 부르고 그럴듯한 숫자를 말했다"나 "계산기에 넘기다 숫자가 바뀌었다"를 못 잡는다. 규칙 검사(툴 순서, 계산기에 넘긴 숫자, 답변 금액 = 툴 결과, 정보가 없으면 되묻기)가 그것을 잡는다.
3. **에이전트 그래프를 `create_react_agent` 없이 `StateGraph`로 직접 구성했다.** 설치된 LangGraph 1.x에서 그 함수는 deprecated이고, 직접 만든 그래프는 약 20줄이라 구조가 코드에서 그대로 보인다. `ToolNode`의 기본 설정은 툴 예외를 다시 던져 실행이 죽기 때문에 오류를 모델에게 돌려주도록 바꿨다.
4. **트레이싱은 호출하는 쪽에서 붙이고, 키가 없으면 꺼진다.** 에이전트 코드는 Langfuse를 모른다. 키 없이도 개발·테스트가 돌고, 테스트는 실수로 진짜 키를 쓰지 못하게 격리했다.
5. **툴을 하나로 합친 변형(`compute_deduction`)을 기본 에이전트로 정했다.** 비용의 절반 이상이 입력 토큰이고 입력은 모델을 부를 때마다 대화 전체를 다시 보내기 때문에, 조회 → 데이터 → 계산을 한 툴로 합쳐 모델 호출을 줄였다. 같은 문항에서 비용 -48%, 지연 -23%, 실패 0/120이다. 대신 "숫자가 중간에 바뀐다"는 실패를 재지 못하므로 그 실패를 재야 할 때는 `--variant calculator`로 돌린다.
6. **LLM 판정은 정규식을 대체하지 않고 보강한다.** 정규식이 1차(결정적, 금액에 정확, 무료)이고, 정규식이 틀렸다고 한 답변에만 판정 모델이 의견을 낸다. 판정 모델이 합성 사례에서는 더 낫지만, 실제 답변에서의 일치는 정규식을 그 답변에 맞춰 고쳐서 생긴 면이 있어 증거가 못 되고, 규칙 검사도 같은 정규식을 쓴다. CI에는 붙이지 않았다(판정 모델 키가 CI에 없고, 정규식 판정은 결정적이라 흔들림이 없다).
