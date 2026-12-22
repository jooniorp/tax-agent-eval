# 실행 방법

> 빠른 시작은 [README](../README.md#빠른-시작)에 있다. 여기에는 전체 명령과 환경별 주의사항을 둔다.

## 명령 전체
```bash
uv sync
cp .env.example .env   # ANTHROPIC_API_KEY 입력 (Langfuse 키는 선택: 둘 다 넣으면 트레이싱이 켜진다)
uv run tax-agent "올해 카드 소득공제 얼마나 받을 수 있어?" --user user_a   # 기본 에이전트(통합 툴). --variant calculator면 단계별 툴 호출이 보인다
uv run eval                        # 평가셋 32문항, 기본 에이전트 (실제 모델 호출, 1회 약 2센트. 실행 전에 예상 비용을 출력한다)
uv run eval --variant calculator   # 단계별 툴 에이전트 (--group basic|exact|sweep 로 한 그룹만)
uv run eval --no-calculator        # 대조군: 계산기 툴 없이 모델이 직접 계산
uv run eval --judge openai:gpt-6.2-sol   # 정규식이 틀렸다고 본 답변에 판정 모델이 의견을 붙인다 (합격 여부는 그대로)
uv run eval-compare --since <시각>   # 저장된 결과를 방식·모델별로 비교 (예: 20261114-150702, 결과 파일 이름의 UTC 시각)
uv run sim-eval [--classifier llm]   # 합성 사용자로 거래 분류 정확도와 공제액 오차를 잰다
uv run sim-agent [--classifier llm]  # 합성 사용자의 거래 → 분류 → 에이전트 답을 정답과 비교한다
uv run eval-judge                    # 판정 모델을 정규식과 비교해 측정한다
uv run fault-eval                    # 결함 주입: 결함이 집계·계산기·행 검사에서 어디까지 가는지 (모델 호출 없음, 비용 0)
uv run fault-agent --users 20 [--model MODEL] [--variant combined|no_calculator|checked]   # 결함이 공제액을 바꾼 질문을 에이전트에게 묻는다 (모델 호출, 실행 전 예상 비용 출력, --max-estimated-cost 상한)
uv run pytest                      # 단위 테스트 (모델 호출 없음)
```

## 오픈소스 에이전트 평가 (결과 6, 7)
**오픈소스 에이전트 평가(결과 6, 7)**는 대상이 Python 3.11 이상이라 별도 환경에서 돈다. `ai-hedge-fund`를 저장소 밖에 커밋 `4b9a91e`로 내려받고 그 폴더의 `.venv`에 의존성을 설치해 둬야 한다(자동 스크립트는 없다. 방법은 [`docs/decisions.md`](decisions.md) 2026-12-21 "마일스톤 13 2단계"). 아래는 Windows Git Bash 기준이다.
```bash
export AIHF_DIR=<ai-hedge-fund를 내려받은 폴더> PYTHONUTF8=1
"$AIHF_DIR/.venv/Scripts/python.exe" -m aihf_eval.fault_eval --seeds 25          # 결과 6의 표 (모델 호출 없음, 1~2분)
"$AIHF_DIR/.venv/Scripts/python.exe" -m aihf_eval.llm_eval --seeds 6 --dry-run   # 예상 비용만 출력. --dry-run을 빼면 호출한다(약 $0.5, --max-cost 상한)
"$AIHF_DIR/.venv/Scripts/python.exe" -m aihf_eval.fund_eval --dry-run           # 결과 7의 예상 비용만 출력. --dry-run을 빼면 호출한다(약 $2.1). --fake는 가짜 답으로 무료 실행
"$AIHF_DIR/.venv/Scripts/python.exe" -m pytest aihf_eval/tests                   # 이 환경의 테스트
```

## CI (GitHub Actions)
`.github/workflows/ci.yml`은 푸시와 PR마다 `uv run pytest`를 돌린다. `main` 푸시와 수동 실행에서는 이어서 고정한 8문항을 실제 모델에 묻는 **회귀 평가**를 돌려, 통과율이 85% 미만(8개 중 6개 이하)이면 실패시킨다. 예상 비용이 $0.05를 넘으면 모델을 부르기 전에 중단하고, PR에서는 돌리지 않으며, `ANTHROPIC_API_KEY` 저장소 비밀값이 없으면 평가를 건너뛴다. 2026-11-19에 아래 명령으로 8/8 통과(추정 $0.0048)를 확인했고, 같은 날 GitHub Actions에서도 `test`와 `eval`이 모두 성공했다.
```bash
uv run eval --only card-01,rent-01,med-01,ask-01,edge-01,edge-02,multi-01,exact-01 --min-pass-rate 0.85 --max-estimated-cost 0.05
```

## 데모 GIF 다시 만들기
`uv run python scripts/capture_demo.py`가 컨테이너에서 세 장면(질문 1개, 평가 3문항, `fault-eval` 요약)을 실제로 돌려 `docs/demo/transcript.txt`에 저장하고(모델 호출 2장면, 약 $0.002, 실행 전 예상 비용 출력, 이미지와 `.env` 필요), `uv run --group demo python scripts/make_demo_gif.py`가 그 출력을 `docs/img/demo.gif`로 그린다. Pillow는 선택 의존성 그룹 `demo`에만 있어서 CI와 Docker 이미지에는 들어가지 않는다.

## Docker로 실행
에이전트, 평가, 단위 테스트를 이미지 하나로 돌린다(`Dockerfile`, 이미지 약 360MB). 의존성은 `uv.lock` 그대로 설치하고, 키는 이미지에 넣지 않는다(`.dockerignore`가 `.env`를 빌드에서 뺀다). `.env`는 실행할 때 읽기 전용으로 마운트한다. `--env-file`은 `KEY="값"`의 따옴표를 그대로 값에 넣어서(python-dotenv는 벗긴다) 따옴표를 쓴 `LANGFUSE_BASE_URL`이 깨지므로 쓰지 않는다. Git Bash(Windows)에서는 경로 변환을 막으려고 `MSYS_NO_PATHCONV=1`과 `$(pwd -W)`를 썼다.
```bash
docker build -t tax-agent-eval .
docker run --rm tax-agent-eval pytest -q                  # 키 없이: 203 통과, 3 건너뜀(이미지에 국세청 PDF가 없어 RAG 테스트 3개)
docker run --rm tax-agent-eval fault-eval                 # 키 없이, 모델 호출 없음
docker run --rm -v "$PWD/.env:/app/.env:ro" -v "$PWD/evals/results:/app/evals/results" \
  tax-agent-eval eval --only card-01                      # 실제 모델 1문항(약 $0.0006), 결과는 호스트 evals/results에 저장
```
**Windows Git Bash에서는 위의 `-v "$PWD/.env:..."`가 오류 없이 아무것도 마운트하지 않는다**(MSYS 경로 변환). 그러면 컨테이너에 키가 없어 `Illegal header value b'Bearer '` 같은 알아보기 어려운 오류가 난다. PowerShell이나 Linux·macOS 셸은 그대로 쓰면 되고, Git Bash에서는 `MSYS_NO_PATHCONV=1`을 앞에 붙이고 `$PWD` 대신 `$(pwd -W)`를 쓴다.

2026-12-20에 위 명령으로 확인했다: 컨테이너의 `fault-eval`은 호스트와 같은 숫자(조용한 오류 94/253, 예상 밖 경고 21, 오탐 6/50)를 냈고, `eval --only card-01`은 통과했다. 이 확인은 `linux/amd64`, Docker Desktop(Windows) 한 환경이고 CI에서 이미지를 빌드하지는 않는다.

## Langfuse 셀프호스트 (`deploy/langfuse/`)
trace를 Cloud가 아니라 내 컴퓨터의 Langfuse에 쌓는다. 코드는 그대로고 `.env`의 `LANGFUSE_BASE_URL`만 바뀐다.
```bash
python deploy/langfuse/make_env.py      # 한 번만: 무작위 비밀값을 deploy/langfuse/.env에 만든다(값은 출력하지 않고, git에 올라가지 않는다)
docker compose -f deploy/langfuse/docker-compose.yml --env-file deploy/langfuse/.env up -d
# http://localhost:3000 에서 계정·프로젝트·API 키를 직접 만들고, 키를 .env의 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY에 넣고
# LANGFUSE_BASE_URL=http://localhost:3000 으로 바꾼다.
docker compose -f deploy/langfuse/docker-compose.yml --env-file deploy/langfuse/.env down   # 끄기(데이터는 유지, 지우려면 down -v)
```
- 구성은 공식 `docker-compose.yml`(릴리스 4.101.0)을 줄인 것이다. 서비스 6개(웹, 워커, ClickHouse, MinIO, Redis, Postgres), 이미지 압축 크기 합 약 960MB, 호스트로 열리는 포트는 `127.0.0.1`의 웹(3000)과 MinIO(9090)뿐, 텔레메트리 끔, 기본 비밀번호 없음. 공식 파일에서 바꾼 점은 compose 파일 머리말에 적었다.
- **컨테이너에서 에이전트를 돌릴 때는** 컨테이너 안의 `localhost`가 호스트가 아니라서 `-e LANGFUSE_BASE_URL=http://host.docker.internal:3000`을 더한다. 안 더하면 답은 나오지만 trace 내보내기가 `Failed to export spans batch`로 실패한다.
- 2026-12-21에 확인했다(Windows, Docker Desktop, 한 환경): 호스트의 `uv run tax-agent`와 위 옵션을 붙인 컨테이너 실행의 trace가 각각 로컬 서버에 올라왔고(서버 API로 조회, trace 2개), 모델 호출의 토큰(입력 2433)이 CLI가 출력한 숫자와 같았다. 올라온 뒤 컨테이너 6개가 쓴 메모리는 합쳐 약 1.4GB, 웹이 준비되기까지 약 75초 걸렸다(한 번 잰 값).
- **Cloud와 다른 점**: 이 서버의 trace에는 토큰은 있지만 **비용 칸이 비어 있다**(`claude-haiku-5-5`가 서버의 모델 가격표에 없어서로 보이나 확인하지 못했다). 이 저장소의 비용 숫자는 프로젝트의 자체 가격표로 계산한 것이라 영향이 없다.


![Langfuse trace: 지연 6.25s · 비용 $0.001 · 토큰 5k](img/langfuse-trace.png)

*`uv run tax-agent`로 질문 1개(문항 1, `user_a`)를 실행한 Langfuse trace, 2026-11-07. 평가 실행(`eval-<id>` trace)의 화면이 아니라서 [측정 결과](results.md)의 수치와는 별개다.*
