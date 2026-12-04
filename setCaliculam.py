import json
import os
import time
from pathlib import Path

from google import genai

# ============================== 사용자 설정 ==============================
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = "./_documents/paper_1/source/original.pdf"
PROMPT_PATH = "./prompts.json"
OUTPUT_DIR = "./_documents/paper_1/curriculum"

MODEL = "gemini-3.1-flash-lite"
MAX_OUTPUT_TOKENS = 16384
THINKING_LEVEL = "medium"
LEARNER_LEVEL = "해당 연구 분야의 사전 지식이 거의 없는 초심자"
LEARNING_GOAL = "논문 전체를 독립적으로 이해하고 설명할 수 있는 수준"
DAILY_STUDY_TIME = "30분"
DELETE_REMOTE_FILE = True


def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("GEMINI_API_KEY")
        except Exception as error:
            raise RuntimeError("GEMINI_API_KEY 환경 변수 또는 Colab Secrets를 설정하세요.") from error
    if not key or not key.strip():
        raise RuntimeError("GEMINI_API_KEY가 비어 있습니다.")
    return key.strip()


def load_prompts(path):
    with path.open(encoding="utf-8") as file:
        prompts = json.load(file)["curriculum"]
    system = "\n".join(prompts["system"])
    user = "\n".join(prompts["user"]).format(
        learner_level=LEARNER_LEVEL,
        learning_goal=LEARNING_GOAL,
        daily_study_time=DAILY_STUDY_TIME,
    )
    return system, user


def main():
    total_start = time.perf_counter()
    pdf_path = (BASE_DIR / Path(PDF_PATH).expanduser()).resolve()
    prompt_path = (BASE_DIR / Path(PROMPT_PATH).expanduser()).resolve()
    output_dir = (BASE_DIR / Path(OUTPUT_DIR).expanduser()).resolve()

    print(f"선택된 논문: {pdf_path}", flush=True)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"유효한 PDF 파일 경로를 지정하세요: {pdf_path}")
    system_prompt, user_prompt = load_prompts(prompt_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{pdf_path.stem}_curriculum.md"
    if output_path.exists():
        print(f"[주의] 기존 결과를 덮어씁니다: {output_path}")
    client = genai.Client(api_key=get_api_key())
    uploaded_file = None

    try:
        print("\nGemini API 서버로 논문 전송 중...", flush=True)
        start = time.perf_counter()
        uploaded_file = client.files.upload(file=pdf_path)
        # 파일 상태가 PROCESSING인 경우 준비가 완료될 때까지 확인
        deadline = time.monotonic() + 120
        while getattr(uploaded_file.state, "name", uploaded_file.state) == "PROCESSING":
            if time.monotonic() >= deadline:
                raise TimeoutError("Gemini 파일 처리 대기 시간 초과")
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)
        if getattr(uploaded_file.state, "name", uploaded_file.state) == "FAILED":
            raise RuntimeError("Gemini 파일 처리 실패")
        upload_elapsed = time.perf_counter() - start
        print(f"파일 전송 및 준비 완료: {upload_elapsed:.4f}초")

        print("\n논문 분석 및 교육과정 설계 중...\n", flush=True)
        start = time.perf_counter()
        interaction = client.interactions.create(
            model=MODEL,
            system_instruction=system_prompt,
            input=[
                {"type": "document", "uri": uploaded_file.uri, "mime_type": "application/pdf"},
                {"type": "text", "text": user_prompt},
            ],
            generation_config={
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "thinking_level": THINKING_LEVEL,
            },
        )
        generation_elapsed = time.perf_counter() - start
        status = getattr(interaction, "status", None)
        if status is not None and getattr(status, "value", status) != "completed":
            raise RuntimeError(f"교육과정 생성 미완료: {status}")
        curriculum = interaction.output_text
        if not curriculum or not curriculum.strip():
            raise RuntimeError("교육과정이 생성되지 않았습니다.")

        # 임시 파일에 먼저 저장하여 기존 결과가 부분적으로 덮이는 위험을 줄임
        temp_path = output_path.with_suffix(".md.tmp")
        temp_path.write_text(curriculum, encoding="utf-8")
        temp_path.replace(output_path)
        print("=" * 60, curriculum, "=" * 60, sep="\n")
    finally:
        if DELETE_REMOTE_FILE and uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception as error:
                print(f"[주의] API 서버 파일 삭제 실패: {error}")
        client.close()

    total_elapsed = time.perf_counter() - total_start
    print("\n[성능 측정 결과]")
    print(f"모델: {MODEL}")
    print(f"추론 수준: {THINKING_LEVEL}")
    print(f"파일 전송 및 준비: {upload_elapsed:.4f}초")
    print(f"교육과정 생성: {generation_elapsed:.4f}초")
    print(f"전체 소요 시간: {total_elapsed:.4f}초")
    print(f"저장 위치: {output_path}")
    print(f"Interaction ID: {interaction.id}")
    usage = getattr(interaction, "usage", None)
    if usage is not None:
        print("\n[토큰 사용량]", usage, sep="\n")


if __name__ == "__main__":
    main()
