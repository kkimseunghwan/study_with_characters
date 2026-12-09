"""Generate both curricula under documents_dir/paper_id using two Gemini interactions."""
import argparse
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from filelock import FileLock
from google import genai

BASE_DIR = Path(__file__).resolve().parent
MODEL = "gemini-3.1-flash-lite"
MAX_OUTPUT_TOKENS = 16384
THINKING_LEVEL = "medium"
LEARNING_GOAL = "논문 전체를 독립적으로 이해하고 설명할 수 있는 수준"
DAILY_STUDY_TIME = "30분"
LEVELS = {
    "beginner": "해당 연구 분야의 사전 지식이 거의 없는 초심자",
    "intermediate": "기초 개념을 이해하고 연구 방법을 공부하는 중급자",
    "expert": "연구 방법의 근거와 한계를 비판적으로 검토하는 전문가",
}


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


def upload_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("uploaded_at에는 시간대가 필요합니다. 예: 2026-12-09T10:30:00+09:00")
    return parsed.astimezone(timezone.utc).isoformat()


def generate_markdown(client, system, inputs):
    result = client.interactions.create(
        model=MODEL,
        system_instruction=system,
        input=inputs,
        generation_config={"max_output_tokens": MAX_OUTPUT_TOKENS, "thinking_level": THINKING_LEVEL},
    )
    status = getattr(result, "status", None)
    if status is not None and getattr(status, "value", status) != "completed":
        raise RuntimeError(f"교육과정 생성 미완료: {status}")
    if not result.output_text or not result.output_text.strip():
        raise RuntimeError("교육과정이 생성되지 않았습니다.")
    print(f"Interaction ID: {result.id}, 사용량: {getattr(result, 'usage', None)}")
    return result.output_text.strip() + "\n"


def curriculum_prompts(level):
    with (BASE_DIR / "prompts.json").open(encoding="utf-8") as file:
        prompts = json.load(file)["curriculum"]
    system = "\n".join(prompts["system"])
    master_prompt = "\n".join(prompts["user"]).format(
        learner_level="특정 난이도를 전제하지 않는 전체 과정 (입문부터 심화까지)",
        learning_goal=LEARNING_GOAL, daily_study_time=DAILY_STUDY_TIME,
    )
    master_prompt += "\n첫 줄은 '# 논문 원제' 형식으로 실제 논문 제목을 쓰고 다음 줄부터 전체 커리큘럼을 작성하라."
    level_prompt = (
        f"제공된 전체 커리큘럼만 근거로 {LEVELS[level]} 수준의 독립적인 학습 계획을 작성하라. "
        f"학습 목표는 {LEARNING_GOAL}, 하루 학습 시간은 {DAILY_STUDY_TIME}이다. "
        "난이도에 맞게 선수 개념, 강의 순서, 연습 문제와 평가 기준을 조정하고 "
        "원문에 없는 인용이나 페이지 번호를 추가하지 마라."
    )
    return system, master_prompt, level_prompt


def generate_files(stage, snapshot, system, master_prompt, level_prompt):
    client = genai.Client(api_key=get_api_key())
    remote = None
    try:
        remote = client.files.upload(file=snapshot)
        deadline = time.monotonic() + 120
        while getattr(remote.state, "name", remote.state) == "PROCESSING":
            if time.monotonic() >= deadline:
                raise TimeoutError("Gemini 파일 처리 대기 시간 초과")
            time.sleep(2)
            remote = client.files.get(name=remote.name)
        if getattr(remote.state, "name", remote.state) == "FAILED":
            raise RuntimeError("Gemini 파일 처리 실패")
        master = generate_markdown(client, system, [
            {"type": "document", "uri": remote.uri, "mime_type": "application/pdf"},
            {"type": "text", "text": master_prompt},
        ])
        master_file = stage / "full_curriculum.md"
        master_file.write_text(master, encoding="utf-8")
        tailored = generate_markdown(client, system, [
            {"type": "text", "text": level_prompt},
            {"type": "text", "text": master_file.read_text(encoding="utf-8")},
        ])
        (stage / "curriculum.md").write_text(tailored, encoding="utf-8")
    finally:
        if remote is not None:
            try:
                client.files.delete(name=remote.name)
            except Exception as error:
                print(f"[주의] Gemini 임시 파일 삭제 실패: {error}")
        client.close()
    return master


def publish_files(stage, paths):
    """Replace complete files; restore the old set if one of the writes fails."""
    replaced = []
    backups = {}
    try:
        for target in paths:
            if target.exists():
                backup = stage / (target.name + ".bak")
                shutil.copyfile(target, backup)
                backups[target] = backup
            (stage / target.name).replace(target)
            replaced.append(target)
    except OSError:
        for target in reversed(replaced):
            if target in backups:
                backups[target].replace(target)
            else:
                target.unlink()
        raise


def generate_curricula(paper_id, level, job_id, *, documents_dir=BASE_DIR / "_documents",
                       pdf_path=None, original_filename=None, uploaded_at=None, title=None):
    """Write local artifacts and return their paths for the upload worker.

    Pass the original filename and timezone-aware ISO upload timestamp at ingestion.
    For standalone use, the input filename and first ingestion time are used.
    """
    for value in (paper_id, job_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("paper_id와 job_id는 영문, 숫자, 밑줄, 하이픈만 허용합니다.")
    if level not in LEVELS:
        raise ValueError(f"지원 난이도: {', '.join(LEVELS)}")
    received_at = upload_time(uploaded_at) if uploaded_at else None
    started_at = datetime.now(timezone.utc).isoformat()
    paper = Path(documents_dir) / paper_id
    source = Path(pdf_path) if pdf_path else paper / "source" / "original.pdf"
    if source.suffix.lower() != ".pdf" or not source.is_file():
        raise ValueError(f"유효한 PDF를 지정하세요: {source}")

    system, master_prompt, level_prompt = curriculum_prompts(level)

    paper.mkdir(parents=True, exist_ok=True)
    paths = {
        "paper": paper / "paper.json",
        "full": paper / "full_curriculum.md",
        "curriculum": paper / "curriculum" / level / job_id / "curriculum.md",
    }
    with TemporaryDirectory(dir=paper) as directory:
        stage = Path(directory)
        snapshot = stage / "original.pdf"
        shutil.copyfile(source, snapshot)
        digest = hashlib.sha256()
        with snapshot.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        source_hash = digest.hexdigest()
        with pymupdf.open(snapshot) as doc:
            if not doc.is_pdf or doc.needs_pass or not doc.page_count:
                raise ValueError("읽을 수 있는 비암호화 PDF가 필요합니다.")
            page_count = doc.page_count
            pdf_title = (doc.metadata.get("title") or "").strip()

        master = generate_files(stage, snapshot, system, master_prompt, level_prompt)

        # Serialize writers for this paper on a shared local filesystem.
        with FileLock(str(paper / ".curriculum.lock")):
            previous = {}
            if paths["paper"].is_file():
                previous = json.loads(paths["paper"].read_text(encoding="utf-8"))
                if previous.get("sha256") != source_hash:
                    previous = {}
            filename = original_filename or previous.get("originalFilename") or source.name
            heading = master.splitlines()[0]
            heading_title = heading[2:].strip() if heading.startswith("# ") else ""
            metadata = {
                **previous,
                "paperId": paper_id,
                "title": title or previous.get("title") or pdf_title or heading_title or Path(filename).stem,
                "originalFilename": filename,
                "uploadedAt": received_at or previous.get("uploadedAt") or started_at,
                "sha256": source_hash,
                "pageCount": page_count,
            }
            (stage / "paper.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            paths["curriculum"].parent.mkdir(parents=True, exist_ok=True)
            publish_files(stage, paths.values())
    return paths


def main():
    parser = argparse.ArgumentParser(description="논문 전체 및 난이도별 커리큘럼 생성")
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--level", choices=LEVELS, required=True)
    parser.add_argument("--documents-dir", type=Path, default=BASE_DIR / "_documents")
    parser.add_argument("--pdf", dest="pdf_path", type=Path, help="기본값: {paperId}/source/original.pdf")
    parser.add_argument("--original-filename", help="업로드 당시 파일명")
    parser.add_argument("--uploaded-at", help="업로드 당시 시각 (시간대를 포함한 ISO 8601)")
    parser.add_argument("--title", help="업로드 단계에서 확인한 논문 제목")
    start = time.perf_counter()
    paths = generate_curricula(**vars(parser.parse_args()))
    for path in paths.values():
        print(f"저장 위치: {path}")
    print(f"전체 소요 시간: {time.perf_counter() - start:.2f}초")


if __name__ == "__main__":
    main()
