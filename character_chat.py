"""Call send_message() from the app or run this file to print a test reply as JSON."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
from threading import Timer

TEST_MESSAGE = "한서윤, 오늘 공부할 내용을 한 문장으로 소개해 줘."
DEFAULT_CHARACTER = Path(__file__).resolve().parent / "_character/한서윤/char_prompts.md"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 30


def send_message(message, *, character=DEFAULT_CHARACTER, model=None,
                 timeout_seconds=DEFAULT_TIMEOUT_SECONDS, history=None, on_chunk=None):
    """Return {message, elapsed_seconds}. Call on_chunk(text) as text arrives; commit only completed turns."""
    start = time.monotonic()
    if not isinstance(message, str) or not message.strip():
        raise ValueError("메시지를 입력해 주세요.")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("제한 시간은 0보다 큰 유한한 초 단위 값이어야 합니다.")
    instruction = Path(character).expanduser().read_text(encoding="utf-8-sig").strip()
    if not instruction:
        raise ValueError("캐릭터 설정이 비어 있습니다.")
    if not os.getenv("FIRST_GEMINI_API_KEY", "").strip():
        raise ValueError("FIRST_GEMINI_API_KEY를 설정해 주세요.")

    user_turn = {"role": "user", "parts": [{"text": message}]}
    request = {
        "model": model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL,
        "contents": [*(history or []), user_turn],
        "instruction": instruction,
        "timeout_ms": max(1, math.ceil(timeout_seconds * 1000)),
    }
    deadline = start + timeout_seconds
    pieces = []
    # Files for input and diagnostics keep the streaming stdout pipe free of deadlocks.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as data, \
            tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
        json.dump(request, data, ensure_ascii=False)
        data.seek(0)
        with subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=data, stdout=subprocess.PIPE, stderr=errors, encoding="utf-8",
        ) as worker:
            timer = Timer(max(0, deadline - time.monotonic()), worker.kill)
            timer.start()
            try:
                for line in worker.stdout:
                    text = json.loads(line)
                    pieces.append(text)
                    if on_chunk is not None:
                        on_chunk(text)
                status = worker.wait()
            finally:
                timer.cancel()
                timer.join()
                if worker.poll() is None:
                    worker.kill()
            if time.monotonic() >= deadline or status == 2:
                raise TimeoutError(f"Gemini 응답 제한 시간({timeout_seconds:g}초)을 초과했습니다.")
            if status:
                errors.seek(0)
                raise RuntimeError(errors.read().strip() or "Gemini 요청이 중단됐습니다.")
    reply = "".join(pieces)
    if not reply.strip():
        raise RuntimeError("Gemini가 빈 답변을 반환했습니다.")
    if history is not None:
        history.extend([user_turn, {"role": "model", "parts": [{"text": reply}]}])
    return {"message": reply, "elapsed_seconds": round(time.monotonic() - start, 3)}


def run_worker():
    try:
        from google import genai
        from google.genai.errors import APIError
        from httpx import TimeoutException
    except ImportError:
        sys.exit("google-genai를 설치해 주세요: python -m pip install google-genai")

    request = json.load(sys.stdin)
    try:
        with genai.Client(api_key=os.environ["FIRST_GEMINI_API_KEY"].strip(),
                          http_options={"timeout": request["timeout_ms"]}) as client:
            reason = None
            chunks = client.models.generate_content_stream(
                model=request["model"], contents=request["contents"],
                config={"system_instruction": request["instruction"]},
            )
            for chunk in chunks:
                if chunk.candidates and chunk.candidates[0].finish_reason:
                    reason = chunk.candidates[0].finish_reason
                text = chunk.text
                if text:
                    print(json.dumps(text, ensure_ascii=False), flush=True)
            if getattr(reason, "value", reason) != "STOP":
                sys.exit(f"완성된 답변을 받지 못했습니다 (종료 사유: {reason}).")
    except TimeoutException:
        print("Gemini 통신 제한 시간을 초과했습니다.", file=sys.stderr)
        sys.exit(2)
    except APIError as error:
        sys.exit(f"Gemini 요청 실패 (HTTP {error.code})")


def main():
    parser = argparse.ArgumentParser(description="캐릭터 답변 한 건을 JSON으로 출력")
    parser.add_argument("message", nargs="?", default=TEST_MESSAGE)
    parser.add_argument("--character", type=Path, default=DEFAULT_CHARACTER)
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()
    try:
        result = send_message(args.message, character=args.character, model=args.model,
                              timeout_seconds=args.timeout,
                              on_chunk=lambda text: print(text, end="", file=sys.stderr, flush=True))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"\n{error}\n")
    print(file=sys.stderr, flush=True)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_worker()
    else:
        main()
