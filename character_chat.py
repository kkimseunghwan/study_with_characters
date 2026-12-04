"""Call send_message() from the app or run this file to print a test reply as JSON."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

TEST_MESSAGE = "한서윤, 오늘 공부할 내용을 한 문장으로 소개해 줘."
DEFAULT_CHARACTER = Path(__file__).resolve().parent / "_character/한서윤/char_prompts.md"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 30


def send_message(message, *, character=DEFAULT_CHARACTER, model=None,
                 timeout_seconds=DEFAULT_TIMEOUT_SECONDS, history=None):
    """Return {message, elapsed_seconds}. Optionally append a successful turn to history."""
    start = time.monotonic()
    if not isinstance(message, str) or not message.strip():
        raise ValueError("메시지를 입력해 주세요.")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("제한 시간은 0보다 큰 유한한 초 단위 값이어야 합니다.")
    instruction = Path(character).expanduser().read_text(encoding="utf-8-sig").strip()
    if not instruction:
        raise ValueError("캐릭터 설정이 비어 있습니다.")
    if not os.environ["FIRST_GEMINI_API_KEY"].strip():
        raise ValueError("GEMINI_API_KEY를 설정해 주세요.")

    user_turn = {"role": "user", "parts": [{"text": message}]}
    request = {
        "model": model or os.environ["FIRST_GEMINI_API_KEY"] or DEFAULT_MODEL,
        "contents": [*(history or []), user_turn],
        "instruction": instruction,
        "timeout_ms": max(1, math.ceil(timeout_seconds * 1000)),
    }
    payload = json.dumps(request, ensure_ascii=False)
    # Isolate the SDK call so a stalled transport or SDK retry can be stopped.
    try:
        worker = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            input=payload, capture_output=True, encoding="utf-8",
            timeout=max(0, timeout_seconds - (time.monotonic() - start)),
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(f"Gemini 응답 제한 시간({timeout_seconds:g}초)을 초과했습니다.") from error
    if worker.returncode == 2:
        raise TimeoutError(worker.stderr.strip())
    if worker.returncode:
        raise RuntimeError(worker.stderr.strip() or "Gemini 요청이 중단됐습니다.")
    reply = json.loads(worker.stdout)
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
            response = client.models.generate_content(
                model=request["model"], contents=request["contents"],
                config={"system_instruction": request["instruction"]},
            )
            reason = response.candidates[0].finish_reason if response.candidates else None
            if getattr(reason, "value", reason) != "STOP" or not (response.text or "").strip():
                sys.exit(f"완성된 답변을 받지 못했습니다 (종료 사유: {reason}).")
            print(json.dumps(response.text, ensure_ascii=False))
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
                              timeout_seconds=args.timeout)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_worker()
    else:
        main()