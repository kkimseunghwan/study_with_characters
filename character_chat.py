"""Run a streaming character conversation from a Codespaces terminal."""

import argparse
import os
import sys
from pathlib import Path

DEFAULT_CHARACTER = Path(__file__).resolve().parent / "_character/한서윤/char_prompts.md"
DEFAULT_MODEL = "gemini-3.1-flash-lite"


def stream_reply(client, model, instruction, history, message):
    """Yield visible text. Add the turn to history only after a complete response."""
    user_turn = {"role": "user", "parts": [{"text": message}]}
    chunks = client.models.generate_content_stream(
        model=model,
        contents=[*history, user_turn],
        config={"system_instruction": instruction},
    )
    parts = []
    finish_reason = None
    try:
        for chunk in chunks:
            if chunk.candidates:
                reason = chunk.candidates[0].finish_reason
                if reason:
                    finish_reason = getattr(reason, "value", reason)
            if chunk.text:
                parts.append(chunk.text)
                yield chunk.text
    finally:
        close = getattr(chunks, "close", None)
        if close:
            close()
    if finish_reason != "STOP" or not "".join(parts).strip():
        raise ValueError(f"완성된 답변을 받지 못했습니다 (종료 사유: {finish_reason}).")
    history.extend([user_turn, {"role": "model", "parts": [{"text": "".join(parts)}]}])


def main():
    parser = argparse.ArgumentParser(description="캐릭터 설정을 사용하는 Gemini 스트리밍 채팅")
    parser.add_argument("--character", type=Path, default=DEFAULT_CHARACTER,
                        help="캐릭터 시스템 프롬프트 Markdown 파일")
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    args = parser.parse_args()
    path = args.character.expanduser()
    try:
        instruction = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"캐릭터 설정을 읽을 수 없습니다: {path}\n{error}\n")
    if not instruction:
        parser.exit(1, f"캐릭터 설정이 비어 있습니다: {path}\n")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        parser.exit(1, "Codespaces 환경 변수 GEMINI_API_KEY를 설정해 주세요.\n")

    from google import genai
    from google.genai.errors import APIError
    from httpx import RequestError

    history = []
    with genai.Client(api_key=key) as client:
        print(f"캐릭터 설정: {path.name} ({path.parent.name}) | 모델: {args.model} | 종료: /quit")
        try:
            while True:
                message = input("\n나 > ").strip()
                if message == "/quit":
                    break
                if not message:
                    continue
                print("캐릭터 > ", end="", flush=True)
                try:
                    for text in stream_reply(client, args.model, instruction, history, message):
                        print(text, end="", flush=True)
                except (APIError, RequestError, ValueError) as error:
                    code = getattr(error, "code", None)
                    detail = f"HTTP {code}" if code else type(error).__name__
                    print(f"\n[응답 미완료 · {detail}] 이 턴은 대화에 추가되지 않았습니다.",
                          file=sys.stderr, flush=True)
                print()
        except (EOFError, KeyboardInterrupt):
            print()


if __name__ == "__main__":
    main()
