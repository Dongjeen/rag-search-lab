"""The 'G' in RAG: write an answer from the retrieved places with Azure OpenAI (optional).

Search works without this. It only runs when these environment variables are set:

    AZURE_OPENAI_ENDPOINT     https://<resource>.openai.azure.com
    AZURE_OPENAI_API_KEY      (keep it in .env, which is git-ignored; never commit it)
    AZURE_OPENAI_DEPLOYMENT   the chat model deployment name, e.g. gpt-4o-mini
"""

from __future__ import annotations

import os

from .data import Doc

SYSTEM_PROMPT = """당신은 경상남도 남해군 관광 안내원입니다.
아래 [자료]에 있는 내용만 사용해 한국어로 답하세요. 자료에 없는 내용은 추측하지 말고 "자료에 없습니다"라고 말하세요.
문장마다 근거가 된 자료 번호를 [1]처럼 붙이세요."""


def azure_configured() -> bool:
    return all(os.environ.get(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"))


def build_context(docs: list[Doc]) -> str:
    """Numbered sources the model must cite. Empty fields are left out."""
    blocks = []
    for n, d in enumerate(docs, start=1):
        lines = [f"[{n}] {d.name}", f"주소: {d.address}", f"구분: {d.category}"]
        if d.themes:
            lines.append(f"테마: {d.themes}")
        lines.append(f"주차장: {'있음' if d.parking else '없음'}")
        if d.description:
            lines.append(f"설명: {d.description}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(question: str, docs: list[Doc]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[자료]\n{build_context(docs)}\n\n[질문]\n{question}"},
    ]


def answer(question: str, docs: list[Doc], temperature: float = 0.2) -> str | None:
    """Grounded answer, or None when Azure OpenAI is not configured."""
    if not azure_configured():
        return None
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/",
    )
    response = client.chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        messages=build_messages(question, docs),
        temperature=temperature,
    )
    return response.choices[0].message.content
