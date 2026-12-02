"""Think stage: the reasoner. Asynchronous client of the local vLLM server
(``scripts/serve_llm.sh``) running Qwen3.5-4B, optionally with the LoRA
adapters learned in the loop (STaR / GRPO). The output is forced into a JSON
schema, and the model's internal "thinking" mode is disabled: the reasoning is
explicit and bounded in the "reasoning" field.
"""
from __future__ import annotations

import asyncio
import json
import os
import time

from openai import AsyncOpenAI

from .prompt import SCHEMA, SCHEMA_VLA

URL = os.environ.get("LEXOMOTION_LLM_URL", "http://127.0.0.1:8011/v1")


class Reasoner:
    def __init__(self, model="qwen35-4b", temperature=0.7, max_tokens=220, seed=None):
        self.client = AsyncOpenAI(base_url=URL, api_key="local", timeout=120)
        self.model, self.temperature, self.max_tokens, self.seed = model, temperature, max_tokens, seed

    async def generate(self, messages, vla=False, n=1, temperature=None):
        t = time.perf_counter()
        for attempt in range(4):
            try:
                r = await self.client.chat.completions.create(
                    model=self.model, messages=messages, n=n,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature if temperature is None else temperature,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                "structured_outputs": {"json": SCHEMA_VLA if vla else SCHEMA}})
                break
            except Exception:                          # server saturated or restarting
                if attempt == 3:
                    raise
                await asyncio.sleep(2 + 3 * attempt)
        dt = (time.perf_counter() - t) * 1e3
        outs = []
        for ch in r.choices:
            txt = ch.message.content or ""
            try:
                d = json.loads(txt)
            except json.JSONDecodeError:
                d = {"reasoning": txt, "directive": "stop and wait", "_parse_error": True}
            outs.append((txt, d))
        usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens, "ms": dt}
        return outs, usage
