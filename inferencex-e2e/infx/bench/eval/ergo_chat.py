"""InferenceX chat formatting for Ergo using the public lm-eval model registry."""

from __future__ import annotations

import json
from typing import Any

from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.api_models import JsonChatStr
from lm_eval.models.openai_completions import LocalChatCompletion


@register_model("infx-ergo-chat")
class ErgoChat(LocalChatCompletion):
    """Preserve raw chat roles and the harness reasoning fallback for un-tokenized requests."""

    def apply_chat_template(
        self, chat_history: list[dict[str, Any]], add_generation_prompt: bool = True
    ) -> Any:
        if self.tokenized_requests:
            return super().apply_chat_template(chat_history, add_generation_prompt)
        return JsonChatStr(json.dumps(list(chat_history), ensure_ascii=False))

    @staticmethod
    def parse_generations(outputs: Any, **kwargs: Any) -> list[str]:  # noqa: ARG004
        texts: list[str] = []
        for output in outputs if isinstance(outputs, list) else [outputs]:
            choices = output["choices"]
            ordered = [""] * len(choices)
            for choice in choices:
                message = choice["message"]
                content = message.get("content") or message.get("reasoning_content") or ""
                ordered[choice.get("index", 0)] = content
            texts.extend(ordered)
        return texts


if __name__ == "__main__":
    cli_evaluate()
