"""Window-aware ChatOpenAI wrapper for the shared Qwen vLLM client.

Every non-streaming generation the shared `llm` makes is protected by default:

  • timeout — the calls are NON-STREAMING, so httpx's read-timeout counts the entire
    server-side generation (prefill + decode) as idle socket time. On a big output
    that trips as an APITimeoutError. A generous default timeout keeps a real, healthy
    generation from being killed while still surfacing a genuine hang.

  • max_tokens — the model has a HARD total-context ceiling (input + output ≤
    --max-model-len). With no max_tokens a long generation can run until the window
    fills; with a fixed max_tokens a large prompt overflows the window and vLLM rejects
    the whole request with a 400 before generating anything. Sizing max_tokens to the
    window REMAINING after the prompt makes input + output fit by construction, while
    the model still emits as much as it needs and stops at EOS.

This lives on the client itself so EVERY call site — current and future — is covered
without threading kwargs through each `llm.invoke(...)`. Callers that pass their own
timeout / max_tokens keep full control; the defaults only fill in what was left unset.

Only used for the Qwen vLLM client (the one bound by --max-model-len). The HITL judge
model is a separate, possibly large-context endpoint and is intentionally NOT wrapped.
"""
from langchain_openai import ChatOpenAI

# Far above worst-case decode for a report/ideation output, so the read-timeout stays a
# genuine failure signal rather than a false alarm on a long-but-healthy generation.
_DEFAULT_TIMEOUT = 2000
# count_tokens is a ~len/3 estimate that can under-count JSON/punctuation-heavy prompts,
# and the chat template adds a little; hold this back so est + output can't slip over the
# real count (which would re-trigger the 400).
_OUTPUT_SAFETY_MARGIN = 2048
_MIN_OUTPUT_TOKENS = 256


class WindowAwareChatOpenAI(ChatOpenAI):
    """ChatOpenAI that auto-bounds timeout and max_tokens against the context window.

    Overrides the single non-streaming entry point (`_generate`), through which
    invoke / generate / batch all funnel, so one override covers them all.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        kwargs.setdefault("timeout", _DEFAULT_TIMEOUT)
        # Only compute a budget when neither the caller nor the constructor set one.
        if kwargs.get("max_tokens") is None and getattr(self, "max_tokens", None) is None:
            # Lazy import: dual_core imports the module that builds this client, so a
            # top-level import here would be circular. By call time dual_core is loaded.
            from dual_core import count_tokens, model_context_limit
            text = "\n".join(
                m.content for m in messages
                if isinstance(getattr(m, "content", None), str)
            )
            budget = model_context_limit() - count_tokens(text) - _OUTPUT_SAFETY_MARGIN
            kwargs["max_tokens"] = max(_MIN_OUTPUT_TOKENS, budget)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
