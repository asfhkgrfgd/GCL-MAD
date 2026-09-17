import os
import random
import time


class OpenAIWrapper:
    def __init__(self, args):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Please install openai package: pip install openai") from exc

        # Some environments export SSL_CERT_FILE/SSL_CERT_DIR with invalid paths,
        # which makes httpx fail during client construction.
        ssl_cert_file = os.environ.get("SSL_CERT_FILE")
        if ssl_cert_file and not os.path.exists(ssl_cert_file):
            os.environ.pop("SSL_CERT_FILE", None)

        ssl_cert_dir = os.environ.get("SSL_CERT_DIR")
        if ssl_cert_dir and not os.path.exists(ssl_cert_dir):
            os.environ.pop("SSL_CERT_DIR", None)

        # Prefer certifi bundle when available to keep TLS verification enabled.
        try:
            import certifi  # type: ignore
            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass

        self.client = OpenAI(
            base_url=args.api_base_url,
            api_key=args.api_key,
        )
        self.api_model = args.api_model
        self.api_max_tokens = args.api_max_tokens
        self.api_temperature = args.api_temperature
        self.api_top_p = args.api_top_p
        self.api_max_retries = max(
            0, int(getattr(args, "api_max_retries", os.environ.get("API_MAX_RETRIES", 10)))
        )
        self.api_retry_base_delay = float(
            getattr(args, "api_retry_base_delay", os.environ.get("API_RETRY_BASE_DELAY", 2.0))
        )
        self.track_usage = bool(getattr(args, "log_tokens", False))
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def reset_usage(self):
        self.usage = {"input_tokens": 0, "output_tokens": 0}


def _accumulate_usage(agent, chat_completion) -> None:
    if not getattr(agent, "track_usage", False):
        return
    usage = getattr(chat_completion, "usage", None)
    if usage is None:
        return
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    else:
        prompt_tokens = (
            getattr(usage, "prompt_tokens", None)
            or getattr(usage, "input_tokens", None)
            or 0
        )
        completion_tokens = (
            getattr(usage, "completion_tokens", None)
            or getattr(usage, "output_tokens", None)
            or 0
        )
    agent.usage["input_tokens"] += int(prompt_tokens or 0)
    agent.usage["output_tokens"] += int(completion_tokens or 0)


def _is_transient_api_error(exc: BaseException) -> bool:
    """Connection drops, timeouts, rate limits, and transient server errors."""
    try:
        from openai import APIConnectionError, APITimeoutError, RateLimitError, InternalServerError

        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)):
            return True
    except ImportError:
        pass
    try:
        from openai import APIStatusError

        if isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) in (429, 502, 503, 504):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(
        k in msg
        for k in (
            "connection",
            "timeout",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
            " 503",
            " 502",
            " 504",
            " 429",
        )
    )


def _chat_completions_create_with_retry(agent, common_kwargs: dict, use_gpt5_branch: bool):
    max_retries = max(0, int(getattr(agent, "api_max_retries", 10)))
    base_delay = float(getattr(agent, "api_retry_base_delay", 2.0))
    for attempt in range(max_retries + 1):
        try:
            if use_gpt5_branch:
                # Reasoning models may consume budget internally; keep headroom for JSON body.
                max_out = max(int(agent.api_max_tokens), 4096)
                return agent.client.chat.completions.create(
                    **common_kwargs,
                    temperature=agent.api_temperature,
                    max_completion_tokens=max_out,
                )
            return agent.client.chat.completions.create(
                **common_kwargs,
                temperature=agent.api_temperature,
                top_p=agent.api_top_p,
                max_tokens=agent.api_max_tokens,
            )
        except BaseException as e:
            if not _is_transient_api_error(e) or attempt >= max_retries:
                raise
            delay = min(base_delay * (2**attempt), 120.0)
            delay += random.uniform(0, min(5.0, 0.25 * delay))
            print(
                f"[API] transient error (attempt {attempt + 1}/{max_retries + 1}): {e!s}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)


def _extract_choice_text(choice) -> tuple[str, str]:
    """Return (visible_text, finish_reason). Handles gpt-5 empty content edge cases."""
    msg = choice.message
    finish = getattr(choice, "finish_reason", None) or ""
    text = (getattr(msg, "content", None) or "").strip()
    if not text:
        for attr in ("reasoning", "refusal"):
            val = getattr(msg, attr, None)
            if val and str(val).strip():
                text = str(val).strip()
                break
    return text, finish


def engine(messages, agent, num_agents=1, stop_sequences=None):
    del num_agents, stop_sequences
    responses = []
    for msg in messages:
        req_messages = msg if isinstance(msg, list) else [msg]
        common_kwargs = {
            "messages": req_messages,
            "model": agent.api_model,
        }
        use_gpt5 = str(agent.api_model).startswith("gpt-5")
        chat_completion = _chat_completions_create_with_retry(agent, common_kwargs, use_gpt5)
        _accumulate_usage(agent, chat_completion)
        choice = chat_completion.choices[0]
        text, finish = _extract_choice_text(choice)
        if not text:
            print(
                f"[API] empty message.content (model={agent.api_model}, "
                f"finish_reason={finish})"
            )
        responses.append(text)
    return responses


def get_agents(args):
    return OpenAIWrapper(args)
