import re
import os
import json
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential, before_sleep_log


load_dotenv()

logger = logging.getLogger(__name__)

# Define retry strategy parameters
RETRY_TIMES = int(os.getenv('RETRY_TIMES', '3'))
WAIT_TIME_LOWER = int(os.getenv('WAIT_TIME_LOWER', '1'))
WAIT_TIME_UPPER = int(os.getenv('WAIT_TIME_UPPER', '10'))

OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
MODEL = os.getenv('OPENAI_MODEL')


common_params = {}

if os.getenv('OPENAI_MAX_TOKENS'):
    common_params["max_tokens"] = int(os.getenv('OPENAI_MAX_TOKENS'))

if os.getenv('OPENAI_TEMPERATURE'):
    common_params["temperature"] = float(os.getenv('OPENAI_TEMPERATURE'))

if os.getenv('OPENAI_TIMEOUT'):
    common_params["timeout"] = int(os.getenv('OPENAI_TIMEOUT'))


def _load_toml(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(path.read_text(encoding="utf-8"))

    data: dict = {}
    current = data
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = data
            for part in line[1:-1].split("."):
                key = part.strip().strip('"')
                current = current.setdefault(key, {})
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().strip('"')
        value = value.strip()
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        elif value.lower() in {"true", "false"}:
            value = value.lower() == "true"
        elif value.isdigit():
            value = int(value)
        current[key] = value
    return data


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _codex_home() -> Path:
    return Path(os.getenv("CODEX_HOME", "~/.codex")).expanduser()


def _load_codex_openai_config() -> dict:
    codex_home = _codex_home()
    config_path = Path(os.getenv("CODEX_CONFIG_PATH", codex_home / "config.toml")).expanduser()
    auth_path = Path(os.getenv("CODEX_AUTH_PATH", codex_home / "auth.json")).expanduser()

    config = _load_toml(config_path)
    provider_name = config.get("model_provider", "OpenAI")
    provider = config.get("model_providers", {}).get(provider_name, {})
    auth = json.loads(auth_path.read_text(encoding="utf-8"))

    api_key = auth.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(f"No OPENAI_API_KEY found in {auth_path} or environment")

    return {
        "model": os.getenv("JUDGE_OPENAI_MODEL") or config.get("model"),
        "base_url": os.getenv("JUDGE_OPENAI_BASE_URL") or provider.get("base_url"),
        "api_key": api_key,
        "wire_api": os.getenv("JUDGE_OPENAI_WIRE_API") or provider.get("wire_api", "responses"),
        "service_tier": os.getenv("JUDGE_OPENAI_SERVICE_TIER") or config.get("service_tier"),
    }


def _openai_client(base_url: str | None, api_key: str | None, timeout: int | None = None) -> OpenAI:
    kwargs = {
        "base_url": base_url,
        "api_key": api_key,
    }
    if timeout:
        kwargs["timeout"] = timeout
    return OpenAI(**kwargs)


def _answer_params() -> dict:
    params = {}
    if os.getenv('OPENAI_MAX_TOKENS'):
        params["max_tokens"] = int(os.getenv('OPENAI_MAX_TOKENS'))
    if os.getenv('OPENAI_TEMPERATURE'):
        params["temperature"] = float(os.getenv('OPENAI_TEMPERATURE'))
    if os.getenv('OPENAI_TIMEOUT'):
        params["timeout"] = int(os.getenv('OPENAI_TIMEOUT'))
    return params


def _judge_params_for_responses(service_tier: str | None = None) -> dict:
    params = {}
    max_tokens = os.getenv("JUDGE_OPENAI_MAX_TOKENS") or os.getenv("OPENAI_MAX_TOKENS")
    temperature = os.getenv("JUDGE_OPENAI_TEMPERATURE")

    if max_tokens:
        params["max_output_tokens"] = int(max_tokens)
    if temperature:
        params["temperature"] = float(temperature)
    if service_tier:
        params["service_tier"] = service_tier
    return params


def _judge_timeout() -> int | None:
    value = os.getenv("JUDGE_OPENAI_TIMEOUT") or os.getenv("OPENAI_TIMEOUT")
    return int(value) if value else None


def _json_from_text(content: str):
    match = re.search(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL)
    if not match:
        match = re.search(r"```\s*(\{.*?\})\s*```", content, re.DOTALL)
    if match:
        return json.loads(match.group(1).strip())

    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        return json.loads(content[start:end + 1])

    raise ValueError(f"No JSON object found in model output: {content}")


def _extract_response_delta(event) -> str:
    event_type = getattr(event, "type", None)
    if event_type in {"response.output_text.delta", "response.output_text.done", "response.refusal.delta"}:
        return getattr(event, "delta", "") or ""

    if isinstance(event, dict):
        event_type = event.get("type")
        if event_type in {"response.output_text.delta", "response.refusal.delta"}:
            return event.get("delta", "") or ""
        if event_type == "response.output_text.done":
            return event.get("text", "") or ""
    return ""


def _extract_response_text(response) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    if isinstance(response, dict):
        output_text = response.get("output_text")
        if output_text:
            return output_text
        output = response.get("output", [])
    else:
        output = getattr(response, "output", [])

    chunks = []
    for item in output or []:
        content = item.get("content", []) if isinstance(item, dict) else getattr(item, "content", [])
        for part in content or []:
            if isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(part, "text", None)
            if text:
                chunks.append(text)
    return "".join(chunks)


def _stream_responses_request(prompt: str, cfg: dict) -> str:
    client = _openai_client(cfg["base_url"], cfg["api_key"], timeout=_judge_timeout())
    stream = client.responses.create(
        model=cfg["model"],
        input=prompt,
        stream=True,
        **_judge_params_for_responses(cfg.get("service_tier"))
    )

    chunks = []
    completed_text = ""
    for event in stream:
        delta = _extract_response_delta(event)
        if delta:
            chunks.append(delta)
            continue

        event_type = getattr(event, "type", None)
        if isinstance(event, dict):
            event_type = event.get("type")
            response = event.get("response")
        else:
            response = getattr(event, "response", None)
        if event_type == "response.completed" and response:
            completed_text = _extract_response_text(response)

    if completed_text and not chunks:
        return completed_text
    return "".join(chunks)


def _stream_chat_request(prompt: str, cfg: dict) -> str:
    client = _openai_client(cfg["base_url"], cfg["api_key"], timeout=_judge_timeout())
    params = {}
    max_tokens = os.getenv("JUDGE_OPENAI_MAX_TOKENS") or os.getenv("OPENAI_MAX_TOKENS")
    temperature = os.getenv("JUDGE_OPENAI_TEMPERATURE")
    if max_tokens:
        params["max_tokens"] = int(max_tokens)
    if temperature:
        params["temperature"] = float(temperature)

    stream = client.chat.completions.create(
        model=cfg["model"],
        messages=[{'role': 'user', 'content': prompt}],
        stream=True,
        **params,
    )

    chunks = []
    for event in stream:
        delta = event.choices[0].delta.content if event.choices else None
        if delta:
            chunks.append(delta)
    return "".join(chunks)


def _judge_request(prompt: str) -> str:
    if _bool_env("JUDGE_USE_CODEX_CONFIG", False):
        cfg = _load_codex_openai_config()
    else:
        cfg = {
            "model": os.getenv("JUDGE_OPENAI_MODEL") or MODEL,
            "base_url": os.getenv("JUDGE_OPENAI_BASE_URL") or OPENAI_BASE_URL,
            "api_key": os.getenv("JUDGE_OPENAI_API_KEY") or OPENAI_API_KEY,
            "wire_api": os.getenv("JUDGE_OPENAI_WIRE_API", "chat"),
            "service_tier": os.getenv("JUDGE_OPENAI_SERVICE_TIER"),
        }

    if not cfg.get("model") or not cfg.get("base_url") or not cfg.get("api_key"):
        raise ValueError("Judge model, base_url, and api_key must be configured")

    if cfg.get("wire_api") == "responses":
        return _stream_responses_request(prompt, cfg)
    return _stream_chat_request(prompt, cfg)


@retry(
    wait=wait_random_exponential(min=WAIT_TIME_LOWER, max=WAIT_TIME_UPPER), 
    stop=stop_after_attempt(RETRY_TIMES), 
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING)
)
def llm_request(prompt):
    """
    Sends a request to the specified language model with a given prompt.

    Args:
        prompt (str): The input text or message to send to the model.

    Returns:
        str: The response generated by the model.
    """

    client = _openai_client(OPENAI_BASE_URL, OPENAI_API_KEY)
    response_obj = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                'role': 'user', 
                'content': prompt
            }
        ],
        **_answer_params()
    )

    return response_obj.choices[0].message.content

@retry(
    wait=wait_random_exponential(min=WAIT_TIME_LOWER, max=WAIT_TIME_UPPER),
    stop=stop_after_attempt(RETRY_TIMES),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING)
)
def llm_request_for_json(prompt):

    content = _judge_request(prompt) or ""
    return _json_from_text(content)


if __name__ == '__main__':
    r = llm_request_for_json('hello')
    print(r)
