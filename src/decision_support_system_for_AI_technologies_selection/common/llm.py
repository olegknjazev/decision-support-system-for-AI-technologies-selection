import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env", override=True)


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


upstream_model = require_env("LLM_NAME")

llm_model = LiteLlm(
    model=f"ollama_chat/{upstream_model}",
    # model=f"openai/{upstream_model}",
    api_base=require_env("EXTERNAL_URL").rstrip("/"),
    # api_key=require_env("OPENAI_API_KEY"),
    reasoning_effort="low",
    temperature=0.0,
)