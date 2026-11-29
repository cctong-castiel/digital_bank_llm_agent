import os

from dotenv import load_dotenv
from transformers import pipeline

load_dotenv(override=True)

LLM_CHOICE = (os.getenv("LLM_CHOICE") or "default").strip()
VLLM_API_KEY = (os.getenv("VLLM_API_KEY") or "VLLM_API_KEY").strip()
SGLANG_API_KEY = (os.getenv("SGLANG_API_KEY") or "SGLANG_API_KEY").strip()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "GEMINI_API_KEY").strip()
MODEL_NAME = (os.getenv("MODEL_NAME") or "gemini-3.8-flash").strip()
SGLANG_URL = os.getenv("SGLANG_BASE_URL") or "http://localhost:30000/v1"
VLLM_URL = os.getenv("VLLM_BASE_URL") or "http://localhost:8000/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


# summarizer (lazily initialized to avoid downloading/loading a 4B model on import)
SUMMARIZED_TEXT_MODEL = "Qwen/Qwen3-4B"
_summarizer = None


def get_summarizer():
    global _summarizer
    if _summarizer is None:
        _summarizer = pipeline("summarization", model=SUMMARIZED_TEXT_MODEL)
    return _summarizer


