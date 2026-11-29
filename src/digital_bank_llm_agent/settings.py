import os

from dotenv import load_dotenv
from transformers import pipeline

load_dotenv(override=True)

LLM_CHOICE = os.getenv("LLM_CHOICE") or "default"
VLLM_API_KEY = os.getenv("VLLM_API_KEY") or "VLLM_API_KEY"
SGLANG_API_KEY = os.getenv("SGLANG_API_KEY") or "SGLANG_API_KEY"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "GEMINI_API_KEY"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-7B-Instruct"
SGLANG_URL = os.getenv("SGLANG_BASE_URL") or "http://localhost:30000/v1"
VLLM_URL = os.getenv("VLLM_BASE_URL") or "http://localhost:8000/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


# summarizer
SUMMARIZED_TEXT_MODEL = "Qwen/Qwen3-4B"
summarizer = pipeline("summarization", model=SUMMARIZED_TEXT_MODEL)

