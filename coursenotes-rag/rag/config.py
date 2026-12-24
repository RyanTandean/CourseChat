import os

from dotenv import load_dotenv

load_dotenv()  # so overrides in .env are visible before the values below are read

# Model names. Override any of these in .env, so a retired model is a settings change.
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME") or "openai/gpt-oss-120b"

# TODO: Groq retired this model on 2026-07-17. Choose a replacement and test it on real
# images first: a model that adds commentary would write that commentary into the index.
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME") or "meta-llama/llama-4-scout-17b-16e-instruct"

# Changing this means re-ingesting everything: stored vectors only match queries
# embedded by the same model.
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME") or "all-MiniLM-L6-v2"

CHROMA_PATH = "./chroma_db"
CONVERSATIONS_PATH = "./data/conversations"
PDF_STORAGE_PATH = "./data/notes"

# Hides upload and delete. Set DEMO_MODE=true on any public deployment until
# accounts exist, because every visitor shares the same courses.
DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
