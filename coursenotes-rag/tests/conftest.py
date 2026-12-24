"""Shared test setup.

Importing rag.ingest and rag.retriever creates real Supabase, Groq and embedding
objects. These fakes are installed before any import, so tests need no network
and can never reach the real accounts in .env.
"""
import os
from unittest.mock import MagicMock

# load_dotenv() does not override variables that are already set, so these win
# over whatever is in .env.
os.environ.update({
    "GROQ_API_KEY": "test-key",
    "SUPABASE_CONNECTION_STRING": "postgresql+psycopg://test:test@127.0.0.1:1/test",
    "SUPABASE_DB_URL": "postgresql://test:test@127.0.0.1:1/test",
    "SUPABASE_URL": "http://127.0.0.1:1",
    "SUPABASE_SERVICE_KEY": "test-key",
    "HF_TOKEN": "",
    "DEMO_MODE": "false",
})

import sys

import supabase

# replaced whole, because importing it loads PyTorch
sys.modules["langchain_huggingface"] = MagicMock(name="langchain_huggingface")
supabase.create_client = MagicMock(name="create_client")
