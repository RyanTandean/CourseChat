"""Uploaded PDFs in Supabase Storage. Connects on first use, so importing is fast."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

STORAGE_BUCKET = "course-pdfs"


@lru_cache(maxsize=1)
def client():
    from supabase import create_client

    # the service role key bypasses row-level security, so never send it to a browser
    return create_client(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_KEY", ""))


def bucket():
    return client().storage.from_(STORAGE_BUCKET)
