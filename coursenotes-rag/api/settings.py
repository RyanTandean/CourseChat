"""Limits and settings for the API, overridable in .env."""
import os

from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()
]

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB") or 25)
MAX_PAGES = int(os.getenv("MAX_PAGES") or 400)
MAX_COURSES = int(os.getenv("MAX_COURSES") or 20)
MAX_MARKS = int(os.getenv("MAX_MARKS") or 2000)  # per course

# per user, per UTC day
DAILY_LIMITS = {
    "upload": int(os.getenv("DAILY_UPLOADS") or 20),
    "quiz": int(os.getenv("DAILY_QUIZZES") or 10),
    "chat": int(os.getenv("DAILY_CHATS") or 30),
    "coach": int(os.getenv("DAILY_COACH") or 10),
    "grade": int(os.getenv("DAILY_GRADES") or 60),
}
