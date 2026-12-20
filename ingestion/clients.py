"""Lazily created, cached Gemini and Supabase clients.

Nothing here runs at import time, and `.env` is not read here: entrypoints
call `dotenv.load_dotenv()` themselves, which keeps tests hermetic.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from google.genai import Client as GenAIClient
    from supabase import Client as SupabaseClient

__all__ = ["MissingConfigError", "get_genai_client", "get_supabase_client"]


class MissingConfigError(RuntimeError):
    """A required environment variable is not set."""


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingConfigError(f"Environment variable {name} is not set (see .env.example)")
    return value


@lru_cache(maxsize=1)
def get_genai_client() -> GenAIClient:
    from google import genai

    return genai.Client(api_key=_require("GEMINI_API_KEY"))


@lru_cache(maxsize=1)
def get_supabase_client() -> SupabaseClient:
    from supabase import create_client

    return create_client(_require("SUPABASE_URL"), _require("SUPABASE_SERVICE_ROLE_KEY"))
