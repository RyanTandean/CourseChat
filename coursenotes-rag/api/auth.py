"""Work out who is calling, from the token Supabase Auth gives a signed-in user."""
from functools import lru_cache
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api import settings

_bearer = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _keys() -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{settings.SUPABASE_URL}/auth/v1/.well-known/jwks.json", timeout=10)


def signing_key(token: str):
    return _keys().get_signing_key_from_jwt(token).key


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    """Return the user's id, or refuse the request.

    Only public-key algorithms are accepted. Projects still on Supabase's legacy
    shared secret must switch to signing keys in the Supabase dashboard.
    """
    refused = HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
    if credentials is None:
        raise refused
    try:
        claims = jwt.decode(
            credentials.credentials,
            signing_key(credentials.credentials),
            algorithms=["ES256", "RS256"],
            audience="authenticated",
            issuer=f"{settings.SUPABASE_URL}/auth/v1",
            options={"require": ["exp", "sub", "aud", "iss"]},
        )
        return str(UUID(claims["sub"]))  # used in storage paths, so it must be a real id
    except jwt.PyJWKClientConnectionError as e:
        raise HTTPException(503, "Sign-in is unavailable. Try again soon.") from e
    except (jwt.PyJWTError, ValueError) as e:
        raise refused from e
