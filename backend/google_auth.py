"""
Sign in with Google: checks the ID token the Google button gives the browser.

Only GOOGLE_CLIENT_ID is needed (it is public; there is no client secret in
this flow). Without it the feature is off and the button is not shown.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import jwt
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

GOOGLE_CERTS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUERS = ["https://accounts.google.com", "accounts.google.com"]

_keys = jwt.PyJWKClient(GOOGLE_CERTS_URL, cache_keys=True, lifespan=3600, timeout=8)


class GoogleUnavailable(Exception):
    """Google's public keys couldn't be fetched."""


@dataclass
class GoogleIdentity:
    sub: str              # Google's permanent id for the account
    email: str
    authoritative: bool   # Google itself runs this mailbox (Gmail or Workspace)


def client_id() -> str:
    return (os.getenv("GOOGLE_CLIENT_ID") or "").strip()


def verify_credential(credential: str) -> GoogleIdentity:
    """Raises ValueError for a token that isn't valid for this site."""
    audience = client_id()
    if not audience:
        raise ValueError("Google sign-in is not configured.")
    try:
        key = _keys.get_signing_key_from_jwt(credential).key
        claims = jwt.decode(
            credential, key, algorithms=["RS256"], audience=audience, issuer=GOOGLE_ISSUERS,
            leeway=30, options={"require": ["exp", "iat", "aud", "iss", "sub"]},
        )
    except jwt.PyJWKClientConnectionError as exc:
        raise GoogleUnavailable(str(exc)) from exc
    except jwt.PyJWTError as exc:
        raise ValueError(f"invalid Google token: {type(exc).__name__}") from exc
    email = str(claims.get("email") or "").strip().lower()
    if not email or claims.get("email_verified") not in (True, "true"):
        raise ValueError("the Google account has no verified email")
    return GoogleIdentity(
        sub=str(claims["sub"]), email=email,
        authoritative=email.endswith("@gmail.com") or bool(claims.get("hd")),
    )
