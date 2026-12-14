"""MAL OAuth 2 (PKCE) for reading your own list via ``/users/@me/animelist``.

MAL only supports the ``plain`` PKCE method, so the code challenge *is* the
code verifier. Flow (driven by ``animerec auth``):

1. ``verifier = new_code_verifier()``; open ``authorize_url(client_id, verifier)``.
2. After approving, MAL redirects to the app's redirect URL with ``?code=...``.
3. ``exchange_code(...)`` trades the code for tokens; ``save_token(cfg, tok)``.
4. Later, ``load_token(cfg)`` returns a valid access token, refreshing it when expired.

The client id comes from ``MAL_CLIENT_ID`` and the secret from ``MAL_CLIENT_SECRET``
(both in ``.env``). Tokens are stored in ``data/cache/mal_token.json`` (gitignored).
Secrets and tokens are never logged.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

if TYPE_CHECKING:  # pragma: no cover
    from animerec.config import Config

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://myanimelist.net/v1/oauth2/authorize"
TOKEN_URL = "https://myanimelist.net/v1/oauth2/token"
TOKEN_FILE = "mal_token.json"
EXPIRY_MARGIN_SECONDS = 300          # refresh a little before the token actually expires


class AuthError(RuntimeError):
    """OAuth exchange or refresh failed."""


def new_code_verifier(length: int = 128) -> str:
    """A random PKCE code verifier (43..128 URL-safe characters)."""
    if not 43 <= length <= 128:
        raise ValueError("PKCE verifiers must be 43..128 characters")
    return secrets.token_urlsafe(length)[:length]


def authorize_url(client_id: str, verifier: str, *, state: str | None = None,
                  redirect_uri: str | None = None) -> str:
    """URL the user opens to approve access (plain PKCE: challenge == verifier)."""
    params = {"response_type": "code", "client_id": client_id,
              "code_challenge": verifier, "code_challenge_method": "plain"}
    if state:
        params["state"] = state
    if redirect_uri:
        params["redirect_uri"] = redirect_uri
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


def exchange_code(client_id: str, client_secret: str | None, code: str, verifier: str, *,
                  redirect_uri: str | None = None,
                  transport: httpx.BaseTransport | None = None) -> dict:
    """Trade an authorization code for ``{access_token, refresh_token, expires_in, ...}``."""
    form = {"client_id": client_id, "grant_type": "authorization_code",
            "code": code, "code_verifier": verifier}
    if client_secret:
        form["client_secret"] = client_secret
    if redirect_uri:
        form["redirect_uri"] = redirect_uri
    return _token_request(form, transport)


def refresh(client_id: str, client_secret: str | None, refresh_token: str, *,
            transport: httpx.BaseTransport | None = None) -> dict:
    """Use a refresh token to get a new token set."""
    form = {"client_id": client_id, "grant_type": "refresh_token",
            "refresh_token": refresh_token}
    if client_secret:
        form["client_secret"] = client_secret
    return _token_request(form, transport)


def token_path(cfg: "Config") -> Path:
    """``data/cache/mal_token.json`` under the configured cache dir."""
    return cfg.path("cache") / TOKEN_FILE


def save_token(cfg: "Config", token_json: dict) -> Path:
    """Write the token set atomically (adds ``expires_at`` if missing). Returns the path."""
    tok = _with_expiry(dict(token_json))
    path = token_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(tok, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:  # pragma: no cover - best effort (Windows ignores most modes)
        pass
    os.replace(tmp, path)
    logger.info("Saved MAL OAuth token to %s", path)
    return path


def load_token(cfg: "Config", *, transport: httpx.BaseTransport | None = None,
               now: Callable[[], float] = time.time) -> str | None:
    """A valid access token, or ``None`` when there is no token (or refreshing failed).

    Expired tokens (or tokens within ``EXPIRY_MARGIN_SECONDS`` of expiry) are
    refreshed with ``MAL_CLIENT_ID`` / ``MAL_CLIENT_SECRET`` and saved back.
    """
    path = token_path(cfg)
    if not path.exists():
        return None
    try:
        tok = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Token file %s is unreadable; run `animerec auth` again", path)
        return None
    access = tok.get("access_token")
    expires_at = float(tok.get("expires_at") or 0.0)
    if access and expires_at - EXPIRY_MARGIN_SECONDS > now():
        return access
    refresh_token = tok.get("refresh_token")
    if not refresh_token:
        logger.warning("MAL token expired and has no refresh token; run `animerec auth` again")
        return None
    client_id = os.environ.get("MAL_CLIENT_ID", "").strip()
    if not client_id:
        logger.warning("MAL_CLIENT_ID is not set; cannot refresh the OAuth token")
        return None
    try:
        new = refresh(client_id, client_secret(), refresh_token, transport=transport)
    except (AuthError, httpx.HTTPError) as exc:
        logger.warning("Refreshing the MAL token failed (%s); run `animerec auth` again",
                       type(exc).__name__)
        return None
    new.setdefault("refresh_token", refresh_token)
    save_token(cfg, new)
    return new.get("access_token")


def client_secret() -> str | None:
    """``MAL_CLIENT_SECRET`` from the environment (``None`` if unset; some app types have none)."""
    value = os.environ.get("MAL_CLIENT_SECRET", "").strip()
    return value or None


def parse_code(pasted: str) -> str:
    """Accept either the bare code or the whole redirect URL containing ``?code=...``."""
    pasted = pasted.strip()
    if "code=" in pasted:
        query = urlparse(pasted).query or pasted.split("?", 1)[-1]
        codes = parse_qs(query).get("code")
        if codes:
            return codes[0]
    return pasted


def interactive_login(cfg: "Config", *, prompt: Callable[[str], str] = input,
                      transport: httpx.BaseTransport | None = None) -> Path:
    """Run the whole PKCE flow in a terminal and save the token. Returns the token path.

    ``prompt`` shows a message and returns the user's answer (``input`` by default).
    """
    from animerec.config import mal_client_id

    cid = mal_client_id()
    verifier = new_code_verifier()
    state = secrets.token_urlsafe(16)
    url = authorize_url(cid, verifier, state=state)
    answer = prompt("Open this URL in a browser, approve access, then paste the code "
                    f"(or the whole redirect URL):\n{url}\n> ")
    code = parse_code(answer)
    if not code:
        raise AuthError("no authorization code given")
    tok = exchange_code(cid, client_secret(), code, verifier, transport=transport)
    return save_token(cfg, tok)


# ---------------------------------------------------------------------- helpers
def _with_expiry(tok: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    if "expires_at" not in tok and "expires_in" in tok:
        tok["expires_at"] = (time.time() if now is None else now) + float(tok["expires_in"])
    return tok


def _token_request(form: dict[str, str], transport: httpx.BaseTransport | None) -> dict:
    with httpx.Client(transport=transport, timeout=30.0) as http:
        resp = http.post(TOKEN_URL, data=form)
    if resp.status_code != 200:
        # error bodies are e.g. {"error": "invalid_grant", "message": "..."}; never echo the form
        try:
            body = resp.json()
        except ValueError:
            body = {}
        err = str(body.get("error", "unknown_error")) if isinstance(body, dict) else "unknown_error"
        raise AuthError(f"MAL token endpoint returned HTTP {resp.status_code} ({err})")
    tok = resp.json()
    if "access_token" not in tok:
        raise AuthError("MAL token response has no access_token")
    return _with_expiry(tok)
