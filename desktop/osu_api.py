"""osu! API v2 client for the native desktop UI.

OAuth2 over plain stdlib urllib with a thread-safe bearer-token cache, an
OS-keyring credential store, and a small normalization layer that turns the
API payloads used by the importer into plain snake_case dictionaries. Two
grants are supported:

- app-only ``client_credentials`` (scope ``public``), using the client ID and
  secret entered by the user;
- direct user sign-in through the osu! website in the system browser
  (authorization code grant with PKCE S256, scope ``public identify``),
  redirecting back to a loopback listener and storing the user's access and
  refresh tokens in the OS keyring. A stored user session takes precedence
  over the app-only token and is refreshed automatically.

Endpoints used:

- ``GET /oauth/authorize`` (browser sign-in)
- ``POST /oauth/token`` (client_credentials, authorization_code, refresh_token)
- ``GET /api/v2/me`` -> signed-in user profile
- ``GET /api/v2/tags`` -> tag dictionary (``tag_types`` + ``tags``)
- ``GET /api/v2/beatmapsets/{id}`` -> beatmapset with per-difficulty tag votes
- ``GET /api/v2/beatmaps/lookup?id={id}`` -> single beatmap lookup

API facts encoded here: ``top_tag_ids`` are per-difficulty ``[{tag_id, count}]``
objects on each beatmap of a beatmapset; ``tags`` on a beatmapset is the
mapper-supplied string (kept separate from the voted tags). App-only support
for ``top_tag_ids`` is not confirmed server-side, so API errors are surfaced
transparently as ``OsuApiError`` (status, endpoint) instead of being swallowed.
Transport, browser opening and credential storage are injectable for tests,
and neither client secrets, authorization codes, bearer tokens nor refresh
tokens ever appear in log records or exception messages.
"""

from __future__ import annotations

import base64
import hashlib
import html
import http.server
import json
import logging
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://osu.ppy.sh"
API_PREFIX = "/api/v2"
TOKEN_ENDPOINT = "/oauth/token"
AUTHORIZE_ENDPOINT = "/oauth/authorize"
DEFAULT_SCOPES = "public identify"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:53134/callback"
LOGIN_TIMEOUT_SECONDS = 300.0
CALLBACK_POLL_SECONDS = 0.2
USER_AGENT = "Mapperatorinator-Desktop (osu! API v2)"
# Refresh tokens this many seconds before they expire (capped at half the ttl).
TOKEN_MARGIN_SECONDS = 60.0
_MAX_ERROR_DETAIL = 300

KEYRING_SERVICE = "Mapperatorinator/osu-api"
CLIENT_ID_KEY = "client-id"
CLIENT_SECRET_KEY = "client-secret"
USER_SESSION_KEY = "user-session"
REDIRECT_URI_KEY = "redirect-uri"

__all__ = [
    "API_PREFIX", "AUTHORIZE_ENDPOINT", "CLIENT_ID_KEY", "CLIENT_SECRET_KEY",
    "DEFAULT_BASE_URL", "DEFAULT_REDIRECT_URI", "DEFAULT_SCOPES",
    "KEYRING_SERVICE", "LOGIN_TIMEOUT_SECONDS", "REDIRECT_URI_KEY", "TOKEN_ENDPOINT",
    "USER_SESSION_KEY",
    "CredentialStore", "InMemoryCredentialStore", "KeyringCredentialStore",
    "OsuApiClient", "OsuApiError", "OsuAuthError", "UrllibTransport",
    "build_authorize_url", "clear_credentials", "clear_user_session",
    "default_credential_store", "load_credentials", "load_redirect_uri",
    "load_user_session",
    "normalize_beatmap", "normalize_beatmapset", "normalize_tags",
    "normalize_user", "store_credentials", "store_redirect_uri",
    "tag_dictionary_from_tags", "validate_redirect_uri",
]


class OsuApiError(RuntimeError):
    """osu! API client failure (network, HTTP status, or unexpected payload).

    Attributes:
        status: HTTP status code when the failure came from an HTTP response,
            otherwise None.
        endpoint: API path with query (e.g. "/api/v2/beatmapsets/1") when known.
    """

    def __init__(self, message, *, status=None, endpoint=None):
        super().__init__(message)
        self.status = status
        self.endpoint = endpoint


class OsuAuthError(OsuApiError):
    """osu! OAuth token or credential failure (token endpoint, missing creds)."""


class CredentialStore:
    """Adapter interface for persisting osu! API credentials.

    Keys are CLIENT_ID_KEY / CLIENT_SECRET_KEY and values are plain strings;
    ``get`` returns the stored string or None when the entry is missing.
    """

    def get(self, key):
        raise NotImplementedError

    def set(self, key, value):
        raise NotImplementedError

    def delete(self, key):
        raise NotImplementedError


class InMemoryCredentialStore(CredentialStore):
    """Plain in-memory store; handy for tests and embedded GUI use."""

    def __init__(self, values=None):
        self._values = dict(values or {})
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            return self._values.get(key)

    def set(self, key, value):
        with self._lock:
            self._values[key] = str(value)

    def delete(self, key):
        with self._lock:
            self._values.pop(key, None)


class KeyringCredentialStore(CredentialStore):
    """Stores credentials under a namespaced service via the keyring default backend.

    Both accounts (client ID and secret) live under KEYRING_SERVICE (or a custom
    ``service`` name). ``backend`` injects a keyring-like object for tests; by
    default the ``keyring`` package is imported lazily on first use.
    """

    def __init__(self, service=KEYRING_SERVICE, backend=None):
        self.service = service
        self._backend = backend

    def _keyring(self):
        if self._backend is None:
            try:
                import keyring
            except ImportError as error:
                raise OsuAuthError(
                    "the 'keyring' package is required for the OS credential store; "
                    "install it (pip install keyring)"
                ) from error
            self._backend = keyring
        return self._backend

    def get(self, key):
        try:
            return self._keyring().get_password(self.service, key)
        except Exception as error:
            raise OsuAuthError(
                f"failed to read {key!r} from the system keyring ({self.service}): {_error_text(error)}"
            ) from error

    def set(self, key, value):
        try:
            self._keyring().set_password(self.service, key, value)
        except Exception as error:
            raise OsuAuthError(
                f"failed to store {key!r} in the system keyring ({self.service}): {_error_text(error)}"
            ) from error

    def delete(self, key):
        try:
            self._keyring().delete_password(self.service, key)
        except Exception as error:
            try:
                missing = self.get(key) is None
            except OsuApiError:
                missing = False
            if missing:
                return  # nothing stored (or the backend already dropped it)
            raise OsuAuthError(
                f"failed to remove {key!r} from the system keyring ({self.service}): {_error_text(error)}"
            ) from error


def default_credential_store() -> CredentialStore:
    """Return the OS-backed credential store (keyring default backend)."""
    return KeyringCredentialStore()


def store_credentials(client_id, client_secret, *, store=None) -> None:
    """Persist osu! API credentials; uses the OS keyring unless ``store`` is given.

    Changing the stored client ID invalidates a saved user sign-in session
    because refresh tokens are bound to the OAuth application that issued them.
    """
    client_id = str(_coerce_client_id(client_id))
    client_secret = _coerce_client_secret(client_secret)
    store = store if store is not None else default_credential_store()
    previous_id = store.get(CLIENT_ID_KEY)
    store.set(CLIENT_ID_KEY, client_id)
    store.set(CLIENT_SECRET_KEY, client_secret)
    if previous_id and str(previous_id) != client_id:
        clear_user_session(store=store)


def load_credentials(*, store=None) -> dict | None:
    """Return ``{"client_id": str, "client_secret": str}`` or None when unset."""
    store = store if store is not None else default_credential_store()
    client_id = store.get(CLIENT_ID_KEY)
    client_secret = store.get(CLIENT_SECRET_KEY)
    if not client_id or not client_secret:
        return None
    return {"client_id": str(client_id), "client_secret": str(client_secret)}


def clear_credentials(*, store=None) -> None:
    """Remove stored osu! API credentials and any user sign-in session."""
    store = store if store is not None else default_credential_store()
    store.delete(CLIENT_ID_KEY)
    store.delete(CLIENT_SECRET_KEY)
    clear_user_session(store=store)
    store.delete(REDIRECT_URI_KEY)


def store_redirect_uri(redirect_uri, *, store=None) -> str:
    """Persist the validated loopback redirect URI used for browser sign-in."""
    value = validate_redirect_uri(redirect_uri)
    store = store if store is not None else default_credential_store()
    store.set(REDIRECT_URI_KEY, value)
    return value


def load_redirect_uri(*, store=None) -> str | None:
    """Return the saved redirect URI, or None when unset or no longer valid."""
    store = store if store is not None else default_credential_store()
    raw = store.get(REDIRECT_URI_KEY)
    if not raw:
        return None
    try:
        return validate_redirect_uri(raw)
    except ValueError:
        return None


def load_user_session(*, store=None) -> dict | None:
    """Return the stored browser sign-in session, or None when signed out.

    The session is kept in the credential store as one JSON string holding the
    access token, refresh token, expiry metadata, and the minimal public user
    profile shown in the UI. Malformed stored sessions raise OsuAuthError
    instead of being silently ignored.
    """
    store = store if store is not None else default_credential_store()
    raw = store.get(USER_SESSION_KEY)
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise OsuAuthError("stored osu! sign-in session is unusable; sign out and sign in again") from error
    if not isinstance(payload, dict):
        raise OsuAuthError("stored osu! sign-in session is unusable; sign out and sign in again")
    access_token = payload.get("access_token")
    refresh_token = payload.get("refresh_token")
    if not isinstance(access_token, str) or not access_token:
        raise OsuAuthError("stored osu! sign-in session is unusable; sign out and sign in again")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise OsuAuthError("stored osu! sign-in session is unusable; sign out and sign in again")
    expires_at = payload.get("expires_at")
    expires_in = payload.get("expires_in")
    if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
        expires_at = 0.0
    if isinstance(expires_in, bool) or not isinstance(expires_in, (int, float)) or expires_in <= 0:
        expires_in = 0.0
    user = payload.get("user")
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_at": float(expires_at),
        "expires_in": float(expires_in),
        "user": dict(user) if isinstance(user, dict) else None,
    }


def clear_user_session(*, store=None) -> None:
    """Remove the stored browser sign-in session (missing entries are tolerated)."""
    store = store if store is not None else default_credential_store()
    store.delete(USER_SESSION_KEY)


class UrllibTransport:
    """Default transport: urllib.request.urlopen with a timeout.

    A transport is any callable accepting a urllib.request.Request and returning
    an object with ``.status`` (int) and ``.read() -> bytes`` that raises
    urllib.error.HTTPError for HTTP-level failures, like urlopen does.
    """

    def __init__(self, timeout=30.0):
        self.timeout = timeout

    def __call__(self, request):
        return urllib.request.urlopen(request, timeout=self.timeout)


class OsuApiClient:
    """Thread-safe osu! API v2 client (OAuth2 bearer auth).

    Credentials resolve in order: explicit constructor arguments, the in-memory
    override from set_credentials(), then the credential store (OS keyring by
    default). When the credential store holds a browser sign-in session, its
    user access token is used and refreshed with the stored refresh token;
    otherwise bearer tokens are fetched from ``POST /oauth/token`` with
    ``grant_type=client_credentials`` and ``scope=public``. Tokens are cached
    until shortly before expiry behind a lock, and refetched once after an API
    401 response.

    ``login_with_browser()`` runs the authorization code grant: it opens the
    osu! website in the system browser, waits for the loopback callback with
    state + PKCE verification, exchanges the code, fetches the signed-in
    profile and stores the user session in the credential store.

    Methods return ordinary dictionaries via the normalize_* helpers below;
    API/network/payload failures raise OsuApiError (never swallowed), and
    neither secrets nor tokens are logged or embedded into error messages.
    """

    def __init__(self, client_id=None, client_secret=None, *, credential_store=None,
                 transport=None, base_url=DEFAULT_BASE_URL, timeout=30.0, clock=None,
                 wall_clock=None):
        if (client_id is None) != (client_secret is None):
            raise ValueError("client_id and client_secret must be provided together")
        self._explicit_credentials = None
        if client_id is not None:
            self._explicit_credentials = (_coerce_client_id(client_id), _coerce_client_secret(client_secret))
        self._credential_store = credential_store
        self._transport = transport if transport is not None else UrllibTransport(timeout)
        self._base_url = base_url.rstrip("/")
        self._clock = clock if clock is not None else time.monotonic
        self._wall_clock = wall_clock if wall_clock is not None else time.time
        self._token_lock = threading.Lock()
        self._cached_token = None
        self._token_expires_at = 0.0
        self._force_token_refresh = False

    def set_credentials(self, client_id, client_secret):
        """Replace the in-memory credentials and drop the cached token.

        Does not touch the OS keyring; use osu_api.store_credentials() to persist.
        """
        self._explicit_credentials = (_coerce_client_id(client_id), _coerce_client_secret(client_secret))
        self.clear_token_cache()

    def clear_token_cache(self):
        """Forget the cached bearer token (the next request fetches a fresh one)."""
        with self._token_lock:
            self._cached_token = None
            self._token_expires_at = 0.0
            self._force_token_refresh = False

    def sign_out(self):
        """Remove the stored browser sign-in session and forget cached tokens."""
        with self._token_lock:
            self._cached_token = None
            self._token_expires_at = 0.0
            self._force_token_refresh = False
            clear_user_session(store=self._store())

    def fetch_tags(self, *, include_raw=False) -> dict:
        """GET /api/v2/tags -> normalized tag dictionary (see normalize_tags)."""
        return normalize_tags(self.get_json("/tags"), include_raw=include_raw)

    def fetch_tag_dictionary(self) -> dict:
        """GET /api/v2/tags -> plain ``{tag_id: tag_name}`` mapping for joins."""
        return tag_dictionary_from_tags(self.get_json("/tags"))

    def fetch_beatmapset(self, beatmapset_id, *, tag_dictionary=None, include_raw=False) -> dict:
        """GET /api/v2/beatmapsets/{id} -> normalized beatmapset (normalize_beatmapset)."""
        path = f"/beatmapsets/{_coerce_id(beatmapset_id, 'beatmapset_id')}"
        return normalize_beatmapset(
            self.get_json(path), tag_dictionary=tag_dictionary, include_raw=include_raw)

    def fetch_beatmap(self, beatmap_id, *, tag_dictionary=None, include_raw=False) -> dict:
        """GET /api/v2/beatmaps/lookup?id={id} -> normalized beatmap (normalize_beatmap)."""
        beatmap_id = _coerce_id(beatmap_id, "beatmap_id")
        return normalize_beatmap(
            self.get_json("/beatmaps/lookup", query={"id": beatmap_id}),
            tag_dictionary=tag_dictionary, include_raw=include_raw)

    def fetch_current_user(self) -> dict:
        """GET /api/v2/me -> normalized signed-in user (normalize_user)."""
        return normalize_user(self.get_json("/me"))

    def get_json(self, path, *, query=None) -> dict:
        """Authorized GET against /api/v2 (``path`` like "/tags"); parsed JSON."""
        return self._request_json(path, query=query)

    def _request_json(self, path, *, query=None, retry_auth=True):
        endpoint = _endpoint(path, query)
        logger.debug("osu! API request GET %s", endpoint)
        request = urllib.request.Request(
            self._build_url(path, query),
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            method="GET",
        )
        request.add_header("Authorization", f"Bearer {self._token()}")
        try:
            response = self._transport(request)
        except urllib.error.HTTPError as error:
            if error.code == 401 and retry_auth:
                with self._token_lock:
                    self._cached_token = None
                    self._token_expires_at = 0.0
                    self._force_token_refresh = True
                return self._request_json(path, query=query, retry_auth=False)
            raise _http_api_error(error, endpoint) from error
        except OsuApiError:
            raise
        except AssertionError:
            raise
        except Exception as error:
            raise OsuApiError(
                f"osu! API request to {endpoint} failed: {_error_text(error)}", endpoint=endpoint) from error
        return _read_json(response, endpoint)

    def _token(self):
        with self._token_lock:
            token = self._cached_token
            if token and not self._force_token_refresh and self._clock() < self._token_expires_at:
                return token
            force_refresh = self._force_token_refresh
            self._force_token_refresh = False
            session = load_user_session(store=self._store())
            if session is not None:
                return self._user_token(session, force_refresh=force_refresh)
            client_id, client_secret = self._resolve_credentials()
            payload = self._request_token(client_id, client_secret)
            token, expires_in = self._validated_token_payload(payload)
            margin = min(TOKEN_MARGIN_SECONDS, expires_in / 2)
            self._cached_token = token
            self._token_expires_at = self._clock() + expires_in - margin
            logger.debug("osu! OAuth client-credentials token refreshed")
            return token

    def _store(self):
        if self._credential_store is None:
            self._credential_store = default_credential_store()
        return self._credential_store

    @staticmethod
    def _validated_token_payload(payload):
        token = payload.get("access_token")
        expires_in = payload.get("expires_in")
        if not isinstance(token, str) or not token:
            raise OsuAuthError("osu! OAuth token response did not include an access_token")
        if isinstance(expires_in, bool) or not isinstance(expires_in, (int, float)) or expires_in <= 0:
            raise OsuAuthError("osu! OAuth token response did not include a numeric expires_in")
        return token, expires_in

    def _user_token(self, session, *, force_refresh=False):
        """Return a valid user access token, refreshing it when needed (lock held)."""
        now = self._wall_clock()
        expires_at = session["expires_at"]
        expires_in = session["expires_in"]
        margin = min(TOKEN_MARGIN_SECONDS, expires_in / 2) if expires_in > 0 else 0.0
        if not force_refresh and session["access_token"] and now < expires_at - margin:
            remaining = max(0.0, expires_at - now)
            self._cached_token = session["access_token"]
            self._token_expires_at = self._clock() + remaining
            return self._cached_token
        return self._refresh_user_session(session)

    def _refresh_user_session(self, session):
        client_id, client_secret = self._resolve_credentials()
        try:
            payload = self._request_token_form({
                "grant_type": "refresh_token",
                "client_id": str(client_id),
                "client_secret": client_secret,
                "refresh_token": session["refresh_token"],
                "scope": DEFAULT_SCOPES,
            }, label="refresh-token")
        except OsuAuthError as error:
            if error.status in (400, 401) and "invalid_grant" in str(error).lower():
                self._cached_token = None
                self._token_expires_at = 0.0
                try:
                    clear_user_session(store=self._store())
                except OsuAuthError:
                    pass
                raise OsuAuthError(
                    "osu! sign-in is no longer valid; sign in with osu! again") from error
            raise
        token, expires_in = self._validated_token_payload(payload)
        refresh_token = payload.get("refresh_token")
        if refresh_token is not None and (not isinstance(refresh_token, str) or not refresh_token):
            raise OsuAuthError("osu! OAuth token response contained an empty refresh_token")
        if not refresh_token:
            refresh_token = session["refresh_token"]
        new_session = {
            "access_token": token,
            "refresh_token": refresh_token,
            "expires_in": float(expires_in),
            "expires_at": self._wall_clock() + float(expires_in),
            "user": session.get("user"),
        }
        self._save_user_session(new_session)
        margin = min(TOKEN_MARGIN_SECONDS, expires_in / 2)
        self._cached_token = token
        self._token_expires_at = self._clock() + expires_in - margin
        logger.debug("osu! OAuth user token refreshed")
        return token

    def _save_user_session(self, session):
        store = self._store()
        store.set(USER_SESSION_KEY, json.dumps(session, separators=(",", ":")))

    def _resolve_credentials(self):
        explicit = self._explicit_credentials
        if explicit:
            return explicit
        stored = load_credentials(store=self._store())
        if stored is not None:
            try:
                return _coerce_client_id(stored["client_id"]), _coerce_client_secret(stored["client_secret"])
            except ValueError as error:
                raise OsuAuthError(f"stored osu! API credentials are unusable: {error}") from error
        raise OsuAuthError(
            "osu! API credentials are not configured; call set_credentials() or "
            "osu_api.store_credentials(client_id, client_secret) first"
        )

    def _request_token(self, client_id, client_secret):
        body = json.dumps({
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
            "scope": "public",
        }).encode("utf-8")
        request = urllib.request.Request(
            self._base_url + TOKEN_ENDPOINT,
            data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json",
                     "User-Agent": USER_AGENT},
            method="POST",
        )
        return self._send_token_request(request, "client-credentials")

    def _request_token_form(self, fields, *, label):
        body = urllib.parse.urlencode(fields).encode("utf-8")
        request = urllib.request.Request(
            self._base_url + TOKEN_ENDPOINT,
            data=body,
            headers={"Accept": "application/json",
                     "Content-Type": "application/x-www-form-urlencoded",
                     "User-Agent": USER_AGENT},
            method="POST",
        )
        return self._send_token_request(request, label)

    def _send_token_request(self, request, label):
        logger.debug("osu! OAuth %s token request", label)
        try:
            response = self._transport(request)
        except urllib.error.HTTPError as error:
            raise OsuAuthError(
                _api_failure_message(TOKEN_ENDPOINT, error.code, _error_detail(_safe_read(error))),
                status=error.code, endpoint=TOKEN_ENDPOINT) from error
        except OsuApiError:
            raise
        except AssertionError:
            raise
        except Exception as error:
            raise OsuAuthError(
                f"osu! OAuth token request failed: {_error_text(error)}", endpoint=TOKEN_ENDPOINT) from error
        try:
            payload = _read_json(response, TOKEN_ENDPOINT)
        except OsuApiError as error:
            raise OsuAuthError(str(error), status=error.status, endpoint=TOKEN_ENDPOINT) from error
        if not isinstance(payload, dict):
            raise OsuAuthError(
                f"osu! OAuth token response from {TOKEN_ENDPOINT} was not a JSON object",
                endpoint=TOKEN_ENDPOINT)
        return payload

    def login_with_browser(self, *, redirect_uri=None, scope=DEFAULT_SCOPES,
                           open_browser=None, timeout=LOGIN_TIMEOUT_SECONDS,
                           cancel_event=None) -> dict:
        """Sign in with an osu! account through the system browser.

        Starts a loopback callback listener, opens ``/oauth/authorize`` in the
        browser, validates the callback ``state`` and PKCE verifier, exchanges
        the authorization code, fetches ``/api/v2/me`` and stores the user
        session in the credential store. Returns the normalized user profile.
        ``open_browser`` is injectable and must return False only when the
        browser could not be launched; ``cancel_event`` (a threading.Event)
        stops the wait and raises OsuAuthError.
        """
        client_id, client_secret = self._resolve_credentials()
        redirect_uri = redirect_uri if redirect_uri is not None else DEFAULT_REDIRECT_URI
        if cancel_event is not None and cancel_event.is_set():
            raise OsuAuthError("osu! sign-in cancelled.")
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = _pkce_challenge(verifier)
        try:
            server = _OAuthCallbackServer(redirect_uri, state)
        except (ValueError, OSError) as error:
            raise OsuAuthError(f"could not start the osu! sign-in callback listener: {error}") from error
        try:
            authorize_url = build_authorize_url(
                client_id, server.redirect_uri, state, scope=scope,
                code_challenge=challenge, base_url=self._base_url)
            opener = open_browser if open_browser is not None else _open_system_browser
            try:
                opened = opener(authorize_url)
            except Exception as error:
                raise OsuAuthError(
                    f"could not open your web browser for osu! sign-in: {_error_text(error)}"
                ) from error
            if opened is False:
                raise OsuAuthError("could not open your web browser for osu! sign-in")
            code = server.wait(timeout=timeout, cancel_event=cancel_event)
        finally:
            server.close()
        try:
            payload = self._request_token_form({
                "grant_type": "authorization_code",
                "client_id": str(client_id),
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": server.redirect_uri,
                "code_verifier": verifier,
            }, label="authorization-code")
        except OsuAuthError as error:
            if error.status in (400, 401) and "invalid_client" in str(error).lower():
                raise OsuAuthError(
                    "osu! rejected the OAuth client credentials (invalid_client). "
                    "Check the Client ID and Client secret, and make sure the application's "
                    "Application Callback URL matches the Redirect URI.",
                    status=error.status, endpoint=error.endpoint) from error
            raise
        token, expires_in = self._validated_token_payload(payload)
        refresh_token = payload.get("refresh_token")
        if not isinstance(refresh_token, str) or not refresh_token:
            raise OsuAuthError("osu! OAuth token response did not include a refresh_token")
        session = {
            "access_token": token,
            "refresh_token": refresh_token,
            "expires_in": float(expires_in),
            "expires_at": self._wall_clock() + float(expires_in),
            "user": None,
        }
        self._save_user_session(session)
        self.clear_token_cache()
        try:
            profile = self.fetch_current_user()
        except OsuApiError as error:
            self.clear_token_cache()
            try:
                clear_user_session(store=self._store())
            except OsuApiError:
                pass
            raise OsuAuthError(
                f"osu! sign-in succeeded but your osu! profile could not be loaded: {error}"
            ) from error
        session["user"] = profile
        self._save_user_session(session)
        return profile

    def _build_url(self, path, query):
        if not path.startswith("/"):
            path = "/" + path
        url = self._base_url + API_PREFIX + path
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        return url


def _pkce_challenge(verifier):
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def validate_redirect_uri(redirect_uri) -> str:
    """Validate a loopback HTTP redirect URI suitable for the desktop listener."""
    if not isinstance(redirect_uri, str) or not redirect_uri.strip():
        raise ValueError(
            "redirect URI must be a loopback http URL such as http://127.0.0.1:53134/callback")
    value = redirect_uri.strip()
    if any(character.isspace() for character in value):
        raise ValueError("redirect URI must not contain whitespace")
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() != "http":
        raise ValueError("redirect URI must use http on the loopback interface")
    if parts.username is not None or parts.password is not None:
        raise ValueError("redirect URI must not include user information")
    if (parts.hostname or "").lower() not in {"127.0.0.1", "localhost"}:
        raise ValueError("redirect URI host must be 127.0.0.1 or localhost")
    if parts.query or parts.fragment:
        raise ValueError("redirect URI must not include a query string or fragment")
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError("redirect URI has an invalid port") from error
    if port is None:
        raise ValueError("redirect URI must include an explicit port")
    if not parts.path or not parts.path.startswith("/"):
        raise ValueError("redirect URI must include an absolute path such as /callback")
    return value


def build_authorize_url(client_id, redirect_uri, state, *, scope=DEFAULT_SCOPES,
                        code_challenge=None, code_challenge_method="S256",
                        base_url=DEFAULT_BASE_URL) -> str:
    """Build the osu! OAuth authorization URL opened in the user's browser."""
    if not isinstance(state, str) or not state:
        raise ValueError("state must be a non-empty string")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a non-empty string")
    params = [
        ("client_id", str(_coerce_client_id(client_id))),
        ("redirect_uri", redirect_uri),
        ("response_type", "code"),
        ("scope", scope),
        ("state", state),
    ]
    if code_challenge:
        params.append(("code_challenge", code_challenge))
        params.append(("code_challenge_method", code_challenge_method))
    return f"{base_url.rstrip('/')}{AUTHORIZE_ENDPOINT}?{urllib.parse.urlencode(params)}"


def _open_system_browser(url):
    return bool(webbrowser.open(url, new=2))


class _OAuthCallbackServer:
    """Single-request loopback HTTP listener for the OAuth authorization redirect."""

    def __init__(self, redirect_uri, state):
        value = validate_redirect_uri(redirect_uri)
        parts = urllib.parse.urlsplit(value)
        host = (parts.hostname or "").lower()
        port = parts.port
        bind_host = "127.0.0.1" if host == "localhost" else host
        self._state = state
        self._path = parts.path or "/"
        self._result = None
        self._closed = False
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - stdlib signature
                return  # never log callback queries (they contain the code/state)

            def do_GET(self):
                try:
                    outer._handle(self)
                except Exception:
                    outer._respond(
                        self, 500, "Sign-in error",
                        "The sign-in callback could not be processed. "
                        "Return to the app and try again.")

        self._httpd = http.server.HTTPServer((bind_host, port), Handler)
        self._httpd.timeout = CALLBACK_POLL_SECONDS
        actual_port = self._httpd.server_address[1]
        if port == 0:
            netloc = f"{host}:{actual_port}"
            value = urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        self.redirect_uri = value

    def _respond(self, handler, status, title, message):
        body = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title></head>"
            "<body style='font-family: sans-serif; max-width: 40rem; margin: 4rem auto;'>"
            f"<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p></body></html>"
        ).encode("utf-8")
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", "text/html; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Referrer-Policy", "no-referrer")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(body)
        except OSError:
            pass

    def _handle(self, handler):
        parts = urllib.parse.urlsplit(handler.path)
        if parts.path != self._path:
            self._respond(
                handler, 404, "Not found",
                "This is not the osu! sign-in callback for Mapperatorinator.")
            return
        query = urllib.parse.parse_qs(parts.query, keep_blank_values=True)

        def first(name):
            values = query.get(name) or []
            return values[0] if values else None

        state = first("state")
        if not isinstance(state, str) or not secrets.compare_digest(
                state.encode("utf-8"), self._state.encode("utf-8")):
            self._respond(
                handler, 400, "Sign-in check failed",
                "This sign-in response did not match the sign-in request started by "
                "Mapperatorinator. Return to the app and try again.")
            return
        error = first("error")
        if error:
            description = first("error_description") or ""
            self._result = (
                "error",
                str(error)[:_MAX_ERROR_DETAIL],
                str(description)[:_MAX_ERROR_DETAIL],
            )
            message = "osu! did not authorize the sign-in"
            if description:
                message += f": {description}"
            self._respond(
                handler, 400, "osu! sign-in failed",
                message + ". You can close this tab and return to Mapperatorinator.")
            return
        code = first("code")
        if not code:
            self._result = (
                "error", "invalid_callback",
                "The osu! sign-in callback did not include an authorization code.")
            self._respond(
                handler, 400, "osu! sign-in failed",
                "The osu! sign-in callback did not include an authorization code. "
                "You can close this tab and return to Mapperatorinator.")
            return
        self._result = ("code", code)
        self._respond(
            handler, 200, "osu! sign-in complete",
            "You can close this tab and return to Mapperatorinator.")

    def wait(self, *, timeout, cancel_event=None):
        deadline = time.monotonic() + max(0.0, float(timeout))
        while self._result is None:
            if cancel_event is not None and cancel_event.is_set():
                raise OsuAuthError("osu! sign-in cancelled.")
            if time.monotonic() >= deadline:
                raise OsuAuthError(
                    "timed out waiting for osu! sign-in in the browser. If osu! showed "
                    "invalid_client, the OAuth application's Application Callback URL must "
                    f"exactly match {self.redirect_uri} (or edit the Redirect URI to match "
                    "the registered callback URL).")
            try:
                self._httpd.handle_request()
            except OSError:
                if self._result is None:
                    time.sleep(0.01)
        result = self._result
        if result[0] == "error":
            error = result[1]
            description = result[2] if len(result) > 2 else ""
            if error == "access_denied":
                raise OsuAuthError("osu! sign-in was denied or cancelled in the browser.")
            message = f"osu! sign-in failed: {error}"
            if description:
                message = f"{message}: {description}"
            raise OsuAuthError(message[:_MAX_ERROR_DETAIL])
        return result[1]

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._httpd.server_close()
            except OSError:
                pass


def normalize_user(payload, *, include_raw=False) -> dict:
    """Normalize GET /api/v2/me into the minimal public profile shown in the UI.

    Returns ``{"id", "username", "avatar_url", "country_code"}``; the username
    is required, the other fields normalize to None when the API omits them.
    """
    if not isinstance(payload, dict):
        raise OsuApiError("osu! API returned an unexpected /api/v2/me payload: expected an object")
    username = payload.get("username")
    if not isinstance(username, str) or not username:
        raise OsuApiError("osu! API returned an unexpected /api/v2/me payload: missing username")
    result = {
        "id": _optional_int(payload.get("id"), "user id"),
        "username": username,
        "avatar_url": _optional_text(payload.get("avatar_url"), "user avatar_url"),
        "country_code": _optional_text(payload.get("country_code"), "user country_code"),
    }
    if include_raw:
        result["raw"] = payload
    return result


def normalize_tags(payload, *, include_raw=False) -> dict:
    """Normalize the GET /api/v2/tags dictionary into a stable plain dict.

    Returns ``{"tag_types": [...], "tags": [...]}`` where every tag keeps ``id``,
    ``name``, ``description`` and ``tag_type_id`` (None when the API omits a
    field). With ``include_raw=True`` the untouched payload is added under "raw".
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("tags"), list):
        raise OsuApiError(
            "osu! API returned an unexpected /api/v2/tags payload: expected an object with a 'tags' list")
    tag_types = payload.get("tag_types")
    if tag_types is None:
        tag_types = []
    if not isinstance(tag_types, list):
        raise OsuApiError("osu! API returned an unexpected 'tag_types' field: expected a list")
    result = {
        "tag_types": [_normalize_tag_type(entry) for entry in tag_types],
        "tags": [_normalize_tag(entry) for entry in payload["tags"]],
    }
    if include_raw:
        result["raw"] = payload
    return result


def tag_dictionary_from_tags(payload) -> dict:
    """Map tag id -> tag name from a raw or normalized /api/v2/tags payload."""
    tags = payload.get("tags") if isinstance(payload, dict) else None
    if not isinstance(tags, list):
        raise OsuApiError("expected a /api/v2/tags payload with a 'tags' list")
    dictionary = {}
    for entry in tags:
        if not isinstance(entry, dict):
            raise OsuApiError("osu! API returned an unexpected tag entry: expected an object")
        tag_id = _optional_int(entry.get("id"), "tag id")
        name = entry.get("name")
        if tag_id is not None and isinstance(name, str) and name:
            dictionary[tag_id] = name
    return dictionary


def normalize_beatmapset(payload, *, tag_dictionary=None, include_raw=False) -> dict:
    """Normalize GET /api/v2/beatmapsets/{id} into a plain snake_case dict.

    Shape: ``id``, ``title``, ``title_unicode``, ``artist``, ``artist_unicode``,
    ``creator``, ``user_id``, ``status``, ``ranked``, ``tags`` (the mapper-supplied
    string, kept verbatim), ``mapper_tags`` (derived token list), and ``beatmaps``.
    Each beatmap keeps ``id``, ``beatmapset_id``, ``mode``, ``version``,
    ``difficulty_rating``, ``status``, ``ranked`` and ``top_tag_ids`` — the
    per-difficulty community tag votes as ``[{"tag_id": int, "count": int}, ...]``
    sorted by count descending (missing votes normalize to an empty list).
    Difficulty and parent ``status`` (string) / ``ranked`` (integer) remain
    independent; missing or null values normalize to None, and Pending code 0
    is retained. No status fallback is applied here. When ``tag_dictionary`` is
    given (an id->name mapping or a /api/v2/tags payload) each vote entry also
    carries ``tag_name``. ``include_raw=True`` adds the untouched payload as "raw".
    """
    if not isinstance(payload, dict):
        raise OsuApiError("osu! API returned an unexpected beatmapset payload: expected an object")
    tag_names = _tag_names(tag_dictionary)
    beatmaps = payload.get("beatmaps")
    if beatmaps is None:
        beatmaps = []
    if not isinstance(beatmaps, list):
        raise OsuApiError("osu! API returned an unexpected 'beatmaps' field: expected a list")
    tags = payload.get("tags")
    if tags is not None and not isinstance(tags, str):
        raise OsuApiError("osu! API returned an unexpected 'tags' field: expected a string")
    result = {
        "id": _required_int(payload.get("id"), "beatmapset id"),
        "title": _optional_text(payload.get("title"), "beatmapset title"),
        "title_unicode": _optional_text(payload.get("title_unicode"), "beatmapset title_unicode"),
        "artist": _optional_text(payload.get("artist"), "beatmapset artist"),
        "artist_unicode": _optional_text(payload.get("artist_unicode"), "beatmapset artist_unicode"),
        "creator": _optional_text(payload.get("creator"), "beatmapset creator"),
        "user_id": _optional_int(payload.get("user_id"), "beatmapset user_id"),
        "status": _optional_text(payload.get("status"), "beatmapset status"),
        "ranked": _optional_int(payload.get("ranked"), "beatmapset ranked"),
        "tags": tags,
        "mapper_tags": _split_mapper_tags(tags),
        "beatmaps": [_normalize_beatmap_entry(entry, tag_names) for entry in beatmaps],
    }
    if include_raw:
        result["raw"] = payload
    return result


def normalize_beatmap(payload, *, tag_dictionary=None, include_raw=False) -> dict:
    """Normalize GET /api/v2/beatmaps/lookup?id={id} into a plain snake_case dict.

    Same per-beatmap shape as normalize_beatmapset entries, including the
    difficulty's own ``status`` and ``ranked``, plus ``beatmapset`` (the nested,
    normalized beatmapset with its separate ``status`` and ``ranked`` when the
    API included it). Missing or null status fields normalize to None. The nested
    object never carries its own "raw" copy; ``include_raw=True`` attaches the
    untouched lookup payload once under "raw" on the outer dict.
    """
    if not isinstance(payload, dict):
        raise OsuApiError("osu! API returned an unexpected beatmap payload: expected an object")
    tag_names = _tag_names(tag_dictionary)
    result = _normalize_beatmap_entry(payload, tag_names)
    beatmapset = payload.get("beatmapset")
    if beatmapset is None:
        result["beatmapset"] = None
    elif isinstance(beatmapset, dict):
        result["beatmapset"] = normalize_beatmapset(beatmapset, tag_dictionary=tag_dictionary)
    else:
        raise OsuApiError("osu! API returned an unexpected 'beatmapset' field: expected an object")
    if include_raw:
        result["raw"] = payload
    return result


def _normalize_beatmap_entry(entry, tag_names):
    if not isinstance(entry, dict):
        raise OsuApiError("osu! API returned an unexpected beatmap entry: expected an object")
    return {
        "id": _required_int(entry.get("id"), "beatmap id"),
        "beatmapset_id": _optional_int(entry.get("beatmapset_id"), "beatmap beatmapset_id"),
        "mode": _optional_text(entry.get("mode"), "beatmap mode"),
        "version": _optional_text(entry.get("version"), "beatmap version"),
        "difficulty_rating": _optional_float(entry.get("difficulty_rating"), "beatmap difficulty_rating"),
        "status": _optional_text(entry.get("status"), "beatmap status"),
        "ranked": _optional_int(entry.get("ranked"), "beatmap ranked"),
        "top_tag_ids": _normalize_top_tag_ids(entry.get("top_tag_ids"), tag_names),
    }


def _normalize_top_tag_ids(value, tag_names):
    """top_tag_ids is per-difficulty: a [{tag_id, count}, ...] list on each beatmap."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise OsuApiError(
            "osu! API returned an unexpected 'top_tag_ids' field: expected a list of {tag_id, count} objects")
    entries = []
    for item in value:
        if not isinstance(item, dict):
            raise OsuApiError(
                "osu! API returned an unexpected 'top_tag_ids' entry: expected a {tag_id, count} object")
        tag_id = _required_int(item.get("tag_id"), "top_tag_ids tag_id")
        count = _required_int(item.get("count"), "top_tag_ids count")
        entry = {"tag_id": tag_id, "count": count}
        if tag_names is not None:
            entry["tag_name"] = tag_names.get(tag_id)
        entries.append(entry)
    entries.sort(key=lambda item: (-item["count"], item["tag_id"]))
    return entries


def _normalize_tag(entry):
    if not isinstance(entry, dict):
        raise OsuApiError("osu! API returned an unexpected tag entry: expected an object")
    return {
        "id": _optional_int(entry.get("id"), "tag id"),
        "name": _optional_text(entry.get("name"), "tag name"),
        "description": _optional_text(entry.get("description"), "tag description"),
        "tag_type_id": _optional_int(entry.get("tag_type_id"), "tag tag_type_id"),
    }


def _normalize_tag_type(entry):
    if not isinstance(entry, dict):
        raise OsuApiError("osu! API returned an unexpected tag type entry: expected an object")
    return {
        "id": _optional_int(entry.get("id"), "tag type id"),
        "name": _optional_text(entry.get("name"), "tag type name"),
        "description": _optional_text(entry.get("description"), "tag type description"),
    }


def _tag_names(tag_dictionary):
    """Accept an id->name mapping or a raw/normalized /api/v2/tags payload."""
    if tag_dictionary is None:
        return None
    if isinstance(tag_dictionary, dict) and "tags" in tag_dictionary:
        tag_dictionary = tag_dictionary_from_tags(tag_dictionary)
    if not isinstance(tag_dictionary, dict):
        raise ValueError("tag_dictionary must be an id->name mapping or a /api/v2/tags payload")
    names = {}
    for key, value in tag_dictionary.items():
        try:
            names[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return names


def _split_mapper_tags(value):
    """Split the mapper-supplied beatmapset 'tags' string into a token list."""
    if not value:
        return []
    tokens = []
    for token in value.replace(",", " ").split():
        if token not in tokens:
            tokens.append(token)
    return tokens


def _coerce_client_id(value):
    if isinstance(value, bool):
        raise ValueError("osu! client ID must be an integer")
    if isinstance(value, int):
        number = value
    else:
        try:
            number = int(str(value).strip())
        except ValueError:
            raise ValueError(f"osu! client ID must be an integer, got {value!r}") from None
    if number <= 0:
        raise ValueError("osu! client ID must be a positive integer")
    return number


def _coerce_client_secret(value):
    if not isinstance(value, str):
        value = str(value)
    secret = value.strip()
    if not secret:
        raise ValueError("osu! client secret must be a non-empty string")
    return secret


def _coerce_id(value, label):
    """Validate an online beatmap/beatmapset id (int or digit string)."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{label} must be a positive integer")
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            raise ValueError(f"{label} must be a positive integer, got {value!r}")
        value = int(text)
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value}")
    return value


def _required_int(value, label):
    if isinstance(value, bool) or value is None:
        raise OsuApiError(f"osu! API payload is missing a valid {label}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise OsuApiError(f"osu! API payload has an unexpected {label}: expected an integer")


def _optional_int(value, label):
    if value is None:
        return None
    return _required_int(value, label)


def _optional_float(value, label):
    if value is None:
        return None
    if isinstance(value, bool):
        raise OsuApiError(f"osu! API payload has an unexpected {label}: expected a number")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise OsuApiError(f"osu! API payload has an unexpected {label}: expected a number")


def _optional_text(value, label):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise OsuApiError(f"osu! API payload has an unexpected {label}: expected a string")


def _endpoint(path, query=None):
    if not path.startswith("/"):
        path = "/" + path
    endpoint = API_PREFIX + path
    if query:
        endpoint = f"{endpoint}?{urllib.parse.urlencode(query)}"
    return endpoint


def _safe_read(error):
    try:
        return error.read()
    except Exception:
        return b""


def _error_detail(body):
    """Pull server-provided error text out of an API error body (never request data)."""
    if not body:
        return ""
    try:
        payload = json.loads(body.decode("utf-8", "replace"))
    except (UnicodeDecodeError, ValueError):
        return ""
    if not isinstance(payload, dict):
        return ""
    parts = []
    for key in ("error", "error_description", "hint", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip()[:_MAX_ERROR_DETAIL])
    return ": ".join(parts)[:_MAX_ERROR_DETAIL]


def _api_failure_message(endpoint, status, detail, reason=None):
    message = f"osu! API request to {endpoint} failed with HTTP {status}"
    if detail:
        return f"{message}: {detail}"
    if reason:
        return f"{message}: {reason}"
    return message


def _http_api_error(error, endpoint):
    message = _api_failure_message(
        endpoint, error.code, _error_detail(_safe_read(error)), getattr(error, "reason", None))
    return OsuApiError(message, status=error.code, endpoint=endpoint)


def _read_json(response, endpoint):
    try:
        body = response.read()
    except Exception as error:
        raise OsuApiError(
            f"osu! API response from {endpoint} could not be read: {_error_text(error)}",
            endpoint=endpoint) from error
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    status = getattr(response, "status", None)
    if isinstance(status, int) and status >= 400:
        raise OsuApiError(
            _api_failure_message(endpoint, status, _error_detail(body)), status=status, endpoint=endpoint)
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise OsuApiError(f"osu! API returned invalid JSON from {endpoint}", endpoint=endpoint) from error


def _error_text(error):
    return f"{type(error).__name__}: {error}".strip()[:_MAX_ERROR_DETAIL]
