"""Fully mocked osu! browser OAuth login contracts.

Exercises the real loopback callback listener with an ephemeral port and a fake
browser, while every HTTP call to osu! goes through a recording fake transport.
No external network, browser or real keyring is touched.
"""

import base64
import hashlib
import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from unittest.mock import patch

from desktop import osu_api


CLIENT_ID = 123456
SECRET = "s3cr3t-CLIENT-SECRET-VALUE"
ACCESS_TOKEN = "us3r-ACCESS-TOKEN-VALUE"
REFRESH_TOKEN = "us3r-REFRESH-TOKEN-VALUE"
NEW_ACCESS_TOKEN = "us3r-NEW-ACCESS-TOKEN"
NEW_REFRESH_TOKEN = "us3r-NEW-REFRESH-TOKEN"
APP_TOKEN = "app-only-TOKEN-VALUE"
AUTH_CODE = "single-use-AUTH-CODE"

AUTH_TOKEN_PAYLOAD = {
    "token_type": "Bearer",
    "expires_in": 86400,
    "access_token": ACCESS_TOKEN,
    "refresh_token": REFRESH_TOKEN,
}
APP_TOKEN_PAYLOAD = {"token_type": "Bearer", "expires_in": 86400, "access_token": APP_TOKEN}
ME_PAYLOAD = {
    "id": 7,
    "username": "Mapper",
    "avatar_url": "https://a.ppy.sh/7",
    "country_code": "ID",
}
TAGS_PAYLOAD = {
    "tag_types": [{"id": 1, "name": "style", "description": "Patterns and styles"}],
    "tags": [{"id": 11, "tag_type_id": 1, "name": "streams", "description": None}],
}

# The proxy environment on developer machines must never capture loopback requests.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class FakeResponse:
    def __init__(self, payload=None, *, body=None, status=200):
        self.status = status
        if body is None:
            body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self._body = body

    def read(self):
        return self._body

    def close(self):
        pass


class FakeOAuthTransport:
    """Canned osu! OAuth/API server that records every request."""

    def __init__(self, token_outcomes=None, routes=None):
        self.requests = []
        self.token_requests = []
        self._token_outcomes = list(token_outcomes) if token_outcomes else [AUTH_TOKEN_PAYLOAD]
        self._routes = {}
        for path, outcomes in (routes or {}).items():
            self._routes[path] = outcomes if isinstance(outcomes, list) else [outcomes]

    def __call__(self, request):
        self.requests.append(request)
        parts = urllib.parse.urlsplit(request.full_url)
        if parts.path == "/oauth/token":
            content_type = request.get_header("Content-type") or ""
            raw = request.data.decode("utf-8")
            if content_type.startswith("application/x-www-form-urlencoded"):
                body = {key: values[0] for key, values in
                        urllib.parse.parse_qs(raw, keep_blank_values=True).items()}
            else:
                body = json.loads(raw)
            self.token_requests.append({"content_type": content_type, "body": body})
            outcome = self._token_outcomes.pop(0) if len(self._token_outcomes) > 1 else self._token_outcomes[0]
            return self._outcome(outcome)
        outcomes = self._routes.get(parts.path)
        if not outcomes:
            raise AssertionError(f"unexpected request path: {parts.path}")
        outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
        return self._outcome(outcome)

    @staticmethod
    def _outcome(outcome):
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, FakeResponse):
            return outcome
        return FakeResponse(outcome)


def http_error(path, code, payload=None, msg="HTTP Error"):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError(f"https://osu.ppy.sh{path}", code, msg, {}, io.BytesIO(body))


class CallbackBrowser:
    """Fake browser opener that drives the loopback listener from a thread."""

    def __init__(self, callbacks):
        self.callbacks = callbacks
        self.urls = []
        self.results = []
        self.threads = []

    def __call__(self, url):
        self.urls.append(url)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        redirect_uri = query["redirect_uri"][0]
        state = query["state"][0]

        def run():
            for callback in self.callbacks:
                params = callback(url, query) if callable(callback) else dict(callback)
                if params is None:
                    continue
                target = redirect_uri + "?" + urllib.parse.urlencode(params)
                try:
                    with _LOOPBACK_OPENER.open(target, timeout=5) as response:
                        self.results.append((response.status, response.read().decode("utf-8")))
                except urllib.error.HTTPError as error:
                    self.results.append((error.code, error.read().decode("utf-8")))
                except Exception as error:  # pragma: no cover - assertion aid
                    self.results.append(error)

        thread = threading.Thread(target=run, daemon=True)
        self.threads.append(thread)
        thread.start()
        return True

    def join(self, timeout=5):
        for thread in self.threads:
            thread.join(timeout)
            assert not thread.is_alive(), "fake browser callback thread did not finish"


def authorize_callback(code=AUTH_CODE):
    return lambda _url, query: {"code": code, "state": query["state"][0]}


def make_client(store, transport, *, now=None):
    kwargs = {"credential_store": store, "transport": transport}
    if now is not None:
        kwargs["clock"] = lambda: now[0]
        kwargs["wall_clock"] = lambda: now[0]
    return osu_api.OsuApiClient(**kwargs)


def stored_session(now=1000.0):
    return {
        "access_token": ACCESS_TOKEN,
        "refresh_token": REFRESH_TOKEN,
        "expires_in": 86400.0,
        "expires_at": now + 86400.0,
        "user": {"id": 7, "username": "Mapper"},
    }


def seed_session(store, session):
    store.set(osu_api.USER_SESSION_KEY, json.dumps(session))


class AuthorizeUrlTests(unittest.TestCase):
    def test_build_authorize_url_contract(self):
        url = osu_api.build_authorize_url(
            CLIENT_ID, "http://127.0.0.1:53134/callback", "state-value",
            code_challenge="challenge-value")
        parts = urllib.parse.urlsplit(url)
        self.assertEqual(parts.scheme, "https")
        self.assertEqual(parts.netloc, "osu.ppy.sh")
        self.assertEqual(parts.path, "/oauth/authorize")
        self.assertEqual(urllib.parse.parse_qs(parts.query), {
            "client_id": [str(CLIENT_ID)],
            "redirect_uri": ["http://127.0.0.1:53134/callback"],
            "response_type": ["code"],
            "scope": ["public identify"],
            "state": ["state-value"],
            "code_challenge": ["challenge-value"],
            "code_challenge_method": ["S256"],
        })

    def test_build_authorize_url_custom_base_and_validation(self):
        url = osu_api.build_authorize_url(
            "42", "http://localhost:4000/cb", "st", scope="public", base_url="https://osu.example.dev/")
        self.assertTrue(url.startswith("https://osu.example.dev/oauth/authorize?"))
        with self.assertRaises(ValueError):
            osu_api.build_authorize_url("not-a-number", "http://127.0.0.1:1/cb", "state")
        with self.assertRaises(ValueError):
            osu_api.build_authorize_url(1, "http://127.0.0.1:1/cb", "")

    def test_validate_redirect_uri_accepts_only_loopback_http(self):
        for good in ("http://127.0.0.1:53134/callback", "http://localhost:4000/oauth/cb",
                     "http://127.0.0.1:0/callback"):
            with self.subTest(good=good):
                self.assertEqual(osu_api.validate_redirect_uri(good), good)
        for bad in (None, "", "   ", "https://127.0.0.1:53134/callback",
                    "http://osu.ppy.sh:53134/callback", "http://127.0.0.1/callback",
                    "http://127.0.0.1:53134/callback?x=1", "http://127.0.0.1:53134/callback#frag",
                    "http://user@127.0.0.1:53134/callback", "http://127.0.0.1:99999/callback",
                    "http://127.0.0.1:53134", "http://127.0.0.1:53134/callback path"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    osu_api.validate_redirect_uri(bad)


class BrowserLoginTests(unittest.TestCase):
    def setUp(self):
        self.store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials(CLIENT_ID, SECRET, store=self.store)

    def _transport(self, **kwargs):
        routes = {"/api/v2/me": FakeResponse(ME_PAYLOAD),
                  "/api/v2/tags": FakeResponse(TAGS_PAYLOAD)}
        routes.update(kwargs.pop("routes", {}))
        return FakeOAuthTransport(token_outcomes=kwargs.pop("token_outcomes", [AUTH_TOKEN_PAYLOAD]),
                                  routes=routes)

    def test_browser_login_flow_stores_session_and_uses_user_token(self):
        transport = self._transport()
        now = [1000.0]
        client = make_client(self.store, transport, now=now)
        browser = CallbackBrowser([authorize_callback()])
        profile = client.login_with_browser(
            redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertEqual(profile, {
            "id": 7, "username": "Mapper", "avatar_url": "https://a.ppy.sh/7", "country_code": "ID"})

        # Authorize URL: state + PKCE challenge + loopback redirect with the real port.
        self.assertEqual(len(browser.urls), 1)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(browser.urls[0]).query)
        self.assertEqual(query["client_id"], [str(CLIENT_ID)])
        self.assertEqual(query["response_type"], ["code"])
        self.assertEqual(query["scope"], ["public identify"])
        self.assertEqual(query["code_challenge_method"], ["S256"])
        self.assertEqual(len(query["code_challenge"][0]), 43)
        self.assertNotIn("client_secret", browser.urls[0])
        redirect_uri = query["redirect_uri"][0]
        self.assertRegex(redirect_uri, r"^http://127\.0\.0\.1:\d+/callback$")
        self.assertNotEqual(redirect_uri, "http://127.0.0.1:0/callback")
        self.assertEqual(browser.results[0][0], 200)
        self.assertIn("return to Mapperatorinator", browser.results[0][1])

        # Code exchange: form encoded, confidential client + PKCE verifier.
        self.assertEqual(len(transport.token_requests), 1)
        token_request = transport.token_requests[0]
        self.assertTrue(token_request["content_type"].startswith("application/x-www-form-urlencoded"))
        body = token_request["body"]
        self.assertEqual(body["grant_type"], "authorization_code")
        self.assertEqual(body["client_id"], str(CLIENT_ID))
        self.assertEqual(body["client_secret"], SECRET)
        self.assertEqual(body["code"], AUTH_CODE)
        self.assertEqual(body["redirect_uri"], redirect_uri)
        verifier = body["code_verifier"]
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        expected_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        self.assertEqual(query["code_challenge"], [expected_challenge])

        # /me used the brand-new user token.
        me_requests = [request for request in transport.requests
                       if urllib.parse.urlsplit(request.full_url).path == "/api/v2/me"]
        self.assertEqual(len(me_requests), 1)
        self.assertEqual(me_requests[0].get_header("Authorization"), f"Bearer {ACCESS_TOKEN}")

        # Stored session shape (keyring-only) with absolute expiry.
        session = osu_api.load_user_session(store=self.store)
        self.assertEqual(session["access_token"], ACCESS_TOKEN)
        self.assertEqual(session["refresh_token"], REFRESH_TOKEN)
        self.assertEqual(session["expires_in"], 86400.0)
        self.assertEqual(session["expires_at"], 1000.0 + 86400.0)
        self.assertEqual(session["user"], profile)

        # Later API calls (and new client instances) reuse the user token, not client credentials.
        self.assertEqual(client.fetch_tags()["tags"][0]["name"], "streams")
        other = make_client(self.store, transport, now=now)
        self.assertEqual(other.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(len(transport.token_requests), 1)
        tag_requests = [request for request in transport.requests
                        if urllib.parse.urlsplit(request.full_url).path == "/api/v2/tags"]
        for request in tag_requests:
            self.assertEqual(request.get_header("Authorization"), f"Bearer {ACCESS_TOKEN}")

    def test_state_mismatch_is_rejected_and_genuine_callback_still_completes(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([
            {"code": "forged-code", "state": "wrong-state"},
            authorize_callback("real-code"),
        ])
        profile = client.login_with_browser(
            redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertEqual(profile["username"], "Mapper")
        self.assertEqual([status for status, _ in browser.results], [400, 200])
        self.assertIn("did not match", browser.results[0][1])
        self.assertEqual(transport.token_requests[0]["body"]["code"], "real-code")

    def test_unknown_callback_path_is_404_and_does_not_complete(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])

        def opener(url):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            redirect_uri = query["redirect_uri"][0]
            wrong_path = redirect_uri.rsplit("/", 1)[0] + "/favicon.ico"

            def run():
                try:
                    _LOOPBACK_OPENER.open(wrong_path, timeout=5)
                except urllib.error.HTTPError as error:
                    browser.results.append((error.code, error.read().decode("utf-8")))
                except Exception as error:  # pragma: no cover
                    browser.results.append(error)

            thread = threading.Thread(target=run, daemon=True)
            browser.threads.append(thread)
            thread.start()
            return browser(url)

        profile = client.login_with_browser(
            redirect_uri="http://127.0.0.1:0/callback", open_browser=opener, timeout=5)
        browser.join()
        self.assertEqual(profile["username"], "Mapper")
        statuses = sorted(result[0] for result in browser.results)
        self.assertEqual(statuses, [200, 404])

    def test_denied_callback_raises_without_storing_session(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([
            lambda _url, query: {"error": "access_denied", "state": query["state"][0]}])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertIn("denied", str(ctx.exception))
        self.assertEqual(transport.token_requests, [])
        self.assertIsNone(osu_api.load_user_session(store=self.store))
        self.assertEqual(browser.results[0][0], 400)
        self.assertNotIn(REFRESH_TOKEN, browser.results[0][1])

    def test_error_callback_description_is_surfaced(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([
            lambda _url, query: {"error": "invalid_scope",
                                 "error_description": "Unknown scope requested",
                                 "state": query["state"][0]}])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertIn("invalid_scope", str(ctx.exception))
        self.assertIn("Unknown scope requested", str(ctx.exception))

    def test_timeout_raises_and_releases_listener(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        started = time.monotonic()
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback",
                open_browser=lambda _url: True, timeout=0.25)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn("timed out", str(ctx.exception))
        self.assertIn("invalid_client", str(ctx.exception))
        self.assertIn("Application Callback URL", str(ctx.exception))
        self.assertEqual(transport.token_requests, [])
        self.assertIsNone(osu_api.load_user_session(store=self.store))

    def test_invalid_client_at_token_exchange_explains_what_to_check(self):
        transport = self._transport(token_outcomes=[http_error(
            "/oauth/token", 401,
            {"error": "invalid_client", "error_description": "Client authentication failed"})])
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertEqual(ctx.exception.status, 401)
        message = str(ctx.exception)
        self.assertIn("invalid_client", message)
        self.assertIn("Client ID", message)
        self.assertIn("Client secret", message)
        self.assertIn("Application Callback URL", message)
        self.assertNotIn(SECRET, message)
        self.assertNotIn(ACCESS_TOKEN, message)
        self.assertIsNone(osu_api.load_user_session(store=self.store))

    def test_cancel_event_stops_waiting(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        cancel = threading.Event()
        cancel.set()
        called = []
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback",
                open_browser=lambda url: called.append(url) or True,
                timeout=30, cancel_event=cancel)
        self.assertIn("cancelled", str(ctx.exception))
        self.assertEqual(called, [])

        cancel = threading.Event()
        browser = CallbackBrowser([])

        def opener(url):
            cancel.set()
            return browser(url)

        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback",
                open_browser=opener, timeout=30, cancel_event=cancel)
        self.assertIn("cancelled", str(ctx.exception))
        self.assertEqual(transport.token_requests, [])

    def test_browser_open_failure_raises_clean_auth_error(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback",
                open_browser=lambda _url: False, timeout=5)
        self.assertIn("browser", str(ctx.exception))

        def explode(_url):
            raise RuntimeError("no browser available")

        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=explode, timeout=5)
        self.assertIn("no browser available", str(ctx.exception))
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertEqual(transport.token_requests, [])

    def test_invalid_redirect_uri_and_missing_credentials(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        called = []
        with self.assertRaises(osu_api.OsuAuthError):
            client.login_with_browser(
                redirect_uri="http://osu.ppy.sh:53134/callback",
                open_browser=lambda url: called.append(url) or True)
        self.assertEqual(called, [])

        bare = make_client(osu_api.InMemoryCredentialStore(), transport, now=[1000.0])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            bare.login_with_browser(open_browser=lambda url: called.append(url) or True)
        self.assertIn("credentials", str(ctx.exception))
        self.assertEqual(called, [])

    def test_missing_refresh_token_or_profile_failure_does_not_keep_session(self):
        transport = self._transport(token_outcomes=[{
            "token_type": "Bearer", "expires_in": 86400, "access_token": ACCESS_TOKEN}])
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertIn("refresh_token", str(ctx.exception))
        self.assertIsNone(osu_api.load_user_session(store=self.store))

        transport = self._transport(routes={"/api/v2/me": http_error(
            "/api/v2/me", 500, {"error": "server_error"})})
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        self.assertIn("profile could not be loaded", str(ctx.exception))
        self.assertNotIn(ACCESS_TOKEN, str(ctx.exception))
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertIsNone(osu_api.load_user_session(store=self.store))

    def test_login_never_logs_secrets_or_tokens(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])
        with self.assertLogs("desktop.osu_api", level="DEBUG") as logs:
            client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", open_browser=browser, timeout=5)
        browser.join()
        output = "\n".join(logs.output)
        for value in (SECRET, ACCESS_TOKEN, REFRESH_TOKEN, AUTH_CODE):
            self.assertNotIn(value, output)

    def test_default_browser_opener_is_used(self):
        transport = self._transport()
        client = make_client(self.store, transport, now=[1000.0])
        browser = CallbackBrowser([authorize_callback()])
        with patch.object(osu_api.webbrowser, "open",
                          side_effect=lambda url, new=0: browser(url)) as opened:
            profile = client.login_with_browser(
                redirect_uri="http://127.0.0.1:0/callback", timeout=5)
        browser.join()
        self.assertEqual(profile["username"], "Mapper")
        self.assertEqual(opened.call_count, 1)


class UserTokenRefreshTests(unittest.TestCase):
    def setUp(self):
        self.store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials(CLIENT_ID, SECRET, store=self.store)

    def test_expired_access_token_is_refreshed_and_rotated(self):
        now = [100000.0]
        transport = FakeOAuthTransport(
            token_outcomes=[{
                "token_type": "Bearer", "expires_in": 86400,
                "access_token": NEW_ACCESS_TOKEN, "refresh_token": NEW_REFRESH_TOKEN},
                {"token_type": "Bearer", "expires_in": 86400,
                 "access_token": "THIRD-ACCESS", "refresh_token": "THIRD-REFRESH"}],
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=now)
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(len(transport.token_requests), 1)
        request = transport.token_requests[0]
        self.assertTrue(request["content_type"].startswith("application/x-www-form-urlencoded"))
        self.assertEqual(request["body"], {
            "grant_type": "refresh_token",
            "client_id": str(CLIENT_ID),
            "client_secret": SECRET,
            "refresh_token": REFRESH_TOKEN,
            "scope": "public identify",
        })
        self.assertEqual(transport.requests[1].get_header("Authorization"),
                         f"Bearer {NEW_ACCESS_TOKEN}")
        session = osu_api.load_user_session(store=self.store)
        self.assertEqual(session["access_token"], NEW_ACCESS_TOKEN)
        self.assertEqual(session["refresh_token"], NEW_REFRESH_TOKEN)
        self.assertEqual(session["expires_at"], 100000.0 + 86400.0)
        self.assertEqual(session["user"], {"id": 7, "username": "Mapper"})

        # Cached until just before expiry.
        client.get_json("/tags")
        self.assertEqual(len(transport.token_requests), 1)
        now[0] = 100000.0 + 86400.0 - osu_api.TOKEN_MARGIN_SECONDS + 1
        client.get_json("/tags")
        self.assertEqual(len(transport.token_requests), 2)
        self.assertEqual(transport.token_requests[1]["body"]["refresh_token"], NEW_REFRESH_TOKEN)
        self.assertEqual(osu_api.load_user_session(store=self.store)["refresh_token"],
                         "THIRD-REFRESH")

    def test_refresh_without_new_refresh_token_keeps_the_previous_one(self):
        transport = FakeOAuthTransport(
            token_outcomes=[{"token_type": "Bearer", "expires_in": 3600,
                             "access_token": NEW_ACCESS_TOKEN}],
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[100000.0])
        client.get_json("/tags")
        session = osu_api.load_user_session(store=self.store)
        self.assertEqual(session["access_token"], NEW_ACCESS_TOKEN)
        self.assertEqual(session["refresh_token"], REFRESH_TOKEN)

    def test_invalid_grant_clears_session_and_next_call_uses_app_only_credentials(self):
        transport = FakeOAuthTransport(
            token_outcomes=[
                http_error("/oauth/token", 400,
                           {"error": "invalid_grant", "error_description": "The refresh token is invalid."}),
                APP_TOKEN_PAYLOAD,
            ],
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[100000.0])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.get_json("/tags")
        self.assertIn("sign in with osu! again", str(ctx.exception))
        self.assertNotIn(REFRESH_TOKEN, str(ctx.exception))
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertIsNone(osu_api.load_user_session(store=self.store))

        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(transport.token_requests[1]["body"]["grant_type"], "client_credentials")
        self.assertEqual(transport.requests[-1].get_header("Authorization"), f"Bearer {APP_TOKEN}")

    def test_non_invalid_grant_refresh_failure_keeps_session(self):
        transport = FakeOAuthTransport(
            token_outcomes=[http_error("/oauth/token", 503, {"error": "temporarily_unavailable"})],
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[100000.0])
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.get_json("/tags")
        self.assertEqual(ctx.exception.status, 503)
        session = osu_api.load_user_session(store=self.store)
        self.assertEqual(session["refresh_token"], REFRESH_TOKEN)

    def test_401_with_user_token_forces_refresh_then_retries_once(self):
        transport = FakeOAuthTransport(
            token_outcomes=[{"token_type": "Bearer", "expires_in": 86400,
                             "access_token": NEW_ACCESS_TOKEN,
                             "refresh_token": NEW_REFRESH_TOKEN}],
            routes={"/api/v2/tags": [
                http_error("/api/v2/tags", 401, {"error": "expired"}),
                FakeResponse(TAGS_PAYLOAD),
            ]})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[1000.0])
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        paths = [urllib.parse.urlsplit(request.full_url).path for request in transport.requests]
        self.assertEqual(paths, ["/api/v2/tags", "/oauth/token", "/api/v2/tags"])
        self.assertEqual(transport.token_requests[0]["body"]["grant_type"], "refresh_token")
        self.assertEqual(transport.token_requests[0]["body"]["refresh_token"], REFRESH_TOKEN)
        self.assertEqual(transport.requests[0].get_header("Authorization"),
                         f"Bearer {ACCESS_TOKEN}")
        self.assertEqual(transport.requests[2].get_header("Authorization"),
                         f"Bearer {NEW_ACCESS_TOKEN}")

    def test_repeated_401_surfaces_without_refresh_loop(self):
        transport = FakeOAuthTransport(
            token_outcomes=[{"token_type": "Bearer", "expires_in": 86400,
                             "access_token": NEW_ACCESS_TOKEN,
                             "refresh_token": NEW_REFRESH_TOKEN}],
            routes={"/api/v2/tags": http_error("/api/v2/tags", 401, {"error": "expired"})})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[1000.0])
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.get_json("/tags")
        self.assertEqual(ctx.exception.status, 401)
        self.assertEqual(len(transport.token_requests), 1)

    def test_valid_stored_session_is_used_without_any_token_request(self):
        transport = FakeOAuthTransport(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        seed_session(self.store, stored_session(now=1000.0))
        client = make_client(self.store, transport, now=[1500.0])
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(transport.token_requests, [])
        self.assertEqual(transport.requests[0].get_header("Authorization"),
                         f"Bearer {ACCESS_TOKEN}")


class SessionStoreTests(unittest.TestCase):
    def test_sign_out_clears_only_the_user_session(self):
        store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials(CLIENT_ID, SECRET, store=store)
        seed_session(store, stored_session())
        client = osu_api.OsuApiClient(credential_store=store, transport=FakeOAuthTransport(
            token_outcomes=[APP_TOKEN_PAYLOAD], routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)}))
        client.sign_out()
        self.assertIsNone(osu_api.load_user_session(store=store))
        self.assertEqual(osu_api.load_credentials(store=store),
                         {"client_id": str(CLIENT_ID), "client_secret": SECRET})
        client.get_json("/tags")
        self.assertEqual(client._transport.token_requests[0]["body"]["grant_type"], "client_credentials")

    def test_clear_credentials_removes_session_too(self):
        store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials(CLIENT_ID, SECRET, store=store)
        seed_session(store, stored_session())
        osu_api.clear_credentials(store=store)
        self.assertIsNone(osu_api.load_credentials(store=store))
        self.assertIsNone(osu_api.load_user_session(store=store))
        osu_api.clear_user_session(store=store)  # idempotent

    def test_changing_client_id_invalidates_saved_session(self):
        store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials(CLIENT_ID, SECRET, store=store)
        seed_session(store, stored_session())
        osu_api.store_credentials(CLIENT_ID, SECRET, store=store)
        self.assertIsNotNone(osu_api.load_user_session(store=store))
        osu_api.store_credentials("654321", SECRET, store=store)
        self.assertIsNone(osu_api.load_user_session(store=store))

    def test_malformed_stored_session_raises_auth_error(self):
        store = osu_api.InMemoryCredentialStore({osu_api.USER_SESSION_KEY: "not json"})
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            osu_api.load_user_session(store=store)
        self.assertIn("unusable", str(ctx.exception))
        for payload in ({"access_token": "", "refresh_token": "r"},
                        {"access_token": "a", "refresh_token": ""}, ["not", "a", "dict"]):
            store.set(osu_api.USER_SESSION_KEY, json.dumps(payload))
            with self.subTest(payload=payload):
                with self.assertRaises(osu_api.OsuAuthError):
                    osu_api.load_user_session(store=store)

    def test_redirect_uri_is_persisted_validated_and_cleared_with_credentials(self):
        store = osu_api.InMemoryCredentialStore()
        self.assertIsNone(osu_api.load_redirect_uri(store=store))
        custom = "http://127.0.0.1:4000/oauth/callback"
        self.assertEqual(osu_api.store_redirect_uri(custom, store=store), custom)
        self.assertEqual(osu_api.load_redirect_uri(store=store), custom)
        with self.assertRaises(ValueError):
            osu_api.store_redirect_uri("http://example.com:4000/callback", store=store)
        self.assertEqual(osu_api.load_redirect_uri(store=store), custom)
        store.set(osu_api.REDIRECT_URI_KEY, "not a url")
        self.assertIsNone(osu_api.load_redirect_uri(store=store))
        osu_api.store_redirect_uri(custom, store=store)
        osu_api.store_credentials(CLIENT_ID, SECRET, store=store)
        osu_api.clear_credentials(store=store)
        self.assertIsNone(osu_api.load_redirect_uri(store=store))


class NormalizeUserTests(unittest.TestCase):
    def test_normalize_user_fields_and_validation(self):
        self.assertEqual(osu_api.normalize_user(ME_PAYLOAD), {
            "id": 7, "username": "Mapper", "avatar_url": "https://a.ppy.sh/7", "country_code": "ID"})
        self.assertEqual(osu_api.normalize_user({"username": "OnlyName"}), {
            "id": None, "username": "OnlyName", "avatar_url": None, "country_code": None})
        raw = osu_api.normalize_user(ME_PAYLOAD, include_raw=True)
        self.assertEqual(raw["raw"], ME_PAYLOAD)
        for payload in (None, [], {}, {"id": 7}, {"username": ""}, {"username": 5},
                        {"username": "x", "id": "nope"}):
            with self.subTest(payload=payload):
                with self.assertRaises(osu_api.OsuApiError):
                    osu_api.normalize_user(payload)

    def test_fetch_current_user_uses_me_endpoint(self):
        store = osu_api.InMemoryCredentialStore()
        seed_session(store, stored_session(now=1000.0))
        transport = FakeOAuthTransport(routes={"/api/v2/me": FakeResponse(ME_PAYLOAD)})
        client = make_client(store, transport, now=[1000.0])
        self.assertEqual(client.fetch_current_user()["username"], "Mapper")
        self.assertEqual(transport.requests[0].full_url, "https://osu.ppy.sh/api/v2/me")
        self.assertEqual(transport.requests[0].get_header("Authorization"),
                         f"Bearer {ACCESS_TOKEN}")


if __name__ == "__main__":
    unittest.main()
