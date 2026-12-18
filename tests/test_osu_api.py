"""Fully mocked osu! API v2 client contracts: OAuth caching, votes/tags join,
keyring storage, and error safety. No network and no real keyring is touched."""

import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

from desktop import osu_api


CLIENT_ID = 123456
SECRET = "s3cr3t-CLIENT-SECRET-VALUE"
TOKEN = "b3ar3r-TOKEN-VALUE"

TOKEN_PAYLOAD = {"token_type": "Bearer", "expires_in": 86400, "access_token": TOKEN}

TAGS_PAYLOAD = {
    "tag_types": [{"id": 1, "name": "style", "description": "Patterns and styles"}],
    "tags": [
        {"id": 11, "tag_type_id": 1, "name": "streams", "description": "Stream-heavy maps"},
        {"id": 12, "tag_type_id": 1, "name": "tech", "description": None},
    ],
}

BEATMAPSET_PAYLOAD = {
    "id": 42,
    "title": "Neon Lights",
    "title_unicode": "Neon Lights",
    "artist": "Synthwave",
    "artist_unicode": "Synthwave",
    "creator": "mapper",
    "user_id": 7,
    "status": "ranked",
    "tags": "neon synthwave",
    "beatmaps": [
        {"id": 101, "beatmapset_id": 42, "mode": "osu", "version": "Insane", "difficulty_rating": 4.2,
         "top_tag_ids": [{"tag_id": 12, "count": 3}, {"tag_id": 11, "count": 9}]},
        {"id": 102, "beatmapset_id": 42, "mode": "osu", "version": "Easy", "difficulty_rating": 1.8},
    ],
}

BEATMAP_PAYLOAD = {
    "id": 101, "beatmapset_id": 42, "mode": "osu", "version": "Insane", "difficulty_rating": 4.2,
    "top_tag_ids": [{"tag_id": 11, "count": 9}],
    "beatmapset": BEATMAPSET_PAYLOAD,
}

class FakeResponse:
    """Minimal urlopen-like response: .status, .read(), .close()."""

    def __init__(self, payload=None, *, body=None, status=200):
        self.status = status
        if body is None:
            body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self._body = body

    def read(self):
        return self._body

    def close(self):
        pass


class FakeTransport:
    """Canned osu! API server.

    Records every request. ``token_payloads`` are consumed per /oauth/token
    request (the last one repeats) and may be payload dicts, FakeResponse
    instances, or Exception instances. ``routes`` map path -> outcome or a
    list of outcomes (a single outcome repeats, a list is consumed in order).
    """

    def __init__(self, token_payloads=None, routes=None):
        self.requests = []
        self.token_bodies = []
        self.token_requests = 0
        self._token_payloads = list(token_payloads) if token_payloads else [TOKEN_PAYLOAD]
        self._routes = {}
        for path, outcomes in (routes or {}).items():
            self._routes[path] = outcomes if isinstance(outcomes, list) else [outcomes]

    def __call__(self, request):
        self.requests.append(request)
        path = urllib.parse.urlsplit(request.full_url).path
        if path == "/oauth/token":
            self.token_requests += 1
            self.token_bodies.append(json.loads(request.data.decode("utf-8")))
            payload = self._token_payloads[min(self.token_requests, len(self._token_payloads)) - 1]
            if isinstance(payload, FakeResponse):
                return payload
            if isinstance(payload, Exception):
                raise payload
            return FakeResponse(payload)
        outcomes = self._routes.get(path)
        if not outcomes:
            raise AssertionError(f"unexpected request path: {path}")
        outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def http_error(path, code, payload=None, msg="HTTP Error"):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError(f"https://osu.ppy.sh{path}", code, msg, {}, io.BytesIO(body))


def make_client(routes=None, token_payloads=None, **kwargs):
    transport = FakeTransport(token_payloads=token_payloads, routes=routes)
    client = osu_api.OsuApiClient(CLIENT_ID, SECRET, transport=transport, **kwargs)
    return client, transport


class _FakeKeyringBackend:
    """Keyring-module-like object recording service/account/value storage calls."""

    def __init__(self):
        self.entries = {}
        self.fail_set = False
        self.fail_delete = False

    def get_password(self, service, account):
        return self.entries.get((service, account))

    def set_password(self, service, account, value):
        if self.fail_set:
            raise RuntimeError("backend exploded")
        self.entries[(service, account)] = value

    def delete_password(self, service, account):
        if self.fail_delete:
            raise RuntimeError("backend exploded")
        self.entries.pop((service, account), None)


class OAuthTokenTests(unittest.TestCase):
    def test_token_request_contract(self):
        client, transport = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        client.get_json("/tags")
        token_request = transport.requests[0]
        self.assertEqual(token_request.full_url, "https://osu.ppy.sh/oauth/token")
        self.assertEqual(token_request.get_method(), "POST")
        self.assertEqual(token_request.get_header("Content-type"), "application/json")
        self.assertEqual(transport.token_bodies[0], {
            "grant_type": "client_credentials",
            "client_id": CLIENT_ID,
            "client_secret": SECRET,
            "scope": "public",
        })

    def test_bearer_header_attached(self):
        client, transport = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        client.get_json("/tags")
        api_request = transport.requests[-1]
        self.assertEqual(api_request.get_method(), "GET")
        self.assertEqual(api_request.full_url, "https://osu.ppy.sh/api/v2/tags")
        self.assertEqual(api_request.get_header("Authorization"), f"Bearer {TOKEN}")
        self.assertEqual(api_request.get_header("Accept"), "application/json")

    def test_token_cached_between_requests(self):
        client, transport = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        self.assertEqual(transport.token_requests, 1)
        self.assertEqual(len(transport.requests), 3)  # one token POST + two GETs

    def test_token_refetched_after_expiry(self):
        now = [1000.0]
        client, transport = make_client(
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)},
            token_payloads=[TOKEN_PAYLOAD, TOKEN_PAYLOAD], clock=lambda: now[0])
        client.get_json("/tags")
        client.get_json("/tags")
        self.assertEqual(transport.token_requests, 1)
        now[0] += 86400 - osu_api.TOKEN_MARGIN_SECONDS + 1
        client.get_json("/tags")
        self.assertEqual(transport.token_requests, 2)

    def test_concurrent_requests_share_one_token(self):
        client, transport = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        barrier = threading.Barrier(8)
        results = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            payload = client.get_json("/tags")
            with lock:
                results.append(payload)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), 8)
        self.assertEqual(transport.token_requests, 1)
        for payload in results:
            self.assertEqual(payload, TAGS_PAYLOAD)

    def test_invalid_token_payload_raises(self):
        cases = [
            ("missing access_token", {"token_type": "Bearer", "expires_in": 86400}),
            ("missing expires_in", {"token_type": "Bearer", "access_token": TOKEN}),
            ("non-positive expires_in", {"token_type": "Bearer", "access_token": TOKEN, "expires_in": 0}),
            ("empty access_token", {"token_type": "Bearer", "access_token": "", "expires_in": 86400}),
        ]
        routes = {"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)}
        for label, payload in cases:
            with self.subTest(case=label):
                client, _ = make_client(routes=routes, token_payloads=[payload])
                with self.assertRaises(osu_api.OsuAuthError):
                    client.get_json("/tags")

    def test_non_object_token_response_raises(self):
        client, _ = make_client(
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)},
            token_payloads=[FakeResponse(body=b'["not-an-object"]')])
        with self.assertRaises(osu_api.OsuAuthError):
            client.get_json("/tags")

    def test_token_http_error_surfaces_without_secrets(self):
        transport = FakeTransport(token_payloads=[http_error(
            "/oauth/token", 400,
            {"error": "invalid_client", "error_description": "Client authentication failed"})])
        client = osu_api.OsuApiClient(CLIENT_ID, SECRET, transport=transport)
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.get_json("/tags")
        self.assertEqual(ctx.exception.status, 400)
        message = str(ctx.exception)
        self.assertIn("invalid_client", message)
        self.assertIn("Client authentication failed", message)
        self.assertNotIn(SECRET, message)
        self.assertNotIn(TOKEN, message)


class AuthorizedRequestTests(unittest.TestCase):
    def test_401_retries_once_with_fresh_token(self):
        client, transport = make_client(
            routes={"/api/v2/tags": [
                http_error("/api/v2/tags", 401, {"error": "expired"}),
                FakeResponse(TAGS_PAYLOAD),
            ]},
            token_payloads=[TOKEN_PAYLOAD, TOKEN_PAYLOAD])
        self.assertEqual(client.get_json("/tags"), TAGS_PAYLOAD)
        paths = [urllib.parse.urlsplit(request.full_url).path for request in transport.requests]
        self.assertEqual(paths, ["/oauth/token", "/api/v2/tags", "/oauth/token", "/api/v2/tags"])

    def test_repeated_401_surfaces(self):
        client, transport = make_client(
            routes={"/api/v2/tags": http_error("/api/v2/tags", 401, {"error": "expired"})},
            token_payloads=[TOKEN_PAYLOAD, TOKEN_PAYLOAD])
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.get_json("/tags")
        self.assertEqual(ctx.exception.status, 401)
        self.assertEqual(transport.token_requests, 2)
        self.assertEqual(len(transport.requests), 4)

    def test_base_url_override(self):
        client, transport = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)},
                                        base_url="https://osu.example.dev/")
        client.get_json("/tags")
        self.assertEqual(transport.requests[0].full_url, "https://osu.example.dev/oauth/token")
        self.assertEqual(transport.requests[1].full_url, "https://osu.example.dev/api/v2/tags")

    def test_lookup_urls_and_query(self):
        client, transport = make_client(routes={
            "/api/v2/beatmapsets/42": FakeResponse(BEATMAPSET_PAYLOAD),
            "/api/v2/beatmaps/lookup": FakeResponse(BEATMAP_PAYLOAD),
        })
        client.fetch_beatmapset("42")
        client.fetch_beatmap(101)
        urls = [request.full_url for request in transport.requests[1:]]
        self.assertIn("https://osu.ppy.sh/api/v2/beatmapsets/42", urls)
        self.assertIn("https://osu.ppy.sh/api/v2/beatmaps/lookup?id=101", urls)

    def test_id_validation_rejects_before_any_request(self):
        client, transport = make_client()
        for bad in (0, -3, "abc", None, 1.5, True):
            for method in (client.fetch_beatmapset, client.fetch_beatmap):
                with self.subTest(method=method.__name__, value=bad):
                    with self.assertRaises(ValueError):
                        method(bad)
        self.assertEqual(transport.requests, [])


class CredentialStoreTests(unittest.TestCase):
    def test_keyring_store_roundtrip_uses_namespaced_service(self):
        backend = _FakeKeyringBackend()
        store = osu_api.KeyringCredentialStore(service="Test/Namespace", backend=backend)
        store.set(osu_api.CLIENT_ID_KEY, "123456")
        store.set(osu_api.CLIENT_SECRET_KEY, SECRET)
        self.assertEqual(backend.entries[("Test/Namespace", "client-id")], "123456")
        self.assertEqual(backend.entries[("Test/Namespace", "client-secret")], SECRET)
        self.assertEqual(store.get(osu_api.CLIENT_ID_KEY), "123456")
        self.assertEqual(store.get(osu_api.CLIENT_SECRET_KEY), SECRET)
        store.delete(osu_api.CLIENT_ID_KEY)
        self.assertIsNone(store.get(osu_api.CLIENT_ID_KEY))

    def test_keyring_store_resolves_default_backend_lazily(self):
        backend = _FakeKeyringBackend()
        with patch.dict(sys.modules, {"keyring": backend}):
            store = osu_api.KeyringCredentialStore()
            self.assertEqual(store.service, osu_api.KEYRING_SERVICE)
            self.assertIsNone(store.get(osu_api.CLIENT_ID_KEY))
            store.set(osu_api.CLIENT_ID_KEY, "42")
            self.assertEqual(backend.entries[(osu_api.KEYRING_SERVICE, "client-id")], "42")

    def test_keyring_missing_package_raises_auth_error(self):
        with patch.dict(sys.modules, {"keyring": None}):
            store = osu_api.KeyringCredentialStore()
            with self.assertRaises(osu_api.OsuAuthError) as ctx:
                store.get(osu_api.CLIENT_ID_KEY)
            self.assertIn("keyring", str(ctx.exception))

    def test_keyring_set_failure_wrapped_without_secret(self):
        backend = _FakeKeyringBackend()
        backend.fail_set = True
        store = osu_api.KeyringCredentialStore(backend=backend)
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            store.set(osu_api.CLIENT_SECRET_KEY, SECRET)
        self.assertIn("keyring", str(ctx.exception))
        self.assertNotIn(SECRET, str(ctx.exception))

    def test_keyring_delete_missing_entry_tolerated(self):
        backend = _FakeKeyringBackend()
        backend.fail_delete = True
        store = osu_api.KeyringCredentialStore(backend=backend)
        store.delete(osu_api.CLIENT_ID_KEY)  # nothing stored: must not raise

    def test_keyring_delete_failure_wrapped(self):
        backend = _FakeKeyringBackend()
        store = osu_api.KeyringCredentialStore(backend=backend)
        store.set(osu_api.CLIENT_ID_KEY, "42")
        backend.fail_delete = True
        with self.assertRaises(osu_api.OsuAuthError):
            store.delete(osu_api.CLIENT_ID_KEY)

    def test_in_memory_store_and_module_helpers_roundtrip(self):
        store = osu_api.InMemoryCredentialStore()
        self.assertIsNone(osu_api.load_credentials(store=store))
        osu_api.store_credentials("123456", SECRET, store=store)
        self.assertEqual(osu_api.load_credentials(store=store),
                         {"client_id": "123456", "client_secret": SECRET})
        osu_api.clear_credentials(store=store)
        self.assertIsNone(osu_api.load_credentials(store=store))
        osu_api.clear_credentials(store=store)  # idempotent on an empty store

    def test_invalid_credentials_preserve_the_saved_pair(self):
        store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials("123456", SECRET, store=store)
        with self.assertRaises(ValueError):
            osu_api.store_credentials("654321", "   ", store=store)
        self.assertEqual(osu_api.load_credentials(store=store),
                         {"client_id": "123456", "client_secret": SECRET})

    def test_client_uses_stored_credentials(self):
        store = osu_api.InMemoryCredentialStore()
        osu_api.store_credentials("123456", SECRET, store=store)
        transport = FakeTransport(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        client = osu_api.OsuApiClient(credential_store=store, transport=transport)
        client.get_json("/tags")
        self.assertEqual(transport.token_bodies[0]["client_id"], CLIENT_ID)
        self.assertEqual(transport.token_bodies[0]["client_secret"], SECRET)

    def test_client_without_credentials_raises_auth_error(self):
        transport = FakeTransport()
        client = osu_api.OsuApiClient(credential_store=osu_api.InMemoryCredentialStore(),
                                      transport=transport)
        with self.assertRaises(osu_api.OsuAuthError) as ctx:
            client.get_json("/tags")
        self.assertIsNone(ctx.exception.status)
        self.assertIn("credentials", str(ctx.exception))
        self.assertEqual(transport.requests, [])

    def test_set_credentials_overrides_and_clears_cache(self):
        client, transport = make_client(
            routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)},
            token_payloads=[TOKEN_PAYLOAD, TOKEN_PAYLOAD])
        client.get_json("/tags")
        client.set_credentials("654321", "other-secret")
        client.get_json("/tags")
        self.assertEqual(transport.token_requests, 2)
        self.assertEqual(transport.token_bodies[1]["client_id"], 654321)
        self.assertEqual(transport.token_bodies[1]["client_secret"], "other-secret")

    def test_partial_constructor_credentials_rejected(self):
        with self.assertRaises(ValueError):
            osu_api.OsuApiClient(client_id=CLIENT_ID)
        with self.assertRaises(ValueError):
            osu_api.OsuApiClient(client_secret=SECRET)


class TagDictionaryTests(unittest.TestCase):
    def test_fetch_tags_normalizes_dictionary(self):
        client, _ = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        tags = client.fetch_tags()
        self.assertEqual(tags["tag_types"],
                         [{"id": 1, "name": "style", "description": "Patterns and styles"}])
        self.assertEqual(tags["tags"], [
            {"id": 11, "name": "streams", "description": "Stream-heavy maps", "tag_type_id": 1},
            {"id": 12, "name": "tech", "description": None, "tag_type_id": 1},
        ])
        self.assertNotIn("raw", tags)
        self.assertEqual(client.fetch_tags(include_raw=True)["raw"], TAGS_PAYLOAD)

    def test_fetch_tag_dictionary_maps_id_to_name(self):
        client, _ = make_client(routes={"/api/v2/tags": FakeResponse(TAGS_PAYLOAD)})
        self.assertEqual(client.fetch_tag_dictionary(), {11: "streams", 12: "tech"})

    def test_normalize_beatmapset_joins_top_tag_names(self):
        dictionary = osu_api.tag_dictionary_from_tags(TAGS_PAYLOAD)
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD, tag_dictionary=dictionary)
        self.assertEqual(result["beatmaps"][0]["top_tag_ids"], [
            {"tag_id": 11, "count": 9, "tag_name": "streams"},
            {"tag_id": 12, "count": 3, "tag_name": "tech"},
        ])
        # The raw /tags payload is accepted as a dictionary too.
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD, tag_dictionary=TAGS_PAYLOAD)
        self.assertEqual(result["beatmaps"][0]["top_tag_ids"], [
            {"tag_id": 11, "count": 9, "tag_name": "streams"},
            {"tag_id": 12, "count": 3, "tag_name": "tech"},
        ])

    def test_top_tag_ids_without_dictionary_keep_exact_fields(self):
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD)
        self.assertEqual(result["beatmaps"][0]["top_tag_ids"],
                         [{"tag_id": 11, "count": 9}, {"tag_id": 12, "count": 3}])
        for entry in result["beatmaps"][0]["top_tag_ids"]:
            self.assertEqual(set(entry), {"tag_id", "count"})

    def test_missing_top_tag_ids_normalize_to_empty_list(self):
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD)
        self.assertEqual(result["beatmaps"][1]["top_tag_ids"], [])

    def test_mapper_tags_kept_separate_from_votes(self):
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD,
                                              tag_dictionary=osu_api.tag_dictionary_from_tags(TAGS_PAYLOAD))
        self.assertEqual(result["tags"], "neon synthwave")
        self.assertEqual(result["mapper_tags"], ["neon", "synthwave"])
        voted = {entry["tag_name"] for beatmap in result["beatmaps"] for entry in beatmap["top_tag_ids"]}
        self.assertEqual(voted, {"streams", "tech"})
        self.assertNotIn("neon", voted)
        self.assertNotIn("synthwave", voted)
        for token in result["mapper_tags"]:
            self.assertNotIn(token, {"streams", "tech"})

    def test_normalize_beatmap_lookup_keeps_beatmapset_and_votes(self):
        result = osu_api.normalize_beatmap(
            BEATMAP_PAYLOAD, tag_dictionary=osu_api.tag_dictionary_from_tags(TAGS_PAYLOAD))
        self.assertEqual(result["id"], 101)
        self.assertEqual(result["beatmapset_id"], 42)
        self.assertEqual(result["mode"], "osu")
        self.assertEqual(result["difficulty_rating"], 4.2)
        self.assertEqual(result["top_tag_ids"], [{"tag_id": 11, "count": 9, "tag_name": "streams"}])
        self.assertEqual(result["beatmapset"]["id"], 42)
        self.assertEqual(result["beatmapset"]["tags"], "neon synthwave")
        self.assertEqual(result["beatmapset"]["mapper_tags"], ["neon", "synthwave"])
        self.assertNotIn("raw", result["beatmapset"])
        raw = osu_api.normalize_beatmap(BEATMAP_PAYLOAD, include_raw=True)
        self.assertEqual(raw["raw"], BEATMAP_PAYLOAD)

    def test_include_raw_preserves_untouched_payload(self):
        result = osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD, include_raw=True)
        self.assertIs(result["raw"], BEATMAPSET_PAYLOAD)
        self.assertEqual(
            result["raw"]["beatmaps"][0]["top_tag_ids"],
            [{"tag_id": 12, "count": 3}, {"tag_id": 11, "count": 9}])
        self.assertNotIn("raw", osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD))


class StatusNormalizationTests(unittest.TestCase):
    def test_fetch_set_retains_independent_difficulty_and_parent_statuses(self):
        payload = {
            **BEATMAPSET_PAYLOAD,
            "ranked": 1,
            "beatmaps": [
                {**BEATMAPSET_PAYLOAD["beatmaps"][0], "status": "pending", "ranked": 0},
                {**BEATMAPSET_PAYLOAD["beatmaps"][1], "status": "loved", "ranked": 4},
            ],
        }
        client, transport = make_client(routes={
            "/api/v2/beatmapsets/42": FakeResponse(payload),
        })
        result = client.fetch_beatmapset(42, tag_dictionary=TAGS_PAYLOAD, include_raw=True)
        self.assertEqual((result["status"], result["ranked"]), ("ranked", 1))
        self.assertEqual(
            [(entry["status"], entry["ranked"]) for entry in result["beatmaps"]],
            [("pending", 0), ("loved", 4)])
        self.assertEqual(result["beatmaps"][0]["top_tag_ids"], [
            {"tag_id": 11, "count": 9, "tag_name": "streams"},
            {"tag_id": 12, "count": 3, "tag_name": "tech"},
        ])
        self.assertEqual(result["beatmaps"][1]["top_tag_ids"], [])
        self.assertEqual(result["tags"], "neon synthwave")
        self.assertEqual(result["raw"], payload)
        self.assertNotIn("raw", result["beatmaps"][0])
        self.assertEqual(len(transport.requests), 2)  # token POST + set GET

    def test_fetch_lookup_retains_statuses_on_difficulty_nested_parent_and_siblings(self):
        parent = {
            **BEATMAPSET_PAYLOAD,
            "status": "loved", "ranked": 4,
            "beatmaps": [{"id": 102, "status": "qualified", "ranked": 3}],
        }
        payload = {**BEATMAP_PAYLOAD, "status": "pending", "ranked": 0, "beatmapset": parent}
        client, transport = make_client(routes={
            "/api/v2/beatmaps/lookup": FakeResponse(payload),
        })
        result = client.fetch_beatmap(101, tag_dictionary=TAGS_PAYLOAD, include_raw=True)
        self.assertEqual((result["status"], result["ranked"]), ("pending", 0))
        self.assertEqual(
            (result["beatmapset"]["status"], result["beatmapset"]["ranked"]), ("loved", 4))
        sibling = result["beatmapset"]["beatmaps"][0]
        self.assertEqual((sibling["status"], sibling["ranked"]), ("qualified", 3))
        self.assertEqual(result["top_tag_ids"], [{"tag_id": 11, "count": 9, "tag_name": "streams"}])
        self.assertEqual(result["raw"], payload)
        self.assertNotIn("raw", result["beatmapset"])
        self.assertEqual(len(transport.requests), 2)  # token POST + lookup GET

    def test_optional_status_fields_keep_stable_shape_for_missing_null_and_partial_values(self):
        cases = [
            ({}, (None, None)),
            ({"status": None, "ranked": None}, (None, None)),
            ({"status": "pending"}, ("pending", None)),
            ({"ranked": 0}, (None, 0)),
            ({"status": None, "ranked": 0}, (None, 0)),
            ({"status": "ranked", "ranked": None}, ("ranked", None)),
            ({"status": "future-status", "ranked": 99}, ("future-status", 99)),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                payload = {"id": 42, **fields, "beatmaps": [{"id": 101, **fields}]}
                result = osu_api.normalize_beatmapset(payload, include_raw=True)
                lookup_payload = {"id": 101, **fields, "beatmapset": payload}
                lookup = osu_api.normalize_beatmap(lookup_payload, include_raw=True)
                for entry in (result, result["beatmaps"][0], lookup, lookup["beatmapset"]):
                    self.assertEqual((entry["status"], entry["ranked"]), expected)
                self.assertIs(result["raw"], payload)
                self.assertIs(lookup["raw"], lookup_payload)
                self.assertEqual(result["raw"]["beatmaps"][0], {"id": 101, **fields})
                self.assertNotIn("raw", lookup["beatmapset"])

    def test_numeric_status_codes_survive_without_string_status(self):
        for code in (-2, -1, 0, 1, 2, 3, 4):
            with self.subTest(code=code):
                result = osu_api.normalize_beatmapset({
                    "id": 42, "ranked": code, "beatmaps": [{"id": 101, "ranked": code}],
                })
                lookup = osu_api.normalize_beatmap({"id": 101, "ranked": code})
                for entry in (result, result["beatmaps"][0], lookup):
                    self.assertIsNone(entry["status"])
                    self.assertEqual(entry["ranked"], code)
                    self.assertIs(type(entry["ranked"]), int)
                self.assertIsNone(lookup["beatmapset"])

    def test_numeric_status_uses_existing_integer_coercion(self):
        result = osu_api.normalize_beatmapset({
            "id": 42, "ranked": "1", "beatmaps": [{"id": 101, "ranked": "0"}],
        })
        self.assertEqual(result["ranked"], 1)
        self.assertEqual(result["beatmaps"][0]["ranked"], 0)

    def test_boolean_numeric_status_is_rejected(self):
        for value in (False, True):
            for payload in (
                {"id": 42, "ranked": value},
                {"id": 42, "beatmaps": [{"id": 101, "ranked": value}]},
            ):
                with self.subTest(value=value, payload=payload):
                    with self.assertRaises(osu_api.OsuApiError):
                        osu_api.normalize_beatmapset(payload)
            with self.subTest(value=value, lookup=True):
                with self.assertRaises(osu_api.OsuApiError):
                    osu_api.normalize_beatmap({"id": 101, "ranked": value})


class NormalizationErrorTests(unittest.TestCase):
    def test_unexpected_payload_shapes_raise(self):
        cases = [
            ("tags payload not an object", lambda: osu_api.normalize_tags(None)),
            ("tags payload without tags list", lambda: osu_api.normalize_tags({"tags": "x"})),
            ("tag entry not an object", lambda: osu_api.normalize_tags({"tags": [7]})),
            ("tag name not a string", lambda: osu_api.normalize_tags({"tags": [{"id": 1, "name": 5}]})),
            ("tag_types not a list", lambda: osu_api.normalize_tags({"tags": [], "tag_types": "x"})),
            ("beatmapset payload not an object", lambda: osu_api.normalize_beatmapset(None)),
            ("beatmapset missing id", lambda: osu_api.normalize_beatmapset({"beatmaps": []})),
            ("beatmaps not a list", lambda: osu_api.normalize_beatmapset({"id": 1, "beatmaps": "x"})),
            ("top_tag_ids not a list",
             lambda: osu_api.normalize_beatmapset({"id": 1, "beatmaps": [{"id": 2, "top_tag_ids": "x"}]})),
            ("top_tag_ids entry not an object",
             lambda: osu_api.normalize_beatmapset({"id": 1, "beatmaps": [{"id": 2, "top_tag_ids": [3]}]})),
            ("tags field not a string",
             lambda: osu_api.normalize_beatmapset({"id": 1, "tags": 5, "beatmaps": []})),
            ("beatmap payload not an object", lambda: osu_api.normalize_beatmap(None)),
            ("beatmapset field not an object", lambda: osu_api.normalize_beatmap({"id": 1, "beatmapset": 7})),
        ]
        for label, call in cases:
            with self.subTest(case=label):
                with self.assertRaises(osu_api.OsuApiError):
                    call()

    def test_tag_dictionary_must_be_a_mapping_or_tags_payload(self):
        with self.assertRaises(ValueError):
            osu_api.normalize_beatmapset(BEATMAPSET_PAYLOAD, tag_dictionary=7)

    def test_lenient_value_coercion(self):
        result = osu_api.normalize_beatmapset({
            "id": "42", "title": None, "user_id": "7", "status": None, "tags": None,
            "beatmaps": [{"id": "101", "difficulty_rating": "4.2"}],
        })
        self.assertEqual(result["id"], 42)
        self.assertIsNone(result["title"])
        self.assertEqual(result["user_id"], 7)
        self.assertEqual(result["mapper_tags"], [])
        self.assertEqual(result["beatmaps"][0]["id"], 101)
        self.assertEqual(result["beatmaps"][0]["difficulty_rating"], 4.2)


class ErrorSafetyTests(unittest.TestCase):
    def test_http_error_surfaces_status_and_detail(self):
        client, _ = make_client(routes={
            "/api/v2/beatmapsets/42": http_error("/api/v2/beatmapsets/42", 404, {"error": "Not found"})})
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.fetch_beatmapset(42)
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(ctx.exception.endpoint, "/api/v2/beatmapsets/42")
        self.assertIn("404", str(ctx.exception))
        self.assertIn("Not found", str(ctx.exception))

    def test_invalid_json_response_raises(self):
        client, _ = make_client(routes={"/api/v2/tags": FakeResponse(body=b"<html>503</html>")})
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.get_json("/tags")
        self.assertIn("JSON", str(ctx.exception))

    def test_transport_failure_wrapped(self):
        client, _ = make_client(
            routes={"/api/v2/tags": urllib.error.URLError(OSError("connection refused"))})
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.get_json("/tags")
        self.assertIsNone(ctx.exception.status)
        self.assertIn("URLError", str(ctx.exception))
        self.assertNotIn(TOKEN, str(ctx.exception))

    def test_unexpected_error_status_body(self):
        client, _ = make_client(routes={"/api/v2/tags": FakeResponse(payload={"error": "boom"}, status=503)})
        with self.assertRaises(osu_api.OsuApiError) as ctx:
            client.get_json("/tags")
        self.assertEqual(ctx.exception.status, 503)
        self.assertIn("boom", str(ctx.exception))

    def test_errors_and_logs_never_disclose_secrets(self):
        client, transport = make_client(routes={"/api/v2/tags": [
            http_error("/api/v2/tags", 500, {"error": "boom"}),
            urllib.error.URLError(OSError("kaboom")),
        ]})
        with self.assertLogs("desktop.osu_api", level="DEBUG") as captured:
            with self.assertRaises(osu_api.OsuApiError) as first:
                client.get_json("/tags")
            with self.assertRaises(osu_api.OsuApiError) as second:
                client.get_json("/tags")
        for exc in (first.exception, second.exception):
            self.assertNotIn(SECRET, str(exc))
            self.assertNotIn(TOKEN, str(exc))
        self.assertTrue(captured.records)
        joined = "\n".join(record.getMessage() for record in captured.records)
        self.assertNotIn(SECRET, joined)
        self.assertNotIn(TOKEN, joined)
        self.assertEqual(transport.token_requests, 1)


if __name__ == "__main__":
    unittest.main()
