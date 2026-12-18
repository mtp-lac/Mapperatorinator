"""Qt tests for browser osu! sign-in controls on the Training -> Dataset tab.

Uses an offline fake client and an in-memory credential store; no browser,
network or real OS keyring is touched.
"""

import json
import os
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from desktop import osu_api
from desktop.osu_api import (
    CLIENT_ID_KEY,
    CLIENT_SECRET_KEY,
    USER_SESSION_KEY,
    InMemoryCredentialStore,
    OsuApiError,
    OsuAuthError,
)
from desktop.training_page import TrainingPage

APP = QApplication.instance() or QApplication([])
APP.setApplicationName("Mapperatorinator Osu Sign-in Tests")


def _wait(signal, timeout=5000):
    loop = QEventLoop()
    signal.connect(loop.quit)
    QTimer.singleShot(timeout, loop.quit)
    loop.exec()


def _spin_until(condition, timeout=5000):
    deadline = time.monotonic() + timeout / 1000
    while time.monotonic() < deadline:
        if condition():
            return True
        APP.processEvents()
        time.sleep(0.01)
    return False


def session_json(profile=None):
    return json.dumps({
        "access_token": "ACCESS-TOKEN",
        "refresh_token": "REFRESH-TOKEN",
        "expires_in": 86400.0,
        "expires_at": time.time() + 86400.0,
        "user": profile or {"id": 7, "username": "Mapper", "avatar_url": None, "country_code": None},
    })


class FakeSignInClient:
    """Offline API client double supporting browser sign-in."""

    def __init__(self, *, store=None, profile=None, error=None, wait_for_cancel=False, tags_error=None):
        self.store = store
        self.profile = profile or {"id": 7, "username": "Mapper", "avatar_url": None, "country_code": None}
        self.error = error
        self.wait_for_cancel = wait_for_cancel
        self.tags_error = tags_error
        self.calls = []
        self.entered = threading.Event()
        self.finished = threading.Event()

    def login_with_browser(self, *, redirect_uri=None, cancel_event=None, open_browser=None):
        self.calls.append({
            "redirect_uri": redirect_uri,
            "cancel_event": cancel_event,
            "open_browser": open_browser,
        })
        self.entered.set()
        try:
            if self.wait_for_cancel:
                while not cancel_event.is_set():
                    time.sleep(0.01)
                raise OsuAuthError("osu! sign-in cancelled.")
            if self.error is not None:
                raise self.error
            if self.store is not None:
                self.store.set(USER_SESSION_KEY, session_json(self.profile))
            return self.profile
        finally:
            self.finished.set()

    def fetch_tags(self):
        if self.tags_error is not None:
            raise OsuApiError(self.tags_error)
        return {"tag_types": [], "tags": [
            {"id": 12, "name": "aim", "description": None, "tag_type_id": 1},
            {"id": 34, "name": "speed", "description": None, "tag_type_id": 1},
        ]}


class TrainingPageSignInTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryCredentialStore()
        self.pages = []

    def tearDown(self):
        for page in self.pages:
            page.shutdown()
            page.deleteLater()
        APP.processEvents()

    def _page(self, client, *, opener=None):
        page = TrainingPage(
            credential_store=self.store,
            client_factory=lambda: client,
            browser_opener=opener or (lambda _url: True),
        )
        self.pages.append(page)
        return page

    def _fill(self, page, client_id="12345", secret="s3cret-value"):
        page.client_id_edit.setText(client_id)
        page.client_secret_edit.setText(secret)

    def test_sign_in_success_updates_account_status_and_uses_redirect_uri(self):
        client = FakeSignInClient(store=self.store)
        opener = lambda _url: True
        page = self._page(client, opener=opener)
        results = []
        page.connection_tested.connect(results.append)
        self._fill(page)
        page.redirect_uri_edit.setText("http://localhost:4000/cb")
        page.login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [True])
        self.assertEqual(self.store.get(CLIENT_ID_KEY), "12345")
        self.assertEqual(self.store.get(CLIENT_SECRET_KEY), "s3cret-value")
        self.assertEqual(osu_api.load_redirect_uri(store=self.store), "http://localhost:4000/cb")
        self.assertIsNotNone(osu_api.load_user_session(store=self.store))
        self.assertIn("Signed in as Mapper", page.account_status.text())
        self.assertIn("user #7", page.account_status.text())
        self.assertIn("Signed in as Mapper", page.api_status.text())
        self.assertEqual(page.client_secret_edit.text(), "")
        self.assertEqual(page._tag_names, {12: "aim", 34: "speed"})
        self.assertTrue(page.login_button.isEnabled())
        self.assertTrue(page.cancel_login_button.isHidden())
        self.assertTrue(page.logout_button.isEnabled())
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["redirect_uri"], "http://localhost:4000/cb")
        self.assertIs(client.calls[0]["open_browser"], opener)
        self.assertTrue(callable(client.calls[0]["cancel_event"].is_set))

    def test_redirect_uri_is_restored_and_forget_resets_it(self):
        custom = "http://127.0.0.1:4000/oauth/callback"
        osu_api.store_redirect_uri(custom, store=self.store)
        page = self._page(FakeSignInClient(store=self.store))
        self.assertEqual(page.redirect_uri_edit.text(), custom)
        page.forget_button.click()
        self.assertEqual(page.redirect_uri_edit.text(), osu_api.DEFAULT_REDIRECT_URI)
        self.assertIsNone(osu_api.load_redirect_uri(store=self.store))

    def test_copy_redirect_uri_copies_the_field_value(self):
        page = self._page(FakeSignInClient(store=self.store))
        page.redirect_uri_edit.setText("http://127.0.0.1:4000/oauth/callback")
        page.copy_redirect_button.click()
        self.assertEqual(QApplication.clipboard().text(), "http://127.0.0.1:4000/oauth/callback")
        self.assertIn("copied to the clipboard", page.api_status.text())

    def test_open_oauth_settings_uses_the_account_oauth_page(self):
        page = self._page(FakeSignInClient(store=self.store))
        with patch("desktop.training_page.QDesktopServices.openUrl", return_value=True) as open_url:
            page.open_oauth_settings_button.click()
        self.assertEqual(open_url.call_count, 1)
        self.assertEqual(
            open_url.call_args.args[0].toString(),
            "https://osu.ppy.sh/home/account/edit#new-oauth-application")
        with patch("desktop.training_page.QDesktopServices.openUrl", return_value=False):
            page.open_oauth_settings_button.click()
        self.assertIn("Could not open your web browser", page.api_status.text())

    def test_sign_in_uses_stored_credentials_when_fields_are_blank(self):
        osu_api.store_credentials("12345", "stored-secret", store=self.store)
        client = FakeSignInClient(store=self.store)
        page = self._page(client)
        results = []
        page.connection_tested.connect(results.append)
        page.login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [True])
        self.assertIn("Signed in as Mapper", page.account_status.text())
        self.assertEqual(page.client_secret_edit.text(), "")
        self.assertEqual(client.calls[0]["redirect_uri"], osu_api.DEFAULT_REDIRECT_URI)

    def test_sign_in_with_matching_id_and_blank_secret_uses_stored_secret(self):
        osu_api.store_credentials("12345", "stored-secret", store=self.store)
        client = FakeSignInClient(store=self.store)
        page = self._page(client)
        results = []
        page.connection_tested.connect(results.append)
        page.client_id_edit.setText("12345")
        page.login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [True])
        self.assertEqual(self.store.get(CLIENT_SECRET_KEY), "stored-secret")

    def test_sign_in_validates_inputs_before_starting(self):
        client = FakeSignInClient(store=self.store)
        page = self._page(client)
        self._fill(page, "not-a-number", "s3cret-value")
        page.login_button.click()
        self.assertIn("numeric", page.api_status.text())
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.assertEqual(client.calls, [])

        self._fill(page, "12345", "")
        page.login_button.click()
        self.assertIn("client secret", page.api_status.text())
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.assertEqual(client.calls, [])

        self._fill(page)
        page.redirect_uri_edit.setText("https://example.com:1/callback")
        page.login_button.click()
        self.assertIn("Invalid osu! OAuth redirect URI", page.api_status.text())
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.assertEqual(client.calls, [])

    def test_sign_in_failure_reports_error_without_leaking_secret(self):
        client = FakeSignInClient(
            store=self.store,
            error=OsuAuthError("osu! sign-in was denied or cancelled in the browser."))
        page = self._page(client)
        results = []
        page.connection_tested.connect(results.append)
        self._fill(page)
        page.login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [False])
        self.assertIn("osu! sign-in failed", page.api_status.text())
        self.assertIn("denied", page.api_status.text())
        self.assertNotIn("s3cret-value", page.api_status.text())
        self.assertNotIn("Signed in", page.account_status.text())
        self.assertFalse(page.logout_button.isEnabled())
        self.assertTrue(page.login_button.isEnabled())
        self.assertTrue(page.cancel_login_button.isHidden())

    def test_sign_in_cancel_button_stops_waiting(self):
        client = FakeSignInClient(store=self.store, wait_for_cancel=True)
        page = self._page(client)
        results = []
        page.connection_tested.connect(results.append)
        self._fill(page)
        page.login_button.click()
        self.assertTrue(_spin_until(client.entered.is_set))
        APP.processEvents()
        self.assertFalse(page.cancel_login_button.isHidden())
        self.assertTrue(page.cancel_login_button.isEnabled())
        self.assertFalse(page.login_button.isEnabled())
        self.assertIn("invalid_client", page.api_status.text())
        self.assertIn("Application Callback URL", page.api_status.text())
        page.cancel_login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [False])
        self.assertIn("osu! sign-in cancelled", page.api_status.text())
        self.assertTrue(page.login_button.isEnabled())
        self.assertTrue(page.cancel_login_button.isHidden())
        self.assertFalse(page.logout_button.isEnabled())

    def test_tags_error_after_sign_in_still_reports_signed_in(self):
        client = FakeSignInClient(store=self.store, tags_error="osu! API request failed with HTTP 500")
        page = self._page(client)
        results = []
        page.connection_tested.connect(results.append)
        self._fill(page)
        page.login_button.click()
        _wait(page.connection_tested)
        self.assertEqual(results, [True])
        self.assertIn("Signed in as Mapper", page.api_status.text())
        self.assertIn("Community tags could not be fetched", page.api_status.text())
        self.assertIn("Signed in as Mapper", page.account_status.text())

    def test_sign_out_keeps_client_credentials_and_clears_session(self):
        osu_api.store_credentials("12345", "stored-secret", store=self.store)
        self.store.set(USER_SESSION_KEY, session_json())
        page = self._page(FakeSignInClient(store=self.store))
        self.assertIn("Signed in as Mapper", page.account_status.text())
        self.assertTrue(page.logout_button.isEnabled())
        page.logout_button.click()
        self.assertIsNone(self.store.get(USER_SESSION_KEY))
        self.assertEqual(self.store.get(CLIENT_ID_KEY), "12345")
        self.assertEqual(self.store.get(CLIENT_SECRET_KEY), "stored-secret")
        self.assertIn("Not signed in", page.account_status.text())
        self.assertIn("Signed out", page.api_status.text())
        self.assertFalse(page.logout_button.isEnabled())

    def test_forget_credentials_clears_session_too(self):
        osu_api.store_credentials("12345", "stored-secret", store=self.store)
        self.store.set(USER_SESSION_KEY, session_json())
        page = self._page(FakeSignInClient(store=self.store))
        page.forget_button.click()
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.assertIsNone(self.store.get(CLIENT_SECRET_KEY))
        self.assertIsNone(self.store.get(USER_SESSION_KEY))
        self.assertIn("removed from the OS keyring", page.api_status.text())
        self.assertIn("Not signed in", page.account_status.text())
        self.assertFalse(page.logout_button.isEnabled())

    def test_restored_session_is_shown_on_startup(self):
        self.store.set(USER_SESSION_KEY, session_json())
        page = self._page(FakeSignInClient(store=self.store))
        self.assertIn("Signed in as Mapper", page.account_status.text())
        self.assertTrue(page.logout_button.isEnabled())

    def test_startup_without_session_shows_signed_out_state(self):
        page = self._page(FakeSignInClient(store=self.store))
        self.assertIn("Not signed in", page.account_status.text())
        self.assertFalse(page.logout_button.isEnabled())
        self.assertTrue(page.cancel_login_button.isHidden())

    def test_shutdown_cancels_pending_sign_in(self):
        client = FakeSignInClient(store=self.store, wait_for_cancel=True)
        page = self._page(client)
        self._fill(page)
        page.login_button.click()
        self.assertTrue(_spin_until(client.entered.is_set))
        page.shutdown()
        self.assertTrue(_spin_until(client.finished.is_set))
        self.assertIsNone(self.store.get(USER_SESSION_KEY))


if __name__ == "__main__":
    unittest.main()
