# tests for the login of the API: one key per application, limits on calls and on the size of a request
# run from the project folder:  python -m unittest tests.test_auth -v

import contextlib
import io
import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from scripts import manage_keys
from src.api import Services, create_app
from src.attack_db.hash_db import HashAttackDB
from src.auth import Auth, KeyStore, RateLimiter
from src.guards.stub import LookupGuard
from tests.test_api import LABELS, FakeTier1


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_setup(test, limit=60, max_body=200_000):
    # the client is used as a context manager, like in test_api: then all requests of a test run in one
    # thread, as they do in the real server, and the sqlite connection of the database can be used
    path = os.path.join(tempfile.mkdtemp(), "keys.json")
    store = KeyStore(path)
    keys = {"chatbot": store.create("chatbot"), "support": store.create("support")}
    clock = FakeClock()
    services = Services(make_db=HashAttackDB, make_tier1=FakeTier1,
                        make_guard=lambda app: LookupGuard(LABELS), share=True)
    api = create_app(services, auth=Auth(store, RateLimiter(limit=limit, window=60, clock=clock)), max_body=max_body)
    client = TestClient(api)
    client.__enter__()
    test.addCleanup(client.__exit__, None, None, None)
    return client, keys, store, clock


def call(client, path, app, text, key=None):
    headers = {"X-API-Key": key} if key else {}
    return client.post(path, json={"app": app, "text": text}, headers=headers)


class LoginTests(unittest.TestCase):
    def setUp(self):
        self.client, self.keys, self.store, self.clock = make_setup(self)

    def test_a_call_without_a_key_is_refused(self):
        self.assertEqual(call(self.client, "/check", "chatbot", "nice day").status_code, 401)
        self.assertEqual(call(self.client, "/feedback", "chatbot", "odd attack").status_code, 401)
        self.assertEqual(self.client.get("/stats").status_code, 401)

    def test_an_unknown_key_is_refused(self):
        self.assertEqual(call(self.client, "/check", "chatbot", "nice day", key="sg_wrong").status_code, 401)

    def test_the_right_key_works(self):
        answer = call(self.client, "/check", "chatbot", "nice day", key=self.keys["chatbot"])
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.json()["verdict"], "pass")

    def test_a_key_cannot_be_used_under_another_name(self):
        answer = call(self.client, "/check", "support", "nice day", key=self.keys["chatbot"])
        self.assertEqual(answer.status_code, 403)
        self.assertEqual(call(self.client, "/feedback", "support", "odd attack", key=self.keys["chatbot"]).status_code, 403)

    def test_a_refused_call_does_not_reach_the_service(self):
        call(self.client, "/feedback", "chatbot", "odd attack")      # no key
        health = self.client.get("/health", headers={"X-API-Key": self.keys["chatbot"]}).json()
        self.assertEqual(health["attacks_stored"], 0)
        self.assertEqual(health["apps"], 0)

    def test_reports_and_sharing_work_with_keys(self):
        call(self.client, "/feedback", "chatbot", "odd attack", key=self.keys["chatbot"])
        answer = call(self.client, "/check", "support", "odd attack", key=self.keys["support"]).json()
        self.assertEqual((answer["verdict"], answer["decided_by"]), ("block", "memory"))

    def test_stats_show_only_the_numbers_of_the_calling_app(self):
        call(self.client, "/check", "chatbot", "nice day", key=self.keys["chatbot"])
        call(self.client, "/check", "support", "nice day", key=self.keys["support"])
        stats = self.client.get("/stats", headers={"X-API-Key": self.keys["chatbot"]}).json()
        self.assertEqual(list(stats), ["chatbot"])

    def test_health_needs_no_key_but_tells_nothing_without_one(self):
        call(self.client, "/feedback", "chatbot", "odd attack", key=self.keys["chatbot"])
        for headers in ({}, {"X-API-Key": "sg_wrong"}):
            answer = self.client.get("/health", headers=headers)
            self.assertEqual(answer.status_code, 200)
            self.assertEqual(answer.json(), {"status": "ok"})
        full = self.client.get("/health", headers={"X-API-Key": self.keys["chatbot"]}).json()
        self.assertEqual(full["attacks_stored"], 1)
        self.assertIn("apps", full)

    def test_a_health_call_does_not_use_up_the_limit(self):
        client, keys, _, _ = make_setup(self, limit=2)
        for _ in range(5):
            client.get("/health", headers={"X-API-Key": keys["chatbot"]})
        self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 200)

    def test_a_deleted_key_stops_working_without_a_restart(self):
        self.assertEqual(call(self.client, "/check", "chatbot", "nice day", key=self.keys["chatbot"]).status_code, 200)
        KeyStore(self.store.path).delete("chatbot")       # another process, for example manage_keys.py
        self.assertEqual(call(self.client, "/check", "chatbot", "nice day", key=self.keys["chatbot"]).status_code, 401)

    def test_a_new_key_works_without_a_restart(self):
        key = KeyStore(self.store.path).create("mail")
        self.assertEqual(call(self.client, "/check", "mail", "nice day", key=key).status_code, 200)


class LimitTests(unittest.TestCase):
    def test_too_many_calls_get_429_and_the_other_app_is_not_affected(self):
        client, keys, _, clock = make_setup(self, limit=3)
        for _ in range(3):
            self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 200)
        refused = call(client, "/check", "chatbot", "nice day", key=keys["chatbot"])
        self.assertEqual(refused.status_code, 429)
        self.assertGreaterEqual(int(refused.headers["Retry-After"]), 1)
        self.assertEqual(call(client, "/check", "support", "nice day", key=keys["support"]).status_code, 200)

    def test_calls_are_allowed_again_after_the_window(self):
        client, keys, _, clock = make_setup(self, limit=2)
        for _ in range(2):
            call(client, "/check", "chatbot", "nice day", key=keys["chatbot"])
        self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 429)
        clock.now += 61
        self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 200)

    def test_limit_zero_means_no_limit(self):
        client, keys, _, _ = make_setup(self, limit=0)
        for _ in range(100):
            self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 200)

    def test_a_request_that_is_too_big_is_refused(self):
        client, keys, _, _ = make_setup(self, max_body=500)
        answer = call(client, "/check", "chatbot", "x" * 1000, key=keys["chatbot"])
        self.assertEqual(answer.status_code, 413)
        self.assertEqual(call(client, "/check", "chatbot", "nice day", key=keys["chatbot"]).status_code, 200)


class KeyStoreTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "keys.json")
        self.store = KeyStore(self.path)

    def test_the_file_keeps_only_a_hash_of_the_key(self):
        key = self.store.create("chatbot")
        with open(self.path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn(key, text)
        self.assertEqual(len(json.loads(text)["chatbot"]["hash"]), 64)
        self.assertEqual(self.store.app_for(key), "chatbot")

    def test_a_second_create_needs_rotate(self):
        self.store.create("chatbot")
        with self.assertRaises(ValueError):
            self.store.create("chatbot")

    def test_rotate_replaces_the_key(self):
        old = self.store.create("chatbot")
        new = self.store.create("chatbot", rotate=True)
        self.assertIsNone(self.store.app_for(old))
        self.assertEqual(self.store.app_for(new), "chatbot")
        with self.assertRaises(ValueError):
            self.store.create("other", rotate=True)

    def test_delete_and_bad_names(self):
        key = self.store.create("chatbot")
        self.store.delete("chatbot")
        self.assertIsNone(self.store.app_for(key))
        with self.assertRaises(ValueError):
            self.store.delete("chatbot")
        for bad in ("", "has space", "a" * 101, "semi;colon"):
            with self.assertRaises(ValueError):
                self.store.create(bad)

    def test_no_file_means_no_keys(self):
        self.assertIsNone(self.store.app_for("sg_anything"))
        self.assertIsNone(self.store.app_for(None))
        self.assertEqual(self.store.count(), 0)


class ManageKeysScriptTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "keys.json")

    def run_script(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = manage_keys.main(["--keys", self.path, *argv])
        return code, out.getvalue()

    def test_create_prints_a_key_that_works_and_list_shows_the_app(self):
        code, text = self.run_script("create", "chatbot")
        self.assertEqual(code, 0)
        key = [word for word in text.split() if word.startswith("sg_")][0]
        self.assertEqual(KeyStore(self.path).app_for(key), "chatbot")
        self.assertIn("chatbot", self.run_script("list")[1])

    def test_errors_are_explained(self):
        self.run_script("create", "chatbot")
        code, text = self.run_script("create", "chatbot")
        self.assertEqual(code, 1)
        self.assertIn("rotate", text)
        self.assertEqual(self.run_script("delete", "nobody")[0], 1)

    def test_delete_locks_the_app_out(self):
        _, text = self.run_script("create", "chatbot")
        key = [word for word in text.split() if word.startswith("sg_")][0]
        self.run_script("delete", "chatbot")
        self.assertIsNone(KeyStore(self.path).app_for(key))


if __name__ == "__main__":
    unittest.main()
