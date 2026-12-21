# auth.py
# the login of the API: one key per application, and a limit on how often an application may call.
#
# An application sends its key in the header X-API-Key. The service looks the key up, and that
# tells it which application is calling. The "app" field of the request must be the same name,
# so one application cannot send or report prompts under the name of another.
#
# The keys file keeps only a hash of every key (SHA-256), never the key itself, so a copy of the
# file does not give anybody a working key. A key is shown once, when it is made
# (scripts/manage_keys.py). The server reads the file again when it changes, so a new or deleted
# key works at once, without restarting the server.

import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import deque

APP_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
KEY_PREFIX = "sg_"


def new_key():
    return KEY_PREFIX + secrets.token_urlsafe(24)


def hash_key(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class KeyStore:
    def __init__(self, path):
        self.path = path
        self._mtime = None
        self._apps = {}        # hash of a key -> application name
        self._lock = threading.Lock()

    # --- reading, used by the server ---------------------------------------------

    def _read(self):
        if not os.path.exists(self.path):
            return {}
        with open(self.path, encoding="utf-8") as handle:
            return json.load(handle)

    def _refresh(self):
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except FileNotFoundError:
            mtime = None
        if mtime != self._mtime:
            data = self._read() if mtime is not None else {}
            self._apps = {entry["hash"]: app for app, entry in data.items()}
            self._mtime = mtime

    def app_for(self, key):
        # the application that owns this key, or None
        if not key:
            return None
        with self._lock:
            self._refresh()
            return self._apps.get(hash_key(key))

    def count(self):
        with self._lock:
            self._refresh()
            return len(self._apps)

    # --- changing, used by scripts/manage_keys.py --------------------------------

    def _write(self, data):
        # write to a new file and then replace the old one, so a reader never sees half a file
        temp = self.path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(temp, self.path)

    def apps(self):
        return {app: entry.get("created") for app, entry in self._read().items()}

    def create(self, app, rotate=False):
        # returns the new key. The key itself is not stored, only its hash.
        if not APP_NAME.match(app):
            raise ValueError("an application name has 1 to 100 letters, digits, dots, dashes or underscores")
        data = self._read()
        if app in data and not rotate:
            raise ValueError(f"{app} already has a key. Use rotate to replace it.")
        if app not in data and rotate:
            raise ValueError(f"{app} has no key yet. Use create.")
        key = new_key()
        data[app] = {"hash": hash_key(key), "created": time.time()}
        self._write(data)
        return key

    def delete(self, app):
        data = self._read()
        if app not in data:
            raise ValueError(f"{app} has no key")
        del data[app]
        self._write(data)


class RateLimiter:
    # at most `limit` calls per application in any `window` seconds
    def __init__(self, limit=60, window=60.0, clock=time.monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock
        self._calls = {}
        self._lock = threading.Lock()

    def allow(self, app):
        # (True, 0) if the call may go on, else (False, seconds until it may)
        if not self.limit:
            return True, 0
        now = self.clock()
        with self._lock:
            calls = self._calls.setdefault(app, deque())
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False, max(1, int(self.window - (now - calls[0]) + 0.999))
            calls.append(now)
            return True, 0


class Auth:
    def __init__(self, keys, limiter=None):
        self.keys = keys
        self.limiter = limiter or RateLimiter()
