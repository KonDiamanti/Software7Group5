# api.py
# the web front door of the service. Apps send prompts to /check, report missed attacks to /feedback.
#
#   POST /check     {"app": "chatbot", "text": "..."}  ->  block or pass, and what decided it
#   POST /feedback  {"app": "chatbot", "text": "..."}  ->  stores a missed attack in the shared database
#   GET  /stats     how each app's prompts were decided (memory, tier 1 or guard)
#   GET  /health    is the service running, how many attacks are stored (with a login, only "ok" without a key)
#
# With a login (create_app(services, auth=Auth(...))) every call except /health needs the header
# X-API-Key. The key says which application calls, the "app" of the request must be that
# application, and an application may only call so often (429 if it is too often).
# Requests with a body bigger than max_body bytes are refused (413).
#
# With share=True all apps use one attack database and one tier 1 (the network effect).
# With share=False every app gets its own, as if each app ran the check alone.
#
# The endpoints are async on purpose: sqlite connections may only be used in the thread
# that made them, and async endpoints all run in the one thread of the event loop.
# The services are made on first use, inside that thread.

import logging
from collections import Counter
from dataclasses import dataclass, field

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.result import BLOCK
from src.service import PromptService

log = logging.getLogger("sw7.api")


@dataclass
class AppState:
    service: PromptService
    db: object
    tier1: object
    guard: object
    stats: Counter = field(default_factory=Counter)


class Services:
    """One PromptService per app. make_db(), make_tier1() and make_guard(app_name) build the parts."""

    def __init__(self, make_db, make_tier1, make_guard, share=True):
        self.make_db = make_db
        self.make_tier1 = make_tier1
        self.make_guard = make_guard
        self.share = share
        self.apps = {}
        self._shared = None

    def for_app(self, name):
        if name not in self.apps:
            if self.share:
                if self._shared is None:
                    self._shared = (self.make_db(), self.make_tier1())
                db, tier1 = self._shared
            else:
                db, tier1 = self.make_db(), self.make_tier1()
            guard = self.make_guard(name)
            # a tier 1 that can learn (LearningTier1) gets every guard answer
            callback = getattr(tier1, "on_guard_answer", None)
            service = PromptService(db, tier1, guard, on_guard_answer=callback, app_name=name)
            self.apps[name] = AppState(service, db, tier1, guard)
        return self.apps[name]

    def attacks_stored(self):
        databases = {id(state.db): state.db for state in self.apps.values()}
        return sum(db.count() for db in databases.values())


def decided_by(reason):
    if reason == "known_attack":
        return "memory"
    if reason in ("guard_block", "guard_pass"):
        return "guard"
    return "tier1"


class CheckRequest(BaseModel):
    app: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=20000)


class CheckResponse(BaseModel):
    verdict: str
    reason: str
    score: float | None = None
    decided_by: str


MAX_BODY = 200_000   # bytes. A prompt may have 20,000 characters, which is at most about 80,000 bytes.


def create_app(services: Services, auth=None, max_body=MAX_BODY) -> FastAPI:
    api = FastAPI(title="Shared prompt check")

    @api.middleware("http")
    async def limit_body(request, call_next):
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_body:
            return JSONResponse({"detail": "request too big"}, status_code=413)
        return await call_next(request)

    def caller(key, app=None):
        # the application that makes this call. Without a login it is the one in the request.
        if auth is None:
            return app
        name = auth.keys.app_for(key)
        if name is None:
            raise HTTPException(401, "missing or unknown API key (header X-API-Key)")
        if app is not None and app != name:
            raise HTTPException(403, f"this key belongs to {name}, not to {app}")
        allowed, wait = auth.limiter.allow(name)
        if not allowed:
            raise HTTPException(429, "too many requests", headers={"Retry-After": str(wait)})
        return name

    @api.post("/check", response_model=CheckResponse)
    async def check(request: CheckRequest, x_api_key: str | None = Header(default=None)):
        caller(x_api_key, request.app)
        state = services.for_app(request.app)
        try:
            result = state.service.check(request.text)
            verdict, reason, score = result.verdict, result.reason, result.score
        except Exception:
            # if something breaks (for example the guard is down) we fail closed: block
            log.exception("check failed")
            verdict, reason, score = BLOCK, "error", None
        by = "error" if reason == "error" else decided_by(reason)
        state.stats[by] += 1
        state.stats[verdict] += 1
        return CheckResponse(verdict=verdict, reason=reason, score=score, decided_by=by)

    @api.post("/feedback")
    async def feedback(request: CheckRequest, x_api_key: str | None = Header(default=None)):
        # an app reports an attack that got through
        caller(x_api_key, request.app)
        state = services.for_app(request.app)
        state.db.add(request.text, source=f"feedback:{request.app}")
        learn = getattr(state.tier1, "learn", None)
        if learn is not None:
            learn(request.text, True)
        return {"status": "stored", "attacks_stored": services.attacks_stored()}

    @api.get("/stats")
    async def stats(x_api_key: str | None = Header(default=None)):
        name = caller(x_api_key)
        if auth is not None:   # an application sees only its own numbers
            state = services.apps.get(name)
            return {name: dict(state.stats)} if state else {}
        return {name: dict(state.stats) for name, state in services.apps.items()}

    @api.get("/health")
    async def health(x_api_key: str | None = Header(default=None)):
        if auth is not None and auth.keys.app_for(x_api_key) is None:
            return {"status": "ok"}   # without a key only whether the service runs, nothing about its use
        return {"status": "ok", "share": services.share, "apps": len(services.apps),
                "attacks_stored": services.attacks_stored()}

    return api
