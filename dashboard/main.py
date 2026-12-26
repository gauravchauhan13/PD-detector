"""Public research API. Legacy inference is deliberately isolated."""

import hashlib
import json
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)
from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    String,
    create_engine,
    delete,
    event,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session

from .reports import pdf

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="NeuroTrace Research", version="1.0")
engine = create_engine(
    os.getenv("DATABASE_URL", "sqlite:///./neurotrace.db"), hide_parameters=True
)
LOCAL_ONLY = os.getenv("NEUROTRACE_LOCAL_ONLY") == "1"
RETENTION = int(os.getenv("NEUROTRACE_RETENTION_DAYS", "90"))
if not 1 <= RETENTION <= 3650:
    raise ValueError("Invalid retention")
log = logging.getLogger("uvicorn.error")


if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def enable_delete(conn, record):
        conn.execute("PRAGMA secure_delete = ON")


class Base(DeclarativeBase):
    pass


class Vault(Base):
    __tablename__ = "vaults"
    owner = Column(String(64), primary_key=True)


class Entry(Base):
    __tablename__ = "entries"
    owner = Column(String(64), primary_key=True)
    key = Column(String(36), primary_key=True)
    saved_at = Column(BigInteger, nullable=False, default=lambda: int(time.time()))
    payload = Column(JSON, nullable=False)


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: UUID
    date: AwareDatetime
    kind: Literal["Left", "Right", "Line", "Wave", "Spiral", "Freehand"]
    values: dict[str, float] = Field(min_length=1, max_length=40)
    device: Literal[
        "webcam", "video", "mouse", "pen", "touch", "synthetic", "unknown"
    ] = "unknown"
    protocol: Literal["nt-motion-2", "legacy"] = "legacy"
    model: Literal["none"] = "none"
    synthetic: StrictBool
    note: str = Field(default="", max_length=300)
    points: list[tuple[float, float, bool]] = Field(
        default_factory=list, max_length=1200
    )

    @model_validator(mode="after")
    def validate_summary(self):
        if any(
            len(k) > 40 or not k.isprintable() or abs(v) > 1e12
            for k, v in self.values.items()
        ):
            raise ValueError("Invalid key")
        if any(not (0 <= x <= 500 and 0 <= y <= 500) for x, y, _ in self.points):
            raise ValueError("Outside canvas")
        tap = self.kind in ("Left", "Right")
        v = self.values
        if self.protocol == "legacy" and self.device != "unknown":
            raise ValueError("Ambiguous protocol")
        if self.protocol == "nt-motion-2":
            if self.synthetic != (self.device == "synthetic") or (
                not self.synthetic
                and self.device
                not in (("webcam", "video") if tap else ("mouse", "pen", "touch"))
            ):
                raise ValueError("Device")
            if v.get("Duration (s)", 0) <= 0:
                raise ValueError("Duration")
            if tap:
                if (
                    not 7.5 <= v["Duration (s)"] <= 8.25
                    or not 0 < v.get("Max gap (ms)", 0) <= 250.001
                    or v.get("Amplitude (palms)", 0) <= 0
                    or v.get("Frequency (Hz)", 0) <= 0
                    or self.points
                ):
                    raise ValueError("Hand")
            elif (
                v.get("Speed (px/s)", 0) <= 0
                or (
                    self.kind != "Freehand"
                    and not 65 <= v.get("Guide coverage (%)", 0) <= 100
                )
                or (
                    "Pressure" in v
                    and (self.device != "pen" or not 0 < v["Pressure"] <= 1)
                )
            ):
                raise ValueError("Drawing")
        if tap:
            if (
                self.values.get("Taps", 0) < 4
                or self.values.get("FPS", 0) < 14.95
                or not 85 <= self.values.get("Visible (%)", 0) <= 100
            ):
                raise ValueError("Quality")
        elif self.values.get("Length (px)", 0) < 50:
            raise ValueError("Short stroke")
        return self


class Save(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consent: StrictBool

    @model_validator(mode="after")
    def confirmed(self):
        if not self.consent:
            raise ValueError("Consent required")
        return self

    session: Assessment


class Bundle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consent: StrictBool

    @model_validator(mode="after")
    def confirmed(self):
        if not self.consent:
            raise ValueError("Consent required")
        return self

    sessions: list[Assessment] = Field(min_length=2, max_length=3)


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current: Assessment
    previous: Assessment | None = None
    hands: list[Assessment] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def matching_tasks(self):
        sides = {r.kind for r in self.hands}
        if self.hands and (
            self.current.kind in ("Left", "Right")
            or len(sides) != len(self.hands)
            or not sides.issubset({"Left", "Right"})
            or any(
                r.synthetic != self.current.synthetic
                or r.protocol != self.current.protocol
                for r in self.hands
            )
        ):
            raise ValueError("Expected a drawing and distinct hands from the same mode")
        return self


# Short-lived in-process quotas. No IP addresses persisted or read from client headers.
class Limit:
    def __init__(self):
        self.windows = OrderedDict()
        self.lock = Lock()

    def allow(self, client, route, now):
        if route == "/api/v1/accounts":
            bucket, limit = "create", 10
        elif route == "/api/v1/report":
            bucket, limit = "pdf", 30
        else:
            bucket, limit = "writes", 120
        key = (client, bucket)
        with self.lock:
            start, n = self.windows.pop(key, (now, 0))
            if now - start >= 60:
                start, n = now, 0
            self.windows[key] = (start, n + 1)
            if len(self.windows) > 4096:
                self.windows.popitem(last=False)
            return n < limit


limiter = Limit()


@app.middleware("http")
async def events(request, call_next):
    start = time.perf_counter()
    try:
        if request.method in ("POST", "DELETE") and not limiter.allow(
            request.client.host if request.client else "unknown",
            request.url.path.rstrip("/") if request.method == "POST" else "",
            time.monotonic(),
        ):
            response = JSONResponse(
                {"detail": "Too many requests"},
                status_code=429,
                headers={"Retry-After": "60"},
            )
        elif request.method == "POST" and (
            "content-length" not in request.headers
            or "transfer-encoding" in request.headers
        ):
            response = JSONResponse(
                {"detail": "Content length required"}, status_code=411
            )
        elif (
            request.method == "POST"
            and int(request.headers.get("content-length", "0")) > 256000
        ):
            response = JSONResponse({"detail": "Payload too large"}, status_code=413)
        elif (
            request.method == "POST"
            and request.url.path.startswith(("/api/v1/report", "/api/v1/sessions"))
            and request.headers.get("content-type", "").split(";")[0].lower()
            != "application/json"
        ):
            response = JSONResponse({"detail": "JSON required"}, status_code=415)
        elif LOCAL_ONLY and request.url.path.startswith(
            ("/api/v1/accounts", "/api/v1/sessions")
        ):
            response = JSONResponse(
                {"detail": "Server storage disabled"}, status_code=404
            )
        else:
            response = await call_next(request)
    except Exception:
        response = JSONResponse({"detail": "Service unavailable"}, status_code=503)
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; script-src 'self' 'wasm-unsafe-eval' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline'; connect-src 'self' https://cdn.jsdelivr.net https://storage.googleapis.com; media-src 'self' blob:; img-src 'self' blob: data:; worker-src 'self' blob:"
        )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    log.info(
        json.dumps(
            dict(
                method=request.method,
                route=getattr(request.scope.get("route"), "path", "unknown"),
                status=response.status_code,
                ms=round((time.perf_counter() - start) * 1000, 2),
            )
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Invalid assessment or consent"}, status_code=422)


@app.get("/")
def home():
    return FileResponse(STATIC / "neuro.html")


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    if LOCAL_ONLY:
        return {"status": "ok", "storage": "browser"}
    with engine.connect() as db:
        db.execute(select(Vault.owner).limit(1))
        db.execute(select(Entry.saved_at).limit(1))
    return {"status": "ok"}


@app.get("/api/v1/models")
def readiness() -> dict[str, bool]:
    return {
        "server_storage": not LOCAL_ONLY,
        "live_predictions": False,
        "fusion": False,
        "offline_metrics": all(
            (STATIC / "bench" / f"{k}.json").exists() for k in ("drawing", "tapping")
        ),
    }


def validate_catalog(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Empty registry")
    ids = set()
    for r in records:
        if (
            not isinstance(r, dict)
            or r["task"] not in ("sst", "dst", "tap")
            or r["status"] != "offline only"
        ):
            raise ValueError("Registry status")
        uid = r["id"]
        if (
            uid in ids
            or not re.fullmatch(r"[0-9]{8}T[0-9]{6}-[a-z]+-[a-z0-9+]+-[0-9a-f]{6}", uid)
            or uid.split("-")[1:3] != [r["task"], r["variant"]]
        ):
            raise ValueError("Registry version")
        ids.add(uid)
        tap = r["task"] == "tap"
        if (r["dataset"], r["target"]) != (
            ("ROC-HCI", "hand rating 0-4") if tap else ("UCI 395", "tablet PD class")
        ):
            raise ValueError("Registry target")
        if (
            not r["sources"]
            or not isinstance(r["sources"], dict)
            or not r["input"]
            or not r["configuration"]
            or r["compatibility"] != "No browser parity. First fold only."
        ):
            raise ValueError("Missing provenance")
        for h in (r["sha256"], r["split"], r["preprocessing"], *r["sources"].values()):
            if not re.fullmatch("[a-f0-9]{64}", h):
                raise ValueError("Invalid digest")
        if tap:
            if not 0 <= r["metrics"]["mae"] < float("inf"):
                raise ValueError("MAE")
        elif not 0 <= r["mean_split"]["roc_auc"] <= 1:
            raise ValueError("AUC")
    return records


def catalog():
    root = STATIC.parent
    raw = (root / "registry.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != (root / "registry.sha256").read_text().strip()
    ):
        raise ValueError("Registry integrity")
    return validate_catalog(json.loads(raw))


@app.get("/api/v1/registry")
def registry() -> list[dict]:
    try:
        return catalog()
    except (ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "Research registry unavailable") from None


@app.get("/api/v1/ready")
def ready() -> dict[str, str | int]:
    count = len(registry())
    health()
    if not readiness()["offline_metrics"]:
        raise HTTPException(503, "Missing assets")
    return {
        "status": "ready",
        "protocol": "nt-motion-2",
        "offline_experiments": count,
        "inference": "disabled",
        "storage": "browser" if LOCAL_ONLY else "vault",
        "retention_days": 0 if LOCAL_ONLY else RETENTION,
    }


def purge(db):
    db.execute(
        delete(Entry).where(Entry.saved_at <= int(time.time()) - RETENTION * 86400)
    )


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def account(token: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    owner = fingerprint(token.credentials)
    with Session(engine) as db:
        if db.get(Vault, owner) is None:
            raise HTTPException(401, "Invalid account")
    return owner


@app.post("/api/v1/accounts", status_code=201)
def create() -> dict[str, str]:
    key = secrets.token_urlsafe(32)
    with Session(engine) as db:
        db.add(Vault(owner=fingerprint(key)))
        db.commit()
    return {"key": key}


@app.get("/api/v1/sessions")
def history(owner=Depends(account)) -> list[Assessment]:
    with Session(engine) as db:
        purge(db)
        db.commit()
        return list(db.scalars(select(Entry.payload).where(Entry.owner == owner)))


@app.post("/api/v1/sessions")
def save(body: Save, owner=Depends(account)) -> Assessment:
    persist(owner, [body.session])
    return body.session


def persist(owner, sessions):
    if any(r.synthetic for r in sessions):
        raise HTTPException(422, "Demo storage disabled")
    with Session(engine) as db:
        purge(db)
        for r in sessions:
            db.merge(
                Entry(
                    owner=owner,
                    key=str(r.id),
                    saved_at=int(time.time()),
                    payload=r.model_dump(mode="json"),
                )
            )
        db.commit()


@app.post("/api/v1/sessions/bundle")
def save_bundle(body: Bundle, owner=Depends(account)) -> list[Assessment]:
    rows = body.sessions
    kinds = {r.kind for r in rows}
    if (
        len(kinds) != len(rows)
        or len({r.id for r in rows}) != len(rows)
        or len(kinds - {"Left", "Right"}) != 1
        or any(r.protocol != "nt-motion-2" for r in rows)
    ):
        raise HTTPException(422, "Expected independent hands and one drawing")
    persist(owner, rows)
    return rows


@app.delete("/api/v1/sessions/{session_id}", status_code=204)
def delete_session(session_id: UUID, owner=Depends(account)):
    with Session(engine) as db:
        db.execute(
            delete(Entry).where(Entry.owner == owner, Entry.key == str(session_id))
        )
        db.commit()


@app.delete("/api/v1/accounts", status_code=204)
def remove(owner=Depends(account)):
    with Session(engine) as db:
        db.execute(delete(Entry).where(Entry.owner == owner))
        db.execute(delete(Vault).where(Vault.owner == owner))
        db.commit()


@app.post("/api/v1/report", response_class=Response)
def report(body: Report):
    r, p = body.current, body.previous
    if p and (
        r.synthetic != p.synthetic
        or r.kind != p.kind
        or p.date >= r.date
        or (p.device, p.protocol, p.model) != (r.device, r.protocol, r.model)
    ):
        raise HTTPException(422, "Incompatible comparison")
    return Response(
        pdf(r, p, body.hands),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=NeuroTrace.pdf"},
    )


# Serve only the new application assets.
@app.get("/static/{asset}")
def resource(asset: str):
    if asset not in {
        "neuro.css",
        "neuro.mjs",
        "motion.mjs",
        "research.mjs",
        "capture.mjs",
        "sessions.mjs",
        "inter.woff2",
        "inter-license.txt",
    }:
        raise HTTPException(404)
    return FileResponse(
        STATIC / asset, media_type="text/javascript" if asset.endswith(".mjs") else None
    )


app.mount("/static/bench", StaticFiles(directory=STATIC / "bench"))
