"""Public research API. Legacy inference is deliberately isolated."""

import hashlib
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import JSON, Column, String, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Session

from .reports import pdf

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="NeuroTrace Research", version="1.0")
engine = create_engine(
    os.getenv("DATABASE_URL", "sqlite:///./neurotrace.db"), hide_parameters=True
)
LOCAL_ONLY = os.getenv("NEUROTRACE_LOCAL_ONLY") == "1"
log = logging.getLogger("uvicorn.error")


class Base(DeclarativeBase):
    pass


class Vault(Base):
    __tablename__ = "vaults"
    owner = Column(String(64), primary_key=True)


class Entry(Base):
    __tablename__ = "entries"
    owner = Column(String(64), primary_key=True)
    key = Column(String(36), primary_key=True)
    payload = Column(JSON, nullable=False)


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: UUID
    date: AwareDatetime
    kind: Literal["Left", "Right", "Line", "Wave", "Spiral", "Freehand"]
    values: dict[str, float] = Field(min_length=1, max_length=20)
    synthetic: bool
    note: str = Field(default="", max_length=300)
    points: list[tuple[float, float, bool]] = Field(
        default_factory=list, max_length=1200
    )

    @model_validator(mode="after")
    def validate_summary(self):
        if any(
            len(k) > 32 or not k.isprintable() or abs(v) > 1e12
            for k, v in self.values.items()
        ):
            raise ValueError("Invalid key")
        if any(not (0 <= x <= 500 and 0 <= y <= 500) for x, y, _ in self.points):
            raise ValueError("Outside canvas")
        if self.kind in ("Left", "Right"):
            if (
                self.values.get("Taps", 0) < 4
                or self.values.get("FPS", 0) < 14.95
                or self.values.get("Visible (%)", 0) < 85
            ):
                raise ValueError("Quality")
        elif self.values.get("Length (px)", 0) < 50:
            raise ValueError("Short stroke")
        return self


class Save(BaseModel):
    consent: Literal[True]
    session: Assessment


class Report(BaseModel):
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
            or any(r.synthetic != self.current.synthetic for r in self.hands)
        ):
            raise ValueError("Expected a drawing and distinct hands from the same mode")
        return self


@app.middleware("http")
async def events(request, call_next):
    start = time.perf_counter()
    try:
        if LOCAL_ONLY and request.url.path.startswith(
            ("/api/v1/accounts", "/api/v1/sessions")
        ):
            response = JSONResponse(
                {"detail": "Server storage disabled"}, status_code=404
            )
        else:
            response = await call_next(request)
    except Exception:
        response = JSONResponse({"detail": "Service unavailable"}, status_code=503)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    log.info(
        json.dumps(
            dict(
                method=request.method,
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
        return list(db.scalars(select(Entry.payload).where(Entry.owner == owner)))


@app.post("/api/v1/sessions")
def save(body: Save, owner=Depends(account)) -> Assessment:
    if body.session.synthetic:
        raise HTTPException(422, "Demo storage disabled")
    with Session(engine) as db:
        db.merge(
            Entry(
                owner=owner,
                key=str(body.session.id),
                payload=body.session.model_dump(mode="json"),
            )
        )
        db.commit()
    return body.session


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
    if p and (r.synthetic != p.synthetic or r.kind != p.kind or p.date >= r.date):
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
