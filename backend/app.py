"""Fleet Security API.

Start it from the backend folder:

    uvicorn app:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for an interactive page where every
endpoint can be tried from the browser.

This file only translates HTTP into calls on core.session.Session. All the
behaviour lives in core/ and is covered by tests.
"""
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.session import ALERT_MAX, ALERT_MIN, ApiError, Session


class AuditRequest(BaseModel):
    fuel_alert_l: Optional[float] = Field(None, ge=ALERT_MIN, le=ALERT_MAX)


class SettingsRequest(BaseModel):
    fuel_alert_l: float = Field(..., ge=ALERT_MIN, le=ALERT_MAX)


class FolderRequest(BaseModel):
    folder: str


class ScanRequest(BaseModel):
    folder: Optional[str] = None      # default: the project's data/raw folder


class VerdictRequest(BaseModel):
    trip_id: str
    decision: Literal["confirmed", "dismissed"]


def create_app(session=None):
    """Build the app. Tests pass their own Session; normally one is made at startup."""
    holder = {"session": session}

    def S():
        if holder["session"] is None:
            holder["session"] = Session()
        return holder["session"]

    @asynccontextmanager
    async def lifespan(_app):
        S()                       # load the models once, at startup
        yield

    app = FastAPI(title="Fleet Security API", version="0.1.0", lifespan=lifespan)

    # The React dev servers (Vite on 5173, Next.js/CRA on 3000) call this API from the browser
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                       "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.exception_handler(ApiError)
    async def api_error(_request, exc: ApiError):
        return JSONResponse(status_code=exc.status,
                            content={"detail": exc.detail, "messages": exc.messages})

    # ── status ────────────────────────────────────────────────────────
    @app.get("/health")
    def health():
        return S().health()

    # ── getting data in ───────────────────────────────────────────────
    @app.post("/upload")
    def upload(files: List[UploadFile] = File(...), reset: bool = Query(False)):
        """Stage files. Send big sets in batches (reset=true on the first), then call /process."""
        return S().stage([(f.filename, f.file.read()) for f in files], reset=reset)

    @app.post("/process")
    def process():
        """Run the pipeline on everything staged."""
        return S().process()

    @app.post("/process-folder")
    def process_folder(req: FolderRequest):
        """Process a folder of .json files that is on the same machine as the server."""
        return S().process_folder(req.folder)

    @app.get("/summary")
    def summary():
        return S().summary()

    # ── audit and results ─────────────────────────────────────────────
    @app.post("/audit")
    def audit(req: Optional[AuditRequest] = None):
        return S().audit(req.fuel_alert_l if req else None)

    @app.get("/kpis")
    def kpis():
        return S().kpis()

    @app.put("/settings")
    def settings(req: SettingsRequest):
        return S().set_fuel_alert(req.fuel_alert_l)

    @app.get("/trips")
    def trips(status: Optional[str] = None, vehicle: Optional[str] = None,
              pending_only: bool = False,
              limit: int = Query(5000, ge=1, le=20000), offset: int = Query(0, ge=0)):
        return S().trips(status, vehicle, pending_only, limit, offset)

    @app.get("/trips/{trip_id}")
    def trip(trip_id: str):
        return S().trip_detail(trip_id)

    @app.get("/trips/{trip_id}/route")
    def route(trip_id: str):
        return S().route(trip_id)

    # ── operator verdicts ─────────────────────────────────────────────
    @app.post("/verdicts")
    def add_verdict(req: VerdictRequest):
        return S().record_verdict(req.trip_id, req.decision)

    @app.get("/verdicts")
    def verdicts():
        return S().verdict_log()

    @app.delete("/verdicts")
    def clear_verdicts():
        return S().clear_verdict_log()

    # ── analytics and scanner ─────────────────────────────────────────
    @app.get("/impact")
    def impact():
        return S().impact()

    @app.post("/scanner")
    def scanner(req: Optional[ScanRequest] = None):
        return S().scan(req.folder if req else None)

    return app


app = create_app()
