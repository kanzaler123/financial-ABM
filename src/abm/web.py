"""Loopback-only FastAPI service for Stage 1 live runs and replay."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import multiprocessing
import queue
import re
import secrets
import threading
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Stage1Config
from .run_service import controlled_run_worker
from .stage2 import load_simulation_config, simulation_config_from_dict
from .telemetry import ObserverQueue, TelemetryEvent, TelemetryJournalCursor, read_telemetry

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
COMMANDS = {"pause", "resume", "step", "speed"}
ARTIFACTS = {
    "config": "config.json",
    "summary": "summary.json",
    "manifest": "run_manifest.json",
    "failure": "failure.json",
    "daily-audit": "daily_audit.jsonl",
    "learning-audit": "learning_audit.json",
    "state-arrays": "state_arrays.npz",
    "telemetry-parquet": "telemetry.parquet",
    "telemetry-duckdb": "telemetry.duckdb",
    "stage2-audit": "stage2_audit.json",
    "events": "events.jsonl",
    "overview-png": "stage1_overview.png",
    "overview-svg": "stage1_overview.svg",
    "microstructure-png": "stage1_microstructure.png",
    "microstructure-svg": "stage1_microstructure.svg",
}


@dataclass(slots=True)
class ActiveRun:
    name: str
    config: Stage1Config
    output_dir: Path
    process: Any
    telemetry_queue: Any
    command_queue: Any
    completion_queue: Any
    status_queue: Any
    events: list[TelemetryEvent] = field(default_factory=list)
    state: str = "starting"
    current_day: int = 0
    fingerprint: str | None = None
    published_frames: int = 0
    dropped_frames: int = 0
    error: str | None = None
    _refresh_lock: Any = field(default_factory=threading.Lock, repr=False)
    _channels_closed: bool = field(default=False, repr=False)

    def _close_channels(self) -> None:
        if self._channels_closed:
            return
        self._channels_closed = True
        for channel in (self.telemetry_queue, self.command_queue, self.completion_queue, self.status_queue):
            cancel = getattr(channel, "cancel_join_thread", None)
            if callable(cancel):
                try:
                    cancel()
                except (OSError, ValueError):
                    pass
            close = getattr(channel, "close", None)
            if callable(close):
                try:
                    close()
                except (OSError, ValueError):
                    pass

    def refresh(self) -> None:
        with self._refresh_lock:
            self._refresh_locked()

    def _refresh_locked(self) -> None:
        if self._channels_closed:
            return
        while True:
            try:
                self.events.append(
                    TelemetryEvent.from_dict(self.telemetry_queue.get_nowait())
                )
            except queue.Empty:
                break
            except (EOFError, OSError, ValueError):
                break
        while True:
            try:
                update = self.status_queue.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError, ValueError):
                break
            self._apply(update)
        try:
            completion = self.completion_queue.get_nowait()
        except queue.Empty:
            completion = None
        except (EOFError, OSError, ValueError):
            completion = None
        if completion:
            self._apply(completion)
        if (
            self.state not in ("completed", "failed")
            and not self.process.is_alive()
            and self.process.exitcode is not None
        ):
            self.state = "failed"
            self.error = f"worker exited without completion (exit code {self.process.exitcode})"
        if self.state in ("completed", "failed") and not self.process.is_alive():
            join = getattr(self.process, "join", None)
            if callable(join):
                join(timeout=0.0)
            self._close_channels()

    def _apply(self, update: Mapping[str, Any]) -> None:
        if self.state in ("completed", "failed") and update.get("state") not in ("completed", "failed"):
            return
        self.state = str(update.get("state", self.state))
        self.current_day = int(update.get("current_day", self.current_day))
        self.fingerprint = update.get("fingerprint") or self.fingerprint
        self.published_frames = int(
            update.get("published_frames", self.published_frames)
        )
        self.dropped_frames = int(
            update.get("dropped_frames", self.dropped_frames)
        )
        self.error = update.get("error") or self.error

    def metadata(self) -> dict[str, object]:
        self.refresh()
        return {
            "id": self.name,
            "state": self.state,
            "active": self.process.is_alive(),
            "current_day": self.current_day,
            "trading_days": self.config.trading_days,
            "seed": self.config.seed,
            "population_size": self.config.population_size,
            "latest_sequence_no": (
                self.events[-1].sequence_no if self.events else 0
            ),
            "fingerprint": self.fingerprint,
            "published_frames": self.published_frames,
            "dropped_frames": self.dropped_frames,
            "error": self.error,
        }


class RunRegistry:
    def __init__(self, runs_root: Path):
        self.runs_root = runs_root.resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.active: dict[str, ActiveRun] = {}

    def path_for(self, name: str) -> Path:
        if not SAFE_NAME.fullmatch(name):
            raise ValueError("run name must use 1-64 safe ASCII characters")
        candidate = (self.runs_root / name).resolve()
        if candidate.parent != self.runs_root:
            raise ValueError("run path escapes the runs root")
        return candidate

    def list_runs(self) -> list[dict[str, object]]:
        records = {name: run.metadata() for name, run in self.active.items()}
        for child in self.runs_root.iterdir():
            if child.is_symlink() or not child.is_dir() or child.name in records:
                continue
            summary_path = child / "summary.json"
            config_path = child / "config.json"
            if not config_path.is_file():
                continue
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    continue
                manifest_path = child / "run_manifest.json"
                manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                            if manifest_path.is_file() else {})
                if not isinstance(manifest, dict):
                    continue
                failures = manifest.get("failures", [])
                if not isinstance(failures, list) or any(not isinstance(item, str) for item in failures):
                    continue
                if not failures and not summary_path.is_file():
                    # An incomplete archive alone is not evidence of failure.
                    continue
                summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                           if summary_path.is_file() else {})
                failure_path = child / "failure.json"
                failure = (json.loads(failure_path.read_text(encoding="utf-8"))
                           if failures and failure_path.is_file() else {})
                if not isinstance(summary, dict) or not isinstance(failure, dict):
                    continue
                current_day = int(failure.get("current_day", summary.get("trading_days", 0)))
                trading_days = int(config.get("trading_days", summary.get("trading_days", 0)))
                event_count = int(failure.get("telemetry_events", summary.get("telemetry_events", 0)))
                records[child.name] = {
                    "id": child.name,
                    "state": "failed" if failures else "completed",
                    "active": False,
                    "current_day": current_day,
                    "trading_days": trading_days,
                    "seed": int(config.get("seed", 0)),
                    "population_size": int(config.get("population_size", 0)),
                    "latest_sequence_no": event_count,
                    "fingerprint": None if failures else summary.get("fingerprint"),
                    "published_frames": event_count,
                    "dropped_frames": 0,
                    "error": "; ".join(failures) if failures else None,
                }
            except (OSError, ValueError, TypeError, OverflowError):
                continue
        return sorted(records.values(), key=lambda item: str(item["id"]), reverse=True)

    def start(self, name: str, config: Stage1Config) -> ActiveRun:
        output_dir = self.path_for(name)
        if output_dir.exists() or (output_dir.parent / f".{name}.events.jsonl").exists() or name in self.active:
            raise FileExistsError(name)
        context = multiprocessing.get_context("spawn")
        telemetry_queue = ObserverQueue.create(context, 4096)
        command_queue = context.Queue(maxsize=64)
        completion_queue = context.Queue(maxsize=4)
        status_queue = ObserverQueue.create(context, 64)
        process = context.Process(
            target=controlled_run_worker,
            args=(
                config.to_dict(),
                str(output_dir),
                telemetry_queue,
                command_queue,
                completion_queue,
                status_queue,
            ),
            name=f"abm-web-{name}",
        )
        active = ActiveRun(
            name=name,
            config=config,
            output_dir=output_dir,
            process=process,
            telemetry_queue=telemetry_queue,
            command_queue=command_queue,
            completion_queue=completion_queue,
            status_queue=status_queue,
        )
        try:
            process.start()
        except Exception:
            for channel in (telemetry_queue, command_queue, completion_queue, status_queue):
                channel.close()
            raise
        self.active[name] = active
        return active

    def get(self, name: str) -> ActiveRun | None:
        self.path_for(name)
        return self.active.get(name)


def create_app(
    *,
    runs_root: str | Path = "runs",
    configs_root: str | Path = "configs",
    reports_root: str | Path = "reports",
    web_root: str | Path = "web/dist",
    auth_token: str | None = None,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver"],
    )
    registry = RunRegistry(Path(runs_root))
    config_root = Path(configs_root).resolve()
    report_root = Path(reports_root).resolve()
    static_root = Path(web_root).resolve()
    token = auth_token or secrets.token_urlsafe(32)
    app.state.registry = registry
    app.state.auth_token = token

    def authorize(authorization: str | None) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
        candidate = authorization.removeprefix("Bearer ")
        if not secrets.compare_digest(candidate, token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid bearer token")

    def json_file(root: Path, name: str) -> Path:
        if not SAFE_NAME.fullmatch(name):
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        path = (root / f"{name}.json").resolve()
        if path.parent != root or not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        return path

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/session")
    def session(request: Request) -> dict[str, str]:
        if request.client is None or request.client.host not in (
            "127.0.0.1",
            "::1",
            "testclient",
        ):
            raise HTTPException(status.HTTP_403_FORBIDDEN)
        return {"token": token}

    @app.get("/api/configs")
    def configs(authorization: str | None = Header(default=None)) -> list[dict[str, object]]:
        authorize(authorization)
        records = []
        for path in sorted(config_root.glob("*.json")):
            try:
                config = load_simulation_config(path)
            except (TypeError, ValueError, KeyError):
                continue
            records.append(
                {
                    "id": path.stem,
                    "population_size": config.population_size,
                    "trading_days": config.trading_days,
                    "seed": config.seed,
                }
            )
        return records

    @app.get("/api/configs/{name}")
    def config(name: str, authorization: str | None = Header(default=None)) -> object:
        authorize(authorization)
        path = json_file(config_root, name)
        try:
            return load_simulation_config(path).to_dict()
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    @app.get("/api/runs")
    def runs(authorization: str | None = Header(default=None)) -> list[dict[str, object]]:
        authorize(authorization)
        return registry.list_runs()

    @app.post("/api/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_run(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        authorize(authorization)
        body = await request.body()
        if len(body) > 256 * 1024:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE)
        try:
            payload = json.loads(body)
            name = payload["name"]
            if not isinstance(name, str):
                raise ValueError("run name must be a string")
            if "config" in payload:
                config = simulation_config_from_dict(payload["config"])
            else:
                config = load_simulation_config(
                    json_file(config_root, str(payload["config_name"]))
                )
            if config.population_size > 100_000 or config.trading_days > 100_000:
                raise ValueError("requested run exceeds local resource limits")
            active = registry.start(name, config)
        except FileExistsError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, "run already exists") from exc
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return active.metadata()

    @app.get("/api/runs/{name}")
    def run_detail(name: str, authorization: str | None = Header(default=None)) -> dict[str, object]:
        authorize(authorization)
        try:
            active = registry.get(name)
            if active is not None:
                return active.metadata()
            registry.path_for(name)
        except ValueError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc
        record = next((item for item in registry.list_runs() if item["id"] == name), None)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        return record

    @app.post("/api/runs/{name}/commands", status_code=status.HTTP_202_ACCEPTED)
    async def command_run(
        name: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, str]:
        authorize(authorization)
        try:
            active = registry.get(name)
        except ValueError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc
        if active is None or not active.process.is_alive():
            raise HTTPException(status.HTTP_409_CONFLICT, "run is not active")
        body = await request.body()
        if len(body) > 256 * 1024:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("command must be a JSON object")
            action = payload.get("action")
            if not isinstance(action, str) or action not in COMMANDS:
                raise ValueError("unknown command")
            value = payload.get("value")
            if action == "speed" and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
            ):
                raise ValueError("speed must be a finite positive number")
        except (ValueError, TypeError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        try:
            active.command_queue.put_nowait({"action": action, "value": value})
        except queue.Full as exc:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "command queue is full") from exc
        except (EOFError, OSError, ValueError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, "run command channel is closed") from exc
        return {"status": "accepted"}

    def events_for(
        name: str, after: int, limit: int | None,
        journal_cursor: TelemetryJournalCursor | None = None,
    ) -> tuple[TelemetryEvent, ...]:
        active = registry.get(name)
        if active is not None:
            active.refresh()
            try:
                return read_telemetry(active.output_dir, after_sequence=after, limit=limit,
                                      journal_cursor=journal_cursor)
            except FileNotFoundError:
                pass
            events = tuple(event for event in active.events if event.sequence_no > after)
            return events if limit is None else events[:limit]
        path = registry.path_for(name)
        try:
            return read_telemetry(path, after_sequence=after, limit=limit,
                                  journal_cursor=journal_cursor)
        except FileNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc

    @app.get("/api/runs/{name}/events")
    def events(
        name: str,
        after: int = Query(default=-1, ge=-1),
        limit: int = Query(default=1000, ge=1, le=10_000),
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, object]]:
        authorize(authorization)
        try:
            return [event.to_dict() for event in events_for(name, after, limit)]
        except ValueError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc

    @app.get("/api/runs/{name}/stream")
    async def stream(
        name: str,
        request: Request,
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
        authorization: str | None = Header(default=None),
    ) -> StreamingResponse:
        authorize(authorization)
        try:
            cursor = int(last_event_id) if last_event_id is not None else -1
            if cursor < -1:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid Last-Event-ID") from exc
        try:
            active = registry.get(name)
        except ValueError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc
        archived_state: str | None = None
        if active is None:
            records = await asyncio.to_thread(registry.list_runs)
            record = next((item for item in records if item["id"] == name), None)
            if record is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND)
            archived_state = str(record["state"])
        journal_cursor = TelemetryJournalCursor()
        # Validate an archived store before sending response headers. A new
        # active worker may not have produced its first frame yet.
        first_batch = await asyncio.to_thread(events_for, name, cursor, 1000, journal_cursor)

        def final_state() -> str | None:
            active = registry.get(name)
            if active is not None:
                metadata = active.metadata()
                return str(metadata["state"]) if not metadata["active"] else None
            return archived_state

        async def generate():
            nonlocal cursor
            completion_state: str | None = None
            batch = first_batch
            first = True
            yield "retry: 3000\n\n"
            while not await request.is_disconnected():
                if first:
                    first = False
                else:
                    batch = await asyncio.to_thread(events_for, name, cursor, 1000, journal_cursor)
                for event in batch:
                    cursor = event.sequence_no
                    data = json.dumps(
                        event.to_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    yield f"id: {cursor}\nevent: telemetry\ndata: {data}\n\n"
                if len(batch) == 1000:
                    continue
                if completion_state is not None:
                    if batch:
                        continue
                    done_data = json.dumps({"state": completion_state}, separators=(",", ":"))
                    yield f"event: complete\ndata: {done_data}\n\n"
                    break
                state = await asyncio.to_thread(final_state)
                if state is not None:
                    # A worker may finish between reading its last live batch
                    # and checking status. Drain the durable archive first.
                    completion_state = state
                    continue
                yield ": keep-alive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/reports")
    def reports(authorization: str | None = Header(default=None)) -> list[dict[str, object]]:
        authorize(authorization)
        records = []
        if not report_root.is_dir():
            return records
        report_paths = (*report_root.glob("*/mechanism_report.json"),
                        *report_root.glob("*/*/mechanism_report.json"))
        for path in sorted(report_paths, reverse=True):
            if "archive" in path.relative_to(report_root).parts:
                continue
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(report, dict):
                continue
            gate = report.get("gate", {})
            protocol = report.get("protocol", {})
            if not isinstance(gate, dict) or not isinstance(protocol, dict):
                continue
            protocol_version = protocol.get("version")
            protocol_stage = protocol.get("stage", "development")
            decision_path = path.parent / "final_decision.json"
            decision: dict[str, object] = {}
            if decision_path.is_file():
                try:
                    loaded_decision = json.loads(
                        decision_path.read_text(encoding="utf-8")
                    )
                    if isinstance(loaded_decision, dict):
                        decision = loaded_decision
                except (OSError, json.JSONDecodeError):
                    decision = {}
            freeze_verification = report.get("freeze_verification") or {}
            if not isinstance(freeze_verification, dict):
                freeze_verification = {}
            superseded = bool(
                protocol_stage == "development"
                and isinstance(protocol_version, str)
                and "acceptance-v1" in protocol_version
            )
            formal_pass = bool(
                protocol_stage == "formal"
                and gate.get("passed") is True
                and decision.get("stage1_complete") is True
                and freeze_verification.get("verified") is True
            )
            if superseded:
                scientific_status = "superseded"
            elif formal_pass:
                scientific_status = "formal_pass"
            elif protocol_stage == "formal":
                scientific_status = "formal_fail"
            elif gate.get("passed"):
                scientific_status = "development_pass"
            else:
                scientific_status = "failed"
            records.append(
                {
                    "id": path.parent.relative_to(report_root).as_posix(),
                    "passed": gate.get("passed"),
                    "passed_checks": gate.get("passed_checks"),
                    "total_checks": gate.get("total_checks"),
                    "protocol": protocol_version,
                    "protocol_stage": protocol_stage,
                    "scientific_status": scientific_status,
                    "stage1_complete": formal_pass,
                    "freeze_verified": bool(
                        freeze_verification.get("verified")
                    ),
                    "superseded": superseded,
                }
            )
        return records

    @app.get("/api/reports/{name:path}")
    def report(name: str, authorization: str | None = Header(default=None)) -> object:
        authorize(authorization)
        if any(not SAFE_NAME.fullmatch(part) or part == "archive" for part in name.split("/")):
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        path = (report_root / name / "mechanism_report.json").resolve()
        if report_root not in path.parents or not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "malformed report JSON") from exc

    @app.get("/api/runs/{name}/artifacts/{artifact_key}")
    def artifact(
        name: str,
        artifact_key: str,
        authorization: str | None = Header(default=None),
    ) -> FileResponse:
        authorize(authorization)
        filename = ARTIFACTS.get(artifact_key)
        if filename is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        try:
            active = registry.get(name)
            run_dir = registry.path_for(name)
        except ValueError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND) from exc
        if active is not None:
            active.refresh()
            if active.state not in ("completed", "failed"):
                raise HTTPException(status.HTTP_409_CONFLICT, "run is still active")
            join = getattr(active.process, "join", None)
            if callable(join):
                join(timeout=1.0)
        path = run_dir / filename
        if not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        return FileResponse(path, filename=filename)

    if static_root.is_dir():
        assets_root = static_root / "assets"
        if assets_root.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_root), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str) -> FileResponse:
            candidate = (static_root / path).resolve()
            if candidate.is_file() and static_root in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(static_root / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def frontend_missing() -> JSONResponse:
            return JSONResponse(
                {"message": "Frontend is not built. Run npm ci && npm run build in web/."},
                status_code=503,
            )

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--open", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{args.port}"
    print(f"ABM Web: {url}")
    print(f"Session token: {token}")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(
        create_app(runs_root=args.runs_root, auth_token=token),
        host="127.0.0.1",
        port=args.port,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
