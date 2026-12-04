"""Persistent, serial optical worker over stdin/stdout (including SSH)."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4


class Worker:
    def __init__(self, workspace: Path, backend_factory):
        self.workspace = workspace.resolve()
        self.backend_factory = backend_factory
        self.backend = None
        self.session = None

    def dispatch(self, operation, parameters):
        p = dict(parameters)
        if operation == "probe":
            if self.backend is None:
                self.backend = self.backend_factory()
            return self.backend.info()
        if operation == "open":
            if self.session is not None:
                raise ValueError("Close the current session before opening another; use another worker for concurrency")
            if self.backend is None:
                self.backend = self.backend_factory()
            session = uuid4().hex
            directory = self.workspace / session
            directory.mkdir(parents=True, exist_ok=False)
            try:
                result = self.backend.open(Path(p["lens_path"]), directory)
            except Exception:
                self.close()
                raise
            self.session = session
            return {**result, "session": session}
        if self.session is None or p.pop("session", None) != self.session:
            raise ValueError("Unknown or closed lens session")
        if operation == "describe":
            return self.backend.describe()
        if operation == "reset":
            return self.backend.reset()
        if operation == "evaluate":
            return self.backend.evaluate(**p)
        if operation == "evaluate_batch":
            # Batching saves transport round trips; this mutable system is
            # evaluated serially. Parallel evaluation requires distinct workers.
            return [self.backend.evaluate(x=x) for x in p["points"]]
        if operation == "run_reference_local_optimization":
            return self.backend.run_reference(**p)
        if operation == "save":
            return self.backend.save(p["name"])
        if operation == "close":
            self.close()
            return {"closed": True}
        raise ValueError(f"Unknown operation: {operation}")

    def close(self):
        if self.backend is not None:
            try:
                self.backend.close()
            finally:
                self.backend = None
                self.session = None


def serve(worker: Worker, input_stream, output_stream):
    try:
        for line in input_stream:
            started = perf_counter()
            request = {}
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    request = {}
                    raise ValueError("Request must be an object")
                # Python/API diagnostics must not corrupt the protocol stream.
                with redirect_stdout(sys.stderr):
                    result = worker.dispatch(request["operation"], request.get("parameters", {}))
                response = {"id": request.get("id"), "result": result}
                json.dumps(response, allow_nan=False)
            except Exception as error:
                response = {"id": request.get("id"), "error": {
                    "operation": request.get("operation"),
                    "code": type(error).__name__, "message": str(error),
                }}
            response["worker_seconds"] = perf_counter() - started
            output_stream.write(json.dumps(response, ensure_ascii=True, allow_nan=False) + "\n")
            output_stream.flush()
    finally:
        with redirect_stdout(sys.stderr):
            worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path)
    parser.add_argument("--net-helper", type=Path)
    args = parser.parse_args()
    from .zosapi import ZOSAPIBackend
    factory = lambda: ZOSAPIBackend(args.install_dir, args.net_helper)
    serve(Worker(args.workspace, factory), sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
