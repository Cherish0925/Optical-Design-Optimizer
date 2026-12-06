from __future__ import annotations

import json
import subprocess
import threading
from time import perf_counter
from typing import Sequence

import numpy as np

from ..problem import Array, Bounds, EvaluationFailure, EvaluationWork


class WorkerError(RuntimeError):
    def __init__(self, error: dict):
        self.error = error
        super().__init__(f"{error.get('operation')}: {error.get('code')}: {error.get('message')}")


class WorkerClient:
    """One persistent JSON-lines process, local or reached through SSH.

    Calls are serialized because one optical system is mutable. Independent
    clients own independent worker processes. Stderr remains a separate stream.
    Disconnected requests are never automatically retried.
    """

    def __init__(self, command: Sequence[str]):
        if isinstance(command, str) or not command:
            raise ValueError("command must be a nonempty argument list")
        self.process = subprocess.Popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self._lock = threading.Lock()
        self._sequence = 0
        self.wall_seconds = 0.0
        self.worker_seconds = 0.0

    def request(self, operation: str, **parameters):
        with self._lock:
            self._sequence += 1
            request = {"id": self._sequence, "operation": operation, "parameters": parameters}
            payload = json.dumps(request, ensure_ascii=True, allow_nan=False)
            started = perf_counter()
            assert self.process.stdin is not None and self.process.stdout is not None
            self.process.stdin.write(payload + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            self.wall_seconds += perf_counter() - started
            if not line:
                raise ConnectionError("Worker disconnected; the last operation may have completed. Do not replay it blindly.")
            response = json.loads(line)
            if response.get("id") != request["id"]:
                raise ConnectionError("Worker response identity mismatch")
            self.worker_seconds += response.get("worker_seconds", 0.0)
            if "error" in response:
                raise WorkerError(response["error"])
            return response["result"]

    def close(self):
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            # No unrelated OpticStudio or SSH processes are terminated here.
            self.process.terminate()
            self.process.wait(timeout=15)
        finally:
            if self.process.stdout is not None:
                self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ZemaxResidualEvaluator:
    """Adapt worker residuals to the existing finite-difference/DLS contract."""

    def __init__(self, client: WorkerClient, session: str, *, value_source="api", description=None):
        self.client, self.session = client, session
        self.evaluation_options = {} if value_source == "api" else {"value_source": value_source}
        self.description = (client.request("describe", session=session)
                            if description is None else description)
        variables = self.description["variables"]
        self.n_variables = len(variables)
        self.bounds = Bounds(
            np.array([v["lower"] if v["lower"] is not None else -np.inf for v in variables]),
            np.array([v["upper"] if v["upper"] is not None else np.inf for v in variables]),
        )
        self.bounds.validate(self.n_variables)
        self.work = EvaluationWork()
        self.last_evaluation = None

    def residual(self, x: Array) -> Array:
        try:
            result = self.client.request("evaluate", session=self.session, x=np.asarray(x).tolist(),
                                         **self.evaluation_options)
        except WorkerError as error:
            if error.error.get("code") == "EvaluationFailure":
                raise EvaluationFailure(error.error["message"]) from error
            raise
        self.last_evaluation = result
        w, t = result["work"], result["timing"]
        self.work = EvaluationWork(
            residual_evaluations=self.work.residual_evaluations + w["residual_evaluations"],
            residual_seconds=self.work.residual_seconds + t["residual_seconds"],
        )
        residual = np.asarray(result["residual"], dtype=float)
        if residual.ndim != 1 or not np.all(np.isfinite(residual)):
            raise ValueError("Worker returned an invalid residual vector")
        return residual
