"""Zemax transport and adapter. Importing this package does not load ZOS-API."""

from .client import WorkerClient, WorkerError, ZemaxResidualEvaluator

__all__ = ["WorkerClient", "WorkerError", "ZemaxResidualEvaluator"]
