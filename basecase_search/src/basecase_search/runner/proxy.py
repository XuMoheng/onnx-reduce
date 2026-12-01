"""Dual-mode SQLite WAL Oracle Proxy for black-box reducer instrumentation.

Supports both:
1. Standard single-shot CLI mode:
   python proxy.py --session-db <db> --oracle-spec <json> [--hard-max-calls N] <candidate.onnx>
2. Persistent JSON-lines worker mode (compatible with ``onnx-reduce --persistent-worker``):
   python proxy.py --session-db <db> --oracle-spec <json> [--hard-max-calls N] --worker
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sqlite3
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from basecase_search.contracts import OracleSpec
    from basecase_search.oracles.pipeline import CompilerEmulatorOracle

_CREATE_CALLS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS calls (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    wall_ns INTEGER NOT NULL,
    oracle_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    total_nodes INTEGER NOT NULL,
    main_nodes INTEGER NOT NULL,
    tensor_elements INTEGER NOT NULL,
    byte_size INTEGER NOT NULL,
    vi_count INTEGER NOT NULL,
    exit_code INTEGER NOT NULL,
    matched_target INTEGER NOT NULL,
    observed_sig TEXT
)
"""

_CALL_COLUMNS = (
    "seq",
    "wall_ns",
    "oracle_ns",
    "sha256",
    "total_nodes",
    "main_nodes",
    "tensor_elements",
    "byte_size",
    "vi_count",
    "exit_code",
    "matched_target",
    "observed_sig",
)


def _ensure_src_on_sys_path() -> None:
    src_dir = str(Path(__file__).resolve().parents[2])
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def _connect_wal(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    return conn


def init_proxy_db(db_path: Path) -> None:
    """Create (if needed) and initialize the SQLite WAL calls database."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect_wal(path)
    try:
        conn.execute(_CREATE_CALLS_TABLE_SQL)
    finally:
        conn.close()


def build_proxy_command(
    python_exe: Path,
    db_path: Path,
    oracle_spec_path: Path,
    worker: bool = True,
    hard_max_calls: int = 400,
) -> str:
    """Build a shell-quoted test command invoking this proxy script directly."""
    proxy_script = Path(__file__).resolve()
    argv = [
        os.path.abspath(python_exe),
        str(proxy_script),
        "--session-db",
        str(Path(db_path).resolve()),
        "--oracle-spec",
        str(Path(oracle_spec_path).resolve()),
        "--hard-max-calls",
        str(int(hard_max_calls)),
    ]
    if worker:
        argv.append("--worker")
    return shlex.join(argv)


def read_proxy_calls(db_path: Path) -> list[dict[str, object]]:
    """Read all recorded proxy calls in strictly ascending ``seq`` order."""
    path = Path(db_path)
    if not path.exists():
        return []
    conn = _connect_wal(path)
    try:
        conn.execute(_CREATE_CALLS_TABLE_SQL)
        cols = ", ".join(_CALL_COLUMNS)
        rows = conn.execute(f"SELECT {cols} FROM calls ORDER BY seq ASC").fetchall()
    finally:
        conn.close()
    result: list[dict[str, object]] = []
    for row in rows:
        result.append(
            {
                "seq": int(row[0]),
                "wall_ns": int(row[1]),
                "oracle_ns": int(row[2]),
                "sha256": str(row[3]),
                "total_nodes": int(row[4]),
                "main_nodes": int(row[5]),
                "tensor_elements": int(row[6]),
                "byte_size": int(row[7]),
                "vi_count": int(row[8]),
                "exit_code": int(row[9]),
                "matched_target": int(row[10]),
                "observed_sig": str(row[11]) if row[11] is not None else None,
            }
        )
    return result


def export_trace_jsonl(db_path: Path, jsonl_path: Path) -> None:
    """Export all recorded SQLite proxy calls to a JSON-lines file."""
    calls = read_proxy_calls(db_path)
    out = Path(jsonl_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for entry in calls:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _extract_observed_signature(
    spec: OracleSpec,
    explicit_sig: str | None,
    stdout: str,
    stderr: str,
) -> str | None:
    if explicit_sig:
        return explicit_sig
    combined = stdout if not stderr else (f"{stdout}\n{stderr}" if stdout else stderr)
    if not combined:
        return None
    match = re.search(spec.signature_regex, combined)
    if match is None:
        return None
    if match.groups():
        for group in match.groups():
            if group is not None:
                return str(group)
    return str(match.group(0))


def _with_write_retry(conn: sqlite3.Connection, action: Any) -> Any:
    last_exc: sqlite3.OperationalError | None = None
    for attempt in range(8):
        try:
            return action()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            last_exc = exc
            time.sleep(0.01 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


class _ProxySession:
    """Stateful session binding one SQLite WAL connection and one in-memory oracle."""

    def __init__(
        self,
        db_path: Path,
        spec: OracleSpec,
        oracle: CompilerEmulatorOracle,
        hard_max_calls: int | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.spec = spec
        self.oracle = oracle
        self.hard_max_calls = hard_max_calls
        init_proxy_db(self.db_path)
        self._conn = _connect_wal(self.db_path)

    def close(self) -> None:
        self._conn.close()

    def _is_budget_exhausted(self) -> bool:
        if self.hard_max_calls is None:
            return False

        def _check() -> bool:
            row = self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()
            count = int(row[0]) if row is not None else 0
            return count >= self.hard_max_calls

        return bool(_with_write_retry(self._conn, _check))

    def _record_call(
        self,
        *,
        wall_ns: int,
        oracle_ns: int,
        sha256: str,
        total_nodes: int,
        main_nodes: int,
        tensor_elements: int,
        byte_size: int,
        vi_count: int,
        exit_code: int,
        matched_target: int,
        observed_sig: str | None,
    ) -> int | None:
        """Atomically insert call record; return ``seq`` or ``None`` if hard limit reached."""

        def _insert() -> int | None:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self.hard_max_calls is not None:
                    row = self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()
                    count = int(row[0]) if row is not None else 0
                    if count >= self.hard_max_calls:
                        self._conn.execute("ROLLBACK")
                        return None
                cursor = self._conn.execute(
                    """
                    INSERT INTO calls (
                        wall_ns, oracle_ns, sha256, total_nodes, main_nodes,
                        tensor_elements, byte_size, vi_count, exit_code,
                        matched_target, observed_sig
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        wall_ns,
                        oracle_ns,
                        sha256,
                        total_nodes,
                        main_nodes,
                        tensor_elements,
                        byte_size,
                        vi_count,
                        exit_code,
                        matched_target,
                        observed_sig,
                    ),
                )
                seq = int(cursor.lastrowid)
                self._conn.execute("COMMIT")
                return seq
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

        return _with_write_retry(self._conn, _insert)

    def evaluate_candidate(self, model_path: Path) -> tuple[int, str, str]:
        """Evaluate one candidate ONNX model and record metrics atomically."""
        if self._is_budget_exhausted():
            return 125, "", "basecase_search proxy: hard_max_calls exceeded\n"

        import onnx

        from basecase_search.utils.onnx_tools import (
            count_nodes,
            count_tensor_elements,
            count_value_info,
        )

        path = Path(model_path)
        sha256 = ""
        byte_size = 0
        total_nodes = 0
        main_nodes = 0
        tensor_elements = 0
        vi_count = 0
        proto: onnx.ModelProto | None = None

        try:
            raw = path.read_bytes()
            sha256 = hashlib.sha256(raw).hexdigest()
            byte_size = len(raw)
            proto = onnx.load_from_string(raw)
            total_nodes, main_nodes = count_nodes(proto)
            tensor_elements = count_tensor_elements(proto)
            vi_count = count_value_info(proto)
        except Exception:
            proto = None

        t0 = time.perf_counter_ns()
        if proto is not None:
            oracle_res = self.oracle.evaluate_proto(proto)
        else:
            oracle_res = self.oracle.evaluate_path(path)
        oracle_ns = time.perf_counter_ns() - t0
        wall_ns = time.time_ns()

        exit_code = int(oracle_res.exit_code)
        stdout = str(oracle_res.stdout)
        stderr = str(oracle_res.stderr)
        observed_sig = _extract_observed_signature(
            self.spec,
            oracle_res.signature,
            stdout,
            stderr,
        )
        matched_target = int(
            exit_code not in (0, 125)
            and bool(self.spec.target_signature)
            and observed_sig == self.spec.target_signature
        )

        seq = self._record_call(
            wall_ns=wall_ns,
            oracle_ns=oracle_ns,
            sha256=sha256,
            total_nodes=total_nodes,
            main_nodes=main_nodes,
            tensor_elements=tensor_elements,
            byte_size=byte_size,
            vi_count=vi_count,
            exit_code=exit_code,
            matched_target=matched_target,
            observed_sig=observed_sig,
        )
        if seq is None or (self.hard_max_calls is not None and seq > self.hard_max_calls):
            return 125, "", "basecase_search proxy: hard_max_calls exceeded\n"
        return exit_code, stdout, stderr


def _run_worker_loop(session: _ProxySession) -> int:
    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
            if not isinstance(req, dict) or not isinstance(req.get("model"), str):
                raise ValueError("request must be JSON object with string 'model' field")
            code, out, err = session.evaluate_candidate(Path(req["model"]))
        except Exception as exc:
            code, out, err = 125, "", f"basecase_search proxy error: {exc}\n"
        payload = {"returncode": int(code), "stdout": out, "stderr": err}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basecase-search-proxy",
        description="Dual-mode SQLite WAL oracle proxy for black-box ONNX reducer evaluation.",
    )
    parser.add_argument(
        "--session-db",
        required=True,
        type=Path,
        help="path to SQLite WAL session database",
    )
    parser.add_argument(
        "--oracle-spec",
        required=True,
        type=Path,
        help="path to serialized OracleSpec JSON",
    )
    parser.add_argument(
        "--hard-max-calls",
        type=int,
        default=None,
        help="optional hard call cap; calls exceeding this limit return exit code 125",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="run in persistent JSON-lines worker mode reading {'model': path} from stdin",
    )
    parser.add_argument(
        "candidate",
        nargs="?",
        type=Path,
        help="candidate ONNX model path (required in single-shot CLI mode)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_src_on_sys_path()
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.worker and args.candidate is None:
        parser.error("candidate model path is required unless --worker is specified")

    from basecase_search.oracles.pipeline import CompilerEmulatorOracle
    from basecase_search.oracles.spec import load_oracle_spec

    spec = load_oracle_spec(args.oracle_spec)
    oracle = CompilerEmulatorOracle(spec)
    session = _ProxySession(
        db_path=args.session_db,
        spec=spec,
        oracle=oracle,
        hard_max_calls=args.hard_max_calls,
    )
    try:
        if args.worker:
            return _run_worker_loop(session)
        assert args.candidate is not None
        code, out, err = session.evaluate_candidate(args.candidate)
        if out:
            sys.stdout.write(out)
            sys.stdout.flush()
        if err:
            sys.stderr.write(err)
            sys.stderr.flush()
        return code
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
