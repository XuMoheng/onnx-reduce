"""Black-box CLI wrapper for invoking ``onnx-reduce`` as a ReducerSUT."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ONNX_REDUCE_PRESETS: dict[str, tuple[str, ...]] = {
    "onnx-reduce-default": ("--cleanup-rejected-candidates",),
    "onnx-reduce-staged": (
        "--scheduler",
        "staged",
        "--goal",
        "complete",
        "--cleanup-rejected-candidates",
    ),
    "onnx-reduce-staged-fast": (
        "--scheduler",
        "staged",
        "--goal",
        "fast",
        "--cleanup-rejected-candidates",
    ),
    "onnx-reduce-cursor": (
        "--scheduler",
        "staged",
        "--goal",
        "complete",
        "--search-policy",
        "cursor",
        "--cleanup-rejected-candidates",
    ),
}


def _default_python_exe() -> Path:
    dev_root = Path(__file__).resolve().parents[4]
    venv_python = dev_root / ".venv" / "bin" / "python"
    if venv_python.exists():
        return venv_python
    return Path(sys.executable)


def _build_pythonpath_env() -> dict[str, str]:
    env = dict(os.environ)
    bcs_src = str(Path(__file__).resolve().parents[2])
    dev_src = str(Path(__file__).resolve().parents[4] / "src")
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in [dev_src, bcs_src, *existing.split(os.pathsep)] if p]
    deduped: list[str] = []
    for part in parts:
        if part not in deduped:
            deduped.append(part)
    env["PYTHONPATH"] = os.pathsep.join(deduped)
    return env


class OnnxReduceSUT:
    """Black-box ``ReducerSUT`` adapter around ``python -m onnx_reduce.cli``."""

    def __init__(
        self,
        preset: str = "onnx-reduce-default",
        python_exe: Path | None = None,
        check_workers: int = 1,
    ) -> None:
        if preset not in ONNX_REDUCE_PRESETS:
            supported = ", ".join(sorted(ONNX_REDUCE_PRESETS))
            raise ValueError(f"Unknown onnx-reduce preset {preset!r}; expected one of: {supported}")
        if check_workers < 1:
            raise ValueError("check_workers must be >= 1")
        self.preset = preset
        self.name = preset
        self.python_exe = (
            Path(os.path.abspath(python_exe))
            if python_exe is not None
            else Path(os.path.abspath(_default_python_exe()))
        )
        self.check_workers = int(check_workers)

    def build_command(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> list[str]:
        """Construct the exact CLI argv list for ``onnx_reduce.cli``."""
        argv = [
            str(self.python_exe),
            "-m",
            "onnx_reduce.cli",
            str(Path(input_model).resolve()),
            "--test",
            test_command,
            "-o",
            str(Path(output_model).resolve()),
            "--work-dir",
            str(Path(work_dir).resolve()),
            "--report",
            str((Path(work_dir) / "onnx_reduce_report.json").resolve()),
            *ONNX_REDUCE_PRESETS[self.preset],
        ]
        if max_calls > 0:
            argv.extend(["--max-candidate-check-calls", str(int(max_calls))])
        if time_budget_seconds > 0:
            argv.extend(["--time-budget-seconds", str(float(time_budget_seconds))])
        if self.check_workers > 1:
            argv.extend(["--check-workers", str(self.check_workers)])
        if persistent_worker:
            argv.append("--persistent-worker")
        if signature_regex:
            argv.extend(["--signature-regex", signature_regex])
        return argv

    def reduce(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> int:
        """Invoke ``onnx-reduce`` as an isolated subprocess and return its exit code."""
        work_dir_path = Path(work_dir)
        work_dir_path.mkdir(parents=True, exist_ok=True)
        Path(output_model).parent.mkdir(parents=True, exist_ok=True)

        argv = self.build_command(
            input_model=input_model,
            test_command=test_command,
            signature_regex=signature_regex,
            output_model=output_model,
            work_dir=work_dir_path,
            persistent_worker=persistent_worker,
            max_calls=max_calls,
            time_budget_seconds=time_budget_seconds,
        )
        hard_timeout = (
            max(float(time_budget_seconds) + 30.0, 60.0) if time_budget_seconds > 0 else None
        )
        try:
            completed = subprocess.run(
                argv,
                env=_build_pythonpath_env(),
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                check=False,
            )
            (work_dir_path / "sut_stdout.log").write_text(completed.stdout, encoding="utf-8")
            (work_dir_path / "sut_stderr.log").write_text(completed.stderr, encoding="utf-8")
            return int(completed.returncode)
        except subprocess.TimeoutExpired as exc:
            stdout_text = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr_text = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            (work_dir_path / "sut_stdout.log").write_text(stdout_text, encoding="utf-8")
            (work_dir_path / "sut_stderr.log").write_text(
                stderr_text + "\n[OnnxReduceSUT] hard subprocess timeout\n",
                encoding="utf-8",
            )
            return 124
