"""Reusable Modal CPU runner for Rust builds, tests, and canonical benchmarks (Issue #153).

Offloads Rust release compilation and heavy benchmark/test execution to Modal
Linux CPU containers so disk-constrained local machines do not accumulate
Cargo ``target/`` or wheel artifacts.

Usage examples:
    python -m modal run tools/modal_bench.py --mode canonical --output benchmarks/canonical/issue153
    python -m modal run tools/modal_bench.py --mode pytest --extra "tests/test_canonical_benchmark.py -v"
    python -m modal run tools/modal_bench.py --mode cargo-test
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import modal
except ImportError:  # pragma: no cover - local offline test environments without modal SDK
    modal = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/opt/uniqtoken"
REMOTE_VENV = "/opt/venv"

IGNORE_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "target",
        "artifacts",
        "build",
        "dist",
        "publish-dist",
        "saved_model",
        "perf-gate",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".hypothesis",
        "__pycache__",
        ".workbuddy-ai",
        ".zcode",
    }
)
IGNORE_SUFFIXES = frozenset({".pyd", ".so", ".dylib", ".dll", ".whl", ".pyc", ".pyo", ".log"})


def _build_modal_ignore_patterns() -> Tuple[str, ...]:
    """Derive Modal ``FilePatternMatcher`` patterns from the canonical ignore rules."""
    patterns: List[str] = []
    for name in sorted(IGNORE_DIR_NAMES):
        patterns.extend((name, f"{name}/**", f"**/{name}", f"**/{name}/**"))
    patterns.extend(("*.egg-info", "*.egg-info/**", "**/*.egg-info", "**/*.egg-info/**"))
    for suffix in sorted(IGNORE_SUFFIXES):
        patterns.extend((f"*{suffix}", f"**/*{suffix}"))
    patterns.extend(("docs/playground/pkg", "docs/playground/pkg/**"))
    return tuple(patterns)


MODAL_IGNORE_PATTERNS: Tuple[str, ...] = _build_modal_ignore_patterns()
CANONICAL_RECEIPT_FILES = ("results.json", "REPORT.md", "manifest.json")


def should_ignore_path(rel_path: Path) -> bool:
    """Return True when ``rel_path`` should be excluded from Modal container staging."""
    parts = rel_path.parts
    if any(part in IGNORE_DIR_NAMES or part.endswith(".egg-info") for part in parts):
        return True
    if rel_path.suffix.lower() in IGNORE_SUFFIXES:
        return True
    if len(parts) >= 3 and parts[:3] == ("docs", "playground", "pkg"):
        return True
    return False


def _collect_canonical_receipts(out_path: Path) -> Dict[str, bytes]:
    """Read required canonical benchmark receipt files or fail loudly if any are missing."""
    files: Dict[str, bytes] = {}
    missing: List[str] = []
    for name in CANONICAL_RECEIPT_FILES:
        target = out_path / name
        if target.is_file():
            files[name] = target.read_bytes()
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(f"Canonical run succeeded but missing expected receipt(s): {', '.join(missing)}")
    return files


def build_remote_command(
    mode: str,
    remote_output: str = "/tmp/canonical_out",
    extra_args: Sequence[str] = (),
) -> List[str]:
    """Build the container command argv for ``mode``."""
    extras = list(extra_args)
    if mode == "canonical":
        for arg in extras:
            if arg in {"--output", "-o"} or arg.startswith(("--output=", "-o=")):
                raise ValueError("Cannot override --output via extra_args in canonical mode")
        return ["python", "-m", "benchmarks.canonical_benchmark", "--output", remote_output, *extras]
    if mode == "pytest":
        return ["python", "-m", "pytest", *extras]
    if mode == "cargo-test":
        return ["cargo", "test", "--manifest-path", "crates/uniqtoken_core/Cargo.toml", "--all-targets", *extras]
    raise ValueError(f"Unsupported Modal runner mode: {mode!r}")


def materialize_receipts(output_dir: Path, files: Mapping[str, bytes]) -> List[Path]:
    """Write returned receipt payloads atomically into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for rel_name, content in files.items():
        safe_name = Path(rel_name).name
        if safe_name != rel_name:
            raise ValueError(f"Unsafe receipt filename: {rel_name!r}")
        dest = output_dir / safe_name
        tmp = output_dir / f".{safe_name}.tmp"
        tmp.write_bytes(content)
        tmp.replace(dest)
        written.append(dest)
    return written


def _local_git_state() -> Tuple[str, bool]:
    commit = "unknown"
    dirty = False
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        commit = res.stdout.strip() or "unknown"
    except Exception:
        pass
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = bool(res.stdout.strip())
    except Exception:
        pass
    return commit, dirty


def build_image() -> Any:
    """Define the cached Modal Linux CPU image with Rust, maturin, and benchmark deps."""
    if modal is None:
        raise RuntimeError("modal package is required to build the remote image")
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "curl", "build-essential", "pkg-config")
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
            f"python -m venv {REMOTE_VENV}",
        )
        .env(
            {
                "VIRTUAL_ENV": REMOTE_VENV,
                "PATH": f"{REMOTE_VENV}/bin:/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
                "PYTHONUNBUFFERED": "1",
                "PYTHONHASHSEED": "0",
                "RAYON_NUM_THREADS": "1",
            }
        )
        .run_commands(
            "pip install --no-cache-dir --upgrade pip 'maturin>=1.15,<2.0' "
            "'regex>=2023.0.0' 'numpy>=1.23' 'psutil>=5.9' 'sentencepiece>=0.1.99' "
            "'tokenizers>=0.22.0' 'tiktoken>=0.7.0' 'pytest>=7.0.0' 'hypothesis>=6.0.0' "
            "'tqdm>=4.65.0' 'jinja2>=3.1'",
        )
        .add_local_dir(ROOT, remote_path=REMOTE_ROOT, copy=True, ignore=list(MODAL_IGNORE_PATTERNS))
        .run_commands(
            f"cd {REMOTE_ROOT} && maturin build --release --locked -o /tmp/wheels "
            "&& pip install --no-deps --force-reinstall /tmp/wheels/*.whl "
            '&& python -c "import pathlib, shutil, sysconfig; '
            "src = pathlib.Path(sysconfig.get_path('platlib')) / 'uniqtoken_core'; "
            f"dst = pathlib.Path('{REMOTE_ROOT}/uniqtoken_core'); "
            "[shutil.copy2(f, dst / f.name) for f in src.glob('*.so')]\" "
            f'&& cd {REMOTE_ROOT} && python -c "import uniqtoken_core; '
            "assert hasattr(uniqtoken_core, 'rust_encode_text_native_batch')\"",
        )
    )


if modal is not None:
    app = modal.App("uniqtoken-cpu-bench")
    _IMAGE = build_image()

    @app.function(image=_IMAGE, cpu=2, memory=4096, timeout=900, max_containers=1, retries=0)
    def run_remote_task(
        mode: str,
        extra_args: Optional[List[str]] = None,
        git_commit: str = "unknown",
        git_dirty: bool = False,
    ) -> Dict[str, Any]:
        """Execute ``mode`` inside the compiled Modal container and return output + receipts."""
        remote_out = "/tmp/canonical_out"
        cmd = build_remote_command(mode, remote_output=remote_out, extra_args=extra_args or [])
        if cmd and cmd[0] == "python":
            cmd[0] = f"{REMOTE_VENV}/bin/python"
        env = dict(os.environ)
        env["VIRTUAL_ENV"] = REMOTE_VENV
        env["PATH"] = f"{REMOTE_VENV}/bin:/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
        env["PYTHONPATH"] = REMOTE_ROOT
        env["UNIQTOKEN_GIT_COMMIT"] = git_commit
        env["UNIQTOKEN_GIT_DIRTY"] = "1" if git_dirty else "0"
        env["RAYON_NUM_THREADS"] = "1"
        env["PYTHONHASHSEED"] = "0"

        proc = subprocess.run(cmd, cwd=REMOTE_ROOT, env=env, capture_output=True, text=True)
        files: Dict[str, bytes] = {}
        if mode == "canonical" and proc.returncode == 0:
            files = _collect_canonical_receipts(Path(remote_out))

        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "files": files,
        }

    @app.local_entrypoint()
    def main(
        mode: str = "canonical",
        output: str = "benchmarks/canonical/issue153",
        extra: str = "",
    ) -> None:
        """Launch a remote Modal CPU build/test/benchmark job and save compact receipts locally."""
        git_commit, git_dirty = _local_git_state()
        extra_args = shlex.split(extra) if extra else []
        result = run_remote_task.remote(
            mode=mode,
            extra_args=extra_args,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )
        if result["stdout"]:
            print(result["stdout"], end="" if result["stdout"].endswith("\n") else "\n")
        if result["stderr"]:
            print(result["stderr"], end="" if result["stderr"].endswith("\n") else "\n")
        if result["returncode"] != 0:
            raise SystemExit(result["returncode"])
        if mode == "canonical":
            written = materialize_receipts(Path(output), result["files"])
            print(f"Materialized {len(written)} canonical receipt(s) into {output}")
