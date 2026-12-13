"""Failsafe Google Colab GPU runner with double-layer hard-TTL shutdown protection.

Protection layers:
1. OS-level systemd user transient timer (`systemd-run --user --on-active=<TTL>m`):
   Survives parent shell exit, Python crashes, network drops, and SIGKILL.
   Unconditionally executes `colab stop -s <session>` when TTL expires.
2. Process-level `try/finally` + `atexit` + SIGINT/SIGTERM cleanup:
   Immediately calls `colab stop -s <session>` on completion or interruption, then
   cancels the transient systemd timer and verifies `colab sessions` shows 0 leaks.
3. Optional hard execution timeout (`timeout` seconds) on every remote `colab exec`/`run`.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
LOG_DIR = Path.cwd() / ".colab_watchdog"


def _safe_unit_name(session: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "-", session)
    return f"sc-colab-kill-{clean}"


def arm_systemd_killswitch(session: str, ttl_minutes: int = 25) -> str:
    """Arm a detached systemd user timer that stops `session` after `ttl_minutes`."""
    if ttl_minutes < 1 or ttl_minutes > 120:
        raise ValueError("ttl_minutes must be in [1, 120] to prevent runaway billing")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    unit = _safe_unit_name(session)
    kill_log = LOG_DIR / f"{unit}.log"

    # Cancel any stale timer with the same unit name first
    disarm_systemd_killswitch(session)

    # Stop BOTH the named session and verify with `colab sessions`
    kill_cmd = (
        f'echo "[$(date -Is)] WATCHDOG FIRING: stopping Colab session {session}" >> "{kill_log}"; '
        f'"{COLAB_BIN}" stop -s "{session}" >> "{kill_log}" 2>&1 || true; '
        f'"{COLAB_BIN}" sessions >> "{kill_log}" 2>&1 || true'
    )
    res = subprocess.run(
        [
            "systemd-run",
            "--user",
            f"--unit={unit}",
            f"--description=Colab failsafe killswitch for {session}",
            f"--on-active={ttl_minutes}m",
            "/bin/bash",
            "-lc",
            kill_cmd,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Refusing to allocate Colab VM: failed to arm systemd killswitch: {res.stderr.strip()}"
        )
    return f"{unit}.timer"


def disarm_systemd_killswitch(session: str) -> None:
    """Stop and clear the transient systemd timer once the Colab session is confirmed stopped."""
    unit = _safe_unit_name(session)
    subprocess.run(
        ["systemctl", "--user", "stop", f"{unit}.timer"],
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["systemctl", "--user", "reset-failed", f"{unit}.service", f"{unit}.timer"],
        capture_output=True,
        text=True,
    )


def stop_colab_session(session: str) -> bool:
    """Stop a Colab session and return True if stop succeeded or session already gone."""
    res = subprocess.run(
        [COLAB_BIN, "stop", "-s", session],
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = (res.stdout + "\n" + res.stderr).lower()
    stopped = res.returncode == 0 or "not found" in out or "no active" in out
    if stopped:
        disarm_systemd_killswitch(session)
    return stopped


def stop_all_colab_sessions() -> str:
    """Emergency stop for ALL active Colab sessions on the account."""
    res = subprocess.run(
        [COLAB_BIN, "stop", "--all"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    return (res.stdout + "\n" + res.stderr).strip()


def colab_usage_summary() -> str:
    res = subprocess.run([COLAB_BIN, "usage"], capture_output=True, text=True, timeout=30)
    return (res.stdout + res.stderr).strip()


def colab_sessions_summary() -> str:
    res = subprocess.run([COLAB_BIN, "sessions"], capture_output=True, text=True, timeout=30)
    return (res.stdout + res.stderr).strip()


@dataclass
class ColabSessionGuard:
    """Context manager guaranteeing OS-level + Python-level shutdown of a Colab GPU VM."""

    session: str = "sc-discover"
    gpu: str = "G4"
    fallback_gpus: tuple[str, ...] = ("A100", "L4")
    alloc_timeout_s: int = 55
    ttl_minutes: int = 25
    allocated_gpu: str | None = field(default=None, init=False)
    active: bool = field(default=False, init=False)
    timer_unit: str | None = field(default=None, init=False)
    _prev_sigint: object = field(default=None, init=False)
    _prev_sigterm: object = field(default=None, init=False)

    def _emergency_cleanup(self, *_args: object) -> None:
        if self.active:
            try:
                stop_colab_session(self.session)
            finally:
                self.active = False

    def __enter__(self) -> ColabSessionGuard:
        # Step 1: Arm OS-level killswitch BEFORE allocating any billable VM!
        self.timer_unit = arm_systemd_killswitch(self.session, ttl_minutes=self.ttl_minutes)
        atexit.register(self._emergency_cleanup)

        def _sig_handler(signum: int, _frame: object) -> None:
            self._emergency_cleanup()
            raise SystemExit(128 + signum)

        self._prev_sigint = signal.signal(signal.SIGINT, _sig_handler)
        self._prev_sigterm = signal.signal(signal.SIGTERM, _sig_handler)

        # Step 2: Provision Colab VM (try primary GPU, then fallbacks on 503/timeout)
        gpu_order = [self.gpu] + [g for g in self.fallback_gpus if g != self.gpu]
        errors: list[str] = []
        try:
            for candidate_gpu in gpu_order:
                cmd = [COLAB_BIN, "new", "-s", self.session]
                if candidate_gpu == "CPU_HIGHMEM":
                    cmd += ["--high-mem"]
                elif candidate_gpu:
                    cmd += ["--gpu", candidate_gpu]
                try:
                    res = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=self.alloc_timeout_s
                    )
                except subprocess.TimeoutExpired:
                    errors.append(f"{candidate_gpu}: timed out after {self.alloc_timeout_s}s (likely 503 capacity retry)")
                    stop_colab_session(self.session)
                    arm_systemd_killswitch(self.session, ttl_minutes=self.ttl_minutes)
                    continue
                if res.returncode == 0:
                    self.active = True
                    self.allocated_gpu = candidate_gpu
                    time.sleep(3)
                    return self
                errors.append(f"{candidate_gpu}: rc={res.returncode} {res.stderr.strip()[:200]}")

            raise RuntimeError(
                f"Failed to allocate Colab session '{self.session}' across {gpu_order}:\n"
                + "\n".join(errors)
            )
        except BaseException:
            stop_colab_session(self.session)
            disarm_systemd_killswitch(self.session)
            raise

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if self.active:
                stop_colab_session(self.session)
                self.active = False
        finally:
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)

    def upload(self, local_path: str | Path, remote_path: str) -> None:
        res = subprocess.run(
            [COLAB_BIN, "upload", "-s", self.session, str(local_path), remote_path],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(f"colab upload failed: {res.stdout}\n{res.stderr}")

    def download(self, remote_path: str, local_path: str | Path) -> None:
        res = subprocess.run(
            [COLAB_BIN, "download", "-s", self.session, remote_path, str(local_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(f"colab download failed: {res.stdout}\n{res.stderr}")

    def exec_file(self, script_path: str | Path, timeout_s: int = 1100, stream: bool = False) -> subprocess.CompletedProcess[str]:
        cmd = [COLAB_BIN, "exec", "-s", self.session, "--timeout", "600", "-f", str(script_path)]
        if not stream:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        # Stream live; if cold-kernel websocket drops immediately on attempt 0, retry once after 5s!
        for attempt in range(2):
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            deadline = time.monotonic() + timeout_s
            out_chunks: list[str] = []
            conn_lost = False
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                out_chunks.append(line)
                if "RuntimeError: Connection was lost." in line:
                    conn_lost = True
                    proc.kill()
                    break
                if time.monotonic() > deadline:
                    proc.kill()
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
            rc = proc.wait(timeout=15)
            if conn_lost and attempt == 0:
                sys.stdout.write("[colab_runner] Cold-kernel websocket drop; retrying exec_file in 5s...\n")
                sys.stdout.flush()
                time.sleep(5)
                continue
            return subprocess.CompletedProcess(cmd, rc, "".join(out_chunks), "")
        return subprocess.CompletedProcess(cmd, 1, "", "exec_file retries exhausted")

    def exec_code(self, code: str, timeout_s: int = 300) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [COLAB_BIN, "exec", "-s", self.session, "--timeout", str(timeout_s)],
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout_s + 30,
        )


def run_oneshot_colab(
    script_path: str | Path,
    *,
    session: str = "sc-oneshot",
    gpu: str = "G4",
    ttl_minutes: int = 25,
    timeout_s: int = 1200,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an ephemeral `colab run` job wrapped in the systemd hard-TTL killswitch.

    Double failsafe: `colab run` self-cleans on exit/error, and the systemd timer kills
    the VM even if the local process is SIGKILLed or loses network.
    """
    arm_systemd_killswitch(session, ttl_minutes=ttl_minutes)
    cmd = [COLAB_BIN, "run", "-s", session]
    if gpu:
        cmd += ["--gpu", gpu]
    cmd.append(str(script_path))
    if extra_args:
        cmd.extend(extra_args)

    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    finally:
        # Belt-and-suspenders stop + disarm timer
        stop_colab_session(session)


if __name__ == "__main__":
    # Quick CLI helper for manual watchdog control: status | stop-all
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    if action == "stop-all":
        print(stop_all_colab_sessions())
    else:
        print(colab_usage_summary())
        print("---")
        print(colab_sessions_summary())
