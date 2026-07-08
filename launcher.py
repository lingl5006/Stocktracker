import asyncio
import sys
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("QuantSupervisor")

# ── Pipeline definition ───────────────────────────────────────────────────────
# Order matters for logging clarity, but all services start concurrently.
# Scripts are resolved relative to this launcher's directory.
MICROSERVICES = [
    {"name": "Ingestor",        "script": "ingestor_v2.py",       "color": "\033[96m"},  # Cyan
    {"name": "Aggregator",      "script": "aggregator_v2.py",     "color": "\033[94m"},  # Blue
    {"name": "Features",        "script": "feature_worker.py",    "color": "\033[92m"},  # Green
    {"name": "MLEngine",        "script": "ml_engine.py",         "color": "\033[93m"},  # Yellow
    {"name": "RiskMgr",         "script": "risk_manager.py",      "color": "\033[91m"},  # Red
    {"name": "AccuracyTracker", "script": "accuracy_tracker.py",  "color": "\033[95m"},  # Magenta
]
RESET         = "\033[0m"
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))

# Restart policy
MAX_RESTARTS        = 5      # give up after this many consecutive crashes
RESTART_BASE_DELAY  = 2.0    # seconds — doubles each attempt (exponential backoff)
RESTART_MAX_DELAY   = 60.0   # cap backoff at 60s

# Shutdown policy
GRACEFUL_TIMEOUT    = 5.0    # seconds to wait for clean exit before SIGKILL


class PipelineSupervisor:
    def __init__(self):
        # { name -> (process, [log_tasks]) }
        self._services: dict[str, tuple] = {}

        # FIX 4: use an Event instead of a bool flag so async waiters
        # (stream_logs) unblock immediately when shutdown is triggered
        self._stop_event = asyncio.Event()

    # ── Log streaming ─────────────────────────────────────────────────────────

    async def _stream_logs(self, stream, prefix: str, color: str):
        """
        Reads subprocess stdout/stderr line by line and prefixes each line
        so all five services are distinguishable in a single terminal.

        FIX 4: waits on either a new line OR the stop event so the task
        exits cleanly on shutdown instead of blocking forever on readline().
        """
        while not self._stop_event.is_set():
            try:
                read_task  = asyncio.create_task(stream.readline())
                stop_task  = asyncio.create_task(self._stop_event.wait())

                done, pending = await asyncio.wait(
                    [read_task, stop_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()

                if stop_task in done:
                    break   # shutdown signalled — exit cleanly

                line = read_task.result()
                if not line:
                    break   # stream EOF (process exited)

                decoded = line.decode("utf-8", errors="replace").strip()
                if decoded:
                    print(f"{color}[{prefix}]{RESET} {decoded}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Log stream error ({prefix}): {e}")
                break

    # ── Process lifecycle ─────────────────────────────────────────────────────

    async def _start_process(self, service: dict) -> asyncio.subprocess.Process | None:
        """Spawns the subprocess and attaches log streamers. Returns the process."""
        script_path = os.path.join(BASE_DIR, service["script"])

        if not os.path.exists(script_path):
            logger.error(f"Script not found: {script_path} — skipping {service['name']}")
            return None

        process = await asyncio.create_subprocess_exec(
            sys.executable, "-u", script_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        # Attach non-blocking log readers as background tasks
        log_tasks = [
            asyncio.create_task(
                self._stream_logs(process.stdout, service["name"], service["color"])
            ),
            asyncio.create_task(
                self._stream_logs(process.stderr, f"{service['name']}-ERR", "\033[91m")
            ),
        ]

        self._services[service["name"]] = (process, log_tasks)
        return process

    async def _monitor_service(self, service: dict):
        """
        FIX 1 + FIX 2: spawn and monitor are now separate.
        _start_process() returns immediately after creating the subprocess.
        _monitor_service() runs as a background task that watches for crashes
        and applies exponential backoff restarts — without blocking other services.
        """
        restarts     = 0
        delay        = RESTART_BASE_DELAY
        name         = service["name"]

        while not self._stop_event.is_set():
            logger.info(f"Starting {name}..." if restarts == 0 else f"Restarting {name} (attempt {restarts}/{MAX_RESTARTS})...")

            process = await self._start_process(service)
            if process is None:
                return  # script missing — don't retry

            # Wait for the process to exit (non-blocking for other services
            # because this coroutine runs as its own task via asyncio.gather)
            await process.wait()

            if self._stop_event.is_set():
                break   # clean shutdown — not a crash

            exit_code = process.returncode
            restarts += 1

            if restarts > MAX_RESTARTS:
                logger.critical(
                    f"FATAL: {name} has crashed {restarts} times "
                    f"(last exit code: {exit_code}). Giving up."
                )
                return

            logger.warning(
                f"{name} exited with code {exit_code}. "
                f"Restarting in {delay:.0f}s... ({restarts}/{MAX_RESTARTS})"
            )
            # Exponential backoff: 2s → 4s → 8s → 16s → 32s → 60s (capped)
            await asyncio.sleep(delay)
            delay = min(delay * 2, RESTART_MAX_DELAY)

    # ── Startup ───────────────────────────────────────────────────────────────

    async def start_all(self):
        logger.info("═══ Quantitative Execution Pipeline Starting ═══")

        # FIX 1: each service gets its own monitor task — they run truly
        # concurrently and a crash in one does not block the others
        monitor_tasks = [
            asyncio.create_task(self._monitor_service(svc))
            for svc in MICROSERVICES
        ]
        await asyncio.gather(*monitor_tasks, return_exceptions=True)

    # ── Shutdown ──────────────────────────────────────────────────────────────

    async def shutdown(self):
        """
        Graceful shutdown sequence:
          1. Signal all monitors and log streamers to stop (via Event)
          2. Send SIGTERM to each live process
          3. Wait up to GRACEFUL_TIMEOUT seconds for clean exit
          4. SIGKILL anything that didn't exit in time

        FIX 3: replaces the 100ms sleep with asyncio.wait_for so asyncpg
        connection pools and Redis clients have time to drain cleanly —
        preventing mid-commit force-kills that bypass the xack guarantee.
        """
        logger.info("Initiating graceful pipeline shutdown...")

        # Unblocks _stream_logs and _monitor_service loops immediately
        self._stop_event.set()

        for name, (process, log_tasks) in self._services.items():
            if process.returncode is not None:
                continue  # already exited

            logger.info(f"Sending SIGTERM to {name}...")
            try:
                process.terminate()
            except ProcessLookupError:
                continue  # already gone

            # FIX 3: give each process GRACEFUL_TIMEOUT to finish in-flight
            # DB commits and Redis acks before we force-kill it
            try:
                await asyncio.wait_for(process.wait(), timeout=GRACEFUL_TIMEOUT)
                logger.info(f"{name} exited cleanly.")
            except asyncio.TimeoutError:
                logger.warning(
                    f"{name} did not exit within {GRACEFUL_TIMEOUT}s — sending SIGKILL"
                )
                process.kill()
                await process.wait()

            # Cancel log streamer tasks for this service
            for task in log_tasks:
                task.cancel()

        logger.info("═══ All quantitative modules offline ═══")


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    supervisor = PipelineSupervisor()
    try:
        await supervisor.start_all()
    except asyncio.CancelledError:
        pass
    finally:
        await supervisor.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[Supervisor] Caught Ctrl+C — shutting down pipeline.")
