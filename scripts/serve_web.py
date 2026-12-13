from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import AppConfig, load_config
from myllm.serve.app import create_app
from myllm.serve.model_manager import ModelManager
from myllm.serve.relay_worker import RelayWorker


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch TinkMind Web Chat & Model Inference Server"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Bind host (overrides serve.host in config)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (overrides serve.port in config)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint dir to auto-load on startup (e.g. checkpoints/stage3/final)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional target device override when --checkpoint is specified (cuda/cpu)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open the TinkMind Web UI in the default browser once the server starts listening",
    )
    parser.add_argument(
        "--relay",
        type=str,
        default=os.environ.get("TINKMIND_RELAY_URL"),
        help="Optional outbound relay WebSocket URL (default: env TINKMIND_RELAY_URL)",
    )
    parser.add_argument(
        "--worker-token",
        type=str,
        default=os.environ.get("TINKMIND_WORKER_TOKEN"),
        help="Worker authentication token for --relay (default: env TINKMIND_WORKER_TOKEN)",
    )
    parser.add_argument(
        "--node-name",
        type=str,
        default=os.environ.get("TINKMIND_NODE_NAME"),
        help="Display name for this compute node on the relay hub (default: env TINKMIND_NODE_NAME or hostname)",
    )
    parser.add_argument(
        "--node-id",
        type=str,
        default=os.environ.get("TINKMIND_NODE_ID"),
        help="Stable node ID for this worker on the relay hub (default: env TINKMIND_NODE_ID)",
    )
    parser.add_argument(
        "--relay-only",
        action="store_true",
        help="Run only the outbound RelayWorker without starting the local HTTP/uvicorn server",
    )
    return parser.parse_args()


def _open_browser_when_ready(host: str, port: int, timeout_s: float = 20.0) -> None:
    browse_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{browse_host}:{port}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((browse_host, port), timeout=0.2):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.08)


def _bg_warmup_runtime() -> None:
    """Warm up PyTorch in the background after Uvicorn binds so UI opens instantly."""
    try:
        import torch

        if torch.cuda.is_available():
            _ = torch.cuda.device_count()
    except Exception:
        pass


def main() -> None:
    args = _parse_args()
    cfg_path: Optional[Path] = Path(args.config) if args.config else None
    if cfg_path is not None and not cfg_path.exists():
        repo_cand = _REPO_ROOT / args.config
        if repo_cand.exists():
            cfg_path = repo_cand
        elif args.config == "configs/default.yaml":
            cfg_path = None
        else:
            raise FileNotFoundError(f"Config file not found: {args.config}")
    cfg = load_config(cfg_path) if cfg_path is not None else AppConfig()

    relay_url = (args.relay or "").strip()
    worker_token = (args.worker_token or "").strip()
    if args.relay_only and not relay_url:
        raise SystemExit("--relay-only requires --relay or TINKMIND_RELAY_URL.")
    if relay_url and not worker_token:
        raise SystemExit("--worker-token or TINKMIND_WORKER_TOKEN must be non-empty when --relay is set.")

    host = args.host or cfg.serve.host
    port = args.port or cfg.serve.port

    if args.relay_only:
        mm = ModelManager(cfg)
        if args.checkpoint:
            info = mm.load_model(
                checkpoint_path=args.checkpoint,
                device=args.device,
            )
            print(
                f"[TinkMind Relay Worker] Auto-loaded {info['checkpoint_path']} "
                f"on {info['device']} ({info['dtype']})",
                flush=True,
            )
        else:
            threading.Thread(target=_bg_warmup_runtime, name="torch-warmup", daemon=True).start()

        worker = RelayWorker(
            model_manager=mm,
            config=cfg,
            relay_url=relay_url,
            worker_token=worker_token,
            node_name=args.node_name,
            node_id=args.node_id,
        )
        print(
            f"[TinkMind Relay Worker] Connecting outbound to {relay_url} "
            f"as {worker.node_name} ({worker.node_id})",
            flush=True,
        )
        try:
            asyncio.run(worker.run_forever())
        except KeyboardInterrupt:
            worker.stop()
        return

    app = create_app(config=cfg)
    if args.checkpoint:
        info = app.state.model_manager.load_model(
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        print(
            f"[TinkMind Server] Auto-loaded {info['checkpoint_path']} "
            f"on {info['device']} ({info['dtype']}) | OpenAI API ready at http://{host}:{port}/v1",
            flush=True,
        )
    else:
        threading.Thread(target=_bg_warmup_runtime, name="torch-warmup", daemon=True).start()

    relay_worker: Optional[RelayWorker] = None
    if relay_url:
        relay_worker = RelayWorker(
            model_manager=app.state.model_manager,
            config=cfg,
            relay_url=relay_url,
            worker_token=worker_token,
            node_name=args.node_name,
            node_id=args.node_id,
        )
        relay_worker.start_background()
        print(
            f"[TinkMind Relay Worker] Connecting outbound to {relay_url} "
            f"as {relay_worker.node_name} ({relay_worker.node_id})",
            flush=True,
        )

    if args.open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            name="open-browser",
            daemon=True,
        ).start()
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        if relay_worker is not None:
            relay_worker.stop()


if __name__ == "__main__":
    main()
