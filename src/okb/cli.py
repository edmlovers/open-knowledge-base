"""The `okb` command."""

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import okb
from okb.core.config import AppConfig
from okb.core.errors import OkbError


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _init_logging(json_output=args.log_json)

    if args.command == "openapi":
        # Needs no config: the document only depends on the code.
        from okb.server import openapi_json

        sys.stdout.write(openapi_json())
        return 0

    try:
        config = AppConfig.load(args.config)
    except OkbError as e:
        print(f"error: loading {args.config}: {e}", file=sys.stderr)
        return 1

    match args.command:
        case "check-config":
            print(
                f"{args.config}: ok ({len(config.embedding_models)} embedding models, "
                f"{len(config.rerank_models)} rerank models, "
                f"{len(config.vector_stores)} vector stores)"
            )
        case "serve":
            from okb.server import serve

            serve(config)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="okb", description="Open-source knowledge base server")
    parser.add_argument("--version", action="version", version=f"okb {okb.__version__}")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(os.environ.get("OKB_CONFIG", "okb.toml")),
        help="path to the configuration file (env: OKB_CONFIG, default: okb.toml)",
    )
    parser.add_argument(
        "--log-json",
        action="store_true",
        default=_env_flag("OKB_LOG_JSON"),
        help="log as JSON instead of human-readable text (env: OKB_LOG_JSON)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("serve", help="run the HTTP server")
    commands.add_parser("check-config", help="validate the configuration file and exit")
    commands.add_parser("openapi", help="print the OpenAPI document of the control plane")
    return parser


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "target": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def _init_logging(*, json_output: bool) -> None:
    """Level from `OKB_LOG` (`debug`, `info`, ...), `info` by default."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        _JsonFormatter()
        if json_output
        else logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    )
    level = os.environ.get("OKB_LOG", "info").upper()
    logging.basicConfig(level=level, handlers=[handler], force=True)
