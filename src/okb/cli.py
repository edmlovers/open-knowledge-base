"""The `okb` command."""

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import override

from dotenv import dotenv_values

import okb
from okb import server
from okb.config import AppConfig
from okb.core.errors import OkbError
from okb.server import openapi_json, vector_table


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _init_logging(json_output=args.log_json)

    if args.command == "openapi":
        # Needs no config: the document only depends on the code.
        sys.stdout.write(openapi_json())
        return 0

    try:
        config = AppConfig.load(args.config)
    except OkbError as e:
        print(f"error: {args.config}: {e}", file=sys.stderr)
        return 1
    try:
        env = _environment()
        match args.command:
            case "check-config":
                server.check(config)
                stored = server.check_app_db(config, env)
                print(
                    f"{args.config}: ok ({len(config.embedding_models)} embedding models, "
                    f"{len(config.rerank_models)} rerank models, "
                    f"{len(config.vector_stores)} vector stores)"
                )
                print(f"app database: {stored}")
            case "migrate":
                applied = server.migrate(config, env)
                print(f"app database: {applied} migration(s) applied, schema is up to date")
            case "vector-table":
                vector_table.run(config, env, args)
            case "serve":
                server.serve(config, env)
    except OkbError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _environment() -> dict[str, str]:
    """The process environment over an optional `.env` file in the working
    directory. Parent directories are not searched, so an unrelated `.env`
    higher up is never picked up."""
    from_file = {k: v for k, v in dotenv_values(".env").items() if v is not None}
    return from_file | dict(os.environ)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="okb",
        description="Open-source knowledge base server",
        parents=[_common_options(defaults=True)],
    )
    parser.add_argument("--version", action="version", version=f"okb {okb.__version__}")
    # The common options are accepted after the command too (`okb serve -c x.toml`).
    # There they default to SUPPRESS so they do not overwrite a value given before it.
    common = _common_options(defaults=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser(
        "serve", parents=[common], help="run the HTTP server (the app database must be migrated)"
    )
    commands.add_parser(
        "migrate", parents=[common], help="apply pending app database migrations and exit"
    )
    vector_table.add_parser(commands, common)
    commands.add_parser(
        "check-config", parents=[common], help="validate the configuration file and exit"
    )
    commands.add_parser(
        "openapi", parents=[common], help="print the OpenAPI document of the control plane"
    )
    return parser


def _common_options(*, defaults: bool) -> argparse.ArgumentParser:
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(os.environ.get("OKB_CONFIG", "okb.toml")) if defaults else argparse.SUPPRESS,
        help="path to the configuration file (env: OKB_CONFIG, default: okb.toml)",
    )
    options.add_argument(
        "--log-json",
        action="store_true",
        default=_env_flag("OKB_LOG_JSON") if defaults else argparse.SUPPRESS,
        help="log as JSON instead of human-readable text (env: OKB_LOG_JSON)",
    )
    return options


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


class _JsonFormatter(logging.Formatter):
    @override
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
    """Level from `OKB_LOG` (`debug`, `info`, `warning`, ...), `info` by default.

    An unknown value falls back to `info` with a warning rather than failing.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(
        _JsonFormatter()
        if json_output
        else logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    )
    requested = os.environ.get("OKB_LOG", "info")
    level = logging.getLevelNamesMapping().get(requested.upper())
    logging.basicConfig(level=level or logging.INFO, handlers=[handler], force=True)
    if level is None:
        logging.getLogger(__name__).warning(
            "unknown OKB_LOG level %r, using info; expected one of: %s",
            requested,
            "debug, info, warning, error, critical",
        )
