"""Command line entry point: ``ai4s-sds <command>``.

    ai4s-sds check                    检查配置、API Key、数据库和物理引擎
    ai4s-sds engine                   启动物理引擎服务
    ai4s-sds run [--task FILE]        运行一次配方搜索
    ai4s-sds run --strategy MODE      用历史数据生成的策略书作为输入运行
    ai4s-sds strategy --mode MODE     只生成并打印策略书
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .settings import ConfigError, load_settings

STRATEGY_MODES = ["balanced", "innovation", "green", "engineering"]


def _default_task_path(settings) -> Path:
    return settings.config_path.parent / "tasks" / "default_task.md"


def cmd_engine(args, settings) -> int:
    import uvicorn

    from .physics.engine import app

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_run(args, settings) -> int:
    from .log import configure_logging
    from .runner import Client

    configure_logging(settings.paths.log_dir, args.log_level, run_name="run")
    if args.strategy:
        from .strategy import KnowledgeManager

        user_input = KnowledgeManager().generate_strategy_guide(mode=args.strategy)
    else:
        task_path = Path(args.task) if args.task else _default_task_path(settings)
        user_input = task_path.read_text(encoding="utf-8")
    output_dir = Client(user_input=user_input, max_iterations=args.iterations).run()
    if output_dir is None:
        return 1
    print(f"\n结果目录: {output_dir}")
    return 0


def cmd_strategy(args, settings) -> int:
    from .log import configure_logging
    from .strategy import KnowledgeManager

    configure_logging(settings.paths.log_dir, args.log_level, run_name="strategy")
    guide = KnowledgeManager().generate_strategy_guide(mode=args.mode)
    if args.out:
        Path(args.out).write_text(guide, encoding="utf-8")
        print(f"策略书已写入 {args.out}")
    else:
        print(guide)
    return 0


def cmd_check(args, settings) -> int:
    ok = True

    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(f"[{'OK' if passed else 'FAIL'}] {name}{'  ' + detail if detail else ''}")

    report("配置文件", True, str(settings.config_path))

    data_dir = settings.paths.solvent_data_dir
    missing = [f for f in ("all_solvents.csv", "pre_in.csv", "pre_out.csv", "post_in.csv", "post_out.csv")
               if not (data_dir / f).is_file()]
    report("溶剂数据", not missing, f"缺少 {missing}" if missing else str(data_dir))

    roles = sorted(settings.models)
    for name, provider in sorted(settings.providers.items()):
        used_by = [r for r in roles if settings.models[r].provider == name]
        if settings.embedding.provider == name:
            used_by.append("embedding")
        if not used_by:
            continue
        try:
            provider.resolve_api_key()
            provider.resolve_base_url()
            report(f"提供商 {name}", True, f"用于 {', '.join(used_by)}")
        except ConfigError as e:
            report(f"提供商 {name}", False, str(e))

    from .physics.client import engine_alive

    alive = engine_alive()
    report("物理引擎", alive, settings.physics.engine_url + ("" if alive else "  未启动？运行 `ai4s-sds engine`"))

    try:
        from .db import db

        db.ping()
        report("数据库", True)
    except Exception as e:
        report("数据库", False, f"{type(e).__name__}: {str(e).splitlines()[0]}  （`docker compose up -d`？）")

    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai4s-sds", description="AI4S-SDS 显影液配方搜索")
    parser.add_argument("--config", help="配置文件路径（默认 ./config.toml 或 $AI4S_SDS_CONFIG）")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="检查配置与依赖服务")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("engine", help="启动物理引擎服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_engine)

    p = sub.add_parser("run", help="运行一次配方搜索")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--task", help="任务书文件（默认 tasks/default_task.md）")
    src.add_argument("--strategy", choices=STRATEGY_MODES, help="先用历史实验生成策略书，以其作为输入")
    p.add_argument("--iterations", type=int, help="MCTS 最大迭代次数（覆盖 config.toml）")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("strategy", help="根据历史实验生成策略书")
    p.add_argument("--mode", choices=STRATEGY_MODES, default="balanced")
    p.add_argument("--out", help="写入文件而不是打印")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_strategy)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
        return args.func(args, settings)
    except ConfigError as e:
        print(f"配置错误: {e}", file=sys.stderr)
        return 2
