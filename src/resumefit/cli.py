"""Command-line interface: `uv run resumefit <command>`."""

import argparse
import logging
import sys
from pathlib import Path

from resumefit.config import get_settings
from resumefit.experience.validate import main as validate_main
from resumefit.llm import LLMUnavailableError, get_llm
from resumefit.store import Store


def _store() -> Store:
    return Store(get_settings().db_path)


def cmd_validate(args: argparse.Namespace) -> int:
    return validate_main([str(args.file)])


def cmd_import(args: argparse.Namespace) -> int:
    from resumefit.importer import import_file

    llm = None if args.no_embed else get_llm()
    with _store() as store:
        result = import_file(store, args.file, llm)
        for issue in result.issues:
            if issue.level == "error" or args.verbose:
                print(issue)
        if not result.ok:
            errors = sum(i.level == "error" for i in result.issues)
            print(f"\n✗ Not imported: {errors} error(s). Fix them and run the import again.")
            return 1
        warnings = sum(i.level == "warning" for i in result.issues)
        print(
            f"✓ Imported {result.projects} projects, {result.pull_requests} PRs "
            f"→ {result.chunks} chunks ({warnings} warning(s); --verbose to show)."
        )
        if result.embedding_error:
            print(f"! Embedding paused: {result.embedding_error}")
            print("  Keyword search works now; run `resumefit embed` once the model is up.")
        elif llm is not None:
            status = store.embedding_status(llm.embed_model)
            ready = f"{status.embedded}/{status.total}"
            print(f"✓ Embedded {result.embedded} new chunk(s); {ready} ready.")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    from resumefit.embedding import embed_pending

    llm = get_llm()
    with _store() as store:
        try:
            count = embed_pending(store, llm)
        except LLMUnavailableError as exc:
            print(f"✗ {exc}")
            return 1
        status = store.embedding_status(llm.embed_model)
    print(f"✓ Embedded {count} chunk(s). {status.embedded}/{status.total} chunks have embeddings.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    settings = get_settings()
    llm = get_llm()
    provider = llm.status()
    print(f"Database:  {settings.db_path}")
    with _store() as store:
        data = store.experience()
        if data is None:
            print("Experience: none imported yet (run `resumefit import <file>`)")
        else:
            status = store.embedding_status(llm.embed_model)
            print(
                f"Experience: {data.metadata.owner_name} — {len(data.projects)} projects, "
                f"{len(data.pull_requests)} PRs (from {store.get_meta('experience_source')})"
            )
            print(f"Embeddings: {status.embedded}/{status.total} with {llm.embed_model}")
    if not provider.reachable:
        print(f"LLM:        ✗ {settings.llm_provider} not reachable")
    elif provider.missing_models:
        print(f"LLM:        ! missing models: {', '.join(provider.missing_models)}")
    else:
        print(f"LLM:        ✓ {settings.llm_provider} ({settings.chat_model})")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from resumefit.retrieval import SearchMode, search

    with _store() as store:
        result = search(store, get_llm(), args.query, mode=SearchMode(args.mode), limit=args.limit)
    if result.warning:
        print(f"! {result.warning}")
    for i, h in enumerate(result.hits, start=1):
        print(f"{i:>2}. [{h.score:.4f}] {h.chunk.title}")
        if args.verbose:
            print("    " + h.chunk.content.replace("\n", "\n    "))
    print(f"\n{len(result.hits)} result(s), {result.mode.value} search, {result.took_ms} ms")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from resumefit.evaluation import evaluate_retrieval, load_questions, render_report
    from resumefit.retrieval import SearchMode

    questions = load_questions(args.questions)
    llm = get_llm()
    modes = [SearchMode(m.strip()) for m in args.modes.split(",")]
    with _store() as store:
        reports = [evaluate_retrieval(store, llm, questions, m, args.k) for m in modes]
    report = render_report(questions, reports, args.questions.name)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Report written to {args.out}")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    from resumefit.experience.export_schema import render_schema

    text = render_schema()
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Schema written to {args.out}")
    else:
        print(text, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resumefit",
        description="Tailor your resume to a job description using your own work history.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check an experience file")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("import", help="import an experience file (re-run after changes)")
    p.add_argument("file", type=Path)
    p.add_argument("--no-embed", action="store_true", help="skip embeddings (keyword search only)")
    p.add_argument("-v", "--verbose", action="store_true", help="show warnings")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("embed", help="embed chunks that have no embedding yet")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("status", help="show what is imported and whether the LLM is reachable")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("search", help="search your experience")
    p.add_argument("query")
    p.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("-v", "--verbose", action="store_true", help="show chunk text")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("eval", help="evaluate search against a labelled question set")
    p.add_argument("questions", type=Path)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--modes", default="vector,keyword,hybrid")
    p.add_argument("--out", type=Path, help="write the Markdown report here")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("schema", help="print the experience file JSON Schema")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_schema)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=get_settings().log_level, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except (LookupError, LLMUnavailableError) as exc:
        print(f"✗ {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
