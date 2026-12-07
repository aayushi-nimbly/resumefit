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


def _open_resume(path: Path):
    from resumefit.resume.document import Resume
    from resumefit.resume.fonts import font_dirs

    return Resume.open(path, font_dirs(get_settings().resumefit_home))


def cmd_inspect(args: argparse.Namespace) -> int:
    resume = _open_resume(args.pdf)
    layout = resume.layout
    print(
        f"{args.pdf}: {layout.page_count} page(s), body text {layout.body_size} pt, "
        f"bullet wrap width {resume.wrap_width:.1f} pt"
    )
    print("\nFonts:")
    for key, match in resume.fonts.matched.items():
        mark = "✓" if match.usable else "✗"
        where = ", ".join(f"{k}={v:g}" for k, v in match.location.items())
        print(
            f"  {mark} {key} → {match.source.name}{f' ({where})' if where else ''}, "
            f"mean error {match.mean_error:.2f} pt"
        )
    for key, reason in resume.fonts.unmatched.items():
        if key not in resume.fonts.matched:
            print(f"  ✗ {key}: {reason}")
    if resume.fonts.unmatched:
        print("  Bullets in these styles can't be edited. Try `resumefit fonts fetch <pdf>`,")
        print(f"  or copy the font files into {get_settings().resumefit_home / 'fonts'}.")

    for section in layout.sections:
        print(f"\n{section.title.upper()}")
        for skill in section.skills:
            print(f"  [{skill.id}] {skill.label}: {', '.join(skill.values)}")
        for entry in section.entries:
            if entry.heading:
                print(f"  {entry.title}")
            for bullet in entry.bullets:
                blocked = resume.editable_styles(bullet)
                note = f"  (not editable: {', '.join(map(str, blocked))})" if blocked else ""
                lines = f"{bullet.line_count} line" + ("s" if bullet.line_count > 1 else "")
                text = resume.markup(bullet.id) if args.verbose else bullet.text[:80] + "…"
                print(f"    [{bullet.id}] ({lines}) {text}{note}")
    return 0


def cmd_fonts_fetch(args: argparse.Namespace) -> int:
    from resumefit.resume.fonts import fetch_google_font

    families = set(args.family or [])
    if args.pdf:
        resume = _open_resume(args.pdf)
        families |= {key.family for key in resume.fonts.unmatched}
        if not families:
            print("✓ Every text style in this PDF already has a matching font.")
            return 0
    if not families:
        print("✗ Give a PDF or --family NAME.")
        return 1
    dest = get_settings().resumefit_home / "fonts"
    status = 0
    for family in sorted(families):
        saved = fetch_google_font(family, dest)
        if saved:
            print(f"✓ {family}: saved {len(saved)} file(s) to {dest}")
        else:
            print(f"✗ {family}: not found on Google Fonts; copy its font files into {dest}")
            status = 1
    return status


def cmd_edit(args: argparse.Namespace) -> int:
    from resumefit.resume.writer import Edit, FitError

    resume = _open_resume(args.pdf)
    try:
        edit = Edit(resume.bullet(args.bullet), args.text)
    except KeyError as exc:
        print(f"✗ {exc.args[0]}")
        return 1
    problem = resume.check(edit)
    if problem:
        print(f"✗ Can't apply: {problem}")
        return 1
    out = args.out or Path("out") / f"{args.pdf.stem}-edited.pdf"
    try:
        outcome = resume.apply([edit], out)
    except FitError as exc:
        print(f"✗ Can't apply: {exc}")
        return 1
    v = outcome.verification
    print(f"Before: {resume.markup(args.bullet)}")
    print(f"After:  {args.text}")
    print(
        f"{'✓' if v.changed_pixels_outside == 0 else '✗'} Pixels changed outside the bullet: "
        f"{v.changed_pixels_outside}"
    )
    print(f"{'✓' if all(v.text_ok.values()) else '✗'} Text layer reads back as the new text")
    print(f"Written to {outcome.path}")
    return 0 if v.ok else 1


def _load_jd(value: str):
    from resumefit.jd import load_jd

    if value == "-":
        value = sys.stdin.read()
    return load_jd(value)


def _print_reuse(candidate, exact: bool, output: Path) -> None:
    entry = candidate.entry
    print("♻ A resume in your library already fits this job, so no new one was made.")
    print(f"  {entry.label} · category {entry.category} · id {entry.id}")
    if exact:
        print("  It was made for this same job description.")
    else:
        total = len(candidate.shown) + len(candidate.missing)
        print(f"  Shows {len(candidate.shown)} of {total} requirements your experience backs.")
        if candidate.missing:
            names = ", ".join(
                f"{r.name} ({r.importance.replace('_', ' ')})" for r in candidate.missing
            )
            print(f"  Not shown: {names}")
    print(f"  → {output}")
    print("  Run with --fresh to tailor a new one anyway.")


def _review(edits, accept_all: bool):
    accepted = []
    for i, edit in enumerate(edits, start=1):
        print(f"\n[{i}/{len(edits)}] {edit.bullet.id} · shows: {', '.join(edit.requirements)}")
        print(f"  before: {edit.before}")
        print(f"  after:  {edit.after}")
        print(f"  evidence: {'; '.join(edit.evidence[:3])}")
        if accept_all:
            accepted.append(edit)
            continue
        while True:
            answer = input("  Keep this change? [y]es / [n]o / [q]uit review: ").strip().lower()
            if answer in ("y", "yes", "n", "no", "q", "quit"):
                break
        if answer.startswith("q"):
            break
        if answer.startswith("y"):
            accepted.append(edit)
    return accepted


def cmd_tailor(args: argparse.Namespace) -> int:
    from resumefit.jd import JDError
    from resumefit.planner import Confirmed
    from resumefit.resume.fonts import font_dirs
    from resumefit.tailor import TailorError, deliver, finish, prepare, replan

    settings = get_settings()
    try:
        jd = _load_jd(args.jd)
    except JDError as exc:
        print(f"✗ {exc}")
        return 1
    base = args.resume or settings.base_resume
    llm = get_llm()
    with _store() as store:
        try:
            print("Reading the job description…")
            mode = "stretch" if args.stretch or args.have else "realistic"
            prepared = prepare(
                store,
                llm,
                jd,
                base,
                font_dirs(settings.resumefit_home),
                fresh=args.fresh,
                mode=mode,
            )
            if args.have and prepared.decision.reuse is None:
                confirmed = []
                for item in args.have:
                    name, _, note = item.partition(":")
                    confirmed.append(Confirmed(name.strip(), note.strip()))
                replan(
                    store,
                    llm,
                    prepared,
                    base,
                    font_dirs(settings.resumefit_home),
                    mode="stretch",
                    confirmed=confirmed,
                )
        except TailorError as exc:
            print(f"✗ {exc}")
            return 1
        if prepared.decision.reuse is not None:
            out = deliver(prepared.decision.reuse.entry, args.out_dir)
            _print_reuse(prepared.decision.reuse, prepared.decision.exact, out)
            return 0

        profile, plan = prepared.profile, prepared.plan
        seniority = f", {profile.seniority}" if profile.seniority else ""
        company = f" at {profile.company}" if profile.company else ""
        print(f"\n{profile.role}{company} · category {profile.category.value}{seniority}")
        for candidate in prepared.decision.considered[:3]:
            why = candidate.stale or (
                f"shows {len(candidate.shown)}/{len(candidate.shown) + len(candidate.missing)}"
                " backed requirements"
            )
            print(f"  Library: not reusing {candidate.entry.label}: {why}")
        if plan.already_shown:
            print(f"Already on your resume: {', '.join(plan.already_shown)}")
        if plan.gaps:
            print(
                f"No evidence in your experience (left out): {', '.join(r.name for r in plan.gaps)}"
            )
        if plan.unplaced:
            print(f"Backed, but no fitting place on the resume: {', '.join(plan.unplaced)}")
            print("  (no bullet about that work, no skills row of that kind, or no room)")
        for bullet_id, why in plan.rejected:
            print(f"Dropped a rewrite of {bullet_id}: {why}")
        if not plan.edits:
            print("\nNo changes needed or possible; saving your base resume for this job.")
        else:
            print(f"\n{len(plan.edits)} proposed change(s) (at most {plan.budget} allowed):")
        accepted = _review(plan.edits, args.yes) if plan.edits else []
        try:
            done = finish(store, prepared, accepted, base, settings.library_dir, args.out_dir)
        except TailorError as exc:
            print(f"✗ {exc}")
            return 1
    print(f"\n✓ Saved to the library as {done.entry.id} ({done.entry.category})")
    print(
        f"  Requirements shown: {len(done.shown_before)} → {len(done.shown_after)} "
        f"of {len(done.backed)} your experience backs"
    )
    print(f"  → {done.output}")
    return 0


def cmd_library_list(args: argparse.Namespace) -> int:
    from resumefit.library import list_entries

    with _store() as store:
        entries = list_entries(store, args.category)
    if not entries:
        print("The library is empty." if not args.category else f"No resumes in {args.category}.")
        return 0
    by_category: dict[str, list] = {}
    for entry in entries:
        by_category.setdefault(entry.category, []).append(entry)
    for category in sorted(by_category):
        print(f"{category} ({len(by_category[category])})")
        for entry in by_category[category]:
            edits = f"{len(entry.edits)} edit" + ("s" if len(entry.edits) != 1 else "")
            print(f"  {entry.id}  {entry.label} · {edits}")
    return 0


def cmd_library_show(args: argparse.Namespace) -> int:
    from resumefit.library import get_entry

    with _store() as store:
        try:
            entry = get_entry(store, args.id)
        except KeyError as exc:
            print(f"✗ {exc.args[0]}")
            return 1
    print(f"{entry.label} · category {entry.category} · id {entry.id}")
    print(f"PDF: {entry.pdf_path}")
    print(f"JD: {entry.jd_source}")
    backed = [r for r in entry.profile.requirements if r.backed]
    gaps = [r for r in entry.profile.requirements if not r.backed]
    print(f"Backed requirements: {', '.join(r.name for r in backed) or 'none'}")
    print(f"Not backed: {', '.join(r.name for r in gaps) or 'none'}")
    for edit in entry.edits:
        print(f"\n  {edit['bullet']} · shows {', '.join(edit['requirements'])}")
        print(f"    before: {edit['before']}")
        print(f"    after:  {edit['after']}")
    return 0


def cmd_library_match(args: argparse.Namespace) -> int:
    from resumefit.jd import JDError
    from resumefit.library import find_reusable
    from resumefit.requirements import analyse

    settings = get_settings()
    try:
        jd = _load_jd(args.jd)
    except JDError as exc:
        print(f"✗ {exc}")
        return 1
    base = args.resume or settings.base_resume
    with _store() as store:
        decision = find_reusable(store, jd, None, base)
        if decision.reuse is None:
            profile = analyse(store, get_llm(), jd.text, jd.company)
            print(f"{profile.role} · category {profile.category.value}")
            decision = find_reusable(store, jd, profile, base)
    if decision.reuse is not None:
        print(f"✓ Reusable: {decision.reuse.entry.label} ({decision.reuse.entry.id})")
    else:
        print("✗ Nothing in the library fits; `resumefit tailor` would make a new one.")
    for candidate in decision.considered:
        why = candidate.stale or ", ".join(r.name for r in candidate.missing) or "-"
        print(
            f"  {candidate.score:.0%}  {candidate.entry.label}  "
            f"{'(reusable)' if candidate.reusable else f'missing/stale: {why}'}"
        )
    return 0


def cmd_library_delete(args: argparse.Namespace) -> int:
    from resumefit.library import delete_entry

    with _store() as store:
        try:
            entry = delete_entry(store, args.id)
        except KeyError as exc:
            print(f"✗ {exc.args[0]}")
            return 1
    print(f"✓ Deleted {entry.label} ({entry.id})")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import threading
    import webbrowser

    import uvicorn

    from resumefit.web.app import create_app

    url = f"http://{args.host}:{args.port}"
    print(f"ResumeFit is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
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

    p = sub.add_parser("inspect", help="show how a resume PDF was read: sections, bullets, fonts")
    p.add_argument("pdf", type=Path)
    p.add_argument("-v", "--verbose", action="store_true", help="show full bullet text")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("fonts", help="manage fonts used to write into resumes")
    fonts = p.add_subparsers(dest="fonts_command", required=True)
    f = fonts.add_parser("fetch", help="download missing fonts from Google Fonts")
    f.add_argument("pdf", type=Path, nargs="?", help="fetch whatever this resume needs")
    f.add_argument("--family", action="append", help="a font family name, e.g. 'Lato'")
    f.set_defaults(func=cmd_fonts_fetch)

    p = sub.add_parser("edit", help="replace one bullet's text in place (for trying edits)")
    p.add_argument("pdf", type=Path)
    p.add_argument("--bullet", required=True, help="bullet id from `resumefit inspect`, e.g. b3")
    p.add_argument("--text", required=True, help="new text; mark bold with **like this**")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_edit)

    p = sub.add_parser("tailor", help="tailor your resume to a job (or reuse a fitting one)")
    p.add_argument(
        "--jd", required=True, help="job description: URL, text file, text, or - for stdin"
    )
    p.add_argument("--resume", type=Path, help="base resume PDF (default: RESUME_PDF)")
    p.add_argument("--out-dir", type=Path, default=Path("out"))
    p.add_argument("--fresh", action="store_true", help="make a new one even if one fits")
    p.add_argument("-y", "--yes", action="store_true", help="accept every proposed change")
    p.add_argument("--stretch", action="store_true", help="stretch mode: reword more of the resume")
    p.add_argument(
        "--have",
        action="append",
        metavar="SKILL[:NOTE]",
        help="a skill you have that your data doesn't show (implies --stretch), "
        "e.g. --have 'Kubernetes: deployed my side projects with Helm'",
    )
    p.set_defaults(func=cmd_tailor)

    p = sub.add_parser("library", help="resumes generated so far, by category")
    library = p.add_subparsers(dest="library_command", required=True)
    q = library.add_parser("list", help="list saved resumes grouped by category")
    q.add_argument("--category", help="only this category, e.g. Backend")
    q.set_defaults(func=cmd_library_list)
    q = library.add_parser("show", help="what a saved resume was made for and what changed")
    q.add_argument("id")
    q.set_defaults(func=cmd_library_show)
    q = library.add_parser("match", help="check whether a saved resume fits a job (no changes)")
    q.add_argument("--jd", required=True)
    q.add_argument("--resume", type=Path)
    q.set_defaults(func=cmd_library_match)
    q = library.add_parser("delete", help="remove a resume from the library")
    q.add_argument("id")
    q.set_defaults(func=cmd_library_delete)

    p = sub.add_parser("ui", help="open the web UI in your browser")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    p.set_defaults(func=cmd_ui)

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
