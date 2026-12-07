# ResumeFit

**Tailor your resume to a job description, using evidence from your own work history, without
changing how the resume looks.**

Paste a job description or a link. ResumeFit finds which requirements your real work backs,
then makes a small, reviewed set of edits to your existing PDF resume: rewording bullets with
the job's terms where the evidence supports it, reordering bullets, swapping a weak bullet for a
stronger one, and reordering skills. Fonts, layout, length and page count stay the same. It never
adds a skill or claim your work history can't back.

Everything runs locally: one SQLite file, and local models through
[Ollama](https://ollama.com) by default. No Docker, no database server.

> **Status:** early development. Tailoring works end to end in a local web UI and from the
> command line; building the experience file from GitHub is next. See [Roadmap](#roadmap).

---

## How it works

```mermaid
flowchart LR
    EXP[(experience.json)] --> IMP[Import + validate]
    IMP --> DB[(SQLite: chunks,<br/>FTS5, embeddings)]
    JD[Job description<br/>text or URL] --> REQ[Requirements]
    REQ --> COV[Coverage from<br/>your evidence]
    DB --> COV
    PDF[Your resume PDF] --> PARSE[Layout parser]
    COV --> PLAN[Edit plan<br/>under a change budget]
    PARSE --> PLAN
    PLAN --> CHECK[Honesty checks]
    CHECK --> REVIEW[You review the diff]
    REVIEW --> OUT[Edited PDF,<br/>same layout]
```

### Your work history: `experience.json`

ResumeFit reads one JSON file describing your work: projects, what you personally did,
decisions, challenges, measured outcomes, and skills recorded with **how** you used them
(*implemented, collaborated, modified, used, discussed, mentioned*). Only skills you actually
used can end up on your resume.

It's the same format [WorkStory AI](https://github.com/aayushi-nimbly/workstory-ai) exports
(schema version 1.0, [`schema/experience.schema.json`](schema/experience.schema.json)), so
one file works in both. A fictional example: [`examples/sample-experience.json`](examples/sample-experience.json).

### Search

The file is split into chunks that follow its structure (one per project section, decision,
challenge, outcome, plus one per PR), and found with hybrid search:

- **vector**: exact cosine similarity over all embeddings (nomic-embed-text by default);
- **keyword**: SQLite FTS5 with porter stemming and BM25;
- **tags**: chunks tagged with the skills or categories a requirement refers to, including
  common job-description terms (*infrastructure as code → Terraform*, *message queues → Pub/Sub*);
- merged with **Reciprocal Rank Fusion**.

Re-importing is incremental: only chunks whose text changed are re-embedded.

### Tailoring: what changes, and what never does

`resumefit tailor --jd <url | file | text>`:

1. **Reads the job:** pasted text, a file, or a URL (job boards' structured `JobPosting` data
   when the page has it). The model extracts the stated requirements and the role's **category**
   (*Backend, Full-stack, Frontend, AI/ML & GenAI, Data, DevOps & Platform, Mobile, Other*).
2. **Coverage is decided by code**, not the model: a requirement is backed when your experience
   shows a skill used hands-on, a mapped term (*message queues → Pub/Sub*), an engineering
   category, or closely matching evidence. Requirements without evidence are listed as gaps and
   **never added**.
3. **Plans a few edits** (at most 30% of bullets) for backed requirements the resume doesn't show
   yet:
   - **Reword a bullet** about the same work, using only facts from the bullet and its evidence.
     A bullet is only linked to a project that fits its entry: inside the job's dates, or with
     the same name for a side project. Bullets about work that isn't in your experience file are
     never rewritten.
   - **Add a skill to the skills row of its kind** (by its category in your data), appending it,
     or swapping out an item the job doesn't ask for. It is never forced into the wrong row.
4. **Checks every rewrite by code:** no new or dropped numbers, no skill the project didn't
   use hands-on, most words from the bullet or its evidence, most of the original kept, and the
   same number of lines in the PDF. Failing rewrites get a retry with the reason, then are dropped.
5. **You review each change** (`--yes` accepts all), then the PDF is written and verified. In the
   web UI you review **on the resume page itself**, like suggestion mode in a shared doc: each
   suggested line is tinted on the page, with a card beside it showing old vs new, why, and
   *Accept* / *Reject* (or accept or reject all; *Original* shows the page as it was). Accepted
   or not, you can click into any bullet or skills row and type. The page is your PDF with those
   lines removed, and the live text is drawn over it with the same font files (matched for the
   PDF), size, colour and spacing, so it looks exactly like the result. A line turns red as soon
   as it would need an extra line. *Check PDF* renders the real file before you save.

Coverage also counts **engineering fundamentals** your history implies: code review and version
control are *proven* by your merged PRs; OOP, design patterns and data structures are *implied*
by sustained production work, and labelled as such.

#### Two modes

- **Realistic** (default): only changes backed by your work history.
- **Stretch:** tailors **every bullet linked to your work** towards the job (leading with what it
  asks for, in its terms, keeping every number and bold key phrase word for word; a rewrite must
  add something the job asks for or it is dropped), and adds skills you confirm.
  A confirmed skill can also **replace a similar technology** in a bullet: FastAPI for Django
  (same ecosystem preferred), placed in the job or project your note names. These are marked
  *Confirmed by you · replaces Django*, and nothing is applied until you accept it.
  For skills you really have that your data doesn't show: Tick “I have this” for
  missing requirements, optionally say where you used it, and pick a bullet to mention it in.
  Ticked skills go into the skills row of their kind (by your data, a built-in map of skill
  kinds, or the model) and into the chosen bullet using your note as the evidence. They are
  marked *Confirmed by you*, and the numbers rule still applies: nothing invented. Stretch never
  invents projects, results or experience; anything you type yourself is your own wording.
  CLI: `resumefit tailor --jd ... --have "Kubernetes: deployed my side projects with Helm"`.

### The resume library: categorised, and reused when one fits

Every tailored resume is saved to `data/library/` with its category, role, company, the job's
requirements and the edits made. Before tailoring, the library is checked:

- **The same job description again:** its resume is returned at once, with no model call.
- **A similar job:** resumes of the **same category** are scored by code: of this job's
  requirements your experience backs, how many does that resume already show? At 85% or more,
  with no backed *required* item missing, it is reused, and you're told which one and what it
  doesn't show.
- A saved resume is **never reused after your base resume or experience file changed**.
- `--fresh` tailors a new one anyway.

```
$ resumefit tailor --jd jobs/nova-backend.txt
♻ A resume in your library already fits this job, so no new one was made.
  Backend Engineer at Acme Freight (2026-12-07) · category Backend
  Shows 12 of 12 requirements your experience backs.
  → out/resume-acme-freight.pdf
```

### Editing the PDF in place

A PDF has no bullets, only positioned text, so ResumeFit rebuilds the structure and then edits
only the text it changes:

- **Layout:** text spans are grouped into rows by baseline, then into sections (all-caps
  headings), entries (role, dates), bullets (rows starting with a bullet glyph, plus the
  indented rows that follow) and `Label: values` skill rows. Bold phrases inside bullets are kept
  as `**markup**`.
- **Fonts by measurement:** PDFs embed font subsets, and browser-made PDFs embed them without a
  character map, so new text can't be typed with them. ResumeFit finds the full font (in
  `data/fonts`, the system font folders, or Google Fonts via `resumefit fonts fetch`) and picks
  the weight and optical size whose widths reproduce the PDF's own text. It also measures how the
  document spaces words. A style without a close match is never written in a lookalike font.
- **Same line breaks:** the wrap width is inferred from the document's own line breaks, and an
  edit only goes ahead if it needs exactly as many lines as the original bullet, so nothing else
  on the page moves.
- **True replacement:** the old text is removed with a redaction (gone from the text layer, not
  covered up) and the new text is written at the original baselines, size and colour.
- **Verified:** both versions are rendered, and the edit is rejected unless no pixel outside the
  edited lines changed and the text layer reads back as the new text.

Rewriting every bullet of a real one-page resume with its unchanged text reproduces the page
with no visible difference, and real edits change 0 pixels outside the edited bullets.

---

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/aayushi-nimbly/resumefit.git
cd resumefit
uv sync

# Local models (free). Or use an OpenAI-compatible API instead, see .env.example.
ollama pull llama3.1:8b
ollama pull nomic-embed-text

cp .env.example .env          # optional: change models or provider
```

### Build your experience file

Pick one:

- **From GitHub PRs:** use [WorkStory AI's extraction](https://github.com/aayushi-nimbly/workstory-ai#use-it-with-your-own-data)
  (a ResumeFit version of it is on the roadmap).
- **By hand:** copy `examples/sample-experience.json` and replace the content. Check it with
  `uv run resumefit validate my-experience.json`; errors are explained in plain words.

Put your file and your resume PDF in `data/` (git-ignored; the resume as `data/resume.pdf`, or
set `RESUME_PDF`), then:

```bash
uv run resumefit import data/experience.json
uv run resumefit status
uv run resumefit search "event-driven systems with retries"
uv run resumefit inspect data/resume.pdf          # how your resume was read
uv run resumefit tailor --jd https://...          # or a .txt file, or - to paste
```

### Web UI

```bash
uv run resumefit ui        # opens http://127.0.0.1:8765
```

- **First run:** a setup checklist lets you upload your resume PDF and your experience file
  (validated, with errors listed), checks the local model, and builds the search index in the
  background. After `uv sync` and `resumefit ui`, no other commands are needed.
- **Tailor:** paste a job description or link. See the role category, each requirement's coverage
  from your experience, and either a saved resume that already fits or the proposed changes as
  word-level before/after diffs. Untick any change, create the PDF, and download it. The preview
  highlights what changed (the PDF itself is not marked).
- **Library:** saved resumes grouped by category, with previews, what changed and why, and
  which ones are outdated (and so won't be reused).
- **My resume:** your base resume, how it was read (bullet and skill-row ids), the matched fonts,
  an upload to replace it, and a one-click download of missing fonts from Google Fonts.

The UI only listens on your machine (127.0.0.1) and uses the same pipeline as the CLI.

### Models

| `LLM_PROVIDER` | What it uses |
|---|---|
| `ollama` (default) | Local models. Nothing leaves your machine. |
| `openai` | Any OpenAI-compatible API: OpenAI, OpenRouter, Groq, LM Studio, vLLM… Set `OPENAI_BASE_URL`, `OPENAI_API_KEY` and the model names. Your job description and evidence snippets are sent to that API. |

Changing the embedding model is safe: chunks are re-embedded on the next `resumefit embed`.

---

## Commands

| Command | What it does |
|---|---|
| `resumefit validate <file>` | Check an experience file |
| `resumefit import <file>` | Import (or re-import) it; `--no-embed` for keyword search only |
| `resumefit embed` | Embed chunks that don't have an embedding yet |
| `resumefit status` | What's imported, embedding progress, whether the model is reachable |
| `resumefit search "<query>"` | Search your experience (`--mode hybrid\|vector\|keyword`, `-v` for text) |
| `resumefit eval <questions.json>` | Measure search quality on a labelled question set |
| `resumefit ui` | Open the web UI (`--port`, `--no-browser`) |
| `resumefit tailor --jd <url\|file\|text\|->` | Tailor your base resume to a job, or reuse a fitting one (`--fresh`, `--yes`) |
| `resumefit library list [--category Backend]` | Saved resumes, grouped by category |
| `resumefit library show <id>` | What a saved resume was made for and what changed |
| `resumefit library match --jd ...` | Check whether a saved resume fits a job, without changing anything |
| `resumefit library delete <id>` | Remove a saved resume |
| `resumefit inspect <resume.pdf>` | Show how the resume was read: sections, bullet ids, skills, matched fonts |
| `resumefit edit <resume.pdf> --bullet b3 --text "..."` | Replace one bullet in place (bold with `**...**`) and verify it |
| `resumefit fonts fetch <resume.pdf>` | Download fonts the resume needs from Google Fonts |
| `resumefit schema` | Print the experience file JSON Schema |

---

## Evaluation

Search quality is measured with a labelled question set, judged at project level.

**Sample dataset** (6 projects, 26 PRs, 77 chunks, 16 scored questions,
[full report](eval/results-sample.md)):

| Search mode | Hit@5 | Recall@5 | MRR |
|---|---|---|---|
| Vector only | 0.94 | 0.91 | 0.91 |
| Keyword only | **1.00** | **0.97** | **1.00** |
| **Hybrid (RRF)** | **1.00** | **0.97** | 0.95 |

Compared with WorkStory AI's Postgres + pgvector search on the same data, vector results are
identical (exact search vs. HNSW), and keyword and hybrid are equal or better (BM25 vs.
`ts_rank_cd`), with median search latency under 10 ms.

```bash
uv run resumefit eval examples/eval-questions.json --out eval/results-sample.md
```

---

## Roadmap

1. ~~Experience store: schema, validation, SQLite, incremental embeddings, LLM providers~~
2. ~~Hybrid search + evaluation~~
3. ~~PDF layout parser: sections, roles, bullets, skills, with each bullet's exact position~~
4. ~~In-place PDF writer: matched fonts, same line breaks, pixel and text-layer verification~~
5. ~~Job description intake, requirement coverage, edit planner with honesty checks~~
6. ~~`resumefit tailor` with review, verified output, categorised library and reuse~~
7. `resumefit extract` (GitHub PRs → experience file) and `resumefit init --from resume.pdf`
8. ~~Web UI~~

## Development

```bash
uv run --group dev pytest
uv run --group dev ruff check . && uv run --group dev ruff format --check .
```

Tests use a deterministic fake model and a synthetic resume PDF, so they need neither Ollama nor
network access. The test font is a small subset of [Nunito Sans](https://github.com/googlefonts/NunitoSans)
(SIL Open Font License, [`tests/fixtures/fonts/OFL.txt`](tests/fixtures/fonts/OFL.txt)).
