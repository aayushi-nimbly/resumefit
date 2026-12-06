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

> **Status:** early development. The experience store and search are done; resume editing is
> next. See [Roadmap](#roadmap).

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

Put your file in `data/` (git-ignored), then:

```bash
uv run resumefit import data/experience.json
uv run resumefit status
uv run resumefit search "event-driven systems with retries"
```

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
3. PDF layout parser: sections, roles, bullets, skills, with each bullet's exact position
4. In-place PDF writer: same font, size and color; edits measured to fit their lines; pixel
   check that nothing outside the edited areas changed; text-layer check for ATS parsers
5. Job description from text or URL, requirement coverage, edit planner with a change budget,
   honesty checks (every edited bullet cites evidence; numbers only from recorded metrics)
6. `resumefit tailor`: review changes in the terminal, write the edited PDF and a gap report
7. `resumefit extract` (GitHub PRs → experience file) and `resumefit init --from resume.pdf`
8. Web UI

## Development

```bash
uv run --group dev pytest
uv run --group dev ruff check . && uv run --group dev ruff format --check .
```

Tests use a deterministic fake model, so they need neither Ollama nor network access.
