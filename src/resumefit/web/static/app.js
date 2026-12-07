"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

/** "a **b** c" -> safe HTML with <b>. */
function markup(text) {
  return esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    let details = null;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (body.detail?.message) { message = body.detail.message; details = body.detail; }
      else if (body.detail) message = JSON.stringify(body.detail);
    } catch (_) { /* not JSON */ }
    const error = new Error(message);
    error.details = details;
    throw error;
  }
  return response.json();
}

function showError(el, error) {
  const list = error.details?.errors;
  el.innerHTML = esc(error.message || String(error)) + (list?.length
    ? `<ul>${list.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>${error.details.more ? `<div>…and ${error.details.more} more</div>` : ""}`
    : "");
  el.hidden = false;
}

function cacheBust(url) {
  return `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
}

// ---------- word diff (keeps bold) ----------

function words(text) {
  const out = [];
  const parts = String(text).split(/(\*\*.+?\*\*)/g);
  for (const part of parts) {
    const bold = part.startsWith("**") && part.endsWith("**") && part.length > 4;
    const inner = bold ? part.slice(2, -2) : part;
    for (const w of inner.split(/\s+/)) if (w) out.push({ w, bold });
  }
  return out;
}

// Words match regardless of trailing punctuation: "CI/CD" then "CI/CD," is not a change.
function same(x, y) {
  const key = (t) => t.w.replace(/[,;:.]+$/, "");
  return key(x) === key(y) && x.bold === y.bold;
}

function diffWords(a, b) {
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i][j] = same(a[i], b[j]) ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const ops = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (same(a[i], b[j])) { ops.push(["=", a[i], b[j]]); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) { ops.push(["-", a[i]]); i++; }
    else { ops.push(["+", b[j]]); j++; }
  }
  while (i < n) ops.push(["-", a[i++]]);
  while (j < m) ops.push(["+", b[j++]]);
  return ops;
}

function renderWord(t) {
  return t.bold ? `<b>${esc(t.w)}</b>` : esc(t.w);
}

function diffHtml(before, after) {
  const ops = diffWords(words(before), words(after));
  const left = [], right = [];
  for (const [op, x, y] of ops) {
    if (op === "=") { left.push(renderWord(x)); right.push(renderWord(y)); }
    else if (op === "-") left.push(`<del>${renderWord(x)}</del>`);
    else right.push(`<ins>${renderWord(x)}</ins>`);
  }
  return { before: left.join(" "), after: right.join(" ") };
}

// ---------- tabs and status ----------

function showTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "library") loadLibrary();
  if (name === "resume") loadResume();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));

async function loadStatus() {
  const el = $("#status");
  try {
    const s = await api("/api/status");
    const items = [];
    items.push(s.experience
      ? `<span class="ok">${esc(s.experience.projects)} projects · ${esc(s.experience.pull_requests)} PRs</span>`
      : `<span class="bad">No experience imported</span>`);
    items.push(s.embeddings.total && s.embeddings.embedded === s.embeddings.total
      ? `<span class="ok">Search ready</span>`
      : `<span class="bad">Embeddings ${s.embeddings.embedded}/${s.embeddings.total}</span>`);
    items.push(s.llm.reachable && !s.llm.missing_models.length
      ? `<span class="ok">${esc(s.llm.model)}</span>`
      : `<span class="bad" title="Start it with: ollama serve">Model offline</span>`);
    items.push(s.resume.exists ? `<span class="ok">Base resume</span>` : `<span class="bad">No base resume</span>`);
    el.innerHTML = items.join("");
    renderSetup(s);
  } catch (e) {
    el.innerHTML = `<span class="bad">Server unreachable</span>`;
  }
}

// ---------- first-run setup ----------

let indexPoll = null;

function renderSetup(s) {
  const card = $("#setup");
  const modelOk = s.llm.reachable && !s.llm.missing_models.length;
  const indexed = s.embeddings.total > 0 && s.embeddings.embedded === s.embeddings.total;
  const ready = s.resume.exists && s.experience && modelOk && indexed;
  card.hidden = ready;
  clearTimeout(indexPoll);
  if (ready) return;

  const step = (done, n, what, body, action = "") => `
    <li class="step ${done ? "done" : ""}">
      <span class="mark">${done ? "✓" : n}</span>
      <div><div class="what">${what}</div><div class="muted small">${body}</div></div>
      <div>${action}</div>
    </li>`;
  const upload = (id, accept, label) =>
    `<label class="file-btn"><input type="file" id="${id}" accept="${accept}"><span class="secondary">${label}</span></label>`;

  const modelBody = !s.llm.reachable
    ? `ResumeFit uses a local model by default. Install <a href="https://ollama.com" target="_blank" rel="noopener">Ollama</a>, run <code>ollama serve</code>, then reload this page.`
    : s.llm.missing_models.length
      ? `Download the missing models: ${s.llm.missing_models.map((m) => `<code>ollama pull ${esc(m)}</code>`).join(" ")}`
      : `${esc(s.llm.model)} is running.`;
  const indexBody = !s.experience
    ? "Built automatically after you add your work history."
    : indexed
      ? `${s.embeddings.total} pieces of your work are searchable.`
      : `${s.embeddings.embedded} of ${s.embeddings.total} pieces indexed${modelOk ? "… this runs in the background." : ". Start the model to continue."}`;

  card.innerHTML = `
    <h3>Set up ResumeFit</h3>
    <p class="muted small">Everything stays on this computer.</p>
    <ol>
      ${step(s.resume.exists, 1, "Your resume (PDF)",
        s.resume.exists ? "Uploaded. See how it was read in <b>My resume</b>." : "The PDF you send to employers. Its layout is kept; only a few lines change per job.",
        upload("setup-resume", "application/pdf", s.resume.exists ? "Replace" : "Upload PDF"))}
      ${step(!!s.experience, 2, "Your work history (experience.json)",
        s.experience
          ? `${s.experience.projects} projects and ${s.experience.pull_requests} PRs. Upload a new export any time to update it.`
          : `Your projects, contributions and skills: the evidence every change must be backed by. Export it from <a href="https://github.com/aayushi-nimbly/workstory-ai" target="_blank" rel="noopener">WorkStory AI</a>, or start from <a href="https://github.com/aayushi-nimbly/resumefit/blob/main/examples/sample-experience.json" target="_blank" rel="noopener">the example file</a>.`,
        upload("setup-experience", "application/json,.json", s.experience ? "Replace" : "Upload JSON"))}
      ${step(modelOk, 3, "Local model", modelBody)}
      ${step(indexed, 4, "Search index", indexBody,
        s.experience && !indexed && modelOk ? `<button class="secondary" id="setup-embed">Continue</button>` : "")}
    </ol>
    <div id="setup-error" class="error" hidden></div>`;

  $("#setup-resume").addEventListener("change", (ev) => uploadFile(ev, "/api/resume"));
  $("#setup-experience").addEventListener("change", (ev) => uploadFile(ev, "/api/experience"));
  $("#setup-embed")?.addEventListener("click", async () => {
    await api("/api/embed", { method: "POST" });
    loadStatus();
  });
  // While the index is being built, refresh progress.
  if (s.experience && !indexed && modelOk) indexPoll = setTimeout(loadStatus, 3000);
}

async function uploadFile(ev, url) {
  const file = ev.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const label = ev.target.nextElementSibling;
  label.textContent = "Uploading…";
  try {
    await api(url, { method: "POST", body: form });
    await loadStatus();
  } catch (e) {
    showError($("#setup-error"), e);
    label.textContent = "Try again";
  } finally {
    ev.target.value = "";
  }
}

// ---------- preview modal ----------

function openPreview(src) {
  const modal = $("#modal");
  $("img", modal).src = src;
  modal.hidden = false;
}
$("#modal").addEventListener("click", () => { $("#modal").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#modal").hidden = true; });

// ---------- tailor ----------

let session = null;
let mode = "realistic";

const MODE_HELP = {
  realistic: "Only changes backed by your work history.",
  stretch: "Also adds skills you confirm you have, and rewords more of the resume.",
};

function setMode(value) {
  mode = value;
  $$(".seg").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === value);
    b.setAttribute("aria-checked", String(b.dataset.mode === value));
  });
  $("#mode-help").textContent = MODE_HELP[value];
}
$$(".seg").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
setMode("realistic");

const STEPS = [
  "Reading the job description…",
  "Checking your library for a resume that already fits…",
  "Matching requirements against your experience…",
  "Linking bullets to the projects they describe…",
  "Drafting rewrites and checking them against the evidence…",
];

async function analyse(fresh) {
  const jd = $("#jd").value.trim();
  const error = $("#tailor-error");
  error.hidden = true;
  if (!jd) { showError(error, new Error("Paste a job description or a link first.")); return; }
  $("#analyse").disabled = true;
  $("#tailor-result").hidden = true;
  $("#tailor-loading").hidden = false;
  let step = 0;
  $("#loading-step").textContent = STEPS[0];
  const timer = setInterval(() => {
    step = Math.min(step + 1, STEPS.length - 1);
    $("#loading-step").textContent = STEPS[step];
  }, 6000);
  try {
    session = await api("/api/tailor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jd, fresh: fresh ?? $("#fresh").checked, mode }),
    });
    renderTailor(session);
  } catch (e) {
    showError(error, e);
  } finally {
    clearInterval(timer);
    $("#tailor-loading").hidden = true;
    $("#analyse").disabled = false;
    loadStatus();
  }
}
$("#analyse").addEventListener("click", () => analyse());

function renderTailor(s) {
  $("#tailor-result").hidden = false;
  $("#created-card").innerHTML = "";
  const p = s.profile;
  const reuseEntry = s.reuse?.entry;
  const role = p?.role ?? reuseEntry?.role ?? "This job";
  const company = p?.company ?? reuseEntry?.company;
  const category = p?.category ?? reuseEntry?.category;
  $("#job-header").innerHTML = `
    <h2>${esc(role)}${company ? ` <span class="muted">at ${esc(company)}</span>` : ""}</h2>
    ${category ? `<span class="badge">${esc(category)}</span>` : ""}
    ${p?.seniority ? `<span class="badge grey">${esc(p.seniority)}</span>` : ""}
    <span class="muted small">${s.jd.source === "text" ? "pasted text" : esc(s.jd.source)}</span>`;

  // Reuse
  const reuse = $("#reuse-card");
  reuse.innerHTML = "";
  if (s.reuse) {
    const r = s.reuse, e = r.entry;
    const total = r.shown.length + r.missing.length;
    const why = s.exact
      ? "It was made for this same job description."
      : `It already shows <b>${r.shown.length} of ${total}</b> requirements your experience backs.`;
    const missing = r.missing.length
      ? `<p class="muted">Not shown: ${r.missing.map((m) => `${esc(m.name)} (${m.importance === "required" ? "required" : "nice to have"})`).join(", ")}</p>`
      : "";
    reuse.innerHTML = `
      <div class="card reuse"><div class="reuse-body">
        <div>
          <h3>♻ A saved resume already fits this job</h3>
          <p><b>${esc(e.label)}</b> <span class="badge">${esc(e.category)}</span></p>
          <p>${why}</p>${missing}
          <p class="muted small">No new resume was made. Saved resumes are only reused when your base resume and experience data are unchanged.</p>
          <div class="actions">
            <a class="primary" href="${e.pdf_url}" download>Download PDF</a>
            <button class="secondary" id="fresh-anyway">Make a new one anyway</button>
          </div>
        </div>
        <img class="thumb" src="${cacheBust(e.preview_url)}" alt="Preview">
      </div></div>`;
    $("#fresh-anyway").addEventListener("click", () => analyse(true));
    $(".thumb", reuse).addEventListener("click", (ev) => openPreview(ev.target.src));
  }

  // Requirements
  const shownSet = new Set((s.plan?.already_shown ?? s.reuse?.shown ?? []).map((x) => x.toLowerCase()));
  const reqs = p?.requirements ?? [];
  $("#requirements").innerHTML = reqs.length
    ? `<div class="reqs">${reqs.map((r) => `
        <span class="req ${r.coverage}" title="${esc(r.reason)}${r.projects.length ? " — " + esc(r.projects.join(", ")) : ""}">
          ${shownSet.has(r.name.toLowerCase()) ? '<span class="onres">✓</span>' : ""}
          ${esc(r.name)}${r.importance === "nice_to_have" ? ' <span class="opt">nice to have</span>' : ""}
        </span>`).join("")}</div>`
    : `<p class="muted">${s.exact ? "Same job description as a saved resume; not analysed again." : "No requirements found."}</p>`;

  // Notes
  const notes = [];
  const plan = s.plan;
  if (plan?.gaps.length) notes.push(["No evidence (left out)", esc(plan.gaps.map((g) => g.name).join(", "))]);
  if (plan?.unplaced.length) notes.push(["Backed, but no fitting place", `${esc(plan.unplaced.join(", "))}<div class="muted small">No bullet about that work, no skills row of that kind, or no room.</div>`]);
  if (plan?.rejected.length) notes.push(["Rewrites dropped by the checks", plan.rejected.map((r) => `<div><code>${esc(r.id)}</code> ${esc(r.reason)}</div>`).join("")]);
  const notReused = s.considered.filter((c) => !c.reusable && (!s.reuse || c.entry.id !== s.reuse.entry.id));
  if (notReused.length) notes.push(["Saved resumes not reused", notReused.map((c) => `<div>${esc(c.entry.label)}: ${esc(c.entry.stale ?? `shows ${Math.round(c.score * 100)}% of backed requirements`)}</div>`).join("")]);
  $("#notes").innerHTML = notes.length
    ? notes.map(([t, html]) => `<div class="note"><b>${t}</b>${html}</div>`).join("")
    : `<p class="muted">Nothing to flag.</p>`;
  $("#notes-card").hidden = !p;

  renderPlan(s);
}

// ---------- plan: stretch, editing, preview ----------

const SOURCE_LABEL = {
  evidence: "Backed by your work",
  confirmed: "Confirmed by you",
  edited: "Edited by you",
};

function blockById(id) {
  return (session?.blocks ?? []).find((b) => b.id === id);
}

function renderPlan(s) {
  const plan = s.plan;
  const planCard = $("#plan-card");
  planCard.hidden = !plan && !s.blocks.length;
  $("#preview-area").hidden = true;
  renderStretch(s);
  if (!plan) {
    $("#edits").innerHTML = "";
    $("#budget").textContent = "";
    planCard.hidden = true;
    return;
  }
  $("#budget").textContent = plan.mode === "stretch"
    ? `Stretch mode · suggestions limited to ${plan.budget} bullets`
    : `Realistic mode · suggestions limited to ${plan.budget} bullets, so the resume stays recognisably yours`;
  $("#edits").innerHTML = plan.edits.length
    ? ""
    : `<p class="muted none-yet">No suggested changes${plan.mode === "realistic" ? " backed by your data" : ""}. You can still edit any line below, or save your base resume for this job.</p>`;
  for (const e of plan.edits) addEditCard({
    id: e.id, kind: e.kind, before: e.before, after: e.after, source: e.source,
    requirements: e.requirements, project: e.project, evidence: e.evidence,
  });
  const select = $("#add-line");
  select.innerHTML = `<option value="">+ Edit another line…</option>` + s.blocks
    .filter((b) => b.editable)
    .map((b) => `<option value="${esc(b.id)}">${esc(b.id)} · ${esc(b.where)} — ${esc(b.markup.replace(/\*\*/g, "").slice(0, 70))}…</option>`)
    .join("");
  updateCreate();
}

function addEditCard(e) {
  const edits = $("#edits");
  if ($(`.edit[data-id="${CSS.escape(e.id)}"]`, edits)) return;
  $(".none-yet", edits)?.remove();
  const card = document.createElement("div");
  card.className = "edit";
  card.dataset.id = e.id;
  card.dataset.before = e.before;
  card.dataset.suggested = e.after;
  card.dataset.source = e.source;
  const where = e.kind === "skills" ? "Skills row" : "Bullet";
  const block = blockById(e.id);
  card.innerHTML = `
    <div class="edit-top">
      <input type="checkbox" checked aria-label="Include this change">
      <span class="badge grey">${where} ${esc(e.id)}</span>
      <span class="badge src-${esc(e.source)}">${SOURCE_LABEL[e.source] ?? esc(e.source)}</span>
      ${e.requirements.length ? `<span>shows <b>${e.requirements.map(esc).join(", ")}</b></span>` : ""}
      ${e.project ? `<span class="muted small">· ${esc(e.project)}</span>` : ""}
      ${block ? `<span class="muted small">· ${block.lines} line${block.lines > 1 ? "s" : ""}, must stay ${block.lines}</span>` : ""}
      <button class="remove" title="Remove">×</button>
    </div>
    <div class="diff">
      <span class="k">Before</span><div class="before-view"></div>
      <span class="k">After</span><div class="after-view"></div>
      <span class="k">Edit</span><div><textarea spellcheck="true"></textarea><div class="fit" hidden></div></div>
    </div>
    ${e.evidence?.length ? `<div class="evidence">Evidence: ${e.evidence.slice(0, 3).map(esc).join(" · ")}</div>` : ""}`;
  const area = $("textarea", card);
  area.value = e.after;
  const refresh = () => {
    const d = diffHtml(card.dataset.before, area.value);
    $(".before-view", card).innerHTML = d.before;
    $(".after-view", card).innerHTML = d.after;
    const edited = area.value.trim() !== card.dataset.suggested.trim();
    const badge = $(".badge[class*=src-]", card);
    const source = edited ? "edited" : card.dataset.source;
    badge.className = `badge src-${source}`;
    badge.textContent = SOURCE_LABEL[source];
    $(".fit", card).hidden = true;
  };
  area.addEventListener("input", () => {
    refresh();
    updateCreate();
    $("#preview-area").hidden = true;
  });
  $("input[type=checkbox]", card).addEventListener("change", (ev) => {
    card.classList.toggle("off", !ev.target.checked);
    updateCreate();
  });
  $(".remove", card).addEventListener("click", () => { card.remove(); updateCreate(); });
  refresh();
  edits.appendChild(card);
  updateCreate();
}

$("#add-line").addEventListener("change", (ev) => {
  const block = blockById(ev.target.value);
  ev.target.value = "";
  if (!block) return;
  addEditCard({
    id: block.id, kind: block.kind, before: block.markup, after: block.markup,
    source: "edited", requirements: [], project: null, evidence: [],
  });
  const card = $(`.edit[data-id="${CSS.escape(block.id)}"]`);
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  $("textarea", card).focus();
});

function currentChanges() {
  return $$("#edits .edit")
    .filter((card) => $("input[type=checkbox]", card).checked)
    .map((card) => ({ id: card.dataset.id, text: $("textarea", card).value.trim() }))
    .filter((c) => c.text && c.text !== $(`.edit[data-id="${CSS.escape(c.id)}"]`).dataset.before);
}

function updateCreate() {
  const n = currentChanges().length;
  $("#create").textContent = n ? `Save & download (${n} change${n > 1 ? "s" : ""})` : "Save base resume for this job";
}

function showFitProblems(problems) {
  for (const card of $$("#edits .edit")) {
    const why = problems[card.dataset.id];
    const box = $(".fit", card);
    box.hidden = !why;
    box.textContent = why ? `Doesn't fit: ${why}` : "";
  }
}

$("#preview").addEventListener("click", async () => {
  if (!session) return;
  const button = $("#preview");
  button.disabled = true;
  button.textContent = "Rendering…";
  try {
    const result = await api(`/api/tailor/${session.id}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ changes: currentChanges() }),
    });
    showFitProblems(result.problems);
    if (result.preview_url) {
      $("#draft").src = cacheBust(result.preview_url);
      $("#preview-area").hidden = false;
      $("#preview-area").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (e) {
    showError($("#tailor-error"), e);
  } finally {
    button.disabled = false;
    button.textContent = "Preview";
  }
});
$("#draft").addEventListener("click", (ev) => openPreview(ev.target.src));

// ---------- stretch mode ----------

function renderStretch(s) {
  const card = $("#stretch-card");
  const plan = s.plan;
  if (!plan || !s.profile) { card.hidden = true; return; }
  const candidates = [
    ...plan.unplaced.filter((name) => !plan.confirmed.includes(name)).map((name) => ({ name, backed: !(name in (plan.why_unplaced ?? {})) || session?.profile?.requirements.some((r) => r.name === name && r.coverage !== "none") })),
    ...plan.gaps.map((g) => ({ name: g.name, backed: false, importance: g.importance })),
  ];
  if (plan.mode !== "stretch") {
    card.hidden = !candidates.length;
    card.innerHTML = `<div class="hint">
      <div><b>${candidates.length} requirement${candidates.length === 1 ? "" : "s"} not on your resume</b>
      <div class="muted small">${candidates.map((c) => esc(c.name)).join(", ")}. If you have some of these, Stretch mode lets you add them.</div></div>
      <button class="secondary" id="to-stretch">Switch to Stretch</button></div>`;
    $("#to-stretch")?.addEventListener("click", () => replan([]));
    return;
  }
  card.hidden = false;
  const bullets = s.blocks.filter((b) => b.kind === "bullet" && b.editable);
  const options = `<option value="">Skills section only</option>` + bullets
    .map((b) => `<option value="${esc(b.id)}">Also in ${esc(b.id)}: ${esc(b.markup.replace(/\*\*/g, "").slice(0, 50))}…</option>`).join("");
  const confirmed = plan.confirmed.map((name) => ({ name, backed: true, done: true }));
  const rows = [...confirmed, ...candidates];
  card.innerHTML = `
    <h3>Skills you have that your data doesn't show</h3>
    <p class="muted small">Tick only what you can talk about in an interview. Ticked skills go into the matching skills row, and into a bullet if you pick one (your note is used as the evidence, so say where you used it). They're marked “Confirmed by you”.</p>
    ${rows.length ? rows.map((c, i) => `
      <div class="have" data-name="${esc(c.name)}">
        <input type="checkbox" id="have-${i}" ${c.done || c.backed ? "checked" : ""}>
        <label for="have-${i}"><b>${esc(c.name)}</b><div class="muted small">${esc(haveStatus(c, plan))}</div></label>
        <input type="text" placeholder="Where you used it (e.g. 'side project, 2024: deployed with Helm')">
        <select>${options}</select>
      </div>`).join("") : `<p class="muted">Nothing missing: the resume already shows everything this job asks for that we could find.</p>`}
    ${rows.length ? `<div class="row end"><button class="primary" id="apply-stretch">Update changes</button></div>` : ""}`;
  $("#apply-stretch")?.addEventListener("click", () => {
    const picked = $$("#stretch-card .have")
      .filter((row) => $("input[type=checkbox]", row).checked)
      .map((row) => ({
        name: row.dataset.name,
        note: $("input[type=text]", row).value.trim(),
        bullet: $("select", row).value || null,
      }));
    replan(picked);
  });
}

function haveStatus(c, plan) {
  if (c.done) return "✓ added";
  const why = plan.why_unplaced?.[c.name];
  if (why) return `not added: ${why}`;
  const req = session?.profile?.requirements.find((r) => r.name === c.name);
  if (req?.coverage !== "none" && req?.reason?.startsWith("Implied")) return "implied by your work";
  if (c.backed) return "backed by your work · no place found yet";
  return c.importance === "nice_to_have" ? "nice to have · not in your data" : "not in your data";
}

async function replan(confirmed) {
  if (!session) return;
  const error = $("#tailor-error");
  error.hidden = true;
  $("#tailor-loading").hidden = false;
  $("#loading-step").textContent = confirmed.length ? "Adding the skills you confirmed…" : "Planning in Stretch mode…";
  $("#tailor-loading").scrollIntoView({ behavior: "smooth", block: "center" });
  try {
    session = await api(`/api/tailor/${session.id}/replan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "stretch", confirmed }),
    });
    setMode("stretch");
    renderTailor(session);
  } catch (e) {
    showError(error, e);
  } finally {
    $("#tailor-loading").hidden = true;
  }
}

// ---------- save ----------

$("#create").addEventListener("click", async () => {
  if (!session) return;
  const button = $("#create");
  button.disabled = true;
  button.textContent = "Writing and verifying the PDF…";
  try {
    const done = await api(`/api/tailor/${session.id}/finish`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ changes: currentChanges() }),
    });
    const e = done.entry;
    $("#plan-card").hidden = true;
    $("#stretch-card").hidden = true;
    $("#created-card").innerHTML = `
      <div class="card result"><div class="result-body">
        <div>
          <h3>✓ Resume saved to your library</h3>
          <p><b>${esc(e.label)}</b> <span class="badge">${esc(e.category)}</span></p>
          <p>Requirements your experience backs that the resume shows:</p>
          <p><span class="stat">${done.shown_before.length} → ${done.shown_after.length}</span> <span class="muted">of ${done.backed.length}</span></p>
          <p class="muted small">Verified: nothing outside the changed lines moved, and the text layer (what ATS systems read) matches. Highlights are only in the preview.</p>
          <div class="actions">
            <a class="primary" href="${e.pdf_url}" download>Download PDF</a>
            <button class="secondary" id="go-library">Open library</button>
          </div>
        </div>
        <img class="thumb" src="${cacheBust(e.preview_url)}" alt="Preview with changes highlighted">
      </div></div>`;
    $("#go-library").addEventListener("click", () => showTab("library"));
    $("#created-card .thumb").addEventListener("click", (ev) => openPreview(ev.target.src));
    // Start the download straight away.
    const link = document.createElement("a");
    link.href = e.pdf_url;
    link.download = "";
    document.body.appendChild(link);
    link.click();
    link.remove();
    session = null;
  } catch (err) {
    if (err.details?.errors) {
      const problems = {};
      for (const line of err.details.errors) {
        const [id, ...why] = line.split(": ");
        problems[id] = why.join(": ");
      }
      showFitProblems(problems);
    }
    showError($("#tailor-error"), err);
  } finally {
    button.disabled = false;
    updateCreate();
  }
});

// ---------- library ----------

let libraryFilter = null;
let selectedEntry = null;

async function loadLibrary() {
  const list = $("#library-list");
  let entries;
  try {
    entries = await api("/api/library");
  } catch (e) {
    list.innerHTML = `<div class="error">${esc(e.message)}</div>`;
    return;
  }
  const categories = [...new Set(entries.map((e) => e.category))].sort();
  if (libraryFilter && !categories.includes(libraryFilter)) libraryFilter = null;
  $("#category-filter").innerHTML = entries.length
    ? [`<button class="chip ${libraryFilter ? "" : "active"}" data-cat="">All (${entries.length})</button>`,
       ...categories.map((c) => `<button class="chip ${libraryFilter === c ? "active" : ""}" data-cat="${esc(c)}">${esc(c)} (${entries.filter((e) => e.category === c).length})</button>`)].join("")
    : "";
  $$("#category-filter .chip").forEach((chip) => chip.addEventListener("click", () => {
    libraryFilter = chip.dataset.cat || null;
    loadLibrary();
  }));
  if (!entries.length) {
    list.innerHTML = `<div class="card empty">No resumes yet. Tailor one in the <b>Tailor</b> tab and it will be saved here, grouped by role category.</div>`;
    $("#library-detail").hidden = true;
    return;
  }
  const shown = entries.filter((e) => !libraryFilter || e.category === libraryFilter);
  const groups = {};
  for (const e of shown) (groups[e.category] ??= []).push(e);
  list.innerHTML = Object.keys(groups).sort().map((cat) => `
    <div class="group"><h4>${esc(cat)}</h4>
      ${groups[cat].map((e) => `
        <button class="item ${selectedEntry === e.id ? "selected" : ""}" data-id="${esc(e.id)}">
          <img src="${cacheBust(e.preview_url)}&highlight=false" alt="" loading="lazy">
          <div>
            <div class="t">${esc(e.role)}${e.company ? ` · ${esc(e.company)}` : ""}</div>
            <div class="muted small">${esc(e.created_at.slice(0, 10))} · ${e.edits} change${e.edits === 1 ? "" : "s"}</div>
            ${e.stale ? `<span class="badge warn" title="${esc(e.stale)}">outdated, won't be reused</span>` : ""}
          </div>
        </button>`).join("")}
    </div>`).join("");
  $$("#library-list .item").forEach((item) => item.addEventListener("click", () => showEntry(item.dataset.id)));
  if (selectedEntry && shown.some((e) => e.id === selectedEntry)) showEntry(selectedEntry);
  else $("#library-detail").hidden = true;
}

async function showEntry(id) {
  selectedEntry = id;
  $$("#library-list .item").forEach((i) => i.classList.toggle("selected", i.dataset.id === id));
  const panel = $("#library-detail");
  let e;
  try {
    e = await api(`/api/library/${encodeURIComponent(id)}`);
  } catch (err) {
    panel.innerHTML = `<div class="error">${esc(err.message)}</div>`;
    panel.hidden = false;
    return;
  }
  const changes = e.changes.length
    ? e.changes.map((c) => {
        const d = diffHtml(c.before, c.after);
        const source = c.source ?? "evidence";
        return `<div class="change"><div class="small muted"><code>${esc(c.bullet)}</code> <span class="badge src-${esc(source)}">${SOURCE_LABEL[source] ?? esc(source)}</span>${c.requirements.length ? ` · shows ${c.requirements.map(esc).join(", ")}` : ""}</div>
          <div class="diff"><span class="k">Before</span><div>${d.before}</div><span class="k">After</span><div>${d.after}</div></div></div>`;
      }).join("")
    : `<p class="muted">No changes: your base resume already fit this job.</p>`;
  const backed = e.requirements.filter((r) => r.coverage !== "none").map((r) => r.name);
  const gaps = e.requirements.filter((r) => r.coverage === "none").map((r) => r.name);
  panel.innerHTML = `
    <h3>${esc(e.label)}</h3>
    <p><span class="badge">${esc(e.category)}</span> ${e.stale ? `<span class="badge warn">${esc(e.stale)}</span>` : ""}</p>
    <img class="thumb" src="${cacheBust(e.preview_url)}" alt="Preview with changes highlighted">
    <div class="actions">
      <a class="primary" href="${e.pdf_url}" download>Download PDF</a>
      <button class="secondary danger" id="delete-entry">Delete</button>
    </div>
    <h3 style="margin-top:18px">Changes</h3>${changes}
    <h3 style="margin-top:18px">Job</h3>
    <p class="small"><b>Backed:</b> ${backed.map(esc).join(", ") || "none"}</p>
    <p class="small"><b>No evidence:</b> ${gaps.map(esc).join(", ") || "none"}</p>
    <p class="small muted">Source: ${e.jd_source === "text" ? "pasted text" : `<a href="${esc(e.jd_source)}" target="_blank" rel="noopener">${esc(e.jd_source)}</a>`}</p>`;
  panel.hidden = false;
  $(".thumb", panel).addEventListener("click", (ev) => openPreview(ev.target.src));
  $("#delete-entry").addEventListener("click", async () => {
    if (!confirm(`Delete "${e.label}" from the library? The PDF is removed too.`)) return;
    await api(`/api/library/${encodeURIComponent(e.id)}`, { method: "DELETE" });
    selectedEntry = null;
    loadLibrary();
  });
}

// ---------- my resume ----------

async function loadResume() {
  const error = $("#resume-error");
  error.hidden = true;
  let r;
  try {
    r = await api("/api/resume");
  } catch (e) {
    const missing = e.message.startsWith("No base resume");
    if (!missing) showError(error, e);
    $("#resume-empty").hidden = !missing;
    $("#resume-upload-label").textContent = "Upload your resume (PDF)…";
    $("#resume-path").textContent = "";
    $("#resume-preview").hidden = true;
    $("#fonts").innerHTML = `<p class="muted">Upload your resume first.</p>`;
    $("#structure").innerHTML = "";
    return;
  }
  $("#resume-empty").hidden = true;
  $("#resume-upload-label").textContent = "Replace with another PDF…";
  $("#resume-preview").hidden = false;
  $("#resume-preview").src = cacheBust("/api/resume/preview.png");
  $("#resume-path").textContent = `${r.path} · ${r.pages} page${r.pages > 1 ? "s" : ""} · body text ${r.body_size} pt`;
  $("#fonts").innerHTML = r.fonts.map((f) => `
      <div class="font"><span>${f.usable ? "✓" : "✗"} ${esc(f.style)}</span>
      <span class="muted">${esc(f.source)} ${Object.entries(f.location).map(([k, v]) => `${k}=${v}`).join(" ")} · ±${f.mean_error} pt</span></div>`).join("")
    + r.unmatched_fonts.map((f) => `<div class="font"><span>✗ ${esc(f.style)}</span><span class="muted">${esc(f.reason)}</span></div>`).join("")
    + (r.unmatched_fonts.length ? `<p class="small muted">Text in these styles can't be edited until the font is available.</p>
        <button class="secondary" id="fetch-fonts">Download missing fonts (Google Fonts)</button>
        <p class="small muted">Not on Google Fonts? Copy the font files into <code>data/fonts</code> and reload.</p>` : "");
  $("#fetch-fonts")?.addEventListener("click", async (ev) => {
    ev.target.disabled = true;
    ev.target.textContent = "Downloading…";
    try {
      const result = await api("/api/resume/fonts", { method: "POST" });
      if (result.not_found.length) showError(error, new Error(`Not on Google Fonts: ${result.not_found.join(", ")}. Copy the font files into data/fonts.`));
      await loadResume();
    } catch (e) {
      showError(error, e);
      ev.target.disabled = false;
    }
  });
  $("#structure").innerHTML = r.sections.map((s) => `
    <div class="sec"><h4>${esc(s.title)}</h4>
      ${s.skills.map((k) => `<div class="blk"><code>${esc(k.id)}</code><div><b>${esc(k.label)}:</b> ${k.values.map(esc).join(", ")}</div></div>`).join("")}
      ${s.entries.map((e) => `
        ${e.title ? `<div class="small muted" style="margin-top:8px">${esc(e.title)}</div>` : ""}
        ${e.bullets.map((b) => `<div class="blk"><code>${esc(b.id)}</code><div>${markup(b.markup)}${b.editable ? "" : ' <span class="badge warn">not editable</span>'}</div></div>`).join("")}`).join("")}
    </div>`).join("");
}

$("#resume-file").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    await api("/api/resume", { method: "POST", body: form });
    await loadResume();
    loadStatus();
  } catch (e) {
    showError($("#resume-error"), e);
  } finally {
    ev.target.value = "";
  }
});

loadStatus();
