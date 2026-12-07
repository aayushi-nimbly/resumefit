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

function diffWords(a, b) {
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i][j] = a[i].w === b[j].w ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const ops = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i].w === b[j].w) { ops.push(["=", a[i], b[j]]); i++; j++; }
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
      body: JSON.stringify({ jd, fresh: fresh ?? $("#fresh").checked }),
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

  // Plan
  const planCard = $("#plan-card");
  planCard.hidden = !plan;
  if (plan) {
    $("#budget").textContent = `at most ${plan.budget} bullet changes, so the resume stays recognisably yours`;
    const edits = $("#edits");
    if (!plan.edits.length) {
      edits.innerHTML = `<p class="muted">No changes needed or possible. Creating the resume saves your base resume for this job, so it can be reused later.</p>`;
    } else {
      edits.innerHTML = plan.edits.map((e) => {
        const d = diffHtml(e.before, e.after);
        const where = e.kind === "skills" ? "Skills row" : "Bullet";
        return `
          <div class="edit" data-index="${e.index}">
            <div class="edit-top">
              <input type="checkbox" checked aria-label="Keep this change">
              <span class="badge grey">${where} ${esc(e.id)}</span>
              <span>shows <b>${e.requirements.map(esc).join(", ")}</b></span>
              ${e.project ? `<span class="muted small">· ${esc(e.project)}</span>` : ""}
            </div>
            <div class="diff">
              <span class="k">Before</span><div>${d.before}</div>
              <span class="k">After</span><div>${d.after}</div>
            </div>
            <div class="evidence">Evidence: ${e.evidence.slice(0, 3).map(esc).join(" · ")}</div>
          </div>`;
      }).join("");
      $$(".edit input", edits).forEach((box) => box.addEventListener("change", () => {
        box.closest(".edit").classList.toggle("off", !box.checked);
        updateCreate();
      }));
    }
    updateCreate();
  }
}

function updateCreate() {
  const n = $$("#edits .edit input:checked").length;
  $("#create").textContent = n ? `Create resume with ${n} change${n > 1 ? "s" : ""}` : "Save base resume for this job";
}

$("#create").addEventListener("click", async () => {
  if (!session) return;
  const accepted = $$("#edits .edit").filter((el) => $("input", el).checked).map((el) => Number(el.dataset.index));
  const button = $("#create");
  button.disabled = true;
  button.textContent = "Writing and verifying the PDF…";
  try {
    const done = await api(`/api/tailor/${session.id}/finish`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ accepted }),
    });
    const e = done.entry;
    $("#plan-card").hidden = true;
    $("#created-card").innerHTML = `
      <div class="card result"><div class="result-body">
        <div>
          <h3>✓ Resume created and saved to your library</h3>
          <p><b>${esc(e.label)}</b> <span class="badge">${esc(e.category)}</span></p>
          <p>Requirements your experience backs that the resume shows:</p>
          <p><span class="stat">${done.shown_before.length} → ${done.shown_after.length}</span> <span class="muted">of ${done.backed.length}</span></p>
          <p class="muted small">Verified: nothing outside the changed lines moved, and the text layer (what ATS systems read) matches. Changes are highlighted in the preview only.</p>
          <div class="actions">
            <a class="primary" href="${e.pdf_url}" download>Download PDF</a>
            <button class="secondary" id="go-library">Open library</button>
          </div>
        </div>
        <img class="thumb" src="${cacheBust(e.preview_url)}" alt="Preview with changes highlighted">
      </div></div>`;
    $("#go-library").addEventListener("click", () => showTab("library"));
    $("#created-card .thumb").addEventListener("click", (ev) => openPreview(ev.target.src));
    session = null;
  } catch (err) {
    showError($("#tailor-error"), err);
    window.scrollTo({ top: 0, behavior: "smooth" });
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
        return `<div class="change"><div class="small muted"><code>${esc(c.bullet)}</code> · shows ${c.requirements.map(esc).join(", ")}</div>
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
