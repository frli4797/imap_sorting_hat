import { accountApi } from "./account-api.js";

const percent = value => value == null ? "Unavailable" : (100 * value).toFixed(2) + "%";
const number = value => value?.toLocaleString() ?? "Unavailable";

/** Build report content using text nodes even for mailbox names. */
function add(parent, tag, text = "", style = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = style;
  parent.append(element);
  return element;
}

/** Keep secondary evidence attached to its own destination. */
function evidence(parent, name, row) {
  const details = add(parent, "details");
  add(details, "summary", name);
  if (row.eligible != null) {
    add(details, "p", `${row.eligible} eligible · ${number(row.groups)} distinct inputs · ${number(row.missing_vectors)} missing vectors`);
  }
  if (row.reason) {
    add(parent, "small", "Deferred · " + row.reason.replaceAll("_", " "), "attention");
    return;
  }
  if (row.base_fit != null) {
    add(details, "p", `Fit · ${row.base_fit} base, ${number(row.indexed_supplements)} indexed and ${number(row.retained_supplements)} retained supplements`);
  }
  add(details, "p", `Top choice · ${row.predicted} predicted here, ${row.correct} correct`);
  const c = row.confidence;
  if (c) {
    add(details, "p", `Confident · ${c.accepted} predicted here, ${c.correct} correct, ${c.errors} errors. Confident and correct for ${percent(c.correct_share)} of actual examples.`);
  }
  const missed = row.held_out - row.correct;
  const issues = [];
  if (missed) issues.push(`${missed} missed by top choice`);
  if (c?.errors) issues.push(`${c.errors} confident ${c.errors === 1 ? "error" : "errors"}`);
  if (issues.length) add(parent, "small", issues.join(" · "), "attention");
}

/** Sort on unrounded values, keeping missing metrics last and ties in folder order. */
function comparison(panel, folders) {
  const columns = [
    ["Folder", row => row.name], ["Fit", row => row.fit], ["Holdout", row => row.held_out],
    ["Precision", row => row.precision], ["Recall", row => row.recall],
    ["Confident precision", row => row.confidence?.precision], ["Coverage", row => row.confidence?.coverage],
  ];
  const entries = Object.entries(folders).map(([name, row]) => ({ name, ...row }));
  const header = add(panel, "div", "", "report-tools");
  add(header, "h2", "Folder comparison");
  const sort = add(header, "select");
  sort.setAttribute("aria-label", "Sort folders by");
  columns.forEach(([label], index) => sort.add(new Option(label, index)));
  const direction = add(header, "button");
  direction.type = "button";
  const table = add(panel, "table");
  table.setAttribute("aria-label", "Held-out results by folder");
  const headings = table.createTHead().insertRow();
  const body = table.createTBody();
  let ascending = true;

  function arrange() {
    const index = sort.selectedIndex;
    const value = columns[index][1];
    direction.textContent = ascending ? "↑ Ascending" : "↓ Descending";
    for (const [i, th] of Array.from(headings.cells).entries()) {
      if (i === index) th.setAttribute("aria-sort", ascending ? "ascending" : "descending");
      else th.removeAttribute("aria-sort");
    }
    entries.sort((a, b) => {
      const x = value(a), y = value(b);
      if ((x == null) !== (y == null)) return x == null ? 1 : -1;
      const delta = index === 0 ? x.localeCompare(y) : x - y;
      return delta * (ascending ? 1 : -1) || a.name.localeCompare(b.name);
    });
    body.replaceChildren(...entries.map(row => row.element));
  }

  columns.forEach(([label], index) => {
    const th = add(headings, "th");
    th.scope = "col";
    const button = add(th, "button", label, "link-button");
    button.setAttribute("aria-label", label);
    button.addEventListener("click", () => {
      ascending = sort.selectedIndex !== index || !ascending;
      sort.selectedIndex = index;
      arrange();
    });
  });
  for (const row of entries) {
    row.element = body.insertRow();
    if (row.reason) row.element.className = "deferred";
    const name = add(row.element, "th");
    name.scope = "row";
    evidence(name, row.name, row);
    for (const [i, [label, read]] of columns.entries()) {
      if (!i) continue;
      const cell = row.element.insertCell();
      add(cell, "span", label);
      const value = read(row);
      add(cell, "strong", value == null ? "—" : i < 3 ? number(value) : percent(value));
    }
  }
  sort.onchange = () => { ascending = true; arrange(); };
  direction.onclick = () => { ascending = !ascending; arrange(); };
  arrange();
}

/** Show offline estimates separately from live results and trainer diagnostics. */
function showReport(panel, result) {
  const c = result.confidence;
  const summary = add(panel, "dl", "", "report-summary");
  function metric(label, value, note, attention = false) {
    const card = add(summary, "div");
    add(card, "dt", label);
    const content = add(card, "dd", value, value === "Unavailable" ? "no-estimate" : "");
    add(content, "small", note, attention ? "attention" : "");
  }
  metric("Top choice accuracy", percent(result.accuracy), `${number(result.held_out)} held out`);
  for (const [label, value, goal] of [["Confident precision", c?.precision, .98], ["Coverage", c?.coverage, .6]]) {
    const below = value < goal;
    metric(label, percent(value), value == null ? "No estimate" :
      `${below ? "Below" : "Meets"} ${goal * 100}% goal`, value != null && below);
  }
  metric("Training examples", number(result.fit), "Used to fit the model");
  const guide = add(panel, "details", "", "report-guide");
  add(guide, "summary", "How to read these results");
  add(guide, "p", "Identical inputs stay together. Holdout counts actual labels kept out of training. Some labels are inferred. Goals guide improvement only.");
  add(guide, "p", "Precision measures how often predictions were correct. Recall measures how often the top choice found the actual folder. A dash means unavailable.");
  add(guide, "p", "Confident precision counts only predictions that passed both thresholds. Coverage counts the share of actual examples that passed, including errors.");
  if (c) {
    add(guide, "p", `Trainer score > ${c.probability}, gap ≥ ${c.gap}. Live settings may differ. ${c.accepted} confident · ${c.correct} correct · ${c.errors} errors · ${percent(c.correct_share)} confident and correct overall.`);
  }
  const sources = Object.entries(result.eligible_by_source).map(([name, count]) => `${count} ${name.replaceAll("_", " ")}`);
  if (sources.length) add(guide, "p", "Eligible including deferred folders · " + sources.join(" · "));
  add(guide, "p", "Evaluation method · " + (result.evaluation_method || "Unavailable"));
  comparison(panel, result.folders);
}

/** Temporarily cover the active view, preserving Preview and the settings form in place. */
export function createModelReport(onSessionExpired) {
  const panel = document.querySelector("#model-report");
  const content = document.querySelector("#report-content");
  const status = document.querySelector("#report-status");
  const back = document.querySelector("#leave-report");
  const direct = document.querySelector("#preview-report");
  const settings = document.querySelector("#view-report");
  let account, revision, request, origin, scroll;

  function reset() {
    request?.abort();
    request = null;
    panel.hidden = true;
    document.body.classList.remove("report-open");
    status.textContent = "";
    content.replaceChildren();
  }

  function configure(snapshot) {
    reset();
    direct.hidden = !snapshot.imported;
    revision = snapshot.revision;
  }

  /** Only the local settings GET identifies imported accounts. Never start discovery. */
  async function select(id) {
    reset();
    account = id;
    direct.hidden = true;
    if (!id) return;
    const controller = request = new AbortController();
    try {
      const response = await accountApi.imap(id, "", "GET", null, controller.signal);
      if (request !== controller) return;
      if (response.status === 401) return onSessionExpired();
      if (!response.ok) return;
      const snapshot = await response.json();
      if (request === controller) configure(snapshot);
    } catch {
      // Preview remains available if settings cannot be read.
    }
  }

  async function open(event) {
    const fromPreview = event.currentTarget === direct;
    origin = fromPreview && document.activeElement.closest("#preview") ? document.activeElement : event.currentTarget;
    scroll = window.scrollY;
    back.textContent = fromPreview ? "Back to Preview" : "Back to Account details";
    document.body.classList.add("report-open");
    panel.hidden = false;
    window.scrollTo(0, 0);
    back.focus();
    status.textContent = "Reading model report…";
    const controller = request = new AbortController();
    try {
      const response = await accountApi.modelReport(account, controller.signal);
      if (request !== controller) return;
      if (response.status === 401) return onSessionExpired();
      const result = await response.json();
      if (request !== controller) return;
      if (!response.ok || result.revision !== revision) {
        status.textContent = "Report unavailable. Reload the account to check saved settings.";
      } else if (result.status === "published") {
        const date = new Date(result.published_at * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
        status.textContent = `Published ${date} · Offline holdout evaluation. These results do not measure live moves.`;
        showReport(content, result);
      } else {
        const messages = {
          awaiting_folder_discovery: "Waiting for folder discovery.",
          no_compatible_model: "No compatible model is available.",
        };
        status.textContent = messages[result.status] || "Model report unavailable.";
      }
    } catch {
      if (request === controller) status.textContent = "Model report unavailable.";
    }
  }

  direct.onclick = settings.onclick = open;
  back.onclick = () => {
    reset();
    (origin.isConnected && !origin.disabled ? origin : direct).focus({ preventScroll: true });
    window.scrollTo(0, scroll);
  };
  return { select, configure };
}
