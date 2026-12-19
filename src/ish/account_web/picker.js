const statusLine = document.querySelector("#status");
const signIn = document.querySelector("#sign-in");
const credential = document.querySelector("#credential");
const signInButton = signIn.querySelector("button");
const accountSection = document.querySelector("#accounts");
const account = document.querySelector("#account");
const details = document.querySelector("#details");
const displayName = document.querySelector("#display-name");
const accountId = document.querySelector("#account-id");
const signOut = document.querySelector("#sign-out");
const preview = document.querySelector("#preview");
const previewButton = document.querySelector("#preview-button");
const previewStatus = document.querySelector("#preview-status");
const previewResults = document.querySelector("#preview-results");
const inbox = document.querySelector("#inbox");
const filterPanel = document.querySelector("#preview-filters");
const filterButtons = [...filterPanel.querySelectorAll("button[data-filter]")];
const filterEmpty = document.querySelector("#filter-empty");
const selectedCount = document.querySelector("#selected-count");
const clearSelection = document.querySelector("#clear-selection");
const reviewMoves = document.querySelector("#review-moves");
const recoverMoves = document.querySelector("#recover-moves");
const moveStatus = document.querySelector("#move-status");
const moveResults = document.querySelector("#move-results");
const confirmMoves = document.querySelector("#confirm-moves");
const confirmCount = document.querySelector("#confirm-count");
const confirmList = document.querySelector("#confirm-list");
const cancelMoves = document.querySelector("#cancel-moves");
const applyMoves = document.querySelector("#apply-moves");
let latestPreview = null;
let confirmation = null;
let selection = null;
let pendingPreview = null;
const selectedProposals = new Set();

const imapSettings = createImapSettings({
  onSessionExpired: () => showSignIn("Your session expired. Sign in again."),
  onSave: () => {
    clearPreview();
    preview.hidden = false;
    previewStatus.textContent = "Settings changed. Run a new preview.";
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(selection.id));
  },
});

const reasons = {
  confident: "Confident",
  low_confidence: "Low confidence",
  ambiguous: "Top choices too close",
  disallowed_destination: "Destination unavailable",
  same_folder: "Same source and destination",
  message_unavailable: "Message unavailable",
};
const receivedTime = new Intl.DateTimeFormat(undefined, {
  year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short",
});
const shortTime = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const shortDate = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });

function clearPreview() {
  pendingPreview?.abort();
  pendingPreview = null;
  preview.hidden = true;
  previewButton.disabled = false;
  previewButton.textContent = "Preview sorting";
  previewStatus.classList.remove("sr-only");
  previewStatus.textContent = "";
  resetInbox();
  recoverMoves.hidden = true;
  recoverMoves.disabled = false;
  moveStatus.textContent = "";
  moveResults.replaceChildren();
}

function showSignIn(message = "") {
  imapSettings.select(null);
  selection = null;
  clearPreview();
  account.replaceChildren();
  accountSection.hidden = true;
  details.hidden = true;
  displayName.textContent = "";
  accountId.textContent = "";
  signIn.hidden = false;
  statusLine.textContent = message;
  credential.focus();
}

async function loadAccounts() {
  const response = await fetch("/v1/accounts");
  if (response.status === 401) {
    showSignIn();
    return;
  }
  if (!response.ok) throw new Error("Could not load accounts.");
  const accounts = await response.json();
  selection = null;
  clearPreview();
  signIn.hidden = true;
  accountSection.hidden = false;
  details.hidden = true;
  account.replaceChildren(new Option("Choose an account", ""));
  account.disabled = accounts.length === 0;
  statusLine.textContent = accounts.length ? "" : "No mail accounts are registered.";
  const names = new Map();
  for (const { display_name: name } of accounts) names.set(name, (names.get(name) || 0) + 1);
  for (const summary of accounts) {
    const label = names.get(summary.display_name) > 1
      ? `${summary.display_name} · ${summary.id}`
      : summary.display_name;
    account.add(new Option(label, summary.id));
  }
}

signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = credential.value.trim();
  credential.value = "";
  signInButton.disabled = true;
  try {
    const response = await fetch("/session", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    });
    if (response.status === 401) {
      showSignIn("The account credential is invalid.");
      return;
    }
    if (!response.ok) throw new Error("Could not sign in.");
    await loadAccounts();
    if (!account.disabled) account.focus();
  } catch {
    showSignIn("Could not sign in. Try again.");
  } finally {
    signInButton.disabled = false;
  }
});

account.addEventListener("change", async () => {
  const selected = account.value;
  const requested = { id: selected };
  selection = requested;
  imapSettings.select(null);
  clearPreview();
  details.hidden = true;
  statusLine.textContent = "";
  if (!selected) return;

  try {
    const response = await fetch(`/v1/accounts/${encodeURIComponent(selected)}`);
    if (selection !== requested) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (!response.ok) throw new Error("Could not load this account.");
    const summary = await response.json();
    if (selection !== requested) return;
    displayName.textContent = summary.display_name;
    accountId.textContent = summary.id;
    details.hidden = false;
    imapSettings.select(summary.id);
    preview.hidden = false;
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(selected));
  } catch {
    if (selection === requested) statusLine.textContent = "Could not load this account.";
  }
});

previewButton.addEventListener("click", async () => {
  if (!selection?.id) return;
  const selected = selection.id;
  const controller = new AbortController();
  pendingPreview = controller;
  previewButton.disabled = true;
  previewStatus.classList.remove("sr-only");
  previewStatus.textContent = "Running read-only preview…";
  resetInbox();
  try {
    const response = await fetch(`/v1/accounts/${encodeURIComponent(selected)}/sorting-preview?include_review=true`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: controller.signal,
    });
    if (pendingPreview !== controller) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    const result = await response.json();
    if (pendingPreview !== controller) return;
    if (!response.ok) {
      previewStatus.textContent = result.error || "Could not run the sorting preview.";
      return;
    }
    if (result.account_id !== selected) throw new Error("Unexpected preview account.");
    latestPreview = result;
    previewButton.textContent = "Refresh preview";
    const { examined, proposed, skipped } = result.counts;
    const summary = examined
      ? `${examined} examined · ${proposed} proposed · ${skipped} skipped.`
      : "No unread messages found in the preview.";
    previewStatus.textContent = summary + (result.limit_reached ? " A preview limit was reached." : "");
    previewStatus.classList.toggle("sr-only", Boolean(examined && !result.limit_reached));
    previewResults.replaceChildren(...result.decisions.map(messageRow));
    for (const button of filterButtons) {
      const label = { all: "All", proposed: "Proposed", skipped: "Skipped" }[button.dataset.filter];
      const count = { all: examined, proposed, skipped }[button.dataset.filter];
      button.textContent = `${label} (${count})`;
    }
    inbox.hidden = filterPanel.hidden = !result.decisions.length;
  } catch {
    if (pendingPreview === controller) {
      resetInbox();
      previewStatus.classList.remove("sr-only");
      previewStatus.textContent = "Could not run the sorting preview.";
    }
  } finally {
    if (pendingPreview === controller) {
      pendingPreview = null;
      previewButton.disabled = false;
    }
  }
});

function operationStorageKey(id) {
  return `ish-move-operation:${id}`;
}

function messageLine(tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function messageDetails(title, text) {
  const details = document.createElement("details");
  const content = messageLine("p", text);
  content.dir = "auto";
  details.append(messageLine("summary", title), content);
  return details;
}

function messageContext(item, date) {
  const review = item.review || {};
  const context = document.createElement("div");
  const sender = messageLine("p", review.sender || "Sender unavailable");
  sender.dir = "auto";
  context.append(
    sender,
    messageLine("p", `Received: ${date ? receivedTime.format(date) : "time unavailable"}`),
  );
  return context;
}

function messageExcerpt(item) {
  const excerpt = messageLine("p", item.review?.excerpt || "Excerpt unavailable", "full-excerpt");
  excerpt.dir = "auto";
  return excerpt;
}

function messageDate(item) {
  const date = new Date(item.review?.received_at || "");
  return Number.isNaN(date.getTime()) ? null : date;
}

function confidenceText(item) {
  return Number.isFinite(item.confidence) ? `${Math.round(item.confidence * 100)}%` : "Unavailable";
}

function messageRow(item, index) {
  const row = document.createElement("li");
  const line = document.createElement("div");
  line.className = "inbox-line";
  row.className = item.proposal_id ? "inbox-row" : "inbox-row skipped";
  row.dataset.result = item.proposal_id ? "proposed" : "skipped";
  const review = item.review || {};
  const subject = review.subject || "(No subject)";
  const sender = review.sender || "Sender unavailable";
  const address = sender.match(/^(.+?)\s*<([^<>]+)>$/);
  const date = messageDate(item);

  const selectionCell = document.createElement("div");
  selectionCell.className = "row-select";
  if (item.proposal_id) {
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = item.proposal_id;
    checkbox.setAttribute("aria-label", `Select ${subject} by ${sender} from ${item.source_folder} to ${item.destination}`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) selectedProposals.add(item.proposal_id);
      else selectedProposals.delete(item.proposal_id);
      row.classList.toggle("selected", checkbox.checked);
      updateSelection();
    });
    const label = document.createElement("label");
    label.append(checkbox);
    selectionCell.append(label);
  }

  const from = document.createElement("div");
  from.className = "row-sender";
  const shortSender = messageLine("strong", address ? address[1] : sender, "truncate");
  shortSender.dir = "auto";
  from.append(shortSender);
  if (address) from.append(messageLine("span", address[2], "sender-address truncate"));

  const subjectCell = document.createElement("div");
  subjectCell.className = "row-subject";
  const title = messageLine("h2", subject);
  title.dir = "auto";
  const snippet = messageLine("p", review.excerpt || "Excerpt unavailable", "row-snippet truncate");
  snippet.dir = "auto";
  subjectCell.append(title, snippet);

  const received = document.createElement("div");
  received.className = "row-time";
  if (date) {
    const time = document.createElement("time");
    time.dateTime = review.received_at;
    time.setAttribute("aria-label", `Received ${receivedTime.format(date)}`);
    time.append(messageLine("strong", shortTime.format(date)), messageLine("span", shortDate.format(date), "received-date"));
    received.append(time);
  } else {
    received.append("Time unavailable");
  }

  const destination = document.createElement("div");
  destination.className = "row-destination";
  destination.append(messageLine("strong", item.destination || "Skip"));
  if (!item.destination) destination.append(messageLine("p", reasons[item.reason] || item.reason, "skip-reason"));
  destination.append(messageLine("p", `From ${item.source_folder}`, "truncate"));

  const confidence = document.createElement("div");
  confidence.className = "row-score";
  confidence.append(messageLine("strong", confidenceText(item)), messageLine("span", " confidence", "confidence-label"));
  if (Number.isFinite(item.confidence)) {
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = item.confidence;
    meter.setAttribute("aria-hidden", "true");
    confidence.append(meter);
  }

  const toggle = messageLine("button", "Details", "row-toggle");
  toggle.type = "button";
  toggle.setAttribute("aria-label", `Details for ${subject}`);
  const extra = messageContext(item, date);
  extra.className = "row-details";
  extra.id = `message-details-${index}`;
  extra.hidden = true;
  extra.append(messageLine("p", `Source: ${item.source_folder}`));
  if (item.destination) extra.append(messageLine("p", `Move to ${item.destination}`));
  extra.append(
    messageExcerpt(item),
    messageDetails("IMAP details", `UID ${item.uid} · UIDVALIDITY ${item.uidvalidity}`),
  );
  toggle.setAttribute("aria-controls", extra.id);
  toggle.setAttribute("aria-expanded", "false");
  toggle.addEventListener("click", () => {
    extra.hidden = !extra.hidden;
    toggle.setAttribute("aria-expanded", String(!extra.hidden));
  });

  line.append(selectionCell, from, subjectCell, received, destination, confidence, toggle);
  row.append(line, extra);
  return row;
}

function confirmationItem(item) {
  const row = document.createElement("li");
  row.append(
    messageLine("h3", item.review?.subject || "(No subject)"),
    messageContext(item, messageDate(item)),
    messageLine("p", `${item.source_folder} → ${item.destination}`, "confirm-destination"),
    messageLine("p", `Confidence: ${confidenceText(item)}`),
  );
  if (item.review?.excerpt) row.append(messageDetails("Show excerpt", item.review.excerpt));
  else row.append(messageExcerpt(item));
  row.append(messageDetails("IMAP details", `UID ${item.uid} · UIDVALIDITY ${item.uidvalidity}`));
  return row;
}

function dismissConfirmation() {
  confirmation = null;
  if (confirmMoves.open) confirmMoves.close();
  confirmCount.textContent = "";
  confirmList.replaceChildren();
}

function resetInbox() {
  latestPreview = null;
  dismissConfirmation();
  selectedProposals.clear();
  inbox.hidden = filterPanel.hidden = true;
  previewResults.replaceChildren();
  showFilter("all");
  updateSelection();
}

function updateSelection() {
  selectedCount.textContent = `${selectedProposals.size} selected`;
  reviewMoves.disabled = clearSelection.disabled = selectedProposals.size === 0;
}

function showFilter(filter) {
  for (const button of filterButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
  }
  let visible = 0;
  for (const row of previewResults.children) {
    row.hidden = filter !== "all" && row.dataset.result !== filter;
    if (!row.hidden) visible += 1;
  }
  filterEmpty.hidden = filter === "all" || visible > 0;
}

for (const button of filterButtons) {
  button.addEventListener("click", () => showFilter(button.dataset.filter));
}

clearSelection.addEventListener("click", () => {
  selectedProposals.clear();
  for (const box of previewResults.querySelectorAll("input:checked")) {
    box.checked = false;
    box.closest(".inbox-row").classList.remove("selected");
  }
  updateSelection();
  filterPanel.querySelector('[aria-pressed="true"]').focus();
});

function describeMove(item) {
  return `${item.source_folder} UID ${item.uid} → ${item.destination}`;
}

reviewMoves.addEventListener("click", () => {
  if (!latestPreview || !selection) return;
  const items = latestPreview.decisions.filter((item) => selectedProposals.has(item.proposal_id));
  if (!items.length) return;
  confirmation = { selection, previewId: latestPreview.preview_id, ids: items.map((item) => item.proposal_id) };
  confirmCount.textContent = `Move ${items.length} selected message(s) in ${displayName.textContent}?`;
  confirmList.replaceChildren(...items.map(confirmationItem));
  confirmMoves.showModal();
});

cancelMoves.addEventListener("click", dismissConfirmation);
confirmMoves.addEventListener("cancel", (event) => {
  event.preventDefault();
  dismissConfirmation();
});

function renderOperation(result) {
  const label = {
    applied: "Moved", stale: "Stale", unsupported: "Unsupported",
    outcome_unknown: "Outcome unknown", not_attempted: "Not attempted",
    pending: "Pending", sending: "Waiting for acknowledgment",
    acknowledged: "Move acknowledged; checking flags",
    flags_unverified: "Move acknowledged; flags unverified",
  };
  moveStatus.textContent = result.status === "running"
    ? "Move operation is still in progress."
    : "Move operation finished. Check each outcome below.";
  if (result.items.some((item) => item.reason === "dry_run_enabled")) {
    moveStatus.textContent += " Dry-run mode blocked the remaining moves.";
  }
  if (result.items.some((item) => item.status === "outcome_unknown")) {
    moveStatus.textContent += " Verify unknown outcomes in your mailbox before taking further action.";
  }
  if (result.items.some((item) => item.status === "flags_unverified")) {
    moveStatus.textContent += " Check the flags on the acknowledged destination message.";
  }
  moveResults.replaceChildren();
  for (const item of result.items) {
    const row = document.createElement("li");
    const reason = item.reason ? ` (${item.reason.replaceAll("_", " ")})` : "";
    row.textContent = `${describeMove(item)} — ${label[item.status]}${reason}`;
    moveResults.append(row);
  }
}

async function submitMoves() {
  const request = confirmation;
  if (!request || request.selection !== selection) return;
  dismissConfirmation();
  const id = request.selection.id;
  const storageKey = operationStorageKey(id);
  const previous = sessionStorage.getItem(storageKey);
  const key = crypto.randomUUID();
  sessionStorage.setItem(storageKey, key);
  resetInbox();
  previewButton.disabled = true;
  recoverMoves.hidden = false;
  recoverMoves.disabled = true;
  moveStatus.textContent = "Applying selected moves…";
  moveStatus.focus();
  moveResults.replaceChildren();
  try {
    const response = await fetch(
      `/v1/accounts/${encodeURIComponent(id)}/previews/${encodeURIComponent(request.previewId)}/apply`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true, proposal_ids: request.ids, idempotency_key: key }),
      },
    );
    const result = await response.json();
    if (!response.ok && response.status < 500 && sessionStorage.getItem(storageKey) === key) {
      if (previous) sessionStorage.setItem(storageKey, previous);
      else sessionStorage.removeItem(storageKey);
    }
    if (selection !== request.selection) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (response.ok) renderOperation(result);
    else moveStatus.textContent = result.error || "Could not apply the moves. Check move status.";
  } catch {
    if (selection === request.selection) {
      moveStatus.textContent = "The response was interrupted. Check move status before trying again.";
    }
  } finally {
    if (selection === request.selection) {
      recoverMoves.disabled = false;
      recoverMoves.hidden = !sessionStorage.getItem(storageKey);
      previewButton.disabled = false;
    }
  }
}

applyMoves.addEventListener("click", submitMoves);

recoverMoves.addEventListener("click", async () => {
  const requested = selection;
  if (!requested) return;
  const key = sessionStorage.getItem(operationStorageKey(requested.id));
  if (!key) return;
  recoverMoves.disabled = true;
  try {
    const response = await fetch(
      `/v1/accounts/${encodeURIComponent(requested.id)}/operations/${encodeURIComponent(key)}`,
    );
    if (selection !== requested) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (response.status === 404) {
      moveStatus.textContent = "The server has no record of that operation.";
      moveResults.replaceChildren();
      return;
    }
    if (!response.ok) throw new Error("Status unavailable.");
    const result = await response.json();
    if (selection === requested) renderOperation(result);
  } catch {
    if (selection === requested) moveStatus.textContent = "Could not check move status.";
  } finally {
    if (selection === requested) recoverMoves.disabled = false;
  }
});

signOut.addEventListener("click", async () => {
  signOut.disabled = true;
  try {
    const response = await fetch("/session", { method: "DELETE" });
    if (!response.ok) throw new Error("Could not sign out.");
    showSignIn("Signed out.");
  } catch {
    statusLine.textContent = "Could not sign out. Try again.";
  } finally {
    signOut.disabled = false;
  }
});

loadAccounts().catch(() => showSignIn("Could not load accounts. Try signing in."));
