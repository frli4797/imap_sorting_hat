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

function clearPreview() {
  pendingPreview?.abort();
  pendingPreview = null;
  preview.hidden = true;
  previewButton.disabled = false;
  previewStatus.textContent = "";
  previewResults.hidden = true;
  previewResults.replaceChildren();
  resetApproval();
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
  for (const summary of accounts) {
    account.add(new Option(`${summary.display_name} · ${summary.id}`, summary.id));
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
  previewStatus.textContent = "Running read-only preview…";
  resetApproval();
  previewResults.hidden = true;
  previewResults.replaceChildren();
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
    reviewMoves.hidden = !result.decisions.some((decision) => decision.proposal_id);
    const { examined, proposed, skipped } = result.counts;
    const summary = examined
      ? `${examined} examined · ${proposed} proposed · ${skipped} skipped.`
      : "No unread messages found in the preview.";
    previewStatus.textContent = summary + (result.limit_reached ? " A preview limit was reached." : "");
    for (const decision of result.decisions) {
      const row = messageCard(decision);
      if (decision.proposal_id) {
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.value = decision.proposal_id;
        const subject = decision.review?.subject || "message with no subject";
        const sender = decision.review?.sender;
        checkbox.setAttribute("aria-label", `Select ${subject}${sender ? ` by ${sender}` : ""} from ${decision.source_folder} to ${decision.destination}`);
        checkbox.addEventListener("change", updateReviewButton);
        const label = document.createElement("label");
        label.className = "message-select";
        label.append(checkbox, "Select move");
        row.append(label);
      }
      previewResults.append(row);
    }
    previewResults.hidden = result.decisions.length === 0;
  } catch {
    if (pendingPreview === controller) previewStatus.textContent = "Could not run the sorting preview.";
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

function messageCard(item) {
  const row = document.createElement("li");
  const review = item.review || {};
  const identity = document.createElement("div");
  const subject = messageLine("h3", review.subject || "(No subject)", "message-subject");
  subject.dir = "auto";
  const sender = messageLine("p", review.sender || "Sender unavailable");
  sender.dir = "auto";
  const received = messageLine("p", "Received ");
  const date = new Date(review.received_at || "");
  if (Number.isNaN(date.getTime())) {
    received.append("time unavailable");
  } else {
    const time = messageLine("time", receivedTime.format(date));
    time.dateTime = review.received_at;
    received.append(time);
  }
  identity.append(subject, sender, received, messageLine("p", `Source: ${item.source_folder}`));

  const decision = document.createElement("div");
  const confidence = item.confidence === null ? "unavailable" : `${Math.round(item.confidence * 100)}%`;
  decision.append(
    messageLine("p", item.destination ? `Move to ${item.destination}` : "Skip", "message-decision"),
    messageLine("p", `Confidence: ${confidence}`),
  );
  if (!item.destination) decision.append(messageLine("p", reasons[item.reason] || item.reason));

  row.append(identity, decision);
  const details = document.createElement("div");
  details.className = "message-details";
  if (review.excerpt) details.append(messageDetails("Show excerpt", review.excerpt));
  else details.append(messageLine("p", "Excerpt unavailable"));
  details.append(messageDetails("IMAP details", `UID ${item.uid} · UIDVALIDITY ${item.uidvalidity}`));
  row.append(details);
  return row;
}

function dismissConfirmation() {
  confirmation = null;
  if (confirmMoves.open) confirmMoves.close();
  confirmCount.textContent = "";
  confirmList.replaceChildren();
}

function resetApproval() {
  latestPreview = null;
  dismissConfirmation();
  reviewMoves.hidden = true;
  reviewMoves.disabled = true;
}

function updateReviewButton() {
  reviewMoves.disabled = !latestPreview || !previewResults.querySelector("input:checked");
}

function describeMove(item) {
  return `${item.source_folder} UID ${item.uid} → ${item.destination}`;
}

reviewMoves.addEventListener("click", () => {
  if (!latestPreview || !selection) return;
  const ids = Array.from(previewResults.querySelectorAll("input:checked"), (box) => box.value);
  const items = latestPreview.decisions.filter((item) => ids.includes(item.proposal_id));
  if (!items.length) return;
  confirmation = { selection, previewId: latestPreview.preview_id, ids };
  confirmCount.textContent = `Move ${items.length} selected message(s) in ${displayName.textContent}?`;
  confirmList.replaceChildren(...items.map(messageCard));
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
  for (const box of previewResults.querySelectorAll("input")) box.disabled = true;
  resetApproval();
  previewButton.disabled = true;
  recoverMoves.hidden = false;
  recoverMoves.disabled = true;
  moveStatus.textContent = "Applying selected moves…";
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
