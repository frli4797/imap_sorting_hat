import { accountApi } from "./account-api.js";
import { confirmationItem, messageRow } from "./message-review.js";

/** Bind read-only previews and move confirmation to the selected account. */
export function createSortingReview({ onSessionExpired }) {
  const preview = document.querySelector("#preview");
  const previewButton = document.querySelector("#preview-button");
  const previewStatus = document.querySelector("#preview-status");
  const previewResults = document.querySelector("#preview-results");
  const coverage = document.querySelector("#preview-coverage");
  const coverageFolders = document.querySelector("#preview-coverage-folders");
  const pagination = document.querySelector("#preview-pages");
  const previousPage = document.querySelector("#previous-page");
  const nextPage = document.querySelector("#next-page");
  let pageCursors = [null];
  const inbox = document.querySelector("#inbox");
  const filterPanel = document.querySelector("#preview-filters");
  const filterButtons = [...filterPanel.querySelectorAll("button[data-filter]")];
  const filterEmpty = document.querySelector("#filter-empty");
  const selectedCount = document.querySelector("#selected-count");
  const clearSelection = document.querySelector("#clear-selection");
  const reviewMoves = document.querySelector("#review-moves");
  const fileMoves = document.querySelector("#file-moves");
  const filingChoice = document.querySelector("#filing-choice");
  const filingDestination = document.querySelector("#filing-destination");
  const confirmTitle = document.querySelector("#confirm-title");
  const confirmTraining = document.querySelector("#confirm-training");
  const recoverMoves = document.querySelector("#recover-moves");
  const moveStatus = document.querySelector("#move-status");
  const moveResults = document.querySelector("#move-results");
  const confirmMoves = document.querySelector("#confirm-moves");
  const confirmCount = document.querySelector("#confirm-count");
  const confirmDryRun = document.querySelector("#confirm-dry-run");
  const confirmList = document.querySelector("#confirm-list");
  const cancelMoves = document.querySelector("#cancel-moves");
  const applyMoves = document.querySelector("#apply-moves");
  let latestPreview = null;
  let confirmation = null;
  let selection = null;
  let pendingPreview = null;
  let settingsOpen = false;
  let previewFocus = null;
  let previewScroll = 0;
  const selectedRows = new Set();

  preview.addEventListener("focusin", (event) => {
    previewFocus = event.target;
  });

  /** Show or hide the current Preview and restore its reading position on return. */
  function setSettingsOpen(open) {
    if (open) previewScroll = window.scrollY;
    settingsOpen = open;
    preview.hidden = open || !selection;
    if (preview.hidden) return;
    const target = previewFocus?.getClientRects().length && !previewFocus.disabled
      ? previewFocus
      : document.querySelector("#edit-imap");
    target.focus({ preventScroll: true });
    window.scrollTo(0, previewScroll);
    const bounds = target.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) {
      target.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }

  /** Discard Preview results and navigation state when they are invalidated. */
  function clearPreview() {
    pendingPreview?.abort();
    pendingPreview = null;
    previewFocus = null;
    previewScroll = 0;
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

  /** Start with an empty Preview for the newly selected account. */
  function select(account) {
    selection = account;
    clearPreview();
    preview.hidden = settingsOpen || !account;
    if (!account) return;
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(account.id));
  }

  function settingsChanged() {
    select(selection);
    previewStatus.textContent = "Settings changed. Run a new preview.";
  }

  function selectRow(id, checked) {
    if (checked) selectedRows.add(id);
    else selectedRows.delete(id);
    updateSelection();
  }

  async function loadPage(cursors) {
    if (!selection?.id) return;
    const selected = selection.id;
    const controller = new AbortController();
    pendingPreview = controller;
    previewButton.disabled = true;
    previewStatus.classList.remove("sr-only");
    previewStatus.textContent = "Running read-only preview…";
    resetInbox();
    try {
      const response = await accountApi.preview(selected, controller.signal, cursors.at(-1));
      if (pendingPreview !== controller) return;
      if (response.status === 401) {
        onSessionExpired();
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
      pageCursors = cursors;
      pagination.hidden = cursors.length === 1 && !result.next_after;
      previousPage.disabled = cursors.length === 1;
      nextPage.disabled = !result.next_after;
      previewButton.textContent = "Refresh preview";
      const { examined, proposed, skipped } = result.counts;
      let summary = examined
        ? `${examined} examined · ${proposed} proposed · ${skipped} skipped.`
        : "No indexed messages on this page.";
      if (result.coverage) {
        const stale = result.coverage.some((folder) => folder.status === "stale");
        const partial = !result.coverage.length || result.coverage.some((folder) => folder.status === "partial");
        if (stale) summary += " Some mailbox coverage is stale.";
        if (partial) summary += " Index coverage is incomplete.";
        coverage.hidden = !result.coverage.length;
        coverageFolders.replaceChildren(...result.coverage.map((folder) => {
          const row = document.createElement("li");
          const scan = folder.last_success_at
            ? new Date(folder.last_success_at).toLocaleString()
            : "No complete scan recorded";
          row.textContent = `${folder.folder} · ${folder.status} · ${scan} · From index`;
          return row;
        }));
        if (result.model_status !== "ready") {
          summary += ` Predictions unavailable (${result.model_status.replaceAll("_", " ")}).`;
        }
      }
      previewStatus.textContent = summary + (result.limit_reached ? " A preview limit was reached." : "");
      previewStatus.classList.toggle("sr-only", Boolean(examined && !result.limit_reached && !result.coverage));
      previewResults.replaceChildren(...result.decisions.map(
        (item, index) => messageRow(item, index, selectRow),
      ));
      for (const button of filterButtons) {
        const label = { all: "All", proposed: "Proposed", skipped: "Skipped" }[button.dataset.filter];
        const count = { all: examined, proposed, skipped }[button.dataset.filter];
        button.textContent = `${label} (${count})`;
      }
      inbox.hidden = filterPanel.hidden = !result.decisions.length;
      updateSelection();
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
  }

  previewButton.addEventListener("click", () => loadPage([null]));
  previousPage.addEventListener("click", () => loadPage(pageCursors.slice(0, -1)));
  nextPage.addEventListener("click", () => loadPage([...pageCursors, latestPreview.next_after]));

  function operationStorageKey(id) {
    return `ish-move-operation:${id}`;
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
    selectedRows.clear();
    inbox.hidden = filterPanel.hidden = pagination.hidden = coverage.hidden = true;
    coverage.open = false;
    coverageFolders.replaceChildren();
    previewResults.replaceChildren();
    showFilter("all");
    updateSelection();
  }

  function updateSelection() {
    selectedCount.textContent = `${selectedRows.size} selected`;
    const items = selectedItems();
    clearSelection.disabled = items.length === 0;
    reviewMoves.disabled = !items.length || items.some((item) => !item.proposal_id);
    fileMoves.hidden = !latestPreview?.filing_destinations?.length;
    fileMoves.disabled = fileMoves.hidden || !items.length || items.some((item) => !item.row_ref);
  }

  function selectedItems() {
    return latestPreview?.decisions.filter((item) => selectedRows.has(item.row_ref || item.proposal_id)) || [];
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
    selectedRows.clear();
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

  function reviewSelection(filing) {
    if (!latestPreview || !selection) return;
    const items = selectedItems();
    if (!items.length) return;
    const dryRun = latestPreview.manual_effective_dry_run === true;
    const versioned = Array.isArray(latestPreview.filing_destinations);
    confirmation = { selection, previewId: latestPreview.preview_id, items, filing, dryRun, versioned };
    confirmTitle.textContent = filing ? "Confirm filing" : "Confirm selected moves";
    confirmDryRun.hidden = !dryRun;
    confirmDryRun.textContent = filing
      ? "Dry-run mode blocks moves. You can still review the selection."
      : "Dry-run mode blocks moves. You can still review these suggestions.";
    confirmTraining.hidden = !versioned;
    if (dryRun) applyMoves.setAttribute("aria-describedby", confirmDryRun.id);
    else applyMoves.removeAttribute("aria-describedby");
    confirmCount.textContent = dryRun
      ? `Review ${items.length} selected ${filing ? "message(s)" : "suggestion(s)"} in ${selection.display_name}.`
      : `${filing ? "File" : "Move"} ${items.length} selected message(s) in ${selection.display_name}?`;
    filingChoice.hidden = !filing;
    filingDestination.replaceChildren();
    if (filing) {
      const placeholder = new Option("Choose a folder", "", true, true);
      placeholder.disabled = true;
      filingDestination.add(placeholder);
      for (const folder of latestPreview.filing_destinations) {
        if (items.every((item) => item.source_folder !== folder)) {
          filingDestination.add(new Option(folder, folder));
        }
      }
    }
    updateConfirmation();
    confirmMoves.showModal();
  }

  function updateConfirmation() {
    if (!confirmation) return;
    const { items, filing, dryRun } = confirmation;
    const destination = filingDestination.value;
    applyMoves.disabled = dryRun || (filing && !destination);
    applyMoves.textContent = filing ? "Confirm and file" : "Confirm and move";
    confirmList.replaceChildren(...items.map((item) => confirmationItem(filing ? { ...item, destination } : item)));
  }

  reviewMoves.addEventListener("click", () => reviewSelection(false));
  fileMoves.addEventListener("click", () => reviewSelection(true));
  filingDestination.addEventListener("change", updateConfirmation);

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
    if (!request || request.selection !== selection || applyMoves.disabled) return;
    const payload = request.filing
      ? { version: 1, action: "file", destination: filingDestination.value, row_refs: request.items.map((item) => item.row_ref) }
      : { proposal_ids: request.items.map((item) => item.proposal_id) };
    if (!request.filing && request.versioned) Object.assign(payload, { version: 1, action: "approve_suggestions" });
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
      const response = await accountApi.applyMoves(id, request.previewId, payload, key);
      const result = await response.json();
      if (!response.ok && response.status < 500 && sessionStorage.getItem(storageKey) === key) {
        if (previous) sessionStorage.setItem(storageKey, previous);
        else sessionStorage.removeItem(storageKey);
      }
      if (selection !== request.selection) return;
      if (response.status === 401) {
        onSessionExpired();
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
      const response = await accountApi.operation(requested.id, key);
      if (selection !== requested) return;
      if (response.status === 401) {
        onSessionExpired();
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

  return { select, settingsChanged, setSettingsOpen };
}
