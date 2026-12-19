import { accountApi } from "./account-api.js";
import { confirmationItem, messageRow } from "./message-review.js";

/** Bind read-only previews and move confirmation to the selected account. */
export function createSortingReview({ onSessionExpired }) {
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

  function select(account) {
    selection = account;
    clearPreview();
    if (!account) return;
    preview.hidden = false;
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(account.id));
  }

  function settingsChanged() {
    select(selection);
    previewStatus.textContent = "Settings changed. Run a new preview.";
  }

  function selectProposal(id, checked) {
    if (checked) selectedProposals.add(id);
    else selectedProposals.delete(id);
    updateSelection();
  }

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
      const response = await accountApi.preview(selected, controller.signal);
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
      previewButton.textContent = "Refresh preview";
      const { examined, proposed, skipped } = result.counts;
      const summary = examined
        ? `${examined} examined · ${proposed} proposed · ${skipped} skipped.`
        : "No unread messages found in the preview.";
      previewStatus.textContent = summary + (result.limit_reached ? " A preview limit was reached." : "");
      previewStatus.classList.toggle("sr-only", Boolean(examined && !result.limit_reached));
      previewResults.replaceChildren(...result.decisions.map(
        (item, index) => messageRow(item, index, selectProposal),
      ));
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
    confirmCount.textContent = `Move ${items.length} selected message(s) in ${selection.display_name}?`;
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
      const response = await accountApi.applyMoves(id, request.previewId, request.ids, key);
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

  return { select, settingsChanged };
}
