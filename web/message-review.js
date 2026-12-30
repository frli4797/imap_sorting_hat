const reasons = {
  confident: "Confident",
  low_confidence: "Low confidence",
  ambiguous: "Top choices too close",
  disallowed_destination: "Destination unavailable",
  same_folder: "Same source and destination",
  message_unavailable: "Message unavailable",
  message_read: "Already read",
  message_deleted: "Marked for deletion",
  awaiting_folder_discovery: "Waiting for folder discovery",
  model_missing: "Waiting for a published model",
  model_incompatible: "Published model is incompatible",
  model_corrupt: "Published model is unavailable",
  vector_unavailable: "Waiting for a verified embedding",
  vector_conflict: "Verified embeddings disagree",
  vector_incompatible: "Embedding evidence could not be verified",
  index_stale: "Indexed copy needs verification",
  index_presence_uncertain: "One index check found this copy absent",
  index_message_too_large: "Message exceeds the indexing limit",
  index_message_unreadable: "Index could not read this message",
  outside_sources: "Outside automatic sorting sources",
  training_destinations_changed: "Training destinations changed",
  training_generation_changed: "Training folder identity changed",
};
const firstSeenTime = new Intl.DateTimeFormat(undefined, {
  year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short",
});
const shortTime = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const shortDate = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });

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
    messageLine("p", `First seen: ${date ? firstSeenTime.format(date) : "unavailable"}`),
  );
  return context;
}

function messageExcerpt(item) {
  const excerpt = messageLine("p", item.review?.excerpt || "Excerpt unavailable", "full-excerpt");
  excerpt.dir = "auto";
  return excerpt;
}

function firstSeenDate(item) {
  const date = new Date(item.review?.first_seen || "");
  return Number.isNaN(date.getTime()) ? null : date;
}

function confidenceText(item) {
  return Number.isFinite(item.confidence) ? `${Math.round(item.confidence * 100)}%` : "Not scored";
}

/** Show each advisory folder with its own model confidence. */
function appendAdvisorySuggestions(target, suggestions) {
  const list = document.createElement("ul");
  list.className = "advisory-suggestions";
  list.setAttribute("aria-label", "Advisory suggestions");
  for (const suggestion of suggestions) {
    list.append(messageLine("li", `${suggestion.folder} · ${confidenceText(suggestion)}`));
  }
  target.append(messageLine("p", "Advisory suggestions"), list);
}

/** Render one preview decision using text from the API. */
export function messageRow(item, index, onSelectionChange) {
  const row = document.createElement("li");
  const line = document.createElement("div");
  line.className = "inbox-line";
  row.className = item.proposal_id ? "inbox-row" : "inbox-row skipped";
  row.dataset.result = item.proposal_id ? "proposed" : "skipped";
  const suggestions = item.advisory_suggestions || [];
  const review = item.review || {};
  const subject = review.subject || "(No subject)";
  const sender = review.sender || "Sender unavailable";
  const address = sender.match(/^(.+?)\s*<([^<>]+)>$/);
  const date = firstSeenDate(item);

  const selectionCell = document.createElement("div");
  selectionCell.className = "row-select";
  const reference = item.row_ref || item.proposal_id;
  if (reference) {
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = reference;
    const suggested = item.destination ? ` to ${item.destination}` : "";
    checkbox.setAttribute("aria-label", `Select ${subject} by ${sender} from ${item.source_folder}${suggested}`);
    checkbox.addEventListener("change", () => {
      row.classList.toggle("selected", checkbox.checked);
      onSelectionChange(reference, checkbox.checked);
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

  const firstSeen = document.createElement("div");
  firstSeen.className = "row-time";
  const timeLabel = messageLine("span", "First seen", "row-time-label");
  timeLabel.setAttribute("aria-hidden", "true");
  firstSeen.append(timeLabel);
  if (date) {
    const time = document.createElement("time");
    time.dateTime = review.first_seen;
    time.setAttribute("aria-label", `First seen ${firstSeenTime.format(date)}`);
    time.append(messageLine("strong", shortTime.format(date)), messageLine("span", shortDate.format(date), "first-seen-date"));
    firstSeen.append(time);
  } else {
    firstSeen.append(messageLine("span", "First seen ", "sr-only"), "Unavailable");
  }

  const destination = document.createElement("div");
  destination.className = "row-destination";
  destination.append(messageLine("strong", item.destination || "Skip"));
  if (!item.destination) destination.append(messageLine("p", reasons[item.reason] || item.reason, "skip-reason"));
  if (suggestions.length) appendAdvisorySuggestions(destination, suggestions);
  destination.append(messageLine("p", `From ${item.source_folder}`, "truncate"));

  const confidence = document.createElement("div");
  confidence.className = "row-score";
  if (!suggestions.length) confidence.append(messageLine("strong", confidenceText(item)));
  if (!suggestions.length && Number.isFinite(item.confidence)) {
    confidence.append(messageLine("span", " confidence", "confidence-label"));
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
  if (suggestions.length) appendAdvisorySuggestions(extra, suggestions);
  else extra.append(messageLine("p", `Confidence: ${confidenceText(item)}`));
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

  line.append(selectionCell, from, subjectCell, firstSeen, destination, confidence, toggle);
  row.append(line, extra);
  return row;
}

/** Render the move destination and the original prediction before confirmation. */
export function confirmationItem(item, filingDestination) {
  const row = document.createElement("li");
  const filing = filingDestination !== null;
  const destination = filing ? filingDestination : item.destination;
  row.append(
    messageLine("h3", item.review?.subject || "(No subject)"),
    messageContext(item, firstSeenDate(item)),
    messageLine("p", destination ? `${item.source_folder} → ${destination}` : item.source_folder, "confirm-destination"),
  );
  if (filing && item.advisory_suggestions?.length) {
    appendAdvisorySuggestions(row, item.advisory_suggestions);
  } else {
    if (filing) {
      row.append(messageLine("p", item.destination ? `Suggested folder: ${item.destination}` : "No suggested folder"));
    }
    const confidenceLabel = filing ? "Suggestion confidence" : "Confidence";
    row.append(messageLine("p", `${confidenceLabel}: ${confidenceText(item)}`));
  }
  if (item.reason && (filing || item.reason !== "confident")) {
    const reason = reasons[item.reason] || item.reason;
    row.append(messageLine("p", filing ? `Suggestion reason: ${reason}` : reason));
  }
  if (item.review?.excerpt) row.append(messageDetails("Show excerpt", item.review.excerpt));
  else row.append(messageExcerpt(item));
  row.append(messageDetails("IMAP details", `UID ${item.uid} · UIDVALIDITY ${item.uidvalidity}`));
  return row;
}
