const roles = { source_folders: "Source", destination_folders: "Destination", ignore_folders: "Ignore" };
const behavior = { source: "Source for scanning", destination: "Eligible destination leaf", ignored: "Ignored" };
const scopes = { "": "No direct rule", folder: "This folder", recursive: "Include subfolders" };

/** Match IMAP's case-insensitive INBOX key and preserve other mailbox names. */
export function folderRuleKey(name) {
  return /^[iI][nN][bB][oO][xX]$/.test(name) ? "INBOX" : name;
}

function hierarchy(folders) {
  const roots = new Map();
  for (const { name, delimiter, selectable, effective } of folders) {
    const parts = delimiter ? name.split(delimiter) : [name];
    let children = roots;
    for (const [index, label] of parts.entries()) {
      const path = parts.slice(0, index + 1).join(delimiter || "");
      const key = folderRuleKey(path);
      if (!children.has(key)) {
        children.set(key, { name: path, label: label || path, delimiter, selectable: false, children: new Map() });
      }
      const node = children.get(key);
      if (index === parts.length - 1) Object.assign(node, { name, delimiter, selectable, effective });
      children = node.children;
    }
  }
  return roots;
}

function ancestorRule(folder, name) {
  const delimiter = folder.delimiter;
  if (!delimiter || folderRuleKey(folder.name) === folderRuleKey(name)) return false;
  if (folderRuleKey(name) === "INBOX") {
    return folder.name.includes(delimiter) && folderRuleKey(folder.name.split(delimiter)[0]) === "INBOX";
  }
  return folder.name.startsWith(name + delimiter);
}

/** Render and update mailbox rules without owning a second copy of the draft. */
export function createFolderTree(list, changeRules) {
  let rows = [];
  let nodes = new Set();
  const dialog = document.createElement("dialog");
  dialog.id = "folder-roles-dialog";
  dialog.setAttribute("aria-labelledby", "folder-roles-title");
  dialog.addEventListener("close", () => {
    if (!dialog.open) dialog.replaceChildren();
  });
  list.after(dialog);

  /** Stage changes for one folder until Apply rules is pressed. */
  function editRules(entry) {
    const heading = document.createElement("h2");
    heading.id = "folder-roles-title";
    heading.textContent = `Roles for ${entry.folder.name}`;
    const choices = entry.rules.map(({ role, scope, inherited }) => {
      const field = document.createElement("fieldset");
      const legend = document.createElement("legend");
      legend.textContent = roles[role];
      field.append(legend);
      if (inherited) {
        const hint = document.createElement("p");
        hint.textContent = "Inherited from a parent folder";
        field.append(hint);
      }
      const options = Object.entries(scopes).map(([value, title]) => {
        const label = document.createElement("label");
        label.className = "imap-option";
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = `folder-role-${role}`;
        radio.value = value;
        radio.checked = value === scope;
        radio.disabled = value === "folder" && !entry.folder.selectable;
        label.append(radio, title);
        field.append(label);
        return radio;
      });
      return { role, scope, field, options };
    });
    const footer = document.createElement("footer");
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Cancel";
    cancel.autofocus = true;
    cancel.addEventListener("click", () => dialog.close());
    const apply = document.createElement("button");
    apply.type = "button";
    apply.className = "primary";
    apply.textContent = "Apply rules";
    apply.addEventListener("click", () => {
      const changes = choices.flatMap(({ role, options, scope }) => {
        const chosen = options.find((radio) => radio.checked).value;
        return chosen === scope ? [] : [{ role, scope: chosen }];
      });
      if (changes.length) changeRules(entry.folder.name, changes);
      dialog.close();
    });
    footer.append(cancel, apply);
    dialog.replaceChildren(heading, ...choices.map(({ field }) => field), footer);
    dialog.showModal();
  }

  /** Render tree branches with structural cues and one Roles action per row. */
  function branch(folders, depth, showEffective) {
    return Array.from(folders.values(), (folder) => {
      nodes.add(folderRuleKey(folder.name));
      const item = document.createElement("li");
      const row = document.createElement("div");
      row.className = "folder-tree-row";
      const info = document.createElement("div");
      info.className = "folder-tree-info";
      const title = document.createElement("div");
      title.className = "folder-tree-name";
      const effective = document.createElement("span");
      effective.id = `folder-effective-${rows.length}`;
      effective.className = "folder-effective";
      if (showEffective) {
        const label = behavior[folder.effective] || (!folder.selectable ? "Container" : folder.children.size ? "Parent folder" : "Unused");
        effective.textContent = `Effective behavior: ${label}`;
      }
      const name = document.createElement("strong");
      name.textContent = folder.label;
      name.title = folder.name;
      const glyph = document.createElement("span");
      glyph.className = "folder-glyph";
      glyph.setAttribute("aria-hidden", "true");
      const summary = document.createElement("span");
      summary.id = `folder-rules-${rows.length}`;
      summary.className = "folder-rules";
      const action = document.createElement("button");
      action.type = "button";
      action.textContent = "Roles ▾";
      action.setAttribute("aria-label", `Roles for ${folder.name}`);
      action.setAttribute("aria-haspopup", "dialog");
      action.setAttribute("aria-describedby", `${summary.id} ${effective.id}`);
      const entry = { folder, summary, rules: [] };
      action.addEventListener("click", () => editRules(entry));
      rows.push(entry);
      if (folder.children.size) {
        const toggle = document.createElement("button");
        const children = document.createElement("ul");
        toggle.type = "button";
        toggle.className = "folder-disclosure";
        title.classList.add("folder-branch");
        toggle.setAttribute("aria-label", `Subfolders of ${folder.name}`);
        children.hidden = depth > 0;
        const updateToggle = () => {
          toggle.textContent = children.hidden ? "▸" : "▾";
          toggle.setAttribute("aria-expanded", String(!children.hidden));
        };
        toggle.addEventListener("click", () => { children.hidden = !children.hidden; updateToggle(); });
        updateToggle();
        children.append(...branch(folder.children, depth + 1, showEffective));
        title.append(toggle);
        item.append(row, children);
      } else {
        item.append(row);
      }
      title.append(glyph, name);
      if (!folder.selectable) title.append(" (container)");
      info.append(title, summary, effective);
      row.append(info, action);
      return item;
    });
  }

  /** Discard transient role choices when the tree is replaced. */
  function render(folders, current = false) {
    if (dialog.open) dialog.close();
    dialog.replaceChildren();
    rows = [];
    nodes = new Set();
    const showEffective = current && folders.every(({ effective }) =>
      effective === "unassigned" || Object.hasOwn(behavior, effective),
    );
    list.replaceChildren(...branch(hierarchy(folders), 0, showEffective));
    return showEffective;
  }

  function clearEffective() {
    for (const label of list.querySelectorAll(".folder-effective")) label.textContent = "";
  }

  /** Show direct scopes and inherited memberships from the current settings draft. */
  function update(settings) {
    const entries = Object.fromEntries(Object.keys(roles).map((role) => [
      role, settings[role].map((entry) => typeof entry === "string" ? { name: entry } : entry),
    ]));
    for (const row of rows) {
      const { folder, summary } = row;
      row.rules = Object.keys(roles).map((role) => {
        const direct = entries[role].filter(({ name }) => folderRuleKey(name) === folderRuleKey(folder.name));
        const scope = direct.some((entry) => entry.include_subfolders) ? "recursive" : direct.length ? "folder" : "";
        const inherited = entries[role].some((entry) => entry.include_subfolders && ancestorRule(folder, entry.name));
        return { role, scope, inherited };
      });
      summary.textContent = row.rules.flatMap(({ role, scope, inherited }) => [
        ...(scope ? [roles[role] + (scope === "recursive" ? " + subfolders" : "")] : []),
        ...(inherited ? [roles[role] + " (inherited)"] : []),
      ]).join(" · ") || "No rules";
    }
    return Object.values(entries).flat().filter(({ name }) => name && !nodes.has(folderRuleKey(name))).length;
  }

  return { render, update, clearEffective };
}
