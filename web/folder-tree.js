const roles = { source_folders: "Source", destination_folders: "Destination", ignore_folders: "Ignore" };
const behavior = { source: "Scanned source", destination: "Eligible destination leaf", ignored: "Ignored" };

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
export function createFolderTree(list, changeRule) {
  let controls = [];
  let nodes = new Set();
  let nextEffectiveId = 0;

  function branch(folders, depth, showEffective) {
    return Array.from(folders.values(), (folder) => {
      nodes.add(folderRuleKey(folder.name));
      const item = document.createElement("li");
      const row = document.createElement("div");
      row.className = "folder-tree-row";
      const effective = document.createElement("span");
      effective.id = `folder-effective-${nextEffectiveId++}`;
      effective.className = "folder-effective";
      if (showEffective) {
        const label = behavior[folder.effective] || (!folder.selectable ? "Container" : folder.children.size ? "Parent folder" : "Unused");
        effective.textContent = `Effective behavior: ${label}`;
      }
      const name = document.createElement("strong");
      name.textContent = folder.label;
      name.title = folder.name;
      if (folder.children.size) {
        const toggle = document.createElement("button");
        const children = document.createElement("ul");
        toggle.type = "button";
        toggle.setAttribute("aria-label", `Subfolders of ${folder.name}`);
        children.hidden = depth > 0;
        const updateToggle = () => {
          toggle.textContent = children.hidden ? "▸" : "▾";
          toggle.setAttribute("aria-expanded", String(!children.hidden));
        };
        toggle.addEventListener("click", () => { children.hidden = !children.hidden; updateToggle(); });
        updateToggle();
        children.append(...branch(folder.children, depth + 1, showEffective));
        row.append(toggle);
        item.append(row, children);
      } else {
        item.append(row);
      }
      row.append(name);
      if (!folder.selectable) row.append(" (container)");
      row.append(effective);
      const choices = document.createElement("div");
      choices.className = "folder-tree-roles";
      for (const [role, title] of Object.entries(roles)) {
        const label = document.createElement("label");
        const select = document.createElement("select");
        select.setAttribute("aria-label", `${title} for ${folder.name}`);
        select.add(new Option("No direct rule", ""));
        select.add(new Option("This folder", "folder"));
        select.options[1].disabled = !folder.selectable;
        select.add(new Option("Include subfolders", "recursive"));
        const inherited = document.createElement("small");
        inherited.id = `folder-inheritance-${controls.length}`;
        select.setAttribute("aria-describedby", `${inherited.id} ${effective.id}`);
        select.addEventListener("change", () => changeRule(role, folder.name, select.value));
        label.append(title, select, inherited);
        choices.append(label);
        controls.push({ folder, role, select, inherited });
      }
      row.append(choices);
      return item;
    });
  }

  function render(folders, current = false) {
    controls = [];
    nodes = new Set();
    nextEffectiveId = 0;
    const showEffective = current && folders.every(({ effective }) =>
      effective === "unassigned" || Object.hasOwn(behavior, effective),
    );
    list.replaceChildren(...branch(hierarchy(folders), 0, showEffective));
    return showEffective;
  }

  function clearEffective() {
    for (const label of list.querySelectorAll(".folder-effective")) label.textContent = "";
  }

  function update(settings) {
    const entries = Object.fromEntries(Object.keys(roles).map((role) => [
      role, settings[role].map((entry) => typeof entry === "string" ? { name: entry } : entry),
    ]));
    for (const { folder, role, select, inherited } of controls) {
      const direct = entries[role].filter(({ name }) => folderRuleKey(name) === folderRuleKey(folder.name));
      select.value = direct.some((entry) => entry.include_subfolders) ? "recursive" : direct.length ? "folder" : "";
      inherited.textContent = entries[role].some((entry) => entry.include_subfolders && ancestorRule(folder, entry.name))
        ? "Inherited rule" : "";
    }
    return Object.values(entries).flat().filter(({ name }) => name && !nodes.has(folderRuleKey(name))).length;
  }

  return { render, update, clearEffective };
}
