from ish.folders import ImapFolder, folder_from_list_response, resolve_folders


def test_folder_from_list_response_normalizes_imap_metadata():
    folder = folder_from_list_response(([b"\\Noselect"], b"/", b"Work"))

    assert folder.name == "Work"
    assert folder.delimiter == "/"
    assert folder.flags == ("noselect",)
    assert folder.selectable is False


def test_resolve_folders_keeps_string_entries_exact():
    folders = [
        ImapFolder("INBOX", "/", ()),
        ImapFolder("INBOX/Receipts", "/", ()),
        ImapFolder("Work", "/", ()),
        ImapFolder("Work/Clients", "/", ()),
    ]

    resolved = resolve_folders(
        source_folders=["INBOX"],
        destination_folders=["Work"],
        ignore_folders=[],
        available_folders=folders,
    )

    assert resolved.scan_folders == ["INBOX"]
    assert resolved.training_folders == []
    assert resolved.move_targets == []


def test_resolve_folders_expands_sources_and_uses_leaf_destinations_when_configured():
    folders = [
        ImapFolder("INBOX", "/", ()),
        ImapFolder("INBOX/Receipts", "/", ()),
        ImapFolder("Work", "/", ()),
        ImapFolder("Work/Clients", "/", ()),
        ImapFolder("Work/Invoices", "/", ()),
    ]

    resolved = resolve_folders(
        source_folders=[{"name": "INBOX", "include_subfolders": True}],
        destination_folders=[{"name": "Work", "include_subfolders": True}],
        ignore_folders=[],
        available_folders=folders,
    )

    assert resolved.scan_folders == ["INBOX", "INBOX/Receipts"]
    assert resolved.training_folders == ["Work/Clients", "Work/Invoices"]
    assert resolved.move_targets == ["Work/Clients", "Work/Invoices"]


def test_resolve_folders_keeps_selectable_parent_as_scan_folder_but_not_move_target():
    folders = [
        ImapFolder("Projects", "/", ()),
        ImapFolder("Projects/Alpha", "/", ()),
    ]

    resolved = resolve_folders(
        source_folders=[{"name": "Projects", "include_subfolders": True}],
        destination_folders=[{"name": "Projects", "include_subfolders": True}],
        ignore_folders=[],
        available_folders=folders,
    )

    assert resolved.scan_folders == ["Projects"]
    assert resolved.training_folders == ["Projects/Alpha"]


def test_resolve_folders_excludes_ignored_descendants():
    folders = [
        ImapFolder("INBOX", "/", ()),
        ImapFolder("INBOX/News", "/", ()),
        ImapFolder("INBOX/News/Vendors", "/", ()),
    ]

    resolved = resolve_folders(
        source_folders=[{"name": "INBOX", "include_subfolders": True}],
        destination_folders=[{"name": "INBOX", "include_subfolders": True}],
        ignore_folders=[{"name": "INBOX/News", "include_subfolders": True}],
        available_folders=folders,
    )

    assert resolved.scan_folders == ["INBOX"]
    assert resolved.training_folders == []


def test_resolve_folders_ignores_non_selectable_containers():
    folders = [
        ImapFolder("Archive", "/", ("noselect",)),
        ImapFolder("Archive/2026", "/", ()),
    ]

    resolved = resolve_folders(
        source_folders=[{"name": "Archive", "include_subfolders": True}],
        destination_folders=[{"name": "Archive", "include_subfolders": True}],
        ignore_folders=[],
        available_folders=folders,
    )

    assert resolved.scan_folders == []
    assert resolved.training_folders == ["Archive/2026"]


def test_unlisted_and_nonexistent_folders_never_enter_a_pass():
    listed = [ImapFolder("Allowed", "/", ()), ImapFolder("Gone", "/", ("nonexistent",))]
    resolved = resolve_folders(["Missing", "Allowed"], ["Missing", "Gone", "Allowed"], [], listed)
    assert resolved.scan_folders == []
    assert resolved.training_folders == resolved.move_targets == ["Allowed"]


def test_resolve_folders_matches_only_the_special_inbox_name_case_insensitively():
    listed = [
        ImapFolder("InBoX", "/", ()),
        ImapFolder("InBoX/Receipts", "/", ()),
        ImapFolder("ınbox", "/", ()),
        ImapFolder("ınbox/Personal", "/", ()),
        ImapFolder("Work", "/", ()),
    ]

    exact = resolve_folders(["inbox", "work"], [], [], listed)
    recursive = resolve_folders(
        [{"name": "inbox", "include_subfolders": True}], [], ["INBOX"], listed
    )

    assert exact.scan_folders == ["InBoX"]
    assert recursive.scan_folders == ["InBoX/Receipts"]
