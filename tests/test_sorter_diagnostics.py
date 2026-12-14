"""Offline checks that sorter diagnostics keep credentials private."""

import logging
from unittest.mock import Mock

import pytest
import yaml
from openai import OpenAIError

from ish import app


SECRETS = ("fixture-imap-password", "fixture-openai-key", "fixture-unknown-secret")


@pytest.fixture
def sorter_config(tmp_path, monkeypatch):
    """Use a disposable config and capture the actual verbose CLI handler."""
    monkeypatch.setenv("ISH_CONFIG_PATH", str(tmp_path))
    monkeypatch.delenv("ISH_DEBUG", raising=False)
    monkeypatch.setattr(app.ISH, "debug", app.ISH.debug)
    logger_states = [(logger, logger.level, logger.handlers[:], logger.propagate)
                     for logger in (logging.getLogger("ish"), logging.getLogger("ish.Settings"),
                                    logging.getLogger("ish.ISH"))]
    for logger, _, _, _ in logger_states:
        logger.handlers = []
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump({
        "host": "synthetic.example.test",
        "username": "sample",
        "password": SECRETS[0],
        "openai_api_key": SECRETS[1],
        "unrecognized_option": SECRETS[2],
        "source_folders": ["INBOX"],
        "destination_folders": ["Archive"],
    }))
    try:
        yield settings
    finally:
        for logger, level, handlers, propagate in logger_states:
            logger.handlers = handlers
            logger.setLevel(level)
            logger.propagate = propagate


@pytest.mark.parametrize("debug_flag", ["environment", "flag"])
@pytest.mark.parametrize("failure", ["imap", "openai", "yaml"])
def test_verbose_sorter_logs_safe_diagnostics(sorter_config, debug_flag, failure, monkeypatch, capsys, caplog):
    """Exercise the real sorter CLI with fake provider errors and broken YAML."""
    imap = Mock()
    imap.capabilities.return_value = [b"IMAP4rev1"]
    provider = Mock()
    monkeypatch.setattr("ish.imap.imapclient.IMAPClient", lambda *args, **kwargs: imap)
    monkeypatch.setattr(app, "OpenAI", provider)
    args = ["--dry-run"]
    if debug_flag == "environment":
        monkeypatch.setenv("ISH_DEBUG", "1")
    else:
        args.append("--verbose")
    if failure == "imap":
        imap.login.side_effect = RuntimeError(" ".join(SECRETS))
        expected = "IMAP login failed"
    elif failure == "openai":
        provider.side_effect = OpenAIError(" ".join(SECRETS))
        expected = "Could not initialize the OpenAI client"
    else:
        sorter_config.write_text("password: [" + " ".join(SECRETS))
        expected = "Settings YAML could not be read"
    with pytest.raises(SystemExit) as stopped:
        app.sort_cli(args)
    assert stopped.value.code == 1
    output = capsys.readouterr()
    if failure != "yaml":
        assert "DEBUG" in output.err and "Loaded settings YAML." in output.err
    assert expected in output.err
    assert all(secret not in output.out + output.err + caplog.text for secret in SECRETS)
    assert not imap.move.called and not provider.return_value.embeddings.create.called
