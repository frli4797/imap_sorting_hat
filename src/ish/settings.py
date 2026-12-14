import logging
import os
from collections.abc import Mapping

from os.path import exists, isdir

import yaml

DEFAULT_CLASSIFICATION_PROBABILITY_THRESHOLD = 0.55
DEFAULT_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD = 0.15


_CLASSIFICATION_THRESHOLDS = {
    "classification_probability_threshold": DEFAULT_CLASSIFICATION_PROBABILITY_THRESHOLD,
    "classification_runner_up_gap_threshold": DEFAULT_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD,
}


def resolve_classification_thresholds(
    config: Mapping[str, object], environ: Mapping[str, str],
) -> tuple[dict[str, object], list[str]]:
    """Apply numeric environment overrides without mutating config or loading settings."""
    values = {key: config.get(key, default) for key, default in _CLASSIFICATION_THRESHOLDS.items()}
    invalid_overrides = []
    for key in values:
        env_key = f"ISH_{key.upper()}"
        override = environ.get(env_key)
        if override not in (None, ""):
            try:
                values[key] = float(override)
            except ValueError:
                invalid_overrides.append(env_key)
    return values, invalid_overrides

def configured_dry_run(config: Mapping[str, object]) -> bool:
    """Read the persistent dry-run setting without constructing Settings."""
    value = config.get("dry_run", False)
    if not isinstance(value, bool):
        raise ValueError("dry_run must be a YAML boolean (true or false)")
    return value


class SettingsReadError(ValueError):
    """Report a settings load failure without exposing YAML content."""


class Settings(dict):
    """Settings for the application"""

    _config_directory: str

    @staticmethod
    def get_user_directory() -> str:
        # Prefer expanduser which works across platforms
        try:
            return os.path.expanduser("~")
        except Exception:
            # Fallback to environment vars
            return os.environ.get("HOME") or os.environ.get("USERPROFILE") or "/"

    @property
    def settings_file(self):
        ishfile = os.path.join(self.config_directory, "settings.yaml")
        return ishfile

    @property
    def config_directory(self) -> str:
        return self._config_directory

    @config_directory.setter
    def config_directory(self, value) -> str:
        self._config_directory = value

    @property
    def data_directory(self) -> str:
        return self["data_directory"]

    @property
    def dry_run(self) -> bool:
        """Return the configured mailbox simulation flag."""
        return configured_dry_run(self)

    @property
    def source_folders(self) -> list:
        return self["source_folders"]

    @property
    def ignore_folders(self) -> list:
        return self["ignore_folders"]

    @property
    def destination_folders(self) -> list:
        return self["destination_folders"]

    @property
    def imap_host(self) -> str:
        return self["host"]

    @property
    def username(self) -> str:
        return self["username"]

    @property
    def password(self) -> str:
        return self["password"]

    @property
    def openai_api_key(self) -> str:
        return self["openai_api_key"]

    @property
    def openai_model(self) -> str:
        return self["openai_model"]

    @property
    def classification_probability_threshold(self) -> float:
        return self._classification_threshold("classification_probability_threshold")

    @property
    def classification_runner_up_gap_threshold(self) -> float:
        return self._classification_threshold("classification_runner_up_gap_threshold")

    def _classification_threshold(self, key: str) -> float:
        """Convert a known threshold without exposing the supplied value on failure."""
        try:
            return float(self[key])
        except (ValueError, TypeError, OverflowError):
            raise SettingsReadError(f"{key} must be a number.") from None

    def __set_directories(self):
        if self["data_directory"] == "":
            self["data_directory"] = os.path.join(self.config_directory, "data")

        if not isdir(self["data_directory"]):
            try:
                os.makedirs(self["data_directory"], exist_ok=True)
            except IOError:
                self.logger.error("Could not create the configured data directory.")
                # TODO: Pass specific error

    def __read(self):
        try:
            with open(self.settings_file, encoding="utf-8") as f:
                data = yaml.load(f, Loader=yaml.FullLoader)
        except Exception:
            # YAML constructors can also raise ordinary Python conversion errors
            # that contain the scalar text.
            raise SettingsReadError("Settings YAML could not be read. Check the configured file.") from None
        if not isinstance(data, dict):
            raise SettingsReadError("Settings YAML must contain a mapping.")
        self.update(data)

    def __write(self):
        with open(self.settings_file, "w", encoding="utf-8") as f:
            yaml.dump(dict(self), f)
            self.logger.info("Settings saved.")

    def __init__(self, debug=False):
        self.logger = logging.getLogger("ish").getChild(self.__class__.__name__)
        if debug:
            self.logger.setLevel(logging.DEBUG)

        self["source_folders"] = []
        self["destination_folders"] = []
        self["ignore_folders"] = []
        self["host"] = ""
        self["username"] = ""
        self["password"] = ""
        self["data_directory"] = ""
        self["dry_run"] = False
        self["openai_api_key"] = ""
        self["openai_model"] = "text-embedding-ada-002"
        self.config_directory = os.environ.get("ISH_CONFIG_PATH")
        if self.config_directory is None or self.config_directory == "":
            self.config_directory = os.path.join(self.get_user_directory(), ".ish")
        if exists(self.settings_file):
            self.__read()
            self.logger.debug("Loaded settings YAML.")
        else:
            self.logger.debug("Settings YAML absent. Using defaults.")
        self._apply_env_overrides()
        self.__set_directories()

    def _apply_env_overrides(self):
        """Apply shared threshold defaults and overrides to the existing settings mapping."""
        values, invalid_overrides = resolve_classification_thresholds(self, os.environ)
        self.update(values)
        for env_key in invalid_overrides:
            self.logger.warning("Ignoring invalid float for %s", env_key)

    # New helper methods referenced by ish.py (no-op / sane defaults)
    def update_data_settings(self):
        """Ensure data directory exists and defaults are set."""
        self.__set_directories()

    def update_login_settings(self):
        """Placeholder; keep for backwards compatibility with ish.configure_and_connect."""
        # No-op here; interactive tools can implement a prompt elsewhere.

    def update_openai_settings(self):
        """Placeholder; keep for backwards compatibility with ish.configure_and_connect."""
        # No-op here.

    def update_folder_settings(self, available_folders: list):
        """Ensure folder-related settings are lists and exist."""
        if "source_folders" not in self:
            self["source_folders"] = []
        if "destination_folders" not in self:
            self["destination_folders"] = []
        if "ignore_folders" not in self:
            self["ignore_folders"] = []
