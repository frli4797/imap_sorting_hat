import os


os.environ.setdefault("ISH_CONFIG_PATH", "/tmp/ish-test-config")
os.environ.setdefault("ISH_METRICS_PORT", "")


pytest_plugins = ["registry_fixtures"]
