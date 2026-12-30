from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """dict with attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"missing config key: {name}") from exc


def _wrap(value):
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    return value


def load_config(path=None):
    with open(path or ROOT / "config" / "config.yaml") as fh:
        return _wrap(yaml.safe_load(fh))


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
