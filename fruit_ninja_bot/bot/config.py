"""
config.py
Central loader for config.yaml + runtime overrides.
"""
import os
import yaml
from typing import Any, Dict

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

_config: Dict[str, Any] = {}
_loaded = False

def load_config(path: str = None) -> Dict[str, Any]:
    global _config, _loaded
    path = path or DEFAULT_CONFIG_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f) or {}
    _loaded = True
    return _config

def get(path: str, default: Any = None) -> Any:
    """Dot-path access e.g. get('detection.min_fruit_area')"""
    if not _loaded:
        load_config()
    keys = path.split(".")
    node = _config
    for k in keys:
        if isinstance(node, dict) and k in node:
            node = node[k]
        else:
            return default
    return node

def set_runtime(path: str, value: Any):
    """Allow CLI to override values at runtime."""
    if not _loaded:
        load_config()
    keys = path.split(".")
    node = _config
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value

def get_full() -> Dict[str, Any]:
    if not _loaded:
        load_config()
    return _config.copy()
