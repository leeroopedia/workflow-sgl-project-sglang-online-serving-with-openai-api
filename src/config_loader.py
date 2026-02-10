"""
Configuration loader for serving config YAML files.

Reads the YAML configuration and provides typed access to server,
client, and generation settings.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ImportError: If PyYAML is not installed.
    """
    if yaml is None:
        raise ImportError(
            "PyYAML is required to load config files. "
            "Install it with: pip install pyyaml"
        )

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def get_server_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract server section from the configuration."""
    return config.get("server", {})


def get_client_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract client section from the configuration."""
    return config.get("client", {})


def get_generation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract generation defaults from the configuration."""
    return config.get("generation", {})
