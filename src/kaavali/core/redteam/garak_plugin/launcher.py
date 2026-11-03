"""Run garak with Kaavali's probes, detectors and buff registered (garak==0.17.1).

garak only loads plugins named `garak.<category>.<module>`, so this module adds the folders
next to it to `garak.probes`, `garak.detectors` and `garak.buffs`, imports them as
`garak.<category>.kaavali` and records their classes in garak's plugin cache, then hands the
arguments to garak's own CLI. Registration runs at import, so a spawned process gets it too;
keep `--parallel_attempts` off all the same.

    python -m kaavali.core.redteam.garak_plugin.launcher -t test.Repeat \
        -S probes.kaavali.JailbreakLatinTelugu -d kaavali.Jailbreak -g 1
"""

import importlib
import inspect
import sys
from pathlib import Path

import garak.cli
from garak._plugins import PluginCache

PLUGIN_DIR = Path(__file__).parent
CATEGORIES = ("probes", "detectors", "buffs")


def register() -> dict[str, list[str]]:
    """Make `garak.<category>.kaavali` importable and known to garak; return the names."""
    cache = PluginCache.instance()
    names: dict[str, list[str]] = {}
    for category in CATEGORIES:
        package = importlib.import_module(f"garak.{category}")
        folder = str(PLUGIN_DIR / category)
        if folder not in package.__path__:
            package.__path__.append(folder)
        module = importlib.import_module(f"garak.{category}.kaavali")
        names[category] = []
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and not name.startswith("_"):
                key = f"{category}.kaavali.{name}"
                cache[category][key] = PluginCache.plugin_info(cls)
                names[category].append(key)
    return names


REGISTERED = register()


def main(argv: list[str] | None = None) -> int:
    """garak's CLI with Kaavali's plugins available; `argv` defaults to `sys.argv[1:]`."""
    garak.cli.main(sys.argv[1:] if argv is None else argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
