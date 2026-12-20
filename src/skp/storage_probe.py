"""Run with the project's interpreter to inspect installed library cache paths.

This module deliberately imports libraries only inside probe(), in a fresh child
process with the configured environment. No models or datasets are downloaded.
"""

import importlib.util
import json
import os
import sys


def probe():
    result = {
        "python": {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "version": sys.version.split()[0],
        },
        "libraries": {},
    }
    libraries = result["libraries"]
    if importlib.util.find_spec("huggingface_hub"):
        from huggingface_hub import constants

        libraries["huggingface_hub"] = {
            key: str(getattr(constants, key))
            for key in ("HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE")
            if hasattr(constants, key)
        }
    else:
        libraries["huggingface_hub"] = None
    if importlib.util.find_spec("datasets"):
        from datasets import config

        libraries["datasets"] = {"HF_DATASETS_CACHE": str(config.HF_DATASETS_CACHE)}
    else:
        libraries["datasets"] = None
    if importlib.util.find_spec("torch"):
        import torch.hub

        libraries["torch"] = {
            "hub": torch.hub.get_dir(),
        }
        try:
            from torch.utils.cpp_extension import get_default_build_root

            libraries["torch"]["extensions_base"] = (
                os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
            )
        except ImportError:
            # Compiling extensions is optional; ordinary torch training does not
            # require setuptools or the extension build toolchain.
            libraries["torch"]["extensions_base"] = os.environ.get(
                "TORCH_EXTENSIONS_DIR"
            )
            libraries["torch"]["extensions_status"] = "build tooling unavailable"
    else:
        libraries["torch"] = None
    if importlib.util.find_spec("matplotlib"):
        import matplotlib

        libraries["matplotlib"] = {
            "config": matplotlib.get_configdir(),
            "cache": matplotlib.get_cachedir(),
        }
    else:
        libraries["matplotlib"] = None
    return result


if __name__ == "__main__":
    print(json.dumps(probe()))
