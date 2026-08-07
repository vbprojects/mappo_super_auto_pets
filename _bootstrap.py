"""
_bootstrap.py — self-contained import setup for the MAPPO project folder.

This project folder is fully self-contained: it carries its own copies of the
`sapai` game engine, the `sapai-gym` PettingZoo environment, and the shared
`model.py` / `sapai_model.py` modules. Because these packages are NOT pip
installed into the active Python environment, every script in this folder must
add the local `sapai/` and `sapai-gym/` directories to ``sys.path`` before
importing them.

Every numbered script in this folder starts with::

    import _bootstrap  # noqa: F401

which runs the path setup below. This keeps the folder portable — you can run
any script from anywhere without relying on a global install.

Usage:
    import _bootstrap
    from sapai_model import load_model
    from sapai_gym import SuperAutoPetsParallelEnv
"""

import os
import sys

# Absolute path of THIS folder (mappo_super_auto_pets/).
_HERE = os.path.dirname(os.path.abspath(__file__))

# The local copies of the game engine and the PettingZoo environment.
_LOCAL_PACKAGE_DIRS = [
    os.path.join(_HERE, "sapai"),      # sapai package (game engine)
    os.path.join(_HERE, "sapai-gym"),  # sapai_gym package (PettingZoo env)
]

for _d in _LOCAL_PACKAGE_DIRS:
    if _d not in sys.path:
        sys.path.insert(0, _d)
