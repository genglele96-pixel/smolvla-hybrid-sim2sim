"""Shared settings for the dual-Panda experiment."""
import os
from pathlib import Path

ADAPTER_SHA256 = '826514c1e66230dd2e06453648143cb4d085ddce2ea3c01035aa800fa7196639'
BASE_REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
ENDPOINT = 'http://127.0.0.1:18241'


def robotwin_root():
    root = os.getenv('ROBOTWIN_ROOT')
    if not root:
        raise ValueError('Set ROBOTWIN_ROOT to the local RoboTwin checkout with installed assets')
    return Path(root).resolve()
