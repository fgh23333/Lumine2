"""Pure-keyboard data collection and SFT dataset tools for Lumine2 (DW5)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_ROOT = REPO_ROOT / "client"
SERVER_ROOT = REPO_ROOT / "server"

for _path in (str(CLIENT_ROOT), str(SERVER_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
