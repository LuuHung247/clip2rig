#!/usr/bin/env python3
"""Download the optional OSNet weights and check them. Research use only: see
clip2rig/tracking/reid.py. Usage: fetch_reid.py [MODEL_DIR]"""

import hashlib
import os
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip2rig.tracking import reid  # noqa: E402


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["CLIP2RIG_MODELS"])
    with urlopen(reid.URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != reid.SHA256:
        sys.exit("Wrong hash, the file was not written.")
    (folder / reid.WEIGHTS).write_bytes(data)
    print(folder / reid.WEIGHTS)


if __name__ == "__main__":
    main()
