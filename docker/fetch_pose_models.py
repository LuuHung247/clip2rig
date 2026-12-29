"""Fetch and verify the ONNX models used by subject tracking in Docker."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
import os


BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
MODELS = {
    "yolox-humanart-m.onnx": (
        "yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
    ),
    "rtmpose-m.onnx": (
        "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
    ),
    # Second reader for frames RTMPose-m rejects; used only on the GPU.
    "rtmpose-x.onnx": (
        "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
        "df0c0fa91e9870b1515dcaff741fd76cc753dcfb12786862f61b243bae81cd52",
    ),
}

if __name__ == "__main__":
    models_dir = Path(os.environ["CLIP2RIG_MODELS"])
    for filename, (archive_name, expected) in MODELS.items():
        with TemporaryFile() as download:
            with urlopen(f"{BASE}/{archive_name}", timeout=40) as response:
                copyfileobj(response, download)
            with ZipFile(download) as archive:
                member, = [name for name in archive.namelist() if name.endswith("/end2end.onnx")
                           or name == "end2end.onnx"]
                target = models_dir / filename
                with archive.open(member) as source, target.open("wb") as output:
                    copyfileobj(source, output)
        with target.open("rb") as file:
            from hashlib import file_digest
            if file_digest(file, sha256).hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch: {filename}")
