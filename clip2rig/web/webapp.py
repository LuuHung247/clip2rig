"""The Flask app and the folders it works in."""

import re

from flask import Flask

from clip2rig import web_guard
from clip2rig.pipeline import ROOT, RUNTIME


app = Flask("server", root_path=str(ROOT), static_folder=str(ROOT / "ui" / "dist" / "assets"), static_url_path="/assets")
app.config.update(MAX_CONTENT_LENGTH=512 * 1024 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
web_guard.install(app)
JOBS = RUNTIME / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


SCENES = RUNTIME / "scenes"


NOT_AN_OBJECT = {"error": "The data sent must be a JSON object."}, 400
