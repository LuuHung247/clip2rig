"""Error answers and per-request caches."""

from flask import request

from demo.export_moho import MohoMismatch
from clip2rig import ledger
from clip2rig import reading
from clip2rig import scenes as scene_store
from clip2rig.web import webapp, request_book


@webapp.app.errorhandler(400)
@webapp.app.errorhandler(403)
@webapp.app.errorhandler(409)
def client_error(error):
    return {"error": getattr(error, "description", "The request is not valid.")}, error.code


@webapp.app.before_request
def list_scenes_once():
    scene_store.list_once(request.method == "GET")


@webapp.app.teardown_request
def list_scenes_again(_error):
    scene_store.list_once(False)


@webapp.app.errorhandler(reading.Unreadable)
def not_read(error):
    webapp.app.logger.warning("Refused: %s", error, exc_info=error.__cause__)
    return {"error": str(error)}, 503


@webapp.app.errorhandler(ledger.Unavailable)
def not_noted(_error):
    return {"error": request_book.NOT_NOTED}, 503


@webapp.app.errorhandler(scene_store.SceneCorrupt)
def scene_corrupt(error):
    return {"error": str(error)}, 500


@webapp.app.errorhandler(500)
def server_error(error):
    """Flask has logged the fault: say what it was instead of a bare page."""
    cause = getattr(error, "original_exception", None) or error
    if isinstance(cause, MohoMismatch):
        return {"error": str(cause)}, 500
    return {"error": f"The server failed ({type(cause).__name__}). Try again; if it still fails, tell whoever runs "
                     "clip2rig, with this sentence and the time it happened."}, 500


@webapp.app.errorhandler(413)
def too_large(_error):
    return {"error": "The file is over the 512 MB upload limit."}, 413
