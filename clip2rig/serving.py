"""Which process of a server is the one that serves."""

import os


def serving_process(env=os.environ):
    """With the reloader (CLIP2RIG_RELOAD=1) the program runs twice: a parent that only watches the files and a
    child that serves. Work started when the server starts belongs to the child: the parent does not see its
    jobs, and two processes would do the same work in the same folders."""
    return env.get("CLIP2RIG_RELOAD") != "1" or env.get("WERKZEUG_RUN_MAIN") == "true"
