"""The camera of a scene of several people is solved after they are named.

The solve reads the members' rigs (their exact boxes are left out of the
background, the first one's torso scales the shots, their size is named), so
one made before the answers' re-runs is of the wrong rigs. And it cannot stop
part way: a solve under way keeps every answer's re-run waiting for all of it.
So it is parked, off the line, until nothing is left to name, or until nobody
has answered for `quiet` seconds: then it is made with the rigs there are.
"""

import logging
import threading
import time

log = logging.getLogger(__name__)
WORKING, ANSWERS = "working", "answers"     # what a scene still waits for; None: nothing
HELD = ("The camera is solved after the who-is-who questions are answered (or on its own after a while with no answer). "
        "To solve now, ask for the camera solve.")


class NamesFirst:
    def __init__(self, waits, quiet, clock=time.monotonic, tick=5.):
        """waits(scene id) -> WORKING, ANSWERS or None."""
        self.waits, self.quiet, self.clock, self.tick = waits, quiet, clock, tick
        self.lock = threading.RLock()
        self.scenes, self.parked, self.heard = {}, {}, {}
        self.thread = None

    def follow(self, folder, scene_id):
        with self.lock:
            self.scenes[str(folder)] = scene_id
            self.heard[scene_id] = self.clock()

    def touch(self, scene_id):
        """An answer, or work of the scene: the quiet time starts again."""
        with self.lock:
            if scene_id in self.heard:
                self.heard[scene_id] = self.clock()

    def due(self, folder):
        scene_id = self.scenes.get(str(folder))
        if scene_id is None:
            return True
        try:
            waits = self.waits(scene_id)
        except Exception:       # the quiet time still ends the wait
            log.warning("Cannot tell what scene %s waits for", scene_id, exc_info=True)
            waits = ANSWERS
        if waits == WORKING:
            self.touch(scene_id)
            return False
        return waits is None or self.clock() - self.heard[scene_id] >= self.quiet

    def holds(self, folder, submit, work, args):
        """Park work(*args) and say so, unless it is due now."""
        with self.lock:
            if self.due(folder):
                return False
            self.parked[str(folder)] = folder, submit, work, args
            if self.tick and self.thread is None:
                self.thread = threading.Thread(target=self._run, name="camera-after-names", daemon=True)
                self.thread.start()
            return True

    def waiting(self, folder):
        return str(folder) in self.parked

    def drop(self, folder):
        """This solve is held no more (called off, or asked for by name). True when it was parked."""
        with self.lock:
            self.scenes.pop(str(folder), None)
            return self.parked.pop(str(folder), None) is not None

    def release(self):
        """Put back in the line what is due."""
        with self.lock:
            for key, (folder, submit, work, args) in list(self.parked.items()):
                if self.due(folder):
                    del self.parked[key]
                    submit(work, *args)

    def _run(self):
        while True:
            time.sleep(self.tick)
            try:
                self.release()
            except Exception:
                log.exception("Cannot release a held camera solve")
