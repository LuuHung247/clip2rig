"""What the list of products derives from files, kept under the stamps of the files it was
read from and derived again only when one of them differs. No time limit.

The list is asked for often, while other threads of the server build exports. A thread that
reads a file there gives up the interpreter and waits to get it back, thousands of times over
for a list read from disk: an unchanged job costs only the looks at its stamps.
"""

import os
import pickle

from clip2rig import reading


def stamp(path):
    """What differs once a file or folder is written, replaced, added or gone."""
    try:
        found = os.stat(path)
    except OSError as error:
        reading.failed(error)
        return None
    # the change time too: a copy that keeps size and modification time still differs in it
    return found.st_mtime_ns, found.st_size, found.st_ino, found.st_ctime_ns


class Kept:
    """One value per key. derive() gives (value, [(path, stamp), ...]); each stamp is taken
    before its file is read, so a change while reading is seen by the next call. An empty
    list keeps nothing, and neither does a derive() during which a read failed (reading): what
    it gave then is right for this caller at most. Each caller gets its own copy, which it may
    alter. Threads may ask at the same time: at worst both derive."""

    def __init__(self):
        self.entries = {}

    def get(self, key, derive):
        entry = self.entries.get(key)
        if entry and all(stamp(path) == was for path, was in entry[0]):
            return pickle.loads(entry[1])
        before = reading.failures()
        value, seen = derive()
        if seen and reading.failures() == before:
            self.entries[key] = seen, pickle.dumps(value, pickle.HIGHEST_PROTOCOL)
        else:
            self.entries.pop(key, None)
        return value

    def only(self, keys):
        for key in list(self.entries):
            if key not in keys:
                self.entries.pop(key, None)


def seen(*paths):
    return [(path, stamp(path)) for path in paths]


class Listing:
    """All the list keeps: the names in the job folder, what was read of each job, and what
    the cast answers say of who is not where."""

    def __init__(self):
        self.names, self.files, self.absent = Kept(), Kept(), Kept()

    def jobs(self):
        return {os.path.basename(key) for key in self.files.entries}

    def clear(self):
        for kept in (self.names, self.files, self.absent):
            kept.entries.clear()
