"""Every request that was accepted, until it has ended.

A request has its own id and a number given at acceptance, and keeps the body it
came with. Only that id is ever ended, after its own result is saved. It ends
once: done (answered, with a result or a reason), cancelled, or stopped, which
keeps it until a person runs it again or throws it away. A process killed at any
moment leaves it open, and the next start takes the open ones up in their order.
"""

from contextlib import closing, contextmanager
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
import uuid

log = logging.getLogger(__name__)

FILE = ".requests.db"       # beside the job folders
OPEN = ("waiting", "started")
CUT_SHORT = "Stopped when the server restarted. Press Run again."
TRIES = 2       # a request that had started this often may be what takes the server down
KEPT_ENDED = 500
ASIDE = ".requests.damaged-"
TOLD_SECONDS = 3 * 86400        # how long the page says that requests may have been lost
OUTDATED = "A newer fix exists."     # a stopped one that a later, finished change has overtaken
MARKING = ("run", "corrections")        # the kinds that carry a person's marks
# A joint edit replaces joint points only. Any other run replaces the anchors, and the points with them.
_POINTS = "({0}.kind='corrections' OR json_extract({0}.body, '$.payload.jointHints') IS NOT NULL)"


def sender_of(row):
    """Who sent the request of this row. One written before the rows said so is a person's unless it cannot be."""
    body = row["body"]
    if sender := body.get("sender"):
        return sender
    by = body.get("by") if row["kind"] == "corrections" else (body.get("payload") or {}).get("by")
    return "agent" if by == "agent" else "user"


# sender_of() as a query reads it
_PERSONS = ("COALESCE(json_extract({0}.body, '$.sender'), CASE WHEN COALESCE(json_extract({0}.body, "
            "CASE {0}.kind WHEN 'corrections' THEN '$.by' ELSE '$.payload.by' END), '') = 'agent' "
            "THEN 'agent' ELSE 'user' END) = 'user'")


def points_only(row):
    return row["kind"] == "corrections" or (row["body"].get("payload") or {}).get("jointHints") is not None


class Unavailable(Exception):
    """The database cannot be written: whatever needed to be noted was not."""


BROKEN = set()          # databases whose last write failed, for the page to say so


class Ledger:
    def __init__(self, folder):
        self.path = Path(folder) / FILE

    @contextmanager
    def _open(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE IF NOT EXISTS request (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE,"
                       " kind TEXT, owner TEXT, subject TEXT, body TEXT, state TEXT, tries INTEGER, reason TEXT)")
            yield db

    def _run(self, sql, values=(), rows=False):
        """One statement, committed at once. A file that is not there holds nothing."""
        try:
            if not self.path.exists():
                if rows:
                    return []
                if not sql.startswith("INSERT"):
                    return 0
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._open() as db:
                found = db.execute(sql, values)
                result = ([{**row, "body": json.loads(row["body"])} for row in found] if rows
                          else found.rowcount)
        except (sqlite3.Error, OSError, ValueError) as error:
            log.error("The request book %s failed: %s", self.path, error)
            if not rows:
                BROKEN.add(self.path)
            raise Unavailable(str(error)) from error
        if not rows:
            BROKEN.discard(self.path)
        return result

    def _list(self, sql, values=()):
        """Nothing, when it cannot be read: a page is still shown."""
        try:
            return self._run(sql, values, rows=True)
        except Unavailable:
            return []

    def _change(self, sql, values=()):
        """False when it could not be written. The row then stays as it was: what is applied to a job is
        told by the job's own file, so an open row left behind is never run over newer marks."""
        try:
            return bool(self._run(sql, values))
        except Unavailable:
            return False

    def check(self):
        """At start-up. A damaged database is moved aside, under a dated name, and an empty one begins."""
        try:
            if self.path.exists():
                with self._open() as db:
                    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise sqlite3.DatabaseError("quick_check failed")
                    for row in db.execute("SELECT body FROM request"):
                        json.loads(row["body"])
                    db.execute("PRAGMA user_version=1")        # a write
            BROKEN.discard(self.path)
        except (sqlite3.Error, OSError, ValueError) as error:
            damaged = isinstance(error, ValueError) or (isinstance(error, sqlite3.DatabaseError)
                                                        and not isinstance(error, sqlite3.OperationalError))
            log.error("The request book %s is %s: %s", self.path, "damaged" if damaged else "unusable", error)
            try:
                if not damaged:
                    raise error
                aside = self.path.with_name(f"{ASIDE}{time.strftime('%Y%m%d-%H%M%S')}.db")
                self.path.replace(aside)
                journal = Path(f"{self.path}-journal")
                if journal.exists():
                    journal.replace(f"{aside}-journal")
                os.utime(aside)         # its time says when it was set aside
            except (sqlite3.Error, OSError, ValueError):
                BROKEN.add(self.path)

    def lost(self):
        """The newest database set aside in the last days, or None."""
        recent = [path.stat().st_mtime for path in self.path.parent.glob(f"{ASIDE}*.db")]
        newest = max(recent, default=0)
        return newest if time.time() - newest < TOLD_SECONDS else None

    def broken(self):
        return self.path in BROKEN

    def add(self, kind, owner, body, subject=""):
        """owner: the video or scene it belongs to; subject: what a newer one of its kind replaces.
        The number only grows, also past a database that was set aside: results are saved with it."""
        request_id = uuid.uuid4().hex
        self._run("INSERT INTO request (seq, id, kind, owner, subject, body, state, tries) "
                  "SELECT MAX(COALESCE(MAX(seq), 0) + 1, ?), ?,?,?,?,?,'waiting',0 FROM request",
                  (int(time.time() * 1000), request_id, kind, owner, subject, json.dumps(body, ensure_ascii=False)))
        return request_id

    def get(self, request_id):
        """None when there is none; Unavailable when that cannot be told."""
        return next(iter(self._run("SELECT * FROM request WHERE id=?", (request_id,), rows=True)), None)

    def open(self):
        return self._list("SELECT * FROM request WHERE state IN (?,?) ORDER BY seq", OPEN)

    def stopped(self, owner=None):
        where, values = (" AND owner=?", (owner,)) if owner else ("", ())
        return self._list(f"SELECT * FROM request WHERE state='stopped'{where} ORDER BY seq", values)

    def amend(self, request_id, body):
        """What an open or stopped request holds, after part of it was taken back."""
        return self._move(request_id, "body=?", (*OPEN, "stopped"), json.dumps(body, ensure_ascii=False))

    def later(self, row):
        """The requests of this kind and owner accepted after this one, ended ones included."""
        return self._list("SELECT * FROM request WHERE kind=? AND owner=? AND seq>? ORDER BY seq",
                          (row["kind"], row["owner"], row["seq"]))

    def _move(self, request_id, change, states, *values):
        marks = ",".join("?" * len(states))
        return self._change(f"UPDATE request SET {change} WHERE id=? AND state IN ({marks})",
                            (*values, request_id, *states))

    def start(self, request_id):
        return self._move(request_id, "state='started', tries=tries+1", OPEN)

    def wait(self, request_id):
        """The server ends on purpose while it is under way: that start does not count."""
        return self._move(request_id, "state='waiting', tries=max(0, tries-1)", ("started",))

    def done(self, request_id, reason=None):
        """With no reason its result is saved: in the same write every older open request of the job whose
        marks this one replaces ends too, for the newer marks win. A person's is replaced only by a person's."""
        if reason is not None:
            ended = self._move(request_id, "state='done', reason=?", OPEN, reason)
        else:
            marks = ",".join("?" * len(MARKING))
            ended = self._change(
                f"UPDATE request SET state='done' WHERE state IN (?,?) AND (id=? OR (kind IN ({marks}) AND EXISTS "
                f"(SELECT 1 FROM request later WHERE later.id=? AND later.kind IN ({marks}) "
                "AND later.owner=request.owner AND later.seq>request.seq "
                f"AND (NOT {_POINTS.format('later')} OR {_POINTS.format('request')}) "
                f"AND (NOT {_PERSONS.format('request')} OR {_PERSONS.format('later')}))))",
                (*OPEN, request_id, *MARKING, request_id, *MARKING))
        if ended:
            self._change("DELETE FROM request WHERE state IN ('done','cancelled') AND seq NOT IN "
                         "(SELECT seq FROM request ORDER BY seq DESC LIMIT ?)", (KEPT_ENDED,))
        return ended

    def done_before(self, request_id):
        """Older open requests for the same thing: this newer one's result answers them."""
        return self._change("UPDATE request SET state='done' WHERE state IN (?,?) AND (kind, subject) IN "
                            "(SELECT kind, subject FROM request WHERE id=?) AND seq < "
                            "(SELECT seq FROM request WHERE id=?)", (*OPEN, request_id, request_id))

    def stop(self, request_id, reason):
        return self._move(request_id, "state='stopped', reason=?", OPEN, reason)

    def cancel(self, request_id):
        """Given up: from any state that has not ended, a stopped one included."""
        return self._move(request_id, "state='cancelled'", (*OPEN, "stopped"))

    def forget(self, request_id):
        """It was refused after all: never accepted."""
        self._change("DELETE FROM request WHERE id=?", (request_id,))
