"""Find the joints of a document in a file's own hierarchy, by name."""

import re

from clip2rig.interchange.readback.expected import safe_name
from clip2rig.interchange.readback.report import require


def pick(candidates, wanted, taken):
    """The candidate (name, key) called wanted, or wanted_2 and so on when that name was in use."""
    pattern = re.compile(re.escape(safe_name(wanted)) + r"(_\d+)?")
    matches = [(name, key) for name, key in candidates if key not in taken and pattern.fullmatch(name)]
    matches.sort(key=lambda item: (item[0] != safe_name(wanted), item[0]))
    return matches[0][1] if matches else None


def joints(person, children, roots, prefix=""):
    """One key of the file per joint. children(key) -> [(name, key)] below it."""
    found, taken = [], set()
    for j, (name, parent) in enumerate(zip(person.bones, person.parents)):
        key = pick(roots if parent is None else children(found[parent]), prefix + name, taken)
        require(key is not None, f"{person.id}: joint {person.names[j]} is missing or connected wrongly")
        taken.add(key)
        found.append(key)
    return found
