"""Keep FAB's built modules after a release and refill their weights on the next load.

Every job releases the reader, as SAM 2 needs the card in between, and building it again took 10 s although the
modules come out the same every time. A parked reader has no large weight left on the card: each is
read again from the file it was made from, model.pt or the MHR rig's, or gathered from one that was; the sparse
corrective matrix, which no file stores (93 MB), waits on the host. Every tensor's
fingerprint is taken when the reader is first parked, and a refill that does not give all of them is thrown away: the
reader is then loaded in full, as before."""

import hashlib
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from clip2rig import card
from clip2rig.tracking.memory import give_back

# The rig's two copies in the model; their tensors keep the names they have in its file.
RIG_PREFIXES = ("body.head_pose.mhr.", "body.head_pose_hand.mhr.")
# FAB's dense copy of the rig holds the used columns of the rig's corrective matrix, 483 MB that no file stores.
GATHERED = "full_mhr.corr_w2"
GATHERED_FROM = "mhr.pose_correctives_model.pose_dirs_predictor.2.weight"
# What no file gives back stays on the host; a reader with more than this share of its weights there is not kept.
HOST_SHARE = .1
# Card memory a parked reader may still hold, as a share of its weights: more means something was not found.
LEFT_SHARE = .02
# Bytes fingerprinted at a time, a multiple of 4: the card has little room beside the reader.
PIECE = 1 << 24
ORIGIN = "_park_origin"
# The sparse form of the rig's corrective matrix, the one the reader multiplies with (FAB's sparse_correctives).
CSR = "corr_w2_csr"
# The published files: FAB's own SHA256SUMS, and MHR_SHA256 of its package. docs/fab.md
SHA256 = {
    "fab-h/model.pt": "cb788d437d9fc0b2981871d4ebc650f577939e37520e81a719e7d55a1d46cd8e",
    "fab-l/model.pt": "83531ac15212feb72aec8ba520e3e7bb19493e2263867bde1bf06d828a17fc6d",
    "fab-s/model.pt": "f09fc382bd524c0eb6f60f1031fddb2e4023ae0572d6815ab2e4e1753635aaff",
    "assets/mhr_model.pt": "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc",
}


@dataclass
class Origin:
    """What a reader was built from, noted right after its load."""
    stamps: tuple
    floor: int                  # card memory taken before the load
    attributes: list            # (object, its attributes then): what reading adds is dropped
    sparse: list                # modules that made a CSR matrix from a buffer at the load
    matrices: list = field(default_factory=list)    # (module, its device, prints), filled by the first park
    entries: list = field(default_factory=list)     # filled by the first park


@dataclass
class Entry:
    name: str
    tensor: object
    device: object
    dtype: object
    shape: object
    source: str = "host"        # "checkpoint", "rig", "gather" or "host"
    key: str = ""
    columns: object = None      # of the gathered matrix
    bytes: int = 0              # as loaded
    print: tuple = ()


class Mismatch(RuntimeError):
    """A refilled tensor is not the one that was parked."""


class UnknownWeights(OSError):
    """A weight file is not the published one. An OSError: the run is kept, to be made again with the right file."""


_checked = set()        # (path, size, time) of the files found to be the published ones
_lock = Lock()
_parked = None          # the one reader kept, with its origin
_off = False            # a refill or a park failed in this process: every load is a full one from then on


def forget():
    global _parked, _off
    _parked, _off = None, False


def files():
    from clip2rig.pose import fab_reader

    weights = Path(os.environ.get("FAB_WEIGHTS", "")) / fab_reader.MODEL
    home = Path(os.environ.get("FAB_HOME", "")) / "sam-3d-body-dinov3"
    return weights / "model.pt", home / "assets" / "mhr_model.pt", home / "model_config.yaml"


def stamps():
    """Size and time of every file a reader is built from, None for one that is not there."""
    found = []
    for path in files():
        try:
            seen = path.stat()
            found.append((str(path), seen.st_size, seen.st_mtime_ns))
        except OSError:
            found.append((str(path), None, None))
    return tuple(found)


def check_files():
    """Refuse a weight file that is not the published one before anything reads it, as reading it can run code.
    Hashed once for each state of a file in this process: 2.4 GB, 2.5 s, or 5 s from a cold disk."""
    for path in files()[:2]:
        if not path.is_file():
            continue        # FAB says what is missing
        seen = path.stat()
        state = str(path), seen.st_size, seen.st_mtime_ns
        if state in _checked:
            continue
        with path.open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != SHA256.get(f"{path.parent.name}/{path.name}"):
            raise UnknownWeights(
                f"FAB: file {path} is not the released one (sha256 {found}), so it is not opened. Delete it and download it again "
                "as docs/fab.md says. If it is another version you trust, add this hash to SHA256 in "
                "clip2rig/pose/fab_park.py")
        _checked.add(state)


def card_bytes():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0
    return torch.cuda.memory_allocated()


def walk(predictor):
    """(objects with attributes of their own, [(name, tensor)]) reachable from the predictor. One tensor under two
    names is listed once: tied weights stay tied."""
    import torch

    objects, tensors, seen = [], [], set()

    def add(name, tensor):
        if id(tensor) not in seen:
            seen.add(id(tensor))
            tensors.append((name, tensor))

    def visit(value, name):
        if isinstance(value, torch.Tensor):
            if value.layout == torch.strided:
                add(name, value)
            return
        if id(value) in seen or value is predictor.__dict__.get(ORIGIN):
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for key, item in list(value.items()):
                visit(item, f"{name}.{key}" if name else str(key))
        elif isinstance(value, (list, tuple)):
            for number, item in enumerate(value):
                visit(item, f"{name}.{number}")
        elif isinstance(value, torch.nn.Module) or value is predictor or \
                type(value).__module__.split(".")[0] == "fab":
            attributes = getattr(value, "__dict__", None)
            if attributes is not None:
                objects.append(value)
                visit(attributes, name)

    model = predictor.model
    # Parameters and buffers first, under the names the files know.
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        add(name, tensor)
    for name, module in model.named_modules():
        visit(module, name)
    visit(predictor, "predictor")
    return objects, tensors


def remember(predictor, seen, floor):
    """Note what a freshly loaded predictor was built from; seen: stamps() taken before the load."""
    import torch

    if not isinstance(getattr(predictor, "model", None), torch.nn.Module):
        return
    objects, _tensors = walk(predictor)
    sparse = [item for item in objects if item.__dict__.get(CSR) is not None]
    origin = predictor.__dict__[ORIGIN] = Origin(seen, floor, [], sparse)
    # The CSR matrices are not held here: a park moves them to the host and a refill back.
    origin.attributes = [(item, {name: value for name, value in item.__dict__.items() if name != CSR})
                         for item in objects]


def restore(origin):
    """Every object as it was after the load: what reading made and kept goes."""
    for item, attributes in origin.attributes:
        for name in [name for name in item.__dict__ if name not in attributes and name != CSR]:
            del item.__dict__[name]
        item.__dict__.update(attributes)


def sums(tensor):
    """Two sums over the bytes of a tensor, one weighted by position, left on its device. Each 8-byte word is mixed
    first: in plain sums two turned top bits, the signs of two floats, cancelled. This is a check against a refill
    gone wrong, not against bytes chosen to pass it."""
    import torch

    raw = tensor.detach().reshape(-1)
    raw = raw.view(torch.uint8) if raw.numel() else raw.new_empty(0, dtype=torch.uint8)
    if raw.storage_offset() % 8:
        raw = raw.clone()
    words = raw.numel() // 8
    totals = torch.zeros(2, dtype=torch.int64, device=raw.device)
    for start in range(0, words * 8, PIECE):
        piece = raw[start:min(words * 8, start + PIECE)].view(torch.int64)
        # the upper half added into the lower: it grows with the word, so no two words mix alike
        mixed = (piece >> 32).add_(piece)
        place = torch.arange(start // 8, start // 8 + piece.numel(), device=raw.device)
        totals[0] += mixed.sum()
        totals[1] += (mixed * (2 * place + 1)).sum()
    tail = raw[words * 8:].long()
    totals[0] += tail.sum()
    totals[1] += (tail * torch.arange(1, tail.numel() + 1, device=raw.device)).sum()
    return totals


def fingerprints(tensors):
    """One print for each tensor: another value, order, size or type gives another. The card is waited for once,
    not for every tensor."""
    import torch

    totals = [sums(tensor) for tensor in tensors]
    found = [None] * len(totals)
    for device in {total.device for total in totals}:
        places = [number for number, total in enumerate(totals) if total.device == device]
        for number, pair in zip(places, torch.stack([totals[number] for number in places]).tolist()):
            found[number] = (str(tensors[number].dtype), tuple(tensors[number].shape), *pair)
    return found


def used_columns(matrix):
    """The columns of a matrix that are not all zero, a few rows at a time."""
    import torch

    used = torch.stack([rows.ne(0).any(0) for rows in matrix.split(2048)]).any(0)
    return torch.nonzero(used).flatten().cpu()


def csr_parts(module):
    matrix = getattr(module, CSR)
    return [matrix.crow_indices(), matrix.col_indices(), matrix.values()]


def plan(predictor):
    """Where every tensor of the predictor comes from, and its fingerprint."""
    import torch

    checkpoint = set(torch.load(str(files()[0]), map_location="cpu", weights_only=True, mmap=True)["model"])
    _objects, tensors = walk(predictor)
    entries = []
    named = dict(tensors)
    for name, tensor in tensors:
        entry = Entry(name, tensor, tensor.device, tensor.dtype, tensor.shape,
                      bytes=tensor.numel() * tensor.element_size())
        prefix = next((prefix for prefix in RIG_PREFIXES if name.startswith(prefix)), None)
        if name in checkpoint:
            entry.source, entry.key = "checkpoint", name
        elif prefix:
            entry.source, entry.key = "rig", name[len(prefix):]
        elif name.endswith(GATHERED):
            whole = name[:-len(GATHERED)] + GATHERED_FROM
            if whole in named:
                entry.source, entry.key = "gather", whole
                entry.columns = used_columns(named[whole].detach())
        entries.append(entry)
    for entry, print_ in zip(entries, fingerprints([entry.tensor for entry in entries])):
        entry.print = print_
    check_keepable(entries)
    return entries


def check_keepable(entries):
    """Refuse what a refill could not give back as it was."""
    memory = [entry.tensor.untyped_storage().data_ptr() for entry in entries if entry.tensor.numel()]
    if len(set(memory)) != len(memory):
        raise Mismatch("some weights share memory")
    if not all(entry.tensor.is_contiguous() for entry in entries):
        raise Mismatch("some weights are not contiguous")
    host = sum(entry.bytes for entry in entries if entry.source == "host")
    total = sum(entry.bytes for entry in entries)
    if host > HOST_SHARE * total:
        raise Mismatch(f"{host >> 20} of {total >> 20} MB of weights come from no file")


def empty(origin):
    """Take the large weights away and the others to the host."""
    import torch

    for module in origin.sparse:
        if getattr(module, CSR) is not None:
            setattr(module, CSR, getattr(module, CSR).cpu())
    for entry in origin.entries:
        if entry.source == "host":
            entry.tensor.data = entry.tensor.data.cpu()
        else:
            entry.tensor.data = torch.empty(0, dtype=entry.dtype)
    give_back()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def park(predictor):
    """Keep predictor without its large weights for the next load. True when it is kept; never raises: it
    runs on the way out of a job."""
    global _parked, _off
    origin = getattr(predictor, "__dict__", {}).get(ORIGIN)
    if (origin is None or _off or os.environ.get("CLIP2RIG_FAB_REVIVE", "1") == "0"
            or str(getattr(predictor, "backend", "")).endswith(".engine")):
        return False
    try:
        with _lock:
            predictor.body_graph = None
            restore(origin)
            origin.entries = origin.entries or plan(predictor)
            origin.matrices = origin.matrices or [
                (module, getattr(module, CSR).device, fingerprints(csr_parts(module))) for module in origin.sparse]
            empty(origin)
            left = card_bytes() - origin.floor
            if left > LEFT_SHARE * sum(entry.bytes for entry in origin.entries):
                raise Mismatch(f"{left >> 20} MB stay on the card")
            _parked = predictor
        return True
    except Exception as error:
        _off, _parked = True, None
        logging.warning("FAB: the reader is not kept for the next load (%s); loading in full from now on", error,
                        exc_info=not isinstance(error, Mismatch))
        return False


def fill(entry, value):
    entry.tensor.data = value


def fill_matrix(module, matrix):
    setattr(module, CSR, matrix)


def refill(origin):
    """Read every weight back, in the type and on the device it had."""
    import torch

    entries, (weights, rig_file) = origin.entries, files()[:2]
    by_source = {source: [entry for entry in entries if entry.source == source]
                 for source in ("checkpoint", "rig", "host", "gather")}
    with ThreadPoolExecutor(max_workers=1) as beside:     # the rig's file is read while model.pt is copied
        # not at all for the body-only reader, which holds no rig
        reading = beside.submit(torch.jit.load, str(rig_file), map_location="cpu") if by_source["rig"] else None
        state = torch.load(str(weights), map_location="cpu", weights_only=True, mmap=True)["model"]
        for entry in by_source["checkpoint"]:
            # converted before the copy: half the bytes on the bus for the backbone
            fill(entry, state[entry.key].to(device=entry.device, dtype=entry.dtype, copy=True))
        del state
        rig = reading.result() if reading else None
    del reading
    stored = dict(list(rig.named_parameters()) + list(rig.named_buffers())) if rig else {}
    first = {}
    for entry in by_source["rig"]:
        if entry.key in first:
            fill(entry, first[entry.key].clone())       # the second copy is made on the card
        else:
            first[entry.key] = stored[entry.key].detach().to(entry.device, copy=True)
            fill(entry, first[entry.key])
    del rig, stored, first
    for entry in by_source["host"]:
        fill(entry, entry.tensor.data.to(entry.device))
    for module, device, _prints in origin.matrices:
        fill_matrix(module, getattr(module, CSR).to(device))
    tensors = {entry.name: entry.tensor for entry in entries}
    for entry in by_source["gather"]:
        whole = tensors[entry.key].detach()
        fill(entry, whole.index_select(1, entry.columns.to(whole.device)))
    found = fingerprints([entry.tensor for entry in entries])
    wrong = [entry.name for entry, print_ in zip(entries, found)
             if entry.tensor.device != entry.device or print_ != entry.print]
    wrong += [f"sparse matrix {number}" for number, (module, device, prints) in enumerate(origin.matrices)
              if getattr(module, CSR).device != device or fingerprints(csr_parts(module)) != prints]
    if wrong:
        raise Mismatch(f"{len(wrong)} refilled weights do not match ({', '.join(wrong[:3])})")


def discard(predictor):
    """Give up a reader that will not be filled: no weight stays with it, and nothing but the caller holds it. The
    full load that follows needs the card, and the reader's origin refers back to it, a cycle."""
    origin = predictor.__dict__.pop(ORIGIN)
    empty(origin)
    for module in origin.sparse:
        setattr(module, CSR, None)


def revive():
    """The parked predictor with all its weights, or None: load in full. A full card is raised, the reader
    staying parked: it is waited for and asked again."""
    global _parked, _off
    with _lock:
        predictor, _parked = _parked, None
        if predictor is None:
            return None
        import torch

        origin = predictor.__dict__[ORIGIN]
        if stamps() != origin.stamps:
            logging.warning("FAB: a file the reader was built from has changed; loading in full")
            discard(predictor)
            return None
        try:
            # weights made under inference mode could not be written again
            with torch.inference_mode(False), torch.no_grad():
                refill(origin)
        except Exception as error:
            full_card = card.out_of_memory(error)
            if not full_card:
                _off = True
                logging.warning("FAB: the kept reader could not be refilled (%s); loading in full from now on", error,
                                exc_info=not isinstance(error, Mismatch))
            error.__traceback__ = None      # its frames hold half-made tensors: gone before the card is emptied
            if full_card:
                empty(origin)
                _parked = predictor
                raise error
            discard(predictor)
            return None
        return predictor            # the rig file's 700 MB are given back by the reader, which follows
