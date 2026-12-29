#!/usr/bin/env python3
"""Give every stored job's caches their content names, once.

  python tools/link_caches.py --jobs DIR            list what would be done
  python tools/link_caches.py --jobs DIR --apply    do it

Caches were named by the preview's size and modification time; they are named by
its content now. While a preview still has the time its caches carry, they are
certainly its own, and get the new name as a second hard link. Nothing is
removed or changed. What cannot be decided is listed and left alone.

Runs inside the API container (needs the repo modules).
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip2rig.job_cache import OLD_NAME, content_name, link_once, old_caches, video_key  # noqa: E402


def run(jobs, apply):
    """{"link": [(job, old name, new name)], "undecided": [(job, why)]}; with
    apply the links are made and "link" holds those that were new."""
    result = {"link": [], "undecided": []}
    for folder in sorted(path for path in Path(jobs).iterdir() if (path / "cache").is_dir()):
        video = folder / "preview.mp4"
        try:
            if not video.is_file():
                if any(OLD_NAME.fullmatch(path.name) for path in (folder / "cache").glob("*.json")):
                    result["undecided"].append((folder.name, "no preview.mp4"))
                continue
            own, other = old_caches(video)
            if not own and not other:
                continue
            key = video_key(video, keep=apply)
            if not own:
                if not any((folder / "cache").glob(f"*-{key}.json")):
                    result["undecided"].append(
                        (folder.name, f"{len(other)} caches of the preview's size carry another time"))
                continue
            for path in own:
                target = content_name(path, key)
                if link_once(path, target) if apply else not target.exists():
                    result["link"].append((folder.name, path.name, target.name))
        except OSError as error:
            result["undecided"].append((folder.name, str(error)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", required=True, type=Path, help="the folder that holds the job folders")
    parser.add_argument("--apply", action="store_true", help="make the links; without it they are only listed")
    args = parser.parse_args()
    found = run(args.jobs, args.apply)
    for job, old, new in found["link"]:
        print(f"{'linked' if args.apply else 'would link'} {job}: {old} -> {new}")
    for job, why in found["undecided"]:
        print(f"cannot decide {job}: {why}")
    print(f"{len(found['link'])} links {'made' if args.apply else 'to make'}, "
          f"{len(found['undecided'])} jobs undecided")


if __name__ == "__main__":
    main()
