#!/usr/bin/env python3
"""Write VIDEO again to OUT without logos, captions and health bars.

  python3 tools/clean_video.py VIDEO OUT [--mask MASK.png | --boxes BOXES.json] [--report R.json]
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from clip2rig.clean import export, regions  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("out")
    parser.add_argument("--mask", help="one picture, white = remove, used on every frame")
    parser.add_argument("--boxes", help='JSON list of {"box": [x0,y0,x1,y1], "frames": [first, stop]} to remove')
    parser.add_argument("--report", help="write the report here as JSON")
    parser.add_argument("--save-masks", help="folder for one PNG per masked shot")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--no-lock", action="store_true", help="the caller already holds .runtime/gpu.lock")
    args = parser.parse_args()
    mask = None
    if args.mask:
        mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            parser.error(f"cannot read {args.mask}")

    def find(video, info):
        if args.boxes:
            spans, masks = regions.boxes(info, json.loads(Path(args.boxes).read_text()))
        else:
            spans, masks = regions.find(video, info)
        if args.save_masks:
            folder = Path(args.save_masks)
            folder.mkdir(parents=True, exist_ok=True)
            for index, found in masks.items():
                cv2.imwrite(str(folder / f"shot{index:03d}_{spans[index]['start']}.png"), found * 255)
        return spans, masks

    start = time.perf_counter()
    # A hand-made mask needs no GPU, so no lock while finding it.
    report = export.clean_video(args.video, args.out, mask, args.device, find=find if mask is None else None,
                                lock=not args.no_lock, find_uses_gpu=not args.boxes)
    report["seconds"] = round(time.perf_counter() - start, 1)
    report["peakRamMB"] = {who: resource.getrusage(kind).ru_maxrss // 1024 for who, kind in
                           (("python", resource.RUSAGE_SELF), ("ffmpegLargest", resource.RUSAGE_CHILDREN))}
    import torch

    if torch.cuda.is_available():
        report["peakVramMB"] = torch.cuda.max_memory_reserved() // 2 ** 20
    if args.report:
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    shown = {**report, "underPeople": {k: v for k, v in report.get("underPeople", {}).items() if k != "frames"}}
    print(json.dumps(shown, ensure_ascii=False))


if __name__ == "__main__":
    main()
