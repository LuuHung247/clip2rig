#!/bin/sh
# Fetch what the camera solver reads from .runtime, pinned and verified (about 1 GB):
#   docker exec clip2rig-api-1 sh tools/camera_setup.sh
# GeoCalib (which way is up): code Apache-2.0, weights CC BY 4.0, Veicht et al., ECCV 2024.
# TransNetV2 (where one shot becomes the next): MIT, Soucek and Lokoc; weights in the wheel.
# RAFT large (background on frames smeared by a fast pan, needs a GPU): torchvision, BSD-3-Clause.
# DISK and LightGlue (the same place seen from another angle, needs a GPU): Apache-2.0.
# Depth Anything 3 base (3D shots, needs an NVIDIA GPU): Apache-2.0.
# Without them the solver still runs: only hard cuts are found, shots get no horizon,
# and 3D shots fall back to 2D.
# Steps already done are skipped. An argument replaces the target folder.
set -eu
runtime=${1:-$(cd "$(dirname "$0")/.." && pwd)/.runtime}
geocalib=1dedb29f94fc11b896c5f572005978aeebccd67f
da3=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4

fetch() { # url file sha256
  if ! echo "$3  $2" | sha256sum -c --status 2>/dev/null; then
    mkdir -p "$(dirname "$2")"
    curl -fL --retry 2 -sS "$1" -o "$2.part"
    echo "$3  $2.part" | sha256sum -c --status || { echo "Wrong hash: $1" >&2; exit 1; }
    mv "$2.part" "$2"
  fi
  echo "ok  $2"
}

packages() { # folder, then pip requirements; the image already has their dependencies
  folder=$1; shift
  python -m pip install -q --no-deps --root-user-action=ignore --upgrade --target "$folder" "$@"
  echo "ok  $folder"
}

[ -d "$runtime/camera-site/geocalib" ] || packages "$runtime/camera-site" \
  "geocalib @ git+https://github.com/cvg/GeoCalib@$geocalib" kornia==0.9.2 kornia_rs==0.2.1
fetch https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar \
  "$runtime/camera-weights/geocalib-pinhole.tar" 86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac

fetch https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth \
  "$runtime/camera-weights/disk-depth.pth" 9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe
fetch https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth \
  "$runtime/camera-weights/disk_lightglue.pth" b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335

fetch https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth \
  "$runtime/camera-weights/raft_large_C_T_SKHT_V2-ff5fadd5.pth" ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322

wheel=transnetv2_pytorch-1.0.5-py3-none-any.whl
if [ ! -f "$runtime/camera-site/transnetv2_pytorch/transnetv2-pytorch-weights.pth" ]; then
  fetch "https://files.pythonhosted.org/packages/85/be/bb14f9015d357c9dff395a065bd658d1f7a199eb1f8d3abb9f4792416f11/$wheel" \
    "$runtime/camera-weights/$wheel" 9f8e72085526aaa95383d219b6750b1fa45b865fd10d840cafa12ef78ab3bf27
  # unpacked by hand: the wheel also carries a top-level tests/ folder that would shadow the repo's
  python -c 'import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as wheel:
    wheel.extractall(sys.argv[2], [n for n in wheel.namelist() if n.startswith("transnetv2_pytorch")])' \
    "$runtime/camera-weights/$wheel" "$runtime/camera-site"
fi
echo "ok  $runtime/camera-site/transnetv2_pytorch"

[ -d "$runtime/da3/site/e3nn" ] || packages "$runtime/da3/site" addict==2.4.0 e3nn==0.6.0
if [ ! -d "$runtime/da3/src/src/depth_anything_3" ]; then
  mkdir -p "$runtime/da3/src"
  git -C "$runtime/da3/src" init -q
  git -C "$runtime/da3/src" fetch -q --depth=1 https://github.com/ByteDance-Seed/Depth-Anything-3 "$da3"
  git -C "$runtime/da3/src" checkout -q --detach FETCH_HEAD
fi
echo "ok  $runtime/da3/src"
models=https://huggingface.co/depth-anything/DA3-BASE/resolve/main
fetch "$models/config.json" "$runtime/da3/base/config.json" 5e34115ebc17bd2d8d43033c5f72e9446ac8833fd61d3fa160b7e67e0bb5b7b5
fetch "$models/model.safetensors" "$runtime/da3/base/model.safetensors" e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5
