# FAB: files and the TensorRT engine

FAB reads joints after RTMPose (`clip2rig/pose/fab_reader.py`). The image built with `compose.gpu.yaml` holds the
`fab` package; everything large lives in `.runtime/fab/`:

## Get the files (once, by you)

The FAB weights are for **research and non-commercial use only** (their own `LICENSE`, and [THIRD_PARTY.md](../THIRD_PARTY.md)).
This project does not ship them and never downloads them by itself. Without them everything runs except the hard-frame
reader and the 3D export.

The image from `compose.gpu.yaml` already has the `hf` command. Run from the repository root with the server up.
It takes about 2.5 GB of disk.

```bash
C=clip2rig-api-1

# 1. Weights (1.7 GB) and their checksums. Read .runtime/fab/weights/LICENSE.
docker exec $C hf download noahcao/FAB --local-dir .runtime/fab/weights \
    --include "fab-l/*" --include "shared/detector.pt" --include "shared/smpl_fitter.pt" --include SHA256SUMS --include LICENSE
docker exec $C sh -c 'cd .runtime/fab/weights && sha256sum --ignore-missing -c SHA256SUMS'

# 2. SAM 3D Body's configuration and the MHR body model (0.7 GB). The first is behind a licence page: accept it at
#    https://huggingface.co/facebook/sam-3d-body-dinov3 and put a read token of your account in HF_TOKEN.
docker exec -e HF_TOKEN $C python -c 'import fab; fab.download_sam3d()'

# 3. The Unitree G1 description (51 MB). FAB-L has an output for that robot and does not load without its files.
docker exec $C sh -c 'git clone -q https://github.com/noahcao/FAB.git /tmp/fab-src \
    && git -C /tmp/fab-src checkout -q 181e5bdc026cafa6144737a0a3984a13dfbb688f \
    && bash /tmp/fab-src/scripts/download_g1.sh; rm -rf /tmp/fab-src'

docker compose -f compose.yaml -f compose.gpu.yaml restart api
```

Tested: the file list of step 1 (without downloading) and step 3 into an empty folder. **Not tested on a new machine**:
step 2, and the whole from start to end. <!-- check -->

## Settled: FAB reads every joint of every frame

Do not reopen this without new evidence. `CLIP2RIG_FAB_ALL=0` (FAB only re-reads the frames RTMPose rejected) stays
available for experiments and is not the default. Measured in 2026-12 on the served rig, from the original videos:

- Blind pairs judged by the `output-qc` agent, one pass, against FAB-on-retry with another first reader (so the two
  settings are not isolated): the default was right on 94% of 100 random frames against 77%, and on 92% of the 50
  most different frames against 48%.
- Another clip, 75 audit frames, both settings on the same first reader: 69% right against 57% (that run changed only
  FAB's setting).
- FAB-on-retry also loses the body facing (313 frames down to 21 on one clip, 288 to 0 on another), the frames
  marked as disputed between readers, and the second reading that left/right labelling uses.

## Parts the reading never calls

Only the body is read, so `fab_body.py` keeps these off the card: the hand head, hand decoder and the other `*_hand`
modules, both TorchScript copies of the rig (`head_pose.mhr`, `head_pose_hand.mhr`; the eager `full_mhr` is what runs),
the dense form of the sparse corrective matrices and `keypoint_mapping` where `full_mhr` has its own. They are not
moved to the card at load, and calling one raises. 862 MB instead of 2874 MB after a load. Applies to fab-l with
PyTorch; the engine reader and other FAB models keep everything. The dense matrix (483 MB) is still on the card for a
moment inside FAB's loader, while it makes the sparse one.

## The reader kept between jobs

A job releases the reader after each person, and `fab_park.py` keeps its modules without their large weights. The next
load reads those again from `model.pt` (and from `mhr_model.pt` only for a reader that holds a rig). The sparse
corrective matrix (93 MB) waits on the host; about 9 MB stay on the card.

Every parameter, buffer and plain tensor is fingerprinted on the card at the first release and compared after each
refill. A print that differs, a file whose size or time changed, or an error means a full load, with one line in the log;
after a mismatch or an error the process loads in full from then on. A full card is raised as before and the reader stays
parked. The engine reader is not kept. `CLIP2RIG_FAB_REVIVE=0` switches this off.

## The recorded forward

Reading with PyTorch, the body network's forward is recorded in a CUDA graph on the first frame of a run and replayed
(`Replayed` in `fab_reader.py`): the same kernels, so the same joints, while the host no longer launches every kernel.
It takes about 1 s to record. `CLIP2RIG_FAB_GRAPH=0` reads eagerly. All graphs are
recorded on one stream: cuBLAS keeps a workspace for each stream, so a stream per job held 20 MB of the card more after
every job.

A recording can fail on a full card, and that used to leave the process reading every joint 1 to 5 px off until it
ended. PyTorch keeps, per thread, the cuDNN engine each convolution runs with; when the first one fails for want of
memory it takes the next that runs, without saying so, and keeps it (`run_single_conv` in
`aten/src/ATen/native/cudnn/Conv_v8.cpp`). The patch convolution's other engine reads differently. Shown with 30 MB of
the card free: readings 4.6 px off, right again under `cudnn.deterministic` (another cache key), off again without it,
right from a new thread. So:

- the graph is recorded in a thread of its own, and its engines go with it;
- it is recorded only with 400 MB of the card free (recording failed with 290 MB and succeeded with 300); a job that
  reads eagerly for lack of it logs the free MB once;
- after a recording, or a failed one, the first frame is read eagerly and from the graph again. When a reading stays more
  than .05 px from the one it is held to, three times running, or the graph cannot be replayed (other than for want of
  memory), the graph is dropped: the job reads on eagerly in a thread of its own, with one line in the log, and the next
  job records again. From then on that process makes its eager readings aside, as the job's thread may keep the engine.
  Out of memory is still an error, and the card is waited for. About one reading in a hundred is 1 px off by itself, so
  the reading others are held to is one that two of three agree on.

FAB's compiled path is not used, at any length of film (until 28 December, films with 600 frames or more to read were
compiled). Measured on an RTX 3050 Ti, per frame: eager 215 ms, graph 118, compiled 92, and 45 s to compile each time a
reader is made. Over 600 frames the graph is the faster (75 s against 110 with the load); at 3000 compiled is 8 %
faster. Against RTMPose-x on three films the two were equally accurate (0.067 torso lengths median) and 1.3 px apart,
less than one grey level of noise moves a reading (2 px). TensorRT's engine is another matter and is unchanged.

## Files

| path | holds |
|---|---|
| `weights/fab-l/model.pt`, `weights/shared/` | FAB weights (`FAB_WEIGHTS`) |
| `home_fab/sam-3d-body-dinov3/`, `home_fab/g1/` | SAM 3D Body config (gated) and assets (`FAB_HOME`) |
| `home_fab/engines/<gpu>/fab-l/body-m1.engine` + `.json` | TensorRT engine of the body network |
| `trt/` | TensorRT and its run-time libraries |

`model.pt` and `mhr_model.pt` are opened only when their sha256 is that of the published file (`SHA256` in
`clip2rig/pose/fab_park.py`), as reading a weight file can run code. A file is hashed once per server start and after
each change of its size or time: 2.5 s for both, 5 s from a cold disk. For another release, compare its hash with the
publisher's and add it there.

The last two are optional. Without them FAB reads with PyTorch, as before. With them FAB read 70 ms a frame instead of
159 on an RTX 3050 Ti laptop (4 GB), with a median joint difference of .005 torso lengths and p95 .019.

An engine only works on the GPU type, TensorRT version and weights file (path, size and modification time) it was
built from. Copying or re-downloading `model.pt` means building again. If the engine cannot be loaded or fails while
reading, the job log says why and the job finishes with PyTorch. The engine is off by default: set `CLIP2RIG_FAB_ENGINE=auto` to use an installed one.
It reads a frame about 90 ms faster, but on one drawn clip its small differences from PyTorch (torso-distance median
.0064) flipped left and right on frames 97-119, which PyTorch never does; two other clips agreed with PyTorch.
It does not change the server's host memory: after three jobs it held 9.4 GB with the engine and 10.5 GB without.

## Build and install on a new GPU or machine

Run from the repository root with the GPU free (stop other jobs). The API image and `.runtime/fab/weights` must
already be in place. Needed once:

- disk: 1.8 GB stays in `.runtime/fab/`;
- a work folder with about 8 GB free for the download, the ONNX export and the build. `/dev/shm` works on a machine
  with 32 GB of RAM and leaves the disk alone;
- about 13 GB of free RAM; the export takes about 12 min on the CPU, the build about 4 min on the GPU.

### 1. Get TensorRT 11.4.0.106 (the version FAB pins) into the work folder

The full `tensorrt-cu12-libs` wheel is a 4.4 GB download with builder files for every GPU generation. This takes only
the run-time libraries and the builder files of one generation, using HTTP range requests on NVIDIA's official wheel.

```bash
export WORK=/dev/shm/fab-trt ARCH=sm86   # sm75 Turing, sm80 A100, sm86 RTX 30, sm89 RTX 40, sm90 H100, sm120 RTX 50
mkdir -p $WORK/site $WORK/images $WORK/out
python3 -I - <<'PY'
import io, json, os, re, tarfile, urllib.request, zipfile

site, arch, version = os.environ["WORK"] + "/site", os.environ["ARCH"], "11.4.0.106"

def get(url, **headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers))

class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["content-length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at
    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at
    def readinto(self, buffer):
        if self.at >= self.size or not len(buffer): return 0
        data = get(self.url, Range=f"bytes={self.at}-{min(self.size, self.at + len(buffer)) - 1}").read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)

libs = f"https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-{version}-py3-none-manylinux_2_28_x86_64.whl"
wanted = ("__init__.py", "libnvinfer.so", "libnvinfer_plugin.so", "libnvonnxparser.so",
          f"builder_resource_{arch}.so", "builder_resource_ptx.so")
archive = zipfile.ZipFile(io.BufferedReader(Remote(libs), 8 << 20))
for name in archive.namelist():
    if "win_" not in name and ("dist-info" in name or any(part in name for part in wanted)):
        archive.extract(name, site)

# Python packages. cp313 matches the API image's Python.
for name, pinned in (("tensorrt-cu12-bindings", version), ("onnx", "1.21.0"), ("onnxscript", "0.7.2"),
                     ("onnx_ir", None), ("ml_dtypes", None)):
    info = json.load(get(f"https://pypi.org/pypi/{name}/{pinned + '/' if pinned else ''}json"))
    wheel = next(item for item in info["urls"] if item["filename"].endswith(".whl") and (
        "none-any" in item["filename"] or ("x86_64" in item["filename"]
        and any(tag in item["filename"] for tag in ("cp313-cp313-", "cp313-none", "cp312-abi3")))))
    zipfile.ZipFile(io.BytesIO(get(wheel["url"]).read())).extractall(site)

info = json.load(get(f"https://pypi.org/pypi/tensorrt-cu12/{version}/json"))
urls = [item["url"] for item in info["urls"] if item["packagetype"] == "sdist"]
if not urls:
    page = get("https://pypi.nvidia.com/tensorrt-cu12/").read().decode()
    found = re.search(rf'href="(tensorrt[_-]cu12-{re.escape(version)}\.tar\.gz)', page)
    urls = ["https://pypi.nvidia.com/tensorrt-cu12/" + found.group(1)]
with tarfile.open(fileobj=io.BytesIO(get(urls[0]).read()), mode="r:gz") as source:
    for member in source.getmembers():
        inside = member.name.split("/", 1)[-1]
        if inside.startswith("tensorrt/") and member.isfile():
            member.name = inside
            source.extract(member, site, filter="data")
PY
```

`ptx` (about 500 MB) is the builder's fallback for GPUs without compiled files of their own. Only RTX 30 (`sm86`) has
been built here.

### 2. Export and build

Put 3 or more PNG frames with a person in them into `$WORK/images`; the export is checked on them. Then, in a
throwaway container of the API image (no network, the repository read-only, so nothing in the running app changes):

```bash
fab_run() {
  docker run --rm --network none --memory 13g --memory-swap 13g --user "$(id -u):$(id -g)" \
    --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -v "$WORK":/work -v "$PWD":/workspace/clip2rig:ro -w /work/out \
    -e HOME=/work/out -e PYTHONPATH=/work/site -e HF_HUB_OFFLINE=1 \
    -e FAB_WEIGHTS=/workspace/clip2rig/.runtime/fab/weights -e FAB_HOME=/workspace/clip2rig/.runtime/fab/home_fab \
    clip2rig-api "$@"
}
fab_run python -m fab.trt_build export --model fab-l --mix 1 --images /work/images --batch 1 --out /work/out/body.onnx
fab_run python -m fab.trt_build build --onnx /work/out/body.onnx --out /work/out/body-m1.engine \
  --prec bf16 --scope fullbb_all
```

The export must end with `EXPORT OK`. The container has to see the repository at `/workspace/clip2rig`, as the app
does: the engine records the weights file's path.

`fab-build-trt` (the upstream script) does the same plus batch engines and a person detector. Neither is used here,
and it needs more packages.

### 3. Install

```bash
GPU=$(docker exec clip2rig-api-1 python -c 'from fab import paths; print(paths.gpu_slug(0))' | tail -1)
ENGINES=.runtime/fab/home_fab/engines/$GPU/fab-l
mkdir -p "$ENGINES" .runtime/fab/trt
(cd $WORK/site && cp -r tensorrt tensorrt_bindings tensorrt_libs tensorrt_cu12_*.dist-info "$OLDPWD/.runtime/fab/trt/")
rm .runtime/fab/trt/tensorrt_libs/libnvinfer_builder_resource_*      # only the build needs these
cp $WORK/out/body-m1.engine.json $WORK/out/body-m1.engine "$ENGINES/"
sha256sum $WORK/out/body-m1.engine "$ENGINES/body-m1.engine"         # must match
rm -rf "$WORK"
```

`fab_reader.py` adds `.runtime/fab/trt` to the end of `sys.path` when it exists; no image or environment change is
needed. A job that used the engine prints `FABPredictor: body backend .../body-m1.engine` in the API log.
