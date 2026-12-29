# syntax=docker/dockerfile:1
FROM node:22.24.0-bookworm-slim AS ui-dev

WORKDIR /app/ui
COPY --chown=node:node ui/package.json ui/package-lock.json ui/.npmrc ./
RUN npm ci --ignore-scripts && chown -R node:node node_modules

USER node
EXPOSE 5173
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]


FROM python:3.13.18-slim-bookworm AS api-dev

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CLIP2RIG_MODELS=/opt/rig-models \
    CLIP2RIG_LOCOTRACK=/opt/locotrack

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl ffmpeg git libegl1 libgl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# cpu by default; compose.gpu.yaml builds the CUDA wheel (cu126 runs on NVIDIA
# drivers 560 and newer).
ARG TORCH_VARIANT=cpu
COPY requirements.txt /tmp/rig-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" "torch==2.14.1+${TORCH_VARIANT}" \
    && python -m pip install -r /tmp/rig-requirements.txt

RUN mkdir -p /opt/rig-models /opt/locotrack \
    && curl -fsSL --retry 2 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task' -o /opt/rig-models/pose_landmarker_full.task \
    && curl -fsSL --retry 2 'https://huggingface.co/spaces/hamacojr/LocoTrack/resolve/6b9382c/weights/locotrack_small.ckpt' -o /opt/rig-models/locotrack_small.ckpt \
    && printf '%s\n' \
       '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1  /opt/rig-models/pose_landmarker_full.task' \
       'da023594e6d6c05ecad9644efc1467545481cfa899e20730bd9fdce778ffa5ac  /opt/rig-models/locotrack_small.ckpt' | sha256sum -c - \
    && git -C /opt/locotrack init -q \
    && git -C /opt/locotrack fetch -q --depth=1 https://github.com/cvlab-kaist/locotrack.git 3385a233a270160b253a69050c6a3934527f7775 \
    && git -C /opt/locotrack checkout -q --detach FETCH_HEAD \
    && rm -rf /opt/locotrack/.git

RUN python -c 'from mediapipe.tasks.python.core.mediapipe_c_bindings import load_raw_library; load_raw_library()'

COPY docker/fetch_pose_models.py /tmp/fetch_pose_models.py
RUN python /tmp/fetch_pose_models.py

# MediaPipe already installs the contrib build of cv2. Use the same build for RTMLib.
# compose.gpu.yaml swaps in onnxruntime-gpu 1.26, the newest build that runs
# on the CUDA 12 libraries the cu126 torch wheel ships (1.28+ need CUDA 13).
ARG ONNXRUNTIME=onnxruntime==1.32.0
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install "${ONNXRUNTIME}" 'tqdm==4.70.1' \
    && python -m pip install --no-deps 'rtmlib==0.0.16'

# SAM 2.1 video object tracking for continuous subject masks. CPU build: the
# optional CUDA extension only speeds up mask hole filling.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'hydra-core==1.3.8' 'iopath==0.1.10' \
    && SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation \
       'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4' \
    && python -c 'import sam2, pathlib; assert (pathlib.Path(sam2.__file__).parent / "configs/sam2.1/sam2.1_hiera_t.yaml").is_file()'

RUN curl -fsSL --retry 2 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt' -o /opt/rig-models/sam2.1_hiera_tiny.pt \
    && curl -fsSL --retry 2 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt' -o /opt/rig-models/sam2.1_hiera_small.pt \
    && printf '%s\n' \
       '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69  /opt/rig-models/sam2.1_hiera_tiny.pt' \
       '6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38  /opt/rig-models/sam2.1_hiera_small.pt' | sha256sum -c -

# FAB (GPU build only) reads joints on frames RTMPose cannot: motion blur,
# glow effects, turned or curled bodies. Its weights and the gated SAM 3D Body
# config are not baked in; they are read from .runtime/fab at run time.
ARG WITH_FAB=0
ARG FAB_COMMIT=181e5bdc026cafa6144737a0a3984a13dfbb688f
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$WITH_FAB" = 1 ]; then \
      python -m pip install --no-deps --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" \
        "torchvision==0.29.1+${TORCH_VARIANT}" \
      && python -m pip install 'roma==1.8.0' 'einops==0.8.2' 'yacs==0.1.8' 'pytorch-lightning==2.6.6' \
        'timm==1.0.31' 'braceexpand==0.1.7' 'trimesh==5.2.2' \
      && python -m pip install --no-deps "git+https://github.com/noahcao/FAB.git@${FAB_COMMIT}" \
      && python -c 'import fab.predictor, torchvision'; \
    fi

# GPU build only: a C compiler lets torch.compile build Triton kernels for
# SAM 2's image encoder (64.5 -> 52 ms a frame on an RTX 3050 Ti).
RUN if [ "$TORCH_VARIANT" != cpu ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi

RUN groupadd --gid 1000 rig && useradd --uid 1000 --gid 1000 --create-home rig
USER rig
WORKDIR /workspace/clip2rig
EXPOSE 7840
CMD ["python", "server.py"]
