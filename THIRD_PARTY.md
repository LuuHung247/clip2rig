# Models, libraries and their licences

Read on 28 December 2026 in the licence files and model pages of each project. This page is a guide, not legal
advice. If money depends on it, read the licence yourself or ask a lawyer. Licences of future versions can differ:
the versions are pinned in `Dockerfile`, `docker/fetch_pose_models.py` and `tools/camera_setup.sh`.

## Can I use the results in a film I sell?

| Your setup | Short answer |
|---|---|
| Without FAB (the default until you download its weights) | The licences of the code and of the weights allow it. GeoCalib asks for credit (CC BY 4.0). One open question: some weights were trained on datasets for research only, see [Unsure](#unsure) |
| With FAB | **No.** The FAB weights are for research and other non-commercial work. Joints read with FAB, and so every export made from them, come from those weights |
| True 3D (`tools/motion3d.py`) | **No.** It reads the 3D pose with FAB |

FAB is used when its files are in `.runtime/fab` and a CUDA card is present. To be sure that a job never used it, set
`CLIP2RIG_FAB=0` for the `api` service in `compose.yaml` and run the job again from the video.

You also need the right to use the video itself. A rig made from someone else's film or dance is not covered by any
licence on this page.

## Models

Nothing in this table is in the repository. "When" says what downloads it.

| Model, use here | When | Code | Weights | Selling results |
|---|---|---|---|---|
| [SAM 2.1](https://github.com/facebookresearch/sam2) tiny and small: follow a person | image build | Apache-2.0 | Apache-2.0 | allowed |
| [YOLOX-m, HumanArt](https://github.com/open-mmlab/mmpose): find people | image build | Apache-2.0 | OpenMMLab file, no separate licence found | [unsure](#unsure) |
| [RTMPose m and x](https://github.com/open-mmlab/mmpose): 2D joints | image build | Apache-2.0 | OpenMMLab file, no separate licence found | [unsure](#unsure) |
| [MediaPipe Pose Landmarker](https://github.com/google-ai-edge/mediapipe) | image build | Apache-2.0 | Apache-2.0 by the project; we did not find a separate statement for the file | allowed as far as we can see |
| [LocoTrack](https://github.com/cvlab-kaist/locotrack) small: follow points | image build | Apache-2.0 | Apache-2.0 (licence field of the space it is downloaded from) | allowed |
| [Depth Anything 3 base](https://huggingface.co/depth-anything/DA3-BASE): 3D camera | `camera_setup.sh` | Apache-2.0 | Apache-2.0 for **base**; larger versions differ | allowed |
| [GeoCalib](https://github.com/cvg/GeoCalib): which way is up, lens | `camera_setup.sh` | Apache-2.0 | CC BY 4.0 | allowed, with credit: Veicht et al., GeoCalib, ECCV 2024 |
| [TransNetV2](https://github.com/soCzech/TransNetV2): find cuts | `camera_setup.sh` | MIT | MIT, in the package | allowed |
| [DISK](https://github.com/cvlab-epfl/disk) and [LightGlue](https://github.com/cvg/LightGlue): match two views | `camera_setup.sh` | Apache-2.0 | Apache-2.0 | allowed |
| [RAFT large](https://github.com/pytorch/vision) (torchvision): background motion | `camera_setup.sh` | BSD-3-Clause | published with torchvision, no separate licence found | allowed as far as we can see |
| [LaMa](https://github.com/advimman/lama), file from [video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover): remove a logo (optional) | you, by hand (`docs/clean.md`) | Apache-2.0 | Apache-2.0 by the project | allowed as far as we can see |
| [FAB-L](https://github.com/noahcao/FAB): joints on hard frames, 3D pose (optional) | **you, by hand** | Apache-2.0, with parts under the SAM License and the DINOv3 License | **own licence: research and non-commercial use only** | **not allowed** |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) configuration (needed by FAB) | **you, by hand**, after accepting its terms | SAM License | SAM License | see the FAB row |
| [MHR](https://github.com/facebookresearch/MHR) body model (needed by FAB) | you, with FAB | Apache-2.0 | Apache-2.0 | see the FAB row |
| OSNet: compare clothes (off, experiment) | `tools/fetch_reid.py` | MIT | trained on MSMT17, a dataset for research | do not |

### FAB, in more detail

The weights carry their own licence file (`LICENSE` beside them). In our words:

- They derive from SAM 3D Body and DINOv3, so those two licences come along, with their bans on military use, weapons and
  espionage.
- Their own part limits all FAB weights to research and non-commercial use, because of the data they were trained on.
- Terms passed on from the Embody 3D dataset name "commercial or production use" as forbidden, and also, among other
  things, surveillance, biometric processing, identifying people and deepfakes.
- The person detector in the package has a history with AGPL code. We do not load that detector.

This tool never downloads FAB for you and does not contain it. What works without it is in [README.md](README.md).

#### Does the licence reach the rig you get out?

**Unclear, so treat a rig read with FAB as non-commercial, and do not hand it out as a free sample.** Lines without a file name are those of
[WEIGHTS_LICENSE](https://github.com/noahcao/FAB/blob/181e5bdc026cafa6144737a0a3984a13dfbb688f/WEIGHTS_LICENSE) at the version we pin.

| Line | Text | What it means for a rig or BVH |
|---|---|---|
| 157 | "the FAB Weights may be used, reproduced, modified and distributed for research and other non-commercial purposes only" | Clear: *making* the rig is a use of the weights, so it must be non-commercial |
| 205 | "may be used only for noncommercial research purposes (research not primarily intended for or directed towards commercial advantage)" | Narrower than line 157: research only. Line 196 says "Stricter upstream terms prevail" |
| 158 | "Any distribution of the FAB Weights or of works derived from them must carry this licence, including this restriction." | **Unclear**: the text does not say whether joints read with the weights are a "work derived from them" |
| 207 | "neither they nor works derived from them may be distributed or made available for any of the uses prohibited", the first being "commercial or production use" (line 210) | **Unclear** for the same reason |
| [NOTICE](https://github.com/noahcao/FAB/blob/181e5bdc026cafa6144737a0a3984a13dfbb688f/NOTICE) 12 | "All model weights (including the person detector and the SMPL fitters) and exports derived from them use WEIGHTS_LICENSE." | **Unclear**: "exports" may mean only the weights converted to another file format, or also what the model puts out |
| 195 | "When sharing detector weights or publishing results, credit FAB and Ultralytics YOLO, and include this licence." | A condition on published results. It stands in the part on FAB's person detector, which we do not load. **Unclear** whether it covers other results |
| 50, 113 | SAM and DINOv3: "If you submit for publication the results of research [...] you must acknowledge the use" | Clear for research papers: name SAM 3D Body and DINOv3 |
| 63, 135 | SAM and DINOv3: you own "derivative works and modifications [...] made by you" | Says nothing about output by name |
| 57, 127 | SAM and DINOv3: "ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN 'AS IS' BASIS" | No warranty. The only places where output is named |

No line says that output is free of conditions, and none says who owns it. Ask FAB's authors if you need an answer.
The demo picture, and the viewer and sample files in `site/`, are made **without** FAB.

## Libraries

| Library | Licence |
|---|---|
| PyTorch, torchvision | BSD-3-Clause; the CUDA wheels also carry NVIDIA's libraries under NVIDIA's terms |
| ONNX Runtime | MIT |
| OpenCV (contrib) | Apache-2.0 |
| NumPy, SciPy | BSD-3-Clause |
| Flask | BSD-3-Clause |
| rtmlib, kornia, timm, PyTorch Lightning | Apache-2.0 |
| Hydra, iopath, einops, trimesh, braceexpand, e3nn, addict | MIT |
| roma | BSD-3-Clause |
| yacs | Apache-2.0 (its repository; the installed package does not say) |
| tqdm | MPL-2.0 and MIT |
| FFmpeg (Debian package in the image, run as a program) | LGPL/GPL, see Debian's copyright file |
| React | MIT |
| [GSAP](https://gsap.com/standard-license/) (animation in the web page) | **not open source**: free of charge, but not for tools that let people build visual animations without code in competition with Webflow's. npm installs it; it is not copied into this repository. See [Unsure](#unsure) |
| IBM Plex Sans | OFL-1.1 |
| [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM) (`third_party/dam4sam`, in the repository) | Apache-2.0 |
| TensorRT (optional) | NVIDIA's own licence |

## Unsure

- **Training data of YOLOX and RTMPose.** The project's code is Apache-2.0 and its files come with no other
  terms that we found. The training sets include [Human-Art](https://github.com/IDEA-Research/HumanArt), whose page
  allows the dataset for non-commercial purposes. Whether such a term reaches a model trained on the data, or what you
  make with the model, is not settled law. We do not know the answer.
- **Weights without a licence of their own** (YOLOX, RTMPose, MediaPipe, RAFT, LaMa): we take the licence of the
  project that publishes them.
- **GSAP** only moves parts of our own web page (four files in `ui/`). We read its licence as allowing that. A product that
  ships this page inside a visual animation builder should read the licence again.
