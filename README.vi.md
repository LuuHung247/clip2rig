# clip2rig: mã nguồn mở, từ video ra rig và motion capture cho Blender

**Rig cả một bộ phim, kể cả cắt cảnh: mỗi người giữ một rig, chỗ nào đoán đều hiện ra.**

![Trái: một phim sáu cảnh quay. Phải: rig của phim. Ann màu vàng, Ben màu xanh lá, Robo màu xanh dương ở mọi cảnh quay, chỗ đoán là nét đứt.](docs/media/demo.gif)

*Kết quả của công cụ khi không có FAB, không sửa tay. Trái: phim do chúng tôi dựng. Phải: rig của phim, nét đứt là đoán.
Công cụ mất Ann 10 khung khi Ben che cô, và mất Robo 3 khung.*

[English](README.md) · [Cách hoạt động](docs/METHOD.md) · [Cho agent](AGENTS.md) · [So với công cụ khác](docs/COMPARE.md)

## Có gì mới

**1. Qua cắt cảnh vẫn đúng người.** Đưa cả phim vào, nhận về một cảnh. Ở phim trên, Robo vắng ở cảnh quay 2 và 3, rồi quay lại ở
cảnh quay 4 trên cùng một rig. Trên các phim công cụ chưa từng gặp, agent ghép đúng 115 trên 117 cặp người và cảnh quay;
hai lần sai đều là người trông giống nhau.

![Khung cuối của cảnh quay 2 và khung ngay sau đó, nhìn từ phía khác. Ann và Ben vẫn giữ rig của mình.](docs/media/cut.jpg)

**2. Nó biết chỗ nào nó đoán.** Mỗi khớp ở mỗi khung hình đều ghi rõ đo được, suy ra hay mất: trong file, bằng nét đứt trên hình, và bằng một
thuộc tính có key trên xương trong Blender. Máy so rig với phim trước khi bạn phải so. File xuất ra mà đọc lại lệch quá 1 pixel (tính ở 1080 dòng) thì bị từ chối.

![Cẳng tay phải của Ben và cẳng tay trái của Ann bị che. Rig vẽ chúng bằng nét đứt.](docs/media/guess.jpg)

**3. Agent quyết định, model nhìn.** Claude Code hay Codex nhận vài tấm ảnh ghép có đánh số từng người và trả lời câu hỏi ngắn. Nó không xem
từng khung hình. Trên một phim đấm bốc 82 cảnh quay, chỉ dùng model thì 40 cảnh quay [không có rig](docs/METHOD.md#what-still-fails). Sau khi
agent chỉ hai võ sĩ, không còn cảnh nào.

**4. Có cả máy quay của phim.** Lia, nghiêng và zoom của từng cảnh quay được tính sau khi che người đi. Một file Blender chứa mọi người, mọi
cảnh quay và máy quay; trong Blender 5.2 các khớp chúng tôi so lệch dưới 0,01 pixel.

**5. Rồi đi vòng quanh cảnh đó.** Có FAB thì một lệnh đưa mọi người, mặt sàn và máy quay của phim vào một cảnh 3D theo mét, nên bạn đặt được
góc máy mới. Đoạn 11 giây ở trên mất 3 đến 8 phút. Lệnh liệt kê những khung nó phải đoán; điểm yếu là chiều sâu ([sai số](docs/METHOD.md#9-3d)).

![Một khung của cảnh quay 4. Trái là phim, giữa là rig 3D nhìn qua máy quay của phim, phải là cùng lúc đó nhìn từ bên cạnh, thấy cả máy quay.](docs/media/solid.jpg)

*Không sửa gì bằng tay. Xương, lưới sàn và máy quay được vẽ dày hơn trong Blender.*

Bám người và đọc khớp là việc của model do người khác làm: [SAM 2, RTMPose, FAB và nhiều model nữa](#ghi-công). Phần của chúng tôi là mọi thứ
nằm giữa chúng và một file dùng được.

## Một lần làm việc

Bạn nói: *"Rig Ann, Ben và con robot trong cuts.mp4 và cho tôi file cho Blender."* Đây là lần chạy đã làm ra phim ở trên: 11 giây,
sáu cảnh quay, ba nhân vật (`rigctl` là `python3 tools/rigctl.py`).

```text
$ rigctl upload cuts.mp4 --name three-people         một job sau 3 giây, tìm đủ 5 chỗ cắt
$ rigctl candidates JOB 0                            một ảnh có đánh số: 0 là Ann, 2 là Ben, 1 là Robo
$ rigctl declare JOB Ann=0:0 Ben=0:2 Robo=0:1 --name three-people
$ rigctl point SCENE --out point                     mỗi cảnh quay một ảnh: Ann ở đâu, Ben ở đâu, Robo ở đâu?
$ rigctl point-answer SCENE point/answers.json       18 câu trả lời, 3 câu là "không có ở đây"
$ rigctl point-check SCENE --out check               2 trang vẽ lại câu trả lời: khung nào cũng đúng người chưa?
$ rigctl point-checked SCENE check/checked.json      đúng. Bám người, đọc khớp và tự kiểm: 281 giây
$ rigctl camera JOB                                  2,5 phút: giải được 5 trên 6 cảnh quay; cảnh cuối máy giữ yên và bị đánh dấu
$ rigctl quality SCENE --scene                       kết luận LOOK: 5 chỗ nghi ngờ, mỗi chỗ một ảnh
$ rigctl motion-export SCENE --scene --format blender --out three-people.py        three-people.py.quality.json cũng ghi LOOK
```

Nên để một agent mới đọc các trang kiểm; ở đây vẫn là agent cũ. "Không chắc" cũng là một câu trả lời: khi đó câu hỏi chuyển cho bạn.

## Bắt đầu

Cần: Linux, card NVIDIA 4 GB, [Docker có NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
và khoảng 25 GB ổ trống.

```bash
git clone https://github.com/LuuHung247/clip2rig && cd clip2rig
RIG_UID=$(id -u) RIG_GID=$(id -g) docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait
docker exec clip2rig-api-1 sh tools/camera_setup.sh    # model cho máy quay, khoảng 1 GB, một lần
```

**Dùng agent.** Cài skill và MCP server, rồi nói điều bạn muốn như ở trên:

```bash
claude plugin marketplace add LuuHung247/clip2rig && claude plugin install clip2rig@clip2rig      # Claude Code
codex plugin marketplace add LuuHung247/clip2rig && codex plugin add clip2rig@clip2rig            # Codex
```

**Tự chạy.** `rigctl.py` chỉ cần Python 3, và có cả trang web ở <http://127.0.0.1:5173>. Phim một cảnh quay cần bốn lệnh:
`upload dance.mp4`, `candidates JOB` (một ảnh có đánh số người, và số khung F), `build JOB Ann=F:1 Ben=F:0`, `motion-export SCENE --scene --format all --out out/dance`.

## Bạn nhận được gì

| File | Bên trong |
|---|---|
| Script Blender (`.py`) | Mỗi người một armature, máy quay, mỗi cảnh quay một marker. Phẳng, như nhìn qua máy quay của phim |
| `.glb` | Cũng những người và máy quay đó, cho công cụ 3D khác |
| `motion.json` | Mọi khớp ở mọi khung kèm dấu của nó, máy quay, các điểm cắt ([định dạng](docs/interchange/FORMAT.md)) |
| `.bvh`, Spine, After Effects, Moho, `.csv` | Cùng chuyển động phẳng đó, cho hoạt hình 2D và cắt giấy. Riêng máy quay có thêm Nuke |
| 3D, `rigctl blender3d` | [Một script Blender](docs/motion3d/README.md) có đủ mọi người, máy quay di chuyển và mặt sàn theo mét, nhìn được từ mọi phía. Kèm một BVH cho mỗi người. Cần FAB |

## Kết quả

Tỉ lệ khung hình không phải sửa tay, do một AI agent thứ hai chấm từng khung mà không biết phim được làm thế nào.

| | Phim | Khung đúng |
|---|---|---|
| **Tốt** | Một người đi bộ, máy quay vòng quanh | 288 trên 288 |
| | Ba người nhảy, thấy toàn thân | 98,6 % |
| | Hai người đấu tập quyền anh, có cắt cảnh | 96 % và 99 % |
| | Parkour | khoảng 94 % |
| **Phải sửa** | Hai người ôm nhau nhảy và xoay | 82 % và 84 % |
| | Cảnh đánh dàn dựng ba người, nhiều cắt cảnh | 70 đến 86 % |
| | Hoạt hình 3D, năm người đứng sát nhau | 68 %, một người chỉ 28 % |
| **Đừng thử** | Breakdance dưới sàn, xoay người | 53 % |
| | Đấu kiếm vẽ tay | 35 % |

Trên card laptop 4 GB: 9 đến 12 giây xử lý cho mỗi giây phim và mỗi người. [Cách đo](docs/METHOD.md#how-we-judge).

### Agent tốn bao nhiêu

| Phim | Yêu cầu | Ngữ cảnh mới | Tự viết ra | Số ảnh | Số phút | Kết quả |
|---|---|---|---|---|---|---|
| 9,3 giây, hai võ sĩ quyền anh, 4 cảnh quay | rig phẳng | khoảng 116 nghìn token | 18 nghìn | 20 | khoảng 10 | Có file, kết luận FAIL: khoảng 8 khung một bộ xương nằm trên người kia |
| 11 giây, ba người, 6 cảnh quay | rig phẳng | khoảng 81 nghìn | | | khoảng 20, trong đó 7 phút bám người | Có file, kết luận FAIL: cảnh cuối không đo được máy quay (giờ đã đo được), và vài khung có người bị che sau người khác |
| cùng lần chạy đó, đến hết | rig phẳng và 3D | 111 nghìn | 27 nghìn | 41 | 37 | Như trên, thêm một BVH 3D cho mỗi người |

Mỗi lần là một agent mới, chỉ được đưa kho này và phim; "ngữ cảnh mới" là mọi thứ nó đọc, kể cả phần mở đầu của chính chương trình agent. Mới có hai phim và
một model, phim thứ hai chạy khi các câu thông báo đã được rút ngắn sau phim đầu; server lúc đó còn bận việc khác, nên số phút là mức trên.

## Giới hạn

- **Người trông giống nhau.** Với họ, 2 trên 18 lần chỉ bị sai, và ở một bộ thử sau chỉ 1 trong 4 phim đạt.
- **Phần 3D còn yếu.** Khớp lệch 6 đến 12 cm, chiều sâu trôi 8 đến 32 cm, và người bị khung hình cắt mất chân có thể bị ngả ra sau ([sai số](docs/METHOD.md#9-3d)).
- **Bộ xương, chưa phải nhân vật.** Không có ngón tay, không có nét mặt, và chuyển động chưa được đưa lên nhân vật.
- **Các kết quả trên dùng FAB** và phần lớn là phim cũng đã dùng khi làm công cụ. Phim của bạn sẽ kém hơn, không có FAB thì kém nữa; chưa đo kém bao nhiêu.
- Đấu vật, bóng đen ngược sáng và cảnh cận một phần cơ thể thì hỏng ([chỗ còn hỏng](docs/METHOD.md#what-still-fails)).
- Mới thử trên một máy: Linux, một card 4 GB. Không có card vẫn chạy, chậm hơn, bám người đơn giản hơn và chỉ tính máy quay 2D.
- Server chỉ dành cho máy của bạn: không có đăng nhập. Video tối đa 512 MB, và bạn phải có quyền dùng nó.

Có thể công cụ khác hợp với bạn hơn, nhất là khi chỉ có một người trong một cảnh quay hoặc bạn cần nhân vật hoàn chỉnh: [bản so sánh thẳng thắn](docs/COMPARE.md).

## Giấy phép

Mã của chúng tôi: [Apache-2.0](LICENSE). Kho này không chứa trọng số model nào. **FAB là tùy chọn và trọng số của nó chỉ dành cho nghiên cứu và
mục đích phi thương mại**; bạn [tự tải về](docs/fab.md). Không có FAB bạn vẫn được mọi thứ ở trên trừ phần 3D.
Ai làm gì, và bạn được bán gì: [THIRD_PARTY.md](THIRD_PARTY.md).

## Ghi công

[SAM 2](https://github.com/facebookresearch/sam2), [RTMPose](https://github.com/open-mmlab/mmpose), [FAB](https://github.com/noahcao/FAB),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [GeoCalib](https://github.com/cvg/GeoCalib), [TransNetV2](https://github.com/soCzech/TransNetV2),
[DISK](https://github.com/cvlab-epfl/disk), [LightGlue](https://github.com/cvg/LightGlue), [LocoTrack](https://github.com/cvlab-kaist/locotrack),
[MediaPipe](https://github.com/google-ai-edge/mediapipe), [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM). Trong phim demo: Rain Rig (CC) and
Security Bot Rig (CC-BY) Blender Foundation | [studio.blender.org](https://studio.blender.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); Adventurer by [Quaternius](https://quaternius.com), CC0;
chuyển động từ [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu). Góp sức: [CONTRIBUTING.md](CONTRIBUTING.md). Trích dẫn: [CITATION.cff](CITATION.cff).
