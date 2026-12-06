# Bàn giao vận hành repo RCR

Đối chiếu trên máy hiện tại và các dịch vụ ngày **05/12/2026, giờ Việt Nam**. Người nhận cần quyền GitHub, bản sao source đang chạy và quyền vào đúng dịch vụ theo phần việc được giao. Các kết quả và quyết định nghiên cứu nằm trong [HANDOFF.md](../HANDOFF.md).

## Repo đang dùng và các kết nối

| Hệ thống | Địa chỉ và vai trò | Trạng thái đã kiểm tra |
| --- | --- | --- |
| Mac và ổ T9 | `/Volumes/T9/referential-composition-retrieval` là repo làm việc. `/Volumes/T9/Amazing/Datasets/PIPA/images` là nguồn ảnh. | Branch `main`, HEAD `3c0fc8d692f6afba086a77b1f9de7e424fa58145`. Worktree có thay đổi chưa commit, gồm code SigLIP 2 đang dùng. |
| GitHub | `https://github.com/longvu2005/referential-composition-retrieval.git` là remote `origin`. | Ref `origin/main` lưu trên máy trùng commit nền. Dùng thêm patch và file local ở mục bàn giao source để khôi phục worktree. |
| Server duyệt cặp câu | SSH `ubuntu@13.212.34.50` cổng `22`. Trên Mac mở `http://127.0.0.1:8092` qua tunnel SSH. | Tunnel đang kết nối. App `RCR Context Pair Review` trả HTTP 200. |
| GPU trực tiếp trên Vast.ai | SSH `root@90.84.236.149` cổng `10533`. Run nằm dưới `/workspace/runs/`. | SSH và `nvidia-smi` thành công. Máy `217a205c4c9a`, RTX 4060 8 GB. |
| GPU và lưu trữ trên Modal | Workspace `longvuai1812`, environment `main`, profile local `rcr-t4`. Workspace `vu181205`, environment `main`, dùng profile cùng tên. | Đã xác thực và đọc volume ở cả hai workspace. Xem nội dung từng bên ở mục Modal. |

SSH dùng khóa của người vận hành đã được cấp quyền trên máy đích. Modal dùng thông tin xác thực riêng của người nhận và quyền vào workspace tương ứng. Gửi tài liệu qua kênh nội bộ cùng quyền truy cập cần thiết. Alias SSH `runpod-tcp` trong `~/.ssh/config` là cấu hình RunPod lưu trên Mac.

## Bàn giao đúng source cho máy mới

Kiến trúc production là `siglip2-d-a4` (SigLIP 2 D + A4), checkpoint format 1, score schema 8. Triển khai `siglip2-subject-aligned` schema 7 cùng FAFA được lưu nguyên trong `archive/siglip2-subject-aligned/`. Commit nền trên GitHub và source của từng lượt v11/v12 là các mốc riêng. Nếu người nhận làm tiếp một run đã lưu, lấy source, config và cache của chính run đó theo nhật ký. [Lịch sử thí nghiệm](../HANDOFF.md) · [Hợp đồng feature và checkpoint](feature_contracts.md)

Nếu đã nhận ZIP bàn giao, giải nén rồi làm theo phần dành cho máy nhận bên dưới. Để chụp lại source sau các thay đổi tiếp theo, tạo bộ bàn giao từ máy đang giữ worktree. Bộ này gồm patch của các file Git đang theo dõi và danh sách tường minh các file local.

```bash
(
  set -eu
  cd /Volumes/T9/referential-composition-retrieval
  mkdir -p runs
  RCR_HANDOVER="$(mktemp -d "$PWD/runs/rcr-handoff.XXXXXX")"
  git rev-parse HEAD > "$RCR_HANDOVER/rcr-base.txt"
  git diff --binary --no-ext-diff HEAD -- > "$RCR_HANDOVER/rcr-worktree.patch"
  COPYFILE_DISABLE=1 tar -czf "$RCR_HANDOVER/rcr-local-files.tar.gz" \
    AGENTS.md docs/operations_handoff.md modal_app.py \
    tools/modal_runtime.py tools/modal_sync.py docs/modal.md \
    requirements/modal.txt requirements/modal-gpu-constraints.txt tests/test_modal_tools.py
  (cd "$RCR_HANDOVER" && shasum -a 256 rcr-base.txt rcr-worktree.patch rcr-local-files.tar.gz > SHA256SUMS)
  printf '%s\n' "$RCR_HANDOVER"
)
```

Máy nhận đặt `RCR_HANDOVER` thành đường dẫn tuyệt đối đến thư mục đã nhận. Khôi phục vào một clone mới.

```bash
(
  set -eu
  (cd "$RCR_HANDOVER" && shasum -a 256 -c SHA256SUMS)
  git clone https://github.com/longvu2005/referential-composition-retrieval.git
  cd referential-composition-retrieval
  git switch --detach "$(cat "$RCR_HANDOVER/rcr-base.txt")"
  git apply --check "$RCR_HANDOVER/rcr-worktree.patch"
  git apply "$RCR_HANDOVER/rcr-worktree.patch"
  tar -xzf "$RCR_HANDOVER/rcr-local-files.tar.gz"
  git status --short
)
```

Chuyển ảnh, cache, checkpoint và run cần dùng qua kho dữ liệu được cấp quyền. Người nhận tạo lại môi trường Python trên máy đích. File xác thực như SSH private key, `~/.modal.toml` và `.env` thuộc tài khoản của từng người.

## Dữ liệu và file ngoài Git

| Hạng mục | Đường dẫn hoặc nguồn | Cách dùng |
| --- | --- | --- |
| Export chuẩn | `dataset/data/final/` | Version `0.1.0` có 8.999 truy vấn, gồm TRAIN 4.893, VAL 1.799, TEST 2.307. Giữ `samples.jsonl`, `images.jsonl`, `gallery.jsonl`, `head_boxes.jsonl`, `context_pairs.jsonl`, `manifest.json` và `splits/` cùng phiên bản. |
| Ảnh PIPA | `/Volumes/T9/Amazing/Datasets/PIPA/images/` | Đã kiểm tra có đủ 37.107 đường dẫn ảnh trong registry. `dataset/data/raw/images/{train,val,test,leftover}` là bốn symlink về nguồn này. Trên máy mới trỏ `data.image_root` hoặc `--image-root` tới thư mục cha của bốn thư mục chia split. |
| Input xây dựng dataset | `dataset/data/raw/{annotations,metadata}/`, `dataset/data/work/` | `pair_data.json` và `index.txt` giữ cách chia và lập gallery. UI đọc/ghi JSONL. Nếu cần chạy UI Full Positive, chuyển hoặc tạo lại `dataset/data/work/positives/positive_set_input.jsonl`, file khoảng 170 MB được Git ignore. [Hướng dẫn dataset](../dataset/README.md) |
| Detection | `cache/detections/` | BPJDet-S canonical cho 37.107 ảnh, 203.850 detection. Hai tar FAFA `cache/person-*.tar` chỉ dùng cho archive. |
| Scene ROI và text SigLIP 2 | `cache/scene-siglip2-roi/`, `cache/text-siglip2/` theo YAML | Hai thư mục chuẩn cần được dựng hoặc lấy từ run tương thích. `cache/scene-siglip2.tar` giải nén thành `scene-siglip2/`, cache của snapshot trước. Dùng `build-cache --cache-stage scene` và `--cache-stage text` cho checkout hiện tại. [Hướng dẫn cache](detection_cache.md) |
| FAFA (archive) | `checkpoints/fafa/tuned_recall_at1_step.pt` | Chỉ dùng cho replay lịch sử với source trong `archive/siglip2-subject-aligned/`. Kiến trúc production không cần FAFA, FDA hay CLIP. |
| BPJDet và SigLIP 2 | `third_party/BPJDet/`, Hugging Face Hub | BPJDet tải weights `HoyerChou/BPJDet` theo revision và SHA-256 trong `src/rcr/common/bpjdet.py`. Model SigLIP 2 là `google/siglip2-base-patch16-256` tại revision trong [configs/proposed.yaml](../configs/proposed.yaml). |
| Kết quả | `runs/` trong repo, `/Volumes/T9/runs/` cho một số chiến dịch | `runs/proposed/` là đích mặc định của YAML. `/Volumes/T9/best_repo/outputs/` chứa archive nghiên cứu ở repo khác. [Đường dẫn từng run](../HANDOFF.md#dữ-liệu-run-và-đường-dẫn-cần-giữ) |

Đối chiếu nhanh bản export khi chuyển máy từ root của repo.

```bash
shasum -a 256 dataset/data/final/{manifest.json,samples.jsonl,gallery.jsonl,context_pairs.jsonl}
```

| File | SHA-256 đã kiểm tra |
| --- | --- |
| `manifest.json` | `30b9d0f017a09b586116de774a3b2056b1146850078b64de10b9739a26b641af` |
| `samples.jsonl` | `2832b9458b2d8c7a6efd4914bbc20da216a4eb7e6de889c2068a7c075c2c605c` |
| `gallery.jsonl` | `af8027c41fb2f1bba4d35ed4de46ce3e653c809efec34ff0cbd5a96285ceb5e1` |
| `context_pairs.jsonl` | `b1e7cf3fb199a115b6f9c5aa1ec8edf3507ff02ed62f20b199a549064c3e29ec` |

## Duyệt nhãn qua SSH

App trên Ubuntu chạy từ `/home/ubuntu/annotation-server/context-pair-review/repo` bằng `/usr/bin/python3 -m labelstudio.context_pairs.app`. Cấu hình tiến trình đang chạy đã đối chiếu trực tiếp trên máy.

| Tham số | Đường dẫn trên Ubuntu |
| --- | --- |
| `--final-dir` | `/home/ubuntu/annotation-server/context-pair-review/final` |
| `--image-root` | `/home/ubuntu/annotation-server/data/images` |
| `--work-dir` | `/home/ubuntu/annotation-server/context-pair-review/work` |
| File quyết định | `/home/ubuntu/annotation-server/context-pair-review/work/reviewed.jsonl` |

Mở tunnel từ máy của người nhận sau khi đã có quyền SSH. Nếu cần chỉ định file khóa riêng, thêm `-i` với đường dẫn khóa của người nhận. Giữ terminal mở rồi vào `http://127.0.0.1:8092`.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 8092:127.0.0.1:8092 ubuntu@13.212.34.50
```

Để kiểm tra tunnel đang có trên Mac, chạy `lsof -nP -iTCP:8092 -sTCP:LISTEN` và `curl -sS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8092/`. Nếu cổng local đã có tiến trình dùng, mở tunnel bằng `-L 18092:127.0.0.1:8092` rồi truy cập cổng local `18092`.

Khi duyệt ở máy riêng, cài bằng `bash scripts/setup.bash dataset` rồi chạy `.venv-dataset/bin/python -m <module>` từ root repo với các module dưới đây. Nếu chạy UI context-pair cùng tunnel trên một máy, dùng `--port 8093` cho UI local. [Hướng dẫn các UI](../labelstudio/README.md)

| Công việc | Module | Cổng mặc định | Quyết định local dưới `dataset/data/work/` |
| --- | --- | --- | --- |
| Duyệt text và Subject | `labelstudio.review.app` | `8090` | `review/reviewed.jsonl` |
| Duyệt Full Positive | `labelstudio.positives.app` | `8091` | `positives/positive_sets.jsonl` |
| Duyệt cặp câu | `labelstudio.context_pairs.app` | `8092` | `context_pairs/reviewed.jsonl` |

Khi cần đưa quyết định từ server vào export local, lấy bản sao file server và đối chiếu với queue local theo `pair_id` và `candidate_sha256` trước khi publish. Gemini Batch chỉ cần cho luồng tạo đề xuất mới, dùng `GEMINI_API_KEY` trong môi trường riêng. Các đề xuất và quyết định đã có được đọc từ JSONL. [Luồng Gemini và publish](../dataset/README.md#dual-and-relational-context-pairs)

## Chạy trên Vast.ai

```bash
ssh -p 10533 root@90.84.236.149 'hostname && nvidia-smi && ls -ld /workspace/runs'
```

Lấy SSH endpoint từ nút **Connect** của đúng instance nếu máy được thay hoặc đổi port. [Hướng dẫn SSH của Vast.ai](https://docs.vast.ai/guides/instances/connect/ssh)

| Việc cần tra | Đường dẫn |
| --- | --- |
| Smoke schema 7 trên GPU | `/workspace/runs/rcr-siglip2-smoke-tiny-20261205/`. Hai lượt BF16 trong `run-bf16-a/` và `run-bf16-b/`. Bản sao log và kiểm tra ở `runs/rcr-siglip2-smoke-results/` trên T9. |
| Pilot SigLIP 2 | `/workspace/runs/rcr-siglip2-pilot-20261205/`. Bản sao trên T9 ở `runs/rcr-siglip2-pilot-20261205/` trong repo. |
| Pilot ghép danh tính mới nhất | `/workspace/runs/rcr-siglip2-identity-pilot-20261205/`. Bản sao trên T9 ở `runs/rcr-siglip2-identity-pilot-20261205/` trong repo. |
| Môi trường pilot v12 đang được các script gọi | `/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python`. Dùng với snapshot và config của run tương ứng. |
| Dữ liệu tạm của pilot | `/dev/shm/rcr-siglip2-identity-pilot-20261205/`. Tải artifact cần giữ về `runs/` trên T9 hoặc kho bền vững của nhóm. |

Để tải một kết quả nhỏ, dùng `scp -P 10533` với đường dẫn remote dưới `/workspace/runs/`. Tìm đúng `selected.yaml`, `best.pt`, `history.jsonl`, `performance.json` và `selected/val/{run.json,rankings.pt,metrics.json}` trong run cần tiếp tục. [Các mốc GPU và kết quả](../HANDOFF.md)

## Modal

Client trên T9 là `.venv-modal/bin/modal` phiên bản `1.6.4`. Trên máy mới cài `requirements/modal.txt` trong virtualenv 3.11 và chạy `modal setup` để xác thực. Dùng profile tương ứng với workspace do nhóm cấp. `rcr-t4` là tên profile trên Mac, giá trị workspace thực là `longvuai1812`. [Modal profiles](https://modal.com/docs/cli/latest/profile)

| Volume | Mount của `rcr-proposed` | `longvuai1812/main` | `vu181205/main` |
| --- | --- | --- | --- |
| `rcr-data` | `/rcr/data` | `final/` | `final/`, `images/` |
| `rcr-cache` | `/rcr/cache` | `detections/`, `person-images/`, `person-queries/`, `scene/`, `train-supervision.json` | `detections/`, `person-queries/`, `scene-siglip2/` và các tar tương ứng |
| `rcr-models` | `/rcr/models` | `huggingface/`, `xdg/` | `fafa/`, `huggingface/` |
| `rcr-runs` | `/rcr/runs` | `_checks/`, `_jobs/`, `_pilots/`, `proposed-t4-001/` | Chưa xác minh truy cập được volume này. |

Hai bản `/final/manifest.json` trên Modal khớp manifest T9. Đối chiếu export, ordered gallery và chỉ mục cache của từng workspace trước khi dùng. Đường dẫn các lượt pilot cũ trên `rcr-runs` nằm dưới `/_pilots/rcr-l4-original-context-20261204/`. [Nhật ký chạy Modal](../HANDOFF.md#modal-và-kiểm-tra-sai-số)

```bash
RCR_MODAL=.venv-modal/bin/modal
export MODAL_PROFILE=rcr-t4
"$RCR_MODAL" volume list --env main
"$RCR_MODAL" volume ls --env main rcr-cache /
"$RCR_MODAL" volume ls --env main rcr-runs /_pilots
"$RCR_MODAL" app list --env main
```

**Launcher Modal cục bộ thuộc kiến trúc schema 7 đã archive**; cần viết lại cho D + A4 trước khi dùng. Khi chạy thử hàm ánh xạ, `data.text_cache` vẫn là `cache/text-siglip2` tương đối, trong khi run cần text cache trên volume. Smoke helper vẫn gọi API tokenizer cũ. Các volume đã đọc cũng chưa thấy `scene-siglip2-roi/` và `text-siglip2/` ở root. Dùng snapshot tương ứng cho run archive. Trước một lượt Modal mới, cập nhật ánh xạ, chuẩn bị cả hai cache và xác minh CPU preflight cùng GPU smoke của đúng source. Worker mount repo ở `/opt/rcr`. [Launcher](../modal_app.py) · [Hướng dẫn Modal local](modal.md) · [Lệnh đọc volume](https://modal.com/docs/cli/latest/volume)

## Chạy và kiểm tra repo

Chạy từ root repo bằng Python 3.11 hoặc 3.12. Máy Mac có sẵn `/opt/anaconda3/envs/binding-cpr/bin/python` 3.11.13. Kiểm tra dưới đây dùng bộ test chính của repo và đặt file tạm trên cùng ổ với repo. Bộ test local `tests/test_modal_tools.py` và launcher Modal (file local, gitignore) thuộc kiến trúc schema 7 cũ và cần viết lại trước khi dùng với D + A4.

```bash
bash scripts/setup.bash dev
.venv-dev/bin/python -m tools.run --help
mkdir -p runs
RCR_TEST_TMP="$(mktemp -d "$PWD/runs/rcr-pytest.XXXXXX")"
TMPDIR="$RCR_TEST_TMP" .venv-dev/bin/python -m pytest -q \
  --basetemp "$RCR_TEST_TMP/pytest" --ignore=tests/test_modal_tools.py
```

Trên máy có CUDA, tạo môi trường `proposed` (đủ cho BPJDet-S, SigLIP 2, train, retrieve và evaluate). Dùng `configs/proposed.yaml` làm cấu hình nguồn. Đổi `data.image_root` theo máy, trỏ các cache về thư mục đúng và đặt `output.dir` riêng cho lượt chạy.

```bash
bash scripts/setup.bash proposed
RCR_PY=.venv-proposed/bin/python
RCR_CONFIG=configs/proposed.yaml
PIPA_ROOT=/duong/dan/toi/PIPA/images
RCR_RUN="runs/val-$(date +%Y%m%d-%H%M%S)"

# Chuẩn bị asset và dựng cache nếu còn thiếu.
"$RCR_PY" -m tools.run prepare --config "$RCR_CONFIG"
"$RCR_PY" -m tools.run build-cache --config "$RCR_CONFIG" --set "data.image_root=$PIPA_ROOT"

# Huấn luyện và chọn checkpoint trên VAL.
"$RCR_PY" -m tools.run train --config "$RCR_CONFIG" --set \
  "data.image_root=$PIPA_ROOT" "output.dir=$RCR_RUN" \
  "checkpoint=$RCR_RUN/best.pt" wandb.enabled=false
"$RCR_PY" -m tools.run run --config "$RCR_RUN/selected.yaml" --split val
```

Nếu cần nối lại lượt train, dùng `train --config "$RCR_RUN/config.yaml" --resume`; các stage đã xong được dùng lại sau khi kiểm chữ ký source, dữ liệu TRAIN và cache. `train --import-locked` dựng checkpoint chính thức từ các artifact pilot đã khóa. Khi đã khóa công thức và checkpoint trên VAL, dùng `run --config "$RCR_RUN/selected.yaml" --split test` cho benchmark chính thức. W&B online, nếu được dùng, ghi vào project `referential-composition-retrieval` với thông tin xác thực riêng. [Hướng dẫn chạy và resume](proposed_runs.md) · [Báo cáo](experiments.md)

Bắt đầu bằng smoke, dùng TRAIN để fit và calibration, DEV/VAL để chọn trial, rồi khóa phương án trước CONFIRM hoặc TEST. Khi so với archive, giữ cùng export, query IDs, gallery đúng thứ tự và evaluator. Lưu baseline, source và input fingerprints, config thực tế, seed, metrics và chênh lệch ghép cặp vào **HANDOFF.md**. [Giao thức benchmark](benchmark_protocol.md) · [Chính sách thí nghiệm](../AGENTS.md)
