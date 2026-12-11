# Bàn giao nghiên cứu RCR (trạng thái hiện hành)

Cập nhật 2026-12-09. Chiến dịch hướng SIGIR `runs/rcr-sigir-20261208/` do Claude vận hành một mình
(không Orchestra, không ARA, không Codex). Bản HANDOFF cũ (đến 07-12-2026) còn trong git (`git show HEAD:HANDOFF.md`).

- Nhật ký mọi thí nghiệm, kể cả kết quả âm: [RESEARCH_LOG.md](runs/rcr-sigir-20261208/RESEARCH_LOG.md)
- Ledger máy đọc: [ledger.jsonl](runs/rcr-sigir-20261208/ledger.jsonl)
- Định nghĩa bài toán: manuscript `/Volumes/T9/Research/RCR-Paper/sections/03_task_definition.tex`; pipeline D+A4: [docs/proposed_method.md](docs/proposed_method.md)
- Giao thức: [docs/benchmark_protocol.md](docs/benchmark_protocol.md). Chọn trên TRAIN-pg3 (cross-fit 5 fold theo album); canonical VAL đọc một lần cho mỗi ứng viên đã khóa; không bao giờ chấm official TEST.

## Mục tiêu (chỉ đạo người dùng 09-12-2026)

Một cơ chế reranking thống nhất, có nguyên lý, trình bày được bằng công thức: xác định đúng người được tham chiếu
*và* đánh giá điều kiện/quan hệ trên đúng người đó, cho cả bốn loại truy vấn. DUAL và RELATIONAL là trọng tâm.
Full/Macro mAP 70/65 trên canonical VAL là mục tiêu tham vọng, không phải lý do để nới giao thức.
E010 là incumbent và đối chứng, không phải kiến trúc bắt buộc.

## Mốc trên canonical VAL

| Ứng viên | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D+A4 | 56,51 | 54,38 | 57,68 | 51,65 | 51,53 | 56,65 | 68,23 | 79,79 |
| D+A4+Single | 60,90 | 56,43 | 63,32 | 54,23 | 51,53 | 56,65 | 73,78 | 78,21 |
| E006 | 64,97 | 59,97 | 67,74 | 58,53 | 59,06 | 54,54 | 75,09 | 82,91 |
| E010 | 65,27 | 59,81 | 68,25 | 60,16 | 56,26 | 54,58 | 75,51 | 82,46 |
| **C-core (E028, 09-12)** | **70,25** | **64,77** | **73,28** | **62,75** | **63,46** | **59,57** | 79,41 | 85,32 |

E010 đọc S_D (D *không* có A4) cộng bằng chứng mức người; nó không thấy tín hiệu quan hệ cặp người của A4.
Trên VAL: chỉ điểm mức ảnh → REL 51,1; thêm nhánh người (E010) → 54,6; D+A4 → 56,7.

## ▶ Chiến dịch SIGIR mở lại §10 (2026-12-10, đang chạy)

G-core vẫn là kiến trúc khoá (VAL 70,19 / 64,75; chưa dùng official TEST). Theo chỉ đạo người dùng, đang kiểm thêm ba hướng; chi tiết ở RESEARCH_LOG §10.
- **E056** (bộ đọc điều kiện dùng dạng so khớp của grounding, tham số riêng): KHÔNG ĐẠT (−3,65 Full). Nguyên nhân: thang đo của phần so khớp chuẩn hoá học được.
- **E057** (vì sao toàn cảnh chưa tốt): không arm nào đạt. Toàn ảnh giúp IND/GROUP/REL nhưng hại DUAL ở đầu bảng xếp hạng (vector câu trộn điều kiện hai Subject).
- **E058** (mỗi box attention trên mọi patch của ảnh, neo vào box): `BII` và `BII-shuf` không khác G-core (+0,01; +0,14 n.s.). Đang chạy đối chứng; E058-I chẩn đoán attention đã học gì.
- **E059** (kết hợp điểm mạnh hai nhánh: loại trừ giữa Subject, tương phản trong ảnh, so khớp có gain chậm): đã xếp hàng.
- **§13 APSI (xong 01:07 UTC):** 4 vòng tối ưu (vòng 4–7) xong; **APSI-np** (`apsi: grid 8, R 128, local 1, noperson`) là cấu hình TRAIN tốt nhất: Full 3 seed +0,63 [0,30; 0,94], Macro +0,37, REL +0,49 n.s. H1 bị bác; H1′, H3 và H6 (thời gian chấm) đạt; chưa đạt quy tắc nhận phương pháp chính. Nguyên nhân và các nhánh bị loại ở RESEARCH_LOG §13. Thiết kế: [APSI_DESIGN.md](runs/rcr-sigir-20261208/APSI_DESIGN.md).
- **§14 E080 (cập nhật 01:44 UTC):** E080-D (`remote/e080_gradshare.py`): loss đã dồn khoảng 47 % gradient vào âm tính IC, λ khoảng 0, nên không chạy arm λ. E080-CF (`cf_text` trên đường view cố định, env `E042_CF`, code md5 458fd482) **không đạt**: probe_text DUAL +4,7 nhưng DUAL +0,27 và REL −0,48 (n.s.). Người dùng (11-12): tiếp tục tối ưu tự động, **chưa đọc VAL**. G-core là phương án dự phòng; không dùng TEST.
- **§15 E081 SSM (đang chạy, 03:30 UTC):** membership tập mềm phía truy vấn (mọi detection ảnh tham chiếu là cột thành viên, trọng số p học được, khởi tạo từ v3; CE membership trên nhãn TRAIN của fold). Chẩn đoán E081-D: GROUP tập đúng 0,34, bank đọc 1,64/2,35 người, 72 % thiếu hụt AP GROUP nằm ở truy vấn sai membership. Spec `e017/r81a.json` (GPU1: `SSM-v3` tái lập, `SSM-gold` oracle), `e017/r81b.json` (GPU3: `SSM`, `SSM-noground`, `SSM-fixed`, `micro: 4`). Code `remote/e042_lab.py` md5 050612c1 (env `E053_GROUND`). Tiêu chí H81 ở RESEARCH_LOG §15. VAL cho SSM cần xuất bảng mô tả + detection tham chiếu của VAL (không nhãn) — chỉ làm khi H81 đạt 3 seed.
- **§15–§16 (cập nhật 08:37 UTC 11-12):** E081–E084 (membership mềm, CAI, PRF) đều không đạt; trần membership hoàn hảo +1,3 Full; E085: 2000 bước −2,6 (quá khớp) → giữ 1000. Người dùng: tập trung vào **khả năng kết hợp** (binding tăng mà retrieval không). E086 (ensemble) hoãn theo yêu cầu. E087 (chẩn đoán): G-core dựa vào binding 2,9 AP; ở REL phần học được làm AUC IC tệ hơn điểm nền (0,832 → 0,821). **E088 RGS đang chạy** (bằng chứng toàn ảnh có cổng binding): `e017/r88a.json` GPU1 (`RGS`, `RGS-open`), `e017/r88b.json` GPU3 (`RGS-shufgate`, sau E087); env `E057_GLOBAL`; code md5 dc342aad. Tiêu chí H88 ở RESEARCH_LOG §16. Chưa đọc VAL.
- **§16 kết luận (09:20 UTC):** E088 RGS không đạt (κ ngược dấu; shufgate ≈ RGS); E089 giai đoạn 0 âm tính (khung vai làm hại, độ nhạy vai REL 0,45) → không xây RBV trên backbone đóng băng. Cả hai GPU rảnh. **Câu hỏi mở cho người dùng:** giữ ràng buộc backbone đóng băng (chốt APSI-np, viết bài, xin đọc VAL) hay cho phép tinh chỉnh nhẹ backbone (LoRA trên TRAIN) / bộ kiểm chứng mạnh hơn cho Top-K.
- **§17 (09:55 UTC 11-12): người dùng chốt kiến trúc cuối = APSI-np và cho đọc VAL một lần.** Công thức khoá + tiêu chí ghi trước ở RESEARCH_LOG §17; spec `e017/v5a.json` (fit seeds 0/7/21, `--val`), GPU3 `queue3x.sh` sau r90b; so ghép cặp với `VAL Z-core.npz`. Không TEST.
- **§17 VAL (10:12 UTC): APSI-np ĐẠT** — VAL Full 70,84 (+0,65 [0,13; 1,20] so với G-core), Macro 65,43, DUAL +1,97 có ý nghĩa, bound−moved +4,55. Kiến trúc cuối = APSI-np. Việc tiếp: dựng pipeline TEST (plan/view, membership, bank D, cache APSI, gói evaluator; kiểm tương đương trên VAL trước), đọc TEST một lần cho APSI-np và G-core.
- **Trạng thái tự động:** `runs/rcr-sigir-20261208/STATUS.md`, cập nhật mỗi 5 phút bởi `nohup python3 scripts/experiments/sigir/monitor_status.py 300 &` trên máy local (khởi động lại 04:25 UTC; đã sửa để nhận ra `e042_lab.py` và `e05x_*.py`).
- **Khôi phục nếu mất phiên:** đọc `orch1.log`/`orch2.log`. Arm đã xong có `.npz` trong `e017x/per-query/rcr-sigir-e054/`; chạy lại spec sẽ bỏ qua arm đã có.

## ■ Chiến dịch SIGIR kết thúc (2026-12-09 23:28 UTC)

Không còn job nào chạy. Cả hai GPU rảnh.
- **Kiến trúc cuối G-core:** grounding thống nhất học được (không regex), φ chung gắn danh tính, ∃/∀, không trần.
- Canonical VAL **70,19 / 64,75**; binding VAL +4,00 [+2,97, +5,13]. Chưa dùng official TEST.
- Báo cáo đầy đủ: [runs/rcr-sigir-20261208/REPORT_SIGIR.md](runs/rcr-sigir-20261208/REPORT_SIGIR.md).
- Nhật ký: RESEARCH_LOG §9 trở đi. Số liệu: `runs/rcr-sigir-20261208/final/`, `e054/`.

Bước tiếp khả dĩ (cần người dùng quyết định):
1. đọc official TEST một lần cho G-core (kiến trúc đã khoá);
2. viết bài;
3. hướng sau bài báo: ownership đối xứng cho REL (SGTS nén Subject nhắc sau).

## ⏸ ĐÃ DỪNG theo yêu cầu người dùng (2026-12-09 07:58 UTC)

Không job nào chạy trên hai GPU; hàng đợi và monitor đã tắt.
- **Xong:** E034 (bộ đo binding) và một phần E035. Kết quả trong RESEARCH_LOG §4.
  Phát hiện chính: C-core đọc đúng vai ở DUAL (79%) nhưng ngẫu nhiên ở REL (52%).
- **Chưa chạy, đã chuẩn bị sẵn trên cả hai GPU:**
  - E036 (`e017x/r11a.json`, `r11b.json`): câu đổi vai từ `context_pairs.jsonl`, chỉ train/val.
  - E037 BAE (`e017x/r12a.json`, `r12b.json`).
  - View phản thực tế: `cf/views_cf.pt`. Nhãn danh tính TRAIN: `cf/det_labels_train.pt`.
- **Tiếp tục:**
  - Trên mỗi GPU: `cd /workspace/runs/rcr-sigir-20261208/code; nohup bash lab-queue.sh r11b@rcr-sigir-e022 r12b@rcr-sigir-e022 &` (GPU1); dùng `r11a`/`r12a` cho GPU2.
  - Trên máy local: `nohup python3 scripts/experiments/sigir/monitor_status.py 300 &`.

## Trạng thái hiện tại

- **Phương pháp đề xuất hiện tại: C-core** (E028). Bank bản 3 (grounding E022). Kênh mức cặp (r, j): danh tính `id`, điều kiện `body/head`
  (cosine view Subject ↔ crop + bộ đọc song tuyến hạng 16, readout_lr 3e−5). Một φ chung, pool mean+max trên người ảnh (nới lỏng ∃j [Same ∧ Cond]),
  mean trên người tham chiếu (∀r), ρ cùng 5 điểm mức ảnh của D; loss listwise.
  **VAL một lần:** Full 70,25 · Macro 64,77 · IND 73,28 · GROUP 62,75 · DUAL 63,46 · REL 59,57. Cả bốn case cao hơn mọi baseline.
  Đối chứng trao đổi điều kiện: Full −2,53, DUAL −5,0. Chi tiết: [RESEARCH_LOG](runs/rcr-sigir-20261208/RESEARCH_LOG.md) §"Đọc canonical VAL #1".
- **Phát hiện nguyên lý** (E025, E028): binding theo đường ống (danh tính chọn người trước) thua binding kết hợp `max_j φ(id, cond)`.
  13 kênh chế tác (qe, rival, native, id parts) chỉ thêm ~0,7 Full trên TRAIN.
- **Đóng:** factor quan hệ hình học hộp + câu (E024/E027), binding attention (E025), phép gán Sinkhorn (E028).
- **Đang chạy:** GPU1 đọc VAL đối chứng LX-rank16 (v3b); GPU2 chạy E029 (đối chứng không binding `C-unbind`, `C-mean`, `C-r0`, `C-pair`; spec `e017/r6.json`).

## Hạ tầng GPU

Theo dõi tự động: `nohup python3 scripts/experiments/sigir/monitor_status.py 300 &` ghi [STATUS.md](runs/rcr-sigir-20261208/STATUS.md) mỗi 5 phút (không dùng LLM).

`ssh -p 10533 root@90.84.236.149` (RTX 4060 8 GB). Mã: `/workspace/runs/rcr-sigir-20261208/code/`
(`lab-queue.sh <spec>@<bankdir>` chạy arm nối tiếp; `e023-run.sh`). Kết quả: `.../e017x/*.out.json`, theo query: `.../e017x/per-query/<bank>/`.
**GPU2** `ssh -p 41039 root@70.69.196.44` (RTX 4060 8 GB, 56 CPU): cùng bố cục đường dẫn; nhận dữ liệu bằng cách kéo từ GPU1 (`/root/pull.sh`).
Bank bản 2 (`/dev/shm/rcr-sigir-e017b`, grounding cũ) giữ làm đối chứng; bank bản 1 đã xoá (09-12, người dùng cho phép dọn GPU).

## Bước tiếp theo

1. Đọc E029 (bằng chứng binding ở TRAIN) và v3b (giá của tính tinh gọn trên VAL).
1b. REL (59,6) vẫn yếu nhất: thử bằng chứng thị giác của vùng cặp người đã gán (union crop) như factor quan hệ trên cặp Subject.
2. Thiết kế một bộ chấm thống nhất từ chẩn đoán; so với E010 và nền listwise trên cùng bank.
3. Khóa ứng viên, fit 3 seed, đọc canonical VAL một lần; báo cáo đủ metric, CI, seed, chi phí.

## Hàng đợi sau chiến dịch hiện tại (người dùng giao 09-12-2026)

- **Subject nhiều người.** Một Subject có thể chỉ nhiều người, nhưng grounding hiện tại (E022, selector cho mô tả số ít) chưa khai thác điều này.
  Chỉ bắt đầu sau khi đọc VAL ứng viên khóa của chiến dịch hiện tại. Bước đầu là chẩn đoán: tỉ lệ query có Subject số nhiều, khoản mất AP trên chúng, và grounding đang làm gì với chúng.
  Sau đó mới thiết kế membership dạng tập trong cùng cơ chế thống nhất, không thêm luật cardinality cứng nếu chẩn đoán không đòi hỏi.

