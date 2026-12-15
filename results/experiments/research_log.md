  # Nhật ký nghiên cứu · chiến dịch RCR hướng SIGIR (`runs/rcr-sigir-20261208`)

  File này ghi **mọi thí nghiệm và kết quả** của chiến dịch theo thứ tự thời gian, kể cả kết quả âm.
  Bản máy đọc được: [ledger.jsonl](ledger.jsonl).

  **Quy ước.** Số đo theo %. Δ là điểm phần trăm, kèm CI 95% bootstrap ghép cặp theo cụm album.
  "TRAIN-pg3" = 4.893 query TRAIN qua pipeline D với grounding dự đoán, gallery chia 3 phần cỡ VAL.
  "AP Top-500" = AP trong shortlist 500 ảnh của D (thước đo chọn mô hình trên TRAIN, cross-fit 5 fold theo album).
  Canonical VAL (1.799 query, gallery 5.684, seed D 0/21) là benchmark **phát triển** đã đọc nhiều lần; mỗi ứng viên chỉ đọc một lần sau khi khóa.
  Không bao giờ chấm official TEST. Grouaand truth chỉ dùng làm supervision trên TRAIN và cho evaluator.

  Trạng thái: **KEEP** giữ · **DISCARD** loại · **REFINE** có bằng chứng một phần · **INVALID** sai giao thức · **CRASH** lỗi hạ tầng.

  ---

  ## ▶ Tiến độ hiện tại (cập nhật mỗi mốc; giờ UTC)

  **2026-12-15 03:05 · Ablation seed 0 VAL: 14/14 nhánh reranker xong.** Main − B1/B2 Full dương có ý nghĩa, hai Subject chưa; main − A1 DUAL +0,98 chưa có ý nghĩa, tương tác ngược dấu; main − C1 Full +0,91 [−0,03; 1,72]. Đang chạy nhánh grounding, rồi seed 7 và 21. Chi tiết ở cuối file.

  **2026-12-14 23:54 · WhoWeave với bộ đọc vai (v = s ± d): main xong ba seed, VAL + TEST.** TEST Full 76,19 ± 0,39, Macro 72,51 ± 0,50, DUAL 67,75 ± 0,59. So với main cũ: DUAL **+1,17 [0,13; 2,18]**, Full −0,09 [−0,38; 0,16], IND **−0,41 [−0,67; −0,22]** (từ seed 21). Tiếp theo: ablation ba seed theo đăng ký. Chi tiết ở cuối file.

  **2026-12-12 · Thống nhất coarse grounding bằng SetMembership (WhoWeave).** RTX 4060; chỉ VAL; coarse seed 0/21, fit seed 0; `samples.jsonl` MD5 `0cbfa66ce9835ecb71021169ba24aef3`. Cùng file membership, cùng model/trọng số và giải mã tập cho coarse và stage 2: TRAIN ngoài fold theo album (5 fold), VAL/TEST từ model toàn TRAIN; checkpoint khóa `membership_sha256`.

  Stage-2 VAL mới / selector coarse cũ: Full **71,204 / 71,203**, Macro 65,057 / 65,052, IND 74,606 / 74,608, GROUP 64,149 / 64,059, DUAL 64,519 / 64,584, REL 56,953 / 56,956, Same-ID AP 79,863 / 79,859, ID-R@1 86,354 / 86,381. Bootstrap ghép cặp theo album (5.000 lượt): ΔFull **+0,001 [−0,027; +0,046]**; 177/1.799 query đổi (101 tăng, 76 giảm). Moved Full 67,079 / 67,089; swapped Full 70,997 / 70,981; bank S_D VAL Full 61,153 giữ nguyên.

  Coarse độc lập VAL Full mới: **61,68 / 61,72** (seed 0/21, chấm một checkpoint đã calibration một lần), so với 54,601 / 53,958 (selector cũ, chọn epoch VAL tốt nhất). Stage 2 gần như không đổi vì bank cũ đã thay tập bằng SetMembership; chỉ eligibility/confidence A4 đổi ở ít query. **Chưa chạy TEST cho kiến trúc cuối.** Bảng và đối chiếu đầy đủ: [README](README.md#coarse-grounding-unified-with-setmembership-2026-12-12). Kết quả WhoWeave chính thức [chờ chạy flow thống nhất](../whoweave/README.md).



  *Cập nhật: 2026-12-11 09:20 UTC — G-core là phương án dự phòng (VAL 70,19 / 64,75). **APSI-np** vẫn là cấu hình TRAIN tốt nhất (Full 3 seed +0,63 [0,30; 0,94]); chưa đọc VAL. §15–§16: membership mềm, danh tính có điều kiện, PRF, cổng binding (RGS) đều không đạt; E087: APSI dùng binding nhiều hơn G-core (+0,56 AP) — binding đã thành retrieval ở IND. E089: SigLIP 2 đóng băng không đọc vai/quan hệ ngay cả khi vai được đánh dấu → nút thắt DUAL/REL/GROUP là năng lực biểu diễn của backbone đóng băng. Cả hai GPU rảnh; chờ người dùng quyết định phạm vi (giữ backbone đóng băng hay cho phép tinh chỉnh).*

  **Trọng tâm (chỉ đạo 09-12): Identity-bound Reasoning**: đo và cải thiện việc đánh giá đúng hành động trên đúng người, đúng quan hệ giữa đúng các Subject (§4, E034–E035).

  **Phương pháp đề xuất hiện tại: C-core** (E028), một cơ chế cho cả bốn case: danh tính và điều kiện của *cùng một người* đọc bằng một φ chung,
  max trên người ảnh (≈ ∃j [Same ∧ Cond]), mean trên người tham chiếu (≈ ∀r); bộ đọc điều kiện hạng 16; loss listwise; chỉ 3 kênh.

  | canonical VAL (đọc 1 lần) | Full | Macro | IND | GROUP | DUAL | REL |
  |---|---|---|---|---|---|---|
  | D+A4 / D+A4+Single | 56,51 / 60,90 | 54,38 / 56,43 | 57,68 / 63,32 | 51,65 / 54,23 | 51,53 / 51,53 | 56,65 / 56,65 |
  | E010 (trước chiến dịch Claude) | 65,27 | 59,81 | 68,25 | 60,16 | 56,26 | 54,58 |
  | **C-core** | **70,25** | **64,77** | **73,28** | **62,75** | **63,46** | **59,57** |

  Binding được kiểm trên VAL: chuyển điều kiện sang người khác thì Full −2,53, DUAL −5,0.

  **Trạng thái (§14, cập nhật 01:44 UTC):** E080-CF không đạt sàng lọc (DUAL +0,27, REL −0,48 n.s.; probe_text DUAL +4,7 có ý nghĩa, REL không đổi). Nút thắt của REL là thiếu bằng chứng quan hệ cặp có hướng. Cả hai GPU đang rảnh; chờ người dùng quyết định hướng tiếp theo và việc đọc VAL cho APSI-np.

  **Tóm tắt kết luận hôm nay (09-12)**
  - Bỏ trần số người: trung tính (+0,05), **giữ không trần**.
  - Gán token học được (E044/E045, 4 biến thể): thua cả đọc cả câu (−1,2 đến −1,6) lẫn SGTS cũ. **Giữ SGTS** (`B-sgts`: DUAL +2,3, binding vai DUAL 79,9).
  - Grounding thống nhất (E046–E052):
    - nguyên nhân SubjectGrounding thua đã rõ;
    - phần quyết định của selector là so khớp cosine chuẩn hoá, không phải regex;
    - E051 vượt v3 ở tổng thể ngoài mẫu (0,842 so với 0,838) nhưng trượt rào chắn DUAL và GROUP;
    - đã bão hoà, **giữ v3**.
  - PGA (E048/E049): ngữ cảnh rộng neo vào người giữ binding (+4,2 probe_bind DUAL), nhưng **không tăng truy hồi**. Đóng khi `PGA-rel` xong.
  - E053 `TPA-ctx`: sụp ở bước 1e−3 (bài học E026). Đã đổi hàng đợi sang `TPA-ctx-slow` / `TPA-joint` / `TPA-transfer`.

  **Binding trên VAL (C-core − C-unbind):** Full +0,33 [−0,04, +0,74], **DUAL +2,30 [+0,95, +3,54]**, REL +1,01 (n.s.), Macro +0,80. Binding cần đúng ở nơi có thể gán nhầm.

  **Kết quả tạm (TRAIN cross-fit, Δ so với C-core, CI 95%)**
  - `C-unbind` (không binding): Full −0,37 [−0,83, +0,09], DUAL −1,08, REL −0,63 (CI đều chứa 0).
    Theo tiêu chí ghi trước, **luận điểm binding chưa được xác nhận trên TRAIN**: phần lớn lợi ích không cần vị từ chung.
  - `C-mean` (bỏ max/∃): Full −0,63 [−1,01, −0,27], **DUAL −4,07**, REL −1,81. Nới lỏng ∃ là cần thiết.
  - `C-r0` (bỏ bộ đọc học được): Full **−1,61** [−2,23, −1,07], giảm ở cả bốn case.
  - `C-pair` (loss cặp thay listwise): Full −0,51 [−0,99, −0,01], GROUP −2,19.
  - E030 `C-duo` (vị từ cặp): REL −3,27; tráo vai không đổi; bỏ hình học REL −1,89. **E030 bác bỏ.**
  - E031 (TRAIN + VAL): ở REL, union crop không vượt toàn ảnh (VAL 0,852 so với 0,867). **Đóng hướng quan hệ dựa trên vùng.** Ở DUAL thì union có tín hiệu (+0,02).
  - **E032/E033: bộ đọc toàn cảnh là nguyên nhân thật** (+0,9 đến +1,0 so với đối chứng, ổn định 3 seed, Full 72,4–72,8). Nhưng nó không gắn với người và DUAL hơi giảm, nên chưa vào lõi (chỉ đạo §4).
  - **E036 (mới):** dùng context pairs đổi vai của người dùng (train/val, không test) làm phép đo `probe_text` và âm bản huấn luyện `cf_text`.

  **Tiếp theo**
  0. **Kiến trúc có bảo đảm BAE (§5, E037)**: đã cài đặt, kèm nhãn gán TRAIN; xếp hàng sau E036 trên cả hai GPU (~10:30 UTC).
  1. Arm nào đạt tiêu chí ghi trước thì khóa và đọc VAL một lần để xác nhận.
  2. Nếu E030 không cứu được REL: mã hoá vùng ảnh bao cặp người (union crop).
  3. Sau đó: Subject nhiều người (membership dạng tập, cùng công thức).

  **Đã đóng:** factor quan hệ hình học hộp + câu (E024/E027), binding attention (E025), phép gán Sinkhorn (E028), 13 kênh chế tác (chỉ thêm ~0,7).

  ---

  ## 0. Bảng tổng hợp ứng viên trên canonical VAL

  | Ứng viên | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | Full R@1 | ID-R@1 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | D+A4 (production) | 56,51 | 54,38 | 57,68 | 51,65 | 51,53 | 56,65 | 68,23 | 51,92 | 79,79 |
  | D+A4+Single cache (baseline khóa) | 60,90 | 56,43 | 63,32 | 54,23 | 51,53 | 56,65 | 73,78 | 56,39 | 78,21 |
  | E006 (MLP 14 cột, TRAIN-pg3) | 64,97 | 59,97 | 67,74 | 58,53 | 59,06 | 54,54 | 75,09 | 61,34 | 82,91 |
  | E010 (Deep Set mức người, TRAIN-pg3) | 65,27 | 59,81 | 68,25 | 60,16 | 56,26 | 54,58 | 75,51 | 61,19 | 82,46 |
  | S_D của bank bản 3 (grounding E022, không reranker) | 61,18 | 54,03 | 65,08 | 51,19 | 48,51 | 51,35 | 71,61 | 58,20 | 82,05 |
  | **C-core (E028; 3 kênh, binding kết hợp, bộ đọc hạng 16, listwise; 3 seed fit)** | **70,25** | **64,77** | **73,28** | **62,75** | **63,46** | **59,57** | 79,41 | 67,85 | 85,32 |
  | *Mục tiêu tham vọng* | *70* | *65* | | | | | | | |

  ---

  ## 1. Các thí nghiệm trước khi tiếp quản (E000–E016, tóm tắt từ ledger)

  | ID | Câu hỏi | Kết quả chính | Trạng thái |
  |---|---|---|---|
  | E000 | Bộ chấm nhanh có khớp evaluator repo? Nút thắt ở đâu? | Khớp tới 1e−9. Oracle trên Top-500: danh tính 73,1; ngữ nghĩa trong ảnh đúng người 81,1. Cộng điểm context cho ảnh sai người là nguồn mất điểm tích hợp lớn nhất. | KEEP |
  | E001 | Cổng posterior danh tính trên phần cộng context | Loại: ảnh dương có độ tin danh tính thấp hơn ảnh âm cùng người (AUC 0,48). | DISCARD |
  | E002 | View câu theo Subject có binding không? | Có: DUAL 54,0 đúng vai / 48,1 không binding / 41,3 đổi vai. Không thay được A4 ở RELATIONAL. | KEEP |
  | E003 | MLP phần dư học phép hội danh tính × điều kiện (TRAIN 480) | Phi tuyến +2,66 Full, tuyến tính +1,51. | KEEP |
  | E004 | Thêm cột thủ công (tương phản, head, hình học-câu mức ảnh) | Không thêm gì (63,1–63,4 so với 63,55). Fit 480 query bị giới hạn dữ liệu. | KEEP (âm) |
  | E005 | Tích hai nhân tử log P(ID)+β log P(Cond) học từ đầu | Full 51,6 (−9,3). | DISCARD |
  | E006 | Fit trên toàn TRAIN | VAL 64,97, nhưng chỉ khi pipeline TRAIN giống suy luận (grounding dự đoán, gallery cỡ VAL). | KEEP |
  | E008 | Dạng tích có cấu trúc, chọn trên TRAIN | Mất nửa lợi ích (VAL +1,96 so với +4,08): danh tính và điều kiện không tách rời. | KEEP (bằng chứng) |
  | E009 | Phép hội mức người trên bằng chứng cặp thô (TRAIN 480) | Deep Set ≈ 14 cột thủ công (74,31 vs 74,68). | KEEP |
  | E010 | Deep Set trên TRAIN-pg3, đọc VAL một lần | Full 65,27 (+4,37 [3,49; 5,20]). Cross-fit TRAIN: +8,60 AP Top-500; DUAL +4,48; REL +1,63. | KEEP (incumbent) |
  | E011 *(agent kia)* | Đối chứng tráo điều kiện chỉ giữa người thật | TRAIN 480: nguyên vẹn − tráo = +2,59 [1,48; 3,76] Full, +5,32 DUAL. | KEEP |
  | E012 *(agent kia)* | Ghép một-một (injective) thay cho gộp độc lập | +0,18 [−0,23; 0,57]: không khác biệt. | DISCARD |
  | E013 *(agent kia)* | Crop vùng hợp hai người có thêm bằng chứng RELATIONAL? | +0,81 [−0,83; 2,34] AP trong panel cùng danh tính: chưa kết luận. | REFINE |
  | E014 *(agent kia)* | Supervision hay biểu diễn giới hạn RELATIONAL? (TRAIN-pg3) | Thêm cột A4: DUAL +2,46 [1,30; 3,73], REL +1,41 [−0,08; 2,76]. Loss cân bằng âm theo danh tính: Same-ID AP +3,5 nhưng ID-R@1 −10,4. RELATIONAL Same-ID AP của mô hình nền gần như không đổi so với S_D (72,8 vs 72,7). | KEEP (chẩn đoán) |
  | E015 *(agent kia)* | Replay E010 + đối chứng tráo đúng | Tái tạo 65,269. Tráo giữa người thật: −1,81 [1,53; 2,15] Full, −4,62 DUAL, −0,79 [−0,30; 3,72] REL. | KEEP |
  | E016 *(agent kia)* | Gộp mean + min trên người tham chiếu (TRAIN 480, 300 bước) | Full +0,31 [−0,36; 0,96], DUAL +0,41 [−2,08; 2,40]: không đạt ngưỡng. | DISCARD (pilot nhỏ) |

  ---

  ## 2. Chiến dịch tự chủ bằng Claude (từ E017)

  Từ đây chiến dịch do một mình Claude vận hành theo vòng Diagnose → Hypothesize → Experiment → Decide,
  không dùng Orchestra/ARA (chỉ đạo người dùng 08-12-2026).

  ### E017 · Bank bằng chứng dùng lại + bốn giả thuyết đầu

  **Hạ tầng (KEEP).** e017_bank.py (`../../scripts/experiments/sigir/remote/e017_bank.py`) chạy pipeline D đúng một lần
  (cùng mã E010) và lưu *chỉ số* thay vì ba số vô hướng cố định: người tham chiếu do grounding dự đoán chọn,
  8 người giống nhất trong mỗi ảnh Top-500, độ tương đồng danh tính, điểm mức ảnh; cho TRAIN-pg3 và canonical VAL,
  hai seed D. e017_lab.py (`../../scripts/experiments/sigir/remote/e017_lab.py`) dựng bằng chứng cặp trên GPU từ vector crop.
  Mỗi arm cross-fit mất ~4 phút (1.000 bước) thay vì phải chạy lại pipeline 20 phút.

  - Cổng parity: replay 3 mô hình E010 đã khóa từ bank → VAL Full 65,269 / Macro 59,812, lệch tối đa 0,001 điểm so với `e010.json`. **Đạt.**
  - Tách độ tương đồng danh tính D thành hai phần (body, head) khớp lại giá trị gốc, lệch tối đa 5e−4.
  - Chi phí: upload 3.600 ảnh tham chiếu TRAIN (~230 MB, 12 phút, không ghi đĩa); bank 0,97 GB trong `/dev/shm/rcr-sigir-e017`.

  **Chẩn đoán dẫn tới giả thuyết.**
  - E014: với RELATIONAL, bằng chứng hiện có không cải thiện thứ hạng trong nhóm ảnh đúng người (Same-ID AP 72,8 vs 72,7 của S_D).
  - E001 + E014: ảnh dương thay đổi ngoại hình đúng như điều kiện mô tả, nên độ tương đồng body bị nhiễu bởi điều kiện;
    D lại trộn cứng `(body + head)/2`.
  - Thống kê câu TRAIN: 40% câu một Subject và 59% câu hai Subject có từ chỉ vị trí/quan hệ không gian
    (next to 506, left 402, front 377, right 359, behind 234…); crop người không mang thông tin vị trí trong ảnh.

  **Giả thuyết (ghi trước khi chạy, xem ledger E017 `started`).**

  | Mã | Giả thuyết | Điều kiện bác bỏ |
  |---|---|---|
  | H17a | mean + min trên người tham chiếu biểu diễn phép hội giữa các Subject (hoàn tất kế hoạch E011 trên TRAIN-pg3) | CI so với E010 chứa 0 |
  | H17b | Định tâm cosine điều kiện theo từng người tham chiếu thay vì theo query | CI chứa 0 |
  | H17c | Đọc riêng hai phần danh tính (body, head) cạnh bằng chứng điều kiện → phép hội mức người có thể "giải thích" thay đổi ngoại hình | CI chứa 0; đối chứng cùng số đầu vào với danh tính gộp lặp lại |
  | H17d | Vector crop chứa thông tin điều kiện mà cosine đóng băng không đọc ra; thêm số hạng song tuyến tính hạng 16 khởi tạo 0 | Không tăng trên cross-fit ⇒ giới hạn ở biểu diễn, không phải bộ đọc |

  **Kết quả batch 1** (TRAIN-pg3, cross-fit 5 fold theo album, 1.000 bước, seed fit 0, seed D 0/21).
  [spec](specs/batch1.json) · [kết quả đầy đủ](outputs/batch1.out.json)

  Mức tuyệt đối trên TRAIN-pg3 (Full AP tính trên toàn bộ ảnh dương của phần gallery):

  | Arm | AP Top-500 | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | S_D (không rerank) | 58,77 | 58,55 | 60,36 | 57,55 | 62,84 | 60,85 | 60,21 | 70,68 | 78,63 |
  | `e010` (tái tạo E010) | 67,07 | 66,80 | 66,08 | 67,23 | 70,06 | 65,62 | 61,40 | 77,35 | 81,61 |
  | `low` (mean + min) | 67,86 | 67,59 | 66,14 | 68,42 | 70,02 | 65,86 | 60,28 | 78,46 | 81,43 |
  | `refcentre` | 67,10 | 66,83 | 66,14 | 67,24 | 70,04 | 65,72 | 61,55 | 77,38 | 81,64 |
  | `idparts` (danh tính body/head tách) | 67,44 | 67,15 | 66,49 | 67,54 | 70,48 | 66,02 | 61,90 | 77,68 | 82,13 |
  | `id-repeat` (đối chứng dung lượng) | 67,13 | 66,86 | 66,12 | 67,29 | 70,30 | 65,34 | 61,54 | 77,51 | 81,45 |
  | `rank16` (bộ đọc điều kiện học được) | 67,99 | 67,67 | 67,11 | 68,06 | 70,93 | 69,33 | 60,13 | 79,84 | 80,19 |

  Δ ghép cặp so với `e010` [CI 95%]:

  | Arm | AP Top-500 | Same-ID AP | ID-R@1 | IND | GROUP | DUAL | REL |
  |---|---|---|---|---|---|---|---|
  | `low` | **+0,79 [0,51; 1,13]** | +1,11 [0,84; 1,44] | −0,17 [−0,75; 0,40] | +1,19 [0,83; 1,65] | −0,05 [−1,22; 1,15] | +0,24 [−0,93; 1,31] | −1,12 [−2,16; −0,28] |
  | `refcentre` | +0,02 [−0,01; 0,06] | +0,04 | +0,03 | +0,01 | −0,02 | +0,10 | +0,15 |
  | `idparts` | **+0,36 [0,12; 0,61]** | +0,33 [0,15; 0,55] | +0,52 [0,01; 1,00] | +0,32 | +0,42 | +0,40 | +0,50 |
  | `id-repeat` | +0,06 [−0,10; 0,19] | +0,16 | −0,15 | +0,06 | +0,23 | −0,28 | +0,14 |
  | `rank16` | **+0,91 [0,24; 1,61]** | **+2,49 [1,92; 3,13]** | **−1,42 [−2,58; −0,38]** | +0,83 [0,01; 1,67] | +0,86 [−1,42; 3,72] | **+3,71 [1,43; 5,85]** | −1,27 [−3,42; 1,06] |

  **Quyết định.**
  - H17a mean+min — **REFINE**. Có lợi tổng thể nhưng *không* qua cơ chế dự đoán: DUAL không tăng, RELATIONAL giảm;
    lợi ích nằm ở INDIVIDUAL (query mà grounding dự đoán chọn nhiều người tham chiếu). Cần lặp seed fit ở 3.000 bước trước khi giữ.
  - H17b định tâm theo người tham chiếu — **DISCARD** (+0,02).
  - H17c tách danh tính — **KEEP (nhỏ)**: +0,36, đối chứng cùng số đầu vào chỉ +0,06; ID-R@1 cũng tăng.
  - H17d bộ đọc điều kiện hạng 16 — **REFINE**: cosine đóng băng đọc thiếu thông tin điều kiện có trong vector crop
    (Same-ID AP +2,5, DUAL +3,7), nhưng phải trả bằng thứ hạng danh tính (ID-R@1 −1,4).

  **Bài học.** Giới hạn của việc xếp hạng trong nhóm đúng người nằm ở *bộ đọc* điều kiện chứ không chỉ ở biểu diễn.
  Mọi cải thiện về điều kiện tới giờ (loss cân bằng E014, bộ đọc hạng 16) đều đánh đổi với danh tính
  ⇒ câu hỏi tiếp theo: bằng chứng danh tính nào tách được "cùng người" khỏi "cùng khoảnh khắc".

  Chi phí: dựng bank 20 phút một lần; 2,5 phút/arm tĩnh; 10,4 phút cho arm hạng 16.

  ### E018 · Tương đồng ngoại hình gốc với người tham chiếu; hình học người đọc theo câu

  | Mã | Giả thuyết | Điều kiện bác bỏ |
  |---|---|---|
  | H18a | Ảnh dương là *cùng người ở trạng thái đã đổi*; ảnh âm cùng người thường gần khoảnh khắc tham chiếu. Độ tương đồng D trộn "cùng người" với "cùng ngoại hình". Thêm cosine SigLIP 2 gốc giữa người tham chiếu và người trong ảnh (body, head) để phép hội đọc được danh tính *khi biết* ngoại hình đã đổi. Dự đoán: Same-ID AP và ID-R@1 cùng tăng. | CI AP Top-500 chứa 0 |
  | H18b | Bộ đọc song tuyến tính hạng 8 giữa view Subject và hộp người (cx, cy, w, h; biến thể thêm thứ tự trái-phải và số người). | CI chứa 0 (E004 từng không thấy lợi ích ở cột hình học mức ảnh trên 480 query) |

  **Kết quả batch 2** (cùng giao thức batch 1). [spec](specs/batch2.json) · [kết quả đầy đủ](outputs/batch2.out.json)

  | Arm | AP Top-500 | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `e010` (mốc) | 67,07 | 66,80 | 66,08 | 67,23 | 70,06 | 65,62 | 61,40 | 77,35 | 81,61 |
  | `native` (+ cosine SigLIP gốc ref↔người) | 67,49 | 67,20 | 66,98 | 67,37 | 70,99 | 67,47 | 62,11 | 77,69 | 82,11 |
  | `idparts+native` | 67,55 | 67,26 | 66,98 | 67,45 | 70,57 | 67,29 | 62,60 | 77,70 | 82,34 |
  | `geo8` (hộp người đọc theo câu) | 67,15 | 66,87 | 66,12 | 67,31 | 70,12 | 65,60 | 61,46 | 77,54 | 81,58 |
  | `geo8-order` (+ thứ tự trái-phải, số người) | 67,15 | 66,87 | 66,12 | 67,31 | 70,01 | 65,75 | 61,39 | 77,42 | 81,58 |
  | `low+idparts+native` | 68,01 | 67,72 | 66,97 | 68,16 | 71,78 | 66,31 | 61,62 | 78,42 | 81,90 |
  | **`list-loss`** (đầu vào E010, loss listwise) | **68,73** | **68,44** | **67,30** | 69,10 | 71,40 | 67,14 | 61,57 | 79,13 | 81,53 |

  Δ ghép cặp so với `e010` [CI 95%]:

  | Arm | AP Top-500 | Same-ID AP | ID-R@1 | IND | GROUP | DUAL | REL |
  |---|---|---|---|---|---|---|---|
  | `native` | +0,41 [0,19; 0,63] | +0,34 | +0,50 [0,07; 0,92] | +0,14 | +0,92 [0,21; 1,57] | **+1,85 [0,98; 2,63]** | +0,72 [0,08; 1,47] |
  | `idparts+native` | +0,47 [0,18; 0,78] | +0,35 | +0,74 [0,22; 1,24] | +0,22 | +0,51 | +1,67 [0,82; 2,59] | +1,20 [0,45; 2,09] |
  | `geo8` | +0,07 [−0,11; 0,26] | +0,19 | −0,03 | +0,08 | +0,06 | −0,03 | +0,07 |
  | `geo8-order` | +0,07 [−0,09; 0,25] | +0,08 | −0,03 | +0,09 | −0,05 | +0,13 | −0,01 |
  | `low+idparts+native` | +0,94 [0,60; 1,33] | +1,07 | +0,30 | +0,93 | +1,71 [0,49; 3,12] | +0,69 | +0,22 |
  | **`list-loss`** | **+1,66 [1,19; 2,24]** | **+1,78 [1,22; 2,54]** | −0,08 [−0,95; 0,68] | +1,88 [1,37; 2,52] | +1,34 [−0,49; 3,33] | +1,51 [−0,29; 3,25] | +0,18 [−1,23; 1,38] |

  **Quyết định.**
  - H18a ngoại hình gốc — **KEEP (nhỏ)**: lợi ích tập trung ở query hai Subject (DUAL +1,85, REL +0,72), ID-R@1 cũng tăng.
    Trên nền đã tách danh tính: +0,11 [−0,11; 0,35] tổng thể, DUAL +1,27 [0,59; 2,12].
  - H18b hình học người đọc theo câu — **DISCARD**: +0,07. Từ chỉ vị trí xuất hiện nhiều nhưng hộp người đọc theo view Subject không giúp xếp hạng (trùng E004).
  - Tổ hợp các biến thể bằng chứng tĩnh bão hòa quanh +1.
  - **Loss listwise — KEEP, hiệu ứng lớn nhất tới giờ.** Cùng đầu vào, cùng số tham số; mỗi Full Positive so với mọi ứng viên khác cùng lúc,
    `−log e^{s+} / (e^{s+} + Σ e^{s−})`, thay cho trung bình logistic trên các cặp. Không mất danh tính.

  **Bài học.** Trung bình trên 500 số hạng theo cặp tiêu gradient vào các ứng viên dễ. Giới hạn đầu tiên của E010 là *mục tiêu xếp hạng*, không phải bằng chứng.
  Công thức nền mới để chọn trên TRAIN: đầu vào E010 + loss listwise.

  ### E019 · Mở rộng tập tham chiếu mức người; sàng lọc lại trên nền listwise

  | Mã | Giả thuyết | Điều kiện bác bỏ |
  |---|---|---|
  | H19a | Danh tính có tính bắc cầu: người được ghép tự tin trong các ứng viên đầu bảng là *thêm một góc nhìn* của người tham chiếu. Thêm kênh "độ tương đồng D của người trong ảnh với người đã ghép ở 4 ứng viên tốt nhất khác" (không dùng nhãn) sẽ tăng thứ hạng danh tính cho ảnh dương khác khoảnh khắc với ảnh tham chiếu. Dự đoán: ID-R@1 và AP Top-500 tăng. | CI chứa 0 |
  | H19b | Trên nền listwise, mean+min / tách danh tính + ngoại hình gốc / bộ đọc hạng 16 còn giữ lợi ích? | CI so với `list-loss` chứa 0 |
  | H19c | Loss listwise có nhạy với nhiệt độ (0,5; 2) và số bước (3.000)? | — (kiểm tra độ bền, không phải dò siêu tham số) |

  **Kết quả batch 3–4.** [batch3](outputs/batch3.out.json) · [batch4](outputs/batch4.out.json)

  | Arm | so với | Δ AP Top-500 | Δ Same-ID AP | Δ ID-R@1 | Δ IND | Δ GROUP | Δ DUAL | Δ REL |
  |---|---|---|---|---|---|---|---|---|
  | `qe` (loss cặp) | `e010` | +0,51 [0,24; 0,80] | +0,80 | −0,09 | +0,57 | −0,12 | +0,58 | +0,42 |
  | `qe-sims` (không kèm độ tin) | `e010` | +0,46 [0,16; 0,78] | +0,88 | −0,39 | +0,50 | −0,08 | +0,35 | +0,60 |
  | `L-low` (listwise + mean+min) | `list-loss` | +0,04 [−0,27; 0,30] | +0,23 | −0,62 [−1,22; −0,04] | +0,20 | −0,44 | −0,19 | −0,55 |
  | `L-idn` (listwise + tách danh tính + ngoại hình gốc) | `list-loss` | **+0,39 [0,12; 0,67]** | +0,28 | +0,12 | +0,31 | +0,60 | +0,21 | +0,79 |
  | `L-qe` (listwise + mở rộng tham chiếu) | `list-loss` | **+0,42 [0,08; 0,75]** | +0,34 | −0,02 | +0,36 | +0,47 | +0,65 | +0,59 |
  | `L-tau0.5` | `list-loss` | +0,04 [−0,17; 0,25] | +0,08 | −0,46 | +0,10 | −0,42 | 0,00 | −0,07 |
  | `L-tau2` | `list-loss` | +0,12 [−0,10; 0,33] | +0,22 | −0,14 | +0,18 | +0,19 | −0,16 | −0,24 |
  | `L-3000` (3.000 bước) | `list-loss` | +0,04 [−0,22; 0,30] | +0,45 | −0,69 | +0,23 | −0,19 | −0,18 | −1,02 [−1,64; −0,47] |
  | `L-rank16` | `list-loss` | **CRASH** (lỗi harness, đã sửa, sẽ chạy lại) | | | | | | |

  Mức tuyệt đối tốt nhất trên TRAIN-pg3 tới đây: `L-qe` AP Top-500 69,15 / Full 68,86 / Macro 67,83; `L-idn` 69,12 / 68,81 / 67,78.

  **Quyết định.**
  - H19a mở rộng tập tham chiếu — **KEEP (nhỏ)**, nhưng *không* theo con đường dự đoán: ID-R@1 không đổi, lợi ích ở Same-ID AP.
    Người tham chiếu bổ sung giúp *sắp xếp* các ảnh đúng người chứ không giúp *tìm* người.
  - mean+min — **DISCARD**: +0,04 trên nền listwise. Lợi ích +0,79 dưới loss cặp là tác dụng của mục tiêu tối ưu, không phải phép hội giữa các Subject.
  - Tách danh tính + ngoại hình gốc — **KEEP (nhỏ)**: +0,39 trên nền listwise.
  - Loss listwise bền với nhiệt độ (0,5 và 2 đều trong nhiễu) ⇒ không cần siêu tham số; 3.000 bước không hơn 1.000 bước ⇒ giữ 1.000.

  **Chẩn đoán theo case** (arm `list-loss` so với `e010`, TRAIN-pg3):

  | Case | Full AP | Same-ID AP | ID-R@1 |
  |---|---|---|---|
  | INDIVIDUAL | 67,2 → 69,1 | 77,6 → 79,1 | 81,8 → 82,8 |
  | GROUP | 70,1 → 71,4 | 81,9 → 84,4 | 81,9 → 79,8 |
  | DUAL | 65,6 → 67,1 | 75,1 → 77,8 | 82,7 → 80,8 |
  | RELATIONAL | 61,4 → 61,6 | 73,3 → 75,4 | **78,6 → 74,1** |

  Với query nhiều người, xếp hạng điều kiện tốt lên thì ảnh *sai người* trồi lên: ứng viên sai danh tính đứng cao nhất thường khớp mạnh một người tham chiếu (0,66)
  và khớp yếu người còn lại (0,51); ở 27–41% trường hợp cả hai người tham chiếu cùng chọn *một* người trong ảnh.

  **Phát hiện về grounding (dùng nhãn TRAIN để chẩn đoán, không dùng khi suy luận).**

  | Case | Số người gán nhãn của Subject | Grounding dự đoán chọn *nhiều hơn* nhãn |
  |---|---|---|
  | INDIVIDUAL | 1 người (3.340/3.590) | **65,6%** query |
  | GROUP | 2–5 người | 50,0% |
  | DUAL | 2 | 7,6% |
  | RELATIONAL | 2 | 6,2% |

  E010 lấy trung bình *đều* trên mọi người được chọn, bỏ qua xác suất membership (0,35–1,0), khi quá 4 người thì giữ "4 người đầu theo thứ tự slot",
  và đọc câu số nhiều ("a group of people is…") cho crop của *một* người. Full AP cross-fit của INDIVIDUAL theo số người grounding chọn:
  1 người → 73,8 · 2 → 71,4 · 3 → 69,8 · ≥4 → 58,4.

  ### E020 · Độ tin cậy của grounding bên trong phép hội tham chiếu (bank bản 2)

  **Giả thuyết.** Nếu mỗi người tham chiếu mang theo xác suất membership (làm đầu vào cặp và trọng số gộp), phép hội có thể giảm trọng số thành viên không chắc chắn;
  nếu bằng chứng mức người của query một Subject đọc câu số ít, cosine điều kiện mô tả đúng một người như crop thể hiện.
  **Dự đoán:** INDIVIDUAL và GROUP tăng, rõ nhất ở query có ≥2 người được chọn. **Bác bỏ nếu:** CI so với nền listwise (fit lại trên bank bản 2) chứa 0.

  Bank bản 2 (`/dev/shm/rcr-sigir-e017b`): cùng pipeline, thêm xác suất membership của từng người tham chiếu, giữ 4 người *xác suất cao nhất* khi grounding chọn nhiều hơn,
  lưu câu số ít và số nhiều của query một Subject.

  **Kết quả batch 5** (bank bản 1, nền listwise). [spec](specs/batch5.json) · [kết quả](outputs/batch5.out.json)

  | Arm | Δ AP Top-500 so với `list-loss` | Δ Same-ID AP | Δ ID-R@1 | Δ IND | Δ GROUP | Δ DUAL | Δ REL | Quyết định |
  |---|---|---|---|---|---|---|---|---|
  | `L-scene` (câu ↔ vector toàn ảnh; ảnh tham chiếu ↔ ảnh ứng viên) | +0,21 [−0,10; 0,53] | +0,27 | −0,37 | +0,24 | +0,29 | −0,10 | +0,07 | DISCARD |
  | `L-scene-rank16` (bộ đọc học được ở mức ảnh) | **−11,23 [−12,43; −10,01]** | −4,31 | −12,16 | −11,36 | −6,06 | −13,40 | −12,54 | DISCARD |
  | `L-balance` (lấy mẫu cân bằng 4 case, chẩn đoán) | −1,25 [−1,62; −0,85] | −1,47 | +0,03 | −1,82 | +0,16 | +0,78 [−0,45; 2,14] | +0,09 | DISCARD |
  | `L-wide` (φ rộng 16, ρ 64) | +0,03 [−0,27; 0,30] | +0,38 | −0,73 | +0,17 | −1,09 | +0,29 | −0,18 | DISCARD |
  | `L-idn-qe` (tách danh tính + ngoại hình gốc + mở rộng tham chiếu) | **+0,72 [0,40; 1,06]** | +0,61 | −0,11 | +0,57 | +0,45 | **+2,27 [0,57; 4,10]** | +0,70 | KEEP |

  `L-idn-qe` là arm TRAIN tốt nhất tới đây: AP Top-500 **69,45** · Full **69,15** · Macro **68,30** (E010: 67,07 · 66,80 · 66,08).

  **Bài học.**
  - Bộ đọc song tuyến tính học được trên vector *toàn ảnh* gây hại nặng (−11 điểm). **Đính chính (sau batch 6):** lúc đầu tôi ghi nguyên nhân là
    "ghi nhớ album TRAIN"; điều đó *chưa được kiểm chứng*. Bộ đọc hạng 16 mức người cũng sụp −11,9 trên nền listwise trong khi dưới loss cặp là +0,9,
    nên nguyên nhân khả dĩ hơn là mất ổn định tối ưu (bước Adam 3e−3 trên ma trận 768×16, sau đó nhân 30 khi định tâm). Đang kiểm tra bằng bước học riêng cho bộ đọc (batch 8).
  - DUAL/RELATIONAL không bị giới hạn bởi trọng số của chúng khi fit (cân bằng case không giúp), cũng không bởi dung lượng mô hình.

  ### E021 · Danh tính loại trừ: đối thủ từ chính ảnh tham chiếu

  **Giả thuyết.** Ứng viên sai danh tính khó nhất đến từ cùng sự kiện với ảnh tham chiếu và chứa *những người khác* của ảnh đó.
  Bộ chấm biết một người trong ảnh giống thành viên Subject tới đâu, nhưng không biết người đó có giống một người khác trong ảnh tham chiếu hơn không.
  Vì một người trong ảnh chỉ có thể là tối đa một người tham chiếu, độ tương đồng D với "người khác giống nhất trong ảnh tham chiếu" là bằng chứng *chống lại* phép ghép.
  **Dự đoán:** ID-R@1 tăng, rõ nhất ở query hai Subject. **Bác bỏ nếu:** CI so với nền listwise chứa 0.

  **Kết quả batch 6–7** (bank bản 1, nền listwise). [batch6](outputs/batch6.out.json) · [batch7](outputs/batch7.out.json)

  | Arm | Δ AP Top-500 so với `list-loss` | Δ Same-ID AP | Δ ID-R@1 | Δ IND | Δ GROUP | Δ DUAL | Δ REL | Quyết định |
  |---|---|---|---|---|---|---|---|---|
  | `L-rank16` (bộ đọc điều kiện học được, bước học 3e−3) | **−11,93 [−13,03; −10,84]** | −4,69 | −12,35 | −12,81 | −11,39 | −7,38 | −9,14 | DISCARD như đã chạy |
  | `L-rv` (đối thủ từ ảnh tham chiếu, **một** kênh) | **+0,77 [0,49; 1,09]** | +0,45 | **+0,59 [0,07; 1,22]** | +0,85 [0,52; 1,21] | +0,77 | +0,13 | +0,56 | **KEEP** |

  - **E021 đạt:** dự đoán "thứ hạng danh tính tăng" đúng; dự đoán "rõ nhất ở query hai Subject" sai — lợi ích lớn nhất ở INDIVIDUAL.
    Một kênh này cho bằng cả cụm 12 kênh (tách danh tính + ngoại hình gốc + mở rộng tham chiếu, +0,72).
    Mức tuyệt đối: AP Top-500 69,50 · Full 69,20 · Macro 67,88 · ID-R@1 82,12.
  - **Bộ đọc học được:** sụp trên nền listwise ở bước học 3e−3; cần bước học riêng (đang kiểm tra) trước khi kết luận về hướng này.
  - Arm tổ hợp `L-idn-qe-rv` hết bộ nhớ GPU vì chạy cạnh tiến trình dựng bank (CRASH hạ tầng, không phải kết quả); đã xếp hàng chạy lại.

  ### Rà soát tổng thể #1 (sau ~35 arm, 09-12-2026)

  Người dùng nhắc: nếu tối ưu một hồi không khá hơn thì phải nhìn lại tổng thể. Tình hình trên TRAIN-pg3 (cross-fit theo album):

  | Mốc | AP Top-500 | Full | Macro | Same-ID AP | ID-R@1 |
  |---|---:|---:|---:|---:|---:|
  | S_D | 58,77 | 58,55 | 60,36 | 70,68 | 78,63 |
  | E010 (tái tạo) | 67,07 | 66,80 | 66,08 | 77,35 | 81,61 |
  | + loss listwise | 68,73 | 68,44 | 67,30 | 79,13 | 81,53 |
  | + đối thủ (1 kênh) | 69,50 | 69,20 | 67,88 | 79,58 | 82,12 |
  | + tách danh tính, ngoại hình gốc, mở rộng tham chiếu (không có đối thủ) | 69,45 | 69,15 | 68,30 | 79,74 | 81,41 |

  **Cái gì tạo ra lợi ích thật:** (1) mục tiêu tối ưu (listwise, +1,66); (2) bằng chứng danh tính *có cấu trúc* lấy từ chính ảnh tham chiếu và gallery (đối thủ +0,77; mở rộng tham chiếu +0,42; tách danh tính + ngoại hình +0,39).
  **Cái gì không:** dung lượng mô hình, số bước, nhiệt độ, hình học, bằng chứng mức cảnh, cân bằng case, mean+min, định tâm.

  **Sai số còn lại nằm ở đâu.** Full AP ≈ 69 trong khi Same-ID AP ≈ 79,6: lỗi *danh tính* (ảnh sai người đứng trên ảnh dương) lấy ~10,5 điểm;
  lỗi *điều kiện trong nhóm đúng người* lấy ~20 điểm (trong đó ~3 điểm là ảnh dương nằm ngoài Top-500, không rerank được).
  RELATIONAL gần như không nhúc nhích ở mọi arm.

  **Ba hướng có thể đổi cục diện, theo thứ tự ưu tiên:**
  1. **Grounding** (E020, đang chạy): Subject một người bị chọn thừa ở 65,6% query INDIVIDUAL — INDIVIDUAL chiếm 73% Full mAP. Bậc 1: cho bộ chấm đọc độ tin; bậc 2: sửa chính grounding rồi đặt lại nền.
  2. **Biểu diễn điều kiện:** bằng chứng điều kiện hiện chỉ là hai cosine đóng băng. Bộ đọc học được từng cho Same-ID AP +2,5 dưới loss cũ; cần làm cho nó ổn định dưới listwise.
  3. **Kiểm tra chuyển giao sang VAL:** mọi con số trên là TRAIN. Sau E020 sẽ khóa một ứng viên (listwise + các đầu vào KEEP), fit 3 seed và đọc canonical VAL đúng một lần — để biết lợi ích TRAIN có chuyển giao không trước khi đầu tư tiếp.

  **Kết quả batch 7 (tiếp): tổ hợp mọi đầu vào được giữ, bank bản 1.** `L-idn-qe-rv` = tách danh tính + ngoại hình gốc + mở rộng tham chiếu + đối thủ:
  **+1,08 [0,65; 1,56]** so với nền listwise; AP Top-500 69,81 · Full 69,50 · Macro 68,63 · ID-R@1 82,19 (so với không có đối thủ: +0,36 [0,01; 0,75], ID-R@1 +0,78 [0,27; 1,35]).

  **Kết quả batch v2a (E020, bank bản 2, nền listwise fit lại trên bank mới).** [spec](specs/v2a.json) · [kết quả](outputs/v2a.out.json)

  Bank bản 2 giống hệt bản 1 ở mọi query có ≤4 người được chọn (so sánh tensor, cùng S_D); đổi tập tham chiếu ở 81–87% query có >4 người.

  | Arm | Δ AP Top-500 so với `L` (bản 2) | Δ ID-R@1 | Δ IND | Δ GROUP | Δ DUAL | Δ REL | Quyết định |
  |---|---|---|---|---|---|---|---|
  | nền `e010` / `L` fit lại | 67,05 / 68,77 (bản 1: 67,07 / 68,73) | | | | | | giữ 4 người xác suất cao nhất: **không đổi gì** |
  | `L-mw` (xác suất membership làm đầu vào cặp) | +0,51 [0,18; 0,84] | +0,66 | +0,25 | −0,28 | **+2,76 [1,00; 4,73]** | +1,34 [0,04; 2,85] | KEEP (nhỏ) |
  | `L-wpool` (xác suất làm trọng số gộp) | −0,01 [−0,10; 0,08] | −0,09 | 0,00 | +0,01 | −0,06 | −0,02 | DISCARD |
  | `L-mw-high` (đầu vào + gộp "người khớp tốt nhất") | **+0,84 [0,50; 1,23]** | **+1,28 [0,59; 2,05]** | +0,79 [0,40; 1,23] | −0,81 | +3,01 | +0,85 | KEEP |
  | `L-sg` (câu số ít cho bằng chứng mức người) | +0,45 [0,11; 0,76] | −0,01 | +0,57 [0,18; 0,93] | +0,16 | −0,04 | +0,22 | KEEP (nhỏ) |
  | `L-mw-wpool-sg` | +0,69 [0,32; 1,04] | +0,35 | +0,58 | −0,05 | +2,34 | +0,72 | — |

  **Kết luận E020.** Cho bộ chấm đọc độ tin của grounding chỉ giúp chút ít và *không* sửa được việc chọn thừa ở Subject một người
  (dự đoán "INDIVIDUAL và GROUP tăng mạnh" sai; lợi ích lớn nhất lại ở DUAL). Phải sửa chính grounding.

  > **ĐÍNH CHÍNH (INVALID, đã rút).** Giữa chừng tôi từng báo "người xác suất cao nhất đúng ở mức ngẫu nhiên" và "tập dự đoán đúng 29,9%".
  > Hai con số đó **sai**: membership gán nhãn trong gói E006 được lưu với cột đã nén (người gán nhãn luôn ở cột 0), nên phép so chỉ đo P(slot = 0).
  > Chưa quyết định nào dùng tới chúng. Bảng đúng, đo bằng nhãn theo slot (`annotated_membership`), ở dưới.

  **Chẩn đoán grounding đúng (TRAIN, 3.340 query INDIVIDUAL có một người gán nhãn, hai seed D):**

  | Quy tắc | Trả về đúng người gán nhãn |
  |---|---|
  | Fallback hiện tại — người đó nằm trong tập được chọn | 94,6–95,2% |
  | Fallback — người xác suất cao nhất là người đó | 64,5–64,8% |
  | Fallback — tập được chọn đúng chính xác | **32,3–32,9%** (ảnh tham chiếu ≥2 người: 6–8%) |
  | **Selector học được** (production chỉ dùng cho query có *hai* mô tả số ít) | **88,0–88,6%** (ảnh 2–5 người: 82–87%; ≥6 người: 78%) |

  **Bằng chứng từ gói có sẵn của E006** (cùng pipeline, cùng gallery; không chạy oracle mới): S_D với grounding dự đoán 58,55 Full AP so với 65,92 khi dùng membership gán nhãn
  (INDIVIDUAL 57,55 → 66,18; GROUP 62,84 → 72,43; DUAL 60,85 → 61,74; RELATIONAL 60,21 → 61,23; ID-R@1 78,63 → 82,96).
  Lỗi grounding là khoản mất lớn nhất xác định được tới giờ.

  ### E022 · Một quy tắc grounding cho mọi Subject số ít (ĐẶT LẠI NỀN)

  **Giả thuyết.** Subject một người mất nhiều nhất vì nhánh fallback chấm từng người tham chiếu *độc lập* với nền và giữ mọi người vượt ngưỡng.
  Nếu mọi mô tả số ít (một hoặc hai mỗi query) đều được giải mã bởi cùng selector học được, cùng phép MAP có NULL (hòa hoặc NULL thì giữ fallback, y như nhánh hai mô tả),
  thì S_D và mọi thứ fit trên nó sẽ tăng ở INDIVIDUAL.
  **Dự đoán:** S_D trên TRAIN-pg3 tăng vài điểm ở INDIVIDUAL; DUAL/RELATIONAL không đổi (grounding của chúng không đổi); lợi ích còn lại sau khi rerank.
  **Bác bỏ nếu:** CI của bộ chấm listwise fit lại so với chính nó trên grounding cũ chứa 0.

  **Thay đổi.** e022_grounding.py (`../../scripts/experiments/sigir/remote/e022_grounding.py`) bọc `ownership.ground_queries`; không huấn luyện lại module nào;
  việc nhận biết số ít/số nhiều dùng đúng parser production `conditions.selectors` (vốn đã dùng cho nhánh hai mô tả).
  **Lưu ý:** selector từng được fit trên một tập pilot của TRAIN (756 dòng một mô tả), nên ~23% query INDIVIDUAL của TRAIN là in-sample với nó; VAL hoàn toàn out-of-sample.

  **Đặt lại nền (theo yêu cầu người dùng).** S_D và Top-500 thay đổi ⇒ chạy lại pipeline trên TRAIN-pg3 *và* canonical VAL (bank bản 3, `/dev/shm/rcr-sigir-e022`,
  nhãn cho bộ chấm dựng lại cho thứ hạng mới bằng định nghĩa của repo); fit lại E010 và nền listwise trên bank mới rồi mới sàng lọc lại từng thành phần.
  VAL chưa được chấm cho tới khi khóa ứng viên.

  **Kết quả batch g1 (bank bản 3).** [spec](specs/g1.json) · [kết quả](outputs/g1.out.json)

  | Arm (bank bản 3) | AP Top-500 | Full | Macro | IND | GROUP | DUAL | REL | Same-ID AP | ID-R@1 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | S_D | 63,93 | 63,69 | 61,96 | 64,64 | 62,12 | 60,85 | 60,21 | 74,52 | 81,06 |
  | `e010` | 69,53 | 69,25 | 66,68 | 70,71 | 68,40 | 66,31 | 61,28 | 78,80 | 83,97 |
  | `L` (listwise) | 69,92 | 69,64 | 67,75 | 70,74 | 70,49 | 68,11 | 61,67 | 79,68 | 83,20 |
  | `L-rv` | 70,86 | 70,56 | 68,72 | 71,62 | 72,45 | 68,08 | 62,72 | 79,93 | 84,25 |
  | **`L-idn-qe-rv`** | **71,48** | **71,18** | **69,50** | 72,16 | 71,92 | 70,47 | 63,46 | 80,26 | 84,46 |
  | `L-idn-qe-rv-mw-high` | 71,29 | 71,00 | 69,42 | 71,93 | 72,19 | 70,36 | 63,19 | 80,23 | 84,26 |

  - **E022 — KEEP (nền mới).** Điều kiện bác bỏ không xảy ra: `L` trên bank bản 3 hơn chính nó trên grounding cũ **+1,17 [0,69; 1,66]** AP Top-500
    (ID-R@1 +1,91, INDIVIDUAL +1,60; GROUP −1,32 [−2,78; 0,19]). S_D +5,2; DUAL/REL không đổi như dự đoán.
  - Trên nền mới, loss listwise chỉ còn +0,40 [−0,01; 0,79] so với E010 (trên nền cũ +1,66), và xác suất membership làm đầu vào không còn giúp (−0,19):
    một phần lợi ích trước đây là *sửa hộ grounding*. Tách danh tính + ngoại hình gốc + mở rộng tham chiếu + đối thủ vẫn giữ: +1,55 [1,13; 2,05] so với `L`, DUAL +2,37, REL +1,78.
  - Batch 8 (bộ đọc hạng 16 với bước học riêng) chỉ ghi được arm mốc; hai arm hạng 16 không hoàn tất (bị dừng khi dựng bank bản 3). Chưa có kết luận về hướng này.

  ---

  ## 3. Định hướng lại (chỉ đạo người dùng 09-12-2026)

  Người dùng nhắc lại mục tiêu: một cơ chế reranking **thống nhất, có nguyên lý**, xử lý đúng người *và* đúng điều kiện/quan hệ trên đúng người,
  với DUAL và RELATIONAL là trọng tâm; E010 chỉ là incumbent. Rà soát lại cho thấy:

  - **Những gì đã được chứng minh (TRAIN cross-fit, có CI):** grounding Subject số ít là khoản mất lớn nhất đã sửa được (E022);
    bằng chứng danh tính có cấu trúc lấy từ ảnh tham chiếu và gallery (đối thủ, tách body/head, ngoại hình gốc, mở rộng tham chiếu) giúp ổn định;
    mục tiêu listwise giúp trên nền cũ; binding mức người là nguyên nhân của lợi ích E010 (đối chứng tráo, E015).
  - **Những gì chưa được chứng minh:** lợi ích TRAIN của mọi arm sau E010 trên canonical VAL (chưa đọc); vì sao RELATIONAL gần như không tăng.
  - **Một quan sát cấu trúc:** E010 cộng vào S_D, tức D *không* có A4. Trên VAL, chỉ điểm mức ảnh cho REL 51,1, thêm nhánh người (E010) 54,6, còn D+A4 56,7.
    E010 không làm hại REL so với nền của nó; nó *thiếu* tín hiệu quan hệ cặp người mà A4 mã hóa thủ công.
    Một bộ chấm phân rã theo từng người tham chiếu (pool độc lập rồi lấy trung bình) **không biểu diễn được** một điều kiện là hàm của *cặp* người đã gán.
  - Câu RELATIONAL chủ yếu là quan hệ không gian giữa hai Subject ("S1 đứng bên trái S2", "giữa", "phía trước"), tương tác ("ôm", "bế", "nắm tay") và bối cảnh.

  ### E023 · Chẩn đoán nguyên nhân gốc của DUAL và RELATIONAL (bank bản 3, chỉ đo, không fit)

  Câu hỏi: trong các khả năng (grounding sai người/vai, ghép đích sai hoặc trùng, điều kiện không gắn với danh tính, aggregation mất vai,
  biểu diễn thiếu thông tin quan hệ, bộ đọc không khai thác, mục tiêu huấn luyện, shortlist thiếu ảnh dương), cái nào thực sự giới hạn DUAL/REL?
  e023_diagnose.py (`../../scripts/experiments/sigir/remote/e023_diagnose.py`) đo trên ranking held-out của `L-idn-qe-rv`:
  (1) trần shortlist; (2) AP lấy lại được nếu đẩy từng loại âm xuống dưới mọi ảnh dương — C: đúng người sai điều kiện, P: thiếu một phần người, N: không có ai;
  (3) grounding người tham chiếu so với nhãn; (4) ghép đích theo danh tính và tỉ lệ hai Subject cùng chọn một người;
  (5) AUC trong query của Full Positive so với C cho từng bằng chứng thô, dưới binding oracle / dự đoán / không binding / tráo vai, và với RELATIONAL,
  quan hệ trái–phải của hai người đã gán (từ khóa trong câu chỉ dùng làm nhãn chẩn đoán). kết quả (`e023/e023.json`)

  **Trần shortlist:** 95,95% (REL) – 99,24% (GROUP) ảnh dương nằm trong Top-500 ⇒ shortlist *không* phải nút thắt.

  **AP lấy lại được nếu đẩy một loại âm xuống dưới mọi ảnh dương** (AP Top-500 tính theo query, ranking held-out):

  | Case | AP `L-idn-qe-rv` | C: đúng người, sai điều kiện | P: thiếu một phần người | N: không ai đúng | (S_D: C / P / N) |
  |---|---:|---:|---:|---:|---|
  | INDIVIDUAL | 73,40 | 9,49 | — | 8,27 | 9,69 / — / 10,21 |
  | GROUP | 72,44 | 9,12 | 6,83 | 2,61 | 10,83 / 5,33 / 4,46 |
  | DUAL | 72,04 | **12,31** | 4,89 | 1,97 | 13,83 / 4,73 / 3,51 |
  | RELATIONAL | 65,81 | **13,10** | 5,50 | 3,14 | **12,84** / 5,12 / 3,92 |

  **Grounding người tham chiếu** (so với nhãn; "wrong" gồm cả detection không căn được nhãn): cả hai Subject đúng 80,6% DUAL / 78,5% REL;
  sai một Subject ~13–15%; tráo vai ~1–2%.
  **Ghép đích:** người giống nhất về danh tính đúng 86–91% (F và C); hai Subject chọn *cùng một* người: 11–15% ở ảnh dương, 15–17% ở C, **38–48%** ở ảnh sai người đứng đầu.

  **AUC trong query, Full Positive so với C (đúng người, sai điều kiện):**

  | Bằng chứng | DUAL | RELATIONAL |
  |---|---:|---:|
  | cosine điều kiện, binding oracle | 0,868 | 0,754 |
  | … binding dự đoán (argmax danh tính) | 0,851 | 0,756 |
  | … tráo vai | **0,687** | **0,750** |
  | … không binding (max trên mọi người) | 0,821 | 0,695 |
  | caption z (mức ảnh) | 0,856 | **0,887** |
  | câu ↔ vector toàn ảnh | 0,865 | 0,888 |
  | S_D | 0,838 | 0,850 |
  | bộ chấm `L-idn-qe-rv` | 0,890 | 0,868 |
  | trái–phải của cặp đã gán khớp câu (259 query REL có nêu trái/phải) | — | **0,712** |
  | ngoại hình gốc giống người tham chiếu | 0,350 | 0,437 |

  **Kết luận E023 — nút thắt thật.**
  1. Với cả DUAL và REL, khoản mất lớn nhất là **ảnh đúng người nhưng sai điều kiện** (12–13 điểm AP), gấp đôi khoản thiếu người và gấp 4–6 lần khoản sai người.
    Grounding (≈80% đúng cả hai Subject, tráo vai ≈1%) và ghép đích (86–91%) là thứ yếu; shortlist không giới hạn.
  2. **Bộ chấm không cải thiện được phần điều kiện của RELATIONAL**: khoản C của REL là 12,84 dưới S_D và 13,10 sau rerank. Toàn bộ lợi ích REL đến từ phía danh tính.
  3. Với DUAL, cosine điều kiện mức người **gắn đúng vai** (0,868 so với tráo 0,687). Với REL thì **không** (0,754 so với 0,750): view Subject của câu quan hệ gần như giống nhau ở hai vai,
    và yếu hơn tín hiệu mức ảnh (0,888). Bộ chấm học được còn xếp ảnh đúng người của REL *kém hơn* caption z đứng một mình (0,868 so với 0,887).
  4. **Vị trí tương đối của cặp người đã gán** là bằng chứng mạnh chưa được dùng (AUC 0,712 chỉ với một bit trái/phải trên 38% query REL).
    Không đầu vào nào của bộ chấm mang vị trí tương đối; A4 mang nó bằng luật thủ công, E010 bỏ A4.
  5. Ảnh sai người đứng đầu thường là ảnh mà hai Subject cùng bám vào một người (38–48%): một ràng buộc gán cặp có thể nhận ra, nhưng ở ảnh dương tỉ lệ này cũng 11–15% nên không dùng làm ràng buộc cứng.

  ### E024 · Factor quan hệ cặp trên cặp người đã gán theo danh tính

  **Giả thuyết.** Điều kiện RELATIONAL là hàm của *cặp* người đã gán. Một factor
  `E_rel = Σ_{j1≠j2} a₁(j1)·a₂(j2)·(Uᵀs)·h(g(j1, j2))`, với `a_k = softmax_j(β·sim(Subject k, j))` là binding mềm theo danh tính, `s` vector câu,
  `g` hình học của cặp có thứ tự (dx, dy theo cỡ người, tỉ lệ cao/rộng, IoU, vị trí ngang), `h` MLP nhỏ khởi tạo 0, cho phép phép hội đọc được quan hệ.
  Bằng 0 với query một Subject; một tham số β, ma trận U hạng 4. Không parser, không luật theo loại query.
  **Dự đoán:** REL tăng ≥ 1,5 điểm (CI không chứa 0) so với `L-idn-qe-rv`; DUAL ≥ 0; INDIVIDUAL/GROUP không đổi.
  **Đối chứng (ghi trước):** binding đều (không theo danh tính), tráo hai Subject khi chấm held-out, bỏ câu (một vector hằng). **Bác bỏ nếu** CI của REL chứa 0 hoặc các đối chứng giữ được lợi ích.
  [spec](specs/r1.json)

  *Ghi chú hạ tầng:* lần chạy đầu hết bộ nhớ GPU (lưới 8×8 cặp người × 500 ứng viên × 16 kênh) — CRASH, không phải kết quả.
  Factor giờ lấy 3 người giống nhất về danh tính của mỗi Subject (9 cặp có thứ tự; khối lượng binding tập trung ở đó); đối chứng binding đều vẫn dùng mọi người (fp16). Spec không đổi.

  **Lần chạy 1 — LỖI HẠ TẦNG, không phải kết quả.** LX-R4, binding đều và tráo Subject cho kết quả *giống hệt từng bit*
  (CI cặp đúng [0, 0]), tức factor luôn bằng 0. Nguyên nhân: trong `relate()` người không hợp lệ được điền −∞ *trước* khi nhân với `rel_beta`
  học được, nên ∂/∂β chứa 0·(−∞) = NaN ngay bước 1. β thành NaN, mọi trọng số binding qua `nan_to_num` thành 0, và nhánh quan hệ tắt suốt quá trình fit.
  Sửa: điền hữu hạn, mặt nạ nhân sau softmax; `fit` giờ báo lỗi nếu còn tham số không hữu hạn. Kết quả lỗi được lưu ở
  `e024/r1.nanbug.out.json` (máy chủ: `e017x/nanbug/`). Những gì đo được ở lần chạy lỗi chỉ cho thấy thêm một đầu vào
  hằng 0 vào ρ làm AP Top-500 −0,25 [−0,48, −0,05] do khởi tạo khác (nhiễu seed fit, ước lượng hữu ích về độ dao động).

  **Lần chạy 2 (đã sửa), TRAIN-pg3 cross-fit** ([e024/r1.out.json](outputs/gpu1/e017x/r1.out.json)), Δ so với `L-idn-qe-rv`:

  | arm | Top-500 | DUAL | REL | GROUP | ID-R@1 |
  |---|---|---|---|---|---|
  | LX-R4 (binding theo danh tính, có câu) | −0,71 [−1,09, −0,34] | −6,00 [−8,44, −3,82] | −2,75 [−4,52, −0,85] | +1,22 | −0,66 |
  | LX-R4-uniform | −0,06 | −0,70 | −1,17 | +1,24 | −0,04 |
  | LX-R4-swap (tráo khi chấm) | −0,94 | −6,24 | −4,91 [−7,29, −2,68] | +1,22 | −0,88 |
  | LX-R4-notext (một vector hằng) | +0,27 [−0,02, +0,60] | +1,57 [+0,03, +3,33] | −0,18 | +0,94 | +0,20 |
  | L-R4 vs L | −0,57 | −6,18 | −2,61 | +0,47 | −0,21 |

  **Kết luận: BÁC BỎ theo tiêu chí ghi trước** (REL giảm, không tăng). Tuy vậy, hai điều có thông tin:
  1. Factor *có* đọc chiều vai: tráo Subject khi chấm làm REL giảm thêm −2,16 [−4,28, −0,46] so với LX-R4, nên tín hiệu có hướng đã được học.
  2. Thiệt hại nằm ở nhánh câu. Có câu thì DUAL −6; bỏ câu (vector hằng) thì DUAL +1,57; binding đều thì gần 0.
    Giải thích nhất quán: phép đọc 768-d của câu (`rel_text`) học ở bước 3e−3 khớp quá mức theo câu. Đây là cùng kiểu thất bại của bộ đọc E026 ở bước học lớn.
    Kiểm tra trực tiếp trong E027.

  ### E026 · Kết quả

  [e024/r3.out.json](outputs/gpu1/e017x/r3.out.json), Δ so với `L-idn-qe-rv`:

  | arm | Top-500 | Full | Macro | DUAL | REL | Same-ID | ID-R@1 |
  |---|---|---|---|---|---|---|---|
  | LX-rank16-lr1e-4 | −1,16 [−1,88, −0,34] | 69,99 | 68,83 | +1,14 | −1,44 | +0,27 | −2,06 [−3,02, −1,06] |
  | **LX-rank16-lr3e-5** | **+0,77 [+0,14, +1,50]** | **71,90** | **70,68** | **+2,40 [+0,62, +4,15]** | +0,78 [−1,20, +2,70] | **+1,11 [+0,61, +1,67]** | +0,06 |

  Giá trị tuyệt đối của LX-rank16-lr3e-5: IND 72,65 · GROUP 72,96 · DUAL 72,88 · REL 64,23.

  **Kết luận: GIỮ (có điều kiện).** Ở 3e−5 dự đoán đúng: Top-500 và Same-ID tăng với CI không chứa 0, và lợi ích dồn vào DUAL, đúng khoản mất C mà E023 chỉ ra.
  Ở 1e−4 thì sụp, nên bộ đọc nhạy với bước học. Cần kiểm tra độ ổn định theo seed trước khi khóa (E027).
  Đây là ứng viên TRAIN tốt nhất đến nay (Full 71,90, Macro 70,68).

  ### E027 · Ổn định seed của bộ đọc; factor quan hệ với bước học nhỏ cho phép đọc câu

  **Câu hỏi.** (a) Lợi ích của LX-rank16-lr3e-5 có giữ qua seed fit 7 và 21 không? (b) Thất bại của E024 có phải do khớp quá mức của phép đọc câu `rel_text` hay không?
  **Dự đoán và tiêu chí (ghi trước).**
  (a) Cả hai seed: Top-500 so với `L-idn-qe-rv` dương, và trung bình 3 seed có cận dưới CI > 0. Nếu một seed âm với CI không chứa 0 thì không khóa.
  (b) `LX-R4-slow` (readout_lr 3e−5) không còn hại DUAL (CI chứa 0 hoặc dương) và REL ≥ +1,0 so với `L-idn-qe-rv`; tráo Subject khi chấm làm mất lợi ích REL.
  Nếu REL vẫn ≤ 0 thì hướng "hình học cặp + câu" bị đóng cho đến khi có biểu diễn quan hệ tốt hơn (ví dụ đặc trưng thị giác của vùng cặp).
  [spec](specs/r4.json)

  **Kết quả** ([e024/r4.out.json](outputs/gpu1/e017x/r4.out.json)).

  (a) **Ổn định seed: ĐẠT.** Δ Full so với `L-idn-qe-rv` qua ba seed fit:

  | seed | Full | Macro | IND | GROUP | DUAL | REL | Δ Full vs L-idn-qe-rv |
  |---|---|---|---|---|---|---|---|
  | 0 | 71,90 | 70,68 | 72,65 | 72,96 | 72,88 | 64,23 | +0,72 [+0,10, +1,44] |
  | 7 | 72,07 | 70,78 | 72,86 | 73,71 | 72,37 | 64,18 | +0,89 [+0,26, +1,55] |
  | 21 | 72,32 | 70,60 | 73,32 | 73,65 | 71,29 | 64,14 | +1,14 [+0,65, +1,73] |

  Cả ba seed đều có CI không chứa 0. DUAL dao động khoảng ±0,8 giữa các seed, nên chênh lệch DUAL nhỏ hơn ~1,5 điểm ở một seed không đáng tin.

  (b) **Factor quan hệ với bước học nhỏ: BÁC BỎ.** `LX-R4-slow` hết gây hại (so với LX-R4: DUAL +6,42, REL +1,92), xác nhận nguyên nhân thất bại của E024 là khớp quá mức.
  Nhưng so với `L-idn-qe-rv` thì REL −0,82 [−2,30, +0,76] và Full −0,03. Tráo vai không đổi gì (REL +0,19), tức factor gần như không còn tín hiệu quan hệ.
  Theo tiêu chí đã ghi trước, đóng hướng "hình học cặp hộp + câu". Hình học hộp của cặp người không đủ để biểu diễn quan hệ RELATIONAL trong dữ liệu này
  (AUC 0,71 của side_agree ở E023 chỉ áp dụng cho một tập con mô tả trái/phải). Biểu diễn quan hệ cần bằng chứng thị giác của vùng cặp người: mở lại khi có module đó.

  ### E025 · Danh tính quyết định người, điều kiện đọc trên người đó (binding attention)

  **Vấn đề.** E010 gộp `φ(danh tính, điều kiện)` bằng mean và **max trên các người trong ảnh**: bằng chứng điều kiện mạnh ở *một người khác*
  có thể thắng max, đúng kiểu bù trừ mà bài toán cấm. **Giả thuyết.** Gán mỗi người tham chiếu bằng danh tính thôi,
  `a_r(j) = softmax_j(β·sim(r, j))`, rồi đọc `Σ_j a_r(j)·φ(e_rj)`, biểu diễn trực tiếp ràng buộc binding với một tham số.
  **Dự đoán:** AP Top-500 không thấp hơn pool tập hợp (cận dưới CI > −0,3), ID-R@1 và DUAL không thấp hơn; nếu ngang thì ưu tiên vì có cấu trúc.
  **Bác bỏ nếu** AP Top-500 hoặc DUAL thấp hơn với CI không chứa 0. Ba nền: `e010` (loss cặp), `L`, `L-idn-qe-rv`. [spec](specs/r2.json)

  **Kết quả** (TRAIN-pg3 cross-fit, [e024/r2.out.json](outputs/gpu1/e017x/r2.out.json)). Gradient hữu hạn (mặt nạ đặt *sau* khi nhân β), nên kết quả hợp lệ.

  | arm | Top-500 | Full | Macro | IND | GROUP | DUAL | REL | Same-ID | ID-R@1 | Δ Top-500 vs nền | Δ DUAL vs nền |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | e010-bind | 68,58 | 68,31 | 66,00 | 69,61 | 67,94 | 64,93 | 61,50 | 78,20 | 83,54 | −0,94 [−1,28, −0,60] | −1,39 [−2,23, −0,67] |
  | L-bind | 69,78 | 69,49 | 67,46 | 70,66 | 70,17 | 67,50 | 61,50 | 79,53 | 83,02 | −0,15 [−0,46, +0,15] | −0,60 [−1,64, +0,30] |
  | LX-bind | 70,31 | 70,01 | 68,12 | 71,09 | 71,26 | 67,61 | 62,51 | 79,74 | 83,25 | −1,17 [−1,54, −0,83] | −2,86 [−4,03, −1,43] |

  **Kết luận: BÁC BỎ.** Ở hai trên ba nền, AP Top-500 và DUAL giảm với CI không chứa 0; ID-R@1 cũng giảm. Phần thua lớn nhất là DUAL
  dưới nền nhiều kênh nhất. **Diễn giải:** lo ngại "max cho phép bù trừ" bị phóng đại, vì φ đã đọc danh tính và điều kiện *của cùng một người*
  trong một vector cặp. Max lấy trên φ(id_rj, cond_j), không trên hai đại lượng riêng rẽ, nên binding đã nằm trong đầu vào của φ.
  Attention theo danh tính với một β chung bỏ mất thống kê mean/max mà ρ dùng để nhận ra ảnh có người lẫn danh tính (va chạm 38–48% ở ảnh sai, E023).
  Giữ pool tập hợp. Ràng buộc "cùng người" được biểu diễn *trong* φ, không bằng một attention cứng.

  ### E026 · Bộ đọc điều kiện học được trên nền mới

  Khoản mất lớn nhất của *mọi* case là ảnh đúng người sai điều kiện (E023). E017: hiệu chỉnh song tuyến tính hạng 16, khởi tạo 0, lên cosine đóng băng
  view Subject ↔ crop cho Same-ID AP +2,5 dưới loss cặp nhưng sụp dưới listwise ở bước học 3e−3; batch 8 (bước học riêng) chưa hoàn tất.
  **Giả thuyết:** với bước học nhỏ cho bộ đọc, nó ổn định dưới listwise và giảm khoản mất C. **Dự đoán:** Same-ID AP và AP Top-500 tăng (CI không chứa 0) so với `L-idn-qe-rv`.
  **Bác bỏ nếu** CI AP Top-500 chứa 0 ở cả hai bước học (1e−4, 3e−5), hoặc lại sụp (khi đó nguyên nhân không phải bước học). [spec](specs/r3.json)


  ### Rà soát tổng thể #2 (09-12-2026, sau chỉ đạo mới của người dùng)

  **Tiêu chí mới.** Chọn arm theo Full mAP, phụ là Macro mAP; metric danh tính chỉ là ràng buộc mềm. Tham chiếu trên canonical VAL: Full ≈ 67–68, Macro ≈ 62–63,
  cả bốn case cao hơn baseline mạnh. Đạt ngưỡng chưa đủ để kết thúc: phương pháp phải kể được một câu chuyện grounding → matching → reasoning,
  có binding danh tính–điều kiện thật, và mỗi module có động cơ từ định nghĩa bài toán, được kiểm bằng ablation/đối chứng.

  **Đánh giá thẳng ứng viên tốt nhất (LX-rank16).** Đó là Deep Set trên 16 kênh. Có nguyên lý: `id` (danh tính) và `body/head` với bộ đọc học được (điều kiện).
  Là kỹ thuật chế tác: `q1–q4/c1–c4` (mở rộng truy vấn kiểu truy hồi), `nb/nh` (thước đo ngoại hình thứ hai), `idb/idh/hv` (tách danh tính thành phần).
  `rv` (đối thủ) là một heuristic che giấu một nguyên lý thật. Binding chỉ ngầm (φ thấy danh tính và điều kiện của cùng người, rồi mean/max).
  Các lợi ích gần đây chỉ khoảng +0,8 mỗi bước, tức là tối ưu cục bộ. Không viết được thành mục Method thuyết phục.

  **Đặt lại giả thuyết.** Nguyên lý ẩn sau `rv`: một người trong ảnh đích là *nhiều nhất một* người của ảnh tham chiếu.
  Dạng tự nhiên của ràng buộc này là **phép gán mềm một-một** giữa *mọi* người ảnh tham chiếu và người ảnh đích, có một ô "vắng mặt" ở hai phía
  (Sinkhorn log-domain, kiểu SuperGlue). Câu chuyện thống nhất:
  1. *Grounding*: Subject là một **tập** người tham chiếu (membership; Subject số nhiều là trường hợp tổng quát, không cần nhánh riêng).
  2. *Matching*: `P(r↔j)` từ danh tính, với cạnh tranh từ người không được nhắc và khối lượng "vắng mặt".
  3. *Reasoning*: điều kiện đọc trên người được `P` gán; quan hệ trên cặp được gán.

  ### E028 · Phép gán mềm một-một thay cho các kênh chế tác

  **Giả thuyết.** Xác suất gán `P(r↔j)` (Sinkhorn trên danh tính, cạnh tranh với mọi người của ảnh tham chiếu, ô vắng mặt) mang thông tin binding mà
  độ tương đồng danh tính độc lập không có. Với nó, một bộ chấm chỉ gồm danh tính, gán và điều kiện có thể thay Deep Set 16 kênh.
  Tham số mới: β, θ (θ khởi tạo bằng phân vị 95% của độ tương đồng, không nhãn). Các arm dùng listwise, bộ đọc hạng 16 với readout_lr 3e−5, 1000 bước.
  - `C-core`: kênh id, body, head (chỉ thành phần có nguyên lý).
  - `C-as`: thêm `as = P(r↔j)` và `ad` (khối lượng vắng mặt của r).
  - `C-as0` (đối chứng): như `C-as` nhưng chỉ chuẩn hoá theo hàng, tức mỗi người tham chiếu tự chọn, không cạnh tranh một-một.
  - `C-pool`: dạng có cấu trúc. Pool là kỳ vọng `Σ_j P(r↔j)·φ(e_rj)` cùng khối lượng vắng mặt, thay cho mean/max.

  **Tiêu chí (ghi trước).**
  (i) `C-as` > `C-core` về Full, CI không chứa 0. Nếu không, phép gán không thêm thông tin: bác bỏ.
  (ii) Cạnh tranh có ích: `C-as` > `C-as0` (Full hoặc tổng GROUP/DUAL/REL), CI không chứa 0.
  (iii) Thay thế được: `C-as` (hoặc `C-pool`) có Full ≥ LX-rank16-lr3e-5 − 0,5 với 5 thay vì 16 kênh. Nếu đạt thì nó thành nền mới
  cho bước quan hệ cặp và Subject nhiều người, và Deep Set 16 kênh chỉ còn là đối chứng.
  (iv) `C-pool` ≥ `C-as` − 0,3 thì ưu tiên `C-pool` vì có cấu trúc rõ (binding tường minh).
  [spec](specs/r5.json)

  **Kết quả** (TRAIN-pg3 cross-fit, [e028/r5.out.json](outputs/gpu1/e017x/r5.out.json)):

  | arm | kênh | Full | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
  |---|---|---|---|---|---|---|---|---|
  | LX-rank16-lr3e-5 (tham chiếu) | 16 | 71,90 | 70,68 | 72,65 | 72,96 | 72,88 | 64,23 | 84,52 |
  | **C-core** | 3 | 71,23 | 69,92 | 72,03 | 72,69 | 71,70 | 63,24 | 83,63 |
  | C-as | 5 | 71,19 | 69,96 | 71,96 | 72,75 | 72,05 | 63,06 | 83,80 |
  | C-as0 (không cạnh tranh) | 5 | 71,12 | 69,88 | 71,90 | 72,23 | 72,40 | 63,00 | — |
  | C-pool (kỳ vọng theo phép gán) | 3 | 70,33 | 68,74 | 71,27 | 73,27 | 69,07 | 61,34 | 83,65 |

  Δ Full: C-core so với LX −0,67 [−1,22, −0,21]; C-as so với C-core −0,04 [−0,40, +0,34]; C-as0 so với C-as −0,07; C-pool so với C-core −0,90 [−1,36, −0,47]
  (DUAL −2,63, REL −1,90).

  **Kết luận.**
  (i) Không đạt: phép gán một-một không thêm thông tin khi làm kênh đầu vào. (ii) Không đạt: cạnh tranh không có tác dụng đo được.
  (iii) Đạt theo cách khác dự kiến: **C-core với 3 kênh có nguyên lý chỉ kém Deep Set 16 kênh 0,67 Full.** 13 kênh chế tác chỉ đóng góp khoảng 0,7,
  còn +7,5 Full so với S_D đến từ việc đọc danh tính và điều kiện của *cùng một người* bằng một φ chung, cộng với bộ đọc học được và listwise.
  (iv) Bác bỏ: C-pool thua.

  **Phát hiện có tính nguyên lý (nhất quán qua E025 và E028).** Mọi dạng *binding theo đường ống* (identity quyết định người trước, đọc điều kiện sau:
  attention theo danh tính ở E025, kỳ vọng theo Sinkhorn ở C-pool) đều thua *binding kết hợp*, tức `max_j φ(id_rj, cond_k(j))`, ở DUAL và REL.
  Diễn giải: `max_j φ(id, cond)` là một nới lỏng của mệnh đề logic **∃j [Same(r, j) ∧ Cond_k(j)]**, còn trung bình trên người tham chiếu nới lỏng ∀r.
  Người được gán được *suy ra cùng lúc* từ danh tính và điều kiện. Khi danh tính mơ hồ (cùng một người ở hai góc chụp), bằng chứng điều kiện giúp chọn đúng người.
  Binding theo đường ống làm sai số danh tính không thể phục hồi.
  Đây là câu chuyện phương pháp cho bài báo: *binding là suy luận kết hợp trên một vị từ chung danh tính–điều kiện, không phải tiền xử lý bằng danh tính*.
  Cần chứng minh nó không phải "bù trừ":
  (a) đối chứng *không binding*, tức hai φ riêng cho danh tính và điều kiện, pool độc lập, cùng dung lượng (E029);
  (b) phép trao đổi điều kiện giữa các người thật trên VAL (có sẵn trong `val_read`).

  **Quyết định.** C-core là nền tinh gọn. LX-rank16 giữ làm đối chứng "nhiều đặc trưng". Đọc canonical VAL một lần cho cả hai (v3a, v3b, 3 seed fit).


  ### E029 · Cơ chế nào tạo ra lợi ích của C-core? (ablation có đối chứng, GPU thứ hai)

  **Câu hỏi.** Lợi ích của C-core đến từ binding kết hợp hay chỉ từ các độ tương đồng độc lập? Tất cả so với `C-core`, cùng bank, cùng cross-fit.
  - `C-unbind`: hai φ riêng, một cho danh tính và một cho điều kiện, pool độc lập (mean/max), cùng tổng độ rộng 8. Không có vị từ chung.
  - `C-mean`: chỉ pool mean, bỏ nới lỏng ∃ (max).
  - `C-r0`: không có bộ đọc học được (cosine đóng băng).
  - `C-pair`: loss cặp thay cho listwise.

  **Dự đoán và tiêu chí (ghi trước).** Binding là cơ chế thật nếu `C-unbind` thua `C-core` ở Full với CI không chứa 0, và thua nhiều nhất ở DUAL/GROUP/REL,
  nơi có nhiều người và điều kiện có thể nằm sai người. Nếu `C-unbind` ngang `C-core` thì luận điểm binding của bài báo **bị bác bỏ**:
  lợi ích khi đó đến từ điều kiện tốt hơn, không phải từ việc ràng buộc vào đúng người.
  `C-mean` thua thì nới lỏng ∃ là cần. `C-r0` và `C-pair` đo đóng góp của bộ đọc và của loss.
  [spec](specs/r6.json)

  **Kết quả** (GPU2, `e029/r6.out.json`), Δ so với `C-core` (Full 71,23):

  | arm | Full | Macro | Δ Full | Δ IND | Δ GROUP | Δ DUAL | Δ REL |
  |---|---|---|---|---|---|---|---|
  | C-unbind | 70,86 | 69,41 | −0,37 [−0,83, +0,09] | −0,29 | −0,04 | −1,08 [−2,67, +0,50] | −0,63 |
  | C-mean | 70,60 | 68,50 | −0,63 [−1,01, −0,27] | −0,23 | +0,42 | **−4,07 [−5,91, −2,21]** | −1,81 [−3,02, −0,73] |
  | C-r0 | 69,61 | 67,73 | **−1,61 [−2,23, −1,07]** | −1,32 | −2,34 | −3,53 | −1,57 |
  | C-pair | 70,72 | 68,75 | −0,51 [−0,99, −0,01] | −0,14 | −2,19 [−4,14, −0,16] | −1,20 | −1,15 |

  **Kết luận (theo tiêu chí ghi trước).**
  - **Luận điểm binding: CHƯA XÁC NHẬN trên TRAIN.** `C-unbind` thua 0,37 nhưng CI chứa 0. Hướng đúng như dự đoán (DUAL thua nhiều nhất), nhưng không đủ mạnh.
    Một phần lớn lợi ích của C-core không cần vị từ chung danh tính–điều kiện. Phép trao đổi điều kiện trên VAL (−2,53) chỉ cho thấy C-core *dùng* binding,
    không cho thấy binding là *cần*: một mô hình không binding miễn nhiễm với phép trao đổi theo cấu tạo, vì pool độc lập bất biến với hoán vị.
    Quyết định: đọc VAL cho `C-unbind` (spec [e017/v4a.json](specs/v4a.json)) để đo trực tiếp khác biệt binding trên VAL.
  - **Thành phần cần thiết, có CI không chứa 0:** bộ đọc điều kiện học được (−1,61, cả bốn case); nới lỏng ∃ bằng max (DUAL −4,07); loss listwise (−0,51, GROUP −2,19).

  **Đọc canonical VAL của `C-unbind`** (spec [e017/v4a.json](specs/v4a.json), `val/v4a.out.json`, 3 seed fit 69,97 / 69,65 / 70,13):
  Full 69,92 · Macro 63,97 · IND 73,19 · GROUP 62,96 · DUAL 61,17 · REL 58,55. Phép trao đổi điều kiện cho Δ đúng bằng 0, xác nhận đối chứng thật sự không có binding.

  Ghép cặp trên VAL (C-core − C-unbind, bootstrap theo album):

  | | Full | IND | GROUP | **DUAL** | REL | Macro | Same-ID | ID-R@1 |
  |---|---|---|---|---|---|---|---|---|
  | Δ | +0,33 [−0,04, +0,74] | +0,10 | −0,21 | **+2,30 [+0,95, +3,54]** | +1,01 [−0,90, +2,86] | +0,80 | +0,20 | +0,22 |

  **Kết luận về binding (TRAIN + VAL).** Hiệu ứng **khu trú đúng nơi lý thuyết dự đoán**: DUAL, nơi hai người được nhắc mang điều kiện khác nhau,
  nên điều kiện của Subject này có thể bị thỏa bởi người của Subject kia. Ở đó binding có ý nghĩa trên VAL (+2,30, CI không chứa 0) và cùng hướng trên TRAIN (+1,08).
  Với IND/GROUP chỉ có một Subject nên không có gì để gán nhầm, và hiệu ứng ≈ 0. Trên Full hiệu ứng nhỏ (+0,33, sát ngưỡng) vì DUAL là thiểu số.
  Phát biểu trung thực cho bài báo: *binding không phải nguồn lợi ích chính trên toàn benchmark. Nó là điều kiện cần cho đúng loại truy vấn
  mà định nghĩa RCR nhấn mạnh (nhiều người, điều kiện riêng), và đối chứng không binding cho thấy điều đó.*
  Nguồn lợi ích lớn trên toàn benchmark: bộ đọc điều kiện học được, nới lỏng ∃ (max), loss listwise.


  ### Đọc canonical VAL #1 của chiến dịch: C-core (khóa sau E028)

  Một lần đọc, khóa trước: spec [e017/v3a.json](specs/v3a.json), kết quả [val/v3a.out.json](outputs/gpu1/e017x/v3a.out.json). Fit trên toàn bộ TRAIN, 3 seed fit (0, 7, 21), D seeds 0 và 21.
  Kiểm tra rò rỉ: grounding VAL của bank bản 3 dựng từ đầu vào công khai (selector chỉ đọc câu truy vấn); nhãn chỉ dùng trong `labelled()` để chấm.

  | | Full | Macro | IND | GROUP | DUAL | REL | Same-ID | ID-R@1 |
  |---|---|---|---|---|---|---|---|---|
  | C-core | **70,25** | **64,77** | 73,28 | 62,75 | 63,46 | 59,57 | 79,41 | 85,32 |
  | Δ so với D+A4+Single (khóa) | +9,36 [8,27, 10,93] | +8,33 | +9,96 | +8,52 | +11,93 [3,68, 16,48] | +2,92 [−1,32, 8,80] | +5,63 | +7,11 |
  | Δ so với E010 | +4,98 | +4,96 | +5,03 | +2,59 | +7,20 | +4,99 | +3,90 | +2,86 |
  | Δ so với D+A4 (REL mạnh nhất) | | | | | | +2,92 | | |

  Theo seed fit: 70,29 / 70,22 / 70,24, rất ổn định.
  **Đối chứng binding** (điều kiện trao đổi giữa các người thật, cùng mô hình): bound − exchanged, Full **+2,53 [1,91, 3,32]**;
  IND +2,42, GROUP +1,57, **DUAL +5,00 [2,88, 6,44]**, REL +2,19 [0,47, 6,28]. Same-ID +1,74, ID-R@1 +1,35.
  Mô hình dùng điều kiện *của đúng người*. Chuyển điều kiện sang người khác thì mất điểm, nhiều nhất ở DUAL, nơi có hai Subject để lẫn.

  **Đánh giá.** Vượt mục tiêu tham chiếu (Full 67–68, Macro 62–63) và mục tiêu tham vọng cũ (70/65 về Full). Cả bốn case đều cao hơn mọi baseline,
  kể cả REL so với D+A4 (59,57 so với 56,65). Đây là phương pháp tinh gọn: 3 kênh, một φ, nới lỏng ∃/∀, bộ đọc hạng 16.
  Δ VAL so với S_D (+9,1) lớn hơn Δ trong TRAIN cross-fit (+7,5), có thể vì fit trên toàn bộ TRAIN thay vì 4/5.
  **Chưa đủ để kết thúc.** Còn thiếu: E029 (đối chứng không binding ở TRAIN), quan hệ cặp cho REL (vẫn yếu nhất), và Subject nhiều người.
  Kiểm tra trùng lặp VAL: đây là lần đọc VAL đầu tiên của chiến dịch Claude từ E017.
  Lần đọc VAL đối chứng LX-rank16 (v3b) bị hết bộ nhớ GPU hai lần (lần đầu khi dựng cosine trung tâm cho cả TRAIN và VAL; lần hai, sau khi sửa `Bank.use`
  để chỉ giữ run đang dùng trên GPU, thì trong backward). Đây là lỗi hạ tầng, không phải kết quả, và không có số VAL nào của LX được tạo ra.
  Tạm bỏ: quyết định giữa hai arm đã ghi trước dựa trên TRAIN (C-core −0,67). Bảng ablation VAL cuối cùng sẽ dùng một đường chạy tiết kiệm bộ nhớ.


  ### E030 · Binding kết hợp nâng lên cặp Subject (factor quan hệ không theo đường ống)

  **Động cơ.** E024/E027 gán người cho Subject bằng danh tính *trước* (softmax theo danh tính, top-3) rồi mới đọc quan hệ.
  Đó đúng là kiểu binding theo đường ống mà E025 và C-pool cho thấy là thua. Nguyên lý thắng của C-core là binding kết hợp:
  `max_j φ(id, cond)` ≈ ∃j [Same ∧ Cond]. Nâng nó lên cặp:
  `ψ(j, j') = φ₂(x₁(j), x₂(j'), g(j, j'))`, pool mean và max trên mọi cặp có thứ tự j ≠ j',
  ≈ **∃(j, j') [Same₁(j) ∧ Same₂(j') ∧ Rel(j, j')]**. Trong đó `x_k(j)` là bằng chứng (danh tính, điều kiện) của người j trung bình trên người tham chiếu của Subject k,
  và `g` là hình học cặp có thứ tự. Đây là tổng trên các cặp Subject, nên rỗng (bằng 0) khi query có một Subject: không có nhánh theo loại query.
  **Dự đoán (ghi trước).** `C-duo` so với `C-core`: REL ≥ +1,0 với CI không chứa 0, DUAL không thấp hơn (cận dưới CI > −1), Full không thấp hơn.
  **Đối chứng.** `C-duo-swap` (tráo Subject khi chấm) phải mất phần lớn lợi ích REL, nếu không thì factor không đọc vai.
  `C-duo-nogeo` (bỏ hình học) cho biết lợi ích đến từ quan hệ không gian hay chỉ từ việc ràng buộc cặp danh tính (hai Subject là hai người *khác nhau*).
  **Bác bỏ nếu** REL không tăng (CI chứa 0). Khi đó quan hệ cần bằng chứng thị giác của vùng cặp người (union crop), không có trong bank.
  [spec](specs/r7.json)

  **Kết quả** ([e030/r7.out.json](outputs/gpu1/e017x/r7.out.json)), Δ so với C-core (TRAIN cross-fit):

  | arm | Full | DUAL | REL |
  |---|---|---|---|
  | C-duo | −0,23 [−0,66, +0,19] | −0,50 | **−3,27 [−5,14, −1,41]** |
  | C-duo-swap | −0,37 | −2,19 | −3,38 (so với C-duo: REL −0,11 [−1,86, +1,76]) |
  | C-duo-nogeo | −0,07 | +0,80 | −1,89 [−3,66, +0,18] |

  **BÁC BỎ.** Vị từ cặp làm REL giảm, không tăng. Tráo vai không đổi REL, nên nó không đọc vai. Bỏ hình học thì đỡ hại hơn: hình học hộp của cặp là nhiễu cho REL,
  nhất quán với E024/E027. Kết luận chung của bốn thí nghiệm (E024, E027, E028, E030): **bằng chứng mức người và hình học hộp không chứa thông tin quan hệ**
  mà RELATIONAL cần, bất kể binding theo đường ống hay kết hợp. Đây là giới hạn biểu diễn, không phải giới hạn của cách gộp.


  ### E031 · Chẩn đoán: vùng ảnh bao cặp người đã gán có mang bằng chứng quan hệ không? (chỉ đo, không fit)

  **Động cơ.** Ba cách đọc quan hệ từ bằng chứng mức người và hình học hộp đều thất bại: hình học hộp + câu (E024/E027), Sinkhorn (E028), vị từ cặp (E030).
  E023 cho thấy bằng chứng REL mạnh nhất là câu ↔ toàn ảnh (AUC 0,887), vốn không gắn với người. Giả thuyết về giới hạn biểu diễn:
  quan hệ nằm ở *vùng ảnh giữa và quanh hai người*, thứ mà crop từng người không chứa.
  **Đo.** Với query hai Subject và ứng viên F/C trong Top-500 có ảnh trong bản 768 px (khoảng 26% TRAIN, 34% VAL):
  gán cặp theo danh tính dự đoán, cắt hộp bao hai người, mã hoá đúng như crop người (SigLIP 2, letterbox, pooled).
  Lấy AUC F so với C của: union·câu, toàn ảnh·câu (cùng bộ mã hoá), caption z (đang dùng), và tổng hai cái đầu.
  **Quyết định (ghi trước).** Union crop đáng đầu tư (tải ~16k ảnh còn thiếu, mã hoá ~260k cặp) nếu ở REL nó vượt toàn ảnh cùng bộ mã hoá,
  hoặc tổng union + toàn ảnh vượt toàn ảnh ≥ 0,02 AUC. Nếu không thì đóng hướng quan hệ dựa trên vùng; REL được giải bằng bằng chứng toàn ảnh, và ghi giới hạn đó vào bài.
  Mã: e031_union.py (`../../scripts/experiments/sigir/remote/e031_union.py`).

  **Kết quả TRAIN** (AUC trung bình theo query, F so với C, chỉ ảnh có trong bản 768 px; VAL đang chạy):

  | case | query | F | C | union·câu | toàn ảnh·câu | caption z | union + toàn ảnh |
  |---|---|---|---|---|---|---|---|
  | DUAL | 359 | 848 | 4.509 | **0,897** | 0,866 | 0,865 | 0,895 |
  | RELATIONAL | 396 | 812 | 5.509 | 0,873 | 0,881 | 0,881 | 0,893 (+0,012) |

  Ở REL, union crop *không* vượt toàn ảnh (−0,008), và tổng chỉ thêm +0,012, dưới ngưỡng 0,02 đã ghi trước. Ở DUAL, union vượt toàn ảnh +0,031:
  vùng của cặp người gom được điều kiện của cả hai người. Chờ VAL trước khi quyết định.

  **Kết quả VAL:** DUAL (115 query): union 0,916, toàn ảnh 0,896, caption 0,899, tổng 0,925. REL (124 query): union **0,852**, toàn ảnh **0,867**, caption 0,861, tổng 0,880 (+0,013).
  **Quyết định theo tiêu chí ghi trước: ĐÓNG hướng quan hệ dựa trên vùng cho REL.** Ở cả TRAIN và VAL, union crop không vượt toàn ảnh.
  Bằng chứng quan hệ (trong không gian SigLIP 2) nằm ở *toàn cảnh* nhiều hơn ở hộp bao hai người, có lẽ vì quan hệ cần ngữ cảnh.
  Tín hiệu union ở DUAL (+0,02–0,03) được ghi lại, nhưng chưa đầu tư vì DUAL đã mạnh và chi phí tải ảnh lớn.

  ### E032 · Cùng một bộ đọc học được cho factor toàn cảnh (sửa một bước học sai trong batch 5)

  **Động cơ (từ bằng chứng).** (1) E023: ở REL, reranker tách F/C *kém hơn* caption đứng riêng (0,868 so với 0,887), còn ở DUAL thì tốt hơn (0,890 so với 0,856).
  Bằng chứng toàn cảnh bị dùng chưa đủ cho quan hệ. (2) E031: toàn ảnh mạnh hơn vùng cặp người cho REL.
  (3) Bộ đọc học được ở mức ảnh (`L-scene-rank16`, batch 5) sụp −11, nhưng chạy ở bước học 3e−3, đúng kiểu sụp của bộ đọc người ở 1e−4 (E026) và của phép đọc câu ở E024.
  Nó chưa bao giờ được thử ở 3e−5, bước học làm bộ đọc người hoạt động.
  **Giả thuyết (thống nhất).** *Một* loại bộ đọc, `c(t, v) = t·v + (Aᵀt)·(Bᵀv)` với B khởi tạo 0, áp cho hai factor: factor người (view Subject ↔ crop người, đã có)
  và factor toàn cảnh (câu ↔ vector toàn ảnh). Không có nhánh theo case: factor toàn cảnh có mặt ở mọi query.
  **Arm (so với C-core):** `C-gs` (thêm câu ↔ toàn ảnh, không học), `C-gs-r16` (bộ đọc hạng 16, readout_lr 3e−5), `C-gs-r16-lr1e-5`, `C-gs-r4`.
  **Tiêu chí (ghi trước).** Có ích nếu Full > C-core với CI không chứa 0 và REL tăng (≥ +1,0). Nếu chỉ `C-gs` có ích thì lợi ích là do đưa thêm thông tin, không do bộ đọc.
  Bác bỏ nếu REL không tăng ở mọi arm. Arm tốt nhất đạt tiêu chí sẽ được đọc VAL một lần.
  [spec a](specs/r8a.json) (GPU2), [spec b](specs/r8b.json) (GPU1)

  **Kết quả** (TRAIN cross-fit, `e032/r8a.out.json`, [e032/r8b.out.json](outputs/gpu1/e017x/r8b.out.json)), Δ so với C-core (71,23):

  | arm | readout_lr | Full | Macro | IND | GROUP | DUAL | REL | Δ Full | Δ REL |
  |---|---|---|---|---|---|---|---|---|---|
  | C-gs (không bộ đọc toàn cảnh) | 3e−5 | 71,51 | 70,19 | 72,31 | 73,42 | 71,71 | 63,33 | +0,28 [−0,06, +0,64] | +0,09 |
  | C-gs-r16 | 3e−5 | 71,34 | 69,74 | 72,29 | 72,94 | 70,42 | 63,30 | +0,12 [−0,51, +0,78] | +0,05 |
  | C-gs-r4 | 3e−5 | 71,94 | 70,18 | 72,97 | 73,96 | 70,15 | 63,62 | +0,72 [+0,11, +1,33] | +0,38 |
  | **C-gs-r16-lr1e-5** | 1e−5 | **72,82** | **71,03** | 73,88 | 73,69 | 71,94 | **64,62** | **+1,60 [+1,10, +2,11]** | +1,38 [−0,63, +3,00] |

  **Đánh giá: CHƯA KẾT LUẬN được, có nhiễu đồng biến.** `readout_lr` điều khiển *cả hai* bộ đọc. Arm tốt nhất vì vậy cũng chạy bộ đọc *người* ở 1e−5 (C-core dùng 3e−5),
  nên một phần +1,60 có thể đến từ bước học của bộ đọc người, không từ factor toàn cảnh. Bốn arm dao động +0,12 đến +1,60, cho thấy nhạy với bước học.
  Arm tốt nhất được chọn trong 4 arm, nên cũng có thiên lệch chọn lọc. Không đọc VAL trước khi gỡ hai nhiễu này (E033).


  ### E033 · Gỡ nhiễu E032: bộ đọc toàn cảnh hay chỉ bước học? Cộng độ ổn định seed

  **Arm** (đều so với C-core và với nhau, TRAIN cross-fit):
  - `C-core-lr1e-5`: C-core với bộ đọc người ở 1e−5, không có factor toàn cảnh. Đối chứng bước học.
  - `C-gs-lr1e-5`: thêm câu ↔ toàn ảnh dạng thô, bộ đọc người ở 1e−5, không có bộ đọc toàn cảnh.
  - `C-gs-r16-lr1e-5-s7`, `-s21`: seed fit 7 và 21 của arm tốt nhất E032.
  **Tiêu chí (ghi trước).** Bộ đọc toàn cảnh là nguyên nhân nếu `C-gs-r16-lr1e-5` > `C-gs-lr1e-5` và > `C-core-lr1e-5` (Full, CI không chứa 0),
  và cả ba seed đều > C-core với CI không chứa 0. Nếu `C-core-lr1e-5` giải thích phần lớn lợi ích thì bước học mới là nguyên nhân: cập nhật C-core, không thêm factor.
  Chỉ khi đạt mới đọc VAL một lần.
  [spec](specs/r9a.json) (GPU2), [spec](specs/r9b.json) (GPU1)

  **Kết quả** (`e033/r9a.out.json`, [e033/r9b.out.json](outputs/gpu1/e017x/r9b.out.json)), TRAIN cross-fit:

  | arm | Full | Macro | DUAL | REL | Δ Full so với C-core | Δ Full so với đối chứng |
  |---|---|---|---|---|---|---|
  | C-core-lr1e-5 (chỉ hạ bước học bộ đọc người) | 71,74 | 70,08 | 71,48 | 63,30 | +0,51 [+0,13, +0,86] | |
  | C-gs-lr1e-5 (toàn cảnh thô, cùng bước học) | 71,95 | 70,37 | 71,71 | 63,12 | +0,72 [+0,36, +1,09] | |
  | C-gs-r16-lr1e-5 (seed 0, E032) | 72,82 | 71,03 | 71,94 | 64,62 | +1,60 [+1,10, +2,11] | +0,88 [+0,37, +1,40] so với C-gs-lr1e-5 |
  | C-gs-r16-lr1e-5-s7 | 72,77 | 70,84 | 71,33 | 64,52 | +1,54 [+0,93, +2,16] | +1,03 [+0,34, +1,74] so với C-core-lr1e-5 |
  | C-gs-r16-lr1e-5-s21 | 72,40 | 70,54 | 70,43 | 64,40 | +1,18 [+0,53, +1,81] | |

  **Kết luận.** Bộ đọc toàn cảnh là nguyên nhân thật của phần lớn lợi ích: +0,88 đến +1,03 so với cả hai đối chứng. Ổn định qua 3 seed (CI đều không chứa 0).
  Hạ bước học bộ đọc người giải thích thêm khoảng +0,5. REL tăng +1,2 đến +1,4 ở cả 3 seed nhưng CI từng seed chứa 0. DUAL hơi giảm (−0,4 đến −1,3).
  **Theo chỉ đạo §4:** factor toàn cảnh không gắn với người, và có dấu hiệu làm loãng binding ở DUAL. Nó chưa vào lõi; sẽ chạy bộ đo binding (E034) để quyết định.
  Ghi nhận bước học 1e−5 cho bộ đọc người (+0,51) là một cập nhật nhỏ có thể áp cho C-core.


  ## 4. Chỉ đạo mới (09-12-2026): tập trung Identity-bound Reasoning

  > "Tập trung cải thiện Identity-bound Reasoning, bảo đảm mô hình đánh giá đúng hành động trên đúng người và đúng quan hệ giữa đúng các Subject,
  > thay vì chỉ tối ưu điểm truy hồi tổng thể."

  **Hệ quả.**
  (1) Thước đo chính của giai đoạn này là bộ đo binding (E034). Full/Macro thành ràng buộc phụ: không được giảm đáng kể.
  (2) Bộ đọc toàn cảnh (E032/E033) làm tăng điểm tổng nhưng *không gắn với người nào*: đúng kiểu tối ưu tổng thể mà chỉ đạo bảo tránh.
  E033 chạy xong để có bằng chứng, nhưng factor toàn cảnh **không** vào lõi phương pháp, trừ khi bộ đo cho thấy nó không làm yếu binding.

  ### E034 · Bộ đo Identity-bound Reasoning (chỉ đo, nhãn chỉ dùng để chấm)

  Ba phép đo trên điểm held-out (TRAIN cross-fit, sau này cả VAL), mỗi query:
  - `probe_fc` · **đúng người, sai hành động**: AUC của F so với C (cùng tập danh tính, không Full) trong Top-500.
  - `probe_bind` · **đúng hành động trên đúng người**: tỉ lệ F (ảnh ≥ 2 người) mà điểm *giảm* khi bằng chứng điều kiện bị chuyển sang người thật khác trong ảnh.
  - `probe_role` · **đúng Subject**: với query hai Subject, tỉ lệ F mà điểm *giảm* khi mỗi người tham chiếu đọc view của Subject kia (tráo vai).

  Mô hình không binding miễn nhiễm với phép chuyển người (`probe_bind` = 50) và, khi số người tham chiếu mỗi Subject bằng nhau, cũng mù vai (`probe_role` ≈ 50).
  **Kiểm định của chính bộ đo (ghi trước):** `P-C-unbind` cho `probe_role` ≈ 50 và `probe_bind` = 50; C-core cho cả hai > 50. Nếu không thì bộ đo sai.
  `P-C-core` chạy trên cả hai GPU để kiểm tra tái lập giữa hai máy.

  ### E035 · Phản thực tế binding làm âm bản trong loss (counterfactual binding negatives)

  **Giả thuyết.** Mô hình hiện chỉ học từ ảnh thật, nên không được dạy rằng *cùng bằng chứng nhưng gán sai* thì không khớp.
  Thêm vào danh sách listwise, cho mỗi F: (a) chính ảnh đó với vai hai Subject bị tráo, (b) chính ảnh đó với điều kiện chuyển sang người khác.
  Hai bản này là âm bản, trọng số w trong mẫu softmax. Không cần nhãn mới, không thêm tham số, không có nhánh theo case:
  (a) chỉ tồn tại khi có hai Subject, (b) chỉ khi ảnh có ≥ 2 người.
  **Rủi ro đã biết:** nếu hai Subject mang cùng điều kiện ("cả hai đang cười") thì bản tráo vai vẫn là ảnh khớp, tức âm bản giả. w < 1 làm nhẹ rủi ro này.
  **Arm:** `CF-role` (w=1), `CF-role-0.3`, `CF-people` (w=1), `CF-both`.
  **Tiêu chí (ghi trước), so với `P-C-core`:** `probe_role` DUAL/REL và/hoặc `probe_bind` tăng với CI không chứa 0, *và* Full không giảm quá 0,3.
  Arm đạt tiêu chí sẽ được đọc VAL một lần, kèm bộ đo binding trên VAL.
  [spec GPU1](specs/r10b.json), [spec GPU2](specs/r10a.json)

  **Kết quả trước khi dừng** ([e034/r10b.out.json](outputs/gpu1/e017x/r10b.out.json), `e034/r10a.out.json`; TRAIN cross-fit, % ảnh đúng mà điểm giảm khi gán sai):

  | arm | Full | `probe_fc` DUAL / REL | `probe_bind` IND / GROUP / DUAL / REL | `probe_role` DUAL / REL |
  |---|---|---|---|---|
  | P-C-core (GPU1) | 71,34 | 88,7 / 84,4 | 66,9 / 52,9 / 79,7 / 63,2 | **79,4 / 52,8** |
  | P-C-core (GPU2, tái lập) | 71,24 | 88,9 / 84,2 | 66,2 / 54,0 / 79,2 / 62,7 | 79,7 / 52,1 |
  | P-C-unbind | 70,82 | 87,9 / 85,6 | 50,2 / 49,8 / 49,9 / 49,9 | 49,9 / 49,9 |
  | CF-role (w=1) | 71,22 | 88,8 / 84,5 | 66,9 / 53,0 / 79,3 / 62,6 | 79,3 / 51,7 |
  | CF-role-0.3 | 71,15 | 89,1 / 84,9 | 66,6 / 53,4 / 79,2 / 62,6 | 80,2 / 51,4 |
  | CF-people (w=1) | 70,72 | 88,8 / 84,3 | **74,3 / 60,4** / 77,4 / 66,4 | **71,6** / 50,2 |

  **Phát hiện.**
  1. **Bộ đo hợp lệ.** Đối chứng không binding cho đúng 50% ở `probe_bind` và `probe_role`, như lý thuyết dự đoán. P-C-core tái lập giữa hai máy (71,34 / 71,24).
  2. **C-core đọc đúng vai ở DUAL (79%), nhưng ở RELATIONAL thì gần như ngẫu nhiên (52–53%).** Mô hình không phân biệt "S1 ôm S2" với "S2 ôm S1".
    Đây là bằng chứng định lượng trực tiếp cho điểm yếu "Relation reasoning" mà người dùng chỉ ra.
  3. Âm bản tráo view (CF-role, w=1 và 0,3) không thay đổi gì (mọi Δ có CI chứa 0).
  4. Âm bản chuyển người (CF-people) tăng `probe_bind` (toàn bộ 72,1 so với 66,1; IND +7, GROUP +6), nhưng làm giảm `probe_role` DUAL −8,1 [−12,0, −4,4] và Full −0,51.

  **Dừng theo yêu cầu người dùng lúc 07:58 UTC.** Đang chạy và bị dừng giữa chừng (không có kết quả): `CF-both` (GPU1), `T-C-core` của E036 (GPU2).
  Chưa chạy: phần còn lại của E036 (`CFT`, `CFT-role`, `T-C-unbind`, `CFT-0.3`), toàn bộ E037 (BAE). Mã, spec, view phản thực tế và nhãn TRAIN đã sẵn trên cả hai GPU.


  ### E036 · Phản thực tế văn bản từ context pairs của người dùng (đánh giá và huấn luyện)

  Người dùng cung cấp `dataset/data/final/context_pairs.jsonl`: với mỗi mẫu DUAL/RELATIONAL, mệnh đề điều kiện được viết lại với **vai hai Subject đổi chỗ**
  (ví dụ "Subject 1 ở bên phải, Subject 2 ở bên trái" → ngược lại; "Subject 1 ôm Subject 2" → "Subject 2 ôm Subject 1"), trạng thái `verified`.
  Tập: train 859, val 311, **test 659: không bao giờ dùng**. Sau khi đối chiếu với văn bản đã lập kế hoạch: train 842 (DUAL 390, REL 452), val 300 (DUAL 146, REL 154).
  Văn bản phản thực tế được biến đổi đúng như văn bản gốc ("Subject k" → "a person" kèm span, chữ thường). Kiểm tra: phép biến đổi tái tạo đúng 1.142/1.143 văn bản gốc.
  View Subject được mã hoá bằng cùng SGTS (CPU), kèm bản gốc để kiểm tra trùng khớp với `views.pt`.
  - **Đánh giá** `probe_text`: ảnh đích phải có điểm cao hơn dưới câu thật so với dưới câu đổi vai. Đây là phép đo *trực tiếp* "đúng quan hệ giữa đúng các Subject",
    chính xác hơn phép tráo view (`probe_role`).
  - **Huấn luyện** `cf_text` (chỉ TRAIN): ảnh Full Positive chấm dưới câu đổi vai được đưa vào danh sách listwise làm âm bản.

  **Mã hoá xong** (CPU GPU1): 2.284 câu (1.142 phản thực tế + 1.142 gốc để kiểm tra). Kiểm tra trùng khớp với `views.pt`: cosine trung bình 0,9999, thấp nhất 0,978 (sai số CPU/GPU).
  **Quan sát:** view Subject của câu đổi vai khác bản gốc rõ rệt (cosine 0,73 Subject 1, 0,77 Subject 2), còn vector cả câu gần như không đổi (0,977).
  Tức là **view Subject mã hoá "ai làm gì", còn vector câu gần như mù vai.** Đây là lý do cơ chế đọc theo người có tiềm năng cho binding, còn factor toàn cảnh thì không.
  **Arm** (sau E035; GPU1 [r11b](specs/r11b.json), GPU2 [r11a](specs/r11a.json)): `T-C-core` (đường cơ sở có `probe_text`), `T-C-unbind`, `CFT` (w=1), `CFT-0.3`, `CFT-role` (cf_text 1 + cf_role 0,3).
  **Tiêu chí (ghi trước):** `CFT` so với `T-C-core`: `probe_text` tăng (CI không chứa 0), `probe_role` không giảm, Full không giảm quá 0,3.
  Đánh giá cuối trên VAL: `probe_text` trên 300 cặp VAL.


  ## 5. Bảy thuộc tính chưa được bảo đảm về lý thuyết (người dùng chỉ ra, 09-12-2026) và kiến trúc có bảo đảm

  | Thành phần | Vấn đề | Mức độ | Vì sao C-core chưa bảo đảm |
  |---|---|---|---|
  | Grounding | Chưa thống nhất Subject một và nhiều người | Cao | selector E022 chỉ giải mã mô tả số ít |
  | Matching | Reranker không bảo đảm ghép một-một | Cao | `max_j φ` cho phép hai người tham chiếu cùng chọn một người ảnh |
  | Condition reasoning | Chưa bảo đảm hành động thuộc đúng người | Rất cao | φ học kết hợp, nhưng không có ràng buộc cấu trúc; binding chỉ đo được ở DUAL |
  | Relation reasoning | Chưa đánh giá trực tiếp quan hệ đúng cặp người | Rất cao | không có hạng tử nào đọc quan hệ trên cặp được gán |
  | Aggregation | Cho phép thành viên bù trừ nhau | Cao | ρ là MLP tự do trên thống kê mean/max |
  | Scene reasoning | Ngữ nghĩa toàn ảnh có thể không thuộc Subject | Cao | điểm mức ảnh của D đi thẳng vào ρ |
  | Training objective | Chưa giám sát trực tiếp binding | Rất cao | listwise chỉ thấy ảnh đúng/sai |

  ### Thiết kế: Năng lượng gán có ràng buộc (Bound Assignment Energy, BAE)

  Người tham chiếu r = 1..R, mỗi người thuộc một Subject k(r) (Subject nhiều người = nhiều hàng cùng k). Người ảnh j = 1..P, cộng một ô vắng mặt ∅.
  1. **Factor đơn, bị chặn trên bởi 0** (log-xác suất):
    `a_rj = log σ(f_id(id_rj))` (danh tính), `c_rj = log σ(f_c(cond_{k(r)}(j)))` (điều kiện của Subject k(r) đọc trên người j, bộ đọc học được),
    `u_rj = a_rj + c_rj` (phép hội), `u_r∅ = b ≤ 0` (giá của người vắng mặt).
  2. **Gán một-một kết hợp**: `P = Sinkhorn(u / τ)` với ràng buộc hàng/cột và ô vắng mặt. Phép gán được suy ra từ *cả* danh tính và điều kiện,
    không phải chỉ danh tính như C-pool/E025 (dạng đã thua), nên vẫn giữ nguyên lý binding kết hợp của C-core.
  3. **Điểm binding** `E_bind = Σ_r Σ_j P_rj u_rj + τ·H(P)`: giá trị OT có điều chuẩn entropy, tức một nới lỏng trơn của max trên mọi phép gán một-một.
  4. **Quan hệ trên cặp được gán**: `E_rel = Σ_{k≠l} Σ_{r∈k, r'∈l} Σ_{j≠j'} P_rj · P_r'j' · ρ_kl(j, j')`, với `ρ ≤ 0` đọc bằng chứng của cặp có thứ tự.
    Đây là tổng trên cặp Subject, nên bằng 0 khi chỉ có một Subject.
  5. **Tổng**: `S = S_D + w_b·E_bind + w_r·E_rel`. Không có hạng tử toàn cảnh trong phần học; cảnh chỉ đi qua điểm nền đóng băng S_D.
  6. **Huấn luyện**: listwise, cộng âm bản phản thực tế (câu đổi vai từ context pairs, tráo view, chuyển người: E035/E036),
    cộng **giám sát trực tiếp phép gán** trên TRAIN: cross-entropy của `P_r·` về người ảnh có cùng danh tính được gán nhãn (nhãn TRAIN, chỉ dùng làm giám sát).

  ### Bảo đảm theo cấu tạo, và phép kiểm tra cho từng bảo đảm

  | Vấn đề | Bảo đảm | Kiểm tra thực nghiệm (ghi trước) |
  |---|---|---|
  | Grounding | Subject = tập hàng, số ít là tập một phần tử; cùng công thức | hiệu năng trên query Subject số nhiều (sau khi grounding trả về tập) |
  | Matching | P gần song ngẫu nhiên: mỗi người ảnh tổng khối lượng ≤ 1 | so với bản bỏ ràng buộc cột (`BAE-rows`) |
  | Condition | c_rj chỉ đóng góp qua P_rj của người được gán | `probe_bind`; trao đổi điều kiện trên VAL |
  | Relation | quan hệ chỉ đọc trên cặp (j, j') được gán, có thứ tự | `probe_text` (context pairs), `probe_role` |
  | Aggregation | mọi factor ≤ 0, nên một thành viên thất bại không thể được bù | so với bản factor không chặn (`BAE-free`) |
  | Scene | không có hạng tử toàn cảnh học được | so với C-core (ρ thấy điểm mức ảnh) |
  | Training | giám sát gán + âm bản phản thực tế | ablation từng hạng tử loss |

  **Rủi ro đã biết.** Ràng buộc chặt có thể làm giảm Full so với C-core, vì C-core có thêm tự do. Theo chỉ đạo, chấp nhận Full thấp hơn đôi chút để đổi lấy bảo đảm,
  miễn là bộ đo binding tốt hơn rõ. Chất lượng bằng chứng quan hệ (E030/E031) vẫn là giới hạn thực nghiệm; cấu trúc chỉ bảo đảm quan hệ được đọc *trên đúng cặp*.
  Thứ tự: hoàn tất E034–E036 (bộ đo và hạng tử loss), rồi cài BAE (E037).

  ### E037 · BAE: cài đặt và kiểm tra từng bảo đảm

  **Đã cài** (`bae` trong e017_lab.py (`../../scripts/experiments/sigir/remote/e017_lab.py`)): factor log-sigmoid bị chặn, Sinkhorn kết hợp 10 vòng có ô vắng mặt,
  năng lượng kỳ vọng, `S = S_D + softplus(w)·E`. Tham số: hai cho danh tính, MLP 2→8→1 cho điều kiện, một cho giá vắng mặt, một cho trọng số,
  cộng bộ đọc hạng 16 như C-core. Ít hơn C-core nhiều (C-core có φ và ρ).
  **Nhãn giám sát gán:** e037_labels.py (`../../scripts/experiments/sigir/remote/e037_labels.py`) gán danh tính chú thích cho mọi detection của **ảnh TRAIN**
  (17.000 ảnh, 29.404 detection có nhãn, 1.407 danh tính). Ảnh VAL/TEST mang −1, nên nhãn không thể chạm vào điểm VAL/TEST.
  **Arm** (sau E036): GPU1 [r12b](specs/r12b.json): `BAE`, `BAE-sup` (giám sát gán λ=1), `BAE-rows` (bỏ ràng buộc cột).
  GPU2 [r12a](specs/r12a.json): `BAE-identity` (gán chỉ theo danh tính, binding đường ống), `BAE-free` (factor không chặn), `BAE-tau0.3`.
  **Tiêu chí (ghi trước).**
  (1) BAE so với T-C-core: bộ đo binding (`probe_bind`, `probe_role`, `probe_text`) không thấp hơn và ít nhất một cái cao hơn (CI không chứa 0); Full giảm không quá 1,0.
  (2) Bảo đảm có giá trị: `BAE` > `BAE-rows` và > `BAE-identity` trên bộ đo binding. Nếu không, ràng buộc đó không cần trong thực nghiệm (vẫn có thể giữ vì lý thuyết, ghi rõ).
  (3) `BAE-sup` > `BAE` trên bộ đo, tức giám sát trực tiếp có ích.


  ### Quyết định của người dùng (2026-12-09 08:34 UTC)

  Người dùng đề xuất rồi **bỏ** hướng "Visual Evidence Alignment trên patch token SigLIP 2" (phản biện của Claude: softmax không đo được mức bằng chứng,
  attention overlap không định nghĩa "cùng người", 256 token có thể thiếu độ phân giải, toán tử đối xứng không đọc vai).
  **Quay lại tối ưu E037 (BAE).** Người dùng phân tích mô tả kiến trúc chi tiết trước; chưa chạy job nào (GPU vẫn dừng).


  ## ★ Nguyên tắc tối ưu cốt lõi (người dùng, 2026-12-09 09:25 UTC; áp dụng cho mọi quyết định từ đây)

  > Tìm kiến trúc **đơn giản và thống nhất nhất** có thể giải quyết thuyết phục bản chất bài toán RCR, thay vì kiến trúc đạt điểm cao nhất.
  > Mỗi thành phần phải có động cơ khoa học rõ ràng, khả năng tổng quát hoá và giá trị được kiểm chứng bằng thực nghiệm.
  > Luôn ưu tiên loại bỏ, hợp nhất, đơn giản hoá trước khi thêm module mới. Tránh xử lý riêng theo case, heuristic và feature engineering.
  > Chấp nhận suy giảm nhỏ về hiệu quả truy hồi để đổi lấy tính thống nhất, tinh gọn và giá trị khoa học. **Hiệu quả truy hồi là ràng buộc chất lượng**
  > (ngưỡng §6), không phải mục tiêu tối ưu.

  **Hệ quả cho quyết định:** khi hai phương án cùng nằm trong ngưỡng §6, chọn phương án đơn giản và thống nhất hơn, kể cả khi điểm thấp hơn.
  Một thành phần chỉ được giữ khi việc bỏ nó vi phạm ngưỡng §6 *hoặc* làm mất một khả năng bản chất đã đo được (bộ đo binding).

  ## 6. Chỉ đạo mới (2026-12-09 08:59 UTC): thống nhất và tinh gọn kiến trúc (không chạy đua điểm)

  Ưu tiên: (1) phù hợp bản chất RCR, (2) thống nhất và novelty, (3) tinh gọn, giải thích được, tổng quát, (4) giữ hiệu quả đã đạt.
  Vòng lặp: Diagnose → Hypothesize → **Simplify** → Experiment → Decide. Ưu tiên thí nghiệm *loại bỏ hoặc hợp nhất* trước khi thêm thành phần.
  REL: chấp nhận là giới hạn nếu biểu diễn không đủ; không xây module quan hệ riêng bằng mọi giá.

  ### Ngưỡng suy giảm chấp nhận được (GHI TRƯỚC, không đổi sau khi xem kết quả)

  Baseline khóa: **C-core**. TRAIN cross-fit: `P-C-core` Full 71,34, Macro 70,01. Canonical VAL: Full 70,25, Macro 64,77, IND 73,28, GROUP 62,75, DUAL 63,46, REL 59,57.
  - **Một bước đơn giản hoá** (bỏ hoặc hợp nhất một thành phần) được chấp nhận trên TRAIN cross-fit nếu:
    Δ Full ≥ −0,50; Δ Macro ≥ −0,70; không case nào giảm quá 1,50 (ước lượng điểm);
    bộ đo binding (`probe_bind`, `probe_role` DUAL) không giảm quá 2,0 điểm.
  - **Kiến trúc cuối** so với C-core trên canonical VAL (đọc một lần): Δ Full ≥ −1,0, Δ Macro ≥ −1,0, không case nào giảm quá 2,0.
  - Thành phần mới chỉ được thêm nếu tăng một mục tiêu bản chất (bộ đo binding hoặc Full/Macro) với CI không chứa 0 *và* không vi phạm ngưỡng trên.
  - Song song theo dõi số tham số học được và chi phí suy luận.


  ### Rà soát kiến trúc toàn bộ (theo §6): mỗi thành phần đối chiếu với ba yêu cầu của RCR

  Ba yêu cầu từ định nghĩa bài toán (manuscript §3): **(R1)** xác định tập danh tính được tham chiếu (Subject = tập danh tính, có thể nhiều người);
  **(R2)** tương ứng danh tính giữa ảnh tham chiếu và ảnh đích (mọi danh tính phải có mặt); **(R3)** điều kiện đúng trên đúng Subject, giữ chiều vai.
  Loại: **H** hạ tầng · **K** kỹ thuật chuẩn · **Đ** ứng viên đóng góp khoa học.

  | Thành phần | Loại | Yêu cầu | Ý tưởng | Bằng chứng | Quyết định / thí nghiệm |
  |---|---|---|---|---|---|
  | BPJDet (hộp thân + đầu) | H | đơn vị "người" | phát hiện | điều kiện tiên quyết | giữ |
  | SigLIP 2 đóng băng (crop, text) | H | biểu diễn | backbone | — | giữ; E039 thử biểu diễn người theo ngữ cảnh |
  | Selector số ít (E022) + SubjectGrounding (số nhiều, fallback) | K/Đ | R1 | membership có NULL, gán độc quyền | E022: S_D +5,2 | **hai cơ chế = phân nhánh số ít/số nhiều**: ứng viên hợp nhất (sau E038) |
  | Identity D (hai phép chiếu tuyến tính, contrastive) | K | R2 | metric learning thân + đầu | ID-R@1 ≈ 85 | giữ (kỹ thuật chuẩn, không phải đóng góp) |
  | Truy hồi thô + Top-500 | H | ứng viên | danh tính + caption z-score | trần 96–99% (E023) | giữ, không tính là đóng góp |
  | Điểm D: Hungarian một phần, coverage, z-matched, trọng số tinh | K | R2 | gán một lần | nền của mọi reranker | đóng băng làm S_D; `C-noimg` (E038) kiểm tra ρ có cần đọc lại các thành phần này |
  | A4 (luật vai, trái/phải, H_swap) | luật thủ công | R3 | ngữ cảnh có ràng buộc | thay bằng C-core: VAL +9,4 Full | **đã loại** |
  | SGTS view Subject | Đ | R3 (vai) | gộp token theo vị trí quanh từng mention | view có thông tin vai (cos 0,73 khi đổi vai), câu mù vai (0,977) | `C-sent` (E038): có thật sự cần? |
  | Cosine điều kiện crop ↔ view | K | R3 | đọc điều kiện trên từng người | nền của mọi kết quả | E039: crop → biểu diễn ngữ cảnh |
  | Trừ median ×30 theo query | luật thủ công | — | kế thừa E010 | chưa bao giờ ablation | `C-nocentre` (E038) |
  | Bộ đọc song tuyến hạng 16 (learned readout) | K | R3 | hiệu chỉnh căn chỉnh text–crop | C-r0: −1,61 Full | giữ (adapter chuẩn) |
  | φ kết hợp (id, cond) trên cùng người | **Đ** | R2 ∧ R3 | binding: một vị từ trên một người | VAL DUAL +2,30; probe_bind 66 vs 50; probe_role DUAL 79 vs 50 | giữ: lõi đóng góp |
  | Pool max trên người (∃) + mean | Đ | R3 | ∃j [Same ∧ Cond] | bỏ max: DUAL −4,07 | `C-max` (E038): mean có cần? |
  | Mean trên người tham chiếu (∀) | Đ | R1/R2 | mọi thành viên phải thỏa | — | giữ; BAE kiểm phép hội bị chặn |
  | ρ (MLP, đọc 5 điểm ảnh của D) | K | fusion | hợp nhất điểm | — | `C-noimg`; BAE thay ρ bằng một trọng số |
  | BAE (gán một-một kết hợp, factor bị chặn) | Đ? | R2 ∧ R3 | bảo đảm theo cấu tạo | chưa có | `BAE`, `BAE-sup`, `BAE-rows` (E038) |
  | Loss listwise | K | — | so mọi âm bản cùng lúc | C-pair −0,51 | giữ |
  | Bộ đọc toàn cảnh | — | không gắn danh tính | | +1,0 Full nhưng không gắn người | **loại theo nguyên lý** |
  | Module quan hệ (E024/E027/E030/E031) | — | R3 (REL) | | đều thất bại; probe_role REL 52% | **loại**; REL là giới hạn, trừ khi E039 cho bằng chứng |

  **Ứng viên đóng góp khoa học** (mỗi cái cần bằng chứng riêng):
  (Đ1) binding kết hợp danh tính–điều kiện trên một người, dạng ∃/∀ (đã có bằng chứng);
  (Đ2) đọc điều kiện theo vai bằng view Subject (chờ `C-sent`);
  (Đ3) bộ đo binding phản thực tế: chuyển người, tráo vai, câu đổi vai của người dùng, như một phương pháp đánh giá cho RCR (đã có, hợp lệ);
  (Đ4) gán có bảo đảm (BAE) nếu E038 ủng hộ; (Đ5) biểu diễn người theo ngữ cảnh nếu E039 ủng hộ.

  ### E038 · Đơn giản hoá có đối chứng (TRAIN cross-fit, so với `P-C-core`, ngưỡng §6)

  GPU1 [r13b](specs/r13b.json): `C-sent`, `C-noimg`, `C-nocentre`, `BAE-rows`. GPU2 [r13a](specs/r13a.json): `C-max`, `BAE`, `BAE-sup`.
  Quyết định cho mỗi bước bỏ: đạt ngưỡng §6 thì bỏ; không đạt thì giữ, và thành phần đó có bằng chứng giá trị.
  BAE thay C-core nếu đạt ngưỡng §6 *và* bộ đo binding không thấp hơn (vì BAE đơn giản hơn: không có ρ, chỉ 37 tham số ngoài bộ đọc).

  **Kết quả tạm (2026-12-09 09:33 UTC, 5/7 arm; TRAIN cross-fit, Δ so với `P-C-core` Full 71,34 · Macro 70,01; ngưỡng §6)**

  | arm | Full | Δ Full | Macro | Δ IND | Δ GROUP | Δ DUAL | Δ REL | probe_bind DUAL | probe_role DUAL / REL | Theo §6 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | C-sent (bỏ view Subject) | 71,45 | +0,12 | 70,01 | +0,15 | +0,87 | **−1,99** | +0,96 | **60,1** (vs 79,7) | *không hợp lệ* | vi phạm (DUAL, binding): **giữ SGTS** |
  | C-noimg (ρ không đọc điểm ảnh D) | 70,04 | **−1,29** | 68,72 | −1,26 | −1,11 | −0,32 | **−2,49** | 77,5 | 72,9 / 49,5 | vi phạm: **giữ** |
  | C-max (bỏ mean, chỉ ∃) | 71,14 | −0,10 | 69,32 (−0,70) | +0,21 | −0,69 | **−2,07** | −0,21 | 78,1 | 78,3 / 50,1 | vi phạm (DUAL): **giữ mean** |
  | BAE | 67,79 | **−3,45** | 66,86 | −3,60 | −2,30 | −2,61 | −4,10 | 81,0 | 80,2 / 50,0 | vi phạm nặng: **loại** |

  | **C-nocentre (bỏ trừ median ×30)** | 71,29 | −0,04 [−0,43, +0,32] | 70,10 (+0,08) | −0,11 | +0,68 | +0,30 | −0,55 | 80,3 | 79,3 / 56,0 | **đạt mọi ngưỡng: BỎ chuẩn hoá thủ công** |
  | BAE-sup | 66,83 | **−4,41** | 66,36 | | | | | 81,9 | | vi phạm nặng: loại |

  Còn chờ: `BAE-rows` (GPU1; BAE đã bị loại nên chỉ còn giá trị tham khảo).
  **Đơn giản hoá được chấp nhận #1:** bỏ phép trừ median ×30 theo query (luật kế thừa từ E010). Chuẩn hoá z khớp trên TRAIN là đủ.
  Từ đây đây là mặc định của lab mới `e042_lab.py`.
  **Lỗi đo đã phát hiện:** với `C-sent`, `probe_role` so điểm dùng vector câu (bound) với điểm dùng view Subject đã tráo (biến thể `rs` đổi nguồn sang `cos_rs`),
  tức so hai đầu vào khác nhau. Con số 93,7 / 94,7 là giả và bị loại. `probe_bind` của C-sent vẫn hợp lệ.
  **Đọc sơ bộ.** (1) **View Subject của SGTS có giá trị bản chất**: bỏ nó thì Full không đổi, nhưng binding ở DUAL sụp từ 79,7 xuống 60,1 và DUAL −2,0.
  Đây là bằng chứng mạnh nhất đến nay cho đóng góp Đ2. (2) Mean và ∃ đều cần cho DUAL. (3) BAE (gán bị ràng buộc, không có ρ) thua rõ:
  ràng buộc chặt và năng lượng kỳ vọng làm mất khả năng truy hồi, nhất quán với C-pool ở E028. (4) ρ cần các điểm mức ảnh của D (−1,3 khi bỏ).


  ### E039 · Biểu diễn người theo ngữ cảnh (Contextual Person Representation): pilot chẩn đoán trước

  **Giả thuyết (người dùng).** Patch token SigLIP 2 sau các lớp Transformer, trước pooling, đã tương tác với nhau qua self-attention. Vì vậy vector người gộp từ
  các patch trong hộp `Ω_j` có thể chứa ngữ cảnh và tương tác với người khác, tức thông tin quan hệ gián tiếp, mà không cần module quan hệ.
  **Không mặc định** điều đó đúng.
  **Cách làm** (e039_context.py (`../../scripts/experiments/sigir/remote/e039_context.py`)):
  - Ảnh toàn cục letterbox 256×256 đúng như crop, một lượt qua SigLIP 2 đóng băng, lấy `last_hidden_state` (256×768).
  - Trọng số patch `w_j(p)`: tỉ lệ diện tích patch p nằm trong hộp (toạ độ sau letterbox).
  - Hai phép gộp:
    - `avg` (trung bình có trọng số);
    - `map`: đầu MAP pooling pretrained của SigLIP 2, attention chỉ trên patch của người j (bias `log w_j(p)`). Đầu ra nằm trong không gian đã căn chỉnh với text, giống crop.
  - Kiểm tra: đầu MAP không mặt nạ phải tái tạo `pooler_output` (sai số < 1e−3); tâm có trọng số của patch phải khớp tâm hộp (sai số tính bằng px).
  **Pilot** (không học, khoảng 6.300 ảnh đã có trên GPU1): AUC F so với C của `mean_k v_k·x(j_k)` (gán theo danh tính dự đoán) với x = crop, avg, map,
  theo bốn case; cộng **phép thử vai**: tỉ lệ F mà điểm giảm khi tráo view hai Subject (đo trực tiếp "thông tin quan hệ gián tiếp").
  **Quyết định (ghi trước).** Đi tiếp sang thí nghiệm đầy đủ (thay crop thân trong C-core, giữ nguyên danh tính và mọi thứ khác) nếu `map` hoặc `avg`:
  (a) có AUC F/C không thấp hơn crop quá 0,02 ở trung bình bốn case, hoặc (b) có phép thử vai DUAL/REL cao hơn crop ≥ 3 điểm.
  Nếu cả hai đều không, biểu diễn ngữ cảnh không giúp ở độ phân giải này. Ghi kết quả âm và REL thành giới hạn.
  **Tiến độ (2026-12-09 09:55 UTC):** 22.643 ảnh đã tải xong. Pilot trên GPU1 bị lỗi chia cho 0 ở query không có thành viên được ground (lỗi mã, đã sửa).
  Trích xuất đầy đủ chuyển sang GPU2 (e039_extract.py (`../../scripts/experiments/sigir/remote/e039_extract.py`)). Cài transformers 4.57.6 cùng phiên bản GPU1;
  cache SigLIP 2 trên GPU1 chứa symlink đến `/workspace/.hf_home`, nên phải chép các blob thật. **Kiểm tra trùng khớp đầu MAP: sai số 4,3e−6.**
  Lab mới đọc vector theo ngữ cảnh qua `E042_CONTEXT`, tuỳ chọn arm `body` ∈ {crop, ctx_avg, ctx_map}; chỉ thay bằng chứng điều kiện của thân,
  giữ nguyên danh tính và crop đầu.
  **Trích xuất xong:** 128.829 người trong 22.643 ảnh; độ lệch tâm hộp so với tâm patch được gán là **0,92 px** (patch 16 px), nên ánh xạ hộp→patch đúng.

  **Chẩn đoán zero-shot trên mọi ứng viên** (không học; view đóng băng; gán theo danh tính dự đoán; bank v3), `e039/e039_diag.json`:

  | | crop | ctx_map | ctx_avg |
  |---|---|---|---|
  | AUC F/C, TRAIN (IND / GROUP / DUAL / REL) | 0,894 / 0,830 / 0,853 / 0,757 | 0,894 / 0,827 / 0,831 / 0,766 | ≈ 0,49 |
  | AUC F/C trung bình bốn case, TRAIN / VAL | 0,834 / 0,828 | 0,830 / 0,800 | ≈ 0,48 |
  | Phép thử vai DUAL, TRAIN / VAL | 0,784 / 0,780 | 0,766 / 0,768 | 0,49 / 0,43 |
  | Phép thử vai REL, VAL | **0,555** | **0,485** | 0,42 |

  (Phép thử vai REL trên TRAIN ra NaN do lấy `mean` thay vì `nanmean` khi một query không có F hợp lệ; lỗi script, không ảnh hưởng số VAL.)
  **Kết luận.** (1) `ctx_map` giữ gần đủ bằng chứng điều kiện: −0,004 AUC trên TRAIN, đạt tiêu chí (a); −0,027 trên VAL, chủ yếu GROUP/DUAL.
  (2) `ctx_avg` zero-shot ngang ngẫu nhiên, như dự đoán: token trước pooling không nằm trong không gian căn chỉnh với text.
  (3) **Giả thuyết "patch đã tương tác nên mang thông tin quan hệ" KHÔNG được ủng hộ ở dạng zero-shot**: phép thử vai REL của `ctx_map` thấp hơn crop.
  Vì tiêu chí (a) đạt trên TRAIN nên vẫn chạy thí nghiệm có học (lab mới, `body` ∈ {crop, ctx_map, ctx_avg}). Kỳ vọng hợp lý: không cải thiện REL.

  **Chuẩn bị cho thí nghiệm đầy đủ (song song):** 22.643 ảnh ứng viên TRAIN/VAL (không TEST) được letterbox từ ảnh gốc và tải lên GPU1
  (e039_upload.py (`../../scripts/experiments/sigir/e039_upload.py`)).


  ### Chỉ đạo (2026-12-09 09:24 UTC): thống nhất Grounding và SGTS. "Mỗi Subject đều có thể có nhiều người."

  **Rà soát mã thực tế, các nhánh hiện có:**
  - *Grounding* (ownership.py (`../../src/rcr/whoweave/ownership.py`), e022_grounding.py (`../../scripts/experiments/sigir/remote/e022_grounding.py`)): hai cơ chế.
    - **Route selector**: regex `selectors()` tách mô tả số ít, rồi điểm chế tác `18·(0,8 body + 0,2 head) + 1,6·cue` cộng 9 giá trị hình học, 3 cue, MLP hiệu chỉnh;
      giải mã kết hợp **đúng một detection mỗi Subject**. Áp dụng khi có 2 selector số ít (E022 mở rộng ra 1 selector số ít).
    - **SubjectGrounding** (fallback): membership học được cho từng cặp (Subject, detection), cross-attention mô tả ↔ ROI, membership độc quyền có nền,
      một Subject có thể sở hữu nhiều detection.
    Route selector **trái với định nghĩa bài toán**: mỗi Subject là một tập người, ở cả DUAL/REL.
  - *SGTS* (sgts.py (`../../scripts/experiments/context_general/remote/sgts.py`), encode_views.py (`../../scripts/experiments/sigir/remote/encode_views.py`), build_plan_all.py (`../../scripts/experiments/context_general/build_plan_all.py`)):
    (a) câu một Subject **không có span** mention, và câu thiếu một trong hai Subject bị thay view bằng vector cả câu (`vectors[~pair, :2] = vectors[~pair, 2:]`),
    nên INDIVIDUAL/GROUP chưa từng dùng SGTS;
    (b) cách viết phụ thuộc số người grounding tìm được ("a group of people" khi > 1, "a person" khi 1), hai biến thể văn bản mỗi query;
    (c) câu hai Subject luôn dùng "a person", kể cả khi Subject là nhóm, nên không nhất quán giữa các loại query.
    Toán tử SGTS (ownership theo vị trí mention, đối xứng giữa các Subject) bản thân đã tổng quát.
  - Còn lại trong D (hạ tầng, đóng băng): prompt caption thô vẫn đổi "a person / another person / a group of people". Ghi nhận, không đổi trong vòng này.

  ### E040 · Grounding thống nhất: SubjectGrounding cho mọi Subject (bỏ route selector và regex)

  Mọi Subject, một hay nhiều người, ở mọi case đều qua **một** cơ chế membership học được cho từng người (độc quyền, có nền).
  Cờ `--unified-grounding` của e017_bank.py (`../../scripts/experiments/sigir/remote/e017_bank.py`). Bank mới `/dev/shm/rcr-sigir-e040` dựng lại TRAIN-pg3 và VAL.
  **Đo:** độ chính xác membership trên nhãn TRAIN (tập đúng chính xác, precision/recall theo người, theo case và cỡ Subject); S_D của bank;
  C-core trên bank mới (TRAIN cross-fit) so với bank bản 3.
  **Quyết định (ngưỡng §6):** chấp nhận nếu C-core Full ≥ −0,5, Macro ≥ −0,7, không case nào giảm quá 1,5.
  Nếu không đạt thì **không quay lại route số ít**: phương án tiếp theo là đưa bằng chứng text–crop của selector *vào* SubjectGrounding như một đầu vào,
  và huấn luyện lại một mô hình membership duy nhất cho mọi Subject.

  ### E041 · SGTS thống nhất: một toán tử cho mọi Subject

  Một quy tắc ẩn danh duy nhất ("Subject k" → "a person", đánh dấu span) cho mọi query, không phụ thuộc số người hay loại query.
  Một toán tử SGTS (ownership đóng băng, cùng trọng số) tạo view cho mọi Subject. Bỏ nhánh thay bằng vector cả câu.
  6.692 câu (TRAIN 4.893, VAL 1.799; không TEST). Câu hai Subject trùng khớp văn bản cũ 1.169/1.170.
  e041_encode.py (`../../scripts/experiments/sigir/remote/e041_encode.py`); lab đọc qua `E017_VIEWS`.
  **Mã hoá xong (2026-12-09 10:11 UTC, GPU2, khoảng 2 phút):** 6.692 câu; Subject 1 có mention ở cả 6.692, Subject 2 ở 1.170.
  Bản mã hoá trên CPU GPU1 bị dừng vì quá chậm khi chạy chung với việc dựng bank. Đang chạy trên GPU2 (bank v3, lab cũ):
  `U-C-core` (chỉ đổi view) và `U-C-nocentre` (cộng đơn giản hoá đã chấp nhận). [spec](specs/r14a.json)

  **Kết quả E041** (`e041/r14a.out.json`; TRAIN cross-fit; Δ so với `P-C-core`):

  | arm | Full | Δ Full | Macro | Δ IND | Δ GROUP | Δ DUAL | Δ REL | probe_bind DUAL | probe_role DUAL / REL | probe_text |
  |---|---|---|---|---|---|---|---|---|---|---|
  | U-C-core | 70,74 | −0,50 [−0,89, −0,11] | 69,07 (**−0,94**) | −0,26 | **−1,53** | −1,41 | −0,58 | 79,5 | 79,1 / 51,3 | 57,9 |
  | U-C-nocentre | 70,60 | −0,64 (so với C-nocentre −0,70) | 69,17 | −0,54 | −0,87 (so với C-nocentre −1,66) | −1,12 | −0,83 | 78,8 | 78,8 / 54,0 | 62,5 |

  **Quyết định: KHÔNG chấp nhận** (Macro −0,94 > 0,70; GROUP −1,53 > 1,50). Bộ đo binding không đổi.
  **Chẩn đoán.** Thiệt hại dồn vào GROUP. Quy tắc "Subject k → a person" tạo câu sai ngữ pháp cho 343/439 câu GROUP TRAIN viết "Subject 1 *are* …",
  thành "a person are …". Cách viết cũ né lỗi này nhờ chọn từ theo số người grounding tìm được, nhưng đó là một luật phụ thuộc grounding.
  **E041b (thống nhất, không luật):** giữ nguyên mention gốc "subject k" làm span, không ẩn danh. Động từ trong dữ liệu đã chia theo chính mention đó,
  nên không có mâu thuẫn ngữ pháp và không cần quy tắc chọn danh từ. Đã mã hoá 6.692 câu trên GPU2.
  `L-C-core`, `L-C-nocentre` (lab cũ, bank v3) chạy sau `orch2` ([spec](specs/r16a.json), `code/orch2b.sh`).
  **Lần đo đầu của `probe_text`** (câu đổi vai thật của người dùng, TRAIN): 57,9 / 62,5%. Mô hình chỉ ưa câu thật hơn câu đổi vai ở mức trên ngẫu nhiên một chút.
  Đây là đường cơ sở trung thực cho "quan hệ giữa đúng các Subject".
  **Đo:** `U-C-core` (C-core với view thống nhất) so với `P-C-core`, cùng bộ đo binding. Quyết định theo ngưỡng §6.
  Khi cả E040 và E041 đạt, kiến trúc có **một** cơ chế grounding và **một** toán tử view cho mọi Subject.


  ### Chỉ đạo (2026-12-09 09:31 UTC): "Không tự thêm ràng buộc số người ở cả query và target, dùng hết số box detect được."

  **Hai trần đang có trong pipeline:** mỗi query giữ tối đa 4 người tham chiếu có xác suất membership cao nhất (`REFS = 4`);
  mỗi ảnh đích giữ tối đa 8 người giống danh tính nhất (`PEOPLE = 8`). Bước chọn trước theo danh tính này cũng là một dạng binding theo đường ống.
  **Phân bố thật** (ảnh ứng viên TRAIN+VAL): số người mỗi ảnh có trung vị 3, phân vị 90% là 12, 99% là 42, tối đa 264;
  3.770/22.639 ảnh (17%) có hơn 8 người, tức đang bị cắt. Query chạm trần 4 người tham chiếu: 143 TRAIN, 57 VAL.

  ### E042 · Scorer thống nhất trên *mọi* thành viên và *mọi* người phát hiện được (không trần)

  - Bank E040 lưu thêm `refs_all` (mọi thành viên của mọi Subject, tối đa 128, báo lỗi nếu vượt, không cắt ngầm).
    Người đích được suy ra từ `cand` và `count`: mọi detection của ảnh, không lưu theo người.
  - Lab mới tinh gọn e042_lab.py (`../../scripts/experiments/sigir/remote/e042_lab.py`): chỉ giữ những gì qua rà soát.
    - Một φ chung cho (danh tính, điều kiện) của cùng người.
    - Pool mean/max trên **mọi** người của ứng viên, bằng phép toán theo đoạn trên các thể hiện người đã đóng gói; bộ nhớ theo số người thật.
    - Mean trên **mọi** thành viên; bộ đọc hạng 16; listwise; bộ đo binding; đọc VAL.
  - Phân rã ba thay đổi (cùng ngưỡng §6):

  | Arm | Bank / view | Lab | Cô lập |
  |---|---|---|---|
  | `G-C-core` | E040, view cũ | cũ | grounding thống nhất (so với C-core trên bank v3) |
  | `U-C-core` | bank v3, view thống nhất | cũ | SGTS thống nhất |
  | `A-cap` | E040 + view thống nhất | mới, giả lập trần 4/8 | kiểm tra trùng khớp lab mới |
  | `A-core` | E040 + view thống nhất | mới, **không trần** | bỏ trần |

  Ghi chú trùng khớp: lab cũ lấy max trên 8 ô có đệm 0 (nên max ≥ 0 khi ứng viên có < 8 người); lab mới lấy max đúng trên người thật.
  `A-cap` so với `GU-C-core` sẽ cho thấy độ lệch này.


  ### Chuỗi tự chạy (2026-12-09 10:32 UTC; người dùng vắng, xem kết quả buổi tối)

  **Mã đã kiểm tra trước khi giao cho GPU.**
  - Smoke `e043_extract` ở 256 và 512 px (512 px dùng nội suy vị trí): diện tích trung vị một người tăng từ 33 lên 133 patch, đúng ×4.
  - Smoke chẩn đoán đa biến thể, có chia theo kích thước người.
  - Smoke lab mới trọn vòng: crossfit, probe, report. Smoke bắt được một lỗi `argsort(1, stable=True)`, đã sửa.
    Lab mới đóng gói **13,77 triệu người ứng viên cho 4.893 query** (tối đa 264 người/ảnh, không cắt). Khoảng 0,17 s/bước, tức 17–18 phút/arm.
  - View thống nhất mã hoá độc lập trên GPU1 và GPU2 cho **MD5 giống hệt**: mã hoá tất định, so sánh giữa hai máy hợp lệ.
  - Ba file mã cùng MD5 ở máy local, GPU1, GPU2.

  **E043 · Vì sao patch thua crop, và có cách nào để patch tốt hơn?** Bốn giả thuyết, mỗi cái một phép thử:
  (1) *độ phân giải*: khoảng cách tập trung ở người nhỏ. Đo bằng độ chính xác cặp F/C theo diện tích người (bin 0–4, 4–16, 16–64, ≥ 64 patch);
      và chạy cùng SigLIP 2 đóng băng ở 384 và 512 px với nội suy vị trí, trên 6.300 ảnh 768 px có sẵn.
  (2) *mặt nạ*: `map_sharp` (bias 4·log w), `map_core` (patch phủ ≥ 50%).
  (3) *ngữ cảnh*: `map_ctx` (hộp mở rộng 1,5×).
  (4) *bổ sung*: `A-crop+map` thêm cosine theo ngữ cảnh *bên cạnh* crop.
  **Tiêu chí (ghi trước).** Patch "tốt hơn crop" khi một arm có học `body = ctx_*` có Full ≥ `A-core` (CI cận dưới > −0,3) *và* không làm tụt bộ đo binding.
  Patch "bổ sung cho crop" khi `A-crop+map` > `A-core`, CI không chứa 0.
  Nếu độ phân giải là nguyên nhân (cặp ở người nhỏ kém, 512 px thu hẹp khoảng cách), bước tiếp theo là tải ảnh 512 px cho mọi ứng viên.

  | GPU | Thứ tự (orchestrator) | Kết quả |
  |---|---|---|
  | GPU2 orch2 (`../../scripts/experiments/sigir/remote/`) | r14a (`U-C-core`, `U-C-nocentre`) → trích biến thể 256 → kéo bank E040 → **r15a**: `A-core`, `A-map`, `A-crop+map`, `A-avg` → **r15c**: `A-mapsharp`, `A-mapcore`, `A-mapctx` → chẩn đoán biến thể | `e017x/r15a.out.json`, `r15c.out.json`, `e043_diag256.json`; log `e017x/logs/orch2.log` |
  | GPU1 [orch1] | bank E040 → **r15g** (lab cũ): `G-C-core`, `G-C-nocentre` (grounding thống nhất) → **r15b**: `A-cap`, `A-cap-gu` (lab mới giữ trần 4/8) → trích ở 256/384/512 + chẩn đoán trên tập con | `e017x/r15g.out.json`, `r15b.out.json`, `e043_diag_sub*.json`; log `e017x/logs/orch1.log` |

  Các so sánh chính (ngưỡng §6):
  - `G-C-core` so với `v3-P-C-core`: grounding thống nhất.
  - `U-C-core` so với `P-C-core`: SGTS thống nhất.
  - `A-core` so với `A-cap`: bỏ trần số người.
  - `A-map` / `A-avg` / biến thể so với `A-core`: patch thay crop.
  - `A-crop+map` so với `A-core`: patch bổ sung cho crop.
  Theo dõi tự động: `STATUS.md`.


  ### Sự cố hạ tầng (2026-12-09 13:22 UTC): bank E040 không chạy trong ~3 giờ

  **Nguyên nhân.** Bộ dựng bank mã hoá ảnh tham chiếu trong bộ nhớ, đọc qua 6 FIFO (`capture_train_grounded.receive`).
  Ở E022 có một tiến trình gửi chạy từ máy local; lần này tôi **không khởi động tiến trình gửi** (thiếu sót của tôi).
  Bank đứng ở `receive()` từ 09:47 đến 13:05 UTC với 0% CPU. Hai chuỗi tự chạy đều chờ bank nên không có kết quả mới.
  **Lần sửa 1, thất bại.** Tôi gửi trực tiếp tar PNG qua ssh vào FIFO. Kết nối GPU1 bị server đóng giữa chừng, bank đọc phải tar cụt (`unexpected end of data`)
  và một luồng đọc chết, nên bank sẽ chờ mãi. Đã dừng nó.
  **Lần sửa 2.** send_refs.py (`../../scripts/experiments/sigir/send_refs.py`) tải 5.013 ảnh tham chiếu TRAIN+VAL (không TEST), letterbox đúng như production,
  **PNG không mất mát**, thành 51 shard tar lên đĩa, có thử lại. Trên GPU1, e040_restart.sh (`../../scripts/experiments/sigir/remote/e040_restart.sh`) chờ đủ shard,
  khởi động bank, rồi feed_fifos.py (`../../scripts/experiments/sigir/remote/feed_fifos.py`) phát lại shard vào FIFO ngay trên máy (gom thành một luồng tar mỗi FIFO),
  sau đó chạy lại `orch1`. GPU2 tận dụng thời gian chờ: chẩn đoán biến thể E043 và E041b (`L-C-*`) trên bank v3.
  **Bài học** (ghi vào HANDOFF): mọi bước cần dữ liệu từ máy local phải được tải lên đĩa có thử lại trước khi xếp hàng, không stream trực tiếp qua ssh.


  ### E043 · Kết quả chẩn đoán biến thể (2026-12-09 13:32 UTC; zero-shot, mọi ứng viên, bank v3) `e043/e043_diag256.json`

  | AUC F/C (TRAIN / VAL) | crop | map | **map_ctx** (hộp ×1,5) | map_sharp | map_core | avg |
  |---|---|---|---|---|---|---|
  | INDIVIDUAL | ,894 / ,896 | ,894 / ,894 | **,903 / ,905** | ,884 / ,886 | ,888 / ,888 | ≈ ,49 |
  | GROUP | ,830 / ,798 | ,827 / ,758 | **,875 / ,817** | ,798 / ,738 | ,809 / ,736 | ≈ ,47 |
  | DUAL | **,853 / ,870** | ,831 / ,805 | ,833 / ,819 | ,825 / ,797 | ,832 / ,799 | ≈ ,48 |
  | RELATIONAL | ,757 / ,745 | ,766 / ,743 | **,778 / ,755** | ,759 / ,741 | ,762 / ,739 | ≈ ,47 |
  | Phép thử vai DUAL | **,784 / ,780** | ,766 / ,768 | ,710 / ,735 | ,761 / ,774 | ,766 / ,766 | |
  | Phép thử vai REL | ,513 / ,555 | ,544 / ,485 | ,466 / ,485 | | | |

  Độ chính xác cặp F/C theo diện tích người (TRAIN; VAL tương tự):

  | diện tích (patch, thang 256 px) | crop | map | map_ctx |
  |---|---|---|---|
  | 0–4 (n = 13,5k) | ,757 | ,736 | ,770 |
  | 4–16 (n = 69,9k) | ,817 | ,820 | ,854 |
  | 16–64 (n = 220k) | ,830 | ,836 | ,838 |
  | ≥ 64 (n = 66k) | ,881 | ,881 | ,875 |

  **Kết luận.**
  (1) **Giả thuyết độ phân giải: không phải nguyên nhân chính.** Ở người nhỏ, patch chỉ kém crop một chút; `map_ctx` còn vượt crop trên TRAIN.
  (2) **Giả thuyết mặt nạ quá rộng: bác bỏ, mà ngược lại.** Mặt nạ sắc hoặc lõi kém hơn; mặt nạ *rộng hơn hộp* (`map_ctx`) tốt hơn.
  (3) **Ngữ cảnh quanh người giúp đọc điều kiện**, nhất là GROUP (+4,5 TRAIN, +1,9 VAL), REL và IND.
      Nhưng nó **làm hại DUAL** (−5,1 VAL) và phép thử vai DUAL (,710 so với ,784): ngữ cảnh làm mờ "*người nào* làm".
  (4) Nên **crop (đặc thù người, giữ binding) và patch có ngữ cảnh mang thông tin bổ sung.** Đã thêm arm `A-crop+mapctx` (crop + cosine `map_ctx` làm kênh φ thứ tư) vào r15c.
      Đây là cách dùng patch có nguyên lý nhất: φ vẫn đọc mọi bằng chứng của *một* người, nhưng có cả bằng chứng của người đó lẫn ngữ cảnh quanh người đó.


  ### Sắp xếp lại thứ tự thí nghiệm (2026-12-09 13:39 UTC)

  **Lý do.**
  (1) GPU2 sẽ rảnh khoảng 1,5–2 giờ chờ bank E040, trong khi câu hỏi crop so với patch không phụ thuộc grounding mới.
  (2) Một số bước có giá trị thấp vì chẩn đoán đã trả lời: pilot độ phân giải (chia theo diện tích cho thấy không phải nguyên nhân chính),
  arm học `A-mapsharp`/`A-mapcore` (zero-shot kém `map`).
  (3) Arm quan trọng nhất (`A-crop+mapctx`, có cơ sở từ E043) đang nằm cuối hàng.

  **Thứ tự mới**
  - GPU2: E041b (`L-C-*`, đang chạy) → **r17a** trên bank v3 (lab mới, view E041b): `B-core`, `B-crop+mapctx`, `B-mapctx`
    → bank E040 → **r15a**: `A-core`, `A-crop+mapctx`, `A-mapctx` → **r15v**: `A-core-pp` (view E041, so sánh cách viết)
    → **r15c** (giá trị thấp hơn): `A-map`, `A-crop+map`, `A-avg`.
  - GPU1: bank E040 → **r15g**: `G-C-core`, `G-C-nocentre` (grounding thống nhất) → **r15b**: `A-cap`, `A-cap-gu` (trần 4/8). **Bỏ** pilot độ phân giải.
  - Bỏ arm học `A-mapsharp`, `A-mapcore`.

  **Quyết định theo kết quả (ghi trước).**
  - Nếu `B-crop+mapctx` > `B-core` (Full, CI không chứa 0) và bộ đo binding không giảm: kênh ngữ cảnh vào kiến trúc.
  - Nếu `B-mapctx` ≥ `B-core` − 0,3: patch có thể thay crop.
  - Nếu E041b không đạt ngưỡng §6: giữ view cũ (có nhánh). Ghi rõ đây là điểm chưa thống nhất được và nêu thành giới hạn.


  ### E041b · Kết quả và E041c (2026-12-09 13:45 UTC)

  `L-C-core` (mention gốc "subject k", toán tử SGTS cho mọi Subject; lab cũ, bank v3), so với `P-C-core`:
  Full 70,44 (**−0,80** [−1,27, −0,34]), Macro 68,84 (**−1,17**), IND −0,60, GROUP −0,93, **DUAL −1,95**, REL −1,22; so với `U-C-core` Full −0,30.
  Binding: probe_bind DUAL 76,1, probe_role DUAL 77,9 / REL 53,2, **probe_text 67,5** (`U-C-core` 57,9).
  **Không đạt ngưỡng §6.** Nhưng mention gốc giúp đọc vai theo câu thật rõ rệt (+9,6 probe_text so với "a person").

  **Nhìn lại có nguyên lý (E041c).** Toán tử ownership phân chia token *giữa các Subject được nhắc*. Với K = 1, mọi token điều kiện thuộc về Subject đó,
  nên view của nó phải là **vector cả câu**. Cách cũ (một Subject thì dùng vector câu) vì vậy là giới hạn K = 1 của cùng toán tử, không phải nhánh tuỳ tiện.
  Chỗ không thống nhất thật sự chỉ là *cách viết* phụ thuộc số người ("a person" / "a group of people") và cách viết hai Subject khác một Subject.
  **E041c:** câu giữ mention gốc cho mọi query; K = 1 lấy vector câu; K = 2 lấy view SGTS. Không luật chọn từ, không phụ thuộc grounding.
  Arm `K-C-core` ([spec](specs/r16c.json)).

  **Chọn view cho E042 tự động theo ngưỡng §6** (choose_views.py (`../../scripts/experiments/sigir/remote/choose_views.py`)):
  trong U/L/K, chọn view đạt ngưỡng có Full cao nhất; nếu không view nào đạt thì lấy Full cao nhất và ghi là giới hạn.
  Mọi arm E042 dùng view đã chọn, trừ `A-core-pp` (view E041, để so sánh).
  Thay đổi phân công: `A-cap`/`A-cap-gu` (r15b) chuyển sang GPU2 vì cần view được chọn ở đó; GPU1 chỉ chạy `G-C-*` (r15g).


  ### Phát hiện về SGTS và quyết định xử lý câu (2026-12-09 14:22 UTC)

  **Phát hiện (đo trực tiếp độ nhìn thấy của SGTS trên một câu DUAL).** Trọng số ownership đã học đặt **−4,27** cho đặc trưng "không còn mention nào phía sau".
  Toàn bộ mệnh đề của Subject được nhắc sau cùng bị đè xuống còn 0,02–0,07 trong view của chính nó: view Subject 2 gần như chỉ mã hoá "a photo where a person".
  Cùng trọng số này đã dùng cho mọi câu hai Subject từ trước, nên đây là lời giải thích khả dĩ cho việc phép thử vai REL luôn ≈ 50%.

  **Các biến thể dựa trên luật đã thử rồi dừng.**
  `K-C-core` (E041c: mention gốc, một Subject → vector câu, ownership học cũ): Full −0,16, Macro −0,86, DUAL −1,82, REL −1,35, probe_text 67,6. **Không đạt.**
  Đã mã hoá nhưng **không chạy** theo yêu cầu người dùng: ownership theo luật ("rule": token thuộc Subject nhắc gần nhất phía trước) và luật bỏ "and" cuối mệnh đề.
  Người dùng chỉ đạo: **không dùng luật để tách câu điều kiện phía target** (chỉ câu select mới tách sẵn được theo Subject).
  Không viết lại câu (không ẩn danh, không đổi tiền tố, không luật "and"). Phải là **cơ chế học, tổng quát**.

  ### E044 · Gán token cho Subject bằng học (learned token attribution), end-to-end

  e044_text.py (`../../scripts/experiments/sigir/remote/e044_text.py`), tích hợp vào e042_lab.py (`../../scripts/experiments/sigir/remote/e042_lab.py`) (`learned_views`).
  - Đầu vào: câu `final_change` **nguyên văn**. Mốc neo duy nhất là nhãn "Subject k" mà định nghĩa bài toán cung cấp.
  - `h_i`: trạng thái ngữ cảnh từ SigLIP text đóng băng. `a_k`: trung bình trạng thái của token nhãn k.
    `l_k(i) = (U h_i)·(V a_k)/√r + b[i − vị trí nhãn k]`, `l_0(i) = (U h_i)·s + c` (dùng chung).
    `p(i)` = softmax trên (dùng chung, các Subject được nhắc); `vis_k(i) = p_k(i) + p_0(i)`.
    Tower đóng băng mã hoá lại câu với `log vis_k` cộng vào attention: view Subject k.
  - Một Subject: `vis = 1` ở mọi token theo đúng công thức, nên view = vector câu, không có gradient và không cần mã hoá lại. Đây không phải nhánh riêng.
  - Bắt đầu từ view = cả câu (`c = 4`). Học U, V, s, c, b cùng reranker (lr riêng 1e−3). Tuỳ chọn `cf_text`: câu đổi vai trong context pairs **TRAIN** làm âm bản.
  - Đo thêm `probe_text` trên các cặp context pairs.
  - **Kiểm tra trước khi chạy.** Trùng khớp: khi slot dùng chung trội hẳn, cos(view, câu) = 0,99999. Nhãn tìm đúng ("▁Subject ▁ 1").
    Hai lần hết bộ nhớ đã sửa bằng **phép tương đương chính xác**:
    - chỉ câu hai Subject mới mã hoá lại;
    - cosine có gradient chỉ tính trên khối (người của query hai Subject × thành viên);
    - lượt phản thực tế chỉ chạy trên query có cặp.
    Khoảng 0,8 s/bước, khoảng 70 phút/arm.

  **Arm (bank v3, GPU2):** `B-sent` (mọi Subject đọc vector câu, tức không gán; đường cơ sở đúng), `B-learned`, `B-learned-cf`.
  **Tiêu chí (ghi trước).**
  (1) Gán học được có ích nếu `B-learned` hoặc `B-learned-cf` > `B-sent` ở Full, *hoặc* ở bộ đo vai (probe_role DUAL/REL, probe_text), với CI không chứa 0,
      và không vi phạm ngưỡng §6 so với `B-sent`.
  (2) Giám sát bằng câu đổi vai có ích nếu `B-learned-cf` > `B-learned` ở probe_text hoặc probe_role.
  (3) Kiểm tra định tính: in phân phối gán token của vài câu DUAL/REL sau khi học.
  Nếu đạt, view học được trở thành toán tử SGTS thống nhất của kiến trúc. E042 (không trần, patch) chạy lại với view đó.


  ### Bank E040 dựng xong (2026-12-09 14:46 UTC)

  51 shard PNG lên đĩa lúc 14:30. Phát lại vào FIFO xong lúc 14:33 (5.013 ảnh). Bank ghi xong seed 0 lúc 14:38, seed 21 lúc 14:42.
  Kiểm tra: **thứ tự query trùng hệt bank v3** ở TRAIN và VAL. Với grounding thống nhất, một Subject có **tới 15 thành viên**,
  và **427 query TRAIN có hơn 4 thành viên** (trần cũ `REFS = 4` từng cắt đúng các query này).
  Sự cố nhỏ: script khởi động lại đã tự gọi `orch1`, và tôi khởi động thêm một bản bằng tay. Đã gỡ bản trùng; chỉ một chuỗi chạy.

  **GPU1 tiếp theo** (orch1b (`../../scripts/experiments/sigir/remote/orch1b.sh`)): sau `G-C-core`/`G-C-nocentre` (grounding thống nhất, lab cũ),
  chạy lab mới trên bank E040 với **view "cả câu"** (không gán; cùng đường cơ sở với `B-sent` của E044) — [spec](specs/r19.json):
  `A-core-s` (không trần), `A-cap-s` (trần 4/8), `A-crop+mapctx-s` (crop + patch ngữ cảnh).
  Hai câu hỏi này (bỏ trần, patch bổ sung) độc lập với cách xử lý câu, nên không cần chờ E044.


  ### Rà soát phân chia GPU (2026-12-09 14:51 UTC)

  Nguyên tắc giữ lại: **mỗi nhóm so sánh chạy trọn trên một GPU**, vì cùng cấu hình chạy trên hai máy đã lệch khoảng 0,1 Full và 0,4 DUAL (`P-C-core`).
  E044 (`B-sent`, `B-learned`, `B-learned-cf`) ở GPU2; r19 (`A-core-s`, `A-cap-s`, `A-crop+mapctx-s`) ở GPU1.
  Lệch tải: GPU1 xong khoảng 16:10 trong khi GPU2 tới khoảng 17:00. Lấp chỗ rảnh của GPU1 bằng **ứng viên kiến trúc cuối**
  `A-learned-cf` (bank E040, không trần, gán token học được + câu đổi vai TRAIN) — [spec](specs/r20.json), orch1c (`../../scripts/experiments/sigir/remote/orch1c.sh`).
  So sánh trong cùng máy với `A-core-s`. Nếu E044 thất bại thì arm này chỉ tốn thời gian GPU vốn đang rảnh.


  ### E045 · Câu select giám sát bộ gán token (attribution quan sát được → attribution ẩn) (2026-12-09 15:01 UTC)

  **Trình bày thống nhất (đã thống nhất với người dùng).** Một toán tử đọc câu theo Subject:
  `v_k(text) = Enc_frozen(text, vis_k)`, `vis_k = p_k + p_0`, với hai chế độ.
  Ở **câu select**, `p` **quan sát được**: khuôn dữ liệu "Identify Subject N as … and Subject M as …" cho biết chính xác token nào thuộc Subject nào
  (`parse_selection_texts` báo lỗi nếu sai khuôn, nên đây là đọc cấu trúc dữ liệu, không phải heuristic).
  Ở **câu điều kiện**, `p` là **ẩn** và được suy ra bằng mô hình (E044).
  **E045:** dùng attribution quan sát được của câu select TRAIN làm loss phụ (cross-entropy của `p`) cho chính mô hình gán token của E044,
  để nó học "đoạn mô tả nào thuộc Subject nào" từ câu có cấu trúc rồi áp dụng lên câu tự do.
  Nhãn token: "Subject k as ⟨mô tả k⟩" → Subject k; khuôn ("Identify", chữ "and" nối) → dùng chung.
  Smoke (CPU GPU1): nhãn đúng trên câu DUAL mẫu; loss 3,87 lúc khởi tạo; gradient tới U, V, c, b.
  **Arm** (GPU2, sau E044, bank v3; λ = 0,5) — [spec](specs/r18c.json): `B-learned-cf-sel` (so với `B-learned-cf`), `B-learned-sel` (so với `B-learned`).
  **Tiêu chí (ghi trước).** Có ích nếu probe_text hoặc probe_role (DUAL/REL) tăng so với arm tương ứng không có loss phụ, với CI không chứa 0,
  và Full không giảm quá ngưỡng §6. **Rủi ro đã biết:** câu select (ngoại hình) khác phân phối với câu điều kiện (hành động, quan hệ).


  ### Kết quả E040 (`G-C-core`) và đường cơ sở E044 (`B-sent`) (2026-12-09 15:03 UTC)

  **E040 · Grounding thống nhất bằng SubjectGrounding cho mọi Subject: BÁC BỎ (vi phạm nặng §6).** Lab cũ trên bank E040, so với `v3-P-C-core`
  ([e040/r15g.out.json](outputs/gpu1/e017x/r15g.out.json)):
  Full 69,19 (**−2,15** [−2,96, −1,41]), Macro 66,03, IND −1,21, GROUP **+1,56**, **DUAL −10,23** [−13,10, −7,19], **REL −6,07**, ID-R@1 −3,13.
  Bộ đo: **probe_role DUAL 49,0** (trước 79,4, tức về mức ngẫu nhiên), probe_bind DUAL 57,9, probe_text 53,9.
  S_D của bank E040 tụt khoảng 6 điểm so với bank v3 (69,19 − 11,89 so với 63,69).
  **Diễn giải.** SubjectGrounding (vốn là đường dự phòng) gán thành viên cho từng Subject ở query hai Subject kém hơn selector rất nhiều: vai hai Subject bị lẫn.
  GROUP tăng nhẹ vì Subject nhiều người được giữ đủ thành viên.
  `G-C-nocentre` (bank E040, không trừ median): Full 69.07 (-2.27 [-3.06, -1.47] so với `v3-P-C-core`), DUAL -10.79, probe_role DUAL 61.49: cùng kết luận.
  **Hệ quả.** Hợp nhất bằng cách *bỏ* selector là sai hướng. Phương án đã ghi trước: *một* mô hình membership học được cho mọi Subject,
  nhận bằng chứng text–crop của selector làm đầu vào và học lại trên mọi Subject. Cần bước chẩn đoán độ chính xác membership trên nhãn TRAIN trước.
  Bank E040 vẫn dùng được để đo hai câu hỏi độc lập với grounding (bỏ trần người đích, patch), nhưng `A-*` trên bank E040 sẽ kế thừa grounding kém ở DUAL/REL.

  **E044 · `B-sent`** (lab mới, bank v3, mọi Subject đọc vector cả câu) (`e044/r18a.out.json`):
  Full 71,19, Macro 69,43, IND 72,22, GROUP 73,18, DUAL 69,83, REL 62,48. probe_bind DUAL 60,1, **probe_role DUAL 50,3** (đúng như dự kiến: hai Subject cùng view thì tráo vai không đổi gì).
  Đây là đường cơ sở để đo `B-learned` / `B-learned-cf`.


  **Thay đổi kế hoạch GPU1 (2026-12-09 15:05 UTC).** Vì E040 bị bác bỏ, các arm `A-*-s` và `A-learned-cf` trên bank E040 sẽ kế thừa grounding kém ở DUAL/REL.
  Chúng được chuyển sang **bank v3** thành `B1-sent`, `B1-cap-s`, `B1-crop+mapctx-s` ([spec](specs/r19.json)), có `B1-sent` lặp lại để so trong cùng máy.
  Bỏ `A-learned-cf`: trên bank v3, vai trò của nó đã do `B-learned-cf` (GPU2) đảm nhận.
  Monitor STATUS.md đã dừng khi phiên Claude khởi động lại lúc khoảng 13:00. Đã chạy lại lúc 2026-12-09 15:05 UTC.


  ## 7. Chỉ đạo (2026-12-09 15:13 UTC): hoàn tất các hướng hiện tại, không mở hướng mới

  > Hoàn thành E044/E045 và các thí nghiệm đang chạy, không gián đoạn hay đổi giao thức giữa chừng.
  > Grounding: thất bại của E040 không có nghĩa bỏ kiến trúc thống nhất. Phân tích vì sao selector tốt hơn SubjectGrounding,
  > rồi tích hợp bằng chứng hữu ích của selector vào **một** cơ chế membership học được, huấn luyện trên mọi Subject, không phân nhánh theo số người hay loại truy vấn.
  > E044/E045: so với cả baseline đọc toàn câu và SGTS cũ trên cùng pipeline và cùng điều kiện. Kiểm tra khả năng gán đúng ngữ nghĩa cho Subject, không chỉ Full.
  > Chỉ ba hướng: grounding, token attribution, bỏ giới hạn số người. Không dùng TEST khi chưa khóa kiến trúc.

  **Thực hiện.**
  1. **Đối chứng SGTS cũ cùng pipeline** cho E044/E045: `B-sgts` (lab mới, bank v3, view `plan/views.pt` cũ với văn bản bank v3 đã chọn cho từng query; GPU2, sau E045)
    — [spec](specs/r18d.json), orch2d (`../../scripts/experiments/sigir/remote/orch2d.sh`).
    Ghi chú: 115/6.692 query không có văn bản trong pipeline cũ (grounding không trả thành viên), nên không có bằng chứng người, như C-core cũ.
    **Đánh giá gán ngữ nghĩa:** `probe_role` (tráo view), `probe_text` (câu đổi vai thật, context pairs), `probe_bind`,
    cộng phân phối gán token in ra cho các câu DUAL/REL sau khi học (`attribution` trong log).
  2. **E046 · Chẩn đoán grounding** (e046_grounding_diag.py (`../../scripts/experiments/sigir/remote/e046_grounding_diag.py`), CPU GPU1, nhãn TRAIN):
    membership theo Subject (tập đúng, precision, recall, **tráo vai**, rỗng) của bank v3 (selector) và bank E040 (SubjectGrounding), theo case và cỡ Subject.
    Thêm phép thử bằng chứng: cosine thô giữa mô tả của Subject (tách theo khuôn dữ liệu) và crop thân/đầu, không công thức hay cue chế tác,
    chọn đúng người được bao nhiêu khi argmax độc lập và khi giải mã chung loại trừ (hai Subject khác người).
    Mục tiêu: xác định *bằng chứng nào* (crop độ phân giải cao? tính loại trừ giữa Subject?) làm selector tốt hơn.
    Sau đó thiết kế **E047: một mô hình membership học được duy nhất** (per-detection, softmax loại trừ trên các Subject và nền,
    nhận bằng chứng text–crop), huấn luyện trên mọi Subject.


  ### E044 · `B-learned` (gán token học chỉ từ loss truy hồi) — KHÔNG ĐẠT (2026-12-09 15:17 UTC)

  So với `B-sent` (cùng GPU2, cùng bank v3): Full 69,61 (**−1,58** [−2,07, −1,04]), Macro 67,62, IND −1,47, GROUP −2,54, DUAL −2,38, REL −0,85 (n.s.).
  Bộ đo gán ngữ nghĩa: probe_role DUAL 52,5 / REL 50,6 (Δ so với `B-sent` có CI chứa 0); **probe_text 42,3** (DUAL 46,0, REL 39,1), *dưới* mức ngẫu nhiên;
  probe_bind IND +5,3 [+3,7, +7,3] (tăng duy nhất có ý nghĩa).
  **Gán token sau khi học** (`e044/B-learned_attribution.txt`): lật theo từng token thay vì theo mệnh đề.
  Ví dụ "Subject 1 is driving the car and Subject 2 …": "car" → Subject 2 (0,99), ẩn khỏi Subject 1 (0,01).
  **Diễn giải.**
  (1) Loss truy hồi một mình là tín hiệu quá yếu để học gán token có nghĩa. Mô hình tìm được một cách gán "có ích cho điểm" nhưng sai ngữ nghĩa.
  (2) INDIVIDUAL cũng giảm dù view của query một Subject *trùng hệt* `B-sent` (vector câu). Thiệt hại lan qua các thành phần dùng chung (φ, ρ, bộ đọc điều kiện)
      khi chúng được huấn luyện cùng view hai Subject nhiễu.
  **Theo chỉ đạo, không đổi giao thức:** `B-learned-cf` (thêm câu đổi vai TRAIN), E045 (câu select giám sát gán) và `B-sgts` chạy tiếp như đã đăng ký.
  Đây đúng là các phép thử cho giả thuyết "thiếu tín hiệu giám sát gán".

  ### E046 · Kết quả chẩn đoán grounding (2026-12-09 15:38 UTC) `e046/e046_grounding.json`

  Nhãn TRAIN, chỉ chấm (không fit). Mỗi Subject của mỗi query TRAIN có mọi danh tính khớp được với một detection.
  Đối chiếu tập thành viên dự đoán với tập chú thích. Lưu ý: selector v3 được huấn luyện trên TRAIN, nên số của v3 là **trong mẫu** (lạc quan).

  | case · cỡ Subject | n | v3 tập đúng | v3 tráo vai | v3 rỗng | E040 tập đúng | E040 precision / recall | E040 tráo vai | E040 rỗng |
  |---|---|---|---|---|---|---|---|---|
  | INDIVIDUAL · 1 | 3340 | **0,880** | 0 | 0 | 0,329 | 0,58 / 0,96 | 0 | 0,005 |
  | GROUP · 2–3 | 374 | 0,281 | 0 | 0,005 | **0,388** | 0,72 / 0,92 | 0 | 0,005 |
  | GROUP · 4+ | 41 | 0,171 | 0 | 0,024 | **0,220** | 0,74 / 0,76 | 0 | 0,024 |
  | DUAL · 1 | 724 | **0,927** | 0,012 | 0,003 | 0,050 | 0,20 / 0,47 | **0,41** | **0,45** |
  | RELATIONAL · 1 | 864 | **0,905** | 0,017 | 0,004 | 0,036 | 0,19 / 0,46 | **0,41** | **0,46** |

  Phép thử bằng chứng (Subject một người): cosine thô giữa mô tả của Subject và crop (0,8 thân + 0,2 đầu), không học, không cue.
  - argmax độc lập đúng IND 0,811, DUAL 0,819, REL 0,801;
  - giải mã chung loại trừ: DUAL **0,846**, REL **0,828** (+2,6 / +2,7);
  - v3 (thêm cue vị trí bóc bằng regex, MLP hiệu chỉnh, phần dư song tuyến, học trong mẫu): IND 0,880, DUAL 0,931, REL 0,912.

  **Nguyên nhân.** SubjectGrounding không thua vì bằng chứng thị giác. Nó thua ở hai chỗ:
  (a) **Subject nào**: membership không phân biệt được hai Subject, gần một nửa bị rỗng hoặc tráo vai, vì không dùng mô tả riêng của từng Subject;
  (b) **bao nhiêu người**: mỗi detection được quyết định độc lập với nền, nên gom thừa (INDIVIDUAL precision 0,58).
  Ở Subject nhiều người, chính tính "độc lập, giữ mọi người trên ngưỡng" lại có lợi (recall 0,92), đúng như GROUP +1,56 ở E040.
  Phần có ích của selector gồm: (1) mô tả riêng của từng Subject đối chiếu với crop; (2) tính loại trừ giữa các Subject; (3) cạnh tranh giữa các detection, tức biết số lượng.
  Cue vị trí là phần duy nhất dựa trên luật (regex "second from the left").

  ### E047 · Một cơ chế membership học được cho mọi Subject (ĐĂNG KÝ TRƯỚC, 2026-12-09 15:38 UTC) e047_membership.py (`../../scripts/experiments/sigir/remote/e047_membership.py`)

  **Giả thuyết.** Membership của mọi Subject (một hay nhiều người, một hay hai Subject) là MAP của một mô hình xác suất duy nhất. Nó học trên nhãn TRAIN của mọi Subject,
  gồm bằng chứng mô tả–crop, loại trừ giữa các Subject và một prior số lượng đọc từ mô tả.
  Mô hình này thay route selector, bộ bóc cue regex và việc chia số ít / số nhiều, mà không thua v3 ở Subject một người và hơn v3 ở Subject nhiều người.

  **Mô hình** (một bộ tham số, không phân nhánh):
  - bằng chứng `s_kj = a·cos(t_k, thân_j) + c·cos(t_k, đầu_j) + (A t_k)·(B [thân_j; đầu_j]) + (P [t_k;1])·(Q g_j)`, khởi tạo a, c = 14,4, 3,6 (prior của E022).
    `g_j`: hình học hộp như selector cũ, cộng thứ tự one-hot từ mỗi phía. Từ chỉ vị trí được **học** qua song tuyến văn bản×hình học, không bóc bằng regex.
  - nền: một logit β cho mỗi detection; likelihood membership là softmax loại trừ trên {nền, các Subject}.
  - prior số lượng `log p(n | t_k)`, n ∈ {1..5, 6+}, tuyến tính trên vector mô tả. Số ít / số nhiều do mô hình học, không do luật.
  - giải mã: MAP chính xác `max Σ_k [log p(|M_k| | t_k) + Σ_{j∈M_k}(s_kj − β)]`, các tập loại trừ nhau, mỗi Subject ≥ 1 người.
    Mỗi tổ hợp bin số lượng là một bài toán gán. Đã kiểm tra khớp vét cạn trên 300 ca ngẫu nhiên. Không trần số người: bin 6+ nhận mọi detection có lợi.
  - văn bản: câu select tách theo khuôn dữ liệu (câu duy nhất có phép tách quan sát được). Không đọc câu điều kiện.
  - loss: CE trên từng detection (trung bình theo query), cộng CE của prior số lượng. 15 epoch, AdamW 1e-3, cố định, không dò.
  - TRAIN: dự đoán ngoài fold (5 fold album của e042_lab). VAL: một lần fit trên toàn TRAIN. Không đọc nhãn VAL.

  **Biến thể (ablation ghi trước):** `E047` (đủ), `E047-nocount` (prior phẳng), `E047-nogeo` (bỏ hình học), `E047-cos` (chỉ cosine với a, c, β học được và prior số lượng).

  **Tiêu chí chọn (ghi trước, trên TRAIN ngoài fold, nhãn chỉ để chấm):**
  1. Thước đo chính: tỉ lệ tập đúng trên mọi Subject (micro).
  2. Chọn biến thể **đơn giản nhất** có thước đo chính cách tốt nhất không quá 1 điểm. Thứ tự đơn giản: cos < nogeo < nocount < đủ.
  3. Rào chắn so với v3 (v3 trong mẫu, nên đây là phép so khắt khe với E047):
    - tập đúng ở DUAL·1 và REL·1 không thấp hơn v3 quá 3 điểm;
    - GROUP (2–3, 4+) không thấp hơn E040.
  4. Nếu qua, dựng bank mới bằng membership này (D chạy lại TRAIN và VAL; ảnh tham chiếu phát lại từ shard trên đĩa), rồi chạy `B-sent` trên bank đó.
    So cặp theo query với `B1-sent` (bank v3) bằng ngưỡng §6 cho đơn giản hoá: ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5.
    Nếu đạt, grounding thống nhất E047 thay v3 trong kiến trúc.

  Ghi chú: GPU1 `B1-sent` (bank v3, mọi thành viên, câu toàn phần) Full 71,21, khớp `B-sent` của GPU2 (71,19). Hạ tầng tái lập được giữa hai máy.

  ### r19 · Bỏ trần số người: kết quả (2026-12-09 15:42 UTC, GPU1, bank v3, TRAIN cross-fit)

  `B1-sent`: mọi thành viên tham chiếu, mọi người đích, câu toàn phần. Full 71,21, Macro 69,45, IND 72,24, GROUP 73,20, DUAL 69,82, REL 62,52.
  `B1-cap-s`: cùng arm nhưng giữ trần cũ (4 tham chiếu, 8 người đích). So với `B1-sent`:
  - Full **+0,05** [−0,10, +0,21];
  - GROUP −0,08 [−0,57, +0,36], DUAL −0,41 [−1,02, +0,16], REL +0,32 [−0,25, +0,84].

  **Kết luận.** Trần không mang thông tin. Bỏ trần không tốn điểm và tổng quát hơn, nên **giữ phiên bản không trần** (đúng chỉ đạo "dùng hết số box detect được").
  Hướng "loại bỏ giới hạn số người" (§7) **xong**.

  Phụ chú về E040: bank E040 tắt route selector, nên thành phần A4 của D (độ tin cậy cặp, đọc `eligible` và `selector_confidence`) cũng bị tắt cho mọi query.
  Một phần mức giảm DUAL/REL của E040 có thể đến từ đây, không chỉ từ membership. Kết luận bác bỏ E040 vẫn đứng: E046 cho thấy membership E040 tráo vai 41% và rỗng 45%.
  Bank E047 vì thế giữ nguyên siêu dữ liệu route của v3 và chỉ thay ma trận membership.

  ### r19 · Patch ngữ cảnh bổ sung cho crop: kết quả (2026-12-09 15:59 UTC, GPU1, bank v3)

  `B1-crop+mapctx-s` thêm cosine patch ngữ cảnh (E043, map_ctx, 256) làm kênh thứ tư. So với `B1-sent`:
  - Full **+0,11** [−0,26, +0,48]; GROUP +0,37, DUAL +0,08, REL −0,44 (mọi CI chứa 0);
  - probe_bind và probe_role không đổi.

  **Kết luận.** Patch không thêm thông tin đo được ngoài crop trong lab không trần. Thêm một kênh mà không có lợi thì trái nguyên tắc tinh gọn, nên **không đưa vào kiến trúc**.
  Hướng patch đóng (nhất quán với E039/E043: patch bổ sung yếu, độ phân giải không phải khoảng trống chính).
  Ghi chú hạ tầng: E047 ban đầu mã hoá 7.862 mô tả trên CPU (chậm vì tranh CPU với r19). Đã khởi động lại, mã hoá trên GPU và lưu vector; giao thức không đổi.

  ### E047 · Kết quả: membership học được thống nhất — KHÔNG ĐẠT rào chắn ghi trước (2026-12-09 16:21 UTC) [e047/](outputs/gpu1/e047)

  TRAIN ngoài fold (5 fold album), 5.375 Subject (cùng tập E046). Ô bảng: tập đúng / tỉ lệ tráo vai. v3 là trong mẫu.

  | | micro | IND·1 | GROUP·1 | GROUP·2–3 | GROUP·4+ | DUAL·1 | REL·1 |
  |---|---|---|---|---|---|---|---|
  | v3 (selector + regex + fallback, trong mẫu) | **0,839** | **0,880** | 0,250 | 0,281 | 0,171 | **0,927** / 0,01 | **0,905** / 0,02 |
  | E040 (SubjectGrounding) | 0,246 | 0,329 | 0,050 | 0,388 | **0,220** | 0,050 / 0,41 | 0,036 / 0,41 |
  | E047 (đủ) | 0,796 | 0,838 | 0,400 | 0,350 | 0,122 | 0,849 / 0,03 | 0,830 / 0,03 |
  | E047-nocount | 0,717 | 0,730 | 0,400 | **0,422** | 0,171 | 0,790 / 0,04 | 0,773 / 0,04 |
  | **E047-nogeo** (được chọn theo quy tắc) | 0,799 | 0,837 | 0,400 | 0,404 | 0,146 | 0,826 / 0,03 | 0,846 / 0,02 |
  | E047-cos | 0,769 | 0,813 | 0,250 | 0,211 | 0,000 | 0,849 / 0,02 | 0,832 / 0,03 |

  **Theo tiêu chí ghi trước.**
  - Biến thể tốt nhất có micro 0,799 (`nogeo`). Biến thể đơn giản nhất cách nó không quá 1 điểm là **`E047-nogeo`** (`cos` 0,769 không đủ).
  - Rào chắn DUAL·1 / REL·1 ≥ v3 − 3: **trượt**, ở −10,1 / −5,9.
  - Rào chắn GROUP ≥ E040: 2–3 đạt (0,404 so với 0,388), 4+ **trượt** (0,146 so với 0,220).
  - **Không dựng bank; grounding v3 giữ nguyên trong kiến trúc.** Đã dừng `orch1e`.

  **Điều học được.**
  1. Mô hình xác suất thống nhất **sửa được lỗi gốc của SubjectGrounding**: tráo vai từ 41% xuống 2–3%, Subject rỗng từ 45% xuống 0%, micro từ 0,25 lên 0,80.
    Tính loại trừ cùng mô tả riêng của từng Subject là phần quyết định.
  2. Prior số lượng học từ mô tả có ích cho Subject một người (IND 0,73 → 0,84). Nhưng nó làm Subject đông người bị thiếu thành viên (recall GROUP·4+ 0,49, precision 0,86).
    Số lượng chỉ đọc từ vector câu đóng băng thì không đủ.
  3. **Hình học học từ vector câu không thay được cue regex**: `nogeo` ≈ đủ. Vector câu SigLIP đóng băng không mã hoá tuyến tính "thứ hai từ trái".
    Đây là phần v3 hơn: E046 cho thấy cosine thô 0,81, v3 0,88.
  4. Lưu ý công bằng: v3 được huấn luyện trên chính TRAIN, nên khoảng cách thật có thể nhỏ hơn. Không có phép so v3 ngoài fold, nên kết luận giữ nguyên theo tiêu chí đã ghi.
  **Giới hạn ghi cho bài báo.** Grounding thống nhất bằng một mô hình học được đạt 95% độ chính xác của bộ selector chuyên biệt (0,80 so với 0,84, v3 trong mẫu),
  nhưng còn thua ở Subject một người trong query hai Subject. Lý do là thông tin vị trí trong câu ("bên trái", "thứ hai") cần đọc ở mức token.

  ### E044 · `B-learned-cf` (gán học + âm bản câu đổi vai) — KHÔNG ĐẠT về truy hồi, nhưng binding tăng (2026-12-09 16:27 UTC) `e044/r18b.out.json`

  So với `B-sent` (GPU2, bank v3):
  - Full 69,70 (**−1,49** [−2,00, −0,90]), Macro 67,61; IND −1,31, GROUP −2,81, DUAL −2,12, REL −1,03 (n.s.).
  - **Bộ đo gán ngữ nghĩa tăng rõ so với `B-learned`:**
    - probe_text 66,5 (DUAL 56,3, REL 75,3), so với 42,3;
    - probe_bind DUAL **+5,4** [+1,8, +9,2], REL **+6,4** [+2,5, +10,8], IND +5,2;
    - probe_role DUAL +4,5 [−0,7, +9,9].
  - Gán token vẫn nhiễu ở mức token (ví dụ "driving the car … Subject 2 is sitting": "car" 0,33 | 0,67), dù ranh giới mệnh đề bắt đầu rõ hơn ở vài câu.

  **Diễn giải.** Âm bản đổi vai dạy mô hình *nhạy với gán đúng*: các bộ đo binding tăng có ý nghĩa. Nhưng cái giá là truy hồi giảm khoảng 1,5 ở mọi case,
  nên chưa có cách gán vừa đúng ngữ nghĩa vừa giữ điểm. E045 (câu select giám sát trực tiếp gán) là phép thử còn lại của giả thuyết "thiếu giám sát gán".

  ### Chỉ đạo (2026-12-09 16:32 UTC): chưa đóng grounding thống nhất

  > "E047 đã sửa được phần lớn lỗi của E040 nhưng còn hai hạn chế: dự đoán số lượng thành viên chỉ từ văn bản và khả năng đọc thông tin vị trí từ vector câu đóng băng.
  > Hãy nghiên cứu cơ chế membership thống nhất có điều kiện trên cả văn bản và tập người trong ảnh tham chiếu. Kiểm tra lại tính công bằng của đối chứng v3 …
  > không quay lại regex, không thêm nhánh theo số lượng Subject. Đề xuất thiết kế và đối chứng trước khi chạy tiếp."

  ### Kiểm tra công bằng v3 trong mẫu so với E047 ngoài fold (2026-12-09 16:32 UTC) [e047/fair.json](outputs/gpu1/e047/fair.json) (e047_fair.py (`../../scripts/experiments/sigir/remote/e047_fair.py`))

  Selector v3 được fit trên mọi Subject một người của TRAIN, *trừ* các album có `sha256(album) % 5 == 0`. Cấu hình checkpoint ghi `holdout_album_modulus: 5`.
  Các album này chỉ dùng để chọn epoch và offset NULL. Trên đó v3 là **ngoài mẫu**: phép so công bằng.

  | tập đúng | v3 album giữ lại (ngoài mẫu) | v3 album được fit | E047 album giữ lại | E047-nogeo album giữ lại |
  |---|---|---|---|---|
  | micro (n = 1.048 / 4.327) | **0,838** | 0,839 | 0,798 | 0,799 |
  | IND·1 (671) | 0,867 | 0,883 | 0,835 | 0,833 |
  | GROUP·2–3 (65) | 0,292 | 0,278 | 0,323 | 0,369 |
  | DUAL·1 (119) | 0,916 | 0,929 | 0,840 | 0,824 |
  | REL·1 (186) | 0,898 | 0,907 | 0,828 | 0,833 |

  **Kết luận.** Lợi thế trong mẫu của v3 chỉ khoảng 1–1,5 điểm (micro 0,838 so với 0,839).
  **Khoảng cách E047 so với v3 là thật**: khoảng −4 micro, −7 đến −9 ở DUAL·1 / REL·1. Quyết định "không dựng bank" ở E047 đứng vững trên phép so công bằng.

  ### Chẩn đoán phần còn thiếu (chỉ đo; danh sách từ dưới đây chỉ dùng để *phân nhóm* lỗi, không vào mô hình)

  | Subject một người, tập đúng | v3 | E047 | Δ |
  |---|---|---|---|
  | IND, mô tả không có từ vị trí (n = 2.216) | 0,889 | 0,880 | −0,9 |
  | IND, mô tả có từ vị trí (left / second / middle …, n = 1.124) | 0,862 | **0,757** | **−10,5** |
  | DUAL+REL, không có từ vị trí (801) | 0,924 | 0,858 | −6,6 |
  | DUAL+REL, có từ vị trí (787) | 0,906 | 0,820 | −8,6 |
  | DUAL+REL, mô tả chỉ nói về bản thân (701) | 0,913 | 0,872 | −4,1 |
  | DUAL+REL, mô tả nhắc tới người khác (holding / next to / with …, 887) | 0,917 | **0,813** | **−10,4** |

  Loại lỗi ở DUAL+REL (Subject một người): E047 *chọn sai một người* 13,2% (v3 6,6%), lấy người của Subject kia 2,6% (v3 1,3%), thừa người 0,3%.
  **Ba nguyên nhân, cả ba đều là thiếu điều kiện theo tập người:**
  1. **Ngôn ngữ vị trí** ("người thứ hai từ trái") là quan hệ của người j *với những người khác trong ảnh*. Vector câu gộp không đọc được (IND −10,5).
  2. **Mô tả nhắc tới người khác** ("người đàn ông bế em bé"): bằng chứng của phần "em bé" nằm ở *người bên cạnh*, không ở crop của j (−10,4).
  3. **Phân biệt trong tập**: E047 học hiệu chỉnh tuyệt đối với nền (CE từng detection), còn selector học *so sánh giữa các ứng viên* (softmax trên detection).
    Lỗi "chọn sai một người" cho thấy E047 thiếu tính cạnh tranh tương đối.
  Số lượng (hạn chế người dùng nêu) chỉ đáng kể ở GROUP: recall 4+ 0,49.

  ### E050 · Membership có điều kiện trên văn bản **và tập người** (ĐỀ XUẤT, chờ duyệt, chưa chạy)

  Giữ khung xác suất của E047: bằng chứng `s_kj` → giải mã MAP chính xác, loại trừ, mỗi Subject ≥ 1 người, cùng một công thức cho 1 hay 2 Subject và 1 hay nhiều người.
  Thay đổi bốn chỗ, mỗi chỗ nhắm một nguyên nhân đã đo:
  - **(a) Đọc vị trí ở mức token, tương đối với tập** (thay hình học từ vector câu):
    `s_pos(k, j) = Σ_i α_ki (G h_ki) · g_j`, với `α_ki = softmax_i(v · h_ki)`.
    - `h_ki` là trạng thái token *đóng băng* của tháp văn bản SigLIP 2 (cùng backbone, không thêm mô hình).
    - `g_j` là hình học của j *trong tập người của ảnh*: thứ hạng từ trái / phải, vị trí chuẩn hoá, cỡ tương đối.
    - Mô hình tự học token nào nói về vị trí. Không regex.
  - **(b) Người ngữ cảnh ẩn** cho mô tả nhắc tới người khác:
    `s_ctx(k, j) = γ(t_k) · log Σ_{j'≠j} π(j' | j) exp(c(t_k, j'))`.
    - Phần còn lại của mô tả có thể được giải thích bởi một người j' gần j.
    - `π` là nhân không gian học từ hình học tương đối (j' so với j). `c` là cùng phép đọc mô tả–crop.
    - Cổng `γ(t_k) = σ(w · t_k)` do văn bản quyết định (mô tả có nhắc người khác hay không), khởi tạo ≈ 0, nên bắt đầu đúng tại E047.
  - **(c) Loss cạnh tranh trong tập (đa dương)**: thêm `−(1/|M_k|) Σ_{j∈M_k} log [exp s_kj / (exp s_kj + Σ_{j'∉M_k} exp s_kj')]`.
    Mỗi thành viên phải thắng mọi người không thuộc Subject. Cùng một dạng cho Subject một người hay nhiều người: với |M| = 1 nó là softmax của selector, với |M| > 1 là contrastive đa dương.
  - **(d) Số lượng có điều kiện trên tập**: `p(n | t_k, tập) = softmax_n(w_n · t_k + θ_n · q_k)`.
    - `q_k` là các điểm đã sắp xếp của Subject k so với điểm cao nhất (bao nhiêu người khớp gần bằng người khớp nhất), thêm log số người trong ảnh.
    - Đây là ước lượng số lượng từ bằng chứng xếp hạng, không chỉ từ câu.

  **Đối chứng và tiêu chí (ghi trước):**
  - Cùng 5 fold album, dự đoán ngoài fold. Báo cáo trên toàn TRAIN và **trên album giữ lại của v3** (phép so công bằng).
  - Arm (thêm dần): `E050-c` (E047 + loss cạnh tranh), `E050-ca` (+ vị trí mức token), `E050-cab` (+ người ngữ cảnh), `E050` (+ số lượng theo tập).
    Đối chứng: E047, v3, E040. Riêng phần (b): bản xáo trộn `π` (người ngữ cảnh lấy ngẫu nhiên) để chứng minh lợi ích đến từ đúng người bên cạnh.
  - Chọn: biến thể đơn giản nhất cách micro tốt nhất không quá 1 điểm.
  - Rào chắn trên album giữ lại của v3: micro ≥ v3 − 1; DUAL·1 và REL·1 ≥ v3 − 3; IND·1 ≥ v3 − 2. GROUP (toàn TRAIN, n nhỏ) ≥ E040.
  - Qua rào chắn thì dựng bank và chạy `E-sent` so với `B1-sent` theo ngưỡng §6 (chuỗi `orch1e` đã viết sẵn).
  - Diễn giải: trọng số token α (mô hình có tự tìm ra "left / second"?), cổng γ theo loại mô tả, kiểm tra lại bảng phân nhóm lỗi ở trên.

  ## 8. Chỉ đạo (2026-12-09 16:25 UTC): Person-conditioned Global Visual Attention trên patch token SigLIP 2

  > "Mở rộng khả năng quan sát toàn ảnh mà vẫn bảo đảm đánh giá đúng điều kiện trên đúng người … không phân nhánh theo case, không heuristic,
  > không thêm backbone … chứng minh khả năng quan sát toàn ảnh có ràng buộc danh tính."

  ### Bài học từ các thí nghiệm patch / toàn cảnh trước (để không lặp lại)

  | thí nghiệm | điều đã thử | kết quả | bài học cho thiết kế |
  |---|---|---|---|
  | E031 | vùng bao cặp người (union crop) cho REL | không vượt toàn ảnh (VAL 0,852 so với 0,867) | bằng chứng quan hệ cần ngữ cảnh rộng hơn hộp cặp người; vùng cố định không đủ |
  | E032/E033 | câu ↔ vector toàn ảnh + bộ đọc học được | **+0,9 đến +1,0 Full**, ổn định 3 seed; REL +1,2–1,4; DUAL −0,4 đến −1,3 | toàn cảnh có thông tin thật, nhưng **không gắn với người** và làm loãng binding DUAL |
  | E039 | patch gộp trong hộp (`avg`, `map` qua đầu MAP) | `map` ≈ crop zero-shot; `avg` ≈ ngẫu nhiên | token trước pooling chưa căn chỉnh với text; phải đi qua đầu MAP |
  | E043 | mở rộng hộp cố định ×1,5 (`map_ctx`), mặt nạ sắc/lõi | ngữ cảnh giúp GROUP/IND/REL, **hại DUAL** (−5,1 VAL; vai DUAL ,784 → ,710) | phạm vi ngữ cảnh *cố định* đánh đổi binding lấy ngữ cảnh |
  | r19 | `map_ctx` làm kênh φ thứ tư (có học) | +0,11 [−0,26, +0,48], n.s. | thêm ngữ cảnh cố định không đem lại gì khi đã có crop |
  | E044 | gán (token) học chỉ từ loss truy hồi | Full −1,58; gán sai ngữ nghĩa | attention nhiều tự do mà chỉ có tín hiệu truy hồi thì học ra cách gán sai: cần ít tham số, khởi tạo đúng, có đối chứng |

  **Kết luận rút ra.** Bằng chứng toàn ảnh có ích (E033) nhưng không gắn người. Ngữ cảnh cố định quanh người thì vừa giúp vừa hại tuỳ điều kiện (E043), và không thêm gì khi đã học (r19).
  Khe hở chưa thử: **phạm vi và vị trí quan sát do chính điều kiện quyết định, neo vào người đã gán danh tính.**

  ### Đề xuất: Identity-Anchored Evidence Attention (một dạng cụ thể của Person-conditioned Global Attention)

  Ký hiệu: ảnh ứng viên I có patch token đóng băng `x_p` (SigLIP 2, P = 256); người j có hộp `B_j`; Subject k có vector điều kiện `t_k`.
  - **Vector patch đã căn chỉnh với text (không thêm backbone).** `u_p = h_p + MLP(LN(h_p))`, `h_p = out_proj(v_proj(x_p))`.
    Đây đúng là đầu ra của đầu attention-pooling (MAP) đã huấn luyện sẵn của SigLIP 2 khi attention chỉ giữ một patch (đã kiểm: sai số 1,9e−6).
  - **Attention bằng chứng neo vào người j, do điều kiện k điều khiển:**
    `ℓ_kj(p) = Σ_m α_m(t_k) ψ_m(ξ_j(p)) + Σ_m β_m(t_k) ψ̄_m(p; partner) + τ ⟨W t_k, u_p⟩`, rồi `a_kj = softmax_p ℓ_kj`, `e_kj = Σ_p a_kj(p) u_p`.
    - `ξ_j(p)`: toạ độ patch *tương đối với hộp của j*, chuẩn hoá theo cỡ hộp. `ψ_m`: một cơ sở nhỏ cố định (vài hàm Gauss trên lưới toạ độ tương đối, gồm cả "trong hộp").
    - `α(t) = A t`: **điều kiện quyết định nhìn ở đâu so với người**: "cầm" thì gần tay, "ngồi trên ghế" thì phía dưới, "đứng trước toà nhà" thì rộng.
    - partner: toạ độ tương đối với người đã gán cho Subject kia (kỳ vọng theo hậu nghiệm danh tính). Query một Subject có tập partner rỗng, cùng công thức, **không nhánh theo case**.
      Vai có hướng: Subject 1 neo ở j₁, partner j₂; đổi vai thì đổi neo.
    - `τ⟨W t_k, u_p⟩`: độ hợp giữa điều kiện và patch (hạng thấp), cho phép tìm bằng chứng ở chỗ prior chưa biết trước.
  - **Dùng trong φ.** `e_kj` được đọc bằng *cùng* bộ đọc như crop, thành kênh thứ tư của φ(r, j). Phép ∃j (max) ghép danh tính của j với bằng chứng neo ở j.
  - **Khởi tạo.** α đặt để prior ≈ mặt nạ hộp (tức `map` của E039, ≈ crop); β = 0, τ = 0. Mô hình bắt đầu đúng ở điểm đã biết là an toàn, phần học chỉ nắn lại.
  - **Vì sao là quan sát toàn ảnh có ràng buộc danh tính.** Vector toàn ảnh (E032) là trường hợp riêng khi prior đồng đều. Crop là trường hợp riêng khi prior bằng hộp.
    Mô hình học *vị trí giữa hai cực đó cho từng điều kiện*, và mọi bằng chứng là hàm của người neo j. Điều này **đo được**: dời neo sang người khác thì `e_kj` đổi.
    Vector toàn ảnh thì bất biến theo cấu tạo.

  ### Đánh giá novelty (trung thực)
  - Đã có:
    - attention ngữ cảnh lấy người làm trung tâm trong phát hiện HOI (iCAN, 2018); bản đồ / điểm tương tác không gian trong HOI;
    - tập trung vùng trong CLIP (Alpha-CLIP, visual prompting bằng mặt nạ / vòng đỏ);
    - đặc trưng dày theo đường value của đầu pooling (MaskCLIP).
  - Mới (mức vừa phải):
    1. bài toán *truy hồi* tham chiếu: bằng chứng điều kiện là biến ẩn về vị trí, neo vào người đã nối danh tính *xuyên ảnh*, prior do văn bản điều khiển, cả tự thân lẫn partner có hướng;
    2. hợp nhất crop ↔ toàn ảnh thành hai cực của cùng một attention, nên đo được "đã nhìn bao xa" cho từng điều kiện;
    3. bộ đo neo (anchor) như bằng chứng trực tiếp của binding cho bằng chứng toàn ảnh.
  - Đủ cho SIGIR **chỉ khi** thấy được bằng chứng toàn ảnh có ràng buộc (vượt đối chứng neo xáo trộn) và DUAL/REL tăng. Nếu chỉ ngang E033 thì đóng góp mỏng.

  ### Rủi ro
  - R1 **sụp về toàn cảnh** (prior đồng đều): thành E032, có điểm nhưng không gắn người. Đo bằng phép thử neo và khối lượng attention trong hộp, ở partner và ở chỗ khác.
  - R2 **sụp về hộp**: thành crop, không lợi gì (như r19).
  - R3 **tín hiệu học yếu** (bài học E044): ít tham số, khởi tạo ở điểm an toàn, cơ sở diễn giải được.
  - R4 **phép gộp tuyến tính** `Σ a u_p` có thể không căn chỉnh bằng đầu MAP: E048a đo `lin_g` so với `map_g`.
  - R5 **ngữ cảnh làm mờ "ai làm"** ở DUAL (E043): theo dõi probe_role DUAL.
  - R6 **chi phí**: `u_p` của 22.643 ảnh là 8,9 GB fp16 (PCA 256 chiều thì khoảng 3 GB), gom theo batch. Không cần backbone mới, không chạy lại tháp ảnh lúc huấn luyện.

  ### E048a · Chẩn đoán zero-shot trước khi xây mô hình học (ĐANG CHẠY, GPU1) e048_extract.py (`../../scripts/experiments/sigir/remote/e048_extract.py`), e048_diag.py (`../../scripts/experiments/sigir/remote/e048_diag.py`)

  - Biến thể cho mỗi người: `map_g` với hộp nở g ∈ {1; 1,5; 2; 3}, `global` (vector toàn ảnh, giống nhau cho mọi người), `lin_g` (gộp tuyến tính `u_p`, g ∈ {1; 1,5; 3}), so với crop.
  - Đo: AUC F/C; phép thử vai; **phép thử neo** (điểm giảm không khi dời neo sang người khác cùng ảnh; global = 0,5 theo cấu tạo);
    **headroom thích ứng chia đôi** (chọn biến thể trên nửa ứng viên, chấm trên nửa còn lại, so với biến thể cố định tốt nhất).

  **Cổng (ghi trước).**
  - G1 ngữ cảnh có ích: có `map_g>1` hoặc `global` vượt `map_g1` ≥ 0,01 AUC ở ít nhất một case, cùng dấu trên TRAIN và VAL.
  - G2 có đánh đổi binding: phép thử neo hoặc vai giảm khi g tăng.
  - G3 có headroom thích ứng: thích ứng − cố định tốt nhất > 0 với CI không chứa 0 ở ít nhất một case trên TRAIN (VAL cùng dấu).
  - G4 đường tuyến tính khả thi: `lin_g1` cách `map_g1` không quá 0,02 AUC trung bình. Nếu không, E049 dùng đầu MAP có bias (lưu V, đắt hơn).
  - **Xây E049 (mô hình học) nếu G1 và (G2 hoặc G3).** Nếu không, ghi giới hạn: bằng chứng toàn ảnh trong SigLIP 2 đóng băng hoặc không gắn người, hoặc không thích ứng theo điều kiện.

  ### E049 · Thiết kế đối chứng cho mô hình học (ghi trước; chỉ chạy nếu E048a qua cổng)
  Lab e042 (không trần), bank v3, câu toàn phần, TRAIN cross-fit, so cặp theo album.
  - Đối chứng: `base` = `B1-sent`; `C-fixed` = + `map_ctx` (đã có, r19); `C-global` = + vector toàn ảnh không neo (cùng bộ đọc).
  - Ablation: `PGA-self` (prior tự thân học, không affinity, không partner); `PGA` (đủ); `PGA-shuffled` (neo vào người ngẫu nhiên khác cùng ảnh khi huấn luyện và chấm; đối chứng ràng buộc danh tính).
  - **Tiêu chí:**
    - `PGA` > `base` (Full, CI không chứa 0);
    - `PGA` ≥ `C-global` − 0,3;
    - **`PGA` > `PGA-shuffled` (CI không chứa 0)**;
    - DUAL hoặc REL tăng có ý nghĩa so với `base`;
    - probe_role DUAL ≥ `base` − 2.
    - Nếu `PGA-self` cách `PGA` không quá 0,5 thì chọn `PGA-self` (đơn giản hơn).
    - Đạt thì khóa và đọc canonical VAL một lần.
  - Diễn giải: khối lượng attention (trong hộp / partner / nơi khác) theo case; ví dụ attention cho vài điều kiện (hình cho bài báo).

  ### E048a · Kết quả: phạm vi ngữ cảnh và binding danh tính (zero-shot, 2026-12-09 16:39 UTC) `e048/e048a.json`

  AUC F/C (TRAIN / VAL). Dùng view Subject đóng băng; người gán theo danh tính dự đoán.

  | | crop | map ×1 | ×1,5 | ×2 | **×3 (neo người)** | global (không neo) | lin ×1 |
  |---|---|---|---|---|---|---|---|
  | INDIVIDUAL | ,875 / ,894 | ,878 / ,893 | ,888 / ,903 | ,896 / ,909 | ,905 / ,921 | **,918 / ,931** | ,847 / ,867 |
  | GROUP | ,828 / ,798 | ,825 / ,758 | ,872 / ,817 | ,892 / ,851 | ,908 / ,863 | **,909 / ,894** | ,756 / ,719 |
  | DUAL | **,853 / ,870** | ,831 / ,805 | ,833 / ,819 | ,826 / ,805 | ,820 / ,816 | ,827 / ,821 | ,798 / ,813 |
  | RELATIONAL | ,754 / ,745 | ,762 / ,743 | ,775 / ,755 | ,781 / ,783 | ,799 / ,804 | **,822 / ,805** | ,719 / ,735 |
  | **phép thử vai DUAL** | **,780 / ,776** | ,766 / ,765 | ,715 / ,738 | ,692 / ,735 | ,590 / ,627 | ,489 / ,488 | ,726 / ,753 |
  | phép thử vai REL | ,511 / ,558 | ,551 / ,488 | ,468 / ,488 | ,499 / ,499 | ,473 / ,536 | ,492 / ,458 | ,560 / ,518 |
  | **phép thử neo IND** | ,624 / ,657 | ,597 / ,660 | ,617 / ,669 | ,625 / ,686 | ,623 / ,677 | ,500 / ,500 | ,553 / ,599 |
  | **phép thử neo REL** | ,519 / ,416 | ,570 / ,499 | ,620 / ,587 | ,610 / ,637 | **,626 / ,534** | ,500 / ,500 | ,563 / ,510 |
  | phép thử neo DUAL | ,673 / ,682 | ,660 / ,616 | ,663 / ,657 | ,670 / ,656 | ,624 / ,596 | ,500 / ,500 | ,629 / ,624 |

  Headroom thích ứng chia đôi (thích ứng − cố định tốt nhất, TRAIN):
  - IND −0,010 [−0,017, −0,003], GROUP −0,033 (tốt nhất cố định là global);
  - DUAL +0,018 [−0,023, +0,055], REL +0,025 [−0,007, +0,057];
  - VAL cùng dấu.

  **Theo cổng ghi trước.**
  - G1 (ngữ cảnh có ích) **đạt**: ×3 và global vượt ×1 ở IND, GROUP, REL trên cả TRAIN và VAL.
  - G2 (đánh đổi binding) **đạt**: phép thử vai DUAL giảm đơn điệu 0,77 → 0,59 (×3) → 0,49 (global); neo DUAL giảm ở ×3.
  - G3 (headroom thích ứng theo query) **không đạt**: DUAL/REL dương nhưng CI chứa 0, IND/GROUP âm. Ước lượng chia đôi theo từng query rất nhiễu.
  - G4 (gộp tuyến tính) **không đạt**: `lin ×1` kém `map ×1` khoảng 0,044 AUC. Phải dùng chính đầu MAP với bias.
  - Quy tắc "G1 và (G2 hoặc G3)" **đạt, nên xây E049**, theo đường đầu MAP.

  **Phát hiện chính (cho bài báo).**
  1. **Cửa sổ nhìn rộng neo vào người** (×3) lấy được gần hết thông tin của toàn ảnh: IND ,905 so với ,918; GROUP ,908 so với ,909; REL ,799 so với ,822.
    Đồng thời nó **vẫn gắn với người**: phép thử neo IND ,62, REL ,63, so với ,50 của global theo cấu tạo.
    Ở REL, neo rộng còn phân biệt người đúng *tốt hơn* crop (,626 so với ,519): ngữ cảnh quanh đúng người mang bằng chứng quan hệ.
    Đây là bằng chứng trực tiếp đầu tiên cho "quan sát toàn ảnh có ràng buộc danh tính".
  2. **DUAL là ngoại lệ**: ngữ cảnh làm hại cả AUC (crop tốt nhất) lẫn vai (,78 → ,59). Điều kiện DUAL đặc thù từng người nên cần nhìn hẹp.
    **Phạm vi tốt nhất phụ thuộc vào loại điều kiện**: hẹp cho hành động riêng của từng người, rộng cho cảnh và quan hệ.
    Đó là lý do cần prior do văn bản điều khiển, thay vì một cửa sổ cố định (r19 đã cho thấy cố định ×1,5 không đem lại gì).
  3. Phép thử vai REL ≈ 0,5 ở mọi phạm vi: không cửa sổ cố định nào đọc được vai có hướng. Cần neo partner.

  **Điều chỉnh thiết kế E049 theo G4.**
  Attention liên tục trên từng patch cần lưu V của mọi patch (8,9 GB) và tính rất nặng ở mỗi bước. Thay vào đó dùng **prior rời rạc hoá trên các vùng neo**:
  `e_kj = Σ_m softmax_m(A t_k) · z_jm`.
  - `z_jm` là đầu ra *chính xác* của đầu MAP với bias của vùng m neo vào j: ×1, ×1,5, ×2, ×3; thêm global làm vùng không neo, và vùng hợp với partner cho query hai Subject.
  - Đây là phiên bản rời rạc của prior không gian `π(p | B_j; t_k)` ở §8.
  - Trọng số vùng do văn bản quyết định. Không nhánh theo case.
  - Đọc trực tiếp được: khối lượng đặt vào global (không neo) so với các vùng neo.
  - Đối chứng giữ nguyên như §8 (`base`, `C-global`, `PGA-self`, `PGA-shuffled`).

  ### E050 v1 · Kết quả trung gian và lỗi điều kiện hoá đầu vào (2026-12-09 17:40 UTC) [e050/](outputs/gpu1/e050)

  TRAIN ngoài fold, tập đúng (toàn TRAIN | album v3 không fit):
  - **`E050-c`** (E047-nogeo + loss cạnh tranh trong tập): **0,809 | 0,822** (E047-nogeo 0,799 | 0,799; v3 ngoài mẫu 0,838).
    Album giữ lại: IND·1 0,853, DUAL·1 0,857, REL·1 0,860, GROUP·2–3 0,400; recall GROUP·4+ 0,50 → 0,57.
    **Loss cạnh tranh có ích ở mọi case.**
  - `E050-ca` (+ đọc vị trí mức token) **0,737 | 0,754**; `E050` 0,743 | 0,762; `E050-cab-shuf` 0,731 | 0,751. Tráo vai 0,007 → 0,026.
  **Chẩn đoán.** Trạng thái token đóng băng có chuẩn khoảng 20 (trung vị 18,8; có chiều lên tới 17), trong khi mọi vector văn bản khác được chuẩn hoá về 1.
  Bộ đọc token vì thế học với bước hiệu dụng gấp khoảng 20 lần phần còn lại. Đây là **lỗi điều kiện hoá đầu vào của cài đặt**, không phải phép thử công bằng cho giả thuyết.
  Kết quả v1 được giữ nguyên, và quyết định ghi trước của v1 vẫn được tính.
  **E050 v2 (đăng ký trước khi có kết quả):** cùng thiết kế, cùng tiêu chí, cùng quy tắc chọn trên tập {`E050-c`, `E050v2-ca`, `E050v2-cab`, `E050v2`}.
  Thay đổi duy nhất: vector token chuẩn hoá về độ dài 1. Đối chứng `E050v2-cab-shuf`. Chạy song song trên CPU GPU2.

  ### E049 · `C-global` (2026-12-09 17:40 UTC, r22)
  Vector toàn ảnh không neo làm kênh φ thứ tư (cùng bộ đọc). So với `B1-sent`:
  - Full **+0,42** [−0,21, +1,00] (n.s.);
  - GROUP **+1,78** [+0,08, +3,27], IND +0,63, DUAL −1,09, REL −1,26 (n.s.);
  - probe_role DUAL 50,1.
  Đúng như E033 và E048a: toàn ảnh không neo giúp GROUP nhưng hại DUAL/REL. Đây là đối chứng "toàn cảnh không gắn người" cho `PGA-self`.

  ### E045 · `B-learned-cf-sel` — KHÔNG ĐẠT (2026-12-09 17:40 UTC, GPU2)
  So với `B-sent`: Full **−1,62** [−2,11, −1,09]. So với `B-learned-cf`: −0,14 (n.s.).
  probe_role DUAL 63,2 (cf 54,8; `B-sent` 50,3); probe_text 67,0 (≈ cf). probe_bind DUAL 67,1, REL 63,8.
  Gán token trên câu điều kiện **sai ngữ nghĩa theo cách mới**: gần như mọi token, kể cả "Subject 1 is driving the car", nghiêng về Subject 2 (0,96).
  Giám sát từ câu select ("Identify Subject 1 as …") **không chuyển** sang câu điều kiện: hai loại câu khác miền, nên bộ gán học được trên câu select không đọc đúng câu điều kiện.
  Phép thử vai tăng nhưng truy hồi không hồi phục. `B-learned-sel` và `B-sgts` vẫn chạy tiếp theo đăng ký.

  ### E050 · Quyết định v1 và v2 — KHÔNG ĐẠT rào chắn; phát hiện: người ngữ cảnh có tác dụng nhân quả (2026-12-09 18:06 UTC) [e050/decision.json](outputs/gpu1/e050/decision.json), [e050/decision-v2.json](outputs/gpu1/e050/decision-v2.json)

  | biến thể | micro TRAIN | micro album giữ lại | IND·1 | DUAL·1 | REL·1 | GROUP·2–3 | GROUP·4+ |
  |---|---|---|---|---|---|---|---|
  | v3 (ngoài mẫu, album giữ lại) | – | 0,838 | 0,867 | 0,916 | 0,898 | 0,292 | – |
  | E047-nogeo | 0,799 | 0,799 | 0,833 | 0,824 | 0,833 | 0,404 | 0,146 |
  | `E050-c` | 0.809 | 0.822 | 0.853 | 0.857 | 0.860 | 0.409 | 0.171 |
  | `E050v2-ca` | 0.806 | 0.813 | 0.857 | 0.781 | 0.866 | 0.398 | 0.195 |
  | `E050v2-cab` | 0.819 | 0.827 | 0.867 | 0.849 | 0.871 | 0.380 | 0.171 |
  | `E050v2` | 0.818 | 0.824 | 0.857 | 0.832 | 0.882 | 0.447 | 0.146 |
  | `E050v2-cab-shuf` | 0.809 | 0.821 | 0.860 | 0.815 | 0.871 | 0.398 | 0.195 |

  (IND·1, DUAL·1, REL·1 tính trên album giữ lại; GROUP tính trên toàn TRAIN.)

  **Quyết định v1:** chọn `E050-c`; trượt micro (0,822 so với 0,828), DUAL·1, REL·1 (0,860 so với 0,868) và GROUP·4+.
  **Quyết định v2:** micro tốt nhất 0,8192 (`E050v2-cab`). `E050-c` (0,8091) lỡ cửa sổ 1 điểm chỉ 0,0001, nên chọn `E050v2-cab`.
  Nó trượt micro album giữ lại (0,8273 so với 0,8278), DUAL·1 (0,849 so với 0,886) và GROUP (2–3: 0,380 so với 0,388; 4+: 0,171 so với 0,220). REL·1 và IND·1 đạt.
  **Theo giao thức: không dựng bank; grounding v3 giữ nguyên.** Không nới tiêu chí sau khi thấy kết quả.

  **Điều học được (khoa học):**
  1. **Loss cạnh tranh trong tập** có ích rõ: +1,0 micro TRAIN, +2,3 album giữ lại, DUAL·1/REL·1 +3.
  2. **Đọc vị trí mức token: không có ích** dù đã sửa thang đo (v2-ca 0,806 so với c 0,809). Từ trạng thái token đóng băng, bộ đọc tuyến tính không học được "thứ hai từ trái".
    Phần v3 hơn ở IND có từ vị trí đến từ cue phân tích cú pháp. Đọc được điều đó bằng học thì cần mô hình ngôn ngữ mạnh hơn (giới hạn ghi cho bài).
  3. **Người ngữ cảnh ẩn có tác dụng nhân quả**: `v2-cab` hơn `v2-ca` +1,4; đối chứng xáo trộn `v2-cab-shuf` mất −1,0 (0,810 so với 0,819).
    Lợi ích đến từ *đúng người bên cạnh*, không từ việc thêm tham số. REL·1 vượt rào chắn (0,871).
  4. **Số lượng theo tập** (`E050v2` so với `v2-cab`): không thêm (0,818 so với 0,819); GROUP·4+ vẫn 0,17.
  5. **DUAL·1 vẫn là khoảng cách lớn nhất** (0,849 so với 0,916). Lỗi chủ yếu là chọn sai một người trong query hai Subject. Nguyên nhân chưa giải thích.

  ### E049 · `PGA-self`: hỗn hợp vùng **sụp về toàn ảnh** (rủi ro R1) (2026-12-09 18:06 UTC, r22)
  Trọng số vùng học được gần như giống nhau ở mọi case: global khoảng 0,71–0,74, ×1 khoảng 0,10–0,13, ×3 khoảng 0,09. Văn bản không làm trọng số khác nhau theo case.
  So với `B1-sent`: Full +0,27 [−0,33, +0,80] (n.s.). So với `C-global`: Full −0,15, DUAL +0,95 (n.s.), **probe_bind DUAL +2,7 [+0,02, +5,7]**.
  Theo tiêu chí ghi trước (`PGA` > `base` với CI không chứa 0): **không đạt** ở arm này. Chờ `PGA-anch` (không có lựa chọn global) và `PGA-shuf`.
  Diễn giải sơ bộ: với view là câu toàn phần (`B-sent`), tín hiệu học không đủ để prior theo văn bản phân biệt phạm vi. Mô hình chọn nghiệm dễ là toàn ảnh, đúng như rủi ro R1 đã ghi.

  ### Phân tích nguyên nhân tiếp (2026-12-09 18:45 UTC): người ngoài cuộc, và thành phần nào làm v3 tốt hơn

  **Lỗi của E050v2-cab ở Subject một người DUAL/REL** ([e050/dual_diag.json](outputs/gpu1/e050/dual_diag.json), toàn TRAIN):
  - chọn detection không chú thích 5,3%, người thứ ba có chú thích 4,9%, người của Subject kia 1,5%;
  - người chọn nhầm có cỡ tương đương người đúng (log tỉ lệ diện tích 0,05) và hiếm khi chồng lên người đúng (IoU trung vị 0,15).
  Độ chính xác theo số người trong ảnh (E050 | v3):

  | số người | 2 | 3–4 | 5–8 | 9+ |
  |---|---|---|---|---|
  | E050v2-cab | 0,971 | **0,884** | **0,776** | 0,767 |
  | v3 | 0,976 | 0,958 | 0,896 | 0,780 |

  Khoảng cách nằm ở việc **loại người ngoài cuộc** trong ảnh 3–8 người.

  **Ablate selector v3 đóng băng, trên album nó không fit** ([e050/v3_ablate.json](outputs/gpu1/e050/v3_ablate.json), e050_v3_ablate.py (`../../scripts/experiments/sigir/remote/e050_v3_ablate.py`)):

  | selector v3 | IND·1 | DUAL+REL·1 | DUAL+REL, 3–4 người | DUAL+REL, 5–8 người |
  |---|---|---|---|---|
  | đủ | 0,867 | 0,907 | 0,959 | 0,849 |
  | bỏ cue regex | 0,855 | 0,894 | 0,901 | 0,877 |
  | bỏ MLP hiệu chỉnh | 0,872 | 0,897 | 0,959 | 0,849 |
  | **bỏ song tuyến chuẩn hoá** | **0,821** | **0,836** | 0,917 | 0,836 |
  | chỉ prompt đầy đủ | 0,867 | 0,900 | 0,959 | 0,836 |
  | chỉ cosine + cue | 0,787 | 0,794 | 0,851 | 0,808 |
  | chỉ cosine | 0,769 | 0,758 | 0,777 | 0,795 |

  **Kết luận.**
  - Cue regex chỉ đóng góp khoảng 1,2 điểm.
  - **Thành phần quyết định là song tuyến dạng cosine chuẩn hoá** `4·cos(L t, V [thân; đầu])`, hạng 48: −4,6 IND và −7,1 DUAL+REL khi bỏ. Đây là một không gian so khớp học được, bất biến thang đo và có biên.
  - E047/E050 dùng tích vô hướng không chuẩn hoá `(A t)·(B v)` (B khởi tạo 0, weight decay 1e−4), chỉ thêm khoảng 3 điểm (E047-cos 0,769 so với nogeo 0,799).
  Nghĩa là phần lớn khoảng cách có thể đóng **bằng học**, không cần regex.

  ### E051 · Membership thống nhất với so khớp cosine chuẩn hoá (ĐĂNG KÝ TRƯỚC, 2026-12-09 18:45 UTC; GPU2 CPU)
  - Thay duy nhất phần song tuyến của E050 bằng đúng dạng của selector: κ = 4 cố định, chuẩn hoá cả hai phía, dropout 0,15, weight decay 0,025 cho L, V. Mọi phần khác như E050.
  - Biến thể: `E051-c` (+ loss cạnh tranh), `E051-cab` (+ token chuẩn hoá + người ngữ cảnh); đối chứng `E051-cab-shuf`.
  - Quy tắc chọn và rào chắn giữ nguyên như E050 (album giữ lại của v3: micro ≥ v3 − 1, DUAL·1/REL·1 ≥ v3 − 3, IND·1 ≥ v3 − 2; GROUP ≥ E040).
    Qua thì dựng bank và chạy `E-sent` so với `B1-sent` (§6).

  ### E049 · `PGA-anch` và chẩn đoán; đề xuất `PGA-rel` (2026-12-09 18:45 UTC)
  `PGA-anch` (chỉ vùng neo ×1…×3): trọng số dồn khoảng 0,77 vào ×3 ở mọi case.
  - So với `B1-sent`: Full +0,20 [−0,42, +0,76], GROUP +1,20, DUAL −1,03, REL −1,14 (n.s.).
  - **probe_bind DUAL +4,2 [+1,4, +7,4], IND +1,2 [+0,1, +2,2]**. So với `PGA-self`: Full −0,07.
  **Diễn giải.**
  - Ngữ cảnh rộng *có neo* cho lợi ích truy hồi như toàn ảnh, nhưng **giữ binding tốt hơn rõ** (probe_bind DUAL 63,9 so với 60,1 của `C-global`).
  - Dù có neo hay không, ngữ cảnh rộng giúp GROUP và hại DUAL/REL. Lý do: vùng rộng quanh mỗi người phần lớn là cảnh chung và những người khác, nên mọi người trong ảnh nhận điểm ngữ cảnh gần như nhau.
  - Ở DUAL, phần chung đó xoá mất thông tin "người *nào*".
  - Văn bản (câu toàn phần, giống nhau cho hai Subject) không đủ để prior chọn phạm vi theo case.
  **`PGA-rel` (ghi trước, r24, xếp sau r22).** Chỉ giữ phần ngữ cảnh *đặc thù cho người neo*: `c_rel(j) = c_ctx(j) − mean_{j'∈ảnh} c_ctx(j')`.
  - Phần cảnh chung triệt tiêu theo cấu tạo; vùng toàn ảnh đóng góp đúng bằng 0. Không thêm tham số.
  - Cùng nguyên lý với loss cạnh tranh trong tập của grounding: **bằng chứng của một người đo tương đối với những người khác trong cùng ảnh**.
  - Arm: `PGA-rel3` (×3, tương đối), `PGA-rel` (trộn bốn vùng neo, tương đối).
  - Tiêu chí như E049: > `B1-sent` (Full, CI không chứa 0), DUAL/REL không giảm có ý nghĩa, probe_bind không thấp hơn `PGA-anch`.

  ### E051 · Kết quả: vượt v3 ở tổng thể ngoài mẫu, nhưng KHÔNG ĐẠT rào chắn DUAL và GROUP (2026-12-09 19:18 UTC) [e050/decision-v3.json](outputs/gpu1/e050/decision-v3.json)

  | | micro TRAIN | micro album giữ lại | IND·1 giữ lại | DUAL·1 giữ lại | REL·1 giữ lại | DUAL·1 toàn TRAIN | GROUP·2–3 | GROUP·4+ |
  |---|---|---|---|---|---|---|---|---|
  | v3 | – | 0,838 | 0,867 | **0,916** | 0,898 | 0,929 (trong mẫu) | 0,281 | 0,171 |
  | E050v2-cab | 0,819 | 0,827 | 0,867 | 0,849 | 0,871 | – | 0,380 | 0,171 |
  | `E051-c` | 0,810 | 0,835 | | | | | | |
  | **`E051-cab`** | **0,831** | **0,842** | **0,881** | 0,849 | **0,898** | 0,877 | 0,377 | **0,024** |
  | `E051-cab-shuf` | 0,822 | 0,837 | | | | | | |

  **Quyết định (quy tắc ghi trước):** chọn `E051-cab`.
  - Micro (0,842 ≥ 0,828), REL·1 và IND·1 **đạt**.
  - DUAL·1 (0,849 so với 0,886) **trượt**; GROUP·2–3 (0,377 so với 0,388) **trượt**; GROUP·4+ (0,024 so với 0,220) **trượt**. Nên **không dựng bank.**

  **Điều học được:**
  1. **So khớp cosine chuẩn hoá đóng phần lớn khoảng cách.**
    - Lần đầu tiên một mô hình membership thống nhất, không regex, **vượt v3 ở tổng thể ngoài mẫu** (0,842 so với 0,838), ở IND (+1,4) và bằng ở REL.
    - Người ngữ cảnh lại có tác dụng nhân quả: cab hơn cab-shuf +0,9 micro.
  2. **DUAL·1 vẫn kém** khoảng 5 điểm (0,877 so với 0,929 trên toàn TRAIN), với tráo vai 2,3% so với 1,2%.
  3. **GROUP thiếu thành viên**: precision 0,88, recall 0,65 (2–3 người) và 0,43 (4+ người).
    Cosine có biên (κ = 4 cố định) cộng prior số lượng làm Subject nhiều người hụt thành viên. Dạng không chuẩn hoá của E050 không bị như vậy.

  ### E044/E045 · Kết quả cuối: so với đọc cả câu và SGTS cũ, cùng pipeline (2026-12-09 19:18 UTC; theo chỉ đạo §7)

  | so với `B-sent` (TRAIN cross-fit) | Full | DUAL | REL | probe_role DUAL | probe_role REL | probe_text |
  |---|---|---|---|---|---|---|
  | `B-learned` (gán học, chỉ loss truy hồi) | −1,58 | −2,38 | −0,85 | 52,5 | 50,6 | 42,3 |
  | `B-learned-cf` (+ âm bản đổi vai) | −1,49 | −2,12 | −1,03 | 54,8 | 52,8 | 66,5 |
  | `B-learned-cf-sel` (+ câu select giám sát) | −1,62 | −1,64 | −0,34 | 63,2 | | 67,0 |
  | `B-learned-sel` (câu select giám sát) | −1,18 | −1,08 | −0,34 | 62,6 (+12,3) | 48,7 | 45,7 |
  | **`B-sgts` (SGTS cũ, cùng pipeline)** | **+0,08** [−0,27, +0,47] | **+2,32** [+0,47, +4,43] | −0,27 | **79,9 (+29,6)** | **54,1 (+4,2)** | – |

  **Kết luận E044/E045.**
  - Gán token học được (cả bốn biến thể) **thua cả `B-sent` lẫn `B-sgts`** về truy hồi (−1,2 đến −1,6 Full).
  - Giám sát từ câu select cải thiện phép thử vai DUAL (+12) và làm gán token giống mệnh đề hơn, nhưng không chuyển đủ sang câu điều kiện.
  - **SGTS cũ vẫn là cách gán tốt nhất**: DUAL +2,3, binding DUAL 79,9.
  - Giả thuyết "gán học được thay SGTS" bị bác bỏ với tín hiệu giám sát hiện có. Ghi thành giới hạn: cần giám sát gán trên chính câu điều kiện, mà dữ liệu không có.

  ### E052 · Nhiệt độ so khớp học được và hiệu chỉnh hình học (ĐĂNG KÝ TRƯỚC, 2026-12-09 19:36 UTC; GPU2 CPU)
  **Chẩn đoán E051-cab ở DUAL+REL·1** ([e050/dual_diag_e051.json](outputs/gpu1/e050/dual_diag_e051.json)):
  - chọn nhầm người thứ ba có chú thích 3,7% (v3 1,3%), detection không chú thích 5,3% (v3 5,4%), người của Subject kia 2,4% (v3 1,1%);
  - theo số người: 2 người 0,957 | 0,976; 3–4 người 0,905 | 0,958; 5–8 người 0,816 | 0,896; 9+ người 0,784 | 0,780.
  Theo phép ablate v3, phần v3 còn hơn gồm cue regex (+1,3), prompt bỏ từ vị trí (+0,7) và MLP hiệu chỉnh trên cosine cùng hình học tuyệt đối (+1,0).
  Hai phần đầu dựa trên luật nên loại; phần thứ ba học được.
  **Thay đổi (hai biến thể, thêm dần lên `E051-cab`):**
  - `E052-k`: κ học được, khởi tạo 4, thay hằng số. Bỏ một lựa chọn tay, nhắm GROUP hụt thành viên vì cosine bị chặn biên.
  - `E052-km`: thêm MLP hiệu chỉnh trên [10·cos thân, 10·cos đầu, hình học tuyệt đối 9 chiều], không cue. Lớp cuối khởi tạo 0, nên bắt đầu đúng tại E051.
  **Quy tắc:** chọn trên {`E051-cab`, `E052-k`, `E052-km`}, đơn giản nhất cách micro tốt nhất không quá 1 điểm. Rào chắn không đổi.

  ### E049 · `PGA-rel3` (ngữ cảnh ×3 tương đối với những người khác) (2026-12-09 19:43 UTC)
  So với `B1-sent`:
  - Full −0,21 [−0,60, +0,19]; GROUP −0,34 (lợi ích GROUP của ngữ cảnh chung biến mất, đúng dự đoán); DUAL −1,26 [−2,45, +0,14]; REL +0,16;
  - probe_bind DUAL **+4,5** [+1,6, +7,8].
  Ngữ cảnh rộng, kể cả khi đo tương đối, **không cho lợi ích truy hồi đo được**; nó chỉ giữ binding. `PGA-rel` (GPU2) chạy nốt để đóng E049.

  ## 9. Chỉ đạo (2026-12-09 19:43 UTC): nghiên cứu độc lập hướng SIGIR — giả thuyết hợp nhất Grounding và Context Reasoning

  > "Grounding và Context Reasoning có thể được hợp nhất thành một module Text–Person Alignment dùng chung trọng số … Ưu tiên thay thế các bộ đọc hiện tại …
  > Chỉ giữ riêng membership decoding và identity-bound aggregation … Không thay đổi tiêu chí sau khi nhìn thấy kết quả … Tự chủ, không chờ xác nhận."

  ### Chẩn đoán làm nền (từ các thí nghiệm đã có)
  - Grounding (E046–E052): thành phần quyết định của selector v3 là **so khớp cosine chuẩn hoá hạng 48** (ablate: −7,1 DUAL+REL khi bỏ).
    Membership thống nhất dùng dạng đó (E051) vượt v3 ở tổng thể ngoài mẫu.
  - Context reasoning (C-core/B-*): bộ đọc điều kiện là song tuyến **không chuẩn hoá** hạng 16 riêng cho thân và cho đầu (`c = v·f + (Aᵀv)·(Bᵀf)`), học với bước 3e−5 vì bước lớn làm nó sụp (E026).
  - **Cả hai đều đo "mô tả văn bản có khớp người j không".** Hai bộ tham số riêng, hai dạng toán khác nhau, hai công thức học khác nhau, nhưng cùng một bản chất.
  - View điều kiện: SGTS (ownership học theo vị trí mention) là cách gán tốt nhất đã kiểm (E044/E045: `B-sgts` DUAL +2,3, binding vai 79,9). Gán token học từ đầu đều thua.

  ### E053 · Text–Person Alignment dùng chung (ĐĂNG KÝ TRƯỚC, 2026-12-09 19:43 UTC)
  **Module.** `m(t, j) = κ · cos(L t, V_b f_thân(j) + V_h f_đầu(j))`, hạng 48, κ học được (khởi tạo 4), dropout 0,15 phía văn bản.
  Học theo công thức của selector (lr 1e−3, weight decay 0,025), riêng cho nhóm tham số này.
  - Đọc điều kiện: kênh φ thứ tư là `m(v_k(r), j)` với view Subject. **Thay** hai bộ đọc song tuyến cũ (rank 0). Hai cosine đóng băng giữ nguyên.
  - Grounding: `s_kj = a·cos(d_k, thân_j) + c·cos(d_k, đầu_j) + m(d_k, j)`, nền β, loss của E051-c (CE loại trừ + cạnh tranh trong tập).
    `d_k` là mô tả của Subject trong câu select. Nhãn TRAIN của **chính các query trong fold huấn luyện** (e053_export.py (`../../scripts/experiments/sigir/remote/e053_export.py`)).
  - Riêng biệt: giải mã membership, phép gộp gắn danh tính (φ, mean+max, ρ).
  **Giao thức.** Lab e042 (không trần), bank v3, view SGTS (`e041old`), 2 seed D, 5 fold album, so cặp theo album. Đường cơ sở `B-sgts`.
  Grounding đo ngoài fold bằng `probe_ground`: tỉ lệ đúng của Subject một người, argmax loại trừ.
  **Arm.**
  - `TPA-ctx`: module chung, chỉ học từ loss xếp hạng (λ = 0). Kiểm chứng việc *thay* bộ đọc. Cũng là đối chứng "không chia sẻ giám sát".
  - `TPA-joint`: loss xếp hạng + λ = 1 loss grounding trên cùng module. Kiểm chứng *chuyển giao giám sát* mức người.
  - `TPA-gonly`: chỉ loss grounding (trọng số xếp hạng 0). Mốc chất lượng grounding của cùng module, để đo xung đột.
  - `TPA-joint-0.3`: λ = 0,3, một điểm độ nhạy duy nhất. Không chọn theo điểm này nếu kết quả trái chiều.
  **Tiêu chí (ghi trước):**
  - H1 (thay bộ đọc): `TPA-ctx` so với `B-sgts` theo ngưỡng đơn giản hoá §6: ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe binding không giảm quá 2.
  - H2 (chuyển giao giám sát): `TPA-joint` > `TPA-ctx` (Full với CI không chứa 0), **hoặc** DUAL/REL tăng với CI không chứa 0, và không probe nào giảm quá 2.
  - H3 (không xung đột): `probe_ground` của `TPA-joint` ≥ `TPA-gonly` − 1 điểm. Nếu cao hơn thì loss xếp hạng có ích cho grounding.
  - **Chấp nhận hợp nhất** nếu H1 và (H2 hoặc H3).
    Khi đó bước tiếp là dùng chính module chung để giải mã membership, dựng bank, và đánh giá toàn pipeline theo ngưỡng §6.
  - Nếu H1 trượt: phân tích (chuẩn hoá có làm mất thông tin thang đo của điều kiện?) trước khi thử phương án khác.

  ### E052 · KHÔNG ĐẠT; grounding thống nhất bão hoà (2026-12-09 20:02 UTC) [e050/decision-v4.json](outputs/gpu1/e050/decision-v4.json)
  - `E052-k` (κ học được): micro 0,826 | album giữ lại 0,838.
  - `E052-km` (+ MLP hiệu chỉnh hình học): micro 0,834 | album giữ lại 0,843.
  - Quy tắc chọn rơi vào `E051-cab` (0,8311 ≥ 0,8339 − 0,01). Trượt DUAL·1 và GROUP như trước.
  **Quyết định.** Sau 5 vòng (E047 → E052), micro bão hoà ở khoảng 0,83–0,84 và DUAL·1 kẹt ở khoảng 0,85; hai vòng cuối chỉ thêm khoảng +0,3.
  Theo nguyên tắc §9, **dừng tinh chỉnh grounding riêng lẻ**. Grounding giữ v3 trong kiến trúc, trừ khi module dùng chung (E053) thay đổi bức tranh.
  **Giới hạn ghi cho bài:**
  - membership thống nhất, học được, không regex, đạt tổng thể ngang hoặc hơn selector chuyên biệt (0,842 so với 0,838 ngoài mẫu);
  - nhưng thua khoảng 5 điểm ở Subject một người của DUAL;
  - và hụt thành viên ở Subject đông người.

  ### E053 · `TPA-ctx`: SỤP khi học (H1 KHÔNG ĐẠT) (2026-12-09 20:02 UTC, r25a)
  So với `B-sgts`: Full **62,17** (−9,11 [−9,97, −8,22]), ID-R@1 −9,0, mọi case −7,7 đến −10,0; probe_role DUAL 66,0 (−13,8).
  `probe_ground` (đầu grounding chưa học, chỉ L, V đã học qua xếp hạng) 77,6, thấp hơn cosine thô (khoảng 81).
  **Chẩn đoán.**
  - ID-R@1 cũng giảm 9 điểm, nên đây là **mất ổn định huấn luyện**, không phải bộ đọc kém.
  - Cùng hiện tượng E026: bộ đọc điều kiện học dưới loss xếp hạng với bước lớn thì sụp. Ở E026, bước 1e−4 đã sụp; ở đây là 1e−3 (công thức của selector, ghi trong đăng ký).
  - Thiết kế đăng ký đã bỏ qua bài học E026. Đây là lỗi của thiết kế, không phải bằng chứng chống lại giả thuyết chia sẻ.
  **Phát hiện về xung đột nhiệm vụ.** Hai nhiệm vụ cần **chế độ học khác nhau**: grounding học tốt ở 1e−3 (E051), còn đọc điều kiện dưới loss xếp hạng chỉ ổn định ở khoảng 3e−5.
  Chia sẻ trọng số phải giải quyết xung đột này.

  **Đổi hàng đợi (ghi trước, trước khi có kết quả):**
  - `TPA-joint` (1e−3, λ = 1) **giữ**: câu hỏi mới là giám sát mức người có giữ bộ đọc chung không sụp không.
    Tiêu chí: Full so với `TPA-ctx` > 0 với CI không chứa 0 (không sụp); H1 so với `B-sgts` như cũ.
  - `TPA-joint-0.3` **bỏ**, thay bằng **`TPA-transfer`**: module chung chỉ học từ nhãn grounding (1e−3); loss xếp hạng đọc nó mà không cập nhật nó (stop-gradient).
    Phép thử chuyển giao sạch nhất. Tiêu chí: H1 so với `B-sgts` (ngưỡng §6), và H2' > `TPA-ctx-slow` (CI không chứa 0).
  - **Thêm `TPA-ctx-slow`** (GPU1, r26a): module chung, chỉ loss xếp hạng, bước 3e−5 (chế độ ổn định của bộ đọc). Đây là H1 làm lại cho công bằng; tiêu chí như H1.
  - `TPA-gonly` (đang chạy) giữ làm mốc grounding.
  - Quy tắc chấp nhận hợp nhất: (`TPA-transfer` hoặc `TPA-joint`) đạt H1, và (H2' hoặc H3).

  ### E049 · ĐÓNG: nhìn toàn ảnh không cho lợi ích truy hồi đo được (2026-12-09 20:09 UTC) `e049/`

  | so với `B1-sent` (TRAIN cross-fit) | Full | GROUP | DUAL | REL | probe_bind DUAL | trọng số vùng học được |
  |---|---|---|---|---|---|---|
  | `C-global` (toàn ảnh không neo) | +0,42 (n.s.) | **+1,78** | −1,09 | −1,26 | +0,4 | – |
  | `PGA-self` (vùng neo + toàn ảnh, trộn theo văn bản) | +0,27 (n.s.) | +0,93 | −0,14 | −1,03 | +3,1 | toàn ảnh khoảng 0,72 |
  | `PGA-anch` (chỉ vùng neo) | +0,20 (n.s.) | +1,20 | −1,03 | −1,14 | **+4,2** | ×3 khoảng 0,77 |
  | `PGA-shuf` (neo xáo trộn) | xem r22 | | | | | |
  | `PGA-rel3` (×3 tương đối) | −0,21 (n.s.) | −0,34 | −1,26 | +0,16 | **+4,5** | – |
  | `PGA-rel` (vùng neo, tương đối) | −0,36 (n.s.) | −0,27 | +0,12 | −0,68 | +2,8 | ×1 khoảng 0,73 |

  **Kết luận E048–E049.**
  1. **Chưa có cấu hình ngữ cảnh rộng nào tăng Full có ý nghĩa.**
    - Lợi ích chỉ xuất hiện ở GROUP, và đến từ *phần cảnh chung*: trừ phần chung (rel) thì lợi ích biến mất.
    - Đổi lại, nó hại DUAL/REL.
  2. **Neo vào người giữ binding.** Vùng neo rộng cho probe_bind DUAL +4,2 đến +4,5, trong khi toàn ảnh không neo không có (+0,4).
    "Quan sát toàn ảnh có ràng buộc danh tính" khả thi về binding, nhưng không đem lại truy hồi.
  3. Trọng số vùng do văn bản điều khiển **không phân biệt case**: câu toàn phần không đủ tín hiệu để chọn phạm vi.
  **Quyết định:** không đưa PGA vào kiến trúc. Ghi làm phân tích phủ định và giới hạn trong bài:
  "ngữ cảnh quanh người trong không gian SigLIP 2 đóng băng chủ yếu mã hoá cảnh chung".
  **Ảnh hưởng tới hàng đợi:** không có. E053 độc lập.

  ### E053 · `TPA-gonly` và `TPA-joint` (2026-12-09 20:21 UTC)
  - `TPA-gonly` (chỉ loss grounding): `probe_ground` **85,5** (IND 85,6, DUAL 86,4, REL 85,1). Đây là mốc grounding của module chung.
  - `TPA-joint` (xếp hạng + grounding, bước 1e−3):
    - **sụp như `TPA-ctx`**: Full 61,11 (−10,17 [−11,11, −9,17] so với `B-sgts`), ID-R@1 −10,5, probe_role DUAL 69,4 (−10,4);
    - **grounding 86,4** (DUAL 88,2, REL 87,7): cao hơn `TPA-gonly` +0,9, tức **H3 đạt**. Loss xếp hạng không hại, có phần giúp grounding.
  **Diễn giải.**
  - Giám sát mức người không ngăn được sự sụp phía truy hồi. Xung đột nằm ở phía truy hồi, không ở phía grounding.
  - ID-R@1 giảm mạnh dù kênh danh tính không đổi. Giả thuyết: module hạng 48 học nhanh dưới loss xếp hạng **quá khớp** vào dấu hiệu ngoại hình của album huấn luyện, nên không tổng quát sang album ngoài fold (cross-fit theo album).
  - `TPA-ctx-slow` (bước chậm) và `TPA-transfer` (không cho loss xếp hạng chạm module) sẽ tách giả thuyết này khỏi giả thuyết "chỉ do bước học".
  **Ảnh hưởng tới hàng đợi:** giữ nguyên, vì hai arm kế tiếp chính là hai phép thử phân biệt.

  ### E053 · `TPA-ctx-slow` (module chung, chỉ xếp hạng, bước 3e−5) — H1 KHÔNG ĐẠT (2026-12-09 20:22 UTC)
  So với `B-sgts`:
  - Full **−6,01** [−6,74, −5,36], ID-R@1 −6,2, mọi case −5,1 đến −6,3, probe_role DUAL −6,9;
  - so với `TPA-ctx`: +3,10.
  **Phân tích nguyên nhân.**
  1. −6 còn tệ hơn việc bỏ hẳn bộ đọc học được (`C-r0`: −1,6). Kênh TPA **gây hại chủ động**, không chỉ là vô ích.
  2. Với Adam, mỗi trọng số dịch khoảng lr mỗi bước. 1000 bước ở 3e−5 vẫn dịch cỡ đúng thang khởi tạo của L, V (khoảng 0,036), nên module vẫn học đáng kể.
  3. Khác biệt cốt lõi so với bộ đọc C-core là **mỏ neo của tiền huấn luyện**:
    - bộ đọc C-core là cosine SigLIP đóng băng cộng phần dư song tuyến *khởi tạo 0*, nên luôn ở gần độ tương đồng đã căn chỉnh;
    - TPA là phép so khớp *hoàn toàn* trong không gian học được, không có mỏ neo.
  4. Loss xếp hạng (vài nghìn query, tín hiệu mức ảnh) quá thưa để học phép so khớp từ đầu. Module học ra dấu hiệu ngoại hình theo album, không chuyển sang album ngoài fold (ID-R@1 giảm cùng chiều).
    Grounding thì có giám sát trực tiếp theo từng người, nên phép so khớp học được tổng quát (E051 ngoài fold vượt v3).
  **Giả thuyết rút ra (chưa kiểm):** việc chia sẻ chỉ có thể có ích nếu bộ đọc chung *neo vào cosine đóng băng* và phần học được chỉ được giám sát bởi tín hiệu dày (mức người).
  `TPA-transfer` kiểm một nửa điều đó: phần học được chỉ chịu giám sát mức người.

  ### E053 · `TPA-res` (ĐĂNG KÝ TRƯỚC, 2026-12-09 20:24 UTC; GPU1, r27a)
  **Giả thuyết.** Module chung chỉ có ích cho truy hồi khi (i) phần học được chỉ chịu giám sát dày (mức người) và (ii) nó được đọc như *phần dư neo vào cosine đóng băng*.
  Đây đúng là cấu trúc của bộ đọc C-core, nhưng thay hai song tuyến riêng bằng không gian so khớp học chung với grounding.
  **Arm.** L, V, κ học *chỉ* từ loss grounding (1e−3); loss xếp hạng không cập nhật chúng.
  Kênh điều kiện: `c_thân = cos(v, f_thân) + g_b · m(v, j)` và `c_đầu = cos(v, f_đầu) + g_h · m(v, j)`, với g_b, g_h khởi tạo 0, học ở bước chậm 3e−5 như bộ đọc C-core. Vẫn 3 kênh φ.
  **Tiêu chí:** H1 so với `B-sgts` (ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe binding không giảm quá 2).
  Đạt thì **một module so khớp học từ nhãn người phục vụ cả grounding lẫn đọc điều kiện**, thay hai bộ đọc song tuyến: hợp nhất bằng thay thế.

  ### E053 · `TPA-transfer`: hết sụp, nhưng H1 KHÔNG ĐẠT (2026-12-09 20:32 UTC)
  Module chỉ học từ nhãn người; loss xếp hạng đọc nó qua kênh φ thứ tư mà không cập nhật nó. So với `B-sgts`:
  - Full **−0,98** [−1,53, −0,49]; **ID-R@1 −0,23 (n.s.)**;
  - IND −0,83, GROUP −1,73, **DUAL −3,88** [−5,67, −1,91], REL +0,97 (n.s.);
  - probe_bind REL −4,5.
  **Ý nghĩa.**
  1. **Xác nhận giả thuyết quá khớp**: ID-R@1 không còn giảm 6–10 điểm. Sự sụp đến từ việc loss xếp hạng cập nhật phép so khớp học được.
  2. Arm này đã bỏ hai bộ đọc song tuyến (đóng góp khoảng 1,6 theo `C-r0`). Module học từ grounding bù được khoảng 0,6 trong 1,6: **chuyển giao một phần**.
  3. DUAL giảm: phép so khớp học từ mô tả *ngoại hình* trong câu select, làm kênh riêng, kéo φ về phía ngoại hình thay vì điều kiện.

  ### E053 · `TPA-res-joint` (ĐĂNG KÝ TRƯỚC, 2026-12-09 20:32 UTC; GPU2, r27b)
  Như `TPA-res`, nhưng loss xếp hạng *cũng* cập nhật module, với gradient nhân 0,03 (bước hiệu dụng khoảng 3e−5, chế độ an toàn của bộ đọc). Grounding vẫn ở 1e−3.
  Đây là học chung đúng nghĩa: hai giám sát cùng cập nhật một module, theo hai chế độ học đã đo được. Tiêu chí: H1 so với `B-sgts`. So thêm với `TPA-res` (lợi ích của học chung so với chỉ chuyển giao).

  ### E053 · `TPA-res` — H1 KHÔNG ĐẠT; bảng so chéo E053 (2026-12-09 20:42 UTC) [r25c](specs/r25c.json)

  | arm | Full | DUAL | REL | ID-R@1 | grounding ngoài fold | Full so với `B-sgts` |
  |---|---|---|---|---|---|---|
  | `B-sgts` (bộ đọc riêng) | **71,27** | **72,15** | 62,21 | 84,0 | – | – |
  | `TPA-ctx` (chung, xếp hạng 1e−3) | 62,17 | 62,17 | 53,92 | 75,0 | 77,6 | −9,11 |
  | `TPA-ctx-slow` (chung, xếp hạng 3e−5) | 65,26 | 66,32 | 57,11 | 77,8 | 71,2 | −6,01 |
  | `TPA-gonly` (chỉ grounding) | (S_D) | | | | 85,5 | |
  | `TPA-joint` (xếp hạng + grounding 1e−3) | 61,11 | 62,84 | 53,14 | 73,6 | **86,4** | −10,17 |
  | `TPA-transfer` (grounding; xếp hạng chỉ đọc) | 70,29 | 68,27 | 63,18 | 83,8 | 85,5 | −0,98 |
  | `TPA-res` (như trên, phần dư neo cosine) | 70,08 | 67,93 | 63,17 | 83,5 | 85,5 | −1,20 |

  Chi tiết `TPA-res` so với `B-sgts`: Full −1,20 [−1,80, −0,66], DUAL −4,22 [−6,15, −2,10], REL +0,96 (n.s.), probe_bind REL −8,0.

  ### Giai đoạn khoá và tinh gọn kiến trúc (§5) — ĐĂNG KÝ TRƯỚC (2026-12-09 20:42 UTC)
  **Bank cuối `v3all`:** dựng lại với cùng grounding v3, cùng thứ tự query, nhưng lưu *mọi* thành viên (`refs_all`). Bank v3 cũ chỉ lưu tối đa 4 người tham chiếu.
  Kiểm tra tự động: `cand`, `refs` (bản giới hạn), `text` và `base` phải trùng bank v3.

  **Ứng viên khoá `F-core`** (= cấu hình `B-sgts` trên bank `v3all`):
  - grounding v3;
  - view SGTS;
  - φ chung trên [danh tính, cos thân + bộ đọc khởi tạo 0, cos đầu + bộ đọc khởi tạo 0] (hạng 16, 3e−5);
  - mean+max theo người, mean theo thành viên;
  - ρ với điểm ảnh của D; loss listwise;
  - không trần, không trừ median.

  **Canonical VAL đọc một lần**, 3 seed fit (0, 7, 21). Tiêu chí so với C-core canonical VAL (70,25 / 64,77): Full ≥ −1,0, Macro ≥ −1,0, mỗi case ≥ −2,0.

  **Ablation có hệ thống** (TRAIN cross-fit, so với `F-core`, mỗi arm bỏ đúng một thành phần):
  - `F-sent`: bỏ SGTS, mọi Subject đọc vector cả câu;
  - `F-r0`: bỏ bộ đọc học được;
  - `F-mean`: bỏ max (∃ người);
  - `F-noimg`: bỏ điểm ảnh của D trong ρ;
  - `F-moved`: bằng chứng điều kiện luôn lấy từ *người khác* cùng ảnh, cả khi huấn luyện lẫn khi chấm. Đây là đối chứng phá binding;
  - `F-core-s7`: seed fit khác, để đo độ ổn định.
  **Quy tắc giữ hay bỏ (ghi trước):**
  - Một thành phần được **giữ** nếu bỏ nó làm giảm Full, hoặc case / probe binding mà nó nhắm tới, với CI không chứa 0.
  - Ngược lại, nó được **bỏ** nếu việc bỏ thoả ngưỡng đơn giản hoá §6: ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe binding không giảm quá 2.
  - Thành phần bị bỏ sẽ được chạy lại trong cấu hình gọn hơn trước khi khoá lần cuối.
  **Phụ thuộc E053:** nếu `TPA-res-joint` (GPU2, đang chạy) đạt H1, một arm F-TPA sẽ được thêm và so cùng cách.

  ### E053 · KẾT LUẬN: giả thuyết "một Text–Person Alignment dùng chung" bị bác bỏ ở phía truy hồi (2026-12-09 20:49 UTC)
  `TPA-res-joint` (phần dư neo cosine; grounding 1e−3, xếp hạng cập nhật với gradient ×0,03):
  - so với `B-sgts`: Full −1,10 [−1,62, −0,62], DUAL −3,88 [−5,67, −1,82], REL +1,00 (n.s.), probe_bind REL −6,7;
  - so với `TPA-transfer`: −0,11 (n.s.). **H1 không đạt.**

  **Tổng hợp bằng chứng (7 arm, cùng giao thức):**
  1. **Phía grounding: chia sẻ có lợi nhẹ.** Học chung với xếp hạng cho grounding ngoài fold 86,4 so với 85,5 (REL +2,6 có ý nghĩa). H3 đạt.
  2. **Phía truy hồi: mọi cách chia sẻ đều thua bộ đọc riêng.**
    - Loss xếp hạng cập nhật phép so khớp học được thì **sụp** (−6 đến −10, kể cả ID-R@1). Nguyên nhân là quá khớp vào tín hiệu thưa mức ảnh, theo album.
    - Chỉ chuyển giao phép so khớp học từ nhãn người (làm kênh riêng, làm phần dư, hay có thêm gradient xếp hạng nhỏ) thì không sụp, nhưng **ổn định ở khoảng −1,0 đến −1,2**, và **DUAL −3,9 đến −4,2** ở mọi biến thể.
  3. **Giải thích theo bản chất RCR (suy luận, nhất quán với dữ liệu):**
    - Grounding đọc câu select, tức mô tả **"ai"** (ngoại hình, vị trí). Đọc điều kiện đọc câu điều kiện, tức **"làm gì / ở trạng thái nào"**.
    - Trong RCR, "ai" đã được nối xuyên ảnh bằng **kênh danh tính**. Phép so khớp học từ grounding mã hoá ngoại hình, nên **dư thừa với kênh danh tính**, và kéo bộ đọc điều kiện khỏi hành động.
    - DUAL, nơi hai Subject phân biệt nhau ở *hành động*, chịu thiệt nhiều nhất.
    - Tức là hai module đo **hai yếu tố bổ sung, trực giao theo định nghĩa bài toán** (định danh và điều kiện). Ép chúng chung một không gian là đi ngược phân rã của RCR.
  4. **Hệ quả cho kiến trúc:**
    - **giữ hai bộ đọc riêng biệt**;
    - đọc điều kiện = cosine đóng băng + phần dư khởi tạo 0, học chậm;
    - grounding = phép so khớp cosine chuẩn hoá học từ nhãn người;
    - điểm chung giữa chúng là *nguyên lý* (so khớp văn bản–người trên đặc trưng đóng băng của cùng backbone), không phải trọng số.
    Ghi kết quả âm này trong bài như một ablation có giá trị: "chia sẻ bộ đọc giữa định danh và điều kiện làm hại binding ở DUAL".
  **Ảnh hưởng tới hàng đợi:** không thêm arm F-TPA. Giai đoạn khoá chạy như đã ghi trước.

  ### Bank cuối `v3all` (2026-12-09 20:50 UTC)
  Dựng xong lúc 20:47 (ảnh tham chiếu phát lại từ shard PNG không nén).
  - Kiểm tra: `refs` (bản giới hạn), `ref_subject`, `text` và thứ tự query **trùng hệt** bank v3.
  - Có thêm thành viên ngoài giới hạn 4 ở 75 query TRAIN và 28 query VAL (seed 0).
  - Top-500 khác bank v3 ở 29/4.893 query TRAIN và khoảng 70/1.799 query VAL (gần như toàn query một Subject); trung vị chênh lệch điểm base = 0.
    Nhiều khả năng do đường dự phòng SubjectGrounding (đọc đặc trưng cảnh của ảnh tham chiếu) tái lập hơi khác ở vài query. Ảnh hưởng không đáng kể.
  - Mọi arm của giai đoạn khoá chạy trên cùng bank này, nên so sánh nhất quán.

  ### KHOÁ `F-core` — canonical VAL và ablation có hệ thống (2026-12-09 21:48 UTC) [final/r28a.out.json](outputs/gpu1/e017x/r28a.out.json), [final/r28c.out.json](outputs/gpu1/e017x/r28c.out.json)

  **Canonical VAL** (bank `v3all`, trung bình 2 seed D × 3 seed fit; đọc một lần):

  | | Full | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
  |---|---|---|---|---|---|---|---|
  | S_D (tầng D của bank này) | 61,18 | 54,03 | 65,08 | 51,19 | 48,51 | 51,35 | 82,05 |
  | C-core (khoá trước) | 70,25 | 64,77 | 73,28 | 62,75 | 63,46 | 59,57 | – |
  | **F-core** | **69,94** | **64,50** | 72,96 | 62,28 | **63,76** | 59,01 | 85,18 |
  | F-core, điều kiện dời sang người khác | 65,68 | 59,93 | 68,82 | 59,38 | 55,17 | 56,34 | 83,17 |

  - So với C-core: Full −0,31, Macro −0,27, mọi case trong ±0,6. **Đạt** tiêu chí (≥ −1, ≥ −1, mỗi case ≥ −2). F-core thay C-core: đơn giản hơn (không trần, không trừ median), hiệu quả tương đương.
  - Theo seed fit: 70,17 / 69,90 / 69,76.
  - **Binding trên VAL: gắn đúng − dời = +4,26 Full [+3,04, +5,72]**; DUAL 63,76 so với 55,17.

  **Ablation (TRAIN cross-fit, Δ so với F-core 71,29 / 69,94; CI 95% theo album):**

  | bỏ | ΔFull | ΔIND | ΔGROUP | ΔDUAL | ΔREL | probe_bind DUAL | probe_role DUAL | quyết định |
  |---|---|---|---|---|---|---|---|---|
  | SGTS (`F-sent`) | −0,08 | +0,08 | +0,06 | **−2,22** | +0,38 | **−19,9** | **−29,5** | giữ |
  | bộ đọc học được (`F-r0`) | **−1,45** | −1,30 | −2,60 | **−3,49** | +0,15 | −3,5 | +0,4 | giữ |
  | max / ∃ (`F-mean`) | −0,40 | −0,16 | −0,34 | **−2,87** | −0,14 | **−9,4** | −6,0 | giữ |
  | điểm ảnh D trong ρ (`F-noimg`) | **−1,32** | −1,50 | −1,65 | −1,08 | +0,17 | −1,7 | −2,7 | giữ |
  | binding (`F-moved`, cả huấn luyện) | **−1,15** | −0,90 | −2,36 | **−3,71** | +0,26 | −30,0 | −19,1 | (đối chứng) |
  | seed fit 7 (`F-core-s7`) | +0,03 | +0,10 | −0,21 | −0,04 | −0,20 | −1,0 | −0,3 | ổn định |

  **Đọc.**
  - Mọi thành phần đều có giá trị đo được ở đúng nơi động cơ của nó chỉ ra:
    - SGTS và ∃ cho binding DUAL;
    - bộ đọc học được cho mọi case;
    - điểm ảnh D cho IND/GROUP.
  - Không còn thành phần nào bỏ được theo §6.
  - **REL không nhạy với thành phần nào** (±0,4), và probe_role REL khoảng 50–54 ở mọi arm. Mô hình không đọc vai có hướng của quan hệ. Đây là giới hạn của kiến trúc.

  ### E054 · Grounding thống nhất, học được (E051-cab) đo đầu-cuối (ĐĂNG KÝ TRƯỚC, 2026-12-09 21:48 UTC)
  **Động cơ.** Grounding v3 là thành phần cuối cùng còn dựa trên luật (bộ phân tích selector, cue regex, chia route số ít / số nhiều).
  E051-cab (học được, một công thức cho mọi Subject) đã trượt rào chắn *độ chính xác membership*. Theo §5, câu hỏi quyết định là ảnh hưởng *đầu-cuối*.
  Đây là giả thuyết mới. Tiêu chí của E051 **không đổi**: E051 vẫn được ghi là không đạt rào chắn membership.
  **Giao thức.** Bank với `--membership-file e050/E051-cab.pt` (TRAIN ngoài fold, VAL fit trên toàn TRAIN). Tầng D giữ nguyên, kể cả siêu dữ liệu route cho A4. Cấu hình F-core, TRAIN cross-fit, so cặp theo query với F-core (`v3all`).
  **Tiêu chí (§6, đơn giản hoá):** ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe binding không giảm quá 2.
  Đạt thì đọc canonical VAL một lần với cùng tiêu chí so với F-core VAL. Nếu cũng đạt, kiến trúc cuối dùng grounding thống nhất.
  **Song song (GPU2):** đọc canonical VAL cho các arm ablation, *chỉ để báo cáo* (kiến trúc đã khoá; không lựa chọn nào dựa trên các số này).

  ### E054 · Grounding thống nhất học được, đầu-cuối: ĐẠT §6 trên TRAIN (2026-12-09 22:11 UTC) [e054/r29.out.json](outputs/gpu1/e017x/r29.out.json)
  Bank E054 (membership E051-cab): thành viên thay đổi ở 1.072/4.893 query TRAIN và 358/1.799 query VAL so với `v3all`. Thứ tự query trùng.
  `G-core` (cấu hình F-core trên bank này) so với F-core (`v3all`), TRAIN cross-fit:
  - Full 70,97, **ΔFull −0,33** [−0,81, +0,13]; ΔMacro −0,20;
  - IND −0,40, GROUP +0,39, **DUAL −0,04**, REL −0,74 (mọi CI chứa 0);
  - ID-R@1 −1,16 [−1,77, −0,50];
  - probe_bind DUAL +0,2, REL +0,3; probe_role DUAL +1,4, REL −1,3.
  **Theo tiêu chí ghi trước: ĐẠT** (ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe không giảm quá 2).
  **Ý nghĩa.**
  - Ở mức membership, E051 thua v3 khoảng 6 điểm ở DUAL·1 và hụt thành viên ở GROUP. Đầu-cuối thì DUAL không đổi và GROUP còn nhỉnh hơn.
  - Kênh danh tính và phép gộp ∃ chịu được phần lớn nhầm lẫn grounding còn lại. ID-R@1 giảm nhẹ, nhưng Full không giảm có ý nghĩa.
  - **Rào chắn membership của E047–E052 khắt khe hơn mức truy hồi cần.** Đây là bài học về đo lường: thước đo trung gian không thay được thước đo đầu-cuối.
  **Tiếp theo (đã ghi trước):** canonical VAL một lần cho `G-core` (r29v, GPU1), với cùng ngưỡng §6 so với F-core VAL (69,94 / 64,50 / 72,96 / 62,28 / 63,76 / 59,01).

  ### E054 · Canonical VAL của `G-core`: ĐẠT — grounding thống nhất học được thay v3 (2026-12-09 22:21 UTC) [e054/r29v.out.json](outputs/gpu1/e017x/r29v.out.json)

  | canonical VAL | Full | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
  |---|---|---|---|---|---|---|---|
  | S_D (bank E054) | 61,79 | 55,38 | 65,26 | 55,97 | 48,88 | 51,42 | 82,71 |
  | F-core (grounding v3) | 69,94 | 64,50 | 72,96 | 62,28 | 63,76 | 59,01 | 85,18 |
  | **G-core (grounding E051, không regex)** | **70,17** | **64,74** | **73,18** | **63,34** | **64,42** | 58,03 | 85,27 |
  | G-core, điều kiện dời | 66,18 | 60,27 | 69,37 | 61,22 | 54,32 | 56,17 | 82,84 |

  - So với F-core: +0,23 / +0,24; mọi case ≥ −0,98 (REL). **Đạt ngưỡng §6** ghi trước.
  - Theo seed fit: 70,31 / 69,99 / 70,22.
  - **Binding trên VAL: +4,00 [+2,99, +5,11]**.
  - So với C-core: −0,08 / −0,03.
  **Quyết định.** Grounding thống nhất học được (E051-cab: so khớp cosine chuẩn hoá + loss cạnh tranh trong tập + người ngữ cảnh + prior số lượng + giải mã MAP chính xác) **thay grounding v3**.
  Đây là thành phần cuối cùng dựa trên luật (bộ phân tích selector, cue regex, chia route số ít / số nhiều).
  Ghi chú trung thực: tầng D (công trình trước) vẫn đọc siêu dữ liệu route của selector cũ cho thành phần A4 của chính nó; membership dùng cho D và cho mô hình đều là E051.

  ### E055 · Tinh gọn grounding: bỏ đọc vị trí mức token (ĐĂNG KÝ TRƯỚC, 2026-12-09 22:21 UTC)
  E051-cab còn bộ đọc vị trí mức token, thứ không chứng minh được giá trị (E050 v2: `v2-ca` 0,806 so với `c` 0,809). Theo §5, bỏ.
  - `E051-cb` = cạnh tranh + người ngữ cảnh + so khớp cosine; không đọc token.
  - Bước 1 (membership, TRAIN ngoài fold): micro ≥ `E051-cab` − 1 điểm (quy tắc chọn v5).
  - Bước 2 (đầu-cuối): bank E055 → `H-core` so với `G-core` theo §6 (ΔFull ≥ −0,5, ΔMacro ≥ −0,7, case ≥ −1,5, probe ≥ −2).
  - Đạt cả hai thì kiến trúc cuối dùng E051-cb; không thì giữ G-core.
  - **Bộ ablation cuối** (Z-*, có VAL để báo cáo) chạy trên bank thắng.

  ### E055 · Kết quả: phần đọc token GIỮ LẠI (2026-12-09 22:28 UTC)
  `E051-cb` (bỏ đọc vị trí mức token): micro TRAIN 0,818 | album giữ lại 0,828, so với `E051-cab` 0,831 | 0,842.
  Kém 1,3 điểm, vượt cửa sổ 1 điểm, nên **giữ `E051-cab`** theo quy tắc ghi trước. Không dựng bank E055. Kiến trúc cuối giữ **G-core** (bank E054).
  **Ghi chú.** Trong dạng so khớp cosine chuẩn hoá, phần đọc token có giá trị đo được (+1,3 micro). Trong dạng không chuẩn hoá của E050 v2 thì không (0,806 so với 0,809).
  Thành phần này nay có bằng chứng để ở lại. Ablation grounding đầy đủ cho bài báo:
  - E047 → E050-c (+1,0, loss cạnh tranh);
  - → E051-c (so khớp cosine chuẩn hoá);
  - → E051-cb (+ người ngữ cảnh);
  - → E051-cab (+ đọc token, +1,3).
  Bộ ablation cuối (Z-*) chạy trên bank E054.

  ### KIẾN TRÚC CUỐI G-core — bộ ablation cuối có VAL (2026-12-09 23:28 UTC) final/r32*.out.json (`final/`)

  Bank E054 (grounding thống nhất học được). Z-core tái lập G-core (VAL 70,19 so với 70,17).
  Mỗi arm bỏ đúng một thành phần. VAL: 2 seed D × 3 seed fit, đọc sau khi kiến trúc đã khoá, chỉ để báo cáo.

  | arm | TRAIN Full (Δ, CI) | VAL Full | VAL Macro | VAL IND | VAL GROUP | VAL DUAL | VAL REL | VAL gắn − dời |
  |---|---|---|---|---|---|---|---|---|
  | **Z-core** | 70,98 | **70,19** | **64,75** | 73,20 | 63,32 | **64,47** | 58,00 | **+4,00** [+2,97, +5,13] |
  | bỏ SGTS | −0,10 [−0,48, +0,24] | 69,93 | 64,24 | 73,03 | 63,62 | 59,79 | **60,52** | +3,69 |
  | bỏ phần dư bộ đọc | −1,34 [−1,98, −0,77] | 67,82 | 61,20 | 71,47 | 59,60 | 58,86 | 54,85 | +3,67 |
  | bỏ max (∃) | −0,38 [−0,76, −0,03] | 69,12 | 62,85 | 72,54 | 63,04 | 58,99 | 56,81 | +3,01 |
  | bỏ điểm ảnh D | −1,44 [−1,93, −0,84] | 69,28 | 64,20 | 72,08 | 64,05 | 63,40 | 57,26 | +5,61 |
  | phá binding | −0,90 [−1,38, −0,46] | 68,23 | 61,56 | 71,88 | 60,66 | 57,13 | 56,55 | −0,24 |
  | seed fit 7 | +0,20 [−0,20, +0,55] | – | – | – | – | – | – | – |

  TRAIN, các case có ý nghĩa:
  - bỏ SGTS: DUAL −2,78, probe_bind DUAL −21,3, probe_role DUAL −30,3;
  - bỏ bộ đọc: DUAL −4,13, IND −1,21;
  - bỏ ∃: DUAL −2,93, probe_bind DUAL −10,4;
  - bỏ điểm ảnh D: IND −1,73;
  - phá binding: DUAL −3,73, IND −0,72.
  **Đọc.**
  1. Mọi thành phần được xác nhận trên **cả TRAIN và VAL**.
  2. **Binding là nguyên nhân**:
    - chỉ riêng việc dời điều kiện sang người khác đã mất −1,95 Full và −7,3 DUAL trên VAL;
    - mô hình học với điều kiện bị dời có gắn − dời ≈ 0, đúng như phải thế.
  3. **SGTS là con dao hai lưỡi trên VAL**: cần cho DUAL (−4,7 khi bỏ), nhưng hại REL (+2,5 khi bỏ).
    Khớp với lỗi đã đo của SGTS: view của Subject nhắc sau bị nén, nên mệnh đề quan hệ bị che. Đây là giới hạn rõ nhất và là hướng sau bài báo: ownership đối xứng cho quan hệ.
  4. Không thành phần nào bỏ được theo §6. Kiến trúc đã tinh gọn.

  ## KẾT THÚC CHIẾN DỊCH (2026-12-09 23:28 UTC)
  Điều kiện kết thúc ở §6 (chỉ đạo §9) **đã thoả**:
  - câu chuyện thống nhất từ định nghĩa RCR (grounding thống nhất → nối danh tính → φ chung trên cùng người với ∃/∀);
  - đóng góp xác nhận bằng đối chứng (bảng trên; grounding thước đo trung gian so với đầu-cuối; E053 chia sẻ bị bác bỏ có giải thích);
  - VAL 70,19 / 64,75, đạt ngưỡng so với C-core; binding kiểm trên VAL;
  - đã tinh gọn: bỏ trần, bỏ trừ median, bỏ regex grounding; mọi thành phần còn lại có giá trị đo được;
  - giới hạn có bằng chứng (REL, SGTS, DUAL·1 ở mức membership).
  Các hướng cải tiến hợp lý đã bão hoà:
  - gán token học được;
  - PGA và ngữ cảnh rộng;
  - chia sẻ Text–Person Alignment;
  - tinh chỉnh grounding riêng lẻ.
  Báo cáo cuối: [REPORT_SIGIR.md](REPORT_SIGIR.md). Không dùng official TEST ở bất kỳ bước nào.

  ---

  ### Hàng đợi (chưa làm): Subject nhiều người

  Người dùng chỉ ra (09-12-2026) một điểm yếu chưa khai thác: một Subject có thể gồm nhiều người, trong khi grounding E022 chỉ giải mã mô tả số ít.
  Thứ tự: hoàn tất chiến dịch tập trung hiện tại (E027 → khóa → VAL), rồi chẩn đoán trước khi thiết kế.


  ---

  ## 10. Mở lại theo chỉ đạo người dùng (2026-12-10): kiến trúc chung, tham số riêng; vì sao toàn cảnh chưa tốt

  > Người dùng: "ta không dùng chung tham số nhưng dùng chung kiến trúc cho cả 2 bên thì hợp lí không, vì như vậy kiến trúc nhìn thống nhất hơn. Và hãy thử thêm hoặc tìm hiểu và tối ưu tại sao tối ưu toàn cảnh lại chưa tốt."

  G-core vẫn là kiến trúc khoá. Mọi arm dưới đây chạy TRAIN cross-fit trên bank `e054`, so cặp với `Z-core` (= G-core, seed fit 0, đã có trong store).
  Không đọc TEST. VAL chỉ đọc một lần cho ứng viên đạt tiêu chí, theo tiêu chí khoá đã dùng (so với G-core VAL: Full ≥ −1, Macro ≥ −1, mỗi case ≥ −2).

  ### E056 · Một toán tử so khớp, hai thể hiện với tham số riêng (ĐĂNG KÝ TRƯỚC)
  **Động cơ.** E053 cho thấy xung đột nằm ở *tham số và nguồn giám sát*, không chắc nằm ở *dạng* toán tử. Hiện hai bộ đọc khác dạng:
  grounding dùng `a·cos + c·cos + 4·cos(L d, V_b f_b + V_h f_h)` (so khớp chuẩn hoá); bộ đọc điều kiện dùng `cos + (Aᵀv)·(B_sᵀ f_s)` (song tuyến không chuẩn hoá).
  **Giả thuyết H56.** Bộ đọc điều kiện có thể dùng đúng dạng của grounding, với tham số riêng học từ loss xếp hạng, mà không mất gì:
  `c_s(v, j) = cos(v, f_j^s) + g_s · 4·cos(L_C v, V_Cb f_j^body + V_Ch f_j^head)`, g khởi tạo 0 (neo vào cosine đóng băng).
  L, V ở bước của bộ đọc (3e−5); g ở bước nhanh (3e−3). Không có bộ đọc song tuyến.
  **Arm:** `U-cos16` (hạng 16, bằng bộ đọc hiện tại), `U-cos48` (hạng 48, bằng grounding).
  **Tiêu chí (§6, như mọi bước đơn giản hoá/hợp nhất):** so với `Z-core`: ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case < −1,5, probe binding không giảm quá 2.
  Đạt thì kiến trúc dùng **một toán tử so khớp neo cosine** cho cả grounding lẫn đọc điều kiện (khác tham số); nếu cả hai đạt, chọn hạng 16 (gọn hơn). Sau đó đọc VAL một lần.
  Không đạt thì ghi: hai thể hiện cần dạng khác nhau, và bài báo nêu nguyên lý chung, không phải dạng chung.

  ### E057 · Vì sao toàn cảnh chưa tốt (ĐĂNG KÝ TRƯỚC)
  **Bằng chứng cũ.** E032/E033: bộ đọc câu ↔ toàn ảnh trong ρ cho +0,9–1,0 Full TRAIN nhưng DUAL −0,4 đến −1,3. E049 `C-global`: GROUP +1,78, DUAL −1,09.
  E048/E049: vùng neo giữ binding nhưng không tăng truy hồi. E036: vector cả câu gần như mù vai (cos 0,977 với câu đổi vai).
  **Ba cơ chế cạnh tranh (đều kiểm được):**
  - **M1 · Mù vai.** Điểm toàn ảnh giống nhau cho cùng những người với phân công điều kiện khác. Tăng trọng số của nó làm giảm phân biệt ở DUAL.
    Dự đoán: trong DUAL, phần điểm toàn ảnh *ngoài S_D* gần như không tách được ảnh đúng khỏi ảnh "đúng người, sai điều kiện" (AUC_C ≈ 0,5); ở IND/GROUP thì có.
  - **M2 · Hợp nhất mù văn bản.** ρ không thấy văn bản, nên chỉ có *một* trọng số toàn cảnh cho mọi query: lợi cho câu nói về cảnh, hại cho câu nói về hành động của từng người.
    Dự đoán: trọng số toàn cảnh điều khiển bởi văn bản (`S-gate`) hơn trọng số hằng (`S-lin`) ở DUAL, và hơn đối chứng văn bản xáo trộn (`S-gate-shuf`).
  - **M3 · Trùng lặp.** S_D đã chứa điểm câu ↔ toàn ảnh (thành phần caption của D). Điểm thô thêm vào không có thông tin mới; lợi ích chỉ đến từ phần học được.
    Dự đoán: `S-rho-raw` ≈ 0; AUC phần dư (sau khi trừ S_D) gần 0,5 hơn nhiều so với AUC thô.
  **E057-D (chỉ đo, không fit):** e057_scene_diag.py (`../../scripts/experiments/sigir/remote/e057_scene_diag.py`), AUC_C và AUC_W của điểm toàn ảnh thô, của S_D, và của phần dư sau khi trừ S_D, theo case.
  **Arm (cùng toán tử so khớp như E056, thể hiện thứ ba: câu ↔ vector toàn ảnh đóng băng; mọi arm trên cấu hình G-core):**
  - `S-rho-raw`: cosine thô, z-score theo Top-500 của query, làm đầu vào thứ 6 của ρ (M3);
  - `S-rho`: cosine + so khớp học được hạng 16 (g khởi tạo 0) vào ρ (≈ E032 trên G-core);
  - `S-lin`: như trên nhưng cộng thẳng `b·sc` (trọng số hằng, mù văn bản);
  - `S-gate`: cộng `(b + wᵀu)·sc`, u là vector câu, w khởi tạo 0 (trọng số theo văn bản; không chia nhánh theo case);
  - `S-gate-shuf`: như `S-gate` nhưng cổng đọc câu của query khác (đối chứng).
  **Tiêu chí chấp nhận vào kiến trúc (ghi trước; đây là *thêm* thành phần nên chặt hơn §6):** so với `Z-core`: Full tăng với CI không chứa 0,
  **DUAL không giảm** (ước lượng ≥ −0,5 và cận dưới CI ≥ −1,5), probe binding không giảm quá 2. Nếu nhiều arm đạt, chọn arm gọn nhất.
  Riêng M2 được xác nhận khi `S-gate` > `S-lin` và `S-gate` > `S-gate-shuf` ở Full hoặc DUAL với CI không chứa 0.
  Arm đạt sẽ đọc VAL một lần (chỉ khi đạt). Không arm nào đạt thì kết luận cơ chế từ E057-D và các so sánh, ghi vào bài như giới hạn có giải thích.
  **Phân công:** GPU1: E057-D, `U-cos16`, `U-cos48`, `S-gate`, `S-gate-shuf`. GPU2: `S-rho-raw`, `S-rho`, `S-lin`. So sánh chéo chạy lại trên GPU1 từ các file per-query.

  ### E058 · Tương tác box ↔ toàn ảnh: attention neo vào người trên mọi patch (ĐĂNG KÝ TRƯỚC, 2026-12-10 ~02:20 UTC)
  > Người dùng: "Ý tôi là học tương tác giữa mỗi box với toàn ảnh, chứ bây giờ nó đang bị giới hạn hoàn toàn trong box."

  **Vì sao các thử trước chưa phải là điều này.**
  - E032/E033 và `C-global`: vector toàn ảnh *không phụ thuộc người*; mọi box nhận cùng một bằng chứng.
  - E049 (PGA): bằng chứng là hỗn hợp của 5 vùng *cố định* (hộp ×1…×3, toàn ảnh), trọng số chỉ do văn bản quyết định.
    Không phụ thuộc *nội dung* ảnh, không có hướng. Lý do lúc đó là chi phí: attention liên tục trên patch cần lưu V của mọi patch (8,9 GB), và phép gộp tuyến tính u_p thua đầu MAP (G4).
  - **Lối ra:** view Subject của G-core đóng băng, nên độ khớp `s_kp = cos(v_k, u_p)` của từng (query, Subject, ứng viên, patch) có thể tính sẵn.
    Attention học được khi đó làm việc *trong không gian điểm*: mỗi box nhìn mọi patch của ảnh, không cần gộp đặc trưng (tránh G4), không chạy lại tháp ảnh.
    `u_p` là đầu ra *chính xác* của đầu MAP khi chỉ nhìn patch p (sai số 2,9e−6).

  **Mô hình.** Với người j trong ảnh ứng viên và Subject k (view v_k), trên mọi patch p (lưới 16×16):
  ```
  d_jp = (tâm patch p − tâm box j) / kích thước box j                      (toạ độ tương đối với box)
  a_p  = softmax_p( −½ ‖(d_jp − μ_k) / σ_k‖² + γ_k · s_kp )               (prior không gian neo vào box × khớp nội dung)
  e_kj = Σ_p a_p · s_kp                                                    (bằng chứng: "điều kiện của k thấy ở đâu quanh/từ j")
  μ_k = M v_k (hướng), log σ_k = S v_k + σ₀ (phạm vi), γ_k = softplus(w·v_k + γ₀) (độ nhạy nội dung): tuyến tính theo view Subject
  ```
  - `e_kj` là kênh φ thứ tư, cạnh `c_body`, `c_head` (crop giữ nguyên). Binding giữ theo cấu trúc: e phụ thuộc box của *chính* j.
  - Bao gồm các trường hợp riêng: σ nhỏ → trong box; σ → ∞ → toàn ảnh (không neo); μ ≠ 0 → nhìn có hướng (trái/phải của người), cần cho REL.
  - Khởi tạo: σ = 0,5 (cỡ box), μ = 0, γ ≈ 0,13. Không chia nhánh theo case; không thêm backbone (cùng SigLIP 2 đóng băng).
  - Ảnh không có patch (không thuộc 22.643 ảnh đã letterbox): kênh lấy giá trị crop thân. Tỉ lệ phủ được ghi khi nạp.
  - Ảnh letterbox là JPEG (E039), nên `u_p` không trùng bit với cache sản xuất. Kênh này mới, dùng nhất quán cho TRAIN và VAL.

  **Arm (TRAIN cross-fit, bank e054, cấu hình G-core + kênh mới):**
  `BII` (đủ), `BII-shuf` (neo vào người khác cùng ảnh, cả huấn luyện lẫn chấm: đối chứng binding),
  `BII-iso` (μ = 0: không hướng), `BII-fixed` (μ, σ, γ không theo văn bản), `BII-global` (bỏ prior neo: attention chỉ theo nội dung, giống nhau cho mọi người trong ảnh).
  **Tiêu chí (ghi trước; thêm thành phần):** `BII` so với `Z-core`: Full tăng với CI không chứa 0; DUAL ≥ −0,5 và cận dưới CI ≥ −1,5; probe binding không giảm quá 2;
  **và `BII` > `BII-shuf` (Full, CI không chứa 0)**: lợi ích phải gắn với đúng người. Đạt thì đọc VAL một lần.
  Phụ (diễn giải, không dùng để chọn): `BII` > `BII-iso` ở REL hoặc probe_role REL; `BII` > `BII-fixed`; σ, μ, γ học được theo case (hình cho bài).
  Nếu `BII-fixed` cách `BII` không quá 0,3 Full thì chọn `BII-fixed` (gọn hơn).

  ### E056 + E057 · Kết quả (2026-12-10 02:35 UTC) [e017x/r33c.out.json, e057/diag.json, e057/diag2.json]

  TRAIN cross-fit, Δ so với `Z-core` (= G-core), CI 95% theo album.

  | arm | ΔFull | ΔIND | ΔGROUP | ΔDUAL | ΔREL | Δprobe_bind DUAL | Δprobe_role DUAL | gain học được |
  |---|---|---|---|---|---|---|---|---|
  | `U-cos16` (dạng grounding, tham số riêng) | **−3,65** [−4,25, −3,08] | −3,57 | −4,17 | −4,81 | −2,75 | −6,1 | −9,7 | 0,07 / −0,10 |
  | `U-cos48` | **−9,19** | −9,43 | −9,22 | −9,32 | −7,13 | −6,9 | −13,6 | −0,14 / 0,15 |
  | `S-rho-raw` (cos toàn ảnh thô vào ρ) | +0,22 [−0,18, +0,60] | −0,05 | +1,01 | +0,32 | +1,49 [−0,08, +2,96] | −2,7 | **−6,1** [−9,3, −2,5] | – |
  | `S-rho` (+ so khớp học được) | −3,37 | −3,63 | −1,04 | −4,01 | −3,10 | +1,3 | −1,0 | 0,08 |
  | `S-lin` (trọng số hằng) | −2,26 | −2,22 | −1,55 | −3,34 | −2,29 | −1,5 | −1,6 | 0,19 |
  | `S-gate` (trọng số theo câu) | −2,27 | −2,47 | −1,38 | −2,25 | −1,65 | −0,8 | −5,2 | 0,09 |
  | `S-gate-shuf` | −2,59 | −2,91 | −1,35 | −1,74 | −1,99 | −0,7 | −5,7 | 0,10 |

  **E056: H56 KHÔNG ĐẠT** (§6). Dạng so khớp chuẩn hoá học từ loss xếp hạng thua bộ đọc song tuyến 3,6 điểm (hạng 48 thua 9,2), ID-R@1 giảm 4–10.
  **E057: không arm nào đạt tiêu chí chấp nhận.** `S-rho-raw` gần đạt về Full nhưng trượt (CI chứa 0) và làm phép thử vai DUAL giảm 6,1 (binding).

  **Chẩn đoán chung cho mọi arm học được (E056 và E057 dùng so khớp chuẩn hoá):**
  - Gain học được chỉ 0,07–0,19, nhưng `4·cos(L·, V·)` trong không gian ngẫu nhiên hạng r có độ lệch chuẩn khoảng 0,25. Cosine đóng băng của SigLIP chỉ dao động khoảng 0,03.
  - Sau chuẩn hoá theo moment (tính lúc gain = 0), một gain 0,1 đã thêm *hàng chục* độ lệch chuẩn nhiễu.
  - Gain ở bước học nhanh (3e−3) đạt mức đó sau vài chục bước, trước khi L, V (bước 3e−5) kịp học điều gì.
  - Bộ đọc song tuyến của G-core không gặp vấn đề này: B khởi tạo 0 *và* học ở 3e−5, nên phần dư lớn dần từ 0.
  - Đây là **lỗi về thang đo của thiết kế neo**, không phải bằng chứng rằng dạng chuẩn hoá vô dụng. Cùng lý do giải thích vì sao `S-rho` (học) thua `S-rho-raw` (thô) 3,6 điểm.
    E056 vẫn được ghi là không đạt theo đăng ký. Bản sửa (gain ở bước của bộ đọc) là arm mới, đăng ký ở E059.

  **Vì sao toàn cảnh chưa tốt: bằng chứng hiện có.**
  1. E057-D: điểm toàn ảnh (câu ↔ vector toàn ảnh) có AUC_C 0,86–0,94; phần ngoài S_D vẫn 0,86–0,94; tương quan với S_D chỉ khoảng 0,28.
    **M1 (mù vai, theo AUC) và M3 (trùng S_D) bị bác bỏ** như đã đăng ký.
  2. E057-D2 (so với điểm G-core ngoài fold): phần ngoài G-core vẫn có AUC_C 0,84–0,91. Nhưng **cộng toàn ảnh với một trọng số cố định:**
    - IND, GROUP, REL tăng +0,2 đến +0,9 AP ở trọng số nhỏ (0,05–0,1 × độ lệch chuẩn G-core);
    - **DUAL giảm đơn điệu**: −0,3 / −1,3 / −3,2 / −6,5 ở trọng số 0,05 / 0,1 / 0,2 / 0,4. Cả hai seed D như nhau.
  3. Diễn giải: AUC đo trung bình trên *mọi* cặp (phần lớn là cặp dễ). AP do đầu bảng xếp hạng quyết định, nơi G-core đã tách được.
    Ở DUAL, các âm bản khó ở đầu bảng là ảnh có *cả hai* hành động nhưng sai người. Vector cả câu trộn điều kiện của hai Subject, nên chấm chúng cao như ảnh đúng.
    Tức là **M1 đúng ở dạng tinh hơn: toàn ảnh mù vai ở đầu bảng xếp hạng, không phải trung bình.** Phép thử vai DUAL −6,1 của `S-rho-raw` là bằng chứng trực tiếp.
  4. **M2** (hợp nhất mù văn bản): về hình thức, tiêu chí ghi trước đạt (`S-gate` > `S-lin` ở DUAL +1,08 [0,06, 2,22]; `S-gate` > `S-gate-shuf` ở Full +0,31 [0,12, 0,50]).
    Nhưng hiệu ứng nhỏ, đo trên kênh toàn cảnh đã hỏng (−2,3 so với G-core), và cổng gần như **không khác nhau theo case** (2,00–2,08). Chỉ là bằng chứng yếu.
  5. **Hệ quả thiết kế:** bằng chứng ngoài box phải *gắn với người* (đúng như ý người dùng: tương tác box ↔ toàn ảnh, E058), không đi qua một điểm mức ảnh.

  ### E059 · Kết hợp điểm mạnh của hai nhánh, cùng kiến trúc, khác tham số (ĐĂNG KÝ TRƯỚC, 2026-12-10 ~03:55 UTC)
  > Người dùng: "Về việc dùng chung kiến trúc nhưng khác tham số ở 2 nhánh, hãy suy nghĩ có thể thử kết hợp những điểm hay từ 2 nhánh để có được giải pháp tốt nhất."

  **Điểm mạnh đã chứng minh của mỗi nhánh:**
  - **Grounding (E051-cab):**
    - so khớp chuẩn hoá (khi giám sát dày);
    - **cạnh tranh loại trừ giữa các Subject** (CE trên {nền, Subject 1, Subject 2});
    - **tương phản trong tập** (mỗi thành viên thắng người không thuộc Subject cùng ảnh);
    - người ngữ cảnh (nhân không gian giữa các box);
    - giải mã MAP.
  - **Đọc điều kiện (G-core):** neo cosine đóng băng + phần dư lớn dần từ 0 (bền với giám sát thưa); φ chung danh tính–điều kiện; ∃/∀; listwise; SGTS.

  **Arm (mỗi arm chuyển *một* điểm mạnh sang nhánh kia; trên G-core, TRAIN cross-fit):**
  - `X-excl` (loại trừ, từ grounding): φ thấy thêm điều kiện của *Subject kia* trên cùng người, `c_k'(j)` thân và đầu, cùng bộ đọc. Bằng 0 với query một Subject.
    Một người khớp điều kiện của Subject kia hơn là bằng chứng chống lại việc gán cho Subject này. Nhắm DUAL/REL và phép thử vai.
  - `X-rel` (tương phản trong tập, từ grounding): thêm `c_k(j) − mean_{j' cùng ảnh} c_k(j')`: người này khớp điều kiện hơn những người xung quanh không.
  - `X-both`: cả hai.
  - `U-cos16-slow` (sửa E056 theo chẩn đoán thang đo, từ bộ đọc: lớn dần từ 0): dạng so khớp của grounding, nhưng gain ở bước của bộ đọc (3e−5).
    Đạt thì hai nhánh dùng *cùng một toán tử*, khác tham số và bước học. Bước học tỉ lệ với độ dày giám sát.
  **Tiêu chí (ghi trước):**
  - `X-*` (thêm thành phần): Full tăng với CI không chứa 0, DUAL ≥ −0,5 và cận dưới ≥ −1,5, probe binding không giảm quá 2. Phụ: probe_role DUAL/REL tăng.
  - `U-cos16-slow` (thay thế): §6 so với `Z-core`.
  - Nếu `X-both` không hơn arm đơn tốt nhất quá 0,3 Full thì chọn arm đơn.

  ### E058 · Kết quả từng phần (2026-12-10 04:15 UTC) [e017x/r34a.log]
  Δ so với `Z-core`, TRAIN cross-fit:
  - `BII`: Full **+0,01** [−0,01, +0,03]; DUAL 0,00; REL +0,08 [+0,01, +0,15]; probe_bind không đổi. Mọi số lệch dưới 0,1.
  - `BII-shuf` (neo vào người khác): Full +0,14 [−0,42, +0,64]; DUAL +0,26; REL +0,68 (n.s.); probe_bind DUAL −1,7 (n.s.). So với `BII`: +0,13 (n.s.).
  - Diễn giải tạm: neo sai không làm điểm giảm. Hoặc φ không dùng kênh này, hoặc attention không học ra khỏi box.
    Chưa kết luận về giả thuyết trước khi có E058-I (σ, μ, γ đã học, khối lượng attention trong/ngoài box, trọng số φ của kênh).

  ### Vận hành (ghi lại để không lặp lỗi)
  - 02:37–03:38: GPU2 đẩy bản đồ patch (5 GB) sang GPU1 qua ssh, nhưng tốc độ chỉ còn ~50 KB/s (trước đây ~4 MB/s). **GPU1 rảnh từ 02:35 đến 03:58.**
    Cách sửa: dừng việc chép; GPU1 tự dựng bản đồ TRAIN từ ảnh letterbox nó đang có (cùng SigLIP, cùng ảnh, nên bản đồ trùng; xong 03:58, phủ 100%). Bài học: không chép dữ liệu lớn giữa hai GPU; dựng tại chỗ.
  - `BII-shuf` mất 65 phút (`BII` 11 phút), trùng lúc tiến trình chép tranh CPU và đĩa. `BII-global` đang được theo dõi.
  - Hàng đợi GPU2 được sắp lại (`queue2o.sh`) để không ngồi chờ GPU1. Các script hàng đợi mới đặt tên `queue*.sh`; đây là bash thuần, không phải Orchestra.
  - Người dùng gửi ảnh dashboard Vast báo GPU2 (instance 64874928) VRAM 0/8 GB. Kiểm tra trực tiếp lúc 04:15: GPU2 đang 85%, 5.037 MiB, tiến trình r34a. Dashboard cập nhật chậm.
  - `BII-global` (attention chỉ theo nội dung, không neo; giống nhau cho mọi người trong ảnh): Full +0,26 [−0,19, +0,72], REL +0,73 (n.s.), probe_role DUAL −2,1 (n.s.); so với `BII` +0,25 (n.s.). Thời gian 28 phút.
  - 04:25: STATUS.md lại tự cập nhật. Script giám sát đã dừng từ 01:56 và chỉ nhận ra `e017_lab.py`; đã sửa và khởi động lại.

  ### E059 · Kết quả từng phần (2026-12-10 04:48 UTC) [e017x/r35b.out.json]
  - `X-rel` (tương phản trong ảnh): Full +0,23 [−0,11, +0,53]; REL +0,99 [−0,08, +1,88]; **probe_bind DUAL −2,36** [−4,79, −0,16]. **KHÔNG ĐẠT** (Full CI chứa 0; binding giảm quá 2).
  - `U-cos16-slow` (dạng so khớp chuẩn hoá, gain ở bước 3e−5): Full **−3,76** [−4,41, −3,17], ID-R@1 −3,6, gain học được chỉ 0,024. **KHÔNG ĐẠT.**
    **Đính chính chẩn đoán E056:** không chỉ do thang đo. Với dạng chuẩn hoá, `cos(L v, V f)` lúc khởi tạo là nhiễu thuần (L, V ngẫu nhiên).
    Gradient tới L, V tỉ lệ với gain, nên chúng chỉ học được *sau khi* gain đã khác 0, tức sau khi nhiễu đã vào.
    Dạng song tuyến `(Aᵀv)·(Bᵀf)` với B = 0 thì bắt đầu đúng bằng 0, và gradient tới B khác 0 ngay từ bước đầu: phần dư lớn dần theo hướng có ích.
    Grounding không gặp vấn đề này vì có giám sát dày mức người và học nhanh (1e−3).
    **Hệ quả:** dạng song tuyến khởi tạo 0 là dạng dùng được cho *cả hai* loại giám sát; dạng chuẩn hoá chỉ dùng được khi giám sát dày.

  ### Thay đổi hàng đợi theo kết quả (2026-12-10 05:10 UTC)
  - `BII` = G-core (+0,01), nên `BII-fixed` (μ, σ, γ không theo văn bản) không còn cho thêm thông tin. **Dừng `BII-fixed`** (đang chạy ~60 phút trên GPU1); r34c so sánh không có arm này.
  - r35a (`X-excl`, `X-both`) và E058-I chuyển sang GPU2 (đang rảnh).
  - GPU1 dùng cho E060 bên dưới.

  ### E060 · Một toán tử cho cả hai nhánh: grounding dùng dạng song tuyến khởi tạo 0 (ĐĂNG KÝ TRƯỚC, 2026-12-10 05:10 UTC)
  **Giả thuyết.** Toán tử `c(t, x) = cos(t, x) + (Aᵀt)·(Bᵀx)`, B khởi tạo 0, phục vụ được cả grounding (giám sát dày, bước 1e−3) lẫn đọc điều kiện (giám sát thưa, bước 3e−5, đã có trong G-core). Khi đó kiến trúc có **một toán tử so khớp văn bản–người**, khác tham số và tốc độ học.
  **Bằng chứng đã có (không chạy lại):** `E050v2-cab` chính là E051-cab với toán tử song tuyến khởi tạo 0 thay cho so khớp chuẩn hoá (mọi thứ khác như nhau). Membership ngoài mẫu micro 0,8192 so với 0,8311 (E050 v2 / E051).
  E054 cho thấy membership khắt khe hơn kết quả đầu-cuối, nên câu hỏi quyết định là đầu-cuối.
  **Giao thức.** Bank `e060` = bank e054 với `--membership-file e050/E050v2-cab.pt` (TRAIN ngoài fold, VAL fit trên toàn TRAIN; cùng định dạng). Lab cấu hình G-core, TRAIN cross-fit, so cặp với `Z-core` (bank e054).
  **Tiêu chí (§6, thay thế/đơn giản hoá):** ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case < −1,5, probe binding không giảm quá 2.
  Đạt thì đọc canonical VAL một lần; tiêu chí so với G-core VAL (70,19 / 64,75): Full ≥ −1, Macro ≥ −1, mỗi case ≥ −2.
  Đạt cả hai thì kiến trúc cuối dùng một toán tử (khoá lại thành `U-core`). Không đạt thì ghi: grounding cần dạng chuẩn hoá, và bài báo nêu "nguyên lý chung, dạng theo độ dày giám sát".

  ### E059 `X-excl` và E060 · Kết quả (2026-12-10 05:29 UTC) [e017x/r35a.log, e017x/r36.out.json]
  - `X-excl` (φ thấy điều kiện của Subject kia trên cùng người): Full +0,09 [−0,31, +0,45]; DUAL +0,25; REL −0,80 (n.s.);
    **probe_bind DUAL −2,26, REL −2,75** [−5,29, −0,11]. **KHÔNG ĐẠT** (Full n.s.; binding giảm quá 2).
    Cạnh tranh mang từ grounding (`X-excl`, `X-rel`) đều không giúp và làm yếu binding. Diễn giải: φ chung với ∃/∀ đã làm phần việc cạnh tranh;
    thêm kênh so với người khác cho φ thêm đường dựa vào người không phải người được gán.
  - **E060 `V-core`** (grounding song tuyến khởi tạo 0, E050v2-cab), so với `Z-core`: Full −0,06 [−0,31, +0,19]; Macro −0,41; IND +0,14, GROUP −0,84, DUAL −0,60, REL −0,33;
    probe_bind GROUP **−2,59** [−6,66, +1,32], probe_role DUAL −2,18 [−4,89, +0,62]. **KHÔNG ĐẠT §6** (hai probe dưới −2). Không đọc VAL, theo đăng ký.
    Grounding song tuyến gán nhiều thành viên hơn (nhiều nhất 8 so với 5; không có trần ở cả hai). Nhưng membership kém hơn ở DUAL, nên binding yếu đi.
  - **Kết luận cho câu hỏi "chung kiến trúc, khác tham số":** hai nhánh chung *nguyên lý*: cosine SigLIP đóng băng làm mỏ neo, cộng một hiệu chỉnh hạng thấp học được.
    *Dạng* hiệu chỉnh do độ dày giám sát quyết định, và cả hai chiều đều đã kiểm (E056/`U-cos16-slow` và E060):
    - giám sát dày, mức người (grounding): so khớp chuẩn hoá `κ·cos(L t, V x)` tốt hơn;
    - giám sát thưa, mức ảnh (xếp hạng): chỉ dạng song tuyến khởi tạo 0 `(Aᵀt)·(Bᵀx)` học được. Dạng chuẩn hoá khởi đầu bằng nhiễu thuần.

  ### Đọc VAL chỉ để báo cáo (đăng ký trước, 2026-12-10 05:50 UTC)
  Kiến trúc G-core đã khoá; các số này không dùng để chọn gì. Mục đích: bài báo có hàng VAL cho hai hướng âm tính quan trọng.
  - `S-rho-raw` (cosine toàn ảnh thô vào ρ; E057): GPU1, 3 seed fit.
  - `BII` (attention box ↔ toàn ảnh; E058): GPU2, sau hàng đợi hiện tại (chỉ GPU2 có bản đồ patch VAL).

  ### ⚠ E058 `BII` INVALID (lỗi cài đặt, phát hiện 2026-12-10 05:55 UTC)
  Arm `BII` khai báo `"bii": {}`. Dict rỗng được Python tính là False, nên `if self.bii:` **không bao giờ dựng kênh attention**: `BII` chính là G-core.
  Đây là lý do nó lệch đúng +0,008. Bị ảnh hưởng: `BII`, `smoke-B`, các hàng so với `BII` trong r34a/r34c, và lần đọc VAL chỉ để báo cáo r37b (đã dừng).
  **Hợp lệ** (dict khác rỗng nên kênh có dựng): `BII-shuf` (+0,14), `BII-iso` (+0,35 [−0,09, +0,81]), `BII-global` (+0,26). Đều n.s. so với `Z-core`.
  Sửa: mọi tuỳ chọn dạng dict kiểm tra bằng `is not None`. Arm đầy đủ chạy lại với tên `BII-v2` (spec như `BII`).
  E058-I cũng hỏng vì cùng lỗi; chạy lại sau `BII-v2`. Kết luận E058 hoãn tới khi có `BII-v2`.
  Các kết quả E059 khác: `X-both` Full +0,32 [−0,11, +0,72], DUAL +1,02 (n.s.), probe ổn định (−0,4 đến +0,6). **KHÔNG ĐẠT** (Full CI chứa 0).

  ## 11. Chỉ đạo người dùng (2026-12-10 05:55 UTC)
  > "Tiếp tục hoàn tất hàng đợi hiện tại, nhưng chưa kết thúc chiến dịch. (1) E060 gần như giữ nguyên Full mAP và các case, hai probe binding không đạt nhưng CI đều chứa 0: kiểm tra độ ổn định qua seed trên TRAIN theo protocol bổ sung đăng ký trước, không thay đổi tiêu chí cũ, không đọc VAL để cứu kết quả. (2) E058 chủ yếu là attention neo vào hình học box và văn bản: nghiên cứu tương tác thực sự giữa đặc trưng thị giác của từng người, văn bản và các patch toàn ảnh; ưu tiên thay thế hoặc mở rộng có nguyên lý bộ đọc hiện tại thay vì thêm kênh đặc trưng thủ công. Giữ G-core làm incumbent…"

  ### E060-S · Độ ổn định của E060 qua seed fit (protocol bổ sung, ĐĂNG KÝ TRƯỚC, 2026-12-10 06:00 UTC)
  **Không thay đổi:** E060 vẫn là KHÔNG ĐẠT theo tiêu chí gốc. Không đọc VAL trong E060-S.
  **Câu hỏi:** hai probe trượt ngưỡng (probe_bind GROUP −2,59, probe_role DUAL −2,18; CI chứa 0) là mất binding thật, hay nhiễu của một seed fit?
  **Arm thêm (TRAIN cross-fit):** `V-core-s7`, `V-core-s21` (bank e060), `Z-core-s21` (bank e054). Đã có: `V-core`, `Z-core`, `Z-core-s7`.
  **Phân tích:** với mỗi seed fit s ∈ {0, 7, 21}, hiệu ghép cặp theo query d_s = V(s) − Z(s); lấy trung bình trên 3 seed theo từng query; CI 95% bootstrap theo album.
  Báo cáo Full, Macro, bốn case, mọi probe; kèm Δ từng seed và độ lệch chuẩn giữa các seed. Script: e060_seeds.py (`../../scripts/experiments/sigir/remote/e060_seeds.py`).
  **Phân loại (ghi trước):**
  - **Thất bại ổn định**: ở trung bình 3 seed, probe_bind GROUP hoặc probe_role DUAL < −2 *và* cận trên CI < 0. Đóng E060.
  - **Không ổn định theo seed**: ở trung bình 3 seed, mọi điều kiện §6 đều thoả (Full ≥ −0,5, Macro ≥ −0,7, case ≥ −1,5, mọi probe ≥ −2).
    Khi đó E060 chỉ được ghi là "trượt ở seed 0, chưa kết luận". Muốn đi tiếp phải có một đăng ký mới với seed chưa dùng (3, 11) trên TRAIN. Không đọc VAL trong E060-S.
  - Trường hợp còn lại: **chưa phân định**; ghi lại, không đi tiếp.

  ### E061 · Bộ đọc ngữ cảnh theo người: tương tác người × văn bản × patch (ĐĂNG KÝ TRƯỚC, 2026-12-10 06:15 UTC)
  **Động cơ.** Theo chỉ đạo (2) ở §11. Trong E058, attention chỉ phụ thuộc hình học box và văn bản. Đặc trưng thị giác của chính người đó không tham gia.
  **Nguyên lý.** Crop của người `f_j` (ảnh) và view Subject `v_k` (văn bản) nằm trong cùng không gian căn chỉnh của SigLIP 2, nên `cos(v, f) = Σ_d v_d f_d`.
  Vector `f_j ⊙ v_k` là "phần nào của câu có mặt ở người này". Dùng nó làm query trên các patch thì attention phụ thuộc đồng thời cả ba: người, văn bản, patch.
  **Mô hình (thay bộ đọc, không thêm kênh).** Kênh thân của bộ đọc điều kiện trở thành:
  ```
  c_body(v_k, j) = (1 − α_k) · cos(v_k, f_j) + α_k · Σ_p a_jkp · cos(v_k, u_p)      (= v_k · f̃_j: crop được làm giàu bằng ngữ cảnh)
                  + (Aᵀv_k)·(B_bᵀ f_j)                                             (phần dư song tuyến của G-core giữ nguyên)
  a_jkp = softmax_p( −½‖(d_jp − μ_k)/σ_k‖²  +  γ_k cos(v_k, u_p)  +  η cos(f_j, u_p)  +  (Wᵀ n(f_j ⊙ v_k)) · K u_p )
  α_k = σ(a·v_k + a₀), a₀ = −3 (gần G-core lúc đầu); W khởi tạo 0, học ở bước của bộ đọc (3e−5): tương tác song tuyến dưới giám sát thưa (bài học E056/E060)
  ```
  - `K u_p`: chiếu 32 chiều của vector patch (SVD không định tâm; giữ tích vô hướng với mọi query trong không gian con). Ghi lại phần năng lượng giữ được.
  - `cos(f_j, u_p)`: tương tác người–patch đóng băng, tính sẵn cho mọi detection.
  - Mọi tham số khác như G-core. Không chia nhánh theo case. Không thêm backbone.
  **Arm (TRAIN cross-fit, bank e054):**
  - `PCR` (đủ);
  - `PCR-noperson` (η = 0, W = 0: attention chỉ theo hình học + văn bản, nằm trong bộ đọc);
  - `PCR-shuf` (box, đặc trưng và tương đồng của *người khác* cùng ảnh, cả khi huấn luyện lẫn khi chấm: đối chứng binding);
  - `PCR-unanch` (bỏ prior hình học: chỉ tương tác nội dung người × văn bản × patch).
  **Tiêu chí (ghi trước; thay đổi bộ đọc của incumbent):** `PCR` so với `Z-core`: Full tăng với CI không chứa 0; DUAL ≥ −0,5 và cận dưới ≥ −1,5; probe binding không giảm quá 2;
  **và `PCR` > `PCR-shuf` (Full, CI không chứa 0).** Phụ: `PCR` > `PCR-noperson` (đặc trưng thị giác của người có đóng góp).
  Đạt thì đọc VAL một lần (tiêu chí so với G-core VAL: Full ≥ −1, Macro ≥ −1, mỗi case ≥ −2, và Full không thấp hơn G-core).
  Nếu `PCR-noperson` hoặc `PCR-unanch` cách `PCR` không quá 0,3 Full thì chọn bản gọn hơn.

  ### VAL chỉ để báo cáo: `S-rho-raw` (2026-12-10 05:51 UTC) [e017x/r37a.out.json]
  3 seed fit 70,56 / 70,46 / 70,48. **Full 70,50, Macro 65,10**; IND 73,49, GROUP 64,65, DUAL 64,09, REL 58,17; ID-R@1 84,80; gắn đúng − dời +4,44 [+3,38, +5,68].
  So với G-core VAL (70,19 / 64,75; 73,20 / 63,32 / 64,47 / 58,00; +4,00): Full +0,32, Macro +0,35, GROUP +1,33, DUAL −0,38, REL +0,17.
  **Không thay đổi quyết định:** `S-rho-raw` trượt tiêu chí ghi trước trên TRAIN (Full +0,22 n.s.; probe_role DUAL −6,1). Lần đọc này đã đăng ký là chỉ để báo cáo.
  Đây là một chênh lệch VAL nhỏ, chưa kiểm định; không dùng để chọn. Hợp với E057-D2: toàn cảnh giúp GROUP, hơi hại DUAL.
  Phép thử vai DUAL trên VAL không được đo trong lần đọc này (chỉ có gắn đúng − dời).

  ### E060-S · Kết quả (2026-12-10 06:36 UTC) [e017x/e060s.json]
  Hiệu ghép cặp V-core − Z-core theo seed fit (TRAIN cross-fit):

  | | seed 0 | seed 7 | seed 21 | **trung bình 3 seed [CI album]** |
  |---|---|---|---|---|
  | Full | −0,06 | 0,00 | −0,16 | **−0,07** [−0,33, +0,17] |
  | Macro | −0,41 | −0,38 | −0,46 | −0,41 |
  | IND / GROUP / DUAL / REL | +0,14 / −0,84 / −0,60 / −0,33 | +0,22 / −0,98 / −0,25 / −0,51 | 0,00 / −0,50 / −0,75 / −0,57 | +0,12 / −0,77 / −0,54 / −0,47 (đều n.s.) |
  | probe_bind GROUP | −2,59 | −0,27 | +3,15 | +0,10 [−2,46, +2,80] |
  | probe_role DUAL | −2,17 | +0,33 | −0,93 | −0,93 [−2,96, +1,16] |
  | probe_bind IND / DUAL / REL | | | | −0,75 [−1,47, −0,01] / −0,71 / −0,27 |

  SD giữa các seed của ΔFull: 0,08.
  **Phân loại theo protocol ghi trước: KHÔNG ỔN ĐỊNH THEO SEED** (ở trung bình 3 seed, mọi điều kiện §6 đều thoả). E060 vẫn ghi là "trượt ở seed 0, chưa kết luận".
  **Đọc kết quả:** hai probe trượt ở seed 0 là nhiễu theo seed (probe_bind GROUP dao động −2,6 → +3,2).
  Nhưng GROUP, DUAL, REL **âm ở cả 3 seed** (khoảng −0,5; n.s.). Grounding song tuyến có xu hướng kém nhẹ và nhất quán, khớp với membership kém 1,2 điểm ở E050 v2.

  ### E060-C · Xác nhận trên seed chưa dùng (ĐĂNG KÝ TRƯỚC, 2026-12-10 06:55 UTC)
  Theo protocol E060-S: đăng ký mới với seed fit **3 và 11** (chưa dùng ở bất kỳ phân tích nào), chỉ TRAIN.
  Arm: `V-core-s3`, `V-core-s11` (bank e060), `Z-core-s3`, `Z-core-s11` (bank e054).
  **Tiêu chí:** trên trung bình 2 seed mới (cùng cách tính với E060-S): §6 thoả (Full ≥ −0,5, Macro ≥ −0,7, mọi case ≥ −1,5, mọi probe ≥ −2).
  Đạt thì `V-core` được ghi là "đạt §6 qua xác nhận độc lập": một toán tử song tuyến cho cả grounding lẫn đọc điều kiện, kém G-core không có ý nghĩa.
  **Không đọc VAL trong E060-C.** Việc đọc VAL một lần sau đó (nếu đạt) sẽ được đề xuất để người dùng quyết định, không tự động.
  Không đạt thì đóng E060.

  ### E058 · Kết quả cuối (2026-12-10 07:19 UTC) [e017x/r39.out.json, e058/inspect.json]
  `BII-v2` (arm đầy đủ, sau khi sửa bug), so với `Z-core`: Full **−0,29** [−0,76, +0,15]; IND **−0,53** [−1,04, −0,08]; GROUP −0,36; DUAL +0,52; REL +0,97 (n.s.);
  probe_bind DUAL +0,9, probe_role DUAL −1,6 (n.s.). So với `BII-shuf` (neo nhầm người): Full **−0,43** [−0,78, −0,05], dù probe_bind DUAL +2,7 [+0,05, +4,98].
  So với `BII-iso` −0,64; so với `BII-global` −0,55 (cả hai CI không chứa 0).
  **E058 KHÔNG ĐẠT.** Attention neo vào đúng người làm binding tăng, nhưng truy hồi không tăng (giống E049). Phiên bản đầy đủ còn kém các đối chứng gọn hơn.

  **E058-I: attention đã học gì** (fit trên toàn TRAIN):
  - σ₀ = (0,61; 0,26) box; theo case σ_x 0,50–0,88 nhưng **σ_y chỉ 0,04–0,05**: một dải ngang rất mỏng ở độ cao tâm box. GROUP rộng nhất (σ_x 0,88).
    Cổng theo văn bản *có* phân biệt case mà không được cho biết case.
  - Khối lượng attention: 42–61% trong box, 39–54% trong 2 lần kích thước box, ≤ 4% xa hơn.
  - γ (độ nhạy nội dung) chỉ 1,6–1,8. φ dùng kênh mới ngang các kênh khác (|w| 1,30 so với 1,13–1,42). Tương quan với crop thân 0,46–0,64.
  - **Nguyên nhân gốc:** cosine câu–patch có độ lệch chuẩn 0,045 (p1 −0,12, p99 +0,10). Với γ ≈ 1,7, số hạng nội dung chỉ dao động khoảng 0,08 trong logit: không đổi được softmax.
    **Attention vì vậy chỉ theo hình học**, đúng như người dùng nhận xét. SigLIP 2 được huấn luyện với nhiệt độ exp(logit_scale) = **112,9**; ở thang đó số hạng nội dung dao động khoảng 5.
    Khởi tạo γ ≈ 0,13 và học ở 3e−3 không bao giờ tới được thang đo của chính bộ mã hoá. Đây là lỗi thiết kế của E058, không phải bằng chứng rằng nội dung ngoài box vô ích.

  ### E061 · Sửa đổi trước khi có bất kỳ kết quả nào (2026-12-10 07:35 UTC)
  Các lần chạy E061 đầu tiên (r40b trên GPU1, smoke trên GPU2) **đã dừng trước khi có arm nào xong**: không có file per-query `PCR*`, không thấy số nào.
  **Sửa (do E058-I, không do E061):** mọi số hạng nội dung của attention nhân với nhiệt độ đã huấn luyện của SigLIP 2, `T = 112,9`:
  ```
  a_jkp = softmax_p( prior hình học + T·[ γ_k cos(v_k, u_p) + η cos(f_j, u_p) + (Wᵀ n(f_j ⊙ v_k))·K u_p ] ),   γ_k = softplus(w·v_k + γ₀), softplus(γ₀) = 1
  ```
  Như vậy mức khởi đầu của attention theo nội dung trùng với độ sắc mà SigLIP dùng cho so khớp ảnh–văn bản. η khởi tạo 0, W khởi tạo 0 (bước 3e−5). Mọi thứ khác, arm và tiêu chí của E061 giữ nguyên.

  ### E061 · `PCR-noperson` (2026-12-10 08:38 UTC) [e017x/r40b.log]
  Attention theo hình học + văn bản (đã nhân nhiệt độ SigLIP), nằm trong bộ đọc. So với `Z-core`:
  - Full +0,19 [−0,16, +0,55]; IND +0,35; **GROUP −1,61** [−2,90, −0,26]; DUAL −0,07; **REL +0,89** [+0,16, +1,56];
  - **probe_bind GROUP −2,72** [−4,52, −0,81]; probe_role REL +1,45 (n.s.).
  - Học được: α₀ −2,23 (α ≈ 0,10, tăng từ 0,047), softplus(γ₀) 0,63 (× T ≈ 71), σ₀ ≈ (0,60; 0,43) box.
  - Lần đầu một cơ chế nhìn ngoài box làm REL tăng có ý nghĩa. Nhưng GROUP và binding GROUP giảm có ý nghĩa, nên arm này không đạt tiêu chí (đây chỉ là đối chứng; arm chính là `PCR`).

  ### E061 · `PCR` (arm chính) (2026-12-10 10:04 UTC) [e017x/r40a.log]
  Tương tác người × văn bản × patch, nhân nhiệt độ SigLIP. So với `Z-core`:
  - Full **−0,11** [−0,64, +0,42]; IND −0,05; GROUP −0,17; DUAL −0,61; REL −0,12 (đều n.s.); ID-R@1 −0,16.
  - **Binding tăng có ý nghĩa:** probe_bind DUAL **+2,76** [+0,13, +5,16]; probe_role DUAL **+3,06** [+0,41, +6,01]; probe_bind REL +2,29 và GROUP +1,46 (n.s.).
  - Học được: α ≈ 0,10 (α₀ −2,15); softplus(γ₀) ≈ 0,62 (× T ≈ 70); **η = −0,118 (× T ≈ −13)**: attention *tránh* các patch giống chính người đó và tìm ngữ cảnh khác người. σ₀ ≈ (0,65; 0,54) box.
  - So với `PCR-noperson` (+0,19 Full, REL +0,89, GROUP −1,61, probe_bind GROUP −2,72): thêm đặc trưng của chính người đó *gỡ được* thiệt hại ở GROUP và binding GROUP, và làm binding DUAL tăng; nhưng mất lợi ích ở REL.
  **Theo tiêu chí ghi trước: KHÔNG ĐẠT** (Full không tăng). Kết luận cuối chờ `PCR-shuf` (binding tăng có gắn với đúng người không) và `PCR-unanch`.
  Ghi nhận: đây là cơ chế nhìn ngoài box đầu tiên làm binding tăng có ý nghĩa mà không làm Full giảm có ý nghĩa.

  ### Vận hành (10:02 UTC)
  - Arm có khoá patch tốn ~2,5 giờ vì mỗi fold chấm lại *toàn bộ* TRAIN 3 lần (mỗi lần nạp khoá cho ~13,7 triệu người).
    Thêm tuỳ chọn `fast_score`: mỗi fold chỉ chấm query ngoài fold. Điểm số giống hệt; chỉ phép dời ngẫu nhiên của probe "moved" được gieo theo query đầu batch thay vì vị trí batch trong toàn TRAIN.
  - `PCR-unanch` (GPU1, đã chạy ~1 giờ, chưa có kết quả) dừng để GPU1 chạy E060-C trước. Chạy lại với `fast_score` (r42b) sau E060-C.
  - `PCR-shuf` chạy lại với `fast_score` (r42a, GPU2).

  ### ⚠ Mất GPU2 (2026-12-10 ~10:20 UTC)
  Người dùng báo GPU2 (instance 64874928) bị sập; ssh báo "Network is unreachable". Từ giờ mọi việc chạy trên GPU1.
  - **Mất:** file per-query của các arm chạy trên GPU2 (`PCR`, `BII-v2`, `BII-shuf`, `BII-global`, `X-*`, `S-*`…) và bản đồ patch VAL.
    Các `*.out.json` tổng hợp của r33b, r34a/c, r35a/b/c, r39 đã được chép sang GPU1 từ trước. `PCR` (r40a) chưa kịp chép; số tổng hợp của nó đã ghi ở trên.
    Không kết luận nào đã ghi bị ảnh hưởng.
  - `PCR-shuf` (đang chạy trên GPU2) mất, chưa có kết quả.
  **Kế hoạch trên một GPU (ghi trước):**
  1. Hoàn tất E060-C (đang chạy).
  2. E061: chạy lại `PCR` (`PCR-fs`) và `PCR-shuf`, kèm `Z-core-fs` làm mốc, cả ba với `fast_score` để so cặp nhất quán (spec r43). Tiêu chí E061 không đổi; mốc so sánh là `Z-core-fs`.
    `PCR-fs` cũng là lần tái lập của kết quả binding ở `PCR`.
  3. **Bỏ `PCR-unanch`** (đối chứng phụ). Lý do: `PCR` đã không đạt tiêu chí chính; ưu tiên tài nguyên cho đối chứng binding `PCR-shuf`. Đây là thu hẹp phạm vi do mất tài nguyên, không do kết quả của `PCR-unanch`.
  - 10:35 UTC: người dùng sẽ vắng đến tối. `PCR-unanch` (r42b, `fast_score`, như đăng ký gốc của E061) được xếp *sau* r43, để GPU1 không rảnh khi không ai theo dõi. Thứ tự ưu tiên không đổi.

  ### E060-C · Kết quả: ĐẠT §6 trên seed độc lập (2026-12-10 10:50 UTC) [e017x/e060c.json]
  V-core − Z-core, TRAIN cross-fit, seed fit 3 và 11 (chưa dùng trước đó):

  | | seed 3 | seed 11 | **trung bình 2 seed [CI album]** |
  |---|---|---|---|
  | Full | −0,19 | −0,01 | **−0,10** [−0,40, +0,19] |
  | Macro | −0,51 | +0,07 | −0,22 |
  | IND / GROUP / DUAL / REL | −0,01 / −1,04 / −0,29 / −0,70 | −0,06 / +0,31 / −0,02 / +0,04 | −0,03 / −0,36 / −0,16 / −0,33 (đều n.s.) |
  | probe_bind GROUP | +1,10 | +2,28 | +1,69 [−0,95, +4,48] |
  | probe_role DUAL | −1,58 | −1,02 | −1,30 [−3,19, +0,66] |
  | probe_bind IND / DUAL / REL | | | −0,94 [−1,72, −0,21] / +0,44 / +0,06 |

  **Theo tiêu chí ghi trước: ĐẠT §6** (Full ≥ −0,5, Macro ≥ −0,7, mọi case ≥ −1,5, mọi probe ≥ −2).
  `V-core` được ghi là **"đạt §6 qua xác nhận độc lập"**: một toán tử so khớp, cosine đóng băng + phần dư song tuyến khởi tạo 0, cho cả grounding lẫn đọc điều kiện; khác tham số và bước học. Kém G-core không có ý nghĩa.
  Lưu ý trung thực:
  - Ở 5/5 seed, ΔFull nằm trong −0,19 đến 0,00, và GROUP/DUAL/REL hơi âm ở 4/5 seed. V-core *không tốt hơn* G-core; nó chỉ đơn giản và thống nhất hơn ở mức toán tử.
  - probe_bind IND −0,94 có CI không chứa 0, nhưng nhỏ hơn nhiều so với ngưỡng 2.
  **Bước tiếp (theo đăng ký):** đọc VAL một lần cho V-core **chỉ khi người dùng quyết định**; tiêu chí VAL đã ghi ở E060 (so với G-core VAL: Full ≥ −1, Macro ≥ −1, mỗi case ≥ −2).
- 12:25 UTC: **người dùng duyệt đọc canonical VAL một lần cho `V-core`** (tiêu chí E060). Xếp sau r43, trước `PCR-unanch` (queue1c2). G-core vẫn là incumbent; đạt VAL chỉ có nghĩa V-core là phương án đơn giản hợp lệ.

## 12. Câu chuyện khoa học: tương tác người – toàn ảnh phía target có cải thiện RELATIONAL không? (chỉ đạo người dùng, 2026-12-10 ~12:40 UTC)
> "Vấn đề bây giờ không phải là tăng càng nhiều điểm càng tốt mà là tạo ra câu chuyện khoa học hay, ví dụ như tương tác người–patch bên ảnh target có cải thiện relational không."
> "Cứ cố gắng cải tiến quan hệ người vs toàn ảnh bên target trước, nếu cải thiện mạnh thì thay quan hệ người–người bên grounding."

**Bằng chứng đã có (seed 0):** mọi cách nhìn ngoài box đều làm REL nhích lên. `PCR-noperson` +0,89 [+0,16, +1,56] nhưng GROUP −1,61 và probe_bind GROUP −2,72.
`PCR` (thêm đặc trưng người): binding DUAL +2,8, nhưng REL −0,12. Phép thử vai REL ≈ 50–54 ở mọi cấu hình.

### E064 · Bằng chứng quan hệ nằm ở đâu (ĐĂNG KÝ TRƯỚC)
Mọi arm: cấu hình G-core + bộ đọc ngữ cảnh `PCR-noperson` (attention theo hình học + câu, × nhiệt độ SigLIP), `fast_score`, so với `Z-core-fs`.
- **H1 (tái lập):** `NP-s7`, `NP-s21` (seed fit 7, 21). Trung bình 3 seed của ΔREL (so với Z-core cùng seed) có CI không chứa 0. **Bác bỏ** nếu CI chứa 0.
- **H2a (nhân quả, người khác):** `NP-mask`: attention bị cấm nhìn các patch nằm trong box của *người khác* cùng ảnh.
  Lợi ích REL đến từ người khác nếu ΔREL(`NP-mask`) < ΔREL(`PCR-noperson`) với CI của hiệu không chứa 0. **Bác bỏ** nếu che người khác không làm REL giảm.
- **H3 (vai có hướng):** probe_role REL của mọi arm E061/E064. **Bác bỏ** "ngữ cảnh không giúp đọc vai" nếu probe_role REL tăng có ý nghĩa.
- **H4 (cơ chế):** phân tích attention theo case (khối lượng trên chính người đó / trên người cùng cặp Subject / trên người khác / nền). Script sau khi các arm xong.

### E065 · Attention neo cặp người theo danh tính (ĐĂNG KÝ TRƯỚC)
**Động cơ.** Nhìn ra ngoài mà không neo thì binding giảm (`PCR-noperson`); neo vào chính người đó thì mất REL (`PCR`).
Phía target có một thông tin mà grounding không có: **danh tính cho biết người nào trong ảnh ứng viên là của Subject kia.**
Bằng chứng quan hệ nên được đọc *trên đúng cặp*: binding giữ trong cả quan hệ.
**Mô hình.** Prior không gian của attention cho người j, view Subject k trở thành hỗn hợp hai mode:
```
prior_p = log[ (1 − β_k)·exp(−½‖(d_jp − μ_k)/σ_k‖²)  +  β_k·exp(−½‖(p − c*_{k'})/(σ_p·size_j)‖²) ]
c*_{k'} = Σ_j' softmax_j'(20 · max_{r'∈k'} id(r', j')) · tâm(j')      (vị trí mềm của người Subject kia, theo danh tính)
β_k = σ(b·v_k + b₀), b₀ = −2 (≈ 0,12); σ_p khởi tạo 0,75. Chỉ query hai Subject có mode thứ hai (giới hạn K = 1 tự nhiên, không phải nhánh theo case).
```
**Arm:** `PAR` (trên `PCR-noperson`), `PAR-shuf` (đối chứng: mode thứ hai đặt vào một người *ngẫu nhiên khác* trong ảnh, không theo danh tính).
**"Cải thiện mạnh" (ghi trước, điều kiện để mở rộng sang grounding):**
- trung bình 3 seed: ΔREL ≥ +1,0 với CI không chứa 0; ΔDUAL ≥ −0,5; ΔFull ≥ −0,3; mọi probe binding ≥ −2;
- **và** `PAR` > `PAR-shuf` ở REL với CI không chứa 0.
- Seed 7, 21 của `PAR` chỉ chạy nếu seed 0 cho ΔREL > 0 và `PAR` > `PAR-shuf` ở REL (ước lượng điểm). Nếu không, ghi kết quả âm và đóng hướng.
**Nếu đạt → bước grounding (đăng ký riêng sau):** cùng toán tử người–patch thay người ngữ cảnh box ↔ box trong grounding.
Tiêu chí: membership ngoài mẫu ≥ E051-cab − 0,01, rồi §6 đầu-cuối. Cần trích patch cho ảnh tham chiếu.
**Bỏ khỏi hàng đợi:** `PCR-unanch` và E062-D (không phục vụ câu hỏi này; E023 đã cho thấy grounding không phải nút thắt).

### E061 — kết quả `PCR-fs` (r43, GPU1, xong 12:59 UTC)
Tái lập `PCR` với `fast_score`; mốc là `Z-core-fs` (G-core, cùng chế độ chấm, 633 s). `PCR-fs` 7014 s. Khác biệt cặp, CI bootstrap theo album:

| `PCR-fs` vs | Full | IND | GROUP | DUAL | REL | probe_bind DUAL | probe_bind IND | probe_role DUAL |
|---|---|---|---|---|---|---|---|---|
| `Z-core-fs` | −0,11 [−0,63; 0,41] | −0,06 | −0,21 | −0,61 [−2,27; 1,18] | +0,02 | **+2,25 [0,17; 4,35]** | **+1,99 [0,73; 3,36]** | +2,29 [−0,49; 5,31] |
| `PCR-noperson` | −0,29 [−0,70; 0,11] | −0,41 | **+1,46 [0,32; 2,70]** | −0,56 | −0,82 [−1,86; 0,30] | **+2,96 [0,32; 5,76]** | +1,30 | +2,01 |

Tham số học được (fold cuối): softplus(γ0) ≈ 0,62, η·T ≈ −13 (né patch giống người đó), σ(α0) ≈ 0,10.
**Đọc:** tái lập được hai điều ở `PCR`: Full không tăng, và binding DUAL tăng có ý nghĩa (+2,25 so với +2,76 lần đầu). So với `PCR-noperson`, đặc trưng người khôi phục GROUP (+1,46) nhưng làm mất phần lớn mức tăng REL của nó (−0,82 n.s.). Điều này khớp với câu hỏi E064/E065: lợi ích REL đến từ ngữ cảnh *ngoài* người, còn binding đến từ việc neo vào người. Câu hỏi "lợi ích có gắn với người không" vẫn chờ `PCR-shuf`.

### E061 — kết quả `PCR-shuf` (r43, xong 14:56 UTC) và kết luận E061
`PCR-shuf` dùng đúng mô hình `PCR`, nhưng truyền vào đặc trưng người đã bị xáo (lấy từ người khác cùng đợt). Thời gian chạy 7007 s.

| `PCR-shuf` vs | Full | IND | GROUP | DUAL | REL | probe_bind DUAL | probe_bind IND | probe_role DUAL |
|---|---|---|---|---|---|---|---|---|
| `Z-core-fs` | +0,17 [−0,31; 0,64] | +0,35 | −0,48 | −0,57 | +0,01 | +0,50 [−1,09; 1,81] | −0,46 | +0,40 |
| `PCR-fs` | +0,28 [−0,12; 0,66] | +0,41 | −0,26 | +0,04 | −0,01 | **−1,75 [−3,44; −0,25]** | **−2,44 [−3,59; −1,38]** | −1,89 [−4,63; 0,56] |

Tham số học được (fold cuối): σ0 rộng hơn hẳn (log 0,58 / 0,33 so với −0,43 / −0,62 ở `PCR-fs`); η gần 0.
**Kết luận E061:**
- Mức tăng binding của `PCR` **gắn với đúng người**: xáo đặc trưng người làm mất nó (DUAL −1,75 và IND −2,44, cả hai có ý nghĩa). Kết quả này đã **tái lập** qua hai lần chạy.
- Khi không có thông tin người đúng, attention tự nới rộng, gần thành ngữ cảnh chung.
- Tuy vậy **không có lợi ích đầu-cuối**: Full −0,11 n.s.; các case cuối cùng không thay đổi. Vì vậy **không đạt tiêu chí bổ sung** (Full CI > 0). G-core vẫn là incumbent.
- Ghi vào câu chuyện: tương tác người × patch có điều kiện theo người làm tăng khả năng phân biệt đúng người ở probe, nhưng mức tăng ấy không chuyển thành mAP toàn ảnh. Giả thuyết: các probe đo những cặp nhiễu khó hiếm gặp trong ranking thật. E064/E065 (r44) kiểm tra nhánh REL.

### E060 — đọc canonical VAL một lần cho `V-core` (r36v, GPU1, xong 15:04 UTC)
Đọc theo tiêu chí ghi trước: so với VAL của G-core, cần Full ≥ −1, Macro ≥ −1 và mỗi case ≥ −2. Seed fit 0/7/21.

| canonical VAL | Full | Macro | IND | GROUP | DUAL | REL | same_id_ap | id_r1 |
|---|---|---|---|---|---|---|---|---|
| G-core (incumbent) | 70,19 | 64,75 | 73,20 | 63,32 | 64,47 | 58,00 | | |
| `V-core` | 69,98 | 64,63 | 72,95 | 63,21 | 64,60 | 57,76 | 79,56 | 85,23 |
| Δ | −0,21 | −0,12 | −0,25 | −0,11 | +0,13 | −0,24 | | |

**Kết luận: `V-core` ĐẠT.** Grounding và phía target dùng chung một dạng toán tử đối chiếu (bilinear, khởi tạo 0) mà kết quả VAL tương đương G-core. VAL chỉ được đọc để kiểm tra, không dùng để chọn. G-core vẫn là incumbent về điểm số. `V-core` là phương án thống nhất hợp lệ cho bài.

### Hạ tầng — thêm GPU3 (15:10 UTC)
- Người dùng cấp thêm GPU3: RTX 3060 12 GB, 12 CPU, 31 GB RAM, đĩa 16 GB, /dev/shm 7 GB (cổng 17262). Môi trường torch 2.14.1 như GPU1.
- Cache được chép GPU1 → local → GPU3, khoảng 1,1 MB/s. Chép thẳng giữa hai server (cài khóa) không được cho phép. Thứ tự: thiết yếu (code, view, bank e054, checkpoint, npz đối chứng) → crops → keys → maps 4,7 GB, tổng khoảng 1,5 giờ.
- r44 bị dừng sau 7 phút và tách làm hai: GPU1 chạy `r44a` (`PAR`, `PAR-shuf`, `NP-mask`) từ 15:18; GPU3 chạy `r44b` (`NP-s7`, `NP-s21`) sau khi maps tới. Spec từng arm và tiêu chí E064/E065 không đổi.
- Lưu ý: GPU3 là RTX 3060, khác GPU1, nên mỗi so sánh cặp chỉ dùng mốc chạy trên cùng máy, hoặc mốc đã lưu sẵn (`Z-core-s7`/`-s21` lấy từ GPU1). Sai khác số học giữa hai loại GPU (không xác định ở mức 1e-3) ghi là giới hạn.

### E066 (đăng ký trước) — giải phẫu lỗi xếp hạng: vì sao probe binding tăng mà mAP không?
**Câu hỏi:** AP mà G-core mất trên TRAIN held-out đến từ đâu? Có ba nguồn:
- (a) ảnh sai danh tính đứng trên ảnh đúng (`same` = 0);
- (b) ảnh đủ danh tính nhưng sai điều kiện, vai hoặc quan hệ (`same` = 1, `full` = 0), là nơi cơ chế binding/ngữ cảnh có thể tác động;
- (c) ảnh đúng nằm ngoài Top-500.

**Cách đo:** lưu điểm held-out của G-core (r45 `Z-core-dump`, `fast_score`, GPU3). Trên CPU, tính AP khi bỏ riêng từng loại ảnh sai: oracle-ID bỏ (a), oracle-cond bỏ (b), và trần recall (c). Tính theo case, kèm CI bootstrap theo album. Chỉ dùng nhãn TRAIN.

**Giả thuyết:**
- H66a: (a) chiếm phần lớn AP bị mất ở IND/GROUP.
- H66b: (b) chiếm phần lớn ở DUAL/REL.
- H66c: (b) chiếm phần lớn AP bị mất, trong khi `PCR` chỉ đổi (b) rất ít. Nếu đúng, các probe dời điều kiện/đổi vai chỉ phủ một phần nhỏ lỗi (b) thật.

**Dùng kết quả thế nào:**
- Nếu oracle-cond tăng ít, hướng binding/ngữ cảnh có trần thấp trên mAP. Khi đó dừng mở biến thể patch.
- Nếu oracle-cond tăng nhiều mà `PCR` không chạm tới, cần xem mẫu định tính lỗi (b) để biết probe đang bỏ sót gì.

Đây là chẩn đoán, không chọn mô hình. Không dùng VAL hay TEST.
- 16:45 UTC (hạ tầng): chép qua máy local bị đứt lúc 15:21 khi phiên khởi động lại; mạng local buổi tối chỉ còn khoảng 60–160 KB/s. GPU3 đứng không 15:21–16:38. **Người dùng cho phép** thêm khóa của GPU3 vào authorized_keys của GPU1 (đã sao lưu `authorized_keys.bak-gpu3`). Chép thẳng GPU1 → GPU3 đạt khoảng 32 MB/s: 5,5 GB xong trong 4 phút, md5 khớp ở cả năm file. `r45` (E066) chạy từ 16:38; `r44b` chạy ngay sau đó.

### E066 — kết quả giải phẫu lỗi (r45 trên GPU3 xong 16:46; phân tích CPU 17:10 UTC)
`Z-core-dump` (G-core, `fast_score`) trên RTX 3060 tái lập `Z-core-fs` của GPU1: ΔFull +0,01 [−0,03; 0,05]. Phân tích: e066_anatomy.py (`../../scripts/experiments/sigir/remote/e066_anatomy.py`), số liệu: [e017/e066.json](specs/e066.json). AP held-out TRAIN, trung bình 2 seed D, CI bootstrap theo album. "Bỏ" một loại ảnh sai nghĩa là tính lại AP khi loại đó bị loại khỏi Top-500.

| case | AP | + bỏ ảnh sai danh tính | + bỏ ảnh đủ danh tính sai điều kiện | + bỏ cả hai (trần Top-500) | ảnh đủ danh tính trong số ảnh sai đứng trên ảnh đúng đầu tiên | top-1 đúng |
|---|---|---|---|---|---|---|
| ALL | 71,0 | +9,9 [8,7; 11,1] | +9,0 [7,4; 10,8] | +26,7 → 97,7 | 34 % | 65 % |
| IND | 71,7 | +9,8 | +8,3 | +26,0 | 34 % | 66 % |
| GROUP | 73,7 | **+12,8** | +6,9 | +25,5 | 31 % | 68 % |
| DUAL | 72,3 | +8,2 | **+11,6** [7,7; 16,2] | +25,4 | 32 % | 66 % |
| REL | 61,7 | +9,2 | **+14,0** [9,4; 19,6] | +34,5 | 37 % | 52 % |

**Đọc:**
- Mọi ảnh đúng đều đủ danh tính (`full` ⊆ `same`). Trần recall của Top-500 là khoảng 98 %, nên tầng 1 không phải nút thắt.
- Hai loại lỗi có độ lớn tương đương và **cộng siêu tuyến tính** (9,9 + 9,0 < 26,7): hai loại ảnh sai xen kẽ nhau ở đầu danh sách.
- **H66a** đúng một phần: GROUP do lỗi danh tính chi phối (12,8 so với 6,9); IND gần cân bằng.
- **H66b** đúng: ở DUAL và REL, lỗi "đúng người, sai điều kiện hoặc quan hệ" chiếm phần lớn (11,6 và 14,0).
- **H66c** không phải "trần thấp". Lỗi loại (b) để lại khoảng trống lớn (9–14 điểm), nhưng `PCR` chỉ đổi `same_id_ap` (thước đo đúng của loại lỗi này) +0,33 n.s. Vậy probe binding tăng mà mAP không đổi **không** phải vì loại lỗi này nhỏ. Nguyên nhân là các cơ chế binding/ngữ cảnh không chạm tới phần lớn lỗi (b) thật: những ảnh cùng người nhưng điều kiện khác. Đây là bài toán **nhận ra điều kiện trên đúng người**, không phải gán điều kiện cho người.
**Hệ quả cho hướng tiếp:** nút thắt của DUAL/REL là khả năng phân biệt điều kiện giữa các ảnh của cùng những người, tức chất lượng bằng chứng điều kiện. Không phải danh tính, không phải binding giữa người, cũng không phải recall. Bước tiếp theo hợp lý là mô tả xem các ảnh (b) này khác ảnh đúng ở điều kiện gì (E067, sẽ đăng ký).
- 17:30 UTC: người dùng đề xuất chuyển trọng tâm sang **Adaptive Person–Scene Interaction** (cùng kiến trúc cho Query và Target, tự học chọn ngữ cảnh, thay thế module thay vì thêm). Đánh giá của tôi: nên theo, nhưng là gom hướng §12 hiện tại lại. Dự kiến một toán tử attention người–toàn ảnh thay kênh đọc crop phía Target, kèm 5 đối chứng; phía Query chỉ cần đạt tiêu chí "không kém". Cách làm cụ thể **chờ người dùng chốt**; chưa đăng ký hay chạy gì mới. r44a/r44b vẫn tiếp tục.
- 17:20 UTC: **người dùng chốt hướng Adaptive Person–Scene Interaction** cho cả Query và Target, coi hiệu quả tính toán là tiêu chí thiết kế. Bản thiết kế: [APSI_DESIGN.md](APSI_DESIGN.md) gồm toán tử, giả thuyết H1–H7, các thí nghiệm E070-F → E074 và đối chứng. Đang **chờ người dùng duyệt** trước khi đăng ký và chạy. E067 tạm dừng.

## §13 — Adaptive Person–Scene Interaction (APSI), người dùng duyệt khoảng 17:30 UTC
- **Kết quả cuối của §12 trước khi dừng.** `PAR` (r44a, GPU1, 6803 s) so với `Z-core-fs`: Full +0,16 [−0,24; 0,56], REL +0,56 [−0,22; 1,32], GROUP −1,97 [−3,22; −0,57], `same_id_ap` +0,29 [0,01; 0,61]. So với `PCR-noperson`: REL −0,28 n.s. Mode người đóng vai kia học được β ≈ σ(−0,93) ≈ 0,28, nhưng không thêm lợi ích REL. `PAR-shuf`, `NP-mask` và các seed `NP` chưa chạy; r44b bị dừng giữa chừng. **E064/E065 không có kết luận đầy đủ.** Bằng chứng một phần: mode người đóng vai kia được thiết kế thủ công không hơn ngữ cảnh không có người. Vì vậy E072 (token người khác) để sau E071.
- **Người dùng duyệt thiết kế [APSI_DESIGN.md](APSI_DESIGN.md)** và yêu cầu dừng mọi nghiên cứu khác, tập trung vào APSI và tối ưu tự động đến khi đạt kết quả tốt. r44a và r44b dừng lúc 17:31.
- **Đăng ký trước:** giả thuyết H1–H7, các arm E070-F/E071/E073 và tiêu chí như trong thiết kế (mục 5–6). Chỉ chọn trên TRAIN cross-fit. VAL đọc một lần khi đã khóa, cần duyệt. Không dùng TEST.
- **Quy tắc tối ưu tự động.** Mỗi vòng chỉnh sửa phải có giả thuyết ghi trước khi chạy và một đối chứng tương ứng. Không quét siêu tham số mù. Thước đo chọn là Full/Macro và REL trên TRAIN cross-fit, kèm ràng buộc binding (probe) và chi phí. Mọi vòng, kể cả vòng thất bại, đều được ghi lại.

### E070/E071 — cài đặt và đăng ký vòng 1 (17:40 UTC, trước khi có kết quả)
- **E070 (cache):** e070_extract.py (`../../scripts/experiments/sigir/remote/e070_extract.py`) trích u_p chính xác (parity 2,9e-6) cho 22.643 ảnh TRAIN/VAL. Ba cơ sở (patch, text, joint) chỉ fit trên TRAIN; độ trung thực đo trên 300 query TRAIN × 100 ứng viên. Quy tắc chọn ghi trước: cơ sở có tương quan trong-ảnh cao nhất ở R = 64, rồi R nhỏ nhất trong {32, 64, 128} đạt ≥ 0,95 cả trong-ảnh lẫn toàn cục.
- **Toán tử:** tùy chọn `apsi` trong e042_lab.py (`../../scripts/experiments/sigir/remote/e042_lab.py`) (`apsi_context`), đúng như APSI_DESIGN mục 3.
  - Độ lệch vị trí tương đối có 33 ô: trong box, cộng 4 vòng log × 8 hướng theo đơn vị nửa box.
  - b0 được hiệu chuẩn trên một batch TRAIN để token self chiếm khoảng 0,9 khối lượng lúc bắt đầu.
  - Bộ đọc của G-core áp dụng cho mọi token.
  - Thống kê chuẩn hóa x tính như G-core.
- **Độ lệch so với thiết kế (ghi trước khi có kết quả):**
  - (1) Arm `top32` bị bỏ: chọn top-k không giảm chi phí, vì vẫn phải tính toàn bộ logit. Thay bằng so sánh **lưới 16×16 với 8×8**: token cảnh 32 px, chi tiết của người đã có trong crop. Đây là phép so sánh hiệu quả thực.
  - (2) Arm `exact` dời sang sau vòng 1; độ trung thực được đo ngoại tuyến bằng E070-F.
  - (3) Các đối chứng chạy trên lưới 8×8. Nếu A16 hơn A8 rõ rệt (REL hoặc Full ≥ +0,3), chạy lại các đối chứng chính trên lưới 16.
- **Vòng 1 (seed 0, TRAIN cross-fit, `fast_score`, mốc `Z-core-fs`):**
  - GPU1 `r71a`: `A16`, `A8`, `A8-pshuf`, `A8-nopos`.
  - GPU3 `r71b`: `A8-sshuf`, `A8-noperson`, `A8-noself`.
  - Smoke 20 bước để đo tốc độ trước.
  - Tiêu chí như APSI_DESIGN mục 5. Bước tiếp theo theo quy tắc mục 6: seed 7/21 nếu ΔREL > 0 và A > `sshuf`; nếu không, một chỉnh sửa có giả thuyết ghi trước.
- **E070-F kết quả (17:41 UTC)**, trên 300 query TRAIN × 100 ứng viên; số liệu: `e070-fidelity.json`.

  | cơ sở, R | trong-ảnh (16×16) | trong-ảnh (8×8) | toàn cục | top-1 patch | tích người–patch |
  |---|---|---|---|---|---|
  | patch 64 / 128 | 0,870 / 0,929 | 0,876 / 0,935 | 0,912 / 0,955 | 0,29 / 0,46 | 0,963 / 0,985 |
  | text 64 / 128 | 0,935 / 0,972 | 0,933 / 0,972 | 0,945 / 0,979 | 0,51 / 0,67 | **0,463 / 0,498** |
  | joint 64 / 128 | 0,930 / 0,972 | 0,931 / 0,974 | 0,952 / 0,983 | 0,46 / 0,65 | 0,967 / **0,988** |

  - Quy tắc ghi trước chọn text/128: text hơn joint 0,005 ở R = 64, và chưa cơ sở nào đạt 0,95 ở R = 64.
  - **Độ lệch (ghi trước khi có bất kỳ kết quả truy hồi nào): dùng joint/128.** Quy tắc đã bỏ sót độ trung thực người–patch, dù script có đo. Số hạng đặc trưng người của APSI (W·(f⊙v) và η·f) cần đại lượng này, mà cơ sở text chỉ giữ được 0,50. Ở R = 128, joint bằng hoặc hơn text ở mọi chỉ số văn bản–patch (trong-ảnh 0,972 so với 0,972; toàn cục 0,983 so với 0,979).
  - Cơ sở patch của E061 (R = 32) chỉ có trong-ảnh 0,77, top-1 0,15. Vậy E061 đã dùng một biểu diễn patch kém hơn nhiều so với bây giờ.
  - Lưới 8×8 giữ độ trung thực bằng 16×16.
- 17:47 UTC: GPU1 dựng lại cache joint/128 → smoke → `r71a`. GPU3 chờ cache, kéo về rồi chạy `r71b`.
- **E071, chi phí và cài đặt lại (17:55–18:04 UTC, trước khi có kết quả truy hồi).** Đo bằng e071_bench.py (`../../scripts/experiments/sigir/remote/e071_bench.py`) trên GPU3: giây mỗi bước huấn luyện (2 seed D, batch 96), giây mỗi batch chấm 48 query, bộ nhớ đỉnh.

  | cài đặt | G-core | A8 | A8-noperson | A8-sshuf | A16 |
  |---|---|---|---|---|---|
  | v1: gom theo từng người, W hạng đầy đủ | 0,10 / 0,019 / 3,2 GB | 1,16 / 0,23 / 4,0 GB | 1,49* | | 4,37 / 0,46 / 5,1 GB |
  | v2: điểm văn bản/giá trị và khóa token tính theo ảnh; bảng ô vị trí và tích người–token tính sẵn theo người phát hiện (203.850 người) | | 0,60 / 0,071 | 0,31 / 0,032 | 0,74 / 0,094 | 1,16 / 0,125 / 10 GB |
  | v3: truy vấn người tách thành (f ⊙ v)·W1 = f·(diag(v) W1), một matmul nhỏ cho mỗi query | | **0,50 / 0,054 / 4,9 GB** | 0,31 / 0,032 | 0,69 / 0,082 | |

  (*) Số đo này trùng lúc `r71b` vừa khởi động trên GPU3 nên bị nhiễu.
  - Với v1, một arm A16 mất khoảng 6 giờ, A8 khoảng 1,6 giờ, vi phạm rõ H6. `r71a`/`r71b` bị dừng ngay sau khi khởi động. Không arm nào trong số đó cho kết quả.
  - **Thay đổi kiến trúc (ghi trước khi có kết quả truy hồi):** số hạng người × văn bản × token dùng **bilinear hạng 16**, q_jᵀk_t = (W1ᵀ unit(f_j ⊙ v))·(W2ᵀ z_t), với W1 khởi tạo 0, W2 ngẫu nhiên. Trước đó là W ∈ R^{768×128}. Hạng 16 nhất quán với bộ đọc hạng 16 của G-core. Tổng tham số thêm của APSI là khoảng 22k.
  - Chi phí v3 so với G-core: huấn luyện ×5, chấm ×2,8 (H6 đặt ngưỡng ×2: **vượt nhẹ**, ghi nhận), bộ nhớ đỉnh 4,9 so với 3,2 GB, cache 1,5 GB trên đĩa (chỉ lưới 8×8 nằm trên GPU, khoảng 0,37 GB).
  - A16 cần 10 GB, không chạy được trên GPU1 (8 GB), nên **hoãn** đến khi A8 cho thấy giá trị.
  - `A8-full` (bản v1, W hạng đầy đủ, làm mốc) bị dừng để nhường GPU1 cho các đối chứng. Phép so hạng đầy đủ với hạng 16 để sau.
- 18:04 UTC: vòng 1 (v3, lưới 8×8, R = 128, seed 0). GPU3 `r71c`: `A8`, `A8-sshuf`, `A8-pshuf`. GPU1 `r71d`: `A8-noperson`, `A8-nopos`, `A8-noself`. Dự kiến: GPU1 xong khoảng 19:55, GPU3 khoảng 20:30 UTC.
- 18:35 UTC — **`A8-noperson`** (GPU1, 1790 s) so với `Z-core-fs`: Full −0,30 [−0,79; 0,18], REL −0,15 [−1,43; 1,31], DUAL +0,26, GROUP −1,74 [−3,46; 0,24], IND −0,20, `same_id_ap` +0,17, probe đều n.s. (≥ −1,1). Tham số học được: softplus(γ0) ≈ 0,36 (giảm từ 0,5), b0 = 6,18. Ngữ cảnh chọn chỉ theo văn bản và vị trí **không giúp**. Điều này khớp với `PCR-noperson` trong cài đặt cũ, ngoại trừ REL (trước đó +0,89 ở 1 seed).
- 18:52 UTC — **`A8` (vòng 1, toán tử đầy đủ, GPU3, 2642 s): THẤT BẠI rõ.** So với `Z-core-fs`: Full −2,27 [−2,81; −1,72]; IND −2,14, GROUP −2,92, DUAL −3,00, REL −2,01, đều có ý nghĩa. id_r1 −2,81, `same_id_ap` −0,70, probe_role DUAL −3,28. Tham số: η ≈ 0, softplus(γ0) ≈ 0,37, b0 = 6,04.
  - So với `A8-noperson` (−0,30), số hạng đặc trưng người gây phần lớn thiệt hại.
  - **Chẩn đoán (giả thuyết):** trong softmax chung, khối lượng self là σ(ℓ_self − lse). Số hạng người (nhân T) làm logit token lớn lên → lse tăng → **crop bị đẩy khỏi kênh thân người**, mất bằng chứng điều kiện và gián tiếp làm hại danh tính ở đầu danh sách. Đây là lỗi thiết kế: gộp "nhìn vào đâu" với "dựa vào ngữ cảnh bao nhiêu".
  - Theo quy tắc đã ghi lại kế hoạch: các đối chứng của mô hình hỏng có giá trị thấp, nên `A8-sshuf`/`A8-nopos` (đang chạy) bị dừng. `A8-pshuf`, `A8-noself` chưa chạy.
- **Đăng ký vòng 2 (18:52 UTC, trước khi có kết quả).** Cổng crop tách khỏi softmax: share = σ(b0 + w0·v − κ (lse − log P)), b0 = ln 9, κ khởi tạo 0. κ = 1 chính là softmax chung của vòng 1, nên đây là một tổng quát hóa lồng nhau. Mô hình tự học mức phụ thuộc vào độ mạnh của ngữ cảnh. Mọi phần khác giữ nguyên. Thêm chẩn đoán in ra: self share và entropy attention theo case, cùng κ.
  - **H-r2a (cơ chế thất bại):** `A8-joint` (bản vòng 1, có chẩn đoán) có self share trung bình < 0,5, còn `A8g` có self share > 0,7.
  - **H-r2b:** `A8g` không hại (ΔFull ≥ −0,3) và ΔREL > 0 (ước lượng điểm). Nếu đạt thì chạy đối chứng và seed; nếu không, lập vòng 3 có giả thuyết mới.
  - GPU3 `r72a`: `A8g` → `A8g-sshuf`. GPU1 `r72b`: `A8-joint` → `A8g-pshuf`. Mỗi arm khoảng 45–60 phút.
- 19:30 UTC — **Kế hoạch tiếp theo, người dùng duyệt.** Sau khi tối ưu xong kiến trúc APSI, chuyển sang **tối ưu mục tiêu huấn luyện**: tách chính xác loss listwise thành L_id + λ·L_cond theo yếu tố binding (λ = 1 là loss hiện tại). Các bước:
  1. chẩn đoán tỷ lệ gradient trên `Z-core-dump` (CPU);
  2. E080 với λ ghi trước, kèm đối chứng cấu trúc (λ trên tập ảnh sai ngẫu nhiên cùng kích thước);
  3. nếu cần, thêm phản thực văn bản `negative_change` (TRAIN, theo fold) vào cùng mẫu số.

  Grounding giữ nguyên loss. Bộ đối chứng "hiểu đúng": AP trong nhóm đủ người và AP của nhóm đủ người so với nhóm sai người; probe không dùng để huấn luyện; probe danh tính mới; VAL context pairs; cắt bỏ lúc test. Người dùng yêu cầu tối ưu tự động đến khi đạt mục tiêu nghiên cứu cho SIGIR.
- 19:56 UTC — **Kết quả vòng 2** (TRAIN cross-fit, seed 0, so với `Z-core-fs`):

  | arm | Full | IND | GROUP | DUAL | REL | `same_id_ap` | id_r1 | probe_bind IND / DUAL / REL | probe_role DUAL | self share (I/G/D/R) | entropy (log 64 = 4,16) | κ |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | `A8-joint` (3483 s) | −2,23 [−2,77; −1,68] | −2,12 | −2,87 | −2,97 | −1,89 | −0,70 | −2,71 | +1,17 / −0,85 / −0,54 | −3,52 | 0,45/0,39/0,48/0,40 | 4,05 | (1) |
  | **`A8g`** (2698 s) | **+0,03 [−0,46; 0,50]** | +0,28 | −1,30 | −0,72 | −0,01 | **+0,55 [0,08; 0,99]** | −0,54 | **+2,70 [1,14; 4,43]** / +1,56 / +1,72 | −1,34 | 0,41/0,37/0,52/0,49 | 3,9 | −0,39 |

  - `A8-joint` tái lập `A8` (−2,23 so với −2,27). `A8g` so với `A8`: +2,29 [1,78; 2,76].
  - **H-r2a đúng một phần.** Self share của `A8-joint` < 0,5 như dự đoán. Nhưng `A8g` không giữ > 0,7: mô hình tự hạ b0 (2,20 → 1,87), self share cũng khoảng 0,4–0,5, mà không bị hại. Vậy thiệt hại **không đến từ mức self share trung bình**. Nó đến từ việc trong softmax chung, self share **dao động theo từng người và từng ứng viên** (σ(ℓ_self − lse), với lse do logit nhân T quyết định), gây nhiễu xếp hạng. Cổng tách chỉ phụ thuộc văn bản nên ổn định. κ < 0: ngữ cảnh khớp mạnh thì mô hình dựa vào crop *nhiều hơn*.
  - **H-r2b không đạt** (ΔREL = −0,01; không hại: ΔFull +0,03). Nhưng `same_id_ap` (phân biệt điều kiện trên đúng người, nút thắt của E066) **tăng có ý nghĩa**, và probe_bind IND tăng có ý nghĩa.
  - **Attention gần đều** (entropy 3,9 / 4,16): mô hình chưa *chọn* ngữ cảnh, mà dùng gần như trung bình cảnh. Điều này khớp với GROUP −1,30 và DUAL −0,72 (bài học E057).
  - Hai đối chứng `A8g-sshuf` (GPU3) và `A8g-pshuf` (GPU1) tiếp tục chạy: chúng kiểm tra xem mức tăng `same_id_ap` và binding có gắn với cảnh đúng, người đúng hay không.
- **Đăng ký vòng 3 (19:56 UTC, trước khi có kết quả).** H-r3: ngữ cảnh không có tính chọn lọc vì độ lệch vị trí khởi tạo **đều** (β = 0, tức trung bình toàn ảnh). Khởi tạo bằng một **prior cục bộ mềm** (e0 = −(vòng + 1) ngoài box, 0 trong box; học tiếp được, không phải giới hạn cứng) sẽ cho ngữ cảnh gắn với người. Dự đoán: GROUP/DUAL không còn giảm (≥ −0,5), REL > 0, `same_id_ap` ≥ `A8g`, entropy giảm.
  - Arm `A8gl` (GPU3, sau `r72a`) và `A8gl-noperson` (GPU1, sau `r72b`).
  - E058/E061 dùng prior Gaussian quanh box và đã cho binding; `A8g` khởi tạo đều thì dùng trung bình cảnh. Vòng 3 kiểm tra trực tiếp khác biệt này.
- 20:45 UTC — **`A8g-sshuf`** (GPU3, 3570 s; cảnh lấy từ ứng viên Top-500 kế tiếp):
  - So với `Z-core-fs`: Full +0,22 [−0,15; 0,59], **REL +1,40 [0,25; 2,42]**, GROUP −1,07, `same_id_ap` +0,27, probe_bind IND +2,26, probe_role DUAL −2,84.
  - So với `A8g`: probe_bind DUAL **−3,63 [−5,38; −1,63]**, `same_id_ap` −0,27 n.s., REL +1,41 n.s.
  - **Mô hình tự tắt cảnh sai:** self share khoảng 1,000 ở mọi case (η·T ≈ 46, κ = −0,40 đẩy cổng về crop). So sánh: ở `A8g` với cảnh đúng, self share khoảng 0,4–0,5. Vậy việc dùng ngữ cảnh **phụ thuộc đúng ảnh** (H3 theo nghĩa cơ chế). Mức tăng binding DUAL của `A8g` cần cảnh đúng.
  - Nhưng REL +1,40 lại xuất hiện khi ngữ cảnh gần như không được dùng, tức về thực chất là G-core với khởi tạo khác. Vì vậy tôi kiểm tra **độ dao động giữa các seed của G-core** (cùng TRAIN cross-fit, các npz đã có):

  | G-core seed | Full | REL | DUAL | GROUP |
  |---|---|---|---|---|
  | 0 (`Z-core-fs`) | 70,99 | 61,66 | 72,14 | 73,72 |
  | 7 / 21 / 3 / 11 | 71,18 / 71,11 / 71,09 / 71,05 | 61,83 / 62,10 / 62,34 / 62,13 | 72,77 / 72,97 / 72,07 / 71,65 | 74,15 / 73,20 / 73,57 / 73,52 |

  - Seed 0 (mốc của mọi so sánh §13) có **REL thấp nhất**, thấp hơn trung bình 5 seed (62,01) 0,35. Độ lệch chuẩn REL giữa các seed khoảng 0,27; cặp seed khác nhau cho ΔREL trong khoảng −0,7 đến +0,4, CI theo album rộng ±1.
  - **Hệ quả phương pháp:** CI bootstrap theo album *không* bao gồm phương sai do khởi tạo. ΔREL của một seed chỉ dùng để loại phương án hỏng rõ. Mọi kết luận REL/GROUP phải là **trung bình 3 seed so với trung bình 3 seed G-core** (`Z-core-fs`, `-s7`, `-s21`), đúng như tiêu chí H1 đã ghi trong thiết kế. REL +1,40 của `A8g-sshuf` (khoảng +1,05 so với trung bình G-core, tức khoảng 3,9 sd) chưa được giải thích; sẽ kiểm tra lại bằng seed nếu cần.
- 20:51 UTC — **Hiệu chỉnh: dao động giữa các seed của G-core** (5 seed fit: 0/7/21/3/11, cùng TRAIN cross-fit).

  | chỉ số | khoảng | trung bình | seed 0 (mốc §11–§13) |
  |---|---|---|---|
  | REL | 61,66–62,34 | 62,01 | 61,66 (thấp nhất) |
  | `same_id_ap` | 81,41–81,84 | 81,57 | 81,44 |
  | probe_bind | **67,71–70,88** | 69,19 | 67,71 (thấp nhất) |

  **Các kết luận cũ bị ảnh hưởng** (so một seed với seed 0):
  - REL +0,89 của `PCR-noperson` → khoảng +0,49 so với trung bình 5 seed.
  - REL +0,56 của `PAR` → khoảng +0,21.
  - Binding DUAL +2,25 của `PCR` (E061) và probe_bind IND +2,70 của `A8g` → nằm trong dải seed của G-core, **không còn là bằng chứng**.

  Các so sánh cùng seed giữa đúng và xáo (`PCR` / `PCR-shuf`, `A8g` / `A8g-sshuf`) ít bị ảnh hưởng hơn, nhưng vẫn cần lặp lại bằng seed khác. Còn đứng vững: `same_id_ap` của `A8g` (81,99) cao hơn cả 5 seed G-core (+0,42 so với trung bình, khoảng 2 sd). Hiệu ứng thật nhưng nhỏ, chưa chuyển thành mAP. Điều này khớp với giả thuyết loss của E080.

  **Quy tắc từ nay:** seed 0 chỉ dùng để sàng lọc; kết luận phải là trung bình 3 seed so với `Z-core-fs`/`-s7`/`-s21`; probe binding chỉ được diễn giải khi so cùng seed hoặc theo trung bình seed.
- 20:52 UTC — **`A8g-pshuf`** (GPU1, 3460 s; đặc trưng người trong logit lấy từ người khác cùng ảnh):
  - So với `Z-core-fs`: Full +0,13, REL +0,27, GROUP −0,83, `same_id_ap` +0,49 [0,11; 0,85], probe_bind IND +3,61 (nằm trong dải seed).
  - Giá trị tuyệt đối: `same_id_ap` 81,93 (`A8g` 81,99; `A8g-sshuf` 81,71; G-core 81,41–81,84).
  - Self share 0,41–0,60, κ = −0,44.
  - **H2 không được ủng hộ ở vòng 2.** Xáo người không làm mất mức tăng `same_id_ap`. Phần lợi nhỏ của `A8g` đến từ cảnh của đúng ảnh (khi xáo cảnh, mô hình tắt cảnh), **không** từ việc chọn ngữ cảnh theo đặc trưng người. Số hạng người hiện không đóng góp gì đo được. Điều này khớp với entropy gần đều (3,9 / 4,16): attention chưa chọn lọc, nên không có chỗ cho đặc trưng người phát huy.
  - Vòng 3 (`A8gl`, prior cục bộ) kiểm tra đúng điểm này.
- 21:02 UTC — **Người dùng yêu cầu thêm 4 vòng tối ưu APSI (vòng 4–7), tìm rõ nguyên nhân.** Đăng ký trước khi có kết quả vòng 3.
  - **Công cụ mới** (từ vòng 4): đo khối lượng attention trên box của chính người j, trên box của những người khác, và phần còn lại, theo case; lưu mô hình fold cuối (`{arm}.scorer.pt`).
  - **Phát hiện từ smoke (2 bước, gần khởi tạo):** khi attention đều, 36–41 % khối lượng rơi vào **box của những người khác** và chỉ 9–14 % vào box của chính j. Với prior cục bộ, 35–41 % vào box của j nhưng **53–59 % vào người khác**: trong tập này người đứng sát nhau, nên "cảnh quanh j" phần lớn là ngoại hình người bên cạnh.
  - **Các giả thuyết nguyên nhân, xếp theo khả năng:**
    - **R1 (lẫn người khác):** ngữ cảnh của j bị pha bằng chứng điều kiện của người bên cạnh, tức cơ chế tự vi phạm binding. Điều này giải thích GROUP giảm và việc số hạng người không giúp được gì. Kiểm tra: `types` (độ lệch vị trí biết token nào nằm trên người khác, 33 → 66 ô, theo văn bản, khởi tạo 0; *ứng viên phương pháp*) và `mask_others` (loại cứng; *chỉ là đối chứng chẩn đoán*, không phải phương pháp).
    - **R2 (không chọn lọc):** khởi tạo đều khiến attention trung bình cảnh (vòng 3: prior cục bộ).
    - **R3 (đánh đổi trong hỗn hợp):** trộn lồi crop với ngữ cảnh buộc đánh đổi theo văn bản, GROUP bị hạ self share xuống thấp nhất. Kiểm tra: `mode = channel` (ngữ cảnh là một đầu vào riêng của φ, crop giữ nguyên).
    - **R4 (số hạng người không học được):** W1/W2 ở lr 3e-5. Kiểm tra: `fast_person` (lr 3e-3).
  - **Lịch dự kiến:** vòng 4 kiểm tra R1 (`types`, `mask_others`); vòng 5 kiểm tra R3/R4 trên cấu hình tốt nhất; vòng 6 kết hợp; vòng 7 chạy seed 7/21 cho cấu hình tốt nhất. Mỗi vòng điều chỉnh theo kết quả vòng trước, giả thuyết ghi trước khi chạy. Tiêu chí chọn: trung bình 3 seed (Full, Macro, REL, `same_id_ap`); seed 0 chỉ để sàng lọc.
- 21:29 UTC — **Kết quả vòng 3** (seed 0; so với `Z-core-fs` và trung bình 5 seed G-core: Full 71,08, REL 62,01, `same_id_ap` 81,57):

  | arm | Full | Macro | IND | GROUP | DUAL | REL | `same_id_ap` | id_r1 | self share (I/G/D/R) | entropy | κ |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | `A8gl` (GPU3, 2760 s) | 71,06 (+0,07) | 69,46 | 72,04 | 72,27 | 71,80 | 61,74 | 81,98 | | 0,40/0,36/0,52/0,48 | 3,9 | −0,35 |
  | **`A8gl-noperson`** (GPU1, 1884 s) | **71,78 (+0,78 [0,29; 1,24])** | **70,29** | 72,69 | 73,03 | 72,87 | **62,59** | **82,11** | 83,43 (+0,50) | 0,55/0,46/0,60/0,52 | 3,9 | +0,61 |

  - `A8gl` so với `A8g` (cùng seed, cùng máy): Full +0,04 [−0,06; 0,15]. **Prior cục bộ không đổi được gì**: entropy khởi tạo khoảng 2,8 nhưng cuối huấn luyện lại về 3,9. Loss xếp hạng *chủ động làm phẳng* attention, nên **R2 bị bác**: mô hình không thiếu tính chọn lọc mà từ chối nó.
  - **`A8gl-noperson`**: so với trung bình 5 seed G-core, Full **+0,69** (cao hơn seed G-core tốt nhất 0,6; sd Full giữa các seed khoảng 0,07), REL +0,58, `same_id_ap` +0,54. GROUP −0,69 n.s. So với `A8-noperson` (vòng 1, softmax chung): +1,08 [0,72; 1,39].
  - **Số hạng đặc trưng người làm hại khoảng 0,7 Full** (`A8gl` 71,06 so với `A8gl-noperson` 71,78, cùng seed, hai máy; Z-core khớp ±0,01 giữa hai máy). Điều này củng cố R1: chọn ngữ cảnh theo người kéo attention vào người bên cạnh.
  - Cấu hình tốt nhất hiện tại: **APSI-np** (cảnh chọn theo văn bản và vị trí, cổng crop tách, κ học được, prior cục bộ, không có số hạng người).
- **Điều chỉnh lịch (đăng ký 21:29 UTC):** vòng 4 (đang chạy: `A8g-types` trên GPU3, `A8g-mask` trên GPU1) kiểm tra R1 trong cấu hình có số hạng người. **Vòng 5 đưa lên sớm: seed 7 và 21 cho APSI-np** (`APSI-np-s7` trên GPU3, `APSI-np-s21` trên GPU1; so với `Z-core-s7`/`-s21`), xếp ngay sau vòng 4. Tiêu chí H1/H1′ tính theo trung bình 3 seed.
- 22:33 UTC — **Kết quả vòng 4 (R1, lẫn người khác)** (seed 0; có số hạng người; so với `A8g` Full 71,02):

  | arm | Full | Macro | GROUP | REL | `same_id_ap` | self share (I/G/D/R) | entropy | κ | η | khối lượng: box của j / người khác |
  |---|---|---|---|---|---|---|---|---|---|---|
  | `A8g-types` (GPU3, 2776 s) | 70,88 (vs `A8g` −0,14 [−0,33; 0,05]) | 69,40 | 73,07 | 61,19 | 81,86 | 0,41/0,37/0,54/0,50 | 3,9 | −0,40 | −0,089 | 0,08–0,15 / 0,33–0,39 |
  | `A8g-mask` (GPU1, 3749 s) | 70,96 (vs `Z-core-fs` −0,03) | 69,45 | 72,76 | 61,46 | 81,68 | 0,42–0,60 | 3,3 | −0,26 | −0,111 | 0,05–0,07 / **0,00** |

  - **R1 bị bác:** loại hoàn toàn attention vào box người khác không cải thiện gì (Full ≈ `A8g`), và việc biết loại token (`types`) cũng không. Số hạng người không gây hại qua việc nhìn vào người bên cạnh.
  - **Manh mối mới, rút ra từ chẩn đoán của vòng 1–4:** mọi arm có số hạng người đều học **κ âm** (−0,26 đến −0,44) và η ≈ −0,09 đến −0,11 (×T ≈ −10 trên ái lực crop–token; η nằm ở nhóm lr nhanh, còn W1 khởi tạo 0 và lr chậm nên gần như không đổi). Riêng APSI-np (η = 0 cố định) học **κ = +0,61**, tức cổng mở sang cảnh khi cảnh có bằng chứng khớp văn bản mạnh, đúng hướng hợp lý. Ở `A8g-sshuf`, η = +0,40.
  - **Giả thuyết R5 (tín hiệu cổng bị nhiễu):** số hạng ái lực theo ngoại hình người làm lse không còn đo "cảnh có chứa điều kiện hay không", nên cổng crop/cảnh mất tác dụng và κ đổi dấu. Phần lợi của APSI-np đến từ một **cổng theo độ mạnh bằng chứng**, không đến từ việc chọn token.
- **Đăng ký vòng 6 (22:33 UTC, trước khi có kết quả seed):**
  - `A8gl-gtext` (GPU3, sau `APSI-np-s7`): giữ số hạng người trong việc chọn token, nhưng lse của cổng chỉ tính từ logit văn bản + vị trí (tuỳ chọn `gate: text`, không thêm tham số). **R5 đúng nếu** Full ≥ APSI-np seed 0 − 0,2 (≥ 71,58) và κ > 0. **R5 sai nếu** Full ≈ `A8gl` (≤ 71,2): khi đó số hạng người hại ngay ở việc chọn token.
  - `APSI-np-k0` (GPU1, sau `APSI-np-s21`): APSI-np với κ cố định 0 (cổng chỉ theo văn bản, không theo độ mạnh bằng chứng). **Cổng theo bằng chứng là nguồn lợi nếu** Full giảm ≥ 0,3 so với APSI-np (cùng seed). Nếu không giảm thì phần lợi đến từ thành phần khác (ví dụ việc bỏ η).
  - Code `e042_lab.py` md5 4615e536 (thêm `gate: text`, `kappa_fixed`; tương thích ngược). Vòng 7 sẽ quyết định sau vòng 5–6 (dự kiến: đối chứng `sshuf` trên APSI-np, và/hoặc arm kết hợp).
- 23:09 UTC — **Kết quả vòng 5: APSI-np qua 3 seed** (seed 0/7/21 so với `Z-core-fs`/`-s7`/`-s21`; mỗi query lấy trung bình delta qua seed, CI bootstrap theo album; `seeds3.py`, kết quả ở `e017x/e071-apsi-np-3seed.json` trên GPU1):

  | | APSI-np | G-core | Δ [CI 95 %] | Δ từng seed (0/7/21) |
  |---|---|---|---|---|
  | **Full** | **71,73** | 71,09 | **+0,63 [0,30; 0,94]** | +0,78 / +0,51 / +0,60 |
  | Macro | 70,36 | 69,99 | +0,37 | |
  | IND | 72,58 | 71,80 | +0,78 [0,41; 1,12] | +0,95 / +0,68 / +0,72 |
  | GROUP | 73,36 | 73,69 | −0,33 [−1,62; 1,19] | −0,69 / −0,98 / +0,68 |
  | DUAL | 73,14 | 72,63 | +0,52 [−0,62; 1,52] | +0,73 / +0,20 / +0,62 |
  | REL | 62,36 | 61,86 | +0,49 [−0,36; 1,45] | +0,93 / +0,90 / −0,35 |
  | `same_id_ap` | 82,09 | 81,52 | +0,58 [0,24; 0,89] | +0,67 / +0,45 / +0,61 |
  | id_r1 | 83,32 | 82,96 | +0,36 [−0,13; 0,80] | |
  | probe_bind IND / DUAL / REL / GROUP | | | +2,10 [1,14; 3,17] / +1,01 n.s. / +1,16 n.s. / +0,06 | |
  | probe_role DUAL / REL | | | −0,38 / −0,53 (n.s.) | |

  - Học được ổn định qua seed: κ = +0,61 / +0,64 / +0,60, self share 0,50–0,62, entropy 3,9.
  - **Đối chiếu với tiêu chí đã đăng ký (APSI_DESIGN, không đổi sau khi xem kết quả):**
    - **H1 bị bác:** ΔREL 3 seed +0,49 < +1,0 và CI chứa 0.
    - **H1′ đạt:** ΔFull +0,63, ΔDUAL +0,52, case thấp nhất GROUP −0,33, probe thấp nhất −0,53.
    - H2/H3 chưa kiểm cho APSI-np (APSI-np không có số hạng người nên H2 không áp dụng; H3 là vòng 7).
    - H6: chấm điểm 1,7× G-core (bench `A8-noperson` 0,032 s so với 0,019 s), đạt ≤ 2×. Cache `z.pt` lưu lưới 16×16 (1,48 GB > 1 GB), nhưng mô hình chỉ đọc lưới 8×8. Nếu lưu sẵn 8×8 thì cache là 22 643 × 64 × 128 × 2 B ≈ 0,37 GB (con số này tính toán, chưa đo).
    - **Theo quy tắc "nhận làm phương pháp chính" đã đăng ký, APSI-np chưa đạt** vì H1 bị bác.
  - **Phát hiện ổn định nhưng khác với giả thuyết:** cổng crop/cảnh theo độ mạnh bằng chứng tăng Full +0,63 (cả 3 seed > +0,5, CI loại 0) và `same_id_ap` +0,58. Phần lợi nằm ở IND và đều trên DUAL/REL, chứ không tập trung ở REL như H1 dự đoán.
  - Điều này cho thấy cơ chế cải thiện **truy hồi tổng thể và danh tính**, không giải nút thắt "đúng người, sai điều kiện" của REL (E066). Vòng 6 kiểm tra nguồn gốc của phần lợi (R5, κ).
- **Đăng ký vòng 7 (23:09 UTC):** `APSI-np-sshuf` (GPU3, sau `A8gl-gtext`; H3): cảnh lấy từ ảnh ứng viên khác. **H3 đúng nếu** APSI-np hơn `APSI-np-sshuf` ở Full với CI loại 0 (REL cũng được báo cáo). Ô vòng 7 của GPU1 sẽ quyết định theo kết quả vòng 6.
- 23:37 UTC — **Kết quả vòng 6** (seed 0):

  | arm | Full | Macro | IND | GROUP | DUAL | REL | `same_id_ap` | κ | self share | so với arm gốc |
  |---|---|---|---|---|---|---|---|---|---|---|
  | `A8gl-gtext` (GPU3, 2721 s) | 71,30 | 69,86 | 72,20 | 72,83 | 72,85 | 61,59 | 82,12 | **+0,71** | 0,38–0,50 | vs `A8gl`: +0,24 [−0,13; 0,63], DUAL +1,05 [0,01; 1,94] |
  | `APSI-np-k0` (GPU1, 1860 s) | 71,56 | 69,98 | 72,52 | 72,56 | 72,20 | 62,64 | 82,06 | 0 (cố định) | 0,52–0,68 | vs APSI-np: −0,22 [−0,46; 0,03] |

  - **R5 đúng một phần (vùng giữa của tiêu chí: 71,2 < 71,30 < 71,58):**
    - Khi cổng chỉ đọc lse của văn bản + vị trí, κ trở lại dương (+0,71). Vậy dấu âm của κ đúng là do số hạng người làm nhiễu tín hiệu của cổng.
    - Full chỉ thu hồi khoảng 0,24 trong khoảng cách 0,72. Phần còn lại (khoảng 0,5) là số hạng người gây hại ngay ở bước chọn token (η ≈ −0,06, đẩy attention khỏi các token giống ngoại hình người).
  - **κ không phải nguồn lợi chính:** cố định κ = 0, Full chỉ giảm 0,22 (chưa tới ngưỡng 0,3 đã đăng ký); vẫn +0,56 [0,13; 0,97] so với `Z-core-fs`.
  - **Phần lợi của APSI-np** đến chủ yếu từ: cổng crop/cảnh tách và có điều kiện theo văn bản σ(b0 + w0·v), trộn crop với ngữ cảnh do văn bản và vị trí chọn, **cộng với việc không có số hạng ngoại hình người**. Cơ chế κ góp thêm khoảng 0,2 (n.s.). So với `A8-noperson` (cổng softmax chung, vòng 1): +1,08.
- **Đăng ký vòng 7 cho GPU1 (23:36 UTC, chạy nối tiếp sau GPU3 `APSI-np-sshuf`, code md5 a7260ea2):**
  - `APSI-np-ch` (R3, `mode: channel`): ngữ cảnh là một đầu vào riêng của φ, crop giữ nguyên, không có cổng trộn. Mục tiêu là GROUP, case giảm ở 4/5 lần chạy (self share thấp nhất ở GROUP).
    - **R3 đúng nếu** GROUP so với APSI-np > 0 với CI loại 0 và Full ≥ 71,68.
    - **Thay APSI-np nếu** Full so với APSI-np > 0 với CI loại 0.
  - `APSI-W1` (R4): truy vấn người W1 ở lr nhanh, **không** có ái lực ngoại hình (η = 0 cố định, tuỳ chọn mới `noaff`), cổng đọc lse văn bản + vị trí.
    - **R4 đúng nếu** so với APSI-np, Full ≥ −0,1 và REL hoặc probe_bind DUAL/REL tăng với CI loại 0.
    - Nếu Full giảm ≥ 0,3 thì ghi nhận: chọn ngữ cảnh theo người không hữu ích với loss xếp hạng hiện tại, và chuyển câu hỏi này sang E080.
- 00:07 UTC — **Kết quả vòng 7 (phần 1)** (seed 0; so với APSI-np seed 0 = `A8gl-noperson`):

  | arm | Full | Macro | IND | GROUP | DUAL | REL | `same_id_ap` | self share | so với APSI-np |
  |---|---|---|---|---|---|---|---|---|---|
  | `APSI-np-sshuf` (GPU3, 1698 s) | 71,08 | 69,94 | 71,80 | 73,14 | 72,36 | 62,46 | 81,60 | **0,87–0,91** | Full **−0,70 [−1,16; −0,20]**, IND −0,89 [−1,40; −0,36], `same_id_ap` −0,51 [−0,89; −0,09] |
  | `APSI-np-ch` (GPU1, 1638 s) | 71,85 | 70,52 | 72,65 | **74,50** | 71,74 | 63,19 | 82,15 | (không có cổng) | Full +0,07 n.s., **GROUP +1,47 [0,20; 2,54]**, DUAL −1,13 n.s., probe_bind GROUP +3,81 [0,70; 7,23], probe_bind REL −2,73 n.s. |

  - **H3 được ủng hộ:** phần lợi của APSI-np đến từ nội dung cảnh của đúng ảnh đó. Khi cảnh lấy từ ảnh khác, mô hình tự tắt cảnh (self share khoảng 0,9) và Full về mức G-core (+0,08 so với `Z-core-fs`). Đây không phải hiệu ứng từ dung lượng thêm.
  - **R3 đúng ở GROUP nhưng làm hỏng binding:**
    - Đưa ngữ cảnh thành đầu vào riêng của φ thì GROUP tăng +1,47 (đạt tiêu chí R3) và REL +1,53 [0,21; 2,90] so với `Z-core-fs`.
    - Nhưng **probe_role DUAL −4,00 [−6,52; −1,11] so với `Z-core-fs`** (vượt ngưỡng −2 của H1′), probe_role REL −3,28, và DUAL −1,13 so với APSI-np.
    - Full không hơn APSI-np, nên theo tiêu chí đã đăng ký **không thay APSI-np**. Theo ràng buộc của người dùng (không đánh đổi binding), chế độ channel bị loại.
    - **Diễn giải cơ chế:** phép trộn lồi gắn bằng chứng cảnh vào bằng chứng crop của chính người j (cảnh chỉ thay một phần crop của j), nên bảo toàn binding vai. Kênh độc lập cho φ đọc "cảnh có điều kiện" như một tín hiệu riêng: người đứng gần nhau dùng chung tín hiệu đó, và vai giữa hai Subject bị lẫn. Kênh độc lập lợi cho GROUP (điều kiện chung của nhóm) nhưng hại DUAL (điều kiện riêng của từng Subject).
  - **Chuẩn bị E080 (bước tiếp theo đã được duyệt):** GPU3 chạy `APSI-np-dump` (seed 0, không có probe, lưu điểm held-out) để làm chẩn đoán tỷ lệ gradient trên nền APSI-np, song song với nền `Z-core-dump`. GPU1 vẫn chạy `APSI-W1` (R4).
- 00:09 UTC — **E080-D: chẩn đoán phân bổ gradient của loss listwise** (CPU, trên điểm held-out của `Z-core-dump`, 2 seed D; script (`../../scripts/experiments/sigir/remote/e080_gradshare.py`), kết quả `e080/gradshare-Z-core.json` trên GPU3).
  - Câu hỏi: loss có đẩy quá ít vào âm tính "đúng người, sai điều kiện" (IC: `same ∧ ¬full`) so với phần AP chúng gây mất (E066) không? Đây là tiền đề của loss nhân tử hoá E080.
  - λ được suy ra *trước khi huấn luyện* bằng cách khớp tỷ lệ gradient trên IC với tỷ lệ thiệt hại AP do IC gây ra.

  | case | IC / tổng số âm tính | tỷ lệ gradient trên IC (theo query) [CI] | tỷ lệ gradient trên IC (theo lực đẩy) | thiệt hại AP (sai danh tính / IC) | tỷ lệ thiệt hại do IC | λ khớp |
  |---|---|---|---|---|---|---|
  | ALL | 5,2 % | 44,9 [40,9; 48,8] | 47,2 | 10,0 / 9,1 | 47,7 | **0,014** |
  | IND | 6,1 % | 45,8 | 47,3 | 9,9 / 8,4 | 46,0 | −0,035 |
  | GROUP | 2,8 % | 33,4 | 37,3 | 12,9 / 6,9 | 35,0 | −0,063 |
  | DUAL | 2,4 % | 47,2 | 51,7 | 8,3 / 11,8 | 58,6 | 0,235 |
  | REL | 2,7 % | 46,6 | 51,1 | 9,4 / 14,4 | 60,5 | 0,318 |

  - **Tiền đề của E080 (bản đánh lại trọng số) bị bác ở mức phân bổ gradient:**
    - Softmax trên âm tính đã tự dồn khoảng 47 % lực đẩy vào IC, dù IC chỉ chiếm 5 % số âm tính, và tỷ lệ này khớp với tỷ lệ thiệt hại.
    - λ khớp toàn cục là 0,014, nên dự đoán `L_list + λ·L_cond` với một λ chung sẽ không thay đổi gì.
    - Chỉ DUAL/REL hụt khoảng 7–9 điểm phần trăm (λ khoảng 0,2–0,3). Đặt λ riêng theo case là chia nhánh theo loại truy vấn, nên bị cấm.
  - **Diễn giải:** nút thắt "đúng người, sai điều kiện" **không nằm ở việc loss bỏ qua IC**, mà ở chỗ đặc trưng hiện tại không tách được IC khỏi Positive: loss có đẩy, nhưng mô hình không có bằng chứng để tách.
    - Hướng loss còn ý nghĩa là đưa **thông tin mới** vào: âm bản câu phản thực đã kiểm chứng (context pairs TRAIN: DUAL 394, REL 465; tuỳ chọn `cf_text` sẵn có). Tuỳ chọn này mới thử trên nhánh gán token học được (E044: binding tăng, truy hồi không tăng), chưa thử trên G-core hay APSI-np.
    - Đây là bước 3 trong kế hoạch E080 đã duyệt ("chỉ khi cần").
  - Sẽ lặp lại chẩn đoán trên nền APSI-np khi `APSI-np-dump` xong.
- 01:03 UTC — **Kết quả vòng 7 (phần cuối) và tổng kết 4 vòng tối ưu APSI:**
  - **`APSI-W1`** (GPU1, 3428 s; W1 lr nhanh, không có ái lực, cổng đọc lse văn bản): **Full 61,03 (−10,74 [−11,88; −9,75] so với APSI-np)**, `same_id_ap` −5,33, id_r1 −10,71, probe_role DUAL −6,26.
    - Attention co hẹp hẳn (entropy 2,6 so với 3,9) và rời khỏi người khác (khối lượng vào người khác 0,19–0,31 so với 0,40–0,47).
    - **R4 bị bác rất mạnh:** truy vấn người song tuyến tính (768×16) ở lr 3e-3 quá khớp, học thuộc theo danh tính. Ở lr 3e-5 thì gần như không đổi (vòng 2–3).
    - Với giám sát xếp hạng thưa, chọn ngữ cảnh theo đặc trưng người không học được ở cả hai tốc độ. Điều này khớp với lý do bộ đọc trong G-core phải học chậm.
  - **`APSI-np-dump`** (GPU3) tái lập APSI-np seed 0: Full 71,79 (gốc 71,78). E080-D trên nền này cho cùng kết quả: tỷ lệ gradient trên IC 47,25 so với tỷ lệ thiệt hại 47,18, λ khớp −0,002; DUAL/REL hụt khoảng 7–8 điểm phần trăm.
  - **Tổng kết vòng 4–7** (yêu cầu "tìm rõ nguyên nhân và tối ưu"):
    1. R1 (lẫn người khác) bị bác ở vòng 4.
    2. Số hạng ngoại hình người gây hại theo hai đường: làm nhiễu tín hiệu cổng (κ đổi dấu; khoảng 0,24 Full) và làm sai việc chọn token (khoảng 0,5) — vòng 6.
    3. Phần lợi của APSI-np đến từ cổng crop/cảnh tách, có điều kiện theo văn bản, trên cảnh **của đúng ảnh** (H3 được ủng hộ, vòng 7). κ chỉ góp khoảng 0,2.
    4. Phép trộn lồi bảo toàn binding vai; kênh độc lập thì không (vòng 7, `mode: channel`).
    5. Chọn ngữ cảnh theo người không học được với tín hiệu xếp hạng (vòng 7, `APSI-W1`).
    6. Không có cấu hình nào vượt APSI-np.
  - **Trạng thái APSI-np theo tiêu chí đã đăng ký:** H1 bị bác (REL +0,49 n.s.); H1′ đạt; H3 đạt; H6 đạt về thời gian chấm (cache 8×8 khoảng 0,37 GB theo tính toán). Quy tắc "nhận làm phương pháp chính" (H1 + H1′ + H2/H3 + H6) **chưa đạt vì H1**. APSI-np là cấu hình TRAIN tốt nhất (Full 3 seed +0,63) và được dùng làm nền phát triển tiếp. Chưa đọc VAL.

### §14 · E080-CF: âm bản câu đổi vai đã kiểm chứng trên nền APSI-np (đăng ký 01:07 UTC, trước khi có kết quả)
- **Lý do:** E080-D cho thấy loss listwise đã phân bổ gradient vào âm tính IC đúng bằng phần thiệt hại chúng gây ra. Đánh lại trọng số (λ) được dự đoán không có tác dụng, nên **không chạy arm λ**; ghi nhận đây là kết quả âm suy ra từ chẩn đoán.
  - Nút thắt là mô hình thiếu bằng chứng để tách "đúng người, sai vai/quan hệ". Câu đổi vai do người dùng kiểm chứng (context pairs, chỉ TRAIN) đưa vào đúng loại thông tin còn thiếu: cùng ảnh, cùng người, chỉ đổi vai trong câu.
- **Giả thuyết H-CF:** đưa ảnh Full Positive, chấm dưới câu đổi vai, vào danh sách listwise làm âm bản (w = 1, theo thiết kế E036, không tinh chỉnh) giúp mô hình đọc vai đúng hơn, và điều đó chuyển thành truy hồi DUAL/REL tốt hơn.
- **Dữ liệu:** view của câu đổi vai được mã hoá bằng cùng SGTS. Đã kiểm tra với `e041old`: cosine theo ô 0,73 / 0,77 / 0,975, khớp với lần mã hoá ban đầu. Subject 1 của câu đổi vai gần Subject 2 của câu gốc (0,89). TRAIN có 842 cặp (DUAL 390, REL 452), gần như mọi query DUAL/REL.
  - Loss áp dụng đồng nhất cho mọi query có câu đổi vai đã kiểm chứng; đây là do dữ liệu sẵn có, không phải chia nhánh theo loại truy vấn.
  - VAL/TEST không được dùng để huấn luyện.
- **Arm** (seed 0, sàng lọc; code md5 458fd482; `E042_CF`):
  - `APSI-np-cft` (GPU1): APSI-np + `cf_text: 1.0`.
  - `APSI-np-pt` (GPU3): APSI-np không có loss phụ, chỉ đo thêm `probe_text`; là đường cơ sở so cặp và kiểm tra rằng việc nạp view cf không đổi gì (Full ≈ 71,79).
- **Tiêu chí sàng lọc** (`APSI-np-cft` so với `APSI-np-pt`, cùng seed): `probe_text` tăng với CI loại 0 (cơ chế), **và** ΔREL hoặc ΔDUAL ≥ +0,5, **và** ΔFull ≥ −0,3, probe_bind/probe_role không giảm quá 2.
  - Đạt thì chạy seed 7/21 và đánh giá theo trung bình 3 seed với cùng ngưỡng (CI của ΔREL hoặc ΔDUAL loại 0).
  - Nếu `probe_text` tăng mà truy hồi không tăng, ghi nhận kết quả âm có phạm vi: thông tin vai học được nhưng không thành thứ hạng.
- 01:44 UTC — **Kết quả E080-CF** (seed 0; `seeds3.py` so cặp theo query, CI bootstrap theo album):

  | `APSI-np-cft` so với `APSI-np-pt` | Δ [CI 95 %] |
  |---|---|
  | Full | −0,20 [−0,43; 0,03] (71,58 so với 71,78) |
  | Macro | −0,20 (70,09 so với 70,29) |
  | IND / GROUP | −0,20 / −0,40 (n.s.) |
  | DUAL | +0,27 [−0,46; 0,92] |
  | REL | −0,48 [−1,27; 0,36] |
  | **probe_text DUAL** | **+4,74 [2,23; 7,62]** |
  | probe_text REL | +0,46 [−2,33; 3,18] |
  | probe_role DUAL / REL | +1,40 n.s. / −0,32 n.s. |
  | probe_bind DUAL / REL | −0,99 n.s. / −2,07 [−5,02; 1,13] |

  - Kiểm tra: `APSI-np-pt` tái lập đúng APSI-np (Full +0,01 [−0,04; 0,06]), nên việc nạp view cf không đổi gì. 841/4893 query TRAIN có câu đổi vai.
  - **Không đạt tiêu chí sàng lọc** (ΔREL/ΔDUAL < +0,5; probe_bind REL −2,07 chạm ngưỡng). Không chạy thêm seed.
  - **Kết quả âm có phạm vi, nhưng có thông tin:**
    - Với DUAL, mô hình *học được* vai từ câu đổi vai (probe_text +4,7, có ý nghĩa), nhưng điều đó không chuyển thành thứ hạng (DUAL +0,27 n.s.).
    - Với REL, mô hình *không học được* gì (probe_text REL không đổi).
  - **Diễn giải (giả thuyết cho bước sau):**
    - Kiến trúc hiện tại chấm điểm *từng người* (φ trên [id, body, head] của người j theo view Subject của j), rồi gộp: max trên người ảnh, mean trên thành viên.
    - Không có số hạng nào đọc **quan hệ có hướng giữa hai người** (j làm gì với j′). Với REL, câu đổi vai thay đổi quan hệ chứ không phải thuộc tính của từng người, nên không có kênh nào để gradient đi vào. Với DUAL, đổi vai đổi thuộc tính của từng Subject, nên kênh từng người đọc được.
    - Điều này khớp với E066: REL có thiệt hại IC lớn nhất (14,4), và mọi cơ chế từng người (APSI, PCR, PAR) chỉ tăng REL ≤ +0,5.
    - **Nút thắt của REL là thiếu bằng chứng quan hệ cặp có hướng, không nằm ở loss hay ngữ cảnh của từng người.**

## §15 — Membership tập mềm phía truy vấn (SSM), người dùng: "tiếp tục tối ưu cho đến khi tìm được giải pháp tốt hơn, chưa chạy trên VAL" (2026-12-11 03:12 UTC)

**Vì sao đổi hướng, không làm "quan hệ cặp có hướng".** Rà log: hình học cặp hộp (E024/E027/E030), vùng bao cặp (E031) và mode người đóng vai kia (E065/PAR) đã thất bại cho REL; lặp lại thì không có giả thuyết mới.
Chẩn đoán thiệt hại AP (E080-D trên APSI-np): âm bản sai danh tính tốn 9,9 điểm, ngang âm bản sai điều kiện (8,8); ở GROUP 12,3 so với 7,9. Đòn bẩy danh tính chưa được đụng tới trong §13–§14.

### E081-D · Membership phía truy vấn so với nhãn (TRAIN, chỉ đo) — 03:21 UTC [e081/membership_diag.json trên GPU1] (script (`../../scripts/experiments/sigir/remote/e081_membership_diag.py`))

| case | tập đúng | cỡ nhãn → cỡ bank | chọn thiếu | AP APSI-np tập đúng / sai | phần thiếu hụt AP ở truy vấn sai |
|---|---|---|---|---|---|
| IND | 0,875 | 1,00 → 1,01 | 0 % | 75,5 / 57,7 | 18 % |
| **GROUP** | **0,340** | **2,35 → 1,64** | **52 %** | 80,0 / 69,7 | **72 %** |
| DUAL | 0,813 | 2,01 → 2,00 | 1 % | 76,7 / 58,3 | 26 % |
| REL | 0,784 | 2,02 → 2,01 | 1 % | 65,6 / 54,3 | 25 % |

Bank lưu membership **cứng** (trọng số luôn 1), nên bộ chấm chỉ đọc 1,64 trong 2,35 người của nhóm. E047–E052 đã cho thấy *chọn cứng* tốt hơn v3 thì bão hoà; câu hỏi mới là có nên chọn cứng trước truy hồi hay không.

### E081 · SSM: mọi người trong ảnh tham chiếu là thành viên mềm (ĐĂNG KÝ TRƯỚC, 03:21 UTC, trước khi có kết quả)

**Cơ chế.** Mỗi detection i của ảnh tham chiếu là một cột thành viên của Subject k, trọng số `p_ik = softmax_{nền, S1, S2}(μ)`,
`μ_ik = b·[i ∈ tập v3 của k] + a·cos(d_k, thân_i) + c·cos(d_k, đầu_i) + (L d_k)·(V_b thân_i + V_h đầu_i)` (d_k: mô tả chọn của Subject, L khởi tạo 0, hạng 16 ở bước bộ đọc).
Điểm ứng viên là trung bình **có trọng số p** trên các cột (thay cho trung bình đều trên tập cứng). Subject một người là tập một phần tử: không nhánh, không luật số lượng.
Khởi tạo hiệu chỉnh không nhãn trên batch đầu: thành viên v3 p ≈ 0,95, người khác ≈ 0,02 (gần như trạng thái G-core/APSI-np). Loss phụ: CE membership trên nhãn TRAIN của fold huấn luyện (trọng số 1).
Hằng số thưa hoá (ghi trước, không dò): bỏ cột có p < 0,05 (giới hạn bộ nhớ 8 GB; ảnh tham chiếu có tới 131 người). Nền: APSI-np (cấu hình tốt nhất §13).
**Arm** (seed 0, so với `APSI-np-pt`): `SSM-v3` (tập v3 qua cùng đường mã, phải tái lập, |ΔFull| ≤ 0,1), `SSM-gold` (tập nhãn — **oracle chẩn đoán, không bao giờ là phương pháp**),
`SSM` (đủ), `SSM-noground` (chỉ loss xếp hạng), `SSM-fixed` (trọng số khởi tạo cố định). [r81a](specs/r81a.json) GPU1, [r81b](specs/r81b.json) GPU3.
**H81-O (oracle):** `SSM-gold` tăng GROUP ≥ +1,0 (CI không chứa 0). Nếu không, membership không phải nút thắt của GROUP dưới bộ chấm này → đóng hướng (vẫn báo cáo các arm SSM).
**H81 (phương pháp, sàng lọc seed 0):** `SSM` so với `APSI-np-pt`: Full > 0 với CI không chứa 0 **và** GROUP ≥ +1,0 với CI không chứa 0;
rào chắn: cận dưới CI của IND/DUAL/REL > −1,0; same_id_ap Δ ≥ −0,3; probe_bind/probe_role DUAL không giảm có ý nghĩa. Đạt → chạy seed 7/21, tiêu chí 3 seed: Full CI không chứa 0.
**Đối chứng:** `SSM` phải hơn `SSM-fixed` ở GROUP hoặc Full; nếu không, lợi ích đến từ việc đưa thêm người vào chứ không từ học membership (vẫn ghi nhận).
Không đọc VAL. VAL cần xuất bảng mô tả + detection tham chiếu (không nhãn) — chỉ làm khi H81 đạt 3 seed.

*Ghi chú hạ tầng (03:28 UTC):* lần chạy đầu của r81b (GPU3, 12 GB) **hết bộ nhớ — CRASH hạ tầng, không phải kết quả**. Ma trận danh tính/điều kiện trong `features()` tính chéo truy vấn (người × cột của cả batch; ~270k người khi B = 96) nên tăng theo bình phương khi cột thành viên tăng.
Sửa: tuỳ chọn `micro` (tích luỹ gradient trên 4 micro-batch; mỗi list có trọng số 1/#list của cả batch, nên mục tiêu y hệt) và moments theo batch nhỏ hơn (cùng 1.536 truy vấn, cùng thống kê). Chỉ spec SSM thêm `"micro": 4`; cơ chế, tiêu chí và arm không đổi. r81a (v3, gold) chạy bình thường trên GPU1.

### E081 · Kết quả seed 0 (04:27 UTC) [GPU1 e017x/r81a.out.json, GPU3 e017x/r81b.out.json]

| arm (Δ so với APSI-np-pt) | Full | IND | GROUP | DUAL | REL | same_id_ap | id_r1 |
|---|---|---|---|---|---|---|---|
| `SSM-v3` (tái lập) | +0,02 [−0,04; 0,08] | +0,03 | +0,13 | −0,12 | −0,05 | −0,02 | +0,02 |
| `SSM-gold` (**oracle**, nhãn lúc chấm) | +1,29 [0,73; 1,93] | +1,40 [0,89; 2,03] | +1,62 [−0,23; 3,80] | +0,64 | +0,70 | −0,16 | +2,49 |
| `SSM` | +0,07 [−0,32; 0,51] | +0,03 | **+1,18 [0,19; 2,39]** | +0,31 | −0,83 [−1,89; 0,35] | −0,15 | +0,57 [0,02; 1,10] |

- Tái lập đạt (|Δ| ≤ 0,1).
- **H81-O KHÔNG ĐẠT:** membership hoàn hảo chỉ cho GROUP +1,62 với CI chứa 0, Full +1,29. Tương quan ở E081-D (AP 80 so với 70) phóng đại tác động nhân quả: truy vấn grounding sai vốn khó hơn. Theo quy tắc đăng ký, **đóng hướng membership** dưới bộ chấm hiện tại; trần cả hướng chỉ khoảng +1,3 Full.
- **H81 KHÔNG ĐẠT** (Full CI chứa 0), dù tiêu chí GROUP đạt. Chẩn đoán membership học được (script (`../../scripts/experiments/sigir/remote/e081_member_diag.py`), e081/member-SSM.json trên GPU3): khoảng 17–20 % trọng số rơi vào người ngoài v3 ở *mọi* case, trải trên 3–7 cột; không thành viên nào bị v3 bỏ sót được nâng lên p > 0,5 (GROUP: v3 bỏ sót 0,96 người mỗi truy vấn). Lợi ích GROUP đến từ đưa *một phần* mọi người của ảnh tham chiếu vào — ở GROUP nhiều người trong đó đúng là thành viên; ở REL cùng cơ chế đưa người ngoài cuộc vào (−0,83). Bằng chứng mô tả–crop đóng băng không nhận ra thành viên nhóm (khớp E047).
- Ghi cho bài: membership mềm không nhãn lúc chấm đạt 73 % mức tăng GROUP của oracle (+1,18 / +1,62). `SSM-noground`, `SSM-fixed` vẫn chạy trên GPU3 để ghi nhận.

### E082 · Danh tính có điều kiện (CAI) (ĐĂNG KÝ TRƯỚC, 04:27 UTC, trước khi có kết quả)

**Động cơ.** Âm bản sai danh tính tốn khoảng 9,9 điểm AP (E080-D). Bộ chấm chỉ thấy *trung bình cố định* ½(cos_id thân + cos_id đầu). Trong RCR điều kiện ở ảnh đích có thể đổi ngoại hình (trang phục, tư thế, vật cầm), làm danh tính theo thân kém tin cậy đúng ở những truy vấn đó.
**Giả thuyết H82.** Để view Subject quyết định mức tin danh tính theo thân: `sim = λ(v)·cos_id(thân) + (1 − λ(v))·cos_id(đầu)`, `λ = σ(b + w·v)` (w khởi tạo 0, ở bước bộ đọc 3e−5; b nhanh). Lúc đầu λ = ½, đúng bằng hiện tại. Thay phép trung bình, không thêm kênh, không luật.
**Arm** (nền APSI-np, seed 0, so với `APSI-np-pt`): `CAI`, `CAI-const` (chỉ b, không đọc văn bản). [r82a](specs/r82a.json), GPU1.
**Tiêu chí.** H82 đạt nếu `CAI` có Full > 0 với CI không chứa 0 **và** same_id_ap ≥ 0 (điểm), rào chắn cận dưới CI mỗi case > −1,0. Phần "có điều kiện" chỉ được nhận nếu `CAI` > `CAI-const` (Full, CI không chứa 0); nếu `CAI-const` giữ phần lớn lợi ích thì đó chỉ là trọng số thân/đầu tốt hơn (vẫn ghi nhận, nhưng không phải cơ chế). Đạt → seed 7/21.

### E083 · Phản hồi giả liên quan trong không gian danh tính (identity PRF) (ĐĂNG KÝ TRƯỚC, 04:29 UTC, trước khi có kết quả)

**Động cơ.** Cùng khoản thiệt hại sai danh tính (~9,9 AP). Người được tìm thường xuất hiện nhiều lần trong Top-500 của chính truy vấn, với trang phục, tư thế khác: một ảnh tham chiếu đơn lẻ là mẫu nghèo của danh tính.
Kênh `qe` thủ công (mở rộng tham chiếu, +0,42 ở batch 7) từng có ích nhưng bị loại vì là kênh chế tác. Đây là dạng có nguyên lý (Rocchio/PRF), thay cho độ tương đồng, không thêm kênh.
**Cơ chế.** Với mỗi người tham chiếu r: `e_r = unit(id_r + γ·Σ_n softmax_n(τ·cos(id_n, id_r))·id_n)`, n chạy trên mọi người của Top-500 *của chính truy vấn*; làm riêng cho danh tính thân và đầu; `sim = cos(id_j, e_r)`.
γ khởi tạo 0 (đúng bằng APSI-np), τ khởi tạo 20, cả hai học được. Không nhãn, không luật.
**Arm** (nền APSI-np, seed 0, so với `APSI-np-pt`): `PRF`, `PRF-shuf` (phản hồi lấy từ người của truy vấn kế tiếp: đối chứng nội dung). [r83a](specs/r83a.json), GPU3 sau r81b.
**Tiêu chí H83.** `PRF`: Full > 0 với CI không chứa 0, same_id_ap ≥ 0 (điểm), cận dưới CI mỗi case > −1,0; và `PRF` > `PRF-shuf` (Full, CI không chứa 0). Đạt → seed 7/21.

### E082 · Kết quả `CAI` và E081 đối chứng (05:03 UTC)
- `CAI` so với APSI-np-pt: Full −0,03 [−0,25; 0,18], same_id_ap −0,10, mọi case n.s. **H82 KHÔNG ĐẠT.** Nhưng chẩn đoán cổng cho thấy λ dịch về 0,66 (tin thân hơn) mà độ lệch chuẩn theo văn bản chỉ 0,003: ở bước bộ đọc 3e−5, vector 768 chiều gần như không học. Phần "có điều kiện" **chưa được kiểm**, không phải bị bác.
- `SSM-noground` so với APSI-np-pt: Full +0,16 n.s., **GROUP +1,37 [0,25; 2,75]**, REL −0,78 n.s.; so với `SSM`: Full +0,09 n.s. → CE membership không cần; lợi ích GROUP tái lập qua hai arm.

### E084 · Độ mở của tập theo mô tả Subject; cổng văn bản ở bước riêng (ĐĂNG KÝ TRƯỚC, 05:03 UTC, trước khi có kết quả)
**Không sửa phán quyết E081/E082.** Câu hỏi mới, từ bằng chứng: đưa mềm người ngoài v3 vào giúp GROUP (+1,2/+1,4, hai arm) nhưng hại REL (−0,8) vì ở Subject số ít đó là người ngoài cuộc.
Nếu chính mô tả Subject quyết định độ mở của tập — `μ_ik += (1 − [i ∈ v3_k])·w_o·d_k` (w_o khởi tạo 0) — thì Subject số nhiều mở rộng, Subject số ít giữ v3, không luật số lượng, không nhánh.
Cùng câu hỏi cho CAI: cổng văn bản 768 chiều cần bước học đủ để học. **Một giá trị duy nhất ghi trước, không dò: `gate_lr` = 3e−4** cho w_o và cho w của CAI.
**Arm** (seed 0, so với `APSI-np-pt`): `SSM-open` (SSM-noground + độ mở), `CAI-g` (CAI với gate_lr). [r84a](specs/r84a.json), GPU1 sau r82a.
**Tiêu chí H84a (SSM-open):** Full > 0 với CI không chứa 0; GROUP ≥ +1,0 với CI không chứa 0; REL cận dưới CI > −1,0 và REL so với `SSM-noground` ≥ 0 (điểm); same_id_ap ≥ −0,3. Chẩn đoán phải cho thấy tỷ trọng ngoài v3 ở GROUP lớn hơn ở DUAL/REL (cơ chế đúng như giả thuyết).
**Tiêu chí H84b (CAI-g):** như H82, cộng độ lệch chuẩn λ theo văn bản ≥ 0,02 (cổng thật sự học); nếu không thì vẫn chưa kiểm được.
Đạt → seed 7/21.

*(05:37 UTC)* `SSM-fixed` so với `SSM`: Full −0,46 [−0,74; −0,19], GROUP −0,74 → học membership có tác dụng (không chỉ là đưa thêm người). `CAI-const` ≈ `CAI` (Full −0,03). r84a lần 1 hết bộ nhớ trên GPU1 8 GB (CRASH hạ tầng): chạy lại với `micro` 8 (cùng mục tiêu).

### E084 · Kết quả `SSM-open` (06:39 UTC) [GPU1 e017x/r84a.log; e081/member-SSM-open.json]
- So với APSI-np-pt: Full +0,17 [−0,22; 0,62], GROUP +1,30 [0,09; 2,75], REL −0,92 [−1,99; 0,18], same_id_ap −0,01. So với `SSM-noground`: REL −0,13. **H84a KHÔNG ĐẠT** (Full CI chứa 0; REL không đỡ).
- Chẩn đoán: cổng độ mở có học (‖w_o‖ = 1,8) nhưng tỷ trọng ngoài v3 gần như như nhau giữa các case (IND 0,23, GROUP 0,27, DUAL 0,24, REL 0,25). Mô tả Subject đóng băng không cho một cổng tuyến tính đọc được số nhiều/số ít, khớp E047 (prior số lượng từ vector câu không đủ).
- **Tổng kết dòng membership (E081, E084):** đưa mềm người ngoài v3 cho GROUP +1,2 đến +1,4 (ba arm, đều có ý nghĩa) nhưng REL −0,8 đến −0,9 (n.s.), Full không có ý nghĩa; trần với membership hoàn hảo chỉ +1,3 Full. Đóng dòng này; ghi vào bài như một đánh đổi có giải thích và một giới hạn của biểu diễn văn bản đóng băng (số lượng, vị trí).

### E084 · Kết quả `CAI-g` (07:12 UTC)
So với APSI-np-pt: Full +0,03 [−0,17; 0,24], same_id_ap −0,06, mọi case n.s.; so với `CAI`: +0,06 n.s. Cổng học yếu (sd λ theo văn bản 0,019, p5–p95 0,63–0,70, dưới ngưỡng 0,02 ghi trước). **H84b KHÔNG ĐẠT.** Đóng hướng danh tính có điều kiện: trọng số thân/đầu (hằng hay theo câu) không phải đòn bẩy.

### E085 · Kiểm tra hội tụ: 2000 bước (ĐĂNG KÝ TRƯỚC, 07:12 UTC)
Mọi so sánh hôm nay đều dao động ±0,2 quanh APSI-np. Kiểm một giả định nền: 1000 bước có đủ hội tụ không. Một arm `APSI-np-2k` (2000 bước, mọi thứ khác như APSI-np), không dò thêm.
**Quy tắc:** nếu Full ≥ +0,3 với CI không chứa 0 so với APSI-np-pt thì nền đang thiếu huấn luyện → các so sánh sau dùng 2000 bước (và chạy lại nền 3 seed); nếu không, giữ 1000 bước. Không chọn số bước khác ngoài hai giá trị này. [r85a](specs/r85a.json), GPU1.

### E083 · Kết quả `PRF` (07:54 UTC) [GPU3 e017x/r83a.log]
So với APSI-np-pt: Full +0,08 [−0,07; 0,24], same_id_ap +0,08 [−0,05; 0,22], IND +0,13, GROUP −0,30, mọi case n.s.; chi phí 9.951 s (khoảng 5 lần một arm thường). Cơ chế được dùng mạnh (γ = 1,12, τ = 17) nhưng chỉ sắp xếp lại điểm, không tăng AP.
**H83 KHÔNG ĐẠT.** `PRF-shuf` không chạy (chỉ cần nếu PRF đạt; dừng có chủ ý sau arm PRF, nên orch3 ghi "r83a FAILED").

**Tổng kết vòng E081–E084 (danh tính và membership):** membership hoàn hảo (oracle) +1,3 Full; mọi cơ chế danh tính/membership học được đều trong ±0,2 Full quanh APSI-np, trừ lợi ích GROUP của membership mềm đi kèm thiệt hại REL. Với đặc trưng SigLIP 2 đóng băng, bộ chấm này đã gần bão hoà ở phía danh tính; REL bị giới hạn bởi biểu diễn văn bản đóng băng (số lượng, vị trí, quan hệ — E047, E084, E024–E031).

### E086 · Trung bình 3 seed fit cho hệ cuối (ĐĂNG KÝ TRƯỚC, 07:54 UTC)
Không phải cơ chế mới: câu hỏi kỹ thuật cho công thức cuối. Lưu điểm held-out của seed 7, 21 cho APSI-np và Z-core (seed 0 đã có), [r86a](specs/r86a.json) GPU3. So trên TRAIN cross-fit, bootstrap theo album, 2 seed D:
(a) ensemble APSI-np (3) so với ensemble Z-core (3): lợi ích của APSI-np còn giữ khi cả hai đều ensemble (Full CI không chứa 0)?
(b) ensemble APSI-np so với trung bình các seed đơn của APSI-np: nhận ensemble vào công thức cuối nếu Full ≥ +0,3 với CI không chứa 0 (chi phí chấm ×3, ghi kèm).

## §16 — Chỉ đạo người dùng (08:05 UTC): "APSI tăng khả năng binding nhưng không giúp cải thiện retrieval, hãy tập trung vào khả năng kết hợp … hãy phân tích điều tôi nhận ra trước". E086 (lưu điểm seed 7/21 cho ensemble) **dừng theo yêu cầu**, hoãn.

**Bằng chứng đã có cho nhận xét.** Cùng một mẫu lặp lại: APSI-np (probe_bind IND +2,1 có ý nghĩa, DUAL +1,0, REL +1,2; Full +0,63, lợi ích chủ yếu ở IND); PCR (probe_bind DUAL +2,3, Full ≈ 0); PGA (+4,2, Full ≈ 0); B-learned-cf (+5,4/+6,4, Full −1,5); E080-CF (probe_text DUAL +4,7, Full −0,2).
E023: AUC (Full Positive so với âm "đúng người, sai điều kiện"): cosine điều kiện với binding oracle 0,868 (DUAL) / 0,754 (REL), không binding 0,821 / 0,695, câu ↔ toàn ảnh 0,865 / 0,888.

### E087 · Chẩn đoán: vì sao binding tốt hơn không thành thứ hạng tốt hơn (ĐĂNG KÝ TRƯỚC, 08:05 UTC; chỉ đo)
Lưu điểm held-out của các phản thực probe (dời điều kiện, đổi vai) cho `Z-core` và `APSI-np` seed 0 ([r87a](specs/r87a.json), GPU3). Đo trên CPU, theo case:
(1) **Cỡ hiệu ứng binding**: (điểm thật − điểm phản thực) trên ảnh dương, chia cho khoảng cách điểm tới âm bản khó nhất xếp ngay trên/dưới; tỷ lệ ảnh dương mà phản thực đổi được thứ hạng so với âm bản IC.
(2) **Kết hợp**: phần phương sai điểm trong query do số hạng học được so với điểm nền S_D; AUC (dương so với âm IC) của điểm cuối so với điểm nền.
Giả thuyết M87: probe tăng nhờ những dịch chuyển rất nhỏ (nhỏ hơn nhiều so với khoảng cách tới âm IC gần nhất), nên tỷ lệ "đổi được thứ hạng" gần 0 và gần như như nhau giữa APSI-np và G-core. Nếu đúng, nút thắt là cách bằng chứng gắn người được *kết hợp* vào điểm, không phải độ đúng của binding.

### E085 · Kết quả (08:17 UTC) [GPU1 e017x/r85a.log]
`APSI-np-2k` so với APSI-np-pt: Full **−2,64 [−3,15; −2,12]**, mọi case giảm (IND −2,77, GROUP −1,99, DUAL −3,49, REL −1,51), same_id_ap −1,15. Huấn luyện lâu hơn làm quá khớp; theo quy tắc ghi trước **giữ 1000 bước**. Ghi nhận: bộ chấm quá khớp nhanh trên TRAIN cross-fit (thêm 1000 bước mất 2,6 điểm), nên mọi cơ chế thêm tham số cần được so ở cùng ngân sách bước.

### E088 · Kết hợp có cổng binding (RGS) (ĐĂNG KÝ TRƯỚC, 08:33 UTC, trước khi có kết quả; người dùng: "GPU1 đang trống, thử ngay")
**Động cơ (§16).** Bằng chứng gắn người thì đúng vai nhưng yếu (AUC IC: DUAL 0,868, REL 0,754). Câu ↔ toàn ảnh thì mạnh nhưng mù vai (REL 0,888); cộng thẳng vào điểm làm DUAL giảm đơn điệu (E057).
Ở REL, phần học được còn làm AUC IC tệ hơn điểm nền (0,832 → 0,821, E087). Binding và bằng chứng mạnh hiện là hai đường cộng độc lập: binding không điều khiển việc tin bằng chứng mạnh, nên binding tốt hơn không thành thứ hạng tốt hơn.
**Cơ chế.** `điểm += w·σ(κ·m + b)·sc`; `sc` = cos(câu, vector toàn ảnh) chuẩn hoá z trong Top-500 của truy vấn; `m` = biên binding: điều kiện (thân + đầu, đã chuẩn hoá) trên người gán mềm theo danh tính cho mỗi thành viên (`softmax_j(β·id)` trong ảnh) trừ trung bình điều kiện trên những người còn lại; ảnh một người so với trung bình quần thể (0); trung bình trên thành viên.
Một công thức cho mọi case. w = 0 lúc đầu (đúng APSI-np); κ, b, β học được (bước nhanh). Không nhánh, không luật.
**Arm** (nền APSI-np, seed 0, 1000 bước, so với `APSI-np-pt`): `RGS`, `RGS-open` (cổng = 1: cộng thẳng) — [r88a](specs/r88a.json) GPU1; `RGS-shufgate` (biên của ứng viên kế tiếp) — [r88b](specs/r88b.json) GPU3.
**Tiêu chí H88.** `RGS`: Full > 0 với CI không chứa 0; REL ≥ 0 (điểm); cận dưới CI của DUAL > −1,0; probe_role DUAL không giảm có ý nghĩa; same_id_ap ≥ −0,3. Cổng là nguyên nhân chỉ khi `RGS` > `RGS-open` **và** `RGS` > `RGS-shufgate` (Full hoặc DUAL, CI không chứa 0).
Nếu `RGS` ≈ `RGS-open`: biên binding hiện tại quá nhiễu để làm cổng → bước tiếp là nâng chất lượng bằng chứng điều kiện gắn người, không phải kết hợp. Đạt → seed 7/21.

### E087 · Kết quả (08:43 UTC) [GPU3 e087/zcore-vs-apsi.json; script (`../../scripts/experiments/sigir/remote/e087_binding_use.py`)]

| seed 0, TRAIN | G-core AP | APSI-np AP | AP mất khi dời điều kiện: G-core / APSI-np | APSI − G-core | AP mất khi tráo vai: G-core / APSI-np | AUC dương vs IC: nền / G-core / APSI-np |
|---|---|---|---|---|---|---|
| ALL | 70,99 | 71,76 | 2,87 / 3,43 | **+0,56 [0,22; 0,92]** | 0,26 / 0,34 | 0,877 / 0,925 / 0,927 |
| IND | 71,74 | 72,69 | 2,68 / 3,27 | **+0,59 [0,16; 1,04]** | 0 / 0 | 0,888 / 0,941 / 0,944 |
| GROUP | 73,63 | 73,00 | 2,74 / 2,73 | −0,01 | 0 / 0 | 0,872 / 0,924 / 0,914 |
| DUAL | 72,13 | 72,79 | 4,56 / 5,48 | +0,91 [−0,63; 2,54] | 2,73 / 3,45 | 0,830 / 0,897 / 0,894 |
| REL | 61,66 | 62,51 | 2,99 / 3,60 | +0,60 [−0,45; 1,69] | 0,43 / 0,64 | 0,832 / **0,821 / 0,828** |

Cỡ hiệu ứng trung vị trên ảnh dương 0,11 → 0,14 độ lệch chuẩn điểm; khoảng 27–28 % ảnh dương đổi thứ tự so với âm IC khi dời điều kiện (cả hai mô hình).
**M87 BỊ BÁC.** APSI-np *dùng* binding nhiều hơn G-core có ý nghĩa (+0,56 AP), xấp xỉ phần lớn mức tăng Full của nó (+0,77 ở seed này), tập trung ở IND. Nhận xét "binding tăng mà retrieval không" đúng ở DUAL/REL (mức dùng tăng nhưng n.s.) và GROUP (không tăng; AUC IC còn giảm 0,924 → 0,914).
Ở REL, phép kết hợp vẫn làm AUC IC thấp hơn điểm nền (0,828 so với 0,832) — đúng chỗ E088 nhắm tới.

### E089 · Giai đoạn 0: backbone đóng băng có đọc được điều kiện gắn vai khi vai được đánh dấu? (ĐĂNG KÝ TRƯỚC, 09:01 UTC; chỉ đo; người dùng: "tiếp tục tự động nghiên cứu")
**Bối cảnh (§16).** Giải pháp triệt để được đề xuất là **Role-Bound Verification (RBV)**: binding sinh mặt nạ vai trên token ảnh, vai tiêm vào token, câu điều kiện ở mức token với "Subject k" mang cùng vai, một bộ kiểm chứng hạng thấp thay kênh điều kiện theo người. RBV chỉ đáng xây nếu backbone đóng băng *có thể* đọc quan hệ/vai khi vai đã gắn.
**Đo** (e089_marks.py (`../../scripts/experiments/sigir/remote/e089_marks.py`), dựa trên E031): cùng truy vấn, ứng viên (F so với C, TRAIN, ảnh 768 px) và cách gán cặp chỉ theo danh tính như E031. Khung đỏ cho người gán với Subject 1, xanh cho Subject 2; câu điều kiện (văn bản công khai của truy vấn) thay chỗ giữ chỗ cố định "Subject 1/2" bằng "the person in the red/blue box". AUC F so với C: `mark`, `swap` (tráo màu trên ảnh = tráo vai), `plain` (ảnh không khung, "a person / another person"), `sent` (ảnh không khung · vector câu của hệ thống, mốc E031 ≈ 0,88 ở REL); độ nhạy vai: tỷ lệ F có mark > swap.
**Quy tắc quyết định (ghi trước).** Đầu tư RBV nếu ở REL **cả hai**: AUC(`mark`) ≥ max(AUC `sent`, AUC `plain`) + 0,02, **và** độ nhạy vai trên F ≥ 0,55 (DUAL hoặc REL). Nếu `mark` ≈ `swap` (độ nhạy vai < 0,55): backbone đóng băng không đọc vai kể cả khi được đánh dấu → không xây RBV, ghi giới hạn backbone vào bài.
Lưu ý: đánh dấu bằng hình ảnh đã có trong tài liệu (red-circle prompting, Set-of-Mark); đây là phép đo năng lực, không phải phương pháp. GPU1 sau r88a.

### E088 · Kết quả `RGS` (09:07 UTC) [GPU1 e017x/r88a.log]
So với APSI-np-pt: Full −0,12 [−0,35; 0,14], IND −0,15, GROUP +0,28, DUAL −0,31, REL −0,10 (đều n.s.), same_id_ap +0,07, id_r1 −0,48; **probe_role DUAL +2,27 [0,48; 4,22]**.
Tham số học được: w = 0,21 (bằng chứng toàn ảnh có được dùng), **κ = −0,41 (ngược dấu giả thuyết)**, b = 0,52, β giảm 4 → 1,74 (gán mềm phẳng hơn).
Đọc: cổng học cách tin toàn ảnh *hơn* khi biên binding thấp — toàn ảnh được dùng để *bù* chỗ bằng chứng gắn người thiếu, không để *xác nhận* nó. **H88 KHÔNG ĐẠT** (Full). Chờ `RGS-open`, `RGS-shufgate` để kết luận về cổng.
*(09:10 UTC)* Quyết định: dừng `RGS-open` (chỉ có nghĩa khi `RGS` đạt; bản cộng thẳng đã đo ở E057 `S-rho-raw`); để `RGS-shufgate` chạy nốt trên GPU3 (thông tin rẻ). GPU1 chuyển ngay sang E089 — phép đo quyết định cho nguyên lý mới (vai *bên trong* phép kiểm chứng thay cho cổng bên ngoài; κ < 0 của RGS cho thấy biên binding theo người không phải tín hiệu xác nhận đáng tin).

### E088 · `RGS-shufgate` và kết luận (09:18 UTC)
`RGS-shufgate` so với APSI-np-pt: Full −0,18 [−0,40; 0,08], DUAL −0,65 n.s.; ngang `RGS` (−0,12). Nội dung cổng không có tác dụng. **E088 đóng: binding làm cổng ngoài không biến bằng chứng toàn ảnh thành thứ hạng.**

### E089 · Kết quả giai đoạn 0 (09:18 UTC) [GPU1 e089/marks.json]

| AUC F vs C (TRAIN) | mark | swap | plain | sent | độ nhạy vai F / C |
|---|---|---|---|---|---|
| DUAL (359 q, 848 F, 4.509 C) | 0,823 | 0,823 | 0,861 | 0,866 | 0,58 / 0,53 |
| REL (396 q, 812 F, 5.509 C) | **0,806** | 0,805 | 0,885 | 0,881 | **0,45** / 0,49 |

**Quy tắc ghi trước: KHÔNG ĐẠT.** Khung vai *làm hại* bằng chứng (REL 0,885 → 0,806); khung đúng vai ≈ khung tráo vai; độ nhạy vai ở REL dưới ngẫu nhiên. SigLIP 2 base đóng băng không đọc vai/quan hệ ngay cả khi vai được đánh dấu trực tiếp trên ảnh.
Giới hạn của phép đo: zero-shot, khung mảnh trên ảnh 256 px; một bộ tiêm vai *học được* trong không gian đặc trưng chưa bị bác trực tiếp, nhưng sẽ phải học đọc quan hệ từ 4,9 nghìn truy vấn trong chế độ quá khớp nhanh (E085) — tiên nghiệm thấp. Theo quy tắc, **không xây RBV trên backbone đóng băng**.
**Kết luận chung §16:** binding đã được dùng tốt ở mức người (E087); thứ còn thiếu cho DUAL/REL/GROUP là năng lực biểu diễn quan hệ có vai của backbone đóng băng (E047, E084, E089, E023 #3). Đây là giới hạn của ràng buộc "không đổi backbone", không phải của cách kết hợp.

### E090 · APSI nói lên điều gì: binding-use của hợp nhất cảnh mức ảnh so với mức người (ĐĂNG KÝ TRƯỚC, 09:44 UTC; chỉ đo)
Câu hỏi của người dùng: nếu APSI là phương pháp, nhánh tương tác người–toàn ảnh chứng minh được điều gì? Luận điểm cần kiểm: *ngữ cảnh cảnh chỉ giúp khi được neo vào người* — cùng thông tin toàn cảnh, đưa vào ở mức ảnh (`S-rho-raw`, E057) thì làm giảm mức dựa vào binding và hại vai DUAL; đưa vào qua toán tử neo người (APSI) thì tăng mức dựa vào binding.
**Đo:** thước đo E087 (AP mất khi dời điều kiện; khi tráo vai; AUC dương vs IC) cho `S-rho-raw-cdump` (GPU3, seed 0) và lặp E087 ở seed 7 cho G-core và APSI-np (GPU1). [r90a](specs/r90a.json), [r90b](specs/r90b.json).
**Dự đoán (ghi trước):** (i) binding-use(APSI-np) − binding-use(G-core) > 0 ở seed 7 (lặp E087); (ii) binding-use(`S-rho-raw`) ≤ binding-use(G-core), và AP mất khi tráo vai ở DUAL của `S-rho-raw` < G-core. Nếu (ii) sai thì luận điểm "neo vào người là phần quyết định" không được hỗ trợ.

## §17 — KHOÁ KIẾN TRÚC CUỐI và đọc canonical VAL một lần (người dùng, 09:52 UTC: "chốt kiến trúc cuối cho paper, chạy nó trên VAL")

**Công thức khoá (trước khi đọc VAL):** `APSI-np` = G-core (frozen SigLIP 2, grounding thống nhất bank e054, φ trên [id, c_body, c_head], max trên người ảnh / mean trên thành viên, bộ đọc song tuyến hạng 16 ở 3e−5, listwise, 1000 bước) với kênh thân thay bằng toán tử APSI:
lưới token 8×8, cơ sở R = 128 (cache e070/z.pt), prior cục bộ 1,0, **noperson** (chọn ngữ cảnh theo câu + vị trí tương đối, không số hạng ngoại hình người), cổng σ(b0 + w0·v − κ(lse − log P)), trộn lồi crop/ngữ cảnh.
Spec [e017/v5a.json](specs/v5a.json) (arm `APSI-np-pt` = cấu hình APSI-np seed 0, đã tái lập APSI-np), `fit_seeds` 0/7/21 trên toàn TRAIN, trung bình điểm như mọi lần đọc VAL trước; code md5 dc342aad (các tuỳ chọn mới đều tắt). Kiểm tra trước: cache phủ 100 % ảnh ứng viên VAL (cả hai seed D); gói VAL trên GPU3 khớp md5 với GPU1.
**Bằng chứng TRAIN dẫn tới khoá:** Full 3 seed +0,63 [0,30; 0,94] so với G-core, same_id_ap +0,58, IND +0,78 (có ý nghĩa); DUAL/REL +0,5 n.s.; GROUP −0,33 n.s.; dùng binding nhiều hơn G-core +0,56 AP (E087); chi phí chấm 1,7×. H1 (đăng ký §13) bị bác, H1′ đạt — báo cáo trung thực.
**Tiêu chí đọc (ghi trước):** so với G-core VAL (70,19 / 64,75; per-query `VAL Z-core.npz`): nhận APSI-np làm kiến trúc cuối nếu Full VAL > G-core với CI ghép cặp theo album không chứa 0; nếu CI chứa 0 nhưng Full ≥ −0,3, Macro ≥ −0,5 và mỗi case ≥ −2 thì báo cáo là "không kém, cơ chế có bằng chứng" và quyết định cùng người dùng. Kèm: VAL khi dời điều kiện sang người khác (binding). Không đọc TEST.

### §17 · Kết quả canonical VAL (đọc một lần, 10:12 UTC) [GPU3 e017x/v5a.out.json, e017x/v5a.compare.json; per-query `VAL APSI-np-pt.npz`]

| canonical VAL | Full | Macro | IND | GROUP | DUAL | REL | same_id_ap | ID-R@1 |
|---|---|---|---|---|---|---|---|---|
| G-core | 70,19 | 64,75 | 73,20 | 63,32 | 64,47 | 58,00 | 79,74 | 85,28 |
| **APSI-np (khoá)** | **70,84** | **65,43** | 73,86 | 63,00 | **66,44** | 58,43 | 80,61 | 84,61 |
| Δ (CI ghép cặp theo album) | **+0,65 [0,13; 1,20]** | +0,68 | +0,65 [−0,03; 1,36] | −0,31 [−2,50; 1,03] | **+1,97 [0,73; 4,45]** | +0,43 [−0,26; 1,56] | **+0,87 [0,57; 1,23]** | −0,67 [−1,56; 0,34] |

Theo fit seed: 70,84 / 70,70 / 70,98 (ổn định). Binding trên VAL: dời điều kiện sang người khác làm Full 70,84 → 66,29, **bound − moved = +4,55 [3,39; 6,00]**; DUAL 66,44 → 54,73.
**Theo tiêu chí ghi trước: ĐẠT** (Full > G-core, CI không chứa 0). **APSI-np là kiến trúc cuối.** Cả hai mục tiêu tham vọng đều đạt trên VAL: Full ≥ 70 (70,84) và Macro ≥ 65 (65,43).
So với TRAIN: Full +0,65 (TRAIN 3 seed +0,63) tái lập; ở VAL lợi ích dời sang DUAL (+1,97 có ý nghĩa), GROUP vẫn không tăng. ID-R@1 giảm nhẹ, n.s. (guardrail mềm theo hiến chương).
Tiếp theo: dựng pipeline TEST (người dùng yêu cầu), kiểm tra tương đương trên VAL trước, rồi đọc TEST một lần cho APSI-np và G-core.

### E090 · Kết quả (10:29 UTC) [GPU3 e087/zcore-vs-srho.json; GPU1 e087/zcore-vs-apsi-s7.json; GPU3 e017x/val-apsi-vs-srho.json]
**(ii) BỊ BÁC.** Hợp nhất cảnh mức ảnh (`S-rho-raw`, seed 0) dựa vào binding *nhiều hơn* G-core: AP mất khi dời điều kiện +1,10 [0,68; 1,56] so với G-core (DUAL +1,66, REL +2,42, đều có ý nghĩa); AP mất khi tráo vai ở DUAL 4,34 so với 2,73. Như vậy "probe_role DUAL −6,1" của E057 **không** phản ánh retrieval: probe đếm hướng, còn thước đo AP cho thấy điều ngược lại — thêm một bằng chứng rằng probe không đáng tin làm tiêu chí binding.
**(i) không tái lập rõ ở seed 7:** binding-use APSI-np − G-core +0,21 [−0,13; 0,54] (seed 0: +0,56 có ý nghĩa); DUAL +1,53 [−0,03; 3,05], REL +0,89 n.s., GROUP −1,00 n.s. Trung bình hai seed khoảng +0,4: APSI dùng binding nhiều hơn G-core ở mức yếu.
**So VAL APSI-np với `S-rho-raw` (hai lần đọc đã có, không đọc mới, không dùng để chọn):** Full +0,33 [−0,40; 0,81] n.s.; **DUAL +2,35 [0,28; 4,61]** (APSI hơn), **GROUP −1,64 [−3,54; −0,31]** (cảnh mức ảnh hơn), same_id_ap +0,72 [0,19; 1,10], REL +0,26 n.s.
**Diễn giải (sửa luận điểm §17):** không đủ bằng chứng cho "ngữ cảnh chỉ giúp khi neo vào người". Hai đường ngữ cảnh **bổ sung** nhau theo case: neo người (APSI) giúp DUAL — điều kiện riêng từng vai; cảnh mức ảnh giúp GROUP — điều kiện tập thể. Luận điểm trong bài nên là: *loại điều kiện quyết định đường ngữ cảnh phù hợp*, không phải ưu thế tuyệt đối của neo người.
Hệ quả: kiến trúc đã khoá (APSI-np) không đổi. Một hướng tự nhiên sau bài (cần người dùng quyết định, phải chạy lại TRAIN + VAL): APSI cộng điểm cảnh mức ảnh trong ρ.

## §18 · WhoWeave — Ablation đầu vào của scorer trên VAL, seed 0 (13/12/2026)

**Câu hỏi.** Khi bỏ phép cộng `S_base`, scorer còn cần những tín hiệu nào trong `d`? Baseline thí nghiệm là `S_final = ρ([z; d])` với `d = [z_id, z_caption, C, z_matched, log(1+n)]`. Mỗi arm chỉ đưa các cột còn lại vào ρ. Bỏ cả `d` cho `ρ(z)`. Hai arm bổ sung dùng `ρ([z; z_caption])` và `ρ([z; z_caption, log(1+n)])`. Cả TRAIN và VAL đều dùng trực tiếp đầu ra của ρ.

**Giao thức.** GPU7, seed 0, 1.799 query VAL. Dùng chung grounder, GT alignment, membership, Hungarian, checkpoint coarse, ID và thứ tự Top-500, tail và evidence của `runs/official/whoweave-v2/seed-0/`. Mỗi reranker học từ đầu với cùng thứ tự batch và khởi tạo tham số chung. Lớp đầu của ρ lấy đúng các cột tương ứng từ ma trận khởi tạo đủ chiều. Fit chuẩn hóa trên TRAIN cho các cột còn lại. Chạy đủ 20 epoch (1.020 bước), chọn giá trị lớn nhất của `(Full + Macro)/2` chưa làm tròn tại epoch 5, 10, 15, 20 và ưu tiên epoch sớm khi hòa.

**Kết quả VAL** theo %, epoch là checkpoint được chọn. Chỉ chạy seed 0 nên không ước lượng được SD giữa các seed.

| Scorer | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `ρ([z; d])` | 20 | 71,218 | 64,658 | 74,804 | 62,839 | 59,712 | 61,275 | 86,159 |
| Bỏ `z_id` | 20 | 71,278 | 64,584 | 74,941 | 62,508 | 59,794 | 61,093 | 86,659 |
| Bỏ `z_caption` | 15 | 66,655 | 61,283 | 69,574 | 59,804 | 55,663 | 60,091 | 83,880 |
| Bỏ `C` | 20 | 71,220 | 64,456 | 74,912 | 62,757 | 58,974 | 61,182 | 85,937 |
| Bỏ `z_matched` | 20 | 71,059 | 64,768 | 74,509 | 62,839 | 60,974 | 60,751 | 86,715 |
| Bỏ `log(1+n)` | 20 | 70,791 | 64,122 | 74,445 | 60,785 | 59,200 | 62,059 | 85,714 |
| Bỏ `C` và `z_matched` | 20 | 71,027 | 64,456 | 74,630 | 62,761 | 60,554 | 59,877 | 86,492 |
| Chỉ giữ `log(1+n)` trong `d` | 20 | 66,590 | 60,457 | 69,911 | 60,413 | 53,805 | 57,699 | 83,880 |
| Bỏ `d`, chỉ dùng `z` | 15 | 66,770 | 60,729 | 70,064 | 59,730 | 55,840 | 57,280 | 84,491 |
| Chỉ giữ `z_caption` trong `d` | 10 | 70,638 | 63,689 | 74,461 | 60,574 | 60,167 | 59,555 | 86,326 |
| Chỉ giữ `z_caption` và `log(1+n)` trong `d` | 20 | 70,920 | 64,368 | 74,515 | 61,983 | 60,441 | 60,535 | 85,937 |

**Δ so với baseline đủ năm cột**, tính bằng điểm phần trăm. Ghép cặp AP theo query trên cùng 80 cụm album, lấy mẫu lại toàn cụm 8.000 lần (seed bootstrap 94). Tính lại trung bình của bốn loại query và Macro trong từng lượt. Cả 8.000 lượt đều đủ bốn loại. CI 95% theo phân vị 2,5% và 97,5% cho từng so sánh, có điều kiện trên seed 0.

| Scorer | ΔFull [CI 95%] | ΔMacro [CI 95%] |
|---|---:|---:|
| Bỏ `z_id` | +0,060 [−0,232 đến +0,337] | −0,074 [−0,662 đến +0,308] |
| Bỏ `z_caption` | −4,563 [−5,903 đến −3,399] | −3,375 [−4,741 đến −2,156] |
| Bỏ `C` | +0,002 [−0,248 đến +0,241] | −0,202 [−0,628 đến +0,326] |
| Bỏ `z_matched` | −0,159 [−0,610 đến +0,168] | +0,111 [−0,260 đến +0,717] |
| Bỏ `log(1+n)` | −0,427 [−0,941 đến −0,100] | −0,535 [−1,626 đến +0,150] |
| Bỏ `C` và `z_matched` | −0,191 [−0,796 đến +0,144] | −0,202 [−1,546 đến +1,018] |
| Chỉ giữ `log(1+n)` trong `d` | −4,628 [−5,781 đến −3,628] | −4,201 [−5,979 đến −2,967] |
| Bỏ `d`, chỉ dùng `z` | −4,449 [−5,640 đến −3,418] | −3,929 [−5,469 đến −3,070] |
| Chỉ giữ `z_caption` trong `d` | −0,580 [−1,091 đến −0,023] | −0,968 [−2,177 đến +0,168] |
| Chỉ giữ `z_caption` và `log(1+n)` trong `d` | −0,299 [−0,857 đến +0,029] | −0,289 [−1,262 đến +0,753] |

### Đề xuất trên seed 0

- **Nếu muốn rút gọn còn hai cột, chọn `z_caption` và `log(1+n)` làm ứng viên.** So với chỉ giữ `z_caption`, thêm số người giúp Full tăng 0,282 và Macro tăng 0,679 điểm, trong khi ID-R@1 giảm 0,389 điểm. So với baseline, cả hai CI chứa 0 và vẫn cho phép mức giảm tới 0,857 điểm Full và 1,262 điểm Macro. Chưa thể kết luận ba cột bị bỏ cùng lúc là dư thừa.
- **Ưu tiên bỏ riêng `z_id` khỏi scorer.** Full tăng 0,060 điểm, Macro giảm 0,074 và ID-R@1 tăng 0,500. Hai CI của ΔFull và ΔMacro đều chứa 0. Đây là ứng viên đơn giản hóa, chưa đủ bằng chứng để khẳng định tương đương.
- **Giữ `z_caption` và `log(1+n)`.** Bỏ riêng từng cột làm Full giảm lần lượt 4,563 và 0,427 điểm với cả hai CI nằm dưới 0. Chỉ giữ `z_caption` cũng làm Full giảm 0,580 điểm. GROUP giảm 2,265 và REL giảm 1,720 điểm so với baseline trong arm này.
- **Cân nhắc bỏ riêng `C` hoặc `z_matched` tùy mục tiêu.** Bỏ `C` cho Full gần bằng baseline nhưng DUAL giảm 0,738 điểm. Bỏ `z_matched` cho Macro cao nhất (64,768) và ID-R@1 cao nhất (86,715), với ΔFull −0,159. Bỏ đồng thời cả hai làm REL giảm 1,398 điểm và khoảng bất định của ΔMacro còn rộng. Các phép đo chỉ đánh giá đầu vào scorer, chưa đánh giá việc bỏ Hungarian ở upstream.

**Đối chiếu artifact.** Checkpoint `rerank/main/seed-0.pt` ở epoch 20 đạt Full 70,880 và Macro 64,297. Trên GPU7 chưa có artifact đủ điều kiện ghép cặp cho baseline `ρ([z; d])`, nên vòng này train baseline để lấy AP từng query. Đã kiểm tra hash checkpoint, normalization, thứ tự batch, khởi tạo sau bước fit normalization, membership, candidate bank và tail. Các bảng dùng cùng 1.320 IND, 168 GROUP, 149 DUAL và 162 REL. Chỉ dùng TRAIN và VAL, giữ main chính thức để chờ quyết định.

Artifact trên GPU7 nằm trong `/workspace/whoweave-scorer-val/outputs/seed-0/<arm>/`, gồm checkpoint, lịch sử train, bảng chọn epoch, normalization, `result.json` và `per-query.npz`. File `/workspace/whoweave-scorer-val/seed0-val.csv` lưu số liệu trước khi làm tròn và SHA-256 của từng checkpoint, kết quả từng query và tham số khởi tạo.

## §19 · WhoWeave — Sàng lọc thành phần trên upstream cố định, VAL (13/12/2026)

**Phạm vi SCREEN_FIXED_UPSTREAM.** Codex B, nhánh `research/b-minimal-c3d6979`, snapshot `c3d69790abc58965786bec514bad5a81104906fc`. Khóa thiết kế tại `37d08ef` trước khi chạy arm mới (SHA-256 manifest `a61c2b2ec12d270e2f653eec4fdd2c57035c340d70ce33a6b4b285cab195bb27`). Giữ `ρ([z_person; normalize_TRAIN(z_caption, log1p(n))])`, không cộng điểm base. Candidate, thứ tự, tail, membership và identity giữ nguyên theo seed. Việc chọn coarse lịch sử có dùng base có Hungarian để phá hòa. Seed 0 chọn epoch 10 với CandidateRecall@500 cao nhất duy nhất (98,132%). Cần đối chiếu riêng khi có upstream mới.

**Quy tắc.** Học lại reranker từ đầu, 20 epoch, VAL ở 5/10/15/20, tối đa hóa (Full + Macro)/2 chưa làm tròn, hòa lấy epoch sớm. Giữ nguyên thứ tự batch và lấy cột tương ứng của khởi tạo chung. So sánh theo điểm phần trăm, arm trừ B. Khoảng 95% phân vị từ 8.000 lượt bootstrap ghép cặp theo 80 cụm album (seed 94), tính lại Macro từng lượt. Biên thực dụng cho chiến dịch mới là Full 0,30, Macro 0,50 và DUAL 1,00. Muốn kết luận không thua kém, cả ba cận dưới phải vượt âm của từng biên. Đây không phải chuẩn SIGIR hay biên đặt trước cho §18. REL được báo riêng. Khoảng theo album chỉ có điều kiện trên các lần fit hiện có.

**B, seed 0.** Replay trực tiếp `whoweave-scorer-val/outputs/seed-0/caption-log-count` trên GPU7. SHA-256 checkpoint `de841f7c9b523b8575da084bcb42793d7e12f60ca60a59242bbc06dc2a300815`. Kiểm tra lại fingerprint TRAIN/VAL, thứ tự sampler, lựa chọn checkpoint và moments từ 4.893 query TRAIN. Tất cả vector per-query khớp chính xác với file gốc trên 1.799 query VAL. Epoch 20 đạt Full 70,920%, Macro 64,368%, IND 74,515%, GROUP 61,983%, DUAL 60,441%, REL 60,535%, ID-R@1/5/10 85,937/96,109/97,610%, ID-mAP 33,068% và ID-filtered Full 79,754%. Đây là replay cùng một lần fit. Artifact B tại `/workspace/whoweave-minimal-ablation-b1/runs/whoweave-minimal-ablation-b1/seed-0/B/` trên GPU7.

### Thay view trực tiếp với basis U của B, seed 0

**O-I** giữ nguyên phép tính visibility với tám hệ số bằng 0 và bias 3, thay riêng hai view đủ điều kiện. Sentence, fallback và hàng một Subject giữ nguyên từng giá trị của B. Mã hóa lại sentence trên RTX 4060 lệch tối đa 0,001098 so với cache RTX 3060 nên đã loại bản sentence tính lại trước khi fit. Các view có mask phải mã hóa mới trên RTX 4060, còn khác biệt số học tiềm tàng giữa GPU. O-I dùng cùng U đã fit với learned ownership, do đó kết quả chưa xác nhận việc bỏ fit ownership. **O-S** dùng cùng vector sentence cho hai Subject. Bảng ghi %, Δ và CI 95% theo điểm phần trăm.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 20 | 70.920 | 64.368 | 74.515 | 61.983 | 60.441 | 60.535 | 85.937 | — | — | — | — |
| O-I | 20 | 71.037 | 64.655 | 74.542 | 62.119 | 61.028 | 60.930 | 86.270 | +0.117 [-0.111, +0.322] | +0.286 [-0.075, +0.590] | +0.587 [-0.044, +1.391] | +0.395 [-0.186, +0.648] |
| O-S | 20 | 71.067 | 65.013 | 74.398 | 61.969 | 61.862 | 61.822 | 86.659 | +0.147 [-0.192, +0.360] | +0.644 [-0.314, +1.119] | +1.421 [-1.116, +3.470] | +1.287 [-0.861, +2.265] |

Hai arm đều hoàn tất 1.020 bước và chọn epoch 20. **O-I** vượt cả ba ngưỡng cận dưới có điều kiện trên seed 0, là REMOVE-CANDIDATE ở scope trực tiếp. **O-S** có điểm cao hơn về Full, Macro và DUAL so với B, nhưng cận dưới DUAL −1,116 thấp hơn ngưỡng −1,00. Trạng thái INCONCLUSIVE. Chưa thể bỏ auxiliary fit từ kết quả dùng chung U. Hai view giống hệt nhau vẫn có thể đạt AP cao, vì vậy điểm DUAL đơn thuần không xác lập việc gán đúng điều kiện cho từng người.

### Gate và đối chứng cơ chế, VAL seed 0

Kiểm tra B xác nhận 150 bước fit ownership trên 717 nhóm TRAIN, 10.728 hàng. Norm gradient cuối của omega là 0,004965. Cả chín trọng số khác initialization và khớp cache. Kiểm tra các mốc 5/10/15/20 gồm sampler, loss, tham số, số bước và hai moment Adam hữu hạn. Không có bản ghi từng gradient để kiểm tra hồi tố. Các phép tiếp nối sau màn sàng lọc là thăm dò, ghi trong `research_b/followup.md` tại `8c982df`. A-T giảm Full và chưa qua biên nên kích hoạt A-E để tách ảnh hưởng của text trực tiếp và log-partition.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-T | 20 | 70.758 | 64.359 | 74.262 | 62.740 | 60.206 | 60.226 | 85.992 | -0.162 [-0.430, +0.029] | -0.010 [-0.545, +0.265] | -0.235 [-1.057, +0.987] | -0.309 [-1.633, +0.281] |
| A-G | 20 | 70.848 | 64.690 | 74.212 | 62.913 | 59.948 | 61.688 | 86.215 | -0.072 [-0.415, +0.214] | +0.322 [-0.434, +0.751] | -0.493 [-1.022, +1.192] | +1.153 [-1.407, +2.753] |
| CROP | 15 | 69.828 | 63.605 | 73.219 | 63.167 | 58.653 | 59.382 | 85.548 | -1.092 [-1.800, -0.300] | -0.763 [-1.993, +0.322] | -1.788 [-3.295, -0.516] | -1.153 [-2.991, -0.296] |
| IMG | 10 | 49.899 | 39.727 | 55.457 | 38.043 | 32.525 | 32.883 | 54.808 | -21.021 [-25.234, -18.734] | -24.641 [-32.565, -21.725] | -27.916 [-43.152, -23.699] | -27.652 [-37.889, -22.318] |
| UNBOUND | 15 | 70.473 | 64.119 | 73.934 | 62.751 | 58.460 | 61.331 | 85.381 | -0.446 [-1.368, +0.271] | -0.249 [-1.963, +0.567] | -1.981 [-3.974, -0.383] | +0.795 [-2.545, +2.235] |
| A-E | 20 | 70.983 | 64.785 | 74.378 | 62.756 | 60.674 | 61.331 | 85.992 | +0.063 [-0.339, +0.324] | +0.416 [-0.340, +0.832] | +0.233 [-0.237, +1.766] | +0.796 [-1.573, +2.021] |
| POS | 20 | 70.784 | 64.023 | 74.490 | 62.052 | 59.780 | 59.771 | 86.326 | -0.135 [-0.430, +0.177] | -0.345 [-1.037, +0.386] | -0.661 [-1.245, +0.851] | -0.764 [-2.398, +0.366] |
| NATIVE | 15 | 67.521 | 60.985 | 71.105 | 59.302 | 57.206 | 56.325 | 83.713 | -3.399 [-4.462, -2.514] | -3.384 [-5.251, -1.628] | -3.235 [-5.520, -0.935] | -4.210 [-7.222, -0.289] |

**Đọc kết quả seed 0.** A-G là ứng viên gate đơn giản nhất để đo tương tác, chưa qua biên Full và DUAL. A-T không qua cả ba biên và giảm REL 0,309 điểm. A-E không qua biên Full, text vẫn ảnh hưởng qua E. POS tiết kiệm 99,3 giây train (184,8 so với 284,1), song giảm cả Full, Macro, DUAL và REL. NATIVE bỏ correction ở cả crop và scene value, giảm rõ trên ba endpoint. Giữ bilinear reader ở scope này.

**Cơ chế.** IMG khởi tạo lớp đầu ρ bằng hai cột tương ứng, có 1.185 so với 46.741 tham số reranker. Mức giảm lớn xác nhận giá trị thêm của nhánh person sau coarse, có khác biệt capacity. CROP giảm Full, DUAL, REL nhưng tăng GROUP 1,184 điểm. UNBOUND làm DUAL giảm 1,981 điểm, GROUP tăng 0,769 và REL tăng 0,795. Trên TRAIN, số bộ qua φ tính theo member hợp lệ tăng từ 17.118.897 lên 303.040.115 mỗi epoch. Thời gian train 2.005,9 giây, scoring 6,23 giây so với B 284,1 và 1,55. Max trên n² có thêm cơ hội chọn cực trị. Cả 431 cặp query–ảnh dương DUAL trong Top-500 có ít nhất hai detection. Chưa có cohort được xác nhận riêng là đúng identity nhưng sai phân bổ điều kiện. Không suy diễn tỷ lệ gán đúng vai từ AP.

Kết quả chưa xác nhận ba seed. Theo cập nhật của người dùng, chỉ mở seed khác khi đã chốt kiến trúc cuối.

### Kiểm tra cơ chế trên checkpoint đã chọn

Chênh lệch là AP gốc trừ AP sau can thiệp, điểm phần trăm, kèm CI theo album. Swap dùng 145 DUAL có đủ hai mention, view hợp lệ và member dự đoán ở cả hai vai. Reassign dùng cả 149 DUAL hoặc 162 REL, dịch vòng khác 0 theo SHA-256 của seed 94 và ID công khai của query, ảnh. Body, head và cảnh neo theo người đi cùng nhau, identity giữ nguyên. Cos là cosine trung bình hai view trên 311 query hai Subject. Đóng góp đo trung bình trị tuyệt đối của `(1−λ)(scene−crop)`.

| Arm | Cos | b | ‖w‖ | κ | λ p05 / p50 / p95 | Mean abs contribution | Swap DUAL | Reassign DUAL | Reassign REL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 0.9661 | 1.4571 | 3.9493 | 0.2593 | 0.4696 / 0.5962 / 0.7184 | 0.0145 | +0.146 [-0.408, +0.479] | +4.739 [+2.009, +6.485] | +0.198 [-2.218, +3.160] |
| O-I | 0.9698 | 1.4550 | 3.9951 | 0.2684 | 0.4613 / 0.5890 / 0.7168 | 0.0147 | +0.622 [-0.320, +1.049] | +5.033 [+2.780, +6.692] | -0.097 [-3.039, +2.834] |
| O-S | 1.0000 | 1.4722 | 3.8668 | 0.2454 | 0.4788 / 0.5952 / 0.7201 | 0.0142 | +0.000 [+0.000, +0.000] | +5.704 [+3.064, +7.944] | +1.394 [-1.031, +2.703] |
| A-T | 0.9661 | 1.5113 | 3.7421 | 0.0000 | 0.5068 / 0.6088 / 0.7020 | 0.0135 | +0.003 [-0.785, +0.617] | +4.602 [+2.758, +6.361] | -0.190 [-3.052, +3.163] |
| A-G | 0.9661 | 0.8370 | 0.0000 | 0.0000 | 0.6978 / 0.6978 / 0.6978 | 0.0092 | -0.059 [-0.626, +0.321] | +3.051 [+1.403, +5.188] | +1.292 [-1.914, +3.352] |
| A-E | 0.9661 | 0.7870 | 0.0000 | 0.0811 | 0.6696 / 0.6950 / 0.7229 | 0.0095 | +0.483 [+0.234, +0.933] | +4.173 [+2.103, +6.942] | +0.638 [-2.454, +3.112] |

Đổi nhãn đồng bộ member và view giữ nguyên mọi score ở cả sáu arm. O-S bất biến với swap. Đủ hai mention ở 311/311 query hai Subject, đủ hai nhóm member ở 306/311. Không có truncation, partial mention, mất mention hoặc thiếu view. 1.488 query một Subject dùng sentence. Mỗi arm đo gate trên 5.220.874 tổ hợp query, Subject có member và detection trong shortlist, không nhân theo số reference member. Scene phủ 100% trên các hàng này, detection phủ 99,965% trên các candidate. Không có λ ≤ 0,01 hoặc ≥ 0,99. A-G học gate hằng 0,6978. A-T có độ biến thiên trong cùng Subject bằng 0. Ở B, đóng góp có dấu trung bình −0,01022. Chi tiết omega, visibility từng vị trí, quantile và saturation nằm tại `diagnostics/seed-0/<arm>/summary.json`.

O-S vẫn nhạy mạnh với reassign dù hai view giống nhau. Cần phân biệt liên kết evidence cùng detection với khả năng đọc đúng điều kiện riêng của từng Subject. B và O-I chưa chứng minh được khả năng thứ hai. A-E nhạy với swap trên DUAL trong phép đo thăm dò. Không dùng mức giảm AP làm xác suất gán đúng vai hay hiệu quả nhân quả.

### Xác nhận phụ thuộc ownership trên seed 0, VAL

Đây là bước thăm dò sau sàng lọc. Patch thô lịch sử không còn để chiếu lại nên đã trích xuất một lần 22.642 ảnh bằng encoder đóng băng, dùng chung các byte đó cho cả panel. Tách riêng bảng sentence. Fit U riêng trên TRAIN cho từng loại view, chiếu lại scene, fit lại moments trên TRAIN và train từng reranker từ đầu. B đọc ownership đã học. O-I chỉ dùng operator với omega khởi tạo. O-S dùng cùng sentence cho hai Subject. Cả O-I và O-S trong bảng này đều không nạp omega đã học hoặc nuisance head. Cùng coarse, membership, thứ tự candidate và tail. Không gộp delta với bảng U lịch sử.

B mới hoàn tất 20 epoch, 1.020 bước, đã kiểm tra optimizer, moments, init, thứ tự batch và bốn lần VAL. B mới chọn epoch 20. Điểm dưới đây tính theo %. Delta và CI theo điểm phần trăm, so với B mới.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 20 | 70.863 | 64.170 | 74.536 | 61.549 | 60.203 | 60.393 | 85.825 | — | — | — | — |
| O-I | 20 | 71.034 | 64.615 | 74.557 | 62.387 | 60.900 | 60.614 | 86.159 | +0.171 [+0.038, +0.414] | +0.444 [+0.192, +1.107] | +0.697 [+0.052, +1.586] | +0.221 [-0.399, +0.725] |
| O-S | 20 | 71.082 | 65.044 | 74.405 | 62.005 | 61.989 | 61.775 | 86.604 | +0.219 [-0.060, +0.445] | +0.873 [+0.153, +1.352] | +1.786 [-0.674, +3.822] | +1.382 [-0.625, +2.383] |
| A-G | 20 | 70.847 | 64.668 | 74.224 | 62.934 | 60.067 | 61.448 | 86.048 | -0.016 [-0.385, +0.356] | +0.498 [-0.037, +0.932] | -0.136 [-0.896, +1.827] | +1.055 [-1.079, +2.849] |
| O-S+A-G | 20 | 70.939 | 64.962 | 74.212 | 62.918 | 60.903 | 61.814 | 86.548 | +0.076 [-0.330, +0.414] | +0.792 [-0.312, +1.179] | +0.700 [-1.740, +1.938] | +1.421 [-1.145, +2.957] |

### Panel 2×2 đã đo, VAL seed 0

Trong hai cách bỏ fit ownership, O-S có trung bình Full và Macro cao hơn và đủ ba biên so với B trong vòng U mới. Chênh lệch O-S trừ O-I là Full +0,048 [−0,287, +0,242], Macro +0,429 [−0,654, +0,895] và DUAL +1,089 [−1,608, +3,192]. Chưa chứng minh O-S hơn O-I. Theo thứ tự đã ghi trước khi xem kết quả U mới, chỉ O-S đi tiếp. Sự lựa chọn sau sàng lọc mang tính thăm dò.

Tương tác = (O-S+A-G trừ O-S) trừ (A-G trừ B). Kiểm tra hash U, view, moments không đổi khi thay gate trong từng hàng, cùng thứ tự, cùng 80 cụm album.

| So sánh | ΔFull | ΔMacro | ΔGROUP | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|
| O-S trừ B | +0.219 [-0.060, +0.445] | +0.873 [+0.153, +1.352] | +0.456 [-0.190, +1.608] | +1.786 [-0.674, +3.822] | +1.382 [-0.625, +2.383] |
| A-G trừ B | -0.016 [-0.385, +0.356] | +0.498 [-0.037, +0.932] | +1.385 [+0.213, +2.148] | -0.136 [-0.896, +1.827] | +1.055 [-1.079, +2.849] |
| O-S+A-G trừ A-G | +0.092 [-0.329, +0.500] | +0.294 [-0.732, +0.798] | -0.016 [-0.932, +0.351] | +0.836 [-2.719, +1.887] | +0.366 [-0.699, +1.714] |
| O-S+A-G trừ O-S | -0.143 [-0.466, +0.186] | -0.082 [-0.865, +0.218] | +0.914 [-0.876, +1.629] | -1.086 [-3.077, +0.151] | +0.039 [-1.479, +1.095] |
| O-S+A-G trừ B | +0.076 [-0.330, +0.414] | +0.792 [-0.312, +1.179] | +1.369 [-0.139, +2.131] | +0.700 [-1.740, +1.938] | +1.421 [-1.145, +2.957] |
| Tương tác | -0.127 [-0.537, +0.323] | -0.580 [-1.361, +0.010] | -0.471 [-2.266, +0.477] | -0.950 [-3.657, +0.124] | -1.016 [-2.087, +0.670] |

Bỏ gate thích nghi trên O-S làm tăng GROUP nhưng giảm DUAL 1,086 điểm. Chưa đạt biên không thua kém. Chưa kết luận có tương tác vì CI của tương tác còn chứa 0. Dùng O-S giữ full gate để kiểm tra riêng chi phí và chất lượng của position logits. Các so sánh và quyết định trên chỉ có điều kiện trên seed 0.

### Can thiệp trên bốn checkpoint của panel U riêng

Cùng định nghĩa và tập query như kiểm tra cơ chế trước. SHA-256 khớp checkpoint chọn. Cả bốn có độ lệch tối đa 0 khi đổi đồng bộ nhãn và view.

| Arm | Cos | b | ‖w‖ | κ | λ p05 / p50 / p95 | Mean abs contribution | Swap DUAL | Reassign DUAL | Reassign REL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 0.9661 | 1.4585 | 3.9384 | 0.2594 | 0.4715 / 0.5976 / 0.7198 | 0.0145 | +0.178 [-0.457, +0.469] | +4.703 [+1.692, +6.036] | +0.089 [-2.300, +3.047] |
| O-S | 1.0000 | 1.4725 | 3.8622 | 0.2445 | 0.4791 / 0.5954 / 0.7203 | 0.0143 | +0.000 [+0.000, +0.000] | +5.877 [+3.307, +8.266] | +1.343 [-0.920, +2.647] |
| A-G | 0.9661 | 0.8351 | 0.0000 | 0.0000 | 0.6974 / 0.6974 / 0.6974 | 0.0092 | +0.158 [-0.447, +1.000] | +3.201 [+1.463, +5.745] | +1.060 [-1.969, +3.382] |
| O-S+A-G | 1.0000 | 0.8099 | 0.0000 | 0.0000 | 0.6921 / 0.6921 / 0.6921 | 0.0094 | +0.000 [+0.000, +0.000] | +4.514 [+1.433, +6.730] | +1.055 [-1.298, +3.126] |

O-S bất biến tuyệt đối với hoán đổi view nhưng giảm DUAL khi đổi correspondence ở detection. Hai phép thử đo hai khía cạnh khác nhau. Không thể gán mức giảm này cho khả năng xác định điều kiện riêng của từng Subject.

### Position logits avec sentence, seed 0

Delta của O-S+POS được tính so với O-S, giữ nguyên full gate.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O-S | 20 | 71.082 | 65.044 | 74.405 | 62.005 | 61.989 | 61.775 | 86.604 | — | — | — | — |
| O-S+POS | 20 | 71.065 | 64.858 | 74.482 | 61.784 | 61.764 | 61.402 | 86.326 | -0.017 [-0.250, +0.356] | -0.186 [-0.858, +0.443] | -0.225 [-1.136, +0.564] | -0.373 [-0.990, +0.666] |

So với B cùng panel, O-S+POS có kết quả sau.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 20 | 70.863 | 64.170 | 74.536 | 61.549 | 60.203 | 60.393 | 85.825 | — | — | — | — |
| O-S+POS | 20 | 71.065 | 64.858 | 74.482 | 61.784 | 61.764 | 61.402 | 86.326 | +0.202 [-0.081, +0.585] | +0.688 [-0.163, +1.308] | +1.561 [-0.870, +3.540] | +1.009 [-0.680, +2.156] |

Cấu hình gộp vượt ba biên so với B, nhưng bỏ position trên O-S chưa đạt biên Macro và DUAL. REL giảm 0,373 điểm so với O-S. Giữ position trong cấu hình dùng để đo các control. Quyết định tạm giữ vì thiếu bằng chứng cho removal. Chưa xác nhận lợi ích riêng của position logits.

### Đối chứng khớp O-S, seed 0

Delta so với O-S. IMG chỉ sử dụng d. CROP loại đường scene, bao gồm gate và position. U và các view vẫn được xác thực bằng hash trong panel. Bảng ghi mỗi lần fit một dòng.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O-S | 20 | 71.082 | 65.044 | 74.405 | 62.005 | 61.989 | 61.775 | 86.604 | — | — | — | — |
| O-S+IMG | 10 | 49.899 | 39.727 | 55.457 | 38.043 | 32.525 | 32.883 | 54.808 | -21.183 [-25.283, -18.928] | -25.316 [-32.720, -22.623] | -29.464 [-44.488, -25.133] | -28.893 [-38.174, -23.857] |
| O-S+CROP | 15 | 70.125 | 64.291 | 73.303 | 63.521 | 59.361 | 60.978 | 86.048 | -0.956 [-1.578, -0.173] | -0.753 [-1.812, +0.344] | -2.628 [-5.178, -0.320] | -0.797 [-2.952, +0.581] |
| O-S+UNBOUND | 20 | 70.668 | 64.572 | 73.994 | 62.294 | 59.228 | 62.769 | 85.770 | -0.414 [-1.300, +0.388] | -0.472 [-1.808, +0.217] | -2.761 [-4.547, -1.162] | +0.994 [-1.436, +2.817] |

O-S+IMG giảm 21,183 Full và 29,464 DUAL. O-S+CROP tăng 1,516 GROUP nhưng giảm 0,956 Full, 2,628 DUAL và 0,797 REL. O-S+UNBOUND tăng 0,289 GROUP và 0,994 REL nhưng giảm 2,761 DUAL. Ba control đều đã train lại 20 epoch, 1.020 bước. UNBOUND chạy 2.025,7 giây và score 6,36 giây so với 282,8 và 1,37 cho O-S. Số phần tử max tăng từ n lên n².

#### DUAL theo số detection của các ảnh dương trong Top-500

Phân tích thăm dò sau sàng lọc. all2 là mọi ảnh dương trong shortlist có đúng 2 detection, all3plus là mọi ảnh dương trong shortlist có ít nhất 3, mixed gồm cả hai loại ảnh. Đơn vị đếm là query. Một cụm có thể hiện diện ở nhiều hàng. B dùng U lịch sử, O-S dùng U riêng. Mỗi delta so với chính cấu hình bound tương ứng. Reassign báo AP gốc trừ AP sau can thiệp.

| View | Nhóm | Query | Cụm | ΔDUAL UNBOUND | Giảm AP khi reassign |
|---|---|---:|---:|---:|---:|
| B | all2 | 14 | 6 | +2.143 | -0.084 |
| B | mixed | 11 | 6 | -2.153 | +1.052 |
| B | all3plus | 124 | 18 | -2.432 | +5.610 |
| O-S | all2 | 14 | 6 | +4.405 | -4.137 |
| O-S | mixed | 11 | 6 | -0.499 | -0.154 |
| O-S | all3plus | 124 | 18 | -3.770 | +7.543 |

Trong 149 query DUAL chỉ có 23 cụm album. 431 ảnh dương tính theo cặp query–ảnh đều có ít nhất 2 detection, trong đó 52 cặp có đúng 2. Ở all2 xu hướng ngược lại, mẫu nhỏ và có thể chịu ảnh hưởng của lỗi detection. Không có ground truth riêng cho cohort đúng ID và sai phân bổ điều kiện. Chỉ kết luận lợi ích trung bình của ghép cùng detection trên DUAL, tập trung ở nhóm có nhiều detection. Không quy về tỷ lệ đọc đúng vai. Không tạo nhãn sai cho quan hệ đối xứng.

#### Khóa kiến trúc sau seed 0

Sau khi hoàn tất cả 20 cấu hình seed 0, chốt một công thức cho bước xác nhận. O-S dùng chung sentence, bỏ fitting ownership và nuisance scorer, giữ APSI với full gate, position logits, bilinear reader ở crop và scene, ghép identity và condition trên cùng detection, giữ nguyên pooling và ρ trực tiếp. Không chọn lại kiến trúc sau khi xem seed xác nhận. Chỉ có B, O-S và ba control khớp O-S đi tiếp. A-G và POS chưa có đủ bằng chứng để bỏ các thành phần tương ứng. Việc chọn này là adaptive. Chưa có xác nhận ba seed hay end-to-end trên upstream mới.


### Xác nhận cấu hình đã chốt, VAL seed 21

Khóa O-S lúc 11:21 UTC, sau khi hoàn thành 20 cấu hình seed 0. SHA-256 của architecture.lock.json là `848b53dd60445cbdf6deefc9612fbe8f14dabb0d4a45a7b276c4f30ae5c99604`. Seed 21 dùng riêng grounding, membership, identity, shortlist và coarse epoch 7, CandidateRecall@500 đạt 98,110%. Kiểm tra ownership B đủ 150 updates, mọi trọng số đã thay đổi. Chỉ chia sẻ các hàng patch thô trùng image ID với cùng encoder, kiểm tra hash và trích xuất bổ sung 10 ảnh. Fit lại U, moments và reranker của seed 21. B chọn epoch 10 sau khi train đủ 20 epoch. So sánh với B seed 21 trong bảng sau.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 10 | 70.566 | 64.271 | 73.994 | 63.075 | 58.725 | 61.288 | 85.825 | — | — | — | — |
| O-S | 15 | 71.006 | 64.689 | 74.456 | 62.887 | 59.730 | 61.684 | 86.770 | +0.440 [+0.023, +0.944] | +0.419 [-0.115, +1.670] | +1.004 [-0.351, +2.992] | +0.397 [-1.708, +2.693] |

Đối chứng seed 21 so trực tiếp với O-S seed 21.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O-S | 15 | 71.006 | 64.689 | 74.456 | 62.887 | 59.730 | 61.684 | 86.770 | — | — | — | — |
| O-S+IMG | 20 | 49.941 | 39.734 | 55.520 | 37.992 | 32.549 | 32.876 | 54.975 | -21.064 [-25.440, -18.813] | -24.955 [-32.909, -22.324] | -27.181 [-44.090, -21.785] | -28.808 [-37.943, -23.596] |
| O-S+CROP | 10 | 70.163 | 64.419 | 73.285 | 63.557 | 58.958 | 61.877 | 85.659 | -0.843 [-1.588, -0.275] | -0.270 [-1.198, +0.633] | -0.771 [-1.822, +0.411] | +0.193 [-2.045, +3.812] |
| O-S+UNBOUND | 15 | 70.092 | 63.789 | 73.520 | 62.375 | 57.785 | 61.476 | 85.548 | -0.914 [-1.873, -0.323] | -0.900 [-2.442, +0.035] | -1.944 [-3.179, -0.766] | -0.208 [-2.285, +1.646] |

#### Diagnostics seed 21 và kết luận

Gate tính trên 5.200.289 hàng hợp lệ, không đếm lặp theo reference member. Scene phủ xấp xỉ 100%, detection phủ 99,967%. Có 311 query hai Subject, 306 có member ở cả hai vai. Không thiếu view. Đổi nhãn đồng bộ không đổi score. Chênh lệch can thiệp tính bằng AP gốc trừ AP khi can thiệp, điểm phần trăm.

| Arm | Cos | b | ‖w‖ | κ | λ p05 / p50 / p95 | Mean abs contribution | Swap DUAL | Reassign DUAL | Reassign REL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 0.9398 | 1.6952 | 3.3969 | 0.1491 | 0.5803 / 0.6830 / 0.7724 | 0.0129 | -0.326 [-2.058, +0.152] | +4.313 [+0.607, +6.636] | +2.395 [+0.157, +5.437] |
| O-S | 1.0000 | 1.5867 | 3.5524 | 0.2020 | 0.5279 / 0.6352 / 0.7443 | 0.0142 | +0.000 [+0.000, +0.000] | +4.635 [+1.341, +7.931] | +2.983 [+0.493, +6.393] |

DUAL seed 21 theo số detection trong ảnh dương thuộc Top-500. Định nghĩa nhóm như seed 0.

| View | Nhóm | Query | Cụm | ΔDUAL UNBOUND | Giảm AP khi reassign |
|---|---|---:|---:|---:|---:|
| O-S | all2 | 14 | 6 | +1.708 | -3.482 |
| O-S | mixed | 11 | 6 | -0.982 | -0.095 |
| O-S | all3plus | 124 | 18 | -2.442 | +5.971 |

**Ghép evidence cùng detection · KEEP-SUPPORTED cho DUAL trung bình.** O-S+UNBOUND trừ O-S trên DUAL là −2,761 [−4,547, −1,162] ở seed 0 và −1,944 [−3,179, −0,766] ở seed 21. Trên 124 query all3plus, chênh lệch lần lượt −3,770 và −2,442. Trên 14 query all2, chênh lệch đảo chiều +4,405 và +1,708. Cùng bộ VAL, chỉ 6 cụm cho nhóm all2. Đây là phân tích thăm dò, không chứng minh hiểu đúng điều kiện theo vai. REL tăng 0,994 khi bỏ binding ở seed 0 và giảm 0,208 ở seed 21.

**Kiến trúc và bước tiếp theo.** O-S trừ B seed 21 đạt ba biên khi xét riêng CI theo album. GROUP giảm 0,188, REL tăng 0,397. Giữ O-S cho bước xác nhận, đề xuất bỏ fitting ownership và view riêng cho mục tiêu retrieval. Chi phí giảm ở bước phụ 150 update, chưa đo được mức tiết kiệm end-to-end. Cùng 46.741 tham số reranker. Giữ person, bilinear, scene và ghép cùng detection trong phạm vi đã kiểm tra. CROP làm Full giảm ở cả hai seed, GROUP tăng ở cả hai seed, REL giảm ở seed 0 và tăng ở seed 21. Gate thích nghi và position giữ tạm. Chưa có kết luận về lợi ích riêng của từng input gate hoặc position.

**BLOCKED.** Chưa đủ seed 7. Bản có trên GPU7 chỉ có grounding, thiếu checkpoint coarse, ownership B và candidate banks cùng seed. Chưa có commit cleanup bất biến của A. Không báo mean ± SD ba seed hay kết quả end-to-end. Không mở TEST, không đổi production. 25 run gồm 24 lần train và một replay B. Đã kiểm tra thành công 749 test CPU, 3 skip, Ruff check và format.

Bàn giao tại `/Volumes/T9/rcr-b-minimal-c3d6979/runs/whoweave-minimal-ablation-b1/` gồm REPORT.md, all-runs.csv, COMMANDS.md, experimental-final.patch, resume.json. Mỗi thư mục báo cáo có registry.json và AP delta theo query. Bản ghi phụ thuộc và SHA ở result.json. Nhánh B tại `f56bd688d3453cc6599e934a6d4bbc7d6fce7625`.

### Rà soát độ phức tạp sau khi chốt O-S · 13/12/2026

Ba phép thử thăm dò bổ sung đã khóa tại commit `94c3c2a` trước khi xem kết quả mới. SHA-256 của review.json là `b57efd20a2710b21ef4d4a1eeaf7d16192b2291d1508921fb37ccf316ea50cda`. Không đổi kiến trúc tham chiếu giữa các phép thử. Mỗi hàng mới chỉ thay một thành phần so với O-S có U riêng của seed 0. Giữ nguyên coarse, đầu vào, view, U, tọa độ, shortlist, thứ tự và tail. Khớp moment probe TRAIN, config, RNG khởi tạo tham số chung, batch order, 20 epoch, 1.020 bước và lựa chọn theo Full và Macro tại 5/10/15/20. Dừng nếu gặp gradient không hữu hạn. Delta tính theo điểm phần trăm, arm trừ O-S. CI 95% theo 8.000 lần bootstrap cặp trên 80 cụm album. Chỉ cân nhắc đề xuất bỏ thêm khi đạt đủ các cận dưới −0,30 Full, −0,50 Macro và −1,00 DUAL.

- BIAS giữ 33 bias vị trí học được với khởi tạo cũ. Bỏ phần hiệu chỉnh vị trí phụ thuộc text, giữ gamma, gate, scene value và attention.
- HEAD giữ native head cosine, bao gồm fallback cũ khi thiếu head, và giữ identity head. Chỉ bỏ bilinear correction riêng của head. Body và scene vẫn dùng correction.
- SUM chỉ giữ sum/(n+1) và trung bình qua member. Loại max và 8 cột đầu vào tương ứng của ρ. Chiều vào ρ đổi từ 18 xuống 10, lấy đúng cột khởi tạo và giữ chiều ẩn.

| Arm | Epoch | Full | Macro | IND | GROUP | DUAL | REL | ID-R1 | ΔFull | ΔMacro | ΔDUAL | ΔREL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O-S | 20 | 71.082 | 65.044 | 74.405 | 62.005 | 61.989 | 61.775 | 86.604 | — | — | — | — |
| O-S+BIAS | 20 | 71.079 | 65.020 | 74.410 | 61.925 | 61.609 | 62.138 | 86.437 | -0.003 [-0.150, +0.109] | -0.023 [-0.522, +0.226] | -0.380 [-1.956, +0.024] | +0.362 [-0.226, +1.083] |
| O-S+HEAD | 20 | 70.990 | 65.081 | 74.233 | 62.738 | 61.560 | 61.793 | 86.103 | -0.091 [-0.421, +0.399] | +0.038 [-0.688, +1.076] | -0.429 [-1.939, +2.598] | +0.018 [-1.305, +1.450] |
| O-S+SUM | 15 | 68.752 | 62.371 | 72.252 | 60.698 | 58.647 | 57.885 | 83.157 | -2.329 [-3.411, -1.247] | -2.673 [-4.046, -0.751] | -3.342 [-7.074, +0.698] | -3.890 [-5.624, +0.522] |

#### Kết quả về chi phí và quyết định

| Arm | ID-R@1 | ID-R@5 | ID-R@10 | ID-mAP | ID-filtered Full | P | Train (s) | Score (s) | MiB | View | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O-S | 86.604 | 96.053 | 97.665 | 33.131 | 79.925 | 46741 | 282.8 | 1.37 | 4516 | ae59e096 | 2535cb5e |
| O-S+BIAS | 86.437 | 96.053 | 97.610 | 33.139 | 79.906 | 40333 | 377.2 | 1.35 | 4515 | ae59e096 | 2535cb5e |
| O-S+HEAD | 86.103 | 96.053 | 97.665 | 32.873 | 79.895 | 34453 | 270.5 | 1.27 | 3965 | ae59e096 | 2535cb5e |
| O-S+SUM | 83.157 | 95.831 | 97.221 | 32.336 | 78.695 | 46485 | 280.6 | 1.35 | 4227 | ae59e096 | 2535cb5e |

P đếm tham số reranker hoạt động. Train là tổng thời gian trong các epoch. Score là một lần chạy VAL sau nạp bằng chứng. MiB là đỉnh cấp phát PyTorch trong tiến trình. Giữ nguyên fingerprint theo seed. Thời gian giữa các job khác nhau có thể chịu ảnh hưởng của tải máy.

- **BIAS · INCONCLUSIVE.** Full qua biên, cận dưới Macro −0,522 và DUAL −1,956 chưa đạt. GROUP giảm 0,080 nhưng REL tăng 0,362. Bỏ 6.408 tham số, bản triển khai tra bias theo bucket tăng thời gian train 94,4 giây. Chưa kết luận mọi cách triển khai bias sẽ chậm hơn.
- **HEAD · INCONCLUSIVE.** Bỏ 12.288 tham số (26,3%), giảm khoảng 550 MiB và 12,3 giây train. GROUP tăng 0,734, REL tăng 0,018, DUAL giảm 0,429. Ba cận dưới đều chưa đạt. Có tiềm năng giảm bộ nhớ, chưa xác nhận được lợi ích riêng của correction head hay tính không thua kém của việc bỏ nó.
- **Max pooling · KEEP-SUPPORTED trong O-S seed 0.** SUM giảm Full 2,329 và Macro 2,673 với CI đều dưới 0. REL giảm 3,890 và DUAL giảm 3,342, hai CI theo case còn chứa 0. Tiết kiệm 256 tham số và 2,2 giây train. Khi bỏ max, ρ cũng mất tám cột nên phép đo bao gồm thay đổi dung lượng tương ứng.

Không mở thêm tổ hợp hoặc seed cho ba giả thuyết. O-S giữ nguyên công thức và các control trước đây. Chưa thay đổi production.

#### Rà lại luồng

| Đoạn | Kết quả kiểm tra | Hành động |
|---|---|---|
| Grounder, solver và OOF | Membership là đầu vào của coarse và evidence. Không thể suy ra giá trị riêng của từng hạng trong grounder từ bảng trên. | Giữ nguyên. Không huấn luyện lại grounder. |
| Identity và caption | Cần identity ở coarse và person pair. Caption giữ phép làm tròn FP16 của bank cũ. | Chỉ dùng caption và log1p(n) làm d trong ρ. Không thêm S_base. Không tính lại Hungarian reference–candidate. |
| Đường sentence | O-S chỉ cần vector sentence và index. Export chung trong thí nghiệm vẫn lấy sentence từ artifact do B chuẩn bị. | Khi tích hợp, xuất sentence trực tiếp từ encoder đóng băng. Kiểm tra hash trước khi bỏ dependency B. |
| U và scene | U joint dùng patch, text, body crop TRAIN, chuẩn hóa Gram từng nguồn theo trace. | Giữ sampling và U của seed. Không đổi thứ tự hay tập ảnh fit. |
| Đọc body, head, identity và pooling | Khi thiếu head, body thay thế embedding head. Correction của body còn dùng cho scene. | Không gộp hai reader dựa vào riêng các hàng fallback. |
| Khởi tạo | Lệnh lấy mẫu theo appearance_rank không trực tiếp tham gia forward của O-S nhưng làm thay đổi RNG khởi tạo ρ và reader tiếp theo. | Không xóa độc lập nếu cần giữ paired init. |

O-S có 6.624 hàng, ba bản sao sentence mỗi hàng đều bằng nhau từng bit. Có thể lưu một vector rồi dùng expand lúc đọc. Dung lượng tensor giảm từ 29,11 xuống 9,70 MiB với dtype hiện tại. Với U, lấy một hàng thay ba cho mỗi query TRAIN đưa số hàng từ 14.679 về 4.893. Sai lệch tối đa giữa hai Gram chuẩn hóa là 8,33 × 10⁻¹⁷. Để bảo toàn bytes của basis, nên giữ phép lặp logic trong lúc fit. Chưa đo độ lệch của eigendecomposition nếu bỏ lặp.

#### Chia sẻ attention tại inference O-S · REMOVE-CANDIDATE cho tính toán trùng lặp

Trên checkpoint O-S seed 0 đã chọn, hai view của mỗi query giống nhau. Giữ kích thước phép nhân ma trận trước attention để giữ thứ tự làm tròn. Dùng chung một lần tính position, softmax, tổng có trọng số và logsumexp trên từng detection cho hai slot, rồi mở rộng kết quả. Bản thử vẫn tính phép chiếu ban đầu cho cả hai slot. Chỉ áp dụng khi đã kiểm chứng mọi slot sentence trùng khớp và khi không tính gradient. Giữ đường cũ cho các view khác nhau.

- 1.799 query × 500 candidate, toàn bộ 899.500 score trùng từng bit, mọi vector chỉ số trên từng query khớp. Cùng checkpoint, cùng GPU7, batch 48, mỗi cách warm-up một lượt rồi đo 6 lượt xen kẽ, đảo thứ tự. Thời gian scoring VAL trung vị 1,3571 → 1,2411 giây, giảm 8,54%. Đỉnh cấp phát PyTorch khi score 1.983,3 → 1.932,8 MiB. Chưa đo latency toàn pipeline.
- Đối chiếu 3 batch TRAIN trên checkpoint đã chọn, không cập nhật trọng số. Loss khớp, gradient lệch L2 tương đối từ 0,0176% đến 0,0426%. Chỉ đề xuất tối ưu inference trên O-S sau kiểm tra lại với upstream cuối. Không thay đường train và không dùng kết quả replay để kết luận về training.
- Phạm vi kiểm tra là VAL seed 0 trên upstream lịch sử, CI chỉ có điều kiện trên run hiện tại. Seed 7 và xác nhận sau cleanup của A vẫn thiếu. Tất cả đã hoàn tất, GPU7 không còn tiến trình tính toán của nhánh B. Không mở TEST.

**Bàn giao.** Nhánh `research/b-minimal-c3d6979`, triển khai ba phép thử `2533794`, phép đo attention `0bd3971`. Đã qua Ruff check, format và 756 CPU tests, 3 skip do thiếu transformers hoặc CUDA opt-in. Kết quả mới ở `/Volumes/T9/rcr-b-minimal-c3d6979/runs/whoweave-minimal-ablation-b1/review/`, gồm REPORT.md, all-28.csv, panel/registry.json, attention.json, storage.json, review.patch và resume.json. 28 dòng gồm 27 lần train và một replay tham chiếu, không tính benchmark inference là arm huấn luyện.

## 2026-12-14 · WhoWeave · Kiểm tra văn bản công khai và export seed 0

Policy `whoweave-public-references-v1` giữ ID, thứ tự và mọi lần nhắc Subject.
Caption dùng `a photo of`, condition dùng `a photo where`. Cả hai đọc cùng thân
câu. Mọi member dùng chung một vector condition. Các số O-S trước đây thuộc
policy cũ. Chưa có so sánh chất lượng có đối chứng giữa hai cách viết.

- Kiểm tra đầu vào công khai trên 4.893 query TRAIN và 1.799 query VAL.
  Cả 5.947 và 2.164 lượt nhắc tương ứng đều khớp ID và thứ tự gốc.
  Parser T_sel đọc đủ số mô tả. Phần này chỉ kiểm tra văn bản.
- GPU7, RTX 4060, lấy mẫu không hoàn lại bằng `random.Random(0).sample`
  từ danh sách ID VAL theo thứ tự split. Cả 64 query có caption FP32
  và shared sentence FP16 hữu hạn, mỗi nhánh [64,768]. SigLIP2 dùng revision
  `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`.
- Chẩn đoán S_init với membership và projection identity seed 0 lịch sử,
  epoch 10. Đã đối chiếu SHA, cache ảnh, trọng số và cấu hình encoder.
  Gallery 5.684 ảnh, mỗi hàng đủ 5.683 ảnh khác nhau sau loại self.
  CandidateRecall@500 trung bình **96,987%**. Có 61/64 hàng giữ toàn bộ
  positives. Hai lần chạy cùng policy cho cùng digest thứ hạng.
- Chưa chọn lại epoch coarse trên VAL, chưa refit U hay moments và chưa
  train reranker. Chưa có Full/Macro mới hoặc bằng chứng về role binding.
  Không mở TEST. Không xuất checkpoint production từ trọng số lịch sử.

Checkout gốc `e07e46b366048fa6317686d68576aa9bcdf300f6`. Source digest
`6de618a490cffc0ee39a092a341fe81209e4320db6cb14d5e4b9c7b7552d8ec2`.
Chi tiết theo query và hashes nằm trong `/Volumes/T9/whoweave-subject-policy-b2/seed0.json`.
Bản chạy nằm trên GPU7 trong `/workspace/ww-public-refs-b2-final/smoke-seed0-qjjz8fdk/`.

## 2026-12-14 · WhoWeave · VAL seed 0 · Giữ nguyên Subject trong câu điều kiện

Hoàn tất 4.893 truy vấn TRAIN và 1.799 truy vấn VAL, 80 cụm album, gallery 5.684 ảnh. Không mở TEST. Policy `whoweave-public-references-v1` dùng chung nội dung với hai wrapper `a photo of` và `a photo where`. Một câu điều kiện dùng cho mọi member. Reranker dùng direct rho với caption z và log1p(n).

Giữ nguyên membership full và OOF seed 0 đã xác minh. Dùng lại các projection identity lịch sử, xây lại cache caption và xét lại cả ba epoch trên VAL. CandidateRecall@500 theo epoch 3, 7, 10 lần lượt là 97.512, 97.518, 97.584. Chọn epoch 10. Tất cả Top-500 VAL đều thay đổi, trung bình giữ 413,12 ảnh. Đã đối chiếu chính xác 432 hàng patch FP16, bổ sung 16 ảnh thiếu và chiếu lại scene. U rank 128 và moments fit trên TRAIN. Reranker train từ đầu 20 epoch với 1.020 bước.

| Mốc | Full | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S_init | 58.826 | 49.590 | 63.837 | 50.645 | 40.979 | 42.901 | 69.094 |
| Epoch 5 | 68.628 | 62.067 | 72.214 | 61.791 | 57.809 | 56.455 | 84.658 |
| Epoch 10 | 70.091 | 64.216 | 73.289 | 64.625 | 59.606 | 59.344 | 86.492 |
| Epoch 15 (chọn) | 70.089 | 64.222 | 73.286 | 64.544 | 59.869 | 59.191 | 86.103 |
| Epoch 20 | 70.071 | 63.869 | 73.450 | 64.541 | 59.332 | 58.151 | 85.714 |

Lệnh evaluate-reranker độc lập xác nhận các số chưa làm tròn của checkpoint được chọn. Chênh lệch tính bằng điểm phần trăm. CI 95% ghép cặp theo cụm album, 8.000 lượt, seed 94, tính lại Macro từng lượt. CI có điều kiện trên hai run sẵn có, chưa đo biến thiên do seed train.

| Chỉ số | O-S own-U cũ | Mới | Mới − cũ [CI] | Mới − S_init mới [CI] |
|---|---:|---:|---:|---:|
| full | 71.082 | 70.089 | -0.992 [-1.855, -0.098] | +11.263 [+9.898, +13.853] |
| macro | 65.044 | 64.222 | -0.821 [-2.502, +1.392] | +14.632 [+12.375, +21.535] |
| INDIVIDUAL | 74.405 | 73.286 | -1.119 [-1.922, -0.371] | +9.450 [+7.993, +11.779] |
| GROUP | 62.005 | 64.544 | +2.540 [-2.091, +6.984] | +13.899 [+8.911, +21.058] |
| DUAL | 61.989 | 59.869 | -2.120 [-3.956, +1.926] | +18.890 [+14.322, +32.770] |
| RELATIONAL | 61.775 | 59.191 | -2.585 [-6.969, +1.103] | +16.290 [+11.448, +26.706] |
| candidate_recall | 98.132 | 97.584 | -0.548 [-1.320, -0.099] | — |
| id_r1 | 86.604 | 86.103 | -0.500 [-1.974, +0.698] | — |

So sánh lịch sử chỉ mang tính mô tả. Membership, projection, khởi tạo và thứ tự batch đã đối chiếu. Cả caption, thứ hạng, đầu vào reranker và U thay đổi. Không quy toàn bộ delta cho một nhánh. Không suy ra khả năng gán vai trò từ thay đổi AP sau hoán chuyển.

- full_r1 = 67.982%
- full_r5 = 87.771%
- full_r10 = 91.662%
- id_r1 = 86.103%
- id_r5 = 96.165%
- id_r10 = 97.721%
- id_map = 33.989%
- id_filtered_full_map = 78.955%
- candidate_recall = 97.584%
- candidate_success_at_k = 99.055%
- Δ Full AP gốc trừ hoán chuyển condition trong cùng ảnh = +2.877 [+2.156, +4.035].
- Δ Full AP gốc trừ đổi nhãn membership hai singleton = +0.000 [+0.000, +0.000]. Có 305 truy vấn đủ điều kiện.

AP không đổi ở cả 305 truy vấn sau khi hoán đổi hai identity giữa hai Subject, gồm 144 DUAL và 161 REL. Trên 149 truy vấn DUAL, xáo trộn evidence điều kiện giữa các detection làm giảm AP trung bình +3.666 [+1.787, +7.781] điểm. Hai phép đo này chưa chứng minh mô hình gán đúng mệnh đề cho từng Subject.

GPU7 RTX 4060. Tổng thời gian vòng train 255.7 giây, peak 4163 MiB. Log kappa phát cảnh báo chuyển tensor sang scalar. Các gradient trung bình từng epoch đều hữu hạn. Lệnh train ban đầu dừng khi ghi khóa sau epoch 20 do thiếu bản ghi ngân sách upstream. Đã kiểm tra 17 file gốc theo SHA trong khóa lịch sử, đối chiếu projections và chạy thành công bước ghi khóa seed riêng. Không dùng các file lịch sử để resume dưới policy mới.

Checkout `e07e46b366048fa6317686d68576aa9bcdf300f6`, source digest `6de618a490cffc0ee39a092a341fe81209e4320db6cb14d5e4b9c7b7552d8ec2`. SHA checkpoint `dbacb2e9905c19ef50482d5bf5a5b2b13f98a47cda9ea16fa956988e73acf51c`. Dữ liệu chi tiết nằm tại `/Volumes/T9/whoweave-subject-policy-b2/val-seed0/`, run GPU7 tại `/workspace/ww-refs-val-s0-b2/`.

## 2026-12-14 02:01 +07 — WhoWeave SIGIR, TRAIN/VAL started

- Registered before fitting in `configs/sigir_matrix.json` (SHA-256 `a53a39674fbc5eb66e7650381863c9d797ef24c6b00bb52f10616335c8cc407c`). Base `24d06fcc2d79600c1e7f3645b9869a3e2511f9a1`. Current checkout policy `whoweave-shared-anonymized-v1`. The earlier O-S measurements belong to other runs.
- GPU7 RTX 4060 was idle before launch. First attempt qa5 stopped before fitting. A redundant standalone identity-label command required a full-gallery detector cache. The standard coarse stage constructs the same TRAIN labels itself. Verified exact TRAIN/VAL order and files for all 22,684 cached images.
- Frozen qa6 source digest `3be940e3e1c161fd34950b6ec1acd69c65281e4e7e45f6030db372c7be6663be`, package SHA-256 `49d589f7cabb2e913d57c18c88c7a7bd9547789afa789a08e7ee6fe29c018701`. Started 2026-12-13 19:00:10 UTC under `/workspace/sigir-24d06fc/qa6`. Queue at `runs/official/sigir-24d06fc/queue`. Patch and setup records at `/Volumes/T9/whoweave-sigir-24d06fc`.
- 84 stages for seeds 0, 7, 21. Each seed uses its own full/OOF grounding, coarse, basis and Top-500. S_init plus nine trained retrieval methods and three grounder-only controls. Oracle on VAL only. Official TEST requires the entire locked and verified matrix. No new TEST exposure at this entry. Historical exposures remain documented in `docs/whoweave_test_history.md`.

### 2026-12-14 06:02 +07 — QA6 interim VAL, three complete seeds

Each row uses 1,799 queries per fit. Mean ± sample SD in points. The same candidate bank, order and tail apply within a seed. Additional arms still in progress. No new TEST exposure.

| Method | Full | Macro | IND | GROUP | DUAL | REL | ID-filtered Full | ID-R@1 |
|---|---|---|---|---|---|---|---|---|
| S_init | 59.009 ± 0.156 | 48.669 ± 0.207 | 64.645 ± 0.137 | 47.820 ± 0.500 | 40.436 ± 0.317 | 41.774 ± 0.023 | 77.331 ± 0.069 | 69.798 ± 0.116 |
| main | 71.035 ± 0.349 | 64.952 ± 0.489 | 74.364 ± 0.260 | 62.636 ± 1.666 | 60.479 ± 1.218 | 62.331 ± 0.893 | 80.010 ± 0.127 | 86.363 ± 0.612 |
| image-level-fusion | 62.925 ± 0.308 | 56.426 ± 0.311 | 66.436 ± 0.346 | 57.560 ± 0.629 | 49.260 ± 0.078 | 52.448 ± 1.539 | 72.469 ± 0.416 | 82.787 ± 0.160 |
| independent-pooling | 70.277 ± 0.191 | 64.157 ± 0.111 | 73.598 ± 0.230 | 62.417 ± 0.701 | 57.390 ± 0.299 | 63.224 ± 0.292 | 79.538 ± 0.388 | 84.992 ± 0.347 |
| unbound-pooling | 70.474 ± 0.379 | 64.584 ± 0.519 | 73.693 ± 0.311 | 62.530 ± 0.868 | 59.904 ± 0.812 | 62.208 ± 0.147 | 79.747 ± 0.554 | 85.325 ± 0.389 |

At 8,000 paired draws over 80 album components, independent minus main on DUAL is −3.089 [−4.491, −2.355]. REL moves +0.894 [−0.803, +2.726]. Unbound minus main is −0.561 [−1.299, −0.146] Full, −0.369 [−1.702, +0.209] Macro, −0.576 [−1.480, +0.745] DUAL. This comparison is inconclusive on both primaries jointly. The controls differ in capacity or pooling population and cost. After post-APSI condition reassignment both controls preserve every query AP across 3 × 1,799 evaluations. Main loses 4.151 [1.823, 7.663] DUAL. Sensitivity alone cannot establish role correctness.

### 2026-12-14 09:02 +07 — QA6 retrieval VAL complete

All 27 train/evaluation runs completed. Verified SHA-256 of metrics and per-query files in each VAL bundle against its manifest. Full [VAL tables](../official/sigir-24d06fc/summary-val.md) and [CSV](../official/sigir-24d06fc/summary-val.csv) are local. Main checkpoint epochs 20, 20, 15 for seeds 0, 7, 21. Use the complete selection.json tables to verify the budget because checkpoint snapshots only include history to their own epoch. Grounder controls and final lock still pending. No new TEST exposure yet.

| Method | Full | Macro | IND | GROUP | DUAL | REL | ID-filtered Full | ID-R@1 |
|---|---|---|---|---|---|---|---|---|
| S_init | 59.009 ± 0.156 | 48.669 ± 0.207 | 64.645 ± 0.137 | 47.820 ± 0.500 | 40.436 ± 0.317 | 41.774 ± 0.023 | 77.331 ± 0.069 | 69.798 ± 0.116 |
| WhoWeave | 71.035 ± 0.349 | 64.952 ± 0.489 | 74.364 ± 0.260 | 62.636 ± 1.666 | 60.479 ± 1.218 | 62.331 ± 0.893 | 80.010 ± 0.127 | 86.363 ± 0.612 |
| w/o APSI | 70.156 ± 0.032 | 64.338 ± 0.031 | 73.320 ± 0.050 | 63.478 ± 0.510 | 58.934 ± 0.942 | 61.622 ± 0.786 | 79.479 ± 0.187 | 85.344 ± 0.686 |
| w/o bilinear condition reader | 67.220 ± 0.079 | 60.479 ± 0.139 | 70.887 ± 0.208 | 59.415 ± 1.181 | 54.201 ± 0.118 | 57.411 ± 0.341 | 76.734 ± 0.213 | 83.861 ± 0.225 |
| w/o image features in fusion | 67.633 ± 0.282 | 61.788 ± 0.362 | 70.822 ± 0.247 | 60.419 ± 0.641 | 56.961 ± 1.173 | 58.951 ± 0.976 | 77.357 ± 0.351 | 84.528 ± 0.501 |
| w/o relative-position logits | 70.843 ± 0.324 | 64.777 ± 0.400 | 74.165 ± 0.361 | 62.571 ± 1.421 | 60.619 ± 0.924 | 61.754 ± 0.994 | 79.899 ± 0.170 | 85.788 ± 0.740 |
| global-crop-share | 70.885 ± 0.232 | 65.019 ± 0.319 | 74.092 ± 0.234 | 62.962 ± 0.876 | 60.477 ± 0.908 | 62.546 ± 0.152 | 79.925 ± 0.074 | 85.751 ± 0.779 |
| unbound-pooling | 70.474 ± 0.379 | 64.584 ± 0.519 | 73.693 ± 0.311 | 62.530 ± 0.868 | 59.904 ± 0.812 | 62.208 ± 0.147 | 79.747 ± 0.554 | 85.325 ± 0.389 |
| independent-pooling | 70.277 ± 0.191 | 64.157 ± 0.111 | 73.598 ± 0.230 | 62.417 ± 0.701 | 57.390 ± 0.299 | 63.224 ± 0.292 | 79.538 ± 0.388 | 84.992 ± 0.347 |
| image-level-fusion | 62.925 ± 0.308 | 56.426 ± 0.311 | 66.436 ± 0.346 | 57.560 ± 0.629 | 49.260 ± 0.078 | 52.448 ± 1.539 | 72.469 ± 0.416 | 82.787 ± 0.160 |

The learned bilinear correction across crop and scene improves Full by 3.815 [3.062, 4.774], Macro by 4.474 [3.284, 6.101] and DUAL by 6.278 [3.739, 10.738] points. Removing caption and count at final fusion costs 3.402 Full and 3.164 Macro. APSI shows a gain on Full with uncertain Macro. Relative-position logits and adaptive gate have inconclusive primary evidence. VAL contains 149 DUAL queries in 23 album components, including 56 queries in the largest component. The 305-query singleton intersection shows zero AP differences after membership swap, including 144 DUAL and 161 RELATIONAL queries.

## 2026-12-14 · WhoWeave · Identity token trong condition (ĐĂNG KÝ TRƯỚC, 02:17 UTC, trước khi có kết quả)

**Câu hỏi.** Đưa danh tính thị giác vào ngôn ngữ có cải thiện binding Subject–điều kiện và truy hồi không?
Main hiện tại (A, `shared-sentence`) dùng một vector câu ẩn danh ("a person" / "another person" / "a group of people") cho mọi member và cả hai slot APSI; QA6 đo membership-swap = 0,000 trên 305 query, nên main không thể phân biệt vai bằng văn bản.

**Giữ nguyên:** grounding, identity projections, S_init/shortlist, APSI, pooling, fusion, loss, ngân sách epoch, quy tắc chọn và evaluator. Chỉ thay biểu diễn/đọc condition trong reranker, dưới dạng module ablation. Không TEST.

**Cấu hình.** Chung cho B–E: mỗi mention `subject k` thay bằng một vị trí role token R_slot (giữ nguyên ngữ cảnh tự nhiên, kể cả "the members of"); encode cả câu một lần qua text Transformer SigLIP2 đóng băng (gradient đi qua tới đầu vào); h_s = mean trạng thái tại các mention của slot s; u_s = chuẩn hoá(head đóng băng(h_s)); **v_s = s + α ⊙ u_s**, α ∈ R^768 khởi tạo 0 ⇒ tại init trùng điểm số main. Mention vắng ⇒ v_s = s. v_s dùng cho cả crop reader và hai slot APSI.
- B `role-token`: token = R_s.
- C `identity-token`: token = R_s + P(id_s); id_s = mean (permutation-invariant) identity body/head đóng băng của member tham chiếu do grounding dự đoán; membership rỗng ⇒ id_s = 0.
- D `identity-token-shared`: như C nhưng mọi member/slot dùng chung v = s + α ⊙ mean_s u_s.
- E `identity-token-mean`: như C nhưng cả hai role token nhận cùng id trung bình các Subject.

α ở nhóm lr thường; R_s và P ở nhóm `condition_reader_lr` sẵn có. Không thêm siêu tham số.

**Sàng lọc (TRAIN cross-fit, seed upstream 0, 5 fold theo album, epoch cuối cố định, không chọn).** Tiêu chí ghi trước để đọc VAL 3 seed:
- C được nâng lên VAL nếu trên TRAIN OOF, C − A có cận dưới CI 95% của Full **hoặc** Macro > 0, **hoặc** điểm ước lượng DUAL hay REL ≥ +1,0 với Full ≥ −0,25.
- Nếu C được nâng, B, D, E chạy VAL cùng lúc như đối chứng bắt buộc cho các so sánh B−A, C−B, C−D, C−E (không phải ứng viên riêng).
- Nếu C không đạt nhưng B đạt cùng tiêu chí, chỉ B (và A) lên VAL.
- Nếu không cấu hình nào đạt: không đọc VAL, kết luận từ TRAIN.

**Binding không được kết luận chỉ từ AP hay độ nhạy swap.** Bằng chứng binding bắt buộc: accuracy đúng-vs-đổi vai trên cặp counterfactual đã xác minh (VAL 311 = 149 DUAL + 162 REL; TRAIN 859), kèm ties và margin; tách DUAL/REL; cộng thêm membership-swap, identity-token-swap, joint relabel (tính nhất quán hoán vị), post-APSI reassignment, cos(v_1, v_2), ID-filtered Full-mAP.

Cài đặt: Codex (pha 1, Mac). Chạy: GPU7 (78.83.187.54:18133), thư mục riêng `/workspace/ww-idtok`, upstream QA6 chỉ đọc.

**Sửa đổi đăng ký (02:50 UTC, trước khi có kết quả, theo chỉ đạo người dùng).** Các ablation mới B–E chỉ chạy **seed 0** (cả TRAIN cross-fit lẫn VAL nếu đạt tiêu chí sàng lọc) rồi dừng để người dùng kiểm chứng. Không chạy seed 7/21 khi chưa có lệnh. Tiêu chí sàng lọc giữ nguyên. Hệ quả: chưa có mean ± std; CI bootstrap theo album chỉ phản ánh biến thiên do query, không phản ánh biến thiên do seed train, nên KEEP / REFINE / DISCARD chỉ là đề xuất tạm.

### Sửa đổi đăng ký 2 (03:07 UTC, trước khi train hoặc chấm bất kỳ arm nào; theo chỉ đạo người dùng)

Không thêm arm train, không đổi kiến trúc A–E, vẫn chỉ seed 0, không TEST.

**Công thức (làm rõ).** s = L2(head(LN(trạng thái vị trí cuối của câu ẩn danh))). u_k = L2(head(mean_mention LN(trạng thái tại mention của Subject k))), cùng LN và head đóng băng. v_k = s + α ⊙ u_k, **α là vector 768 chiều** khởi tạo 0, không chuẩn hoá lại v_k. Head được pretrain trên vị trí cuối, không phải vị trí mention, nên u_k **chưa được bảo đảm** căn chỉnh với không gian text–image. Đo trước khi train (chỉ TRAIN): cos(u_k, s), khả năng xếp hạng ảnh positive của u_k so với s và so với u_k lấy từ câu của query khác. Nếu u_k không vượt đối chứng câu khác: ghi là giới hạn thiết kế, không sửa kiến trúc; khi đó kết quả âm chỉ bác bỏ *cách đọc này*, không bác bỏ ý tưởng identity-in-language.

**Log thêm.** ‖α‖, ‖α⊙u‖/‖s‖, gradient norm riêng của role token và projector: 10 bước đầu và từng epoch. Parity khởi tạo kiểm cả v_k, pair features, ngữ cảnh APSI, gate, pooled z và điểm với rho/reader khác 0, vì output rho khởi tạo 0 làm phép so điểm tầm thường.

**Đo role correctness, cùng ảnh positive đã duyệt, shortlist và image_features toàn cục cố định.**
- T (text swap): điểm dưới câu gốc so với dưới câu đổi vai, membership giữ nguyên.
- M (membership swap): nguyên văn condition, tráo membership hai Subject và tính lại identity token.
- Báo win/tie/loss (tie: |Δ| ≤ 1e-6), role accuracy = win + ½ tie, margin, CI 95% bootstrap ghép cặp theo album, riêng DUAL và REL.
- M chỉ được gọi là *role correctness* trên tập **role-only**: câu âm đã duyệt đúng bằng phép đổi nhãn Subject 1↔2 của câu gốc (cho phép đổi thứ tự vế, đại từ, "the members of"), vì khi đó câu gốc + membership tráo cùng nghĩa với câu đã được duyệt là sai trên ảnh. Cặp có sửa nội dung khác chỉ báo là độ nhạy. A có M = 50% toàn tie theo cấu trúc (vector chung, pooling đối xứng).

**Audit cặp (trước kết quả).** TRAIN 859, VAL 311; khớp ID, văn bản hiện tại và SHA ứng viên 1.170/1.170. E036 khớp 842/300: 27 cặp (TRAIN 17, VAL 10) có văn bản lệch bản đã lập kế hoạch và được tạo lại ngày 11/12; suy từ số đếm, cặp VAL còn lại là câu duy nhất không tái tạo được (1.142/1.143). Phân loại sơ bộ VAL: role-only 239 (DUAL 130, REL 109), có sửa khác 72 (DUAL 19, REL 53); TRAIN 695 và 164. Duyệt ở mức ảnh theo quy trình UI (câu gốc đúng **và** câu đổi vai sai trên cùng ảnh), nhưng cả 1.828 quyết định đều là accept, 0 reject, không có người duyệt hay thời điểm trong file; chất lượng duyệt vì vậy chưa được kiểm chứng độc lập.

**Tiêu chí mở VAL (thay bản cũ), áp dụng cho X ∈ {B, C} so với A trên TRAIN OOF seed 0.** Mở nếu có X đạt R1 hoặc R2:
- R1 (truy hồi, giữ như cũ): cận dưới CI 95% của ΔFull hoặc ΔMacro > 0; hoặc ΔDUAL hay ΔREL ≥ +1,0 với ΔFull ≥ −0,25.
- R2 (role correctness): Δ role accuracy M trên tập role-only, gộp DUAL+REL, ≥ +3 điểm với cận dưới CI 95% > 0; **và** Δ role accuracy T ≥ 0 trên cùng tập; **và** ΔFull ≥ −0,25, ΔMacro ≥ −0,50.
- Nếu mở: chấm đủ A–E trên VAL seed 0. Nếu không: không đọc VAL. Đây là cổng sàng lọc có nhiều phép so, không phải kiểm định xác nhận.

**Phạm vi cross-fit.** Chỉ reranker (kèm normalization moments) được fit lại theo fold. Dùng chung giữa fold: SigLIP2, membership (OOF album riêng của grounding), identity projections và coarse/S_init, scene basis U và tập Top-K, đều từ upstream seed 0 đã fit trên TRAIN. Vì vậy số TRAIN OOF không phải ước lượng ngoài mẫu của cả pipeline; riêng C–E còn đưa identity projections đã thấy nhãn TRAIN vào text, nên lợi thế của chúng trên TRAIN có thể lạc quan. Mọi arm dùng cùng upstream, seed, fold, thứ tự batch và protocol.

### Tiến độ identity-token A–E (07:13 UTC, 14-12-2026; chưa có kết quả so sánh)

- Source train: digest 873b1bde8441…, đóng băng tại GPU7 `/workspace/ww-idtok`; artifact ở `/workspace/ww-idtok-work`. Chỉ seed 0, chỉ TRAIN, không TEST.
- Đạt: main tái tạo QA6 VAL từng query (chênh lệch 0 ở full_ap, id_filtered_full_ap, id_r1); B–E trùng A tuyệt đối lúc khởi tạo trên CUDA, gồm đặc trưng trung gian; smoke B–E.
- Cross-fit A → B → C → D → E bắt đầu 07:09 UTC (`tmux idtok`, giám sát `idtok-sup`, trạng thái `logs/campaign.status`).
- Audit cặp theo quy tắc cuối (thay số sơ bộ ở sửa đổi 2): role-only TRAIN 670/859, VAL 233/311. Đối chiếu trái/phải với tâm đầu: 257 cặp, câu gốc khớp 257, câu âm khớp 2 (đều là cặp có sửa khác); role-only 129/129 đúng và 0/129 sai.
- Cần theo dõi: gradient tới role token rất nhỏ trong smoke (~1e-9 ở bước 3), trong khi weight decay vẫn kéo token. Phải đọc log gradient trước khi diễn giải kết quả âm.
- Còn thiếu: phép đo M (tráo membership), alignment của u_k, cổng VAL. Chạy sau trên checkpoint đã lưu.

**Kết quả giữa kỳ identity-token (09:07 UTC, 14-12-2026; TRAIN cross-fit seed 0; D đang chạy, E chưa).** Full test trên source train: 777 qua, 1 bỏ qua.

| | Full | Macro | IND | GROUP | DUAL | REL |
|---|---:|---:|---:|---:|---:|---:|
| A shared-sentence | 71,710 | 68,224 | 73,656 | 70,277 | 66,445 | 62,519 |
| B role-token | 71,741 | 68,481 | 73,564 | 71,015 | 66,807 | 62,536 |
| C identity-token | 71,713 | 68,409 | 73,553 | 70,599 | 66,501 | 62,983 |

- B−A: Full +0,03 [−0,16; 0,22], Macro +0,26 [−0,11; 0,63]. C−A: Full +0,00 [−0,21; 0,21], Macro +0,18 [−0,25; 0,60]. C−B: Full −0,03 [−0,13; 0,07], REL +0,45 [0,11; 0,87] (một trong nhiều phép so, chưa hiệu chỉnh).
- Cả B và C **không đạt R1**. R2 còn chờ phép đo M; các điều kiện khác của R2 đều thoả (ΔT role-only B +0,15, C +2,30; Full, Macro trong ngưỡng).
- T trên 652 cặp role-only trong shortlist: A 31,9, B 32,1, C 34,2 (%). Cả ba dưới 50%.
- Chẩn đoán: cos(v_1, v_2) ở fold 0 là 0,990 (B) và 0,989 (C), dù ‖α⊙u‖/‖s‖ ≈ 0,3. Tức u_1 và u_2 gần như song song: cách đọc tại mention hầu như không tách được hai vai. Tráo membership chỉ đổi AP ở 14% (B) và 19% (C) query hai Subject. Gradient role token 3–5e-3, không còn lo token không học.

**Identity-token, cập nhật 09:59 UTC (14-12-2026; TRAIN cross-fit seed 0; E đang chạy).** D: Full 71,757, Macro 68,469, IND 73,590, GROUP 70,569, DUAL 66,682, REL 63,036. C−D: Full −0,04 [−0,11; 0,03], DUAL −0,18 [−0,62; 0,23], REL −0,05 [−0,38; 0,28]: giữ vector riêng không hơn vector chung.

**Chẩn đoán cách đọc (thăm dò, ngoài đăng ký; TRAIN, CPU, không train; `readout_diag.py`).** 643 cặp role-only (DUAL 331, REL 312) có đủ người dự đoán ở hai vai. Trên ảnh positive, gán mỗi Subject vào detection giống danh tính nhất (loại trừ nhau), đo (x_1−x_2)·(t_1−t_2) > 0 với crop thân:

| cách đọc | DUAL % | REL % | cos(t_1,t_2) |
|---|---|---|---:|
| mention (B/C, khởi tạo) | 48,0 [43,2; 52,8] | 44,2 [38,5; 50,3] | 0,647 |
| cả câu, vị trí cuối, "this person / another person" | 51,7 [45,9; 58,3] | 57,1 [52,0; 63,0] | 0,984 |
| B đã train (fold giữ lại) | 51,1 [46,2; 56,3] | 54,8 [49,1; 60,6] | 0,990 |
| C đã train (fold giữ lại) | 50,2 [44,4; 56,4] | 59,0 [53,0; 64,9] | 0,989 |
| tách mệnh đề bằng luật (chỉ là trần chẩn đoán) | 85,2 [79,8; 90,0] | 54,2 [48,9; 59,6] | 0,690 |

- **Đính chính mục giữa kỳ:** u_1, u_2 không gần song song lúc khởi tạo (cos 0,65); phần khác nhau không mang thông tin vai. v_1, v_2 gần trùng nhau là sau khi train.
- DUAL: crop người đủ thông tin, nút thắt là cách đọc văn bản. REL: tách mệnh đề cũng không đủ, phù hợp với việc thiếu bằng chứng cặp người.
- Đề xuất chờ người dùng duyệt: đo trần truy hồi khi đưa vector tách mệnh đề vào reranker (chỉ chẩn đoán; luật tách câu không được là phương pháp).
- Code đo T/M, cổng VAL, alignment: 809 test qua, digest c1f58f5b58c2…, đã xếp hàng trên GPU7 sau E.

### Role-reader: bộ đọc điều kiện theo Subject, train riêng (đăng ký 10:04 UTC, 14-12-2026, trước khi train; theo chỉ đạo người dùng, bỏ bước dò trần)

- **Bộ đọc** (một module chung cho mọi Subject). Một lượt SigLIP2 đóng băng trên câu ẩn danh của main cho trạng thái h_l; m_k là trung bình h tại mention của Subject k. a_k(l) = ⟨P h_l, R m_k⟩/√r + b[khoảng cách có dấu tới mention k gần nhất], r = 32, R = b = 0 lúc đầu. Δ = a_1 − a_2, trọng số token w_1 = 2σ(Δ), w_2 = 2σ(−Δ). Encode lại cả câu với log w_k cộng vào attention (key) ở mọi layer; prefix, EOS và pad giữ trọng số 1. Đọc ở **vị trí cuối**, LN và head gốc, L2. Không luật tách mệnh đề. Lúc đầu v_k = s. Query một Subject: v = s từ cache, đúng đường main.
- **Dữ liệu:** TRAIN đã duyệt, nối qua sample_id; mỗi Subject đúng một danh tính, khớp đúng một detection trong ảnh đích theo nhãn `train-supervision`. Giữ 778/859: DUAL 359/394 (loại 30 không khớp đúng một người, 5 nhiều người), REL 419/465 (36, 10).
- **Loss:** softplus((S12+S21−S11−S22)/τ), S_ij = v_i·f_j, f_j = L2(body + head, thiếu head thì dùng body), τ = 1/logit_scale pretrained. Chỉ câu gốc; negative_change chỉ để đo.
- **Ngân sách:** Adam, batch 32, lr 1e-3, weight decay 1e-4, tối đa 30 epoch. Trong phần train của fold, giữ 20% album để chọn số epoch theo L_role rồi fit lại trên toàn bộ phần train của fold với số epoch đó. Không dùng fold giữ lại, không VAL.
- **Reranker:** bộ đọc đóng băng; v_{s(i)} cho crop và APSI trước khi gộp; điểm global giữ vector toàn câu; grounder, identity, shortlist, loss listwise, 20 epoch, fold, seed 0 và thứ tự batch như A. Moments fit lại theo fold với v.
- **Báo cáo:** Full, Macro, DUAL, REL so với A với CI 95% theo album; role accuracy ở mức bộ đọc (train và fold giữ lại) và mức reranker (T, M).
- **Quy tắc giữ bước train riêng:** (i) role accuracy bộ đọc trên fold giữ lại có cận dưới CI > 50% ở DUAL, **và** (ii) đạt R1 so với A (cận dưới CI ΔFull hoặc ΔMacro > 0; hoặc ΔDUAL hay ΔREL ≥ +1,0 với ΔFull ≥ −0,25). Nếu không: không giữ.
- **Giới hạn biết trước:** reranker train trên vector do bộ đọc đã thấy chính các mẫu đó sinh ra, nên lúc train vector có thể sắc hơn lúc chấm. Báo khoảng cách train so với giữ lại. Identity, coarse, basis vẫn fit trên toàn TRAIN.

**Role-reader, sửa đổi dữ liệu (10:07 UTC, trước khi train; theo chỉ đạo người dùng: các cặp đã được duyệt, không loại).** Dùng đủ **859/859** mẫu (DUAL 394, REL 465). Crop của từng người theo thứ tự cố định, không phụ thuộc kết quả:
1. nhãn danh tính khớp đúng một detection: crop body + head đã cache (như trước);
2. không khớp (73 người, 66 mẫu): head = crop từ **khung đầu do người gán nhãn**, mã hoá bằng cùng SigLIP2 đóng băng; body = detection nhỏ nhất chứa tâm đầu đó và không chứa đầu được gán nhãn khác (39 người). Nếu không có (20 crop chung, 14 không có detection) thì f chỉ dùng head;
3. Subject nhiều người (15 mẫu): f_j = L2(trung bình f của các thành viên).
Nhãn và khung chỉ dùng để dạy bộ đọc trên TRAIN, không vào mô hình lúc chấm. Báo loss và role accuracy riêng cho 778 mẫu khớp chặt và 81 mẫu thêm. Số mẫu thay cho mục "Dữ liệu" của đăng ký trên; phần còn lại giữ nguyên.

**Role-reader, sửa đổi dữ liệu 2 (10:14 UTC, trước khi train; theo chỉ đạo người dùng).** Huỷ sửa đổi ngay trên. Chỉ train bộ đọc trên **778 mẫu khớp chặt** (DUAL 359, REL 419), đúng mục "Dữ liệu" của đăng ký gốc. Không mã hoá thêm crop đầu. 81 mẫu còn lại chỉ không dạy bộ đọc; chúng vẫn train reranker và vẫn được chấm.

**A–E kết thúc; role-reader đang chạy (10:48 UTC, 14-12-2026).**

- E: Full 71,723, Macro 68,438, DUAL 66,609, REL 62,980. C−E: Full −0,01 [−0,10; 0,08], DUAL −0,11 [−0,46; 0,28], REL 0,00 [−0,34; 0,35]: đúng danh tính không hơn danh tính trung bình.
- M (tráo membership, 652 cặp role-only, %): A 50,0 (hoà theo cấu trúc), B 51,5 [48,2; 54,7], C 47,7 [43,7; 51,5], D 49,1 [45,0; 52,8], E 52,6 [49,3; 56,1].
- **Cổng VAL: CLOSED.** B−A: M +1,53 [−1,76; 4,68]; C−A: M −2,30 [−6,34; 1,50]; R1 và R2 đều không đạt. Không đọc VAL cho B–E. Đề xuất tạm (một seed, TRAIN): DISCARD B–E theo cách đọc tại mention.
- Phép đo alignment trên GPU bị dừng để nhường GPU; chẩn đoán cách đọc trên CPU ở trên đã trả lời câu hỏi đó.
- Role-reader: source 9f8abf226e22…, `/workspace/ww-role-reader`, `tmux rolereader`, bắt đầu 10:32 UTC. 395 + 8 test tập trung qua, smoke đạt, 778 mẫu đúng như đăng ký. Fold 0: chọn 21 epoch; role accuracy 63,1% trên album inner, 96,6% trên mẫu đã học (học thuộc mạnh).

### Role-reader cross-fitting (đăng ký 10:59 UTC, 14-12-2026, trước khi có kết quả 5 fold của role-reader; người dùng duyệt)

- **Lý do:** ở fold 0, vector lúc train reranker gán đúng vai 100% (DUAL) và 93,8% (REL), còn trên fold giữ lại 72,3% (n=65) và 64,1% (n=64). Reranker có thể học tin bộ đọc quá mức.
- **Thay đổi duy nhất:** trong phần train của mỗi fold ngoài, chia 5 fold trong theo album; vector của mỗi query train lấy từ bộ đọc không học album đó. Moments và reranker dùng các vector này. Số epoch bằng số đã chọn cho bộ đọc ngoài của cùng fold, không chọn lại. Query giữ lại dùng đúng bộ đọc ngoài đã train của role-reader.
- Giữ nguyên: 778 mẫu, loss, seed 0, fold ngoài, thứ tự batch, shortlist, loss listwise, 20 epoch. Chỉ TRAIN; không VAL, không TEST.
- **So sánh:** với A (quy tắc giữ/bỏ như role-reader: cận dưới CI role accuracy DUAL giữ lại > 50% và R1) và với role-reader không cross-fit (tác dụng riêng của cross-fitting). Nếu cả hai cùng đạt, ưu tiên bản cross-fit. Đây là so sánh thứ hai trên cùng dữ liệu TRAIN, nên kết quả chỉ là sàng lọc.
- **Giới hạn:** bộ đọc fold trong học ít hơn khoảng 20% dữ liệu, nên vẫn lệch nhẹ; độ chính xác của bộ đọc trên query mới không đổi.

**Role-reader, kết quả 3/5 fold (11:25 UTC, 14-12-2026; TRAIN, seed 0, 2.937 query, 133 nhóm album).** Người dùng yêu cầu dừng sau fold 2 (chỉ số 0–2) để tiết kiệm thời gian. Yêu cầu và lệnh dừng được đặt (11:09 UTC) trước khi đọc bất kỳ số truy hồi nào; sau đó người dùng xem tạm 2 fold (11:11) trong khi fold 2 đã đang chạy.

| | A | role-reader | Δ [CI 95%] |
|---|---:|---:|---|
| Full | 73,73 | 73,85 | +0,11 [−0,16; 0,39] |
| Macro | 71,41 | 71,44 | +0,03 [−0,42; 0,57] |
| IND | 74,93 | 75,06 | +0,14 [−0,16; 0,41] |
| GROUP | 76,25 | 76,31 | +0,05 [−0,69; 1,06] |
| DUAL (271) | 70,44 | 71,47 | +1,03 [−0,24; 2,90] |
| REL (240) | 64,02 | 62,92 | −1,10 [−2,70; 0,21] |

- M (A = 50): tất cả 60,5 (+10,46 [5,22; 15,85]), DUAL 63,9 (+13,91 [7,67; 21,20]), REL 55,6 (+5,56 [−2,59; 13,46]). T: tất cả +9,18 [2,66; 15,26].
- Bộ đọc: fold giữ lại DUAL 75,4 [70,6; 79,6], REL 56,8 [50,5; 62,6]; mẫu đã học DUAL 98,8, REL 91,0.
- Quy tắc đăng ký: về hình thức đạt KEEP (ΔDUAL +1,03 ≥ 1,0; ΔFull ≥ −0,25; cận dưới role accuracy DUAL > 50). Nhưng vượt ngưỡng 0,03 điểm, CI chứa 0, chỉ 3/5 fold và REL giảm tương đương: **chưa khuyến nghị giữ**.
- Checkpoint fold 0–2 giữ nguyên; fold 3–4 có thể chạy bù.

**Role-reader cross-fitting:** 414 test qua, smoke đạt, chạy từ 11:24 UTC trên cùng 3 fold (`tmux rrcf`, `/workspace/ww-role-reader-cf-work`). Sau kết quả: soát lỗi triển khai; chỉ sửa lỗi, không chỉnh tham số theo kết quả (chỉ đạo người dùng: tự sửa lỗi và train lại nếu có).

**Role-reader cross-fitting, kết quả (12:29 UTC, 14-12-2026; TRAIN, seed 0, fold 0–2, 2.937 query, 133 nhóm album).**

| | A | role-reader | cross-fit | cross-fit − A [CI 95%] | cross-fit − role-reader |
|---|---:|---:|---:|---|---|
| Full | 73,73 | 73,85 | 73,82 | +0,08 [−0,14; 0,35] | −0,03 [−0,29; 0,19] |
| Macro | 71,41 | 71,44 | 71,41 | −0,01 [−0,50; 0,53] | −0,04 [−0,34; 0,21] |
| DUAL (271) | 70,44 | 71,47 | 71,44 | +0,99 [−0,54; 3,09] | −0,03 [−0,78; 0,85] |
| REL (240) | 64,02 | 62,92 | 62,99 | −1,04 [−3,02; 0,50] | +0,06 [−0,77; 0,59] |

- M: tất cả 60,7 (+10,71 [4,87; 16,28]), DUAL 67,4 (+17,39 [11,03; 25,24]), REL 51,2 (+1,23 [−7,48; 8,60]). T: tất cả +7,40 [0,52; 13,65].
- Cross-fitting sửa đúng phần lệch: role accuracy của vector train reranker DUAL 98,8 → 72,1 (giữ lại 75,4), REL 91,0 → 55,3 (giữ lại 56,8). Truy hồi không đổi, nên **giả thuyết "REL giảm vì tin bộ đọc quá mức" không được ủng hộ**.
- **Soát triển khai, không thấy lỗi** (`cf_audit.py`, `views.py`): không album nào nằm ở cả bộ đọc và query của nó; query giữ lại không vào bộ đọc trong; bộ đọc ngoài đúng file; thứ tự batch, cấu hình, số tham số, upstream trùng A; 2.426 query một Subject trùng từng bit với vector main; điểm chấm lại trùng điểm lưu ở 3/3 fold. Full test 850 qua.
- cos(v_k, s): DUAL 0,854, REL 0,946; cos(v_1, v_2): 0,745 và 0,897.
- **Quyết định theo đăng ký (3/5 fold, tạm):** cross-fit DISCARD (ΔDUAL 0,99 < 1,0; Full, Macro không có cận dưới > 0). role-reader thường chỉ qua ngưỡng 0,03 điểm. Hai bản tương đương. **Khuyến nghị: không giữ bước train riêng.**

**Role-reader: chạy bù fold 3–4 (đăng ký 12:55 UTC, 14-12-2026, trước khi chạy; người dùng yêu cầu đủ 5 fold).** Cả bản thường và cross-fit, cùng source, cấu hình và fold; không đổi code. Báo (a) đủ 5 fold và (b) riêng fold 3–4, là phần chưa từng chấm bằng bộ đọc. Đọc theo: M ở DUAL (cận dưới CI > 50%), T ở DUAL so với A, Full và Macro so với A, REL luôn báo. Quy tắc giữ/bỏ R1 gốc giữ nguyên và áp dụng trên đủ 5 fold. Sau lần này dừng thử nghiệm bộ đọc, bất kể kết quả.
- 13:03 UTC: người dùng chỉ cần bản cross-fit. Bản thường chỉ train nốt fold 3–4 để cung cấp bộ đọc ngoài (bản cross-fit kiểm tra checkpoint này trước khi dùng); không lập báo cáo 5 fold cho bản thường.

### Role-reader: giữ câu, cộng phần khác biệt theo vai (đăng ký 13:12 UTC, 14-12-2026, trước khi train; người dùng đề xuất và duyệt)

- **Lý do.** Viết r_1 = m + d, r_2 = m − d. L_role chỉ phụ thuộc r_1 − r_2 = 2d, nên m tự do lệch khỏi vector câu s. Ở fold 0–2, phần lệch của m chiếm 56% (DUAL) và 52% (REL) tổng thay đổi so với s.
- **Công thức:** v_1 = s + (r_1 − r_2)/2, v_2 = s − (r_1 − r_2)/2; không chuẩn hoá lại, không tham số mới. Query một Subject: v = s. Câu đổi (negative, joint relabel) dùng s của chính câu đó.
- **Tái dùng** đúng bộ đọc ngoài và bộ đọc fold trong đã train (cross-fit); chỉ train lại moments và reranker. Seed 0, đủ 5 fold ngoài, thứ tự batch, loss, 20 epoch như A. Chỉ TRAIN.
- **So sánh:** A trên đủ 5 fold (chính), báo riêng fold 3–4; bản cross-fit cũ chỉ trên fold 0–2 (đã dừng theo yêu cầu người dùng trước khi chạy reranker fold 3–4).
- **Đáng giữ nếu:** (i) M ở DUAL có cận dưới CI > 50%; (ii) ΔREL so với bản cross-fit cũ > 0 trên fold 0–2; (iii) R1 so với A trên 5 fold. Nếu chỉ đạt (i) và (ii): dùng cho phần phân tích, không thay main.
- **Biết trước:** role accuracy của bộ đọc không đổi theo cấu tạo. Đây là biến thể thứ ba trên cùng TRAIN; kết quả dương phải được xác nhận trên VAL. Bộ đọc ngoài fold 3 chỉ chọn 1 epoch (fold 0–1: 21, 23): chất lượng bộ đọc không ổn định giữa các fold.

**Role-reader bản thường, đủ 5 fold (13:36 UTC, 14-12-2026; TRAIN, seed 0, 4.893 query, 223 nhóm album).** Thay kết luận tạm trên 3 fold.

| | A | role-reader | Δ 5 fold [CI 95%] | Δ riêng fold 3–4 |
|---|---:|---:|---|---|
| Full | 71,71 | 71,86 | +0,14 [−0,06; 0,36] | +0,19 [−0,15; 0,53] |
| Macro | 68,22 | 68,45 | +0,22 [−0,18; 0,72] | +0,56 [−0,27; 1,58] |
| IND | 73,66 | 73,78 | +0,13 [−0,07; 0,32] | +0,11 [−0,14; 0,37] |
| GROUP | 70,28 | 70,21 | −0,07 [−0,52; 0,50] | −0,22 [−0,52; 0,05] |
| DUAL (394) | 66,45 | 67,97 | **+1,53 [0,29; 3,24]** | +2,63 [−0,11; 6,27] |
| REL (465) | 62,52 | 61,82 | −0,69 [−1,75; 0,15] | −0,26 [−1,63; 0,76] |

- DUAL theo fold: +2,37; +0,93; +0,20; +0,60; +5,41 (n fold 4 nhỏ, chiếm gần nửa tổng mức tăng). REL: −2,64; −0,72; −0,25; −0,12; −0,50. Số epoch bộ đọc: 21, 23, 22, 1, 8.
- M: DUAL 62,5 [56,7; 68,5], REL 52,0 [46,5; 58,3]. T so với A: DUAL +8,76 [2,66; 14,72], REL +10,28 [3,88; 17,07]. Riêng fold 3–4, M DUAL 59,4 [45,8; 71,2].
- Bộ đọc trên fold giữ lại: DUAL 74,7 [69,3; 79,6], REL 51,2 [46,5; 56,2] (ngẫu nhiên).
- Quy tắc đăng ký gốc trên 5 fold: **KEEP** (ΔDUAL ≥ 1,0 với ΔFull ≥ −0,25; cận dưới role accuracy DUAL > 50). DUAL là một trong nhiều endpoint, một seed, TRAIN: cần xác nhận trên VAL.

**Kết quả "giữ câu ± khác biệt theo vai" (14:03 UTC, 14-12-2026; TRAIN, seed 0, đủ 5 fold, 4.893 query, 223 nhóm album; source 20036deacfcf…).**

| | A | s ± d | Δ [CI 95%] | Δ riêng fold 3–4 |
|---|---:|---:|---|---|
| Full | 71,71 | 71,80 | +0,09 [−0,03; 0,19] | +0,07 [−0,09; 0,22] |
| Macro | 68,22 | 68,38 | +0,15 [−0,06; 0,39] | +0,12 [−0,20; 0,54] |
| DUAL (394) | 66,45 | 67,57 | **+1,12 [0,44; 1,94]** | +1,00 [−0,09; 2,60] |
| REL (465) | 62,52 | 61,98 | **−0,54 [−1,07; −0,16]** | −0,59 [−1,30; −0,09] |

- DUAL theo fold: +1,75; +1,88; +0,18; +0,37; +1,85. REL: −0,28; −1,91; +0,02; −0,34; −1,01.
- M: DUAL 62,8 [57,6; 68,8] (fold 3–4: 61,4 [50,8; 72,1]); REL 50,8 [44,7; 56,9]. T so với A: DUAL +9,37 [5,95; 13,36] (mức tuyệt đối 48,0), REL +4,67 [1,72; 8,23].
- So với cross-fit cũ, fold 0–2: REL +0,54 [−1,14; 2,63], DUAL +0,18 [−1,76; 1,54]. So với bản thường, 5 fold: DUAL −0,40 [−1,99; 0,77], REL +0,15 [−0,77; 1,22].
- Tiêu chí đăng ký: (i) đạt, (ii) đạt về điểm ước lượng nhưng CI chứa 0, (iii) R1 đạt. Role accuracy bộ đọc trùng bản thường đúng như dự đoán (74,65 và 51,19).
- **REL giảm nhỏ nhưng có ý nghĩa thống kê.** Giữ s không loại bỏ được thiệt hại REL, vì d ở REL gần như ngẫu nhiên.
- Phân tích thêm trên bản thường (thăm dò): DUAL bộ đọc đúng ΔAP +1,90 [0,45; 3,78], sai −0,34; REL đúng −0,51, sai −0,87 (CI chứa 0).
- Chưa dùng VAL. Bước tiếp theo cần người dùng duyệt: chốt phiên bản, ổn định cách chọn epoch, 3 seed, một lần VAL.

### Role-reader: xác nhận VAL seed 0 (đăng ký 14:13 UTC, 14-12-2026, trước khi đọc VAL; người dùng yêu cầu)

- **Phiên bản chốt:** v_1 = s + (r_1 − r_2)/2, v_2 = s − (r_1 − r_2)/2 (`role-reader-residual`). Không đổi công thức, loss, kích thước.
- **Fit trên toàn TRAIN.** Năm fold trong theo album trên mọi query TRAIN; mỗi bộ đọc fold trong train 30 epoch trên 4 fold. Số epoch E = argmin trung bình (theo số cặp) loss vai trên fold trong giữ lại, epoch sớm nhất nếu hoà. Thay cách chọn bằng một lần chia 20% album, vốn cho 21, 23, 22, 1, 8 epoch. Vector TRAIN cho reranker lấy từ bộ đọc không học album đó, tại epoch E. Bộ đọc chính fit 778 mẫu đúng E epoch, dùng cho VAL.
- **Reranker:** đúng protocol main seed 0: 20 epoch, VAL tại 5/10/15/20, chọn theo mean(Full, Macro) chưa làm tròn. So với main seed 0 (QA6), cùng query, CI 95% bootstrap theo album.
- **Tiêu chí (ghi trước):** chính: M (tráo membership) trên cặp role-only DUAL của VAL có cận dưới CI > 50%. Phụ: T ở DUAL cao hơn main. An toàn: cận dưới CI của ΔFull > −0,5. ΔDUAL, ΔREL, Macro luôn báo, kể cả khi bất lợi.
- **Giới hạn:** một seed; VAL chỉ có 149 query DUAL (123 cặp role-only), nên ΔDUAL cỡ 1 điểm có thể không có ý nghĩa dù có thật. Hai bên cùng chọn epoch trên VAL. VAL seed 0 bị dùng từ đây; chạy thêm seed sau phải nói rõ điều này. Không TEST. Cổng B–E vẫn đóng.

**Role-reader: chấm VAL bằng 5 mô hình fold đã train (ghi 14:15 UTC, 14-12-2026, trước khi đọc số; người dùng yêu cầu).** Không train thêm. Mỗi cặp: reranker A fold f và s ± d fold f, cùng phần TRAIN (4/5), cùng epoch cuối 20, không chọn theo VAL; bộ đọc ngoài của fold f tạo vector VAL. Chỉ số chính là trung bình 5 cặp theo từng query, CI bootstrap theo album; báo từng fold. Tiêu chí như đăng ký VAL seed 0: M ở DUAL role-only có cận dưới > 50%; T ở DUAL so với A; cận dưới ΔFull > −0,5; REL luôn báo. Lần đọc này dùng VAL trước lượt fit toàn TRAIN, nên lượt sau không còn là lần đọc VAL đầu tiên và phải ghi rõ.

Kết quả (14:27 UTC; VAL, 1.799 query, 80 nhóm album; script tái tạo đúng từng query main chính thức 71,319 trước khi chấm):

| | A (TB 5 mô hình) | s ± d | Δ [CI 95%] |
|---|---:|---:|---|
| Full | 70,93 | 70,98 | +0,04 [−0,10; 0,14] |
| Macro | 64,63 | 64,91 | +0,28 [−0,09; 0,51] |
| IND / GROUP | 74,38 / 62,73 | 74,30 / 62,84 | −0,08 [−0,20; 0,02] / +0,11 [−0,27; 0,37] |
| DUAL (149) | 60,06 | 60,83 | +0,76 [−0,50; 1,81] |
| REL (162) | 61,33 | 61,67 | +0,34 [−0,06; 0,52] |

- M DUAL 71,5 [67,0; 78,9] (từng mô hình 63,8; 75,2; 70,3; 63,0; 85,0); M REL 51,8 [44,8; 58,4]. T DUAL 37,2 → 51,3, +14,15 [11,14; 20,00]; T REL +8,74 [4,88; 15,30].
- **Đạt cả ba tiêu chí.** Mức giảm REL trên TRAIN không lặp lại. Năm mô hình cùng seed 0 và chung phần lớn TRAIN, nên không thay cho nhiều seed. File: `ww-role-reader-res-work/fold-val`.

## WhoWeave: tích hợp bộ đọc theo vai vào kiến trúc chính (14:37 UTC, 14-12-2026, đăng ký trước khi chạy; chỉ đạo người dùng)

- **Kiến trúc chính mới:** grounding → coarse → evidence → **bộ đọc theo vai** → reranker, với v_1 = s + (r_1 − r_2)/2, v_2 = s − (r_1 − r_2)/2 cho crop và APSI; query một Subject giữ v = s; điểm global giữ vector câu. Tên phương pháp và dữ liệu gốc không đổi.
- **Chia fold:** mọi cross-fit trong kiến trúc (OOF của grounding và bộ đọc) dùng chung một hàm, 5 fold, **một điều kiện duy nhất: danh tính Subject không giao nhau giữa các fold** (thành phần liên thông qua các danh tính cùng một query), cân bằng theo số query, không phụ thuộc seed. Thay cách chia theo thành phần album. TRAIN có 411 thành phần; fold 979/979/979/978/978. Biết trước: album không còn tách rời (100/469 album tham chiếu ở nhiều hơn một fold) và 64/7.756 ảnh (62 query có ảnh tham chiếu chung) nằm ở hơn một fold; VAL và TEST thì tách cả danh tính lẫn album khỏi TRAIN. Phân vùng gallery TRAIN và bootstrap theo album không phải cross-fit, giữ nguyên.
- **Chọn checkpoint bộ đọc:** một số epoch E chung = argmin trung bình (theo số cặp) loss vai giữ lại trên 5 fold, 1–30 epoch, sớm nhất nếu hoà; vector TRAIN lấy từ chính checkpoint epoch E của bộ đọc không học danh tính đó; bộ đọc chính fit 778 mẫu đúng E epoch, dùng cho VAL và TEST. Không dùng VAL.
- Ngân sách khác giữ nguyên (grounding 15, coarse 10, reranker 20 epoch, chọn trên VAL như cũ).
- **Chạy:** chỉ main, không ablation; lần lượt seed 0 → 7 → 21, mỗi seed train, VAL rồi TEST. Cấu hình khoá trước seed 0 và không đổi theo kết quả. So với main cũ (QA6), cùng query.
- **Công bố bắt buộc:** main cũ đã được chấm TEST ở QA6 ngày 14-12; đây là lần chấm TEST thêm cho phương pháp đã đổi sau các lần đọc VAL seed 0 ở trên.

**Sửa đổi cách chia fold (14:43 UTC, trước khi chạy; người dùng chốt).** Mọi cross-fit trong kiến trúc (grounding OOF và bộ đọc) tách **cả danh tính Subject lẫn album**: thành phần liên thông qua danh tính Subject và album của ảnh tham chiếu cùng mọi ảnh positive. TRAIN: 219 thành phần; fold 979/979/979/978/978; DUAL 66/68/111/78/71; REL 87/75/114/119/70; không danh tính, album hay ảnh nào nằm ở hơn một fold. Khớp với cách tách VAL và TEST. Thay cho "một điều kiện duy nhất" ở đăng ký trên; phần còn lại giữ nguyên.

**Role-reader s ± d, train trên toàn TRAIN, VAL seed 0 (ghi 15:48 UTC, 14-12-2026; chạy 14:35–15:15 UTC; source d2f755ce802b…; 1.799 query, 80 nhóm album).** So với main chính thức seed 0, cùng protocol.

| | Main | s ± d | Δ [CI 95%] |
|---|---:|---:|---|
| Full | 71,319 | 71,447 | +0,13 [−0,20; 0,36] |
| Macro | 65,416 | 65,940 | **+0,52 [0,18; 0,85]** |
| IND / GROUP | 74,54 / 63,97 | 74,47 / 63,84 | −0,07 [−0,38; 0,16] / −0,13 [−0,96; 1,04] |
| DUAL (149) | 60,82 | 63,06 | **+2,23 [0,80; 3,63]** |
| REL (162) | 62,32 | 62,39 | +0,07 [−0,68; 0,55] |

- M DUAL 76,0 [70,9; 85,2]; T DUAL 37,8 → 62,2, +24,39 [17,80; 33,05]. M REL 59,2 [48,6; 68,7]; T REL +10,68 [−1,67; 16,88].
- E = 26 (trung bình 5 fold theo album); epoch tốt nhất riêng từng fold 26, 6, 26, 15, 1. Đường loss phẳng (0,637–0,698) nên E vẫn ít chắc chắn; role accuracy fold trong tại E: 76,7; 64,9; 69,8; 65,8; 54,7.
- Đạt cả ba tiêu chí đã đăng ký. Một seed; đây là lần đọc VAL thứ hai của công thức này.

**Đính chính và chốt trước khi chạy main mới (16:48 UTC, 14-12-2026).** Thứ tự xếp các thành phần bằng nhau dùng khoá cố định (album nhỏ nhất rồi danh tính). Số query mỗi fold vẫn 979/979/979/978/978 và không trùng danh tính, album hay ảnh; theo loại: DUAL 71/51/129/75/68, REL 86/71/95/134/79 (thay cho 66/68/111/78/71 và 87/75/114/119/70 ghi trước đó, vốn lấy từ script đo nhanh có khoá tuỳ ý). Không dò khoá theo kết quả. Code A–E, các bản bộ đọc thử nghiệm và tài liệu giao thức cũ đã gỡ; patch lưu tại `/Volumes/T9/whoweave-idtok/archive`.

**Bắt đầu chạy chính thức main mới (17:48 UTC, 14-12-2026, GPU7).** Source `31ab364d809f…`, fold digest `a347d4e81a5a…`, cấu hình khoá trong `campaign.json`. Trước khi chạy: full test trên server 723 qua, 2 bỏ qua (cả hai chạy riêng đều qua: một trên CUDA, một trên TRAIN thật, đúng 778 mẫu); chạy thử 1 epoch qua hết TRAIN và VAL, không mở TEST, kết quả đã xoá. Server đã được dọn sau khi sao lưu về `/Volumes/T9/gpu7-backup-20261214`. Seed 0 → 7 → 21, không ablation.

**Đăng ký ablation cuối (18:40 UTC, 14-12-2026, trước khi có VAL/TEST của main mới hoặc của bất kỳ ablation nào; người dùng duyệt).** Cả ba seed, dùng lại upstream và checkpoint của main cùng seed, chỉ train lại reranker; chọn trên VAL, khoá toàn bộ, rồi chấm TEST một lần.
- **Bảng chính:** A1 shared condition (v1 = v2 = s); A3 unanchored role representation (v_k = r_k, cùng bộ đọc và fold); B1 independent pooling; B2 unbound pooling; B3 = A1 + B1; C1 w/o APSI; C2 person-agnostic context (bỏ vị trí tương đối, mọi người trong ảnh nhận cùng ngữ cảnh); D1 w/o bilinear reader; D3 image-level fusion (baseline).
- **Phụ lục:** A4 w/o cross-fitting, B4 w/o max pooling, B5 subject-balanced pooling, C4 global crop share, D2 w/o image features; năm ablation grounding (chỉ chấm grounding).
- **Checkpoint cố định:** M (swap Subject–điều kiện; swap v1/v2 và swap membership là một phép), T (swap câu), W (tráo bằng chứng điều kiện giữa đúng hai người trên ảnh positive: ngữ cảnh, crop, cả hai), J (đổi nhãn Subject đồng thời ở selection và condition), tráo người ngẫu nhiên, K = 100/250/500, oracle membership. T, M theo cặp, W và oracle chỉ trên VAL.
- **Luận điểm và so sánh quyết định:** (1) identity–condition correspondence: main − B2, main − B1 (Full, query hai Subject). (2) Subject-specific binding: main − A1 (DUAL); interaction I = (main − A1) − (B1 − B3) trên AP; M và T của main > 50%. (3) Ngữ cảnh mà không mất đúng người: main − C1, main − C2 (Full); W-ngữ cảnh > 50%; ID-filtered Full và ID-R@1 không thấp hơn C1. Chỉ kết luận khi CI 95% theo album loại 0 (hoặc 50%) và cả ba seed cùng dấu. Các so sánh còn lại là mô tả.
- **Ràng buộc cấu trúc biết trước, không tính là bằng chứng:** M của A1 và B3 luôn 50%; M của B1 bằng 50% khi hai Subject có số người bằng nhau; W-ngữ cảnh của C1 và C2 luôn 50%.
- **Dữ liệu:** không có cặp ảnh "cùng danh tính, cùng nội dung, khác người thỏa mãn" đã xác minh trong VAL (dò chuỗi không thấy cặp đảo vai khớp hoàn toàn), nên W là can thiệp ở mức đặc trưng.
- **Biết trước từ main cũ (QA6, VAL 3 seed):** C2 −0,19 Full và C4 −0,15 Full, chưa kết luận; B2 −0,56 Full; B1 −3,09 DUAL; D1 −3,8 Full.

**Soát luồng chính (18:39 UTC).** Codex gpt-6.3-astra soát độc lập source `31ab364d809f`: không có lỗi làm đổi số liệu trong luồng chính thức. Lỗi luồng: seed 21 dừng sau VAL vì bước tổng hợp tự động đọc cả TEST chưa đủ seed; xử lý bằng cách chạy tiếp đúng các bước khoá/TEST còn lại của driver (`finish21.sh`), không sửa source, không fit lại. Trên dữ liệu thật seed 0: 0/1.071 danh tính, 0/814 album, 0/10.612 ảnh trùng giữa các fold hoặc giữa TRAIN và VAL.

**Làm rõ đăng ký (19:33 UTC, 14-12-2026; viết SAU khi đọc VAL seed 0 của main mới, trước mọi ablation).** (a) Điều kiện "M và T của main > 50%" lấy trên cặp chỉ đổi vai, gộp DUAL và RELATIONAL; luôn báo kèm từng loại. (b) "ID-filtered Full và ID-R@1 không thấp hơn C1": CI 95% của hiệu không nằm hoàn toàn dưới 0; đây là kiểm tra yếu, không phải chứng minh tương đương.

**Main mới, VAL seed 0** (so với main cũ cùng seed, ghép cặp 1.799 query, 80 nhóm album): Full 71,32 → 71,25 (−0,07 [−0,40; 0,27]); Macro +0,09 [−0,65; 0,70]; IND −0,14; GROUP −1,00 [−3,12; 0,13]; **DUAL 60,82 → 62,31 (+1,49 [0,38; 2,87])**; REL 0,00 [−1,32; 1,11]. Cặp chỉ đổi vai: M gộp 66,2 [58,5; 74,9], DUAL 75,2, REL 55,3; T gộp 49,3 [43,6; 60,3], DUAL 54,9, REL 42,7. Bộ đọc: E = 17, role accuracy ngoài fold 64,6%. Chênh lệch gồm cả cách chia fold mới và grounding train lại; phần riêng của bộ đọc vai do ablation A1 đo.

**Main mới, TEST seed 0** (xong 19:49 UTC, 14-12-2026; checkpoint khoá trước TEST; so với main cũ cùng seed, ghép cặp 2.307 query, 107 nhóm album): Full 76,41 → 76,64 (+0,22 [−0,01; 0,46]); Macro 72,64 → 73,05 (**+0,41 [0,06; 0,82]**); IND −0,02 [−0,17; 0,15]; GROUP +0,22 [−0,40; 0,90]; DUAL 67,22 → 68,20 (**+0,97 [0,10; 2,01]**); REL +0,45 [−0,30; 1,73]; query hai Subject **+0,71 [0,17; 1,40]**; ID-R@1 +0,13. Một seed. Từ đây mọi lựa chọn sau thời điểm này phải ghi là đã thấy TEST seed 0; danh sách ablation và quy tắc kết luận đã khoá lúc 18:40 UTC, trước số này. Bản sao: `/Volumes/T9/whoweave-idtok/official-main`.

**Thử code ablation trên dữ liệu thật, main seed 0, VAL (20:36 UTC, 14-12-2026; thư mục tạm, không phải kết quả chính thức; checkpoint main đã khoá).** Bốn ablation mới đúng: query một Subject không đổi; A3 giữ nguyên v1 − v2 (sai lệch 6e-8); A4 chỉ đổi TRAIN. Chấm lại khớp tuyệt đối điểm đã lưu. Hai lỗi của phép đo J (đường dẫn ảnh VAL; tự kiểm đòi thứ tự đuôi ngoài top 500 trùng tuyệt đối) giao Codex sửa. Đã nhìn thấy: W (252 cặp hợp lệ) ngữ cảnh DUAL 42,5 / REL 41,6; crop DUAL 66,9 / REL 38,4; cả hai DUAL 66,9 / REL 44,0. J (311 query): giữ top-1 92,9% (reranker) và 92,6% (toàn hệ thống), ΔAP trung bình +0,05 và +0,32 điểm. **W-ngữ cảnh ở seed 0 không ủng hộ điều kiện > 50% của luận điểm 3**; không đổi định nghĩa hay điều kiện vì số này.

**Main mới, seed 7** (xong 21:51 UTC, 14-12-2026; checkpoint khoá trước TEST; so với main cũ cùng seed, ghép cặp, CI 95% theo album). Reranker chọn epoch 20; bộ đọc E = 22, role accuracy ngoài fold trung bình 64,8% (0,674; 0,658; 0,659; 0,649; 0,598). Hash dữ liệu trong manifest trùng seed 0.

| | VAL seed 7 | TEST seed 7 | TEST trung bình seed 0 và 7 |
|---|---|---|---|
| Full | 70,65 → 70,99 (+0,35 [−0,10; 0,74]) | 75,94 → 76,02 (+0,08 [−0,24; 0,38]) | 76,17 → 76,33 (+0,15 [−0,08; 0,37]) |
| Macro | 64,44 → 65,08 (+0,64 [−0,23; 1,14]) | 71,92 → 72,08 (+0,16 [−0,29; 0,57]) | 72,28 → 72,56 (+0,28 [−0,04; 0,61]) |
| IND | +0,20 [−0,16; 0,52] | −0,01 [−0,32; 0,24] | −0,01 [−0,18; 0,14] |
| GROUP | +0,46 [−0,82; 1,65] | −0,54 [−1,09; 0,17] | −0,16 [−0,68; 0,42] |
| DUAL | +1,67 [−1,25; 3,31] | **+1,08 [0,07; 1,96]** | **+1,03 [0,23; 1,81]** |
| REL | +0,22 [−1,38; 1,42] | +0,11 [−1,13; 0,71] | +0,28 [−0,34; 0,76] |
| Hai Subject | +0,92 [−0,75; 1,69] | +0,58 [−0,15; 1,16] | **+0,64 [0,15; 1,08]** |
| ID-R@1 | −0,06 [−0,52; 0,24] | −0,39 [−0,95; 0,19] | −0,13 [−0,48; 0,23] |

Cặp chỉ đổi vai, VAL seed 7 (226 cặp): M gộp 66,2 [59,6; 70,0], DUAL 70,3 [64,0; 79,8], REL 61,2 [47,8; 67,0]; T gộp 56,9 [51,6; 64,3], DUAL 58,9 [51,8; 69,0], REL 54,4 [44,4; 65,4]. T gộp khác dấu so với mốc 50% giữa hai seed (49,3 ở seed 0), nên theo quy tắc đã đăng ký "cả ba seed cùng dấu" phần T của luận điểm 2 **đã không thể đạt**, bất kể seed 21.

**Main mới, đủ ba seed** (seed 21 xong 23:54 UTC, 14-12-2026; `ALL DONE` 23:54:06; mỗi seed có khoá riêng trước TEST). Kết quả: `results/official/whoweave-main`, bản sao `/Volumes/T9/whoweave-idtok/official-main`. Seed 21 dừng sau VAL đúng lỗi tổng hợp đã biết và chạy tiếp bằng `finish21.sh`, không fit lại. Epoch reranker theo VAL: 20 / 20 / 10 (seed 21: 66,589; 68,120; 68,090; 67,851 tại 5/10/15/20). E của bộ đọc: 17 / 22 / 22.

| Trung bình ± SD ba seed | VAL | TEST |
|---|---:|---:|
| Full | 71,07 ± 0,15 | 76,19 ± 0,39 |
| Macro | 65,28 ± 0,21 | 72,51 ± 0,50 |
| IND | 74,25 ± 0,16 | 81,03 ± 0,44 |
| GROUP | 62,63 ± 1,26 | 69,54 ± 0,62 |
| DUAL | 62,15 ± 1,10 | 67,75 ± 0,59 |
| REL | 62,10 ± 0,38 | 71,72 ± 0,95 |
| ID-R@1 | 86,03 ± 0,42 | 86,03 ± 0,54 |

| Mới − cũ (QA6), ghép cặp, ba seed | VAL | TEST |
|---|---|---|
| Full | +0,04 [−0,25; 0,27] | −0,09 [−0,38; 0,16] |
| Macro | +0,33 [−0,33; 0,70] | +0,16 [−0,21; 0,56] |
| IND | −0,11 [−0,34; 0,19] | **−0,41 [−0,67; −0,22]** |
| GROUP | 0,00 [−1,19; 0,71] | −0,04 [−0,63; 0,76] |
| DUAL | **+1,67 [0,16; 3,04]** | **+1,17 [0,13; 2,18]** |
| REL | −0,23 [−1,57; 0,76] | −0,08 [−0,88; 0,71] |
| Hai Subject | +0,68 [−0,23; 1,28] | +0,53 [−0,05; 1,05] |

- DUAL tăng ở cả ba seed trên cả hai split (VAL +1,49; +1,67; +1,85. TEST +0,97; +1,08; +1,45).
- IND trên TEST giảm, gần như toàn bộ từ seed 21: −1,21 [−1,81; −0,75]; seed 0 và 7 là −0,02 và −0,01. Bộ đọc không đổi biểu diễn của query một Subject (v = s), nên thay đổi ở IND đến từ phần khác của lượt train mới (fold, grounding, coarse, epoch được chọn, reranker chung). Chưa tách được nguyên nhân; A1 cho phép so khi giữ nguyên upstream.
- Cặp chỉ đổi vai, VAL, seed 0 / 7 / 21: M gộp 66,2 / 66,2 / 67,0, cận dưới CI từng seed đều > 50 (58,5; 59,6; 62,5); T gộp 49,3 / 56,9 / 54,2. T không đạt quy tắc "cả ba seed cùng dấu".
- Can thiệp trên cùng checkpoint, main − tráo membership, TEST: DUAL **+1,44 [0,73; 2,59]**, REL +0,45 [−0,07; 0,89], Full **+0,27 [0,17; 0,38]**. VAL: DUAL +1,86 [−0,01; 3,32], Full +0,15 [0,01; 0,32].
- Lượt TEST này là lần chấm TEST thêm sau QA6, đã khai báo. Số TEST của main đã được thấy trước khi chạy ablation; danh sách và điều kiện ablation khoá trước đó (18:40 UTC).

**Code ablation sẵn sàng** (23:24 UTC, 14-12-2026): test Mac và server đều 819 qua, 2 bỏ qua. J dùng lại vector caption đã lưu cho câu không đổi nên tự kiểm được trả về mức trùng tuyệt đối. Extension digest `9cdc75711492…`, main digest không đổi.

**Chạy thử ablation trên dữ liệu thật, không can thiệp (00:05 UTC, 15-12-2026; main seed 0 và 7, VAL, thư mục tạm đã xoá).** Chạy đúng code đã triển khai, không vá tạm. Chấm lại khớp tuyệt đối điểm đã lưu (302 cặp, sai lệch 0); J no-op sai lệch 0, membership giống hệt 100%. J đổi nhãn Subject, giữ top-1: 92,9% / 90,0% (seed 0 / 7). W, tỉ lệ đúng người (252 cặp; ngẫu nhiên 50%):

| W | DUAL seed 0 / 7 | REL seed 0 / 7 |
|---|---|---|
| Ngữ cảnh | 42,5 / 42,5 | 41,6 / 38,4 |
| Crop | 66,9 / 68,5 | 38,4 / 56,8 |
| Cả hai | 66,9 / 69,3 | 44,0 / 60,0 |

W-ngữ cảnh dưới 50% ở cả hai seed; vế "giữ đúng người" của luận điểm 3 nhiều khả năng không đạt. Không đổi định nghĩa hay điều kiện.

**Bắt đầu hàng đợi ablation (00:10 UTC, 15-12-2026, GPU7).** `tools/sigir.py --execute` từ `/workspace/ww-ablation`, extension `9cdc75711492…`, 108 bước tới khoá ma trận; log `/workspace/official/ablation-logs`.

**Ablation tạm, seed 0, VAL (03:05 UTC, 15-12-2026; 14/14 nhánh reranker xong, nhánh grounding đang fit).** Main − nhánh, CI95 bootstrap theo album (8000, seed 94); một seed nên chưa áp quy tắc ba seed.

| Nhánh | Full | IND | DUAL | REL | Hai Subject |
|---|---|---|---|---|---|
| B2 unbound-pooling | **+0,64 [0,03; 1,48]** | **+0,71** | +1,01 | −0,41 | +0,27 [−0,74; 1,99] |
| B1 independent-pooling | **+0,88 [0,21; 1,89]** | **+1,00** | **+2,89** | −0,65 | +1,05 [−0,38; 2,21] |
| B3 shared-independent | **+1,05** | **+0,98** | **+4,87** | +0,06 | **+2,36** |
| A1 shared-condition | +0,01 | −0,04 | +0,98 [−0,57; 2,27] | −0,14 | +0,39 |
| A3 unanchored-roles | −0,02 | −0,06 | −1,04 | +0,91 | −0,02 |
| C1 without-apsi | +0,91 [−0,03; 1,72] | **+1,25** | +1,52 | +0,27 | +0,87 |
| C2 without-position-logits | +0,14 [−0,23; 0,36] | −0,02 | +0,68 | +0,91 | +0,80 |
| D1 without-bilinear-reader | **+4,02** | **+3,63** | **+7,18** | **+5,67** | **+6,39** |
| D3 image-level-fusion | **+8,54** | **+8,36** | **+13,49** | **+10,71** | **+12,04** |
| A4 without-cross-fitting | −0,04 | −0,12 | −0,07 | **+0,48** | +0,21 |
| B4 without-max-pooling | **+2,71** | **+2,57** | +4,08 | +4,26 | +4,18 |
| B5 subject-balanced | −0,09 | −0,08 | −0,20 | +0,25 | +0,04 |
| C4 global-crop-share | +0,13 | +0,27 | −0,05 | +0,25 | +0,11 |
| D2 without-image-features | **+3,87** | **+3,94** | +4,65 | **+4,05** | **+4,34** |

Tương tác luận điểm 2, I = Main − A1 − B1 + B3: DUAL −1,00 [−4,58; 0,73], REL −0,85 [−2,56; 0,00], hai Subject −0,92 [−2,99; 0,08]; ngược dấu kỳ vọng. Luận điểm 3, kiểm yếu với C1: ID-filtered Full +0,57 [0,08; 1,16], ID-R@1 +0,39 [−1,20; 1,57], đều có cận trên ≥ 0.

**Seed 0 xong toàn bộ (03:28 UTC, 15-12-2026), gồm grounding-only; seed 7 bắt đầu 03:28.** Báo cáo tạm `paper-val-seed-0.md` trên server khớp bảng trên. Grounding VAL seed 0, main / nhánh (identity F1 đầy đủ; exact):

| Nhánh | F1 | Exact |
|---|---|---|
| Main | 88,78 | 85,74 |
| without-learned-matching | 85,89 | 83,16 |
| without-count-prior | 87,54 | 77,24 |
| without-person-context | 87,64 | 84,53 |
| without-text-geometry | 87,72 | 84,37 |
| without-within-set-contrast | 87,50 | 84,64 |
