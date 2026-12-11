# Context Reasoner tổng quát trên SigLIP 2 đóng băng

Báo cáo chiến dịch `runs/rcr-context-general-20261207/`, ngày 2026-12-07. Mã nằm ở
`scripts/experiments/context_general/`. Giao thức đăng ký trước:
[protocol.md](../runs/rcr-context-general-20261207/protocol.md).

## Kết luận chính

1. **Kiến trúc tổng thể tốt nhất** giữ recipe S3H cho truy vấn hai Subject và thêm bộ suy luận gắn
   người mới cho truy vấn một Subject. So với D+A4, Full mAP tăng 3,99 điểm trên DEV
   (CI 95% [1,11; 6,37]), 2,43 trên CONFIRM [0,55; 4,19] và 5,98 trên VAL 325 [5,04; 8,27], cùng
   chiều ở cả hai seed baseline. Đây là số thăm dò: DEV đã dùng để chọn, CONFIRM và VAL đã mở từ
   trước, chưa có cohort xác nhận độc lập.
2. **Phần lớn lợi ích mới đến từ truy vấn một Subject, nơi D+A4 chưa hề có context.** So câu với
   crop của người được ghép nâng Full AP của các truy vấn INDIVIDUAL và GROUP thêm 4,72 điểm
   [2,91; 5,85] khi gộp 449 truy vấn của DEV, CONFIRM và VAL.
3. **Bằng chứng mức người là thứ tạo ra lợi ích; phần "đúng người được chọn" mới chứng minh được
   trên TRAIN.** So với chỉ so câu với toàn ảnh, bản cuối hơn 2,63 điểm [0,92; 3,66] trên các
   cohort held-out. So với đọc trên người khớp nhất bất kỳ, bản cuối hơn 2,33 điểm [0,86; 3,84]
   trên TRAIN, dương trên cả ba cohort held-out nhưng gộp lại là +0,92 [−0,59; 1,99].
4. **Readout khóa của A4 làm bão hòa H mới.** Với σ của A4, gần như mọi ứng viên nhận ±1. Hiệu
   chỉnh lại hai hệ số (trọng số và thang) bằng Full AP trực tiếp trên TRAIN nâng phần một Subject
   từ +0,10 lên +1,20 điểm Full mAP trên DEV. Cùng phép hiệu chỉnh áp cho chính A4 gần như không
   đổi gì, nên lợi ích không đến từ việc chỉnh lại số.
5. **SigLIP 2 có binding ở mức câu, không có ở mức token.** Subject-Guided Token Selection (SGTS)
   học 9 trọng số chọn token và để text tower đóng băng mã hóa lại câu cho từng Subject; binding
   DUAL trên album giữ riêng đạt 90%, ngang quy tắc viết tay (92%).
6. **Bộ suy luận hai Subject tổng quát thay được A4 ở DUAL, chưa thay được ở RELATIONAL.** Trên toàn
   bộ truy vấn nó ngang A4 (DEV −0,16, CONFIRM +1,47, VAL −0,58 điểm Full mAP). DUAL tăng trên cả ba
   cohort, RELATIONAL giảm 4,7 và 4,9 điểm trên DEV và VAL.
7. **Ba hướng còn lại cho kết quả âm với dữ liệu hiện có.** Visual prompt màu không tạo binding.
   Late interaction mức token và joint attention 0,8–1,5 triệu tham số học thuộc 610 nhóm fit.

## 1. Thiết lập

- **Ràng buộc.** Chỉ dùng `google/siglip2-base-patch16-256` đóng băng. Không backbone thêm, không
  LLM/VLM sinh văn bản, không regex mệnh đề, không luật theo predicate. Câu chỉ được ẩn danh: mọi
  `Subject k` đổi thành cùng cụm `a person`, vị trí lần nhắc giữ làm mask binding.
- **Baseline.** D+A4 tích hợp đã khóa, cùng checkpoint, Top-500, assignment, `S_base`, confidence
  và readout `S = S_base + 0,48 g + 1,44 g tanh((H_bound − median_q H_unbound)/σ)`.
- **Dữ liệu.** TRAIN-large (772 truy vấn RELATIONAL/DUAL của TRAIN canonical, 18.285 ứng viên đã
  duyệt, slot căn theo head ID) để fit phần hai Subject. 1.038 nhóm INDIVIDUAL và 399 nhóm GROUP
  của TRAIN canonical (28.704 ứng viên) để fit phần một Subject. DEV 128 để chọn. CONFIRM 188 và
  VAL 325 đã mở chỉ để chẩn đoán. 0 lượt chấm TEST.
- **Cache mới.** Token text 64×768 và mask lần nhắc cho 1.344 câu; lưới 4×4 patch token và vector
  pooled cho 68.383 view 768 px; 15.776 view người và ảnh bổ sung cho truy vấn một Subject; 826
  ảnh pilot tải thêm ở 768 px.
- **Đo.** Hiệu ứng là điểm phần trăm so với D+A4, trung bình seed 0 và 21, CI 95% bootstrap ghép
  theo cụm album. "AP trong nhóm" là AP của ảnh dương giữa các ứng viên đã duyệt của một truy vấn
  TRAIN, trên album giữ riêng (mỗi album thứ năm).

Mốc tham chiếu: bỏ hẳn context (H = 0) so với D+A4 cho Full mAP −1,52 trên DEV, −0,81 trên
CONFIRM, −0,42 trên VAL 325 và −2,02 trên TRAIN. Đây là phần A4 đang đóng góp.

## 2. Hướng 4: visual prompting thuần SigLIP 2

Viền đỏ và xanh quanh hai người đã gán trên crop hợp của cặp, câu đổi `Subject k` thành
`the person in the red/blue box` (kiểu CPT); biến thể thứ hai làm mờ ngoài hai người (kiểu FGVP).
Thứ tự đảo là đổi màu trên ảnh. RTX 4060 mã hóa 77.160 ảnh tô trong 919 giây.

| Kiểm tra | TRAIN | DEV | CONFIRM | VAL 325 |
| --- | ---: | ---: | ---: | ---: |
| Pure swap, viền màu, câu đúng thắng câu đảo vai | 19/50 | 4/12 | 3/9 | 5/16 |
| Pure swap, viền màu, tô đúng thắng tô đảo | 26/50 | 5/12 | 3/9 | 9/16 |
| Thay A4, Δ Full mAP | −1,17 | −1,26 | −1,13 | −0,44 |

SigLIP 2 không gắn được dấu màu trong ảnh với chữ chỉ màu trong câu. Kết quả thay A4 xấp xỉ mốc
không có context. [Số liệu](../runs/rcr-context-general-20261207/color-report.json)

## 3. Hướng 2 và 3: tương tác mức token với mô-đun học dung lượng cao

Ba arm đọc hidden state câu, 17 token của mỗi crop người, crop hợp và toàn ảnh: T (attention theo
Subject, 1,06 triệu tham số), L (late interaction kiểu FILIP có sở hữu token, 0,80 triệu) và J
(Transformer hai lớp với tag binding hoán đổi được, 1,53 triệu). Cả ba bất biến chính xác khi đổi
tên Subject cùng đổi thứ tự crop (sai số ≤ 1,2e−7), và hòa tuyệt đối khi xóa đặc trưng ảnh.

| Arm, 400 bước | AP fit của H | Cosine giữ riêng | Cosine + H giữ riêng |
| --- | ---: | ---: | ---: |
| T | 0,981 | 0,791 | 0,746 |
| L | 0,959 | 0,791 | 0,749 |
| J | 0,950 | 0,791 | 0,704 |

Cosine + H giảm đều theo số bước ngay từ bước 50. Với 610 nhóm fit, mô-đun học lại căn chỉnh
text–ảnh chỉ học thuộc. [Log](../runs/rcr-context-general-20261207/arms/)

## 4. Probe: binding nằm ở đâu trong SigLIP 2

| Cách dựng vector text cho từng Subject | Binding DUAL | Binding REL |
| --- | ---: | ---: |
| Head text áp lên hidden state tại lần nhắc | 0,39 (gộp) | — |
| Head text áp lên token bên phải / bên trái lần nhắc | 0,38 / 0,40 (gộp) | — |
| Mã hóa lại câu con, token chọn bằng attention rollout của tower | 0,58 | 0,57 |
| Mã hóa lại câu con, token từ lần nhắc đến lần nhắc kế (quy tắc chẩn đoán) | 0,89 | 0,53 |
| Prompt mệnh đề của parser A4 (đối chiếu) | 0,92 | 0,80 |

Binding là tỉ lệ ảnh dương TRAIN-large mà thứ tự gán thắng thứ tự đảo. Embedding mức câu do tower
đóng băng tạo ra mang binding; trạng thái từng token thì không. Với REL, tách theo Subject không
đủ vì quan hệ cần bằng chứng mức cặp.
[Probe token](../runs/rcr-context-general-20261207/native-probe.json) ·
[Probe sở hữu token](../runs/rcr-context-general-20261207/ownership-probe.json) ·
[Đối chiếu](../runs/rcr-context-general-20261207/diagnostics.json)

## 5. Kiến trúc đề xuất cho truy vấn hai Subject

**Subject-Guided Token Selection.** Với Subject k và token i, đặc trưng vị trí gồm: lần nhắc gần
nhất phía trước là của k hay của Subject kia, tương tự cho phía sau, không có lần nhắc phía
trước/sau, hai độ suy giảm theo khoảng cách và hệ số chặn. Độ nhìn thấy
`v_k(i) = sigmoid(w · f(i, k))` dùng chung một vector `w` 9 chiều cho hai Subject. Text tower đóng
băng mã hóa câu một lần cho mỗi Subject với `log v_k(i)` cộng vào logit attention của mọi lớp. Kết
quả là hai view câu trong đúng không gian chung của SigLIP 2, cùng với câu đầy đủ. Đổi hai mask
lần nhắc thì hai view đổi chỗ chính xác.

Trọng số học được: token sau lần nhắc của mình +1,88, token sau lần nhắc của Subject kia −5,92,
token trước lần nhắc của mình −2,98, phần mở đầu câu +2,37.

**Bằng chứng gán theo Subject.** Cosine giữa view của Subject k và ba crop pooled của người đã gán
(sát, rộng, nửa trên), trừ cosine với toàn ảnh; cosine giữa câu đầy đủ và ba crop của cặp. Tám hệ
số trộn và một thang học trên TRAIN-large. Hệ số học được tự ra cấu trúc "cục bộ trừ toàn cảnh":
crop rộng +0,97, nửa trên +0,67, sát +0,20, toàn cảnh −1,63.

**Hình học có hướng.** `d(order) = tanh(A · δ(order)) · P (view_1 − view_2)`, với δ là năm đặc
trưng hộp phản đối xứng (lệch ngang, lệch dọc, tỉ lệ cao, tỉ lệ diện tích, lệch đáy). Thành phần
này đổi dấu khi đổi hai người và chỉ học từ loss binding trên ảnh dương; loss xếp hạng không đi vào
`A` và `P`. Hàm tanh làm mọi ứng viên cùng thỏa một quan hệ nhận cùng bằng chứng.

**Readout.** H của hai thứ tự crop đi qua readout đã khóa. `H_unbound` là trung bình hai thứ tự của
cùng một hàm.

| Trên album TRAIN-large giữ riêng | DUAL | REL |
| --- | ---: | ---: |
| Cosine toàn ảnh | 0,764 | 0,808 |
| + view không binding (cả câu cho cả hai) | 0,783 | 0,795 |
| + view SGTS học được, trộn mặc định | 0,859 | 0,795 |
| + đầu nhẹ, không hình học (view quy tắc) | 0,852 | 0,812 |
| + đầu nhẹ, hình học bão hòa (view quy tắc) | 0,827 | 0,834 |

## 6. Truy vấn một Subject: INDIVIDUAL và GROUP

Pipeline D+A4 không gán người và không có cổng tin cậy cho truy vấn một Subject, nên các truy vấn
này chưa hề có context. Kết quả ghép Hungarian của pipeline vẫn có sẵn cho mọi truy vấn, nên người
được chọn lấy từ đó mà không đổi phần đóng băng. Ảnh ứng viên có trung bình 5–7 người.

**Bằng chứng.** Câu một Subject đã ẩn danh so với ba view 768 px của người được ghép (sát, rộng,
nửa trên) và với toàn ảnh; GROUP lấy trung bình các thành viên. Bốn hệ số trộn và một thang học trên
1.437 nhóm TRAIN canonical bằng loss listwise cộng tương phản binding (thành viên của ảnh dương phải
thắng người khác cùng ảnh). Hệ số học được: view rộng 2,09, nửa trên 0,50, sát 0,26, toàn ảnh 0,65.
Nhánh hình học hộp không đổi kết quả nên bị bỏ; đầu còn 5 tham số.

**Binding đối chứng.** Tối đa bốn người khác lớn nhất trong ảnh là các binding đối chứng.
`H_unbound` là trung bình của binding đúng và các binding đối chứng, cùng vai trò với trung bình hai
thứ tự crop ở truy vấn hai Subject.

**Readout.** `S = S_đóng_băng + λ tanh((H − median_q H_unbound)/τ)`, với `λ = 2,88` và
`τ = 4 × 0,954` (bốn lần độ lệch chuẩn của đối số trên TRAIN). Hai hệ số tìm theo tọa độ trên Full AP
của cohort TRAIN; thêm trọng số view hoặc số hạng tương phản trong ảnh không cải thiện cross-fit
theo album nên bị loại.

**Binding chưa biết.** 3–11% ảnh dương trong Top-500 không có người nào được ghép. Trước khi xử lý,
các truy vấn có ảnh dương như vậy làm mất 161 điểm AP cộng dồn trên CONFIRM, so với 248 điểm thu
được từ các truy vấn còn lại. Với ứng viên không có người được ghép, H lấy bằng chứng trung bình
trên mọi người của ảnh, tức đúng định nghĩa `H_unbound`, đọc từ vector crop thân mà pipeline đóng
băng đã lưu cho mọi người của mọi ảnh, rồi nhân `ρ = 1,25`. Đường thẳng nối cosine của cache với H
fit trên TRAIN (tương quan 0,91).

| Truy vấn một Subject, Δ Full AP so với D+A4 | TRAIN 240 | DEV 64 | CONFIRM 144 | VAL 241 | Gộp held-out 449 | Bản cuối trừ nhánh này, gộp held-out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bản cuối: người được ghép + dự phòng** | +4,23 | +4,88 | +1,82 | +6,41 | +4,72 [2,91; 5,85] | — |
| Không dự phòng | +4,08 | +2,39 | +1,20 | +5,26 | +3,55 [2,07; 5,40] | +1,17 [0,01; 1,89] |
| Dự phòng đọc người khớp nhất | +4,16 | +3,89 | +1,81 | +5,94 | +4,33 [2,69; 5,74] | +0,40 [−0,11; 0,71] |
| Người khớp nhất bất kỳ + dự phòng | +1,90 | +3,48 | +1,49 | +5,26 | +3,80 [2,14; 5,54] | +0,92 [−0,59; 1,99] |
| Người khớp nhất bất kỳ | +1,89 | +1,43 | +1,72 | +5,07 | +3,48 [1,84; 5,94] | +1,24 [−1,00; 2,73] |
| Crop cache thumbnail thay view 768 px | +3,20 | +1,12 | +1,07 | +4,16 | +2,74 [1,50; 4,29] | +1,99 [0,68; 2,60] |
| Chỉ so câu với toàn ảnh | +0,39 | −0,39 | +0,18 | +3,89 | +2,09 [0,73; 3,98] | +2,63 [0,92; 3,66] |

Mỗi nhánh có hai hệ số readout hiệu chỉnh riêng trên TRAIN. Cột TRAIN là in-sample cho hai hệ số
đó; cross-fit theo album của bản cuối cho +3,53 [1,84; 5,16] trên truy vấn một Subject. Trên TRAIN,
bản cuối hơn "người khớp nhất bất kỳ + dự phòng" 2,33 điểm [0,86; 3,84].

Ba điều đọc được từ bảng:

- Bằng chứng mức người là nguồn lợi ích chính. Chỉ so câu với toàn ảnh gần như bằng 0 trên TRAIN,
  DEV và CONFIRM.
- VAL 325 khác ba cohort kia: ở đó riêng so câu với toàn ảnh đã cho +3,89, tức khoảng 60% lợi ích
  của bản cuối trên VAL không cần đến người.
- Đọc đúng người được chọn tốt hơn đọc người khớp nhất trên cả bốn cohort, nhưng khoảng tin cậy trên
  held-out còn chứa 0. Người được ghép thắng trung bình những người khác ở 59–72% ảnh dương
  INDIVIDUAL nhiều người, so với 51–56% ở ảnh âm cùng danh tính.

[Ablation](../runs/rcr-context-general-20261207/single-ablation.json) ·
[Tìm kiếm bản cuối](../runs/rcr-context-general-20261207/single-search-fallback-mean.json)

## 7. Hiệu chỉnh readout cho truy vấn hai Subject

Cùng phép tìm theo tọa độ trên Full AP của TRAIN, hai hệ số `λ` và `c` trong
`λ · cổng · tanh(c (H_bound − median_q H_unbound)/σ)`; số hạng `0,48 g` giữ nguyên.

| H và readout, Δ Full mAP toàn bộ truy vấn | λ; c | TRAIN cross-fit | DEV | CONFIRM | VAL |
| --- | ---: | ---: | ---: | ---: | ---: |
| A4, hiệu chỉnh lại (đối chứng) | 2,82; 0,70 | +0,59 [−0,15; 1,46] | +0,11 | +0,55 | −0,21 |
| SGTS chuẩn hóa theo truy vấn, có cổng g | 4,03; 0,50 | +1,36 [0,62; 2,27] | −2,03 | +0,99 | −0,89 |
| SGTS chuẩn hóa theo truy vấn, không cổng | 5,64; 0,17 | +1,10 [−0,03; 2,23] | −0,43 | +1,05 | −0,57 |
| SGTS thô, có cổng g | 5,64; 0,085 | +1,03 [0,31; 1,85] | −2,16 | +1,16 | −0,84 |
| **SGTS thô, không cổng** (DEV chọn) | 5,64; 0,043 | +1,28 [−0,10; 2,59] | −0,16 | +1,47 | −0,58 |

Hiệu chỉnh lại A4 không tạo lợi ích có ý nghĩa, nên readout khóa đã gần tối ưu cho A4. Biến thể
được DEV chọn có cùng dạng với readout một Subject: H thô, không cổng, và thang cũng bằng bốn lần độ
lệch chuẩn TRAIN. Theo loại truy vấn, biến thể này cho DUAL +4,09 / +12,29 / +0,47 và RELATIONAL
−4,72 / +2,09 / −4,94 trên DEV / CONFIRM / VAL. Đầu nhẹ fit trên TRAIN canonical, nên cột TRAIN lạc
quan với đầu; cross-fit chỉ bảo vệ hai hệ số readout.
[Số liệu](../runs/rcr-context-general-20261207/pair-search.json)

## 8. Kiến trúc thống nhất cho bốn loại truy vấn

Một nguyên lý cho cả INDIVIDUAL, GROUP, DUAL và RELATIONAL: **chấm một cách gán Subject–người so
với các cách gán đối chứng**.

1. **View theo Subject.** Hai Subject: SGTS cho mỗi Subject một view câu từ text tower đóng băng.
   Một Subject: không có gì để tách, view là cả câu.
2. **Bằng chứng của một cách gán.** Cosine giữa view của Subject và các view 768 px của người được
   gán, cùng toàn ảnh. Hai Subject có thêm bằng chứng mức cặp và hình học có hướng.
3. **Cách gán đối chứng.** Hai Subject: đổi hai người. Một Subject: thay bằng người khác trong ảnh.
   `H_unbound` là trung bình trên các cách gán.
4. **Readout.** `S += λ tanh((H − median_q H_unbound)/τ)` với `τ` bằng bốn lần độ lệch chuẩn TRAIN ở
   cả hai nhánh. Ứng viên chưa có cách gán vào với `H_unbound` của chính nó.

Số tham số học: 9 (SGTS), 7.736 (đầu hai Subject), 5 (đầu một Subject), 5 hệ số readout và 2 hệ số
đường thẳng nối crop cache với H. Mọi
encoder, detector, assignment, `S_base` và Top-500 đóng băng.

### Bảng thống nhất

Δ Full mAP so với D+A4, điểm phần trăm, trung bình hai seed baseline, CI 95% bootstrap theo cụm
album.

| Cấu hình | TRAIN 480 | DEV 128 | CONFIRM 188 | VAL 325 |
| --- | ---: | ---: | ---: | ---: |
| Bỏ hẳn context | −2,02 [−2,96; −1,12] | −1,52 [−4,38; −0,27] | −0,81 [−1,73; 0,02] | −0,42 [−1,05; 0,19] |
| SGTS thay A4, readout khóa, thang ×0,5 | +0,35 [−0,10; 0,91] | −1,03 [−4,52; 0,81] | +0,09 [−0,61; 0,80] | −0,03 [−0,67; 1,59] |
| SGTS thay A4, readout thống nhất | +1,51 [0,15; 2,88] | −0,16 [−4,63; 3,27] | +1,47 [0,09; 2,97] | −0,58 [−2,14; 1,36] |
| A4 + bộ suy luận một Subject | +2,12 [1,18; 3,04] | +2,44 [0,17; 4,63] | +1,39 [−0,41; 3,03] | +4,75 [4,07; 6,33] |
| **Tổng quát thống nhất: SGTS + một Subject** | +3,62 [2,02; 5,15] | +2,28 [−3,10; 6,78] | +2,86 [0,66; 5,03] | +4,18 [2,35; 7,32] |
| **Tốt nhất: S3H + một Subject** | +3,55 [2,39; 4,74] | +3,99 [1,11; 6,37] | +2,43 [0,55; 4,19] | +5,98 [5,04; 8,27] |

Cột TRAIN là in-sample cho các hệ số readout. S3H là recipe có parser của chiến dịch trước; nó không
thỏa ràng buộc "không luật theo predicate" và được giữ làm cấu hình hiệu năng cao nhất.

| S3H + một Subject | Full theo seed | RELATIONAL | DUAL | INDIVIDUAL | GROUP | Same-ID AP | ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN 480 | +3,82; +3,28 | +2,99 | +2,75 | +3,55 | +4,91 | +3,06 | +0,73 |
| DEV 128 | +3,95; +4,03 | +3,17 | +3,02 | +7,06 | +2,71 | +3,06 | +1,56 |
| CONFIRM 188 | +2,46; +2,40 | +4,08 | +4,94 | +1,80 | +1,97 | +3,69 | −1,06 |
| VAL 325 | +6,50; +5,46 | +5,30 | +4,19 | +6,64 | +5,45 | +6,36 | +0,92 |

| SGTS + một Subject | Full theo seed | RELATIONAL | DUAL | INDIVIDUAL | GROUP | Same-ID AP | ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN 480 | +3,99; +3,25 | +2,82 | +3,21 | +3,55 | +4,91 | +4,10 | −1,15 |
| DEV 128 | +2,44; +2,12 | −4,72 | +4,09 | +7,06 | +2,71 | +1,96 | −1,95 |
| CONFIRM 188 | +3,11; +2,61 | +2,09 | +12,29 | +1,80 | +1,97 | +4,32 | −0,27 |
| VAL 325 | +4,91; +3,44 | −4,94 | +0,47 | +6,64 | +5,45 | +5,10 | −1,23 |

[Kết quả](../runs/rcr-context-general-20261207/unified-eval-final.json) ·
[Cấu hình](../runs/rcr-context-general-20261207/unified-configs-final.json) ·
[Khóa và fingerprint](../runs/rcr-context-general-20261207/unified-lock.json)

## 9. Kiểm chứng binding và shortcut

- Bất biến đổi tên: bằng cấu trúc cho mọi arm; đo số học ≤ 1,2e−7.
- Visual-null: mọi arm hòa giữa thứ tự gán và thứ tự đảo.
- Cặp câu verified (H-only, câu đúng so với câu viết lại trên cùng ảnh đích), view SGTS học được với
  đầu nhẹ: DEV 36/51 và 36/50, pure swap 7/12 và 6/10; CONFIRM 29/37 và 30/37; VAL 325 53/65 và
  56/69. A4 trên DEV đạt 40/50 và 40/49, pure swap 7/12.
- Một Subject: người được ghép thắng trung bình những người khác ở 59% / 66% / 70% / 72% ảnh dương
  INDIVIDUAL nhiều người của TRAIN / DEV / CONFIRM / VAL, so với 56% / 52% / 51% / 54% ở ảnh âm cùng
  danh tính. Trên nhóm TRAIN canonical giữ riêng, nơi người được căn theo GT, tỉ lệ là 74%.

## 10. Hạn chế

- **Chưa có xác nhận độc lập.** DEV dùng để chọn, CONFIRM và VAL đã mở từ các chiến dịch trước, TEST
  canonical chưa chấm lượt nào. Các hệ số readout, lựa chọn dự phòng và lựa chọn bỏ cổng đều quyết
  định sau khi đã thấy kết quả; xem phần bổ sung trong
  [protocol.md](../runs/rcr-context-general-20261207/protocol.md).
- **Seed khởi tạo.** Hai seed 0 và 21 trong các bảng là hai run baseline D+A4. Đầu hai Subject fit
  lại với seed khởi tạo 21 và 7 cho cấu hình tổng quát DEV +2,19 và +2,26, CONFIRM +2,68 và +2,66,
  VAL +3,98 và +4,12 (seed 0: +2,28, +2,86, +4,18). Đầu một Subject không có khởi tạo ngẫu nhiên.
  Ownership SGTS mới fit một lần với seed 0.
  [Số liệu](../runs/rcr-context-general-20261207/unified-eval-seeds.json)
- **RELATIONAL với bộ suy luận tổng quát** giảm trên DEV và VAL. Mất điểm tập trung ở truy vấn
  "trái/phải kèm người đứng giữa" và ảnh âm đảo vai, nơi A4 và S3H dựa vào luật ngang và cue thưa.
  Hình học học được chưa thưa.
- **ID-R@1.** Cấu hình tốt nhất giảm 1,06 điểm trên CONFIRM, vượt nhẹ ngưỡng 1 điểm. Cấu hình tổng
  quát giảm 1,2–2,0 điểm trên TRAIN, DEV và VAL do readout hai Subject không cổng.
- **Binding người được chọn** chưa tách được khỏi "người khớp nhất bất kỳ" trên held-out.
- **Khoảng tin cậy DEV rộng.** INDIVIDUAL của DEV chỉ có 32 truy vấn; vài truy vấn dao động hơn
  60 điểm AP. Hai kiểu lỗi còn lại là câu mô tả bối cảnh chung khiến ảnh âm cùng sự kiện vượt lên,
  và câu có người thứ hai không đặt tên.
- **Chi phí.** Bản cuối cần view 768 px cho mọi ứng viên có người được ghép (84.159 view trong đợt
  này). Bản chỉ dùng crop cache có sẵn rẻ hơn nhưng mất khoảng 2 điểm trên truy vấn một Subject.
- Mã nằm ở `scripts/experiments/context_general/`, chưa tích hợp vào `src/rcr`.

## Tài liệu liên quan

- CPT, Colorful Prompt Tuning: <https://arxiv.org/abs/2109.11797>
- Fine-Grained Visual Prompting: <https://arxiv.org/abs/2306.04356>
- SigLIP 2: <https://arxiv.org/abs/2502.14786>
- MAttNet: <https://arxiv.org/abs/1801.08186>
- FILIP: <https://arxiv.org/abs/2111.07783>
- ARO, vision-language models as bags-of-words: <https://arxiv.org/abs/2210.01936>
- CLIP behaves like a bag-of-words model cross-modally but not uni-modally:
  <https://arxiv.org/abs/2502.03566>
