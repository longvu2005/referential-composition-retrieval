# Adaptive Person–Scene Interaction (APSI): thiết kế và kế hoạch kiểm chứng

*Bản thiết kế 2026-12-10, chờ người dùng duyệt trước khi đăng ký và chạy. Hướng đi do người dùng chốt; G-core là phương án dự phòng. Chưa dùng official TEST.*

## 1. Câu hỏi khoa học

Khi mỗi người được phép **chọn lọc** ngữ cảnh toàn ảnh, có điều kiện theo đặc trưng của chính người đó, văn bản và vị trí tương đối, thì:

- bằng chứng quan hệ (RELATIONAL) có tốt hơn không;
- bằng chứng đó có **gắn với đúng người** không (binding);
- việc truy hồi có giữ được mức hiện tại không;
- chi phí tính toán thêm có nhỏ không?

Cùng một dạng toán tử có dùng được cho cả Grounding (Query) và Context Reasoning (Target) không?

## 2. Bài học từ các thí nghiệm trước (ràng buộc thiết kế)

| Bằng chứng | Ràng buộc thiết kế |
|---|---|
| E056, E060: dưới loss xếp hạng thưa, chỉ tham số khởi tạo tại điểm hiện tại (zero-init) mới học được | Toán tử phải **bắt đầu đúng bằng G-core** và chỉ rời G-core khi có lợi |
| E058-I: cos văn bản–patch có sd 0,045; số hạng nội dung phải nhân với nhiệt độ SigLIP T = 112,9 | Mọi số hạng nội dung trong logit attention nhân T |
| E057-D2: cảnh toàn ảnh không biết ai đóng vai nào, làm DUAL giảm ở đầu danh sách | Cảnh chỉ đi vào **qua phép gộp theo từng người**, không có đặc trưng ở mức cả ảnh |
| E061: có đặc trưng người thì binding tăng (gắn với người, đã lặp lại); không có đặc trưng người thì REL tăng | Để softmax **tự cân** giữa crop và ngữ cảnh; đặc trưng người là một số hạng của logit, không phải nhánh riêng |
| E066: ở DUAL/REL, AP mất chủ yếu do ảnh đúng người nhưng sai điều kiện (11,6 / 14,0 điểm); recall không phải nút thắt | Thước đo cơ chế chính: `same_id_ap` theo case, cùng REL và probe binding |
| `PCR` mất khoảng 2 giờ mỗi arm: gather bản đồ 4,7 GB phụ thuộc query từ host, checkpoint tính lại | Cache **không phụ thuộc query**, nhỏ, nằm luôn trên GPU; vector hóa theo ảnh |

## 3. Toán tử APSI

**Ký hiệu.**
- Ảnh I có người j: box b_j, vector crop f_j (SigLIP 2, chuẩn hóa).
- Patch p = 1..256 có vector đơn vị u_p: đầu ra chính xác của MAP head trên từng patch, cùng không gian với văn bản và crop. Vị trí patch là x_p.
- View văn bản v: view theo Subject hoặc cả câu.

**Cache patch hạng thấp, không phụ thuộc query.**
- u_p ≈ P z_p, trong đó P ∈ R^{768×R} trực chuẩn, chỉ fit trên TRAIN.
- Mỗi ảnh lưu 256 × R số fp16. Với R = 64, toàn bộ 22.643 ảnh chiếm khoảng 0,74 GB. Dùng chung cho ảnh gallery và ảnh tham chiếu.
- Mọi tích vô hướng với patch đều làm trong R chiều: v·u_p ≈ (Pᵀv)·z_p.
- Không cần bản đồ 4,7 GB theo query nữa (bản đồ chỉ còn giữ làm đối chứng "chính xác").

**Tập token của người j:** T_j = {self} ∪ {256 patch}. Bản mở rộng quan hệ E072 thêm {người j′ ≠ j}.

**Giá trị của token.** Dùng đúng bộ đọc của G-core: ρ(v, e) = cos(v, e) + (Aᵀv)·(Bᵀe).
- Với self: val = ρ(v, f_j), chính là kênh thân người của G-core.
- Với patch: val_p = (Pᵀv)·z_p + (Aᵀv)·((BᵀP) z_p). Mọi phép tính ở R chiều.

**Logit, do mô hình tự học chọn ngữ cảnh.** Không có luật, không có nhánh theo case.
```
ℓ_self(j)  = b0 + w0·v                                   (mức dựa vào crop, theo văn bản)
ℓ_p(j)     = β(Δ_jp, v) + T·[ γ (Pᵀv)·z_p                (patch khớp văn bản)
                              + η (Pᵀf_j)·z_p             (patch giống/khác người j)
                              + q_jᵀ z_p ]                (người × văn bản → truy vấn ngữ cảnh)
q_j        = Wᵀ normalize(f_j ⊙ v),   W ∈ R^{768×R}, khởi tạo 0
β(Δ, v)    = E[bucket(Δ_jp)] · (D v)  độ lệch vị trí tương đối, E ∈ R^{65×8}, D ∈ R^{8×768}, khởi tạo 0
Δ_jp       = (x_p − tâm(b_j)) / kích thước(b_j)   → 64 ô log-cực + 1 ô "trong box"
a_j        = softmax over T_j ;   c_j(v) = Σ_t a_jt · val_t
```
- c_j(v) **thay** kênh c_body trong φ. Kênh đầu (head) và kênh danh tính giữ nguyên.
- Không có cổng α riêng: mức trộn giữa crop và ngữ cảnh chính là khối lượng softmax của token self.
- **Khởi tạo bằng G-core.** b0 = ln(0,9·256/0,1) ≈ 7,74, nên self chiếm khoảng 0,9 khối lượng, ứng với mức α ≈ 0,1 mà `PCR` đã học. W, E, D, w0 khởi tạo 0; γ0 = 0,5; η0 = 0. Khi khối lượng self → 1, mô hình trở đúng về G-core.
- **Phạm vi ngữ cảnh không bị giới hạn cứng.** Attention mềm trên toàn bộ 256 patch, vì ở R chiều chi phí đã đủ nhỏ. Chọn patch thưa theo kiểu thích nghi (top-k theo logit) chỉ là arm đánh giá hiệu quả (mục 6), không phải mặc định.

**Vì sao toán tử này gắn bằng chứng vào đúng người.**
- Attention được đánh chỉ số theo người j: truy vấn lấy từ f_j, vị trí lấy từ b_j.
- Bằng chứng ngữ cảnh được gộp **riêng cho từng người**, rồi φ kết hợp nó với danh tính của **chính người đó**: ∃j [Same(j) ∧ Cond(j, cảnh quanh j)].
- Cảnh không bao giờ vào điểm ở mức cả ảnh, nên không có hiện tượng "không biết ai đóng vai nào" như E057.
- Crop là một trường hợp đặc biệt của tương tác người–toàn ảnh (attention dồn hết vào self). Nhờ vậy thông tin thị giác của crop được bảo toàn, chứ không bị thay thế.

**Tham số thêm.**
- W khoảng 49k; E và D khoảng 6,7k; b0, w0, γ, η khoảng 0,8k. Tổng **khoảng 57k**.
- Để so sánh, bộ đọc hạng 16 của G-core có khoảng 49k tham số trên mỗi kênh. Backbone SigLIP 2 giữ nguyên và đóng băng.

## 4. Phía Query (grounding): cùng dạng, trọng số và nguồn giám sát riêng

- E051-cab chấm bằng chứng s_kj cho người tham chiếu j dưới văn bản Subject t_k. Nó gồm so khớp cosine, (a) đọc vị trí từ token văn bản, và (b) **người ngữ cảnh ẩn**: logsumexp_{j′≠j} π(j′|j)·c(t_k, j′), trong đó π là kernel hình học.
- **APSI-Q thay (b)** bằng đúng toán tử ở mục 3, chạy trên ảnh tham chiếu. Tập token là {self, 256 patch, những người khác}, nên "người ngữ cảnh" trở thành một loại token. Bỏ hẳn kernel π.
- Thành phần (a) và (c) giữ nguyên. Việc APSI có thay được cả (a) hay không là một câu hỏi phụ, chỉ làm sau.
- Giám sát: nhãn membership TRAIN (dày) như E051, trọng số riêng.
- Câu hỏi phụ có đối chứng: dùng chung tham số attention (β, W) giữa hai phía có giúp phía Target không? Lý do đặt câu hỏi này: giám sát dày ở phía Query có thể dạy chọn ngữ cảnh tốt hơn loss xếp hạng thưa.
- Không ép thống nhất. Nếu APSI-Q không đạt, giữ E051-cab hoặc `V-core` ở phía Query.

## 5. Giả thuyết và cách bác bỏ (đăng ký trước khi chạy)

Mọi so sánh là chênh lệch cặp trên TRAIN cross-fit 5 fold, 2 seed D, CI bootstrap theo album, `fast_score`, mốc `Z-core-fs`.

| | Giả thuyết | Bị bác nếu |
|---|---|---|
| H1 | APSI-T cải thiện REL | trung bình 3 seed ΔREL < +1,0 hoặc CI chứa 0 |
| H1′ | …mà giữ được truy hồi | ΔFull < −0,3, ΔDUAL < −0,5, case nào < −1,5 hoặc probe nào < −2 |
| H2 | Bằng chứng gắn với **đúng người** | APSI-T không hơn *person-shuffle* ở probe_bind DUAL/REL (CI chứa 0) |
| H3 | Lợi ích đến từ **nội dung cảnh của chính ảnh đó**, không từ dung lượng thêm | APSI-T không hơn *scene-shuffle* ở REL (CI chứa 0) |
| H4 | Bảo toàn crop là cần thiết | *no-self* không kém APSI-T ở IND/DUAL; khi đó ghi lại rằng crop thừa |
| H5 | Cơ chế đánh đúng nút thắt E066 | `same_id_ap` REL không tăng (chỉ báo cáo; dùng để diễn giải) |
| H6 | Hiệu quả | cache > 1 GB, hoặc thời gian chấm > 2× bộ đọc G-core, hoặc độ trung thực hạng thấp < 90 % lợi ích của bản chính xác |
| H7 | Dùng chung dạng cho Query | membership ngoài mẫu < E051-cab − 0,01, hoặc §6 đầu-cuối không đạt |

**Nhận làm phương pháp chính:** H1 + H1′, và ít nhất một trong H2/H3, và H6. Khi đó đọc VAL **một lần**, cần người dùng duyệt.
**Không đánh đổi chi phí lấy lợi ích nhỏ:** nếu ΔREL < +1 và ΔFull < +0,3, không nhận, bất kể chi phí.

## 6. Thí nghiệm

**E070-F: khả thi và độ trung thực, chưa huấn luyện (khoảng 1 giờ GPU).**
- Trích u_p của toàn bộ ảnh gallery TRAIN/VAL (`e039/lb256`) và ảnh tham chiếu (`refscenes`).
- Fit P trên patch TRAIN. So hai cơ sở: SVD của patch, và cơ sở "nhạy văn bản" (trọng số theo view TRAIN).
- Với R ∈ {32, 64, 128}, đo tương quan giữa s_p chính xác (bản đồ E058) và s_p hạng thấp, cùng độ khớp argmax patch.
- Ghi trước quy tắc chọn: lấy R nhỏ nhất có tương quan ≥ 0,95 trên TRAIN.
- Đo thời gian và bộ nhớ: APSI so với bộ đọc G-core so với `PCR`.

**E071: APSI-T phía Target, seed 0 trước.**

| Arm | Khác biệt | Kiểm tra |
|---|---|---|
| `Z-core-fs` | G-core (chỉ self) | mốc |
| `APSI-T` | toán tử đầy đủ | H1 |
| `APSI-T-noperson` | W = 0, η = 0 | vai trò của đặc trưng người |
| `APSI-T-pshuf` | f_j trong logit lấy từ người khác (xoay trong ảnh) | H2 |
| `APSI-T-sshuf` | z_p lấy từ ảnh ứng viên khác của cùng query | H3 |
| `APSI-T-nopos` | β = 0 | vai trò vị trí tương đối |
| `APSI-T-noself` | bỏ token self (chỉ còn cảnh) | H4 |
| `APSI-T-exact` | số hạng văn bản lấy từ bản đồ chính xác | H6 (độ trung thực) |
| `APSI-T-top32` | chỉ giữ 32 patch có logit cao nhất mỗi người (thích nghi, không cố định vùng) | hiệu quả |

- Nếu seed 0 cho ΔREL > 0 và APSI-T > `sshuf` (ước lượng điểm), chạy seed 7 và 21 cho `APSI-T`, `pshuf` và `sshuf`.
- Nếu không, được **một** chỉnh sửa có giới hạn, ghi trước khi chạy (ví dụ R hoặc khởi tạo b0). Sau đó vẫn không đạt thì đóng hướng như một kết quả âm.

**E072: token người khác (quan hệ). Chỉ làm nếu r44 cho `PAR` > `PAR-shuf`.**
- Thêm token j′ ≠ j với logit β(Δ_jj′) + T·q_jᵀ(Pᵀf_j′) + λ·max_{r′∈k′} id(r′, j′), λ khởi tạo 0.
- Đây là bản học được của `PAR`: không còn Gaussian thủ công, việc chọn người đóng vai kia do danh tính của Subject còn lại quyết định.
- Đối chứng: xáo danh tính (λ dùng id của người ngẫu nhiên).

**E073: APSI-Q phía grounding.**
- Thay (b) trong E051-cab. Đo membership ngoài mẫu trên TRAIN fold. Nếu đạt, dựng bank và chạy §6 đầu-cuối.
- Thêm arm dùng chung tham số attention với APSI-T (câu hỏi chuyển giao).

**E074: báo cáo cuối.**
- Mô hình đã khóa, cả hai phía, so với G-core: Full, Macro, các case, `same_id_ap`, probe.
- Chi phí: số tham số, thời gian huấn luyện mỗi arm, độ trễ chấm mỗi query (500 ứng viên), bộ nhớ GPU đỉnh, kích thước cache.
- Phân tích attention: khối lượng trên self, trong box, trên người khác, trên nền, theo case. Hình định tính.
- Sau đó đọc VAL một lần (cần duyệt). TEST chỉ dùng khi đã khóa và có duyệt riêng.

## 7. Thứ tự, tài nguyên và ước lượng

1. Chạy hết r44a (GPU1) và r44b (GPU3). Kết quả dùng làm bằng chứng nền cho H1 (REL của `NP` qua 3 seed) và quyết định có làm E072 hay không.
2. Song song lúc đó: tôi cài toán tử APSI vào `e042_lab.py` (tùy chọn `apsi`), viết `e070_extract.py`, chạy kiểm thử nhỏ trên CPU.
3. E070-F khoảng 1 giờ, rồi E071 với 9 arm. Dự kiến mỗi arm 15–25 phút (so với khoảng 2 giờ của `PCR`), chia trên hai GPU, khoảng 2–3 giờ. Seed 7/21 thêm khoảng 1 giờ.
4. E073 khoảng 2–3 giờ, có thể chạy song song với seed 7/21 trên GPU kia.

**Tạm dừng:** E067 và mọi biến thể không phục vụ câu hỏi người–toàn ảnh.

## 8. Rủi ro và giới hạn

- Chưa cơ chế patch nào trước đây tăng Full. Kỳ vọng thực tế là REL và binding cải thiện có đối chứng, Full giữ nguyên.
- Lưới patch 16×16 ở độ phân giải 256 px nên người nhỏ chỉ phủ vài patch. Đây là giới hạn của backbone, không đổi backbone.
- Cơ sở hạng thấp có thể làm mất tín hiệu tinh. E070-F và arm `exact` đo trực tiếp điều này.
- Ở DUAL, điều kiện phần lớn nằm trong box (E066), nên APSI có thể không giúp DUAL. Đó là một kết quả có ý nghĩa, không phải thất bại của thiết kế.
- GPU3 là RTX 3060. Mọi so sánh cặp chỉ dùng mốc chạy trên cùng máy (đã kiểm: Z-core khớp ±0,01 giữa hai máy).
