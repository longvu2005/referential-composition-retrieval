# Báo cáo nghiên cứu: Identity-Bound Condition Reasoning cho Referential Composition Retrieval (RCR)

*Báo cáo cuối chiến dịch (2026-12-09/10). Nguồn số liệu: [RESEARCH_LOG.md](RESEARCH_LOG.md), [ledger.jsonl](ledger.jsonl), [final/](final/).
Chưa dùng official TEST ở bất kỳ bước nào. Mọi số liệu VAL đọc sau khi kiến trúc đã khoá, trừ các lần đọc khoá đã ghi trước.*

---

## 1. Bài toán và câu hỏi khoa học

**RCR.** Mỗi query gồm một ảnh tham chiếu, một câu chọn người (*selection*: "Identify Subject 1 as … and Subject 2 as …") và một câu điều kiện ("Then retrieve target images where Subject 1 is … and Subject 2 …").
Ảnh đích đúng (Full Positive) phải chứa **đúng những người** được chọn trong ảnh tham chiếu, và **chính những người đó** phải thoả điều kiện.
Bốn loại query: INDIVIDUAL (một người), GROUP (một Subject nhiều người), DUAL (hai Subject, mỗi người một điều kiện), RELATIONAL (quan hệ có hướng giữa hai Subject).

**Ba yêu cầu nội tại của bài toán:**
1. tìm tập người được tham chiếu trong ảnh tham chiếu (grounding);
2. nối danh tính của họ sang ảnh đích;
3. đánh giá điều kiện **trên chính những người đó** (identity binding), không trên ai khác trong ảnh.

**Câu hỏi.** Một bộ chấm điểm thống nhất cho cả bốn loại query có thể bảo đảm (3) bằng cấu trúc không, và điều đó có cải thiện truy hồi đầu-cuối không?

## 2. Kiến trúc cuối (G-core)

Mọi đặc trưng thị giác và văn bản đến từ **một backbone đóng băng** (SigLIP 2 base-patch16-256). Không thêm backbone, không phân nhánh theo loại query, không giới hạn số người, không regex.

**Tầng 1 (giữ nguyên từ công trình trước, D+A4):** Top-500 ứng viên, điểm `S_D`, và 5 điểm thành phần mức ảnh `d`.

**Grounding thống nhất, học được (một công thức cho mọi Subject, một hay nhiều người, một hay hai Subject).**
`d_k` là mô tả của Subject k, lấy theo khuôn dữ liệu của câu select. `h_ki` là trạng thái token đóng băng của nó (chuẩn hoá về độ dài 1). `g_j` là hình học của người j trong tập người của ảnh tham chiếu.

```
s_kj = a·cos(d_k, f_j^body) + c·cos(d_k, f_j^head)                     cosine đóng băng
     + 4·cos(L d_k, V [f_j^body; f_j^head])                            so khớp chuẩn hoá hạng 48
     + (G Σ_i α_ki h_ki) · g_j,   α_k = softmax_i(W h_ki)              đọc vị trí mức token, tương đối với tập
     + γ σ(wᵀ[d_k;1]) · log Σ_{j'≠j} π(j' | j) exp(c(d_k, j'))         người ngữ cảnh ẩn (π: nhân không gian học được)
p(n | d_k) = softmax(C [d_k; 1])                                       prior số lượng, n ∈ {1, …, 5, 6+}
M* = argmax_{M_1..M_S rời nhau, |M_k| ≥ 1} Σ_k [ log p(|M_k| | d_k) + Σ_{j∈M_k} (s_kj − β) ]    giải mã MAP chính xác
```

Huấn luyện trên nhãn người TRAIN của mọi Subject:
- loss: CE loại trừ trên {nền, các Subject} cho mỗi detection, cộng loss cạnh tranh trong tập (mỗi thành viên thắng mọi người không thuộc Subject), cộng CE của prior số lượng;
- TRAIN: dự đoán ngoài 5 fold album; VAL: fit trên toàn TRAIN.

**View Subject (SGTS):** `v_k` là vector câu điều kiện qua tháp văn bản đóng băng, với ownership token học được theo vị trí so với mention "Subject k". Ownership đối xứng giữa các Subject.

**Bằng chứng cặp.** Với mỗi thành viên r của Subject k(r) và **mọi** người j phát hiện được trong ảnh ứng viên:

```
x_rj = [ id(r, j),  c_body(v_k, j),  c_head(v_k, j) ]                       (chuẩn hoá theo moment TRAIN)
id(r, j) = ½ (cos(P_b f_r^body, P_b f_j^body) + cos(P_h f_r^head, P_h f_j^head))   (chiếu danh tính đóng băng của D)
c_s(v, j) = v · f_j^s + (Aᵀ v) · (B_sᵀ f_j^s),   s ∈ {body, head}           (cosine đóng băng + phần dư hạng 16, B khởi tạo 0)
```

**Một φ chung cho danh tính và điều kiện của cùng một người** (binding theo cấu trúc):

```
e_rj = φ(x_rj)                                   φ: MLP 3 → 16 → 8 (GELU)
p_r  = [ mean_j e_rj ,  max_j e_rj ]             max ≈ ∃j [Same(r, j) ∧ Cond_k(j)]
z    = mean_r p_r                                ≈ ∀ thành viên r
S    = S_D + ρ([z ; d])                          ρ: MLP 21 → 32 → 32 → 1, lớp ra khởi tạo 0
```

**Huấn luyện.**
- Loss listwise trên Top-500 (`softplus(logsumexp(neg) − pos)` cho mỗi Full Positive).
- Adam: bước 3e−3 cho φ, ρ; 3e−5 cho phần dư bộ đọc (A, B).
- 1000 bước, 96 query mỗi bước, cho mỗi seed D.
- Phần học được **chỉ đọc đặc trưng đóng băng** (khoảng 2 nghìn tham số φ/ρ cộng 3×768×16 cho bộ đọc).

## 3. Giao thức

- **Chọn trên TRAIN:** 4.893 query TRAIN, cross-fit 5 fold theo thành phần album (không rò rỉ album). 2 seed D. CI 95% bootstrap ghép cặp theo album.
- **Canonical VAL** (1.799 query): đọc **một lần** cho mỗi ứng viên đã khoá; fit trên toàn TRAIN với 3 seed (0, 7, 21).
- **Bộ đo binding:**
  - `probe_bind`: Full Positive mà điểm giảm khi bằng chứng điều kiện dời sang người khác cùng ảnh;
  - `probe_role`: query hai Subject mà điểm giảm khi đổi view giữa hai Subject;
  - `bound − moved`: chênh Full khi dời điều kiện trên VAL.
- Ngưỡng ghi trước (§6 của nhật ký):
  - đơn giản hoá: ΔFull ≥ −0,5, ΔMacro ≥ −0,7, không case nào < −1,5, probe binding không giảm quá 2;
  - khoá so với C-core VAL: Full ≥ −1, Macro ≥ −1, mỗi case ≥ −2.

## 4. Kết quả chính (canonical VAL)

| | Full mAP | Macro | IND | GROUP | DUAL | REL | ID-R@1 |
|---|---|---|---|---|---|---|---|
| D+A4 (tầng 1, bank này) | 61,18 | 54,03 | 65,08 | 51,19 | 48,51 | 51,35 | 82,05 |
| E010 (trước chiến dịch) | 65,27 | 59,81 | 68,25 | 60,16 | 56,26 | 54,58 | – |
| C-core (khoá trước, có trần, trừ median) | 70,25 | 64,77 | 73,28 | 62,75 | 63,46 | 59,57 | – |
| F-core (grounding v3 có selector + regex) | 69,94 | 64,50 | 72,96 | 62,28 | 63,76 | 59,01 | 85,18 |
| **G-core (cuối, grounding thống nhất học được)** | **70,17** | **64,74** | **73,18** | **63,34** | **64,42** | **58,03** | **85,27** |
| G-core, điều kiện dời sang người khác | 66,18 | 60,27 | 69,37 | 61,22 | 54,32 | 56,17 | 82,84 |

- G-core theo seed fit: 70,31 / 69,99 / 70,22.
- **Binding trên VAL: +4,00 Full [+2,99, +5,11]** (F-core: +4,26); DUAL +10,1 (64,42 so với 54,32).
- So với tầng 1 (S_D bank G-core 61,79 / 55,38): +8,4 Full, +9,4 Macro.

**Grounding: thước đo trung gian so với đầu-cuối.**

| grounding | tập đúng membership (album giữ lại) | DUAL·1 | Full TRAIN | Full VAL |
|---|---|---|---|---|
| v3 (selector + regex + fallback) | 0,838 | **0,916** | 71,29 | 69,94 |
| SubjectGrounding cho mọi Subject (E040) | 0,246 (toàn TRAIN) | 0,050 | −2,15 so với C-core | – |
| **E051-cab (thống nhất, học được)** | **0,842** | 0,849 | 70,97 (−0,33, n.s.) | **70,17** |

Ở mức membership, E051 thua v3 ở DUAL·1, nhưng đầu-cuối thì DUAL không đổi (−0,04 TRAIN; +0,66 VAL). Kênh danh tính và phép ∃ chịu được nhầm lẫn grounding còn lại.

**Ablation của grounding** (membership micro, TRAIN ngoài fold):
- E047 (cosine + song tuyến không chuẩn hoá + prior số lượng): 0,799;
- \+ loss cạnh tranh trong tập (E050-c): 0,809;
- \+ so khớp cosine chuẩn hoá (E051-c): 0,810 (album giữ lại 0,835);
- \+ người ngữ cảnh (E051-cb): 0,818; xáo trộn người ngữ cảnh làm mất 0,9;
- \+ đọc token (E051-cab): **0,831**.
- Đọc vị trí từ vector câu gộp, hình học học từ vector câu, và số lượng theo tập: không có ích.

## 5. Ablation của kiến trúc cuối (G-core; mỗi arm bỏ đúng một thành phần)

| arm | TRAIN ΔFull [CI] | VAL Full | VAL Macro | VAL DUAL | VAL REL | VAL gắn − dời | TRAIN probe_bind / probe_role DUAL |
|---|---|---|---|---|---|---|---|
| **G-core** | (70,98) | **70,19** | **64,75** | **64,47** | 58,00 | **+4,00** [+2,97, +5,13] | 80,2 / 80,7 |
| bỏ SGTS (vector cả câu) | −0,10 [−0,48, +0,24] | 69,93 | 64,24 | **59,79** | **60,52** | +3,69 | **58,9 / 50,4** |
| bỏ phần dư bộ đọc | **−1,34** [−1,98, −0,77] | **67,82** | **61,20** | 58,86 | 54,85 | +3,67 | 73,8 / 79,3 |
| bỏ max (∃ người) | **−0,38** [−0,76, −0,03] | 69,12 | 62,85 | **58,99** | 56,81 | +3,01 | **69,8 / 73,5** |
| bỏ điểm ảnh D trong ρ | **−1,44** [−1,93, −0,84] | 69,28 | 64,20 | 63,40 | 57,26 | +5,61 | 78,2 / 74,6 |
| **phá binding** (điều kiện luôn từ người khác) | **−0,90** [−1,38, −0,46] | **68,23** | **61,56** | **57,13** | 56,55 | −0,24 | 51,0 / 60,6 |
| seed fit khác | +0,20 [−0,20, +0,55] | – | – | – | – | – | 78,6 / 79,3 |

**Đọc.**
- Mỗi thành phần có giá trị đúng ở nơi động cơ của nó chỉ ra:
  - SGTS và ∃ cho binding DUAL;
  - phần dư bộ đọc cho mọi case;
  - điểm ảnh D cho IND/GROUP.
- **Binding là nguyên nhân thật của lợi ích**: phá binding mất −1,95 Full và −7,3 DUAL trên VAL.
- Không thành phần nào bỏ được theo ngưỡng §6. Kiến trúc đã tinh gọn.
- Đơn giản hoá đã chấp nhận trong chiến dịch:
  - bỏ trần người (Δ +0,05);
  - bỏ trừ median (E038);
  - thay grounding regex bằng grounding thống nhất học được (VAL +0,23).

## 6. Kết quả âm và các hướng đã bác bỏ (cùng giao thức)

| hướng | thí nghiệm | kết quả | bài học |
|---|---|---|---|
| Gán token cho Subject bằng học (thay SGTS) | E044/E045, 4 biến thể | −1,2 đến −1,6 Full so với vector cả câu; SGTS cũ tốt nhất | thiếu giám sát gán trên câu điều kiện |
| Grounding bằng SubjectGrounding cho mọi Subject | E040 | Full −2,15, DUAL −10,2 (tráo vai 41%) | cần mô tả riêng từng Subject và tính loại trừ |
| Một Text–Person Alignment dùng chung cho grounding và đọc điều kiện | E053, 7 arm | học từ xếp hạng thì sụp (−6…−10); chuyển giao từ grounding thì −1,0…−1,2, DUAL −4 | "ai" (ngoại hình) và "làm gì" (điều kiện) là hai yếu tố bổ sung |
| Quan sát toàn ảnh neo vào người (PGA) | E048/E049, 6 arm | không tăng Full có ý nghĩa; neo giữ binding (+4,5 probe_bind DUAL) | ngữ cảnh rộng trong SigLIP đóng băng chủ yếu là cảnh chung |
| Vùng bao cặp người cho REL | E031 | không vượt toàn ảnh | |
| Factor quan hệ (hình học, vị từ cặp, Sinkhorn) | E024/E027/E028/E030 | không cải thiện REL | |

## 7. Giới hạn

1. **RELATIONAL:**
   - không thành phần nào cải thiện REL (±0,4 trên TRAIN);
   - trên VAL, view SGTS *hại* REL (+2,5 khi bỏ) dù cần cho DUAL (−4,7 khi bỏ);
   - `probe_role` REL khoảng 50–54: mô hình không đọc vai có hướng;
   - SGTS có lỗi đã biết: view của Subject được nhắc sau bị nén.
2. **Grounding:**
   - grounding thống nhất vẫn thua selector chuyên biệt ở Subject một người trong DUAL (−6,7 membership), dù đầu-cuối không đổi;
   - Subject đông người bị hụt thành viên (recall 0,43–0,65);
   - tầng D của công trình trước vẫn đọc siêu dữ liệu route của selector cũ cho thành phần A4 của chính nó.
3. Tầng D được giữ nguyên từ công trình trước.
4. Chỉ một backbone đóng băng. Đọc vị trí ("thứ hai từ trái") từ trạng thái token đóng băng không học được (E050).

## 8. Tái lập

- Bank cuối: `/dev/shm/rcr-sigir-e054` (GPU1), dựng bằng `code/e054-bank.sh` với membership `final/grounding_E051-cab_membership.pt` (md5 31e8ac8a…). Membership sinh bởi `scripts/experiments/sigir/remote/e050_membership.py E051-cab`. Ảnh tham chiếu PNG từ `e040/refs`.
- Bank đối chứng grounding v3: `/dev/shm/rcr-sigir-v3all` (`code/v3all-bank.sh`), đã kiểm trùng v3.
- View SGTS: `e041old/views.pt` (md5 5727ea22…). Lab: `scripts/experiments/sigir/remote/e042_lab.py` (md5 d37b28fd… ở bản chạy E053; F-core thêm hai tuỳ chọn ablation).
- Spec: `e017/r29.json`, `r29v.json` (G-core TRAIN và VAL); `r32a.json`, `r32b-*.json`, `r32c.json` (ablation cuối có VAL); `r28*.json` (cùng bộ trên F-core). Kết quả: `final/`, `e054/`.

## 9. Gợi ý viết bài (Method / Experiments / Limitations)
- **Method:**
  1. grounding thống nhất như MAP của một mô hình xác suất duy nhất trên các tập thành viên loại trừ;
  2. φ chung trên (danh tính, điều kiện) của *cùng một người*, với ∃ theo người và ∀ theo thành viên: identity-bound reasoning theo cấu trúc;
  3. đọc điều kiện = cosine đóng băng + phần dư khởi tạo 0.
- **Experiments:** bảng §4 (VAL), §5 (ablation, có VAL), grounding thước đo trung gian so với đầu-cuối, bộ đo binding (dời điều kiện, đổi vai).
- **Phân tích:**
  - E053: chia sẻ bộ đọc giữa "ai" và "làm gì" thất bại, và vì sao;
  - E048/E049: ngữ cảnh rộng neo người giữ binding nhưng không tăng truy hồi;
  - E044/E045: gán token cần giám sát trên chính câu điều kiện.
- **Limitations:** §7.
