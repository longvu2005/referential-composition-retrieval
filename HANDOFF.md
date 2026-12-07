# Bàn giao nghiên cứu RCR

Cập nhật ngày 2026-12-07 theo giờ Việt Nam. Repository làm việc là `/Volumes/T9/referential-composition-retrieval`. Các artifact của phiên nghiên cứu trước nằm dưới `/Volumes/T9/best_repo/outputs/`. Hai đường dẫn thuộc hai repository khác nhau.

[Bản tiếp quản Context Reasoner ngày 07-12-2026](docs/context_reasoner_handoff.vi.md) có prompt bàn giao, các run và lệnh replay DEV.

## Cache huấn luyện D+A4 trên máy chủ mới

Ngày 07-12-2026 đã chuyển 1,7 GiB cache sang `/workspace/rcr-cache` trên `root@122.60.8.94`, cổng SSH `41709`. Bộ cache gồm `detections/`, `crops-siglip2/`, `scene-siglip2-roi/`, `text-siglip2/`, `native-text-siglip2/` và `train-supervision.json`. Crop, scene và text phủ TRAIN và VAL để chạy huấn luyện và chọn checkpoint. Scene giữ đặc trưng toàn ảnh cho 22.684 ảnh gallery và ROI cho 5.013 ảnh tham chiếu. Supervision căn danh tính cho 17.000 ảnh TRAIN.

BPJDet lấy từ `vu181205/main/rcr-cache`. Các cache còn lại dựng bằng source `a53df74890606f91a9bf336446e528641caaa6f6`, export Modal v0.1.0 và SigLIP 2 revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`. Đặc trưng SigLIP 2 được trích xuất với seed 0, Torch `2.6.0+cu124` và L4. Cache và gói chuyển lưu trên volume `vu181205/main/rcr-da4-train-cache-20261207`. [Nguồn, cấu hình và fingerprint](runs/rcr-modal-da4-train-cache-20261207/build-complete.json) · [Lượt dựng trên Modal](https://modal.com/apps/vu181205/main/ap-HvX2hECTZ950qvausO9Vrc)

Đã kiểm tra SHA-256 từng file trên máy đích và mở cache bằng bộ đọc D+A4 của cùng revision. Các kiểm tra đối chiếu thứ tự ảnh và slot BPJDet, độ phủ TRAIN/VAL, 7.739 mục token, 15.017 prompt native và khóa supervision. Biên bản trên máy mới nằm ở `/workspace/rcr-cache/.modal-transfer/verification.json`. [Biên bản kiểm tra](runs/rcr-modal-da4-train-cache-20261207/verification.json)

## Trộn thứ tự crop trong Context Reasoner và chẩn đoán bão hòa readout

Chiến dịch `runs/rcr-context-optim-20261207/` giữ D+A4 tích hợp đã khóa: checkpoint, gallery, Top-500, assignment, `S_base`, confidence, readout tanh và evaluator. Baseline và fingerprint là các run `runs/rcr-context-reasoner-20261206/baseline/{dev,train,confirm,extra}-{0,21}.pt` theo [khóa baseline](runs/rcr-context-reasoner-20261206/baseline-lock.json). TRAIN 480 dùng để fit và chẩn đoán, DEV 128 dùng chọn recipe, CONFIRM 188 và VAL 325 đã mở chỉ dùng chẩn đoán. Mọi bảng dùng seed 0 và 21, CI ghép seed và bootstrap theo cụm album. Chiến dịch thực hiện 0 lượt chấm TEST canonical. [Mã thí nghiệm](scripts/experiments/context_optim/)

Readout khóa `tanh((H_bound − median_q H_unbound)/σ)` trừ tâm bằng trung bình hai thứ tự crop. Phần phản đối xứng của H, gồm thưởng ngang của A4 và biên vai ngoại hình, cộng đủ vào `H_bound` nhưng triệt tiêu trong tâm. Độ lệch này khoảng 0,6σ trên DEV và đẩy cả ảnh dương lẫn ảnh âm khó lên `R > 0,8`. Trên DEV seed 0, recipe tín hiệu tốt nhất trước đó xếp đúng 347 trong 607 cặp RELATIONAL bị đảo, trong đó 174 cặp bão hòa ở cả hai phía. Trên cặp bị đảo, phần đối xứng của H xếp đúng 0,57–0,80 theo cohort, phần phản đối xứng chỉ đạt 0,44–0,56. [Chẩn đoán tách phần](runs/rcr-context-optim-20261207/sym-anti.json)

Recipe giữ một hàm H cho cả hai thứ tự: `H′(x, y) = (1+γ)/2 · H(x, y) + (1−γ)/2 · H(y, x)`. `H_unbound` giữ nguyên là trung bình hai thứ tự, và dấu của H(vai đúng) − H(vai đảo) giữ nguyên với mọi γ > 0. Recipe GFP dùng γ = 0,5 cho ngoại hình A4, γ = 0,25 cho thưởng ngang A4 chặn tại 0, γ = 1 cho cue vị trí A4 và phần còn lại. Phần còn lại cộng các tín hiệu chuẩn hóa trong support của từng query: vùng hợp trừ cảnh 0,3σ, witness ngữ nghĩa 0,6σ, khoảng cách ngang cho quan hệ tiếp xúc 1,0σ, veto tư thế 1,0, hai mệnh đề người trên view rộng 0,15σ mỗi view, chiều sâu 0,3σ, hướng đầu 0,6σ. Hàm `compose` với mọi γ = 1 tái tạo đúng recipe trước. [Recipe](scripts/experiments/context_optim/recipe.py) · [Khóa recipe và fingerprint](runs/rcr-context-optim-20261207/recipe-lock.json) · [Lưới γ](runs/rcr-context-optim-20261207/rgrid-1.json) · [Cue vị trí](runs/rcr-context-optim-20261207/rgrid-5-position.json)

Tín hiệu hướng đầu đọc `e(view) − e(mirror(view))` của crop đầu 1,4 lần hộp BPJDet trên ảnh 768 px. RTX 4060 mã hóa 98.020 view của 24.505 người trong 843 giây. Trục là thành phần chính của hiệu phản đối xứng, dấu cố định trên 20 actor dương của 11 query nhìn trong TRAIN canonical, đạt 0,65. Cạnh nhìn đọc từ mệnh đề vai để lấy đúng chủ ngữ. [Kế hoạch view](scripts/experiments/context_optim/mirror_plan.py) · [Đọc hướng](scripts/experiments/context_optim/facing.py) · [Kết quả](runs/rcr-context-optim-20261207/rgrid-3-facing.json)

Bằng chứng từ ảnh tham chiếu công khai được thêm cho caption chỉ mô tả thuộc tính. Cổng mở khi parser production có prompt mệnh đề, không có cạnh quan hệ, không có claim tiếp xúc, witness hoặc predicate có hướng. Cổng phủ 105/120 DUAL và 8/120 RELATIONAL ở TRAIN, 21/32 DUAL và 0/32 RELATIONAL ở DEV. Trong cổng, H cộng `w × z(ref_body)` với `w < 0`, trong đó `ref_body` là cosine crop thân của hai target với thân hai Subject trong ảnh tham chiếu theo membership đã khóa. Caption kiểu “Subject 1 is now wearing …” mô tả trạng thái khác ảnh tham chiếu, nên ảnh gần như trùng ảnh tham chiếu với cùng trang phục bị hạ. Cùng tín hiệu không cổng làm DEV RELATIONAL giảm 4,0 điểm. Đây là tiên nghiệm theo tham chiếu và cần đối chứng shortcut trước khi promote. [Lưới có cổng](runs/rcr-context-optim-20261207/rgrid-11-reference-gated.json) · [Không cổng](runs/rcr-context-optim-20261207/rgrid-9-reference.json)

Kiểm tra đảo vai H-only dùng các cặp câu pure swap đã duyệt trên DEV, đọc câu đổi Subject 1 với Subject 2 bằng thứ tự crop ngược trên cùng ảnh đích. A4 đúng 7/11 và sai 1 ở seed 0, đúng 7/9 và sai 0 ở seed 21. Các mốc GC, GFP và GFPR giảm xuống 6/2, 4/3 và 5/3, 4/3. Phần phản đối xứng của hiệu view rộng trừ crop thân trong hai tín hiệu mệnh đề người có dấu vai sai khi phần vai của ngoại hình A4 chỉ còn một nửa. Phần đường chéo trừ chéo của `ref_body` với trọng số âm phạt cách gán khớp ảnh tham chiếu. Đọc ba tín hiệu này bằng trung bình hai thứ tự đưa số cặp đúng về bằng A4. [Kiểm tra đảo vai](runs/rcr-context-optim-20261207/swap-check-milestones.json) · [Mã kiểm tra](scripts/experiments/context_optim/swap_check.py)

Recipe khóa S3H dùng GFP với `ref_body` trong cổng thuộc tính `w = −0,45σ`, đọc `ref_body` và hai hiệu mệnh đề người theo trung bình hai thứ tự, và thêm cue người bế cao hơn `1,0σ × z(s · log(h_actor/h_other))` cho claim `hold`/`receive_hold` của parser production. Tỉ lệ chiều cao hai hộp thân đọc ở cả hai thứ tự crop, nên cue là một hàm có hướng của cặp có thứ tự. Trên các cặp pure swap DEV, cue nâng số cặp đúng từ 7/11 lên 10/11 ở seed 0 và từ 7/9 lên 9/9 ở seed 21; ba cặp A4 hòa đều là claim bế. Cue được đề xuất sau khi xem ba cặp DEV này, nên kiểm tra độc lập dùng 165 cặp pure swap đã duyệt của TRAIN canonical: trên 29 cặp có claim bế, cue đúng 25 và sai 4, đa số đúng ở 14/16 cụm album. Replay từ `pool.py` và `recipe.py` khớp file khóa ở cả bốn cohort. Biến thể GFPR, giữ phần phụ thuộc thứ tự của ba tín hiệu với `w = −0,3σ`, đạt DEV +1,952 Full, +3,356 RELATIONAL, +4,453 DUAL nhưng giảm kiểm tra đảo vai nên không được khóa. [Khóa recipe và fingerprint](runs/rcr-context-optim-20261207/recipe-lock.json) · [Replay khóa](runs/rcr-context-optim-20261207/replay-lock.json) · [Cue bế](runs/rcr-context-optim-20261207/rgrid-18-hold.json) · [Đảo vai DEV](runs/rcr-context-optim-20261207/swap-check-18.json) · [Kiểm tra TRAIN](runs/rcr-context-optim-20261207/hold-check-train.json)

| S3H so với D+A4, điểm phần trăm | Δ Full mAP [CI 95%] | Δ RELATIONAL [CI 95%] | Δ DUAL | Δ Same-ID AP | Δ ID-R@1 | Macro Full theo seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN 480 | +1,434 [+0,665 đến +2,298] | +2,991 [+0,974 đến +5,481] | +2,745 | +1,221 | +0,625 | +1,504; +1,365 |
| DEV 128 | +1,547 [+0,088 đến +2,773] | +3,167 [−0,887 đến +7,883] | +3,020 | +1,315 | +1,172 | +1,194; +1,900 |
| CONFIRM 188 đã mở | +1,038 [+0,357 đến +1,839] | +4,083 [+0,590 đến +8,906] | +4,938 | +1,204 | −0,266 | +2,136; +2,375 |
| VAL 325 đã mở | +1,226 [+0,619 đến +2,410] | +5,300 [+2,669 đến +11,050] | +4,189 | +1,053 | +0,154 | +2,616; +2,128 |

Theo seed, Full mAP DEV tăng 1,194 và 1,900, RELATIONAL tăng 2,107 và 4,228. Hai cohort đã mở cùng chiều ở cả hai seed. Mốc an toàn vai không có tiên nghiệm tham chiếu đạt DEV +1,50 Full và +3,17 RELATIONAL. Tìm kiếm theo tọa độ chỉ trên TRAIN quanh GFP và GFPR không nhận thay đổi nào; mọi bước lệch tối đa +0,03 điểm Full. [Tìm kiếm TRAIN quanh GFP](runs/rcr-context-optim-20261207/train-search.json) · [Quanh GFPR](runs/rcr-context-optim-20261207/train-search-gfpr.json) · [Mốc an toàn vai](runs/rcr-context-optim-20261207/rgrid-17-rolesafe-milestones.json)

Phân rã theo loại quan hệ trên DEV với GC cho witness +12,3, nhìn +2,1, trái/phải −0,2, tiếp xúc +1,5 điểm. Trên DEV, 556 trong 583 cặp DUAL còn bão hòa đến từ một query mà ảnh âm là người khác danh tính mặc đúng trang phục mô tả, với gate cao hơn ảnh dương. Các query người đứng giữa của DEV có người ở giữa trong cả ảnh âm, và mô tả “another woman” không phân biệt được người cụ thể.

Các hướng bị loại có số liệu trong run: bộ đọc học trên view 768 px nhân đôi tín hiệu ngoại hình A4; bộ đọc phần dư đạt +0,047 AP trong TRAIN nhưng làm giảm Full và DUAL khi chuyển cohort; parser mệnh đề vai nâng độ đúng cặp REL của ngoại hình từ 0,62 lên 0,75 trên TRAIN, nhưng trên cặp bị đảo chỉ từ 0,566 lên 0,569 và kết quả xếp hạng trái chiều theo cohort; witness kết hợp vị trí không vượt witness ngữ nghĩa. Biến thể đưa hình học riêng vào thứ tự gán vi phạm hợp đồng `H_unbound` nên không được dùng. [Parser mệnh đề vai](scripts/experiments/context_optim/clauses.py) · [Đánh giá mệnh đề](runs/rcr-context-optim-20261207/role-eval5.json) · [Bộ đọc phần dư](runs/rcr-context-optim-20261207/resid-eval.json)

**Chưa đạt tiêu chí chính.** Với S3H, DEV cần thêm khoảng 0,45 điểm Full và 1,8 điểm RELATIONAL. DUAL +3 đạt trên DEV, CONFIRM và VAL; Macro Full +2 đạt trên hai cohort đã mở; kiểm tra đảo vai pure swap tăng hơn +10 điểm trên DEV; ID-R@1 giảm tối đa 0,27 điểm; Same-ID AP +2 chưa đạt. Kiểm tra cặp câu verified không phải pure swap cần tính lại toàn bộ evidence cho câu viết lại và chưa chạy. Tín hiệu mệnh đề người và vùng trên view 768 px, phần vai của ngoại hình theo parser mệnh đề vai, và thang H riêng theo loại quan hệ đều làm giảm kết quả; trộn có dấu, phạt mạnh hơn khi sai vai, làm giảm TRAIN và DEV. Trên DEV, 7/32 query RELATIONAL có ảnh dương ngoài support context hoặc gate gần 0, nên H không tác động được. Với tỉ lệ query của CONFIRM và VAL, +2 Full cần tổng mức tăng RELATIONAL và DUAL khoảng 15 điểm vì context không tác động query INDIVIDUAL và GROUP. Xác nhận độc lập vẫn cần cohort mới hoặc TEST đã khóa.

## Chẩn đoán và sửa Context Reasoner theo lỗi truy vấn

Chiến dịch `runs/rcr-context-repair-20261206/` tiếp tục dùng D+A4 tích hợp đã khóa. DEV 128 có Full mAP **65,974% và 63,912%**, RELATIONAL **55,878% và 56,632%** ở seed 0 và 21. Tất cả phép thử trong đợt này giữ nguyên checkpoint, gallery, Top-500, assignment, `S_base`, confidence và evaluator. [Khóa baseline](runs/rcr-context-reasoner-20261206/baseline-lock.json) · [Mã thí nghiệm](scripts/experiments/context_repair/)

Oracle trong support A4 chỉ nâng ảnh dương cho +1,360 điểm Full mAP và +3,891 điểm RELATIONAL trung bình. Chỉ hạ phần bù catalog cho +10,551 và +17,701 điểm. Khi giới hạn hạ cho ảnh đủ danh tính, hai mức tăng là +5,760 và +11,188 điểm. Phần bù catalog chỉ xuất hiện trong chẩn đoán. Xem các ảnh xếp hạng sai cho thấy lỗi tập trung ở ảnh cùng album có hai người đã ghép đúng, nhưng khác người đứng giữa, trang phục người thứ ba hoặc người cầm micro. [Oracle theo truy vấn](runs/rcr-context-repair-20261206/bottlenecks.json) · [Ảnh đối chiếu](runs/rcr-context-repair-20261206/dev-failures.jpg)

- **Lấy lại supervision ảnh.** Ghép mệnh đề tư thế bất tương thích từ hai ảnh có positive review TRAIN. Loại 27 cặp ảnh–người có nguồn mâu thuẫn, giữ 3.011 dữ kiện và 663 trường hợp cùng danh tính trên 137 truy vấn. Có 1.001 crop căn được vào cache, 429 cặp xếp hạng từ 89 query đủ crop, 319 cặp còn lại sau khi tách album hiệu chỉnh. Fit linear residual trên SigLIP body/head với cross-entropy, 240 bước AdamW, BF16 RTX 4060, seed 0 và 21. Ablation thêm `softplus(log p_y(âm) − log p_y(dương))`. Độ đúng tư thế trên 208 crop giữ riêng tăng từ 72,1% native lên 85,1% và 88,9% khi chỉ học nhãn tư thế. Thêm loss xếp hạng đạt 88,0% và 83,7% rồi làm giảm Full mAP so với phiên bản chỉ nhãn tư thế. Giữ predictor tư thế nhỏ làm nguồn kiểm chứng khi điều kiện gọi rõ tư thế. [Nguồn từng cặp](runs/rcr-context-repair-20261206/pose-pairs-expanded.json) · [Fit RTX 4060](runs/rcr-context-repair-20261206/pose-reader-gpu.log) · [Kết quả](runs/rcr-context-repair-20261206/pose-pilot/report.json)
- **Đọc pixel vùng tương tác.** Đọc lại vùng hợp hai người, mỗi người trong vùng hợp với xung quanh làm mờ, và crop mở rộng. RTX 4060 dùng đúng SigLIP 2 khóa, BF16 và 3.318 vùng đôi trong 99,47 giây từ ảnh cache letterbox 256×256. Hệ số cố định `0,5 × (union − scene) + 0,5 × (focus − body) + 0,4 × (focus_margin − local_margin)` trong đơn vị cosine ×10. Nhánh học có 353 ví dụ fit và 91 ví dụ tách album. Khi giữ objective phân loại từng câu, vùng mới nâng H-only cặp TRAIN giữ riêng từ 69,2% lên 70,3%. Đổi sang loss `softplus(H_false − H_true)` đạt 71,4%. Hai nhánh học cho mức tăng retrieval rất nhỏ hoặc âm. Vùng hợp và nhánh kết hợp vùng cho tín hiệu DEV ổn định hơn từng crop mở rộng. [Cấu hình](runs/rcr-context-repair-20261206/regions-plan.json) · [Kết quả](runs/rcr-context-repair-20261206/region-pilot/report.json)
- **Kiểm tra mệnh đề kết hợp.** Parser người thứ ba hỗ trợ 17 truy vấn DEV. Chỉ chấm nhân giữa ngoại hình và vị trí tăng RELATIONAL 0,033 điểm. Khi dùng mâu thuẫn witness có giới hạn, tư thế đã học và vùng tương tác trong cùng H, RELATIONAL tăng 2,321 điểm, CI 95% [0,831 đến 4,810] trên DEV. H thực nghiệm lấy H A4 cộng hiệu chỉnh pixel và trừ bằng chứng mâu thuẫn mạnh nhất. Giới hạn thưởng hình học của 12 truy vấn có thêm mệnh đề, từ quan hệ ngang giữ nguyên phần sai hướng. Riêng cap thay đổi RELATIONAL −0,071 điểm. Phiên bản bỏ binding tăng DUAL 4,792 điểm nhưng giảm RELATIONAL 0,337 điểm. [Giao thức](runs/rcr-context-repair-20261206/conjunction-protocol.json) · [Kết quả và lưới λ](runs/rcr-context-repair-20261206/conjunction-pilot/report.json)

| Đối chứng DEV, hiệu ứng điểm phần trăm | Full mAP | RELATIONAL | DUAL | ID-R@1 |
| --- | ---: | ---: | ---: | ---: |
| A4, riêng scale ×2 | +0,486 | −0,054 | +1,999 | +1,172 |
| Vùng ảnh trong support chung | +0,498 | +0,578 | +1,414 | +1,172 |
| Chỉ predictor tư thế đã học | +0,108 | +0,258 | +0,175 | −0,781 |
| Chỉ cap hình học | −0,018 | −0,071 | 0,000 | 0,000 |
| Kết hợp có binding | +0,747 | +2,321 | +0,666 | 0,000 |
| Kết hợp bỏ binding | +1,114 | −0,337 | +4,792 | +1,953 |

### Tách biên phân vai và kiểm tra chuyển giao

Prompt vùng dùng tên người ẩn danh theo mạch câu, bất biến khi đổi số Subject. Thay prompt giữ nguyên thứ hạng DEV của nhánh pixel đã chọn. Crop từ ảnh gốc và thumbnail dùng cùng tọa độ đã gán, cùng nén JPEG và cùng SigLIP 2. Lượt BF16 trên RTX 4060 xử lý 167 cặp vùng phân biệt ở 24 query mỗi seed. Native H trên tập này tăng độ đúng so sánh ảnh cùng ID theo catalog khoảng 0,50 điểm khi dùng ảnh gốc. Thay vùng hợp thumbnail bằng vùng từ ảnh gốc làm Full mAP giảm 0,111 điểm so với cùng reasoner. Giữ evidence cache 256×256 cho pilot. [Đối chứng ảnh gốc](runs/rcr-context-repair-20261206/detail-evaluation/report.json)

Giữ hướng hình học, giữ biên ngoại hình có hướng cho điều kiện có predicate rõ, và giảm biên ngoại hình còn một phần ba cho các điều kiện còn lại. Bổ sung `0,45 × native role margin` cho predicate phi không gian có hướng. Nhánh người thứ ba dùng prompt đối chứng mô tả người và trang phục trong cùng crop. Các đối chứng đo riêng mức tăng support. Champion dùng support gốc A4. Biên tuyến tính học trên 128 pure swaps phi ngang và kiểm tra 34 cặp TRAIN tách album. Dùng AdamW 160 bước mỗi seed 0 và 21 bằng BF16. Cả anchor và phiên bản học đạt 23/34. Phiên bản học kém native + binding chọn lọc trên DEV. Đọc chiều sâu `front/behind` dùng dữ kiện 37 ảnh TRAIN. Learner BF16 fit 26 và kiểm tra 11 ảnh, đạt 9/11 so với 6/11 đọc hình học thủ công. Lượt chấm retrieval có bốn query DEV đủ gate A4 và giữ kết quả gần bằng đối chứng. [Ablation biên vai](runs/rcr-context-repair-20261206/binding-clauses/report.json) · [Fit](runs/rcr-context-repair-20261206/binding-gpu.log) · [Chiều sâu](runs/rcr-context-repair-20261206/depth-pilot/report.json)

Recipe cố định lấy `H = G + mean(V) + ρ × (V − mean(V)) + 0,45 × native role margin`, với `G` là hình học A4 đã chặn phần thưởng ngang trên các điều kiện có thêm mệnh đề, `V = H_kết_hợp − G`, và `ρ = 1` khi có vai có hướng hoặc `1/3` cho các trường hợp còn lại. Biên native chỉ có mặt với predicate phi không gian có hướng được parser nhận ra. Chấm lại DEV khớp toàn bộ thứ hạng ở hai seed. Trích xuất vùng chẩn đoán giữ nguyên checkpoint SigLIP 2, thêm 3.032 vùng đôi từ cache trong 85,06 giây. [Khóa](runs/rcr-context-repair-20261206/selection-lock.json) · [Checkpoint pilot](runs/rcr-context-repair-20261206/pilot-champion.pt) · [Replay DEV](runs/rcr-context-repair-20261206/dev-locked-replay/report.json)

| Đánh giá, hiệu ứng điểm phần trăm | Δ Full mAP [CI 95%] | Δ RELATIONAL [CI 95%] | Δ DUAL | Δ Same-ID AP | Δ ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DEV, cùng calibration A4 | +1,911 [−0,014 đến +3,841] | +3,020 [+1,013 đến +6,656] | +4,624 | +1,497 | +1,953 |
| DEV, hiệu chỉnh scale TRAIN riêng | +2,191 [+0,491 đến +4,167] | +2,862 [+0,765 đến +6,790] | +5,904 | +1,720 | +2,344 |
| DEV, so với A4 cũng hiệu chỉnh scale TRAIN | +2,076 [+0,361 đến +4,079] | +2,836 [+0,749 đến +6,790] | +5,469 | +1,597 | +2,344 |
| CONFIRM 188 đã mở, cùng calibration A4 | +0,408 [+0,025 đến +0,876] | +1,288 [−1,071 đến +4,912] | +2,402 | +0,419 | +0,266 |
| VAL 325 đã mở, cùng calibration A4 | +0,399 [+0,023 đến +1,089] | +1,361 [−0,001 đến +3,088] | +1,724 | +0,453 | +0,154 |

CI ghép seed và bootstrap theo cụm album với 8.000 lần lấy mẫu. Preset chung trên DEV tăng Full mAP 2,007 và 1,816 điểm, RELATIONAL 3,092 và 2,949 điểm. Mức RELATIONAL lớn nhất của pilot là +3,167 điểm từ biến thể log hợp lệ của người thứ ba. Biến thể đó tăng Full mAP +1,675 điểm. Hiệu chỉnh scale dùng 14 query TRAIN mỗi seed có đủ candidate, có album tham chiếu ngoài các album fit predictor tư thế, và cùng lưới `λ ∈ {0; 0,36; 0,72; 1,08; 1,44}` cho A4 và candidate. Cả hai giữ λ = 1,44. DEV common-support có 59 query đủ evidence ở hai seed. Nhánh dùng calibration A4 tăng +4,146 Full mAP trên phần chung và +1,911 trên toàn DEV. Macro ở CONFIRM và VAL 325 tăng +0,923 và +0,771 điểm. Kết quả theo query, seed và case nằm trong báo cáo. [TRAIN calibration](runs/rcr-context-repair-20261206/train-calibration.json) · [DEV có hiệu chỉnh](runs/rcr-context-repair-20261206/dev-calibrated/report.json) · [Diagnostic](runs/rcr-context-repair-20261206/held-diagnostic/report.json) · [Tổng hợp và support](runs/rcr-context-repair-20261206/scientific-summary.json)

H-only trên cặp câu verified đạt 43/50 và 42/49, từ 40/50 và 40/49 của A4. Text-only đạt 19/50 và 20/49. Visual-null hòa toàn bộ. Phép đo đảo vai đúng nghĩa trên 12 cặp DEV đạt 9/12 và 8/12, từ 7/12 ở mỗi seed. Hiệu ứng trung bình +12,5 điểm. Hai cohort đã mở giữ nguyên số cặp đảo vai đúng của A4. Chấm thứ tự ảnh cùng ID theo catalog nâng H-only từ khoảng 67,5% lên 81,0% trên 52 query dùng cùng support mỗi seed. Phép đo catalog là chẩn đoán evaluator. [Cặp câu, text-only và visual-null](runs/rcr-context-repair-20261206/verified-pair-check.json) · [Điểm ngữ nghĩa trên ảnh](runs/rcr-context-repair-20261206/dev-locked-replay/report.json)

**BLOCKED_DATA.** Full mAP vượt +2 điểm ở DEV sau hiệu chỉnh scale. RELATIONAL tốt nhất còn thiếu 1,833 điểm trên DEV. Hai cohort đã mở giữ cùng chiều nhưng chỉ tăng RELATIONAL khoảng 1,3 điểm và CI chứa 0. Toàn bộ 1.799 query VAL canonical từng xuất hiện trong archive đã chấm. Tập TRAIN hiện có 43 query qua parser người thứ ba và 0 trường hợp theo mẫu trực tiếp “một người đứng giữa hai Subject” của DEV. Cần duyệt thêm ảnh cùng danh tính với điều kiện phi không gian đã xác nhận đúng/sai, rồi có cohort giữ riêng theo album đủ truy vấn RELATIONAL để xác nhận. Queue mới có 18 cặp ảnh × câu gồm 10 RELATIONAL, 8 DUAL, trong đó 8 cặp có người thứ ba. Hai nhãn trên ảnh gốc đã có provenance. Hai nhãn trên ảnh ứng viên đang chờ duyệt. Production sử dụng D+A4. Chiến dịch thực hiện 0 lượt chấm TEST canonical. [Queue 2×2](runs/rcr-context-repair-20261206/train-annotation-2x2.csv) · [Leaderboard](runs/rcr-context-repair-20261206/leaderboard.csv) · [Manifest](runs/rcr-context-repair-20261206/manifest.json)

Regression CPU lõi và harness đạt **110 pass**, với một bài kiểm thử chỉ CUDA được skip trên CPU. Chạy lại predictor tư thế seed 0 trên RTX 4060 khớp từng trọng số và vector prompt. Replay recipe đã khóa khớp từng thứ hạng DEV ở hai seed. Bộ launcher Modal lịch sử được tách khỏi regression production. [Log CPU](runs/rcr-context-repair-20261206/tests/cpu-final.log) · [Tái lập và fingerprint](runs/rcr-context-repair-20261206/tests/verification.json) · [Snapshot mã](runs/rcr-context-repair-20261206/experiment-source.zip)

## Tối ưu Context Reasoner trên nền D+A4 tích hợp

Chiến dịch `runs/rcr-context-reasoner-20261206/` dùng checkpoint SigLIP 2 D+A4 schema 8 ở seed 0 và 21. Replay với Top-500 archive khớp đủ sáu bảng thứ hạng. Công thức điểm nền tích hợp độc lập có ba lần đổi chỗ hai ảnh gần hòa với sai số điểm tối đa 2,87×10⁻⁶, các metric replay khớp. Lượt tích hợp trên RTX 4060 tính lại coarse từ ownership mới và dùng một assignment cho coverage, identity, confidence và A4. Cache dùng BPJDet-S, crop, scene và text SigLIP 2. [Replay](runs/rcr-context-reasoner-20261206/parity/replay.json) · [Run và fingerprint](runs/rcr-context-reasoner-20261206/baseline/)

| Cohort | Full mAP seed 0 | Full mAP seed 21 | Trung bình |
| --- | ---: | ---: | ---: |
| DEV 128 | 65,974% | 63,912% | 64,943% |
| CONFIRM 188 đã mở | 70,596% | 69,997% | 70,297% |
| VAL 325 đã mở | 63,862% | 64,924% | 64,393% |

Oracle DEV dùng nhãn Full Positive để tối đa hóa readout trong biên khóa của A4. Với cùng gate và support, Full mAP tăng trung bình **11,023 điểm** và RELATIONAL tăng **18,930 điểm**. Mở toàn bộ support có confidence dương theo assignment hiện tại nâng trần thêm **0,342** và **1,251** điểm tương ứng. A4 bão hòa ở `|readout| ≥ 0,95` trên 2.282/3.638 và 2.496/4.053 ứng viên RELATIONAL được hỗ trợ. Cùng hai seed, 123 Full Positive RELATIONAL bão hòa trong 138 và 139 trường hợp được hỗ trợ. Các phép đo này ưu tiên cải thiện thứ tự semantic trong support hiện có. [Oracle và margin](runs/rcr-context-reasoner-20261206/oracle-dev.json)

Đối chiếu canonical TRAIN xác minh được 842 quyết định có hash khớp, 698 cặp có hai slot BPJDet căn được bằng head-ID sau lọc đảo vai thiếu bất đối xứng. Trong số này có 165 pure swaps và 450 ảnh đích trong cache pilot. Ghép đúng điều kiện, vai và ảnh từ provenance thu được 0 so sánh ảnh dương–âm đã xác minh. Archive trước đã chấm toàn bộ 1.799 ID canonical VAL, trùng toàn bộ VAL hiện tại. Vì vậy DEV chỉ dùng phát triển và hai cohort VAL đã mở chỉ dùng chẩn đoán. TEST chính thức chưa được chấm trong chiến dịch. [Audit nhãn và album](runs/rcr-context-reasoner-20261206/supervision.json)

### Kết quả Context Reasoner và quyết định

Các arm dùng cùng Top-500 tích hợp, gán người, điểm D, confidence và công thức `S = S_D + 0,48g + λg × tanh((H_bound − median_q(H_unbound))/σ)`. Cả ba cohort DEV/VAL dùng gallery 1.899 ảnh theo đúng thứ tự archive. So với archive, số truy vấn giữ nguyên tập Top-500 trên DEV là 72/128 và 75/128 ở hai seed. Baseline tích hợp cùng checkpoint được khóa trước các pilot. [Khóa baseline và fingerprint](runs/rcr-context-reasoner-20261206/baseline-lock.json) · [Mã thí nghiệm](scripts/experiments/context_reasoner/)

| Arm, cùng calibration A4 | Δ Full mAP DEV | Δ RELATIONAL DEV | Δ DUAL DEV |
| --- | ---: | ---: | ---: |
| Native global cosine | −2,721 | −3,733 | −7,150 |
| Native local cosine | −0,163 | −1,024 | +0,371 |
| A4 + actor và recipient SigLIP 2 | +0,119 | +0,477 | 0,000 |
| A4 + actor và recipient, patch pooling | +0,118 | +0,471 | 0,000 |
| Thêm vùng hợp hai người vào native role | +0,087 | +0,346 | 0,000 |
| Tách mệnh đề và đọc patch theo vai | +0,093 | +0,510 | −0,138 |
| Residual học từ toàn bộ cặp verified đủ slot | **+0,234** | +0,266 | +0,670 |
| Residual học riêng pure swap | +0,060 | −0,222 | +0,463 |
| Tăng trọng số cặp mà A4 chấm sai hoặc hòa | −0,010 | −0,543 | +0,502 |

Đơn vị là điểm phần trăm, trung bình hai seed. Thử nghiệm đọc role dùng prompt riêng cho actor và recipient, cosine trong đúng crop đã gán và margin khi đổi crop. Đối chứng giữ cùng evidence rồi đổi pooling, đặt toàn cảnh hoặc vùng hợp vào cùng H. Nhánh tách mệnh đề khôi phục mệnh đề rõ chủ thể trong 14 DEV và 82 TRAIN. Native global riêng xếp đúng khoảng 92,6% cặp theo catalog cùng ID trên 52 query có support ở mỗi seed, nhưng giảm 3,125 điểm ID-R@1 khi thay H. Neo thêm global vào A4 cũng giảm 1,012 điểm Full mAP. Nhánh vùng hợp và nhánh thêm toàn cảnh chưa vượt native role đọc crop. [Kết quả và đối chứng](runs/rcr-context-reasoner-20261206/atomic-pilot/report.json) · [Nền SigLIP 2](https://arxiv.org/abs/2502.14786)

RTX 4060 mã hóa 1.093 view bổ sung để dùng đủ 698 cặp TRAIN đủ slot. 557 cặp thuộc phần fit và 141 cặp thuộc phần calibration tách theo cụm album. Model giữ anchor A4 + native roles và fit residual tuyến tính 11 hệ số với AdamW, 120 update/arm/seed, BF16 và `softplus(−(H_pos − H_neg)/0,30)` cộng phạt L2. Không dùng nhãn âm ảnh từ phần bù Full Positive. Ba arm chia sẻ objective và khác tập hoặc trọng số cặp đã duyệt. Kiểm tra gradient hữu hạn ở mỗi update. Thử chuẩn hóa trên TRAIN và grid λ gồm 0, 0,36, 0,72, 1,08, 1,44 theo cùng ngân sách trên DEV. Native role đứng đầu grid riêng. Residual toàn cặp đứng đầu khi giữ đúng calibration của A4 và được khóa làm champion pilot trước hai diagnostic đã mở. [Fit và môi trường](runs/rcr-context-reasoner-20261206/fit-full.pt) · [Khóa DEV](runs/rcr-context-reasoner-20261206/selection-lock.json) · [Champion pilot](runs/rcr-context-reasoner-20261206/pilot-champion.pt)

| Cohort | Δ Full mAP [CI 95%] | Δ RELATIONAL [CI 95%] | Δ Same-ID AP | Δ ID-R@1 |
| --- | ---: | ---: | ---: | ---: |
| DEV 128 | +0,234 [+0,0004 đến +0,483] | +0,266 [−0,031 đến +0,425] | +0,194 | 0,000 |
| CONFIRM 188 đã mở | +0,016 [−0,057 đến +0,125] | −0,215 [−0,479 đến +0,001] | +0,072 | −0,266 |
| VAL 325 đã mở | −0,111 [−0,232 đến +0,049] | −0,802 [−1,426 đến 0] | −0,063 | +0,462 |

CI ghép theo cụm album từ 8.000 bootstrap, ghép hiệu ứng trên cùng query qua hai seed. Trên DEV, Δ RELATIONAL là −0,036 và +0,568 điểm theo seed. Khoảng cách của champion đến mục tiêu DEV là 1,766 điểm Full mAP và 4,734 điểm RELATIONAL. Trên 12 pure swap DEV, A4 đạt 7/12 và champion đạt 8/12 ở mỗi seed, chênh +8,33 điểm, CI [0 đến +13,04]. Native role đạt 10/12 ở mỗi seed. Unbound, visual-null và text-only không thắng cặp pure swap của champion. Đổi tên Subject và hoán vị thứ tự đọc detection giữ H chính xác trên 28.298 cặp query–candidate của hai cohort đã mở. Đối chứng 2×2 trái/phải dùng nhãn head đã khóa đạt 30/32 và 28/32 ở cả A4 lẫn champion, với mọi tie tính là sai. [Leaderboard](runs/rcr-context-reasoner-20261206/leaderboard.csv) · [CI và kết quả theo seed](runs/rcr-context-reasoner-20261206/scientific-summary.json) · [Diagnostic đã khóa](runs/rcr-context-reasoner-20261206/held-diagnostic/report.json) · [2×2](runs/rcr-context-reasoner-20261206/spatial-2x2.json)

**Bottleneck.** Thay target slot dự đoán bằng slot căn từ head-ID trên phần support chung làm Full mAP DEV giảm 0,146 điểm trung bình đối với A4. Ở seed 0, 182/193 Full Positive có thể kiểm oracle đã có đúng target slot. Điều này cùng trần oracle còn cao đặt ưu tiên vào khả năng phân biệt ngữ nghĩa giữa ảnh có đủ người. Chưa có bằng chứng mất thông tin hành động do pooled crop là nguyên nhân chính, vì head pooling từ patch và thêm vùng hợp đều cho mức tăng tương tự hoặc thấp hơn native role. Trong hai seed DEV, A4 chấm đúng thứ tự 142 và 172 cặp cùng ID mà thứ hạng cuối vẫn sai. Mặt khác chỉ 37/1.235 và 39/1.273 cặp nền sai nằm ngoài biên có thể sửa của context. Ưu tiên giám sát thứ hạng theo ảnh đã duyệt và role phi không gian. [Oracle theo query](runs/rcr-context-reasoner-20261206/oracle-dev.json) · [Audit assignment](runs/rcr-context-reasoner-20261206/full-text-pilot/report.json)

**BLOCKED_DATA.** Recipe tốt nhất chưa đạt mức tăng bắt buộc và hiệu ứng RELATIONAL đổi dấu qua seed trên DEV. Toàn canonical VAL đã qua đánh giá lịch sử. Cần một cohort giữ riêng theo album có Full Positive cho các case và đủ RELATIONAL để xác nhận, cùng nhãn TRAIN xác minh điều kiện sai trên ảnh cùng danh tính. Queue có 12 ảnh đang chờ duyệt gồm 4 RELATIONAL và 8 DUAL. Ưu tiên các điều kiện có hướng, giữ cả quyết định mơ hồ khi không xác định được vai. Checkpoint production là D+A4 và số lượt canonical TEST của chiến dịch là 0. [Queue TRAIN](runs/rcr-context-reasoner-20261206/annotation-queue.csv)

Regression lõi và harness đạt 104 pass trên CPU, kiểm thử CUDA identity/assignment đạt 1 pass trên RTX 4060. Suite gồm launcher Modal cũ có 130 pass, 1 skip CUDA và 4 fail do còn tham chiếu cache FAFA, YAML calibration hoặc module batch của schema cũ. [CPU](runs/rcr-context-reasoner-20261206/tests/cpu.log) · [RTX 4060](runs/rcr-context-reasoner-20261206/tests/rtx4060-retry.log) · [Modal](runs/rcr-context-reasoner-20261206/tests/all-with-legacy-modal.log)

## Kiến trúc production: SigLIP 2 D + A4

Ngày 2026-12-06. **Quyết định:** luồng proposed chính thức là `siglip2-d-a4` (SigLIP 2 identity D với Bound Hybrid Context A4 và assignment đồng bộ). Quyết định này thay các quyết định backbone production lịch sử bên dưới ("Giữ FAFA", "FAFA + Assigned FDA làm đối chứng triển khai"). FAFA, FDA và CLIP đã ra khỏi đường prepare, build-cache, train, retrieve và evaluate. Triển khai `siglip2-subject-aligned` schema 7 (kèm thay đổi chưa commit của worktree), các module Subject-Bound/Pointer, config, test và tool cũ được giữ nguyên trong [archive/siglip2-subject-aligned](archive/siglip2-subject-aligned/README.md). Các ablation A0–A5 giữ trong `scripts/experiments/`. Lượt TEST chính thức bằng 0. [Phương pháp](docs/proposed_method.md) · [Hướng dẫn chạy](docs/proposed_runs.md) · [Hợp đồng](docs/feature_contracts.md) · [Run](runs/rcr-d-a4-production-20261206/manifest.json)

| Thành phần | Module production |
| --- | --- |
| Văn bản công khai: selector, condition A4, caption D | `src/rcr/proposed/conditions.py` |
| Selector residual, joint decode, geometry | `src/rcr/proposed/nn/selector.py`, `ownership.py` |
| Grounding fallback SubjectGrounding (frozen) | `src/rcr/proposed/nn/grounding.py` |
| Identity D, coarse, Top-500, Hungarian, confidence, A4, điểm cuối | `identity.py`, `ranking.py`, `scores.py`, `nn/reasoning.py` |
| Cache crop v1, scene format 5 (ROI chỉ cho ảnh tham chiếu), text token + native | `cache/crops.py`, `cache/scene.py`, `nn/encoders.py`, `cache/build.py` |
| Train D, selector, calibration TRAIN; import khóa; checkpoint `siglip2-d-a4` format 1 | `train.py`, `selector_training.py`, `calibration.py`, `nn/model.py`, `contracts.py` |
| Score schema 8, replay CPU | `ranking.py`, `replay.py` |

Nguồn đối chiếu và fingerprint (SHA-256 16 ký tự đầu): D lock `f1e54a4374543917`, `projections.pt` `99adfa4f4a17d1c9`, crop index `15a8ff77fb1c8d07`, `selectors.pt` `88ecd6bb5ede699b`, round-3 lock `b3c7b9e10f3e97db`, round-1 lock `624cae18a34d2d75`, lock đồng bộ `172c84937435f3c7`, grounding seed 0 `398fa3ca10994ce6`, seed 21 `95ab8c5d06118f78`, BPJDet pilot `9a52fa35…`, canonical `12f87c03…`, `configs/proposed.yaml` `e778fbb640a1c036`. Checkpoint chính thức nhập bằng `train --import-locked` sau khi kiểm từng liên kết hash: seed 0 `c1ad2770cfdf9b9f`, seed 21 `39873e9c31c6147e`. Recipe theo seed lấy đủ chữ số từ lock: threshold 0.28028127551078796 / 0.2777097225189209, fine weights theo D lock, coarse 0.25/0.75, confidence 0.48, context 1.44, σ 0.35458990931510925 / 0.3558959364891052, margin 0.35983920 / 0.37810284, NULL 1.4908278 / 1.4895297. [Checkpoint](runs/rcr-d-a4-production-20261206/checkpoints/) · [Config](configs/proposed.yaml)

### Parity cố định trên các cohort đã khóa

Dựng lại D+A4 qua scorer production với export, query ID, thứ tự gallery, Top-500 và coarse D archive. Selector, assignment, coverage, matched ID, confidence, H và điểm cuối tính lại bằng code production từ checkpoint đã import. Theo `synchronized_prepare.py`, query có binary membership giống archive giữ membership, assignment và coverage archive, S_D = base archive + Δ coverage/ID tính lại. 40 file fixture khớp SHA-256 với manifest đồng bộ. [Báo cáo](runs/rcr-d-a4-production-20261206/parity.json) · [Harness](scripts/experiments/d_a4_parity/README.md)

| Cohort | Seed | Query | Lệch thứ hạng | Metrics chuẩn | Full mAP | Công thức production thuần S_D = components·w |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| DEV | 0 / 21 | 128 | 0 / 0 | khớp | 67,1267 / 64,3218 | 1 cặp đổi chỗ (q76, hạng 53–54) / 0 |
| CONFIRM | 0 / 21 | 188 | 0 / 0 | khớp | 70,6478 / 70,3246 | 0 / 0 |
| VAL 325 | 0 / 21 | 325 | 0 / 0 | khớp | 63,9509 / 65,1525 | 1 cặp (q96, 313–314) / 1 cặp (q202, 291–292) |

Full mAP trung bình hai seed: **65,7243% / 70,4862% / 64,5517%**, đúng mục tiêu, khớp toàn bộ 1.282 bảng thứ hạng coarse và final. Membership route, target slot/NULL, coverage và support lệch 0. Δ tái tạo khớp bitwise với `d_delta`. H_bound, H_unbound và tâm lệch 0 ở DEV/CONFIRM, ≤1,03e−6 ở VAL 325. Confidence lệch ≤3,6e−7 do posterior selector CPU so với GPU. Công thức production thuần lệch S_D ≤2,9e−6 so với A1 archive vì normalized ID tính lại bằng similarity CPU, chỉ đổi ba cặp liền kề và giữ nguyên metrics. Assignment production tính lại trên mọi query không đổi route khớp archive 100%. Parse condition production khớp 183/183 claim của context inputs. Vector prompt A4 encode lại trên RTX 4060 khớp bitwise cho DEV, lệch ≤2,2e−7 cho held do gom batch khác.

### Kiểm chứng thêm trên RTX 4060

- **Crop từ pixel gốc.** Hàm build crop production trên 6 ảnh gốc cho vector body (69) và head (67) khớp bitwise với cache pilot. Global scene cos ≥ 0,9999995 và ROI cos ≥ 0,99997 so với cache scene pilot đã chuyển đổi. [Kết quả](runs/rcr-d-a4-production-20261206/gpu/crop-pixels.json)
- **Grounding fallback.** SubjectGrounding production tái tạo bitwise membership archive cho 796 query × 2 seed ở DEV, TRAIN 480 và CONFIRM. [Kết quả](runs/rcr-d-a4-production-20261206/gpu/fallback-check.json)
- **Coarse D.** Với ownership archive, Top-500 production trùng 100% ở 1.592 lượt query×seed, assignment trên Top-500 khớp tuyệt đối, S_D lệch ≤1,9e−6. Đưa đúng vector caption archive vào coarse production cho z caption khớp bitwise và thứ tự coarse khớp hoàn toàn ở DEV/TRAIN seed 0. Phần lệch còn lại chỉ ở điểm gần hòa vì caption native production chênh ≤8,3e−7 (cách gom batch encode) và identity z chênh ~1e−6. [Kết quả](runs/rcr-d-a4-production-20261206/gpu/coarse-check.json)

### End-to-end trên dữ liệu có sẵn ở GPU

Theo yêu cầu dùng dữ liệu sẵn có trên GPU: export pilot DEV 128 (tập con của VAL canonical, `query_subset: true`), gallery 1.899, cache BPJDet/crop/scene/text pilot dùng tại chỗ qua kiểm provenance. Coarse D tự dựng trên toàn gallery bằng ownership mới, không dùng shortlist archive. Môi trường GPU không có `clip`, `open_clip`, `lavis`, `timm`; wrapper chặn import ghi nhận 0 module FAFA/FDA/CLIP. Replay CPU tensor đã lưu lệch 0. [Run](runs/rcr-d-a4-production-20261206/e2e/) · [Chênh lệch ghép cặp](runs/rcr-d-a4-production-20261206/e2e/paired-dev-seed0.json)

| Checkpoint | Full mAP | Full R@1 | ID-R@1 | CR@500 | Coarse Full mAP | Thời gian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Import khóa seed 0 | 65,974% | 61,719% | 85,938% | 99,531% | 65,639% | 7,0 s, 1,2 GiB |
| Train mới seed 0 trên TRAIN 480 | 65,909% | 61,719% | 86,719% | 99,531% | 65,539% | train 36 s |

So với A4 archive seed 0 trên cùng DEV (coarse archive cố định), checkpoint import đổi Full mAP −1,152 điểm [−3,136; +0,153] do ownership mới đổi coarse ranking; so với A0 archive tăng +4,522 [+1,433; +8,257], 66 cụm album. Phân rã theo query: Top-500 archive do pilot D dựng bằng membership SubjectGrounding cũ cho mọi query, A4 archive chỉ chấm lại trong shortlist đó. 66 query fallback/không detection giữ nguyên Top-500 và AP. Cả 62 query route selector có membership khác membership dựng coarse archive; 56 query đổi Top-500 và chiếm toàn bộ −1,152 điểm (9 query tăng AP, 17 giảm), 6 query còn lại giữ Top-500 và AP. Coarse Full mAP tăng 65,174% → 65,639%. Đây là thay đổi spec đã lường trước ("tạo Top-500 bằng chính ownership hiện thời"), không phải lệch code; một seed trên DEV chưa đủ kết luận tăng hay giảm. [Phân rã](runs/rcr-d-a4-production-20261206/e2e/gap-dev-seed0.json) DEV là cohort chọn recipe nên chỉ mang tính chẩn đoán. Lượt train mới fit lại calibration rất sát giá trị khóa: margin 0,3664 (khóa 0,3598), σ 0,3520 (0,3546), AUC album held-out 0,886 (0,895). Train mới so với import: −0,066 điểm Full mAP.

### Regression và kiểm thử

CPU local: **100 pass, 1 skip CUDA** (`pytest --ignore=tests/test_modal_tools.py`), ruff check/format sạch. Test CUDA chạy trực tiếp trên RTX 4060 đạt (venv GPU không có pytest). Bao phủ: INDIVIDUAL/GROUP/DUAL/RELATIONAL qua parser công khai, ảnh không detection (coarse −1), head thiếu (cosine body), selector tie/NULL, cạnh đúng threshold về NULL, thứ tự slot, target không ghép trùng, GROUP complete trên tập đã match, candidate không có context support (R=0, vẫn giữ 0,48·g), đổi vai trên cùng cặp crop, đổi `final_change` giữ ownership/assignment/coverage theo từng ảnh ứng viên, đổi batch/chunk size giữ thứ hạng, checkpoint sửa nội dung/kiến trúc/encoder bị từ chối, TEST cần selection, ảnh tham chiếu vắng khỏi ranking đầy đủ, train/resume theo stage, recalibrate và import khóa kiểm từng hash. Smoke CLI `build-cache → prepare-supervision → train → run (VAL, TEST-guard) → calibrate → replay → report` đạt trên dữ liệu tổng hợp. [Smoke CLI](runs/rcr-d-a4-production-20261206/cli-smoke/)

### Giới hạn và việc còn lại

- **Cache canonical đầy đủ chưa dựng.** Ổ GPU 16 GB đầy (42 MB trống) và có một phiên khác (`/workspace/runs/rcr-context-reasoner-20261206/`) đang ghi cùng ổ. Lệnh xóa bản FAFA checkpoint trùng (`/workspace/runs/rcr-context-pairs-rtx4060-20261205/assets/fafa.pt`, 2,6 GB, SHA-256 `ce95da11…` khớp `checkpoints/fafa/tuned_recall_at1_step.pt` trên T9) bị chặn nên tôi không xóa. Upload từ Mac khoảng 0,5 MB/s, TRAIN+VAL canonical là 7,5 GB ảnh. Cache pilot phủ 4.952 ảnh; TRAIN+VAL canonical cần thêm khoảng 190 nghìn crop, global cho 22.684 ảnh và ROI cho ~5.000 ảnh tham chiếu.
- **Lệnh tái lập khi đủ dung lượng:** `tools/run.py build-cache --config configs/proposed.yaml --set cache.splits=[train,val] "cache.crop_sources=[{index: runs/rcr-siglip2-identity-pilot-20261205/crop-cache, detections: ../runs/rcr-context-science-20261205/pilot-input/cache/detections}]"`, sau đó `train`, `run --split val`. Grounding fallback cho train lấy `model.grounding_checkpoint` (sao chép `current-seed0/best.pt` vào `checkpoints/grounding/`).
- Launcher Modal và `tests/test_modal_tools.py` (file local, gitignore) thuộc kiến trúc cũ, cần viết lại trước khi dùng.

## Ablation A0–A5 với grounding đồng bộ trên D và FAFA

Chiến dịch `runs/rcr-synchronized-arms-20261206/` dùng seed 0 và 21 trên SigLIP 2 D và FAFA + Assigned FDA. Mỗi nền giữ tập query, thứ tự gallery, Top-500, matcher, ngưỡng ID và evaluator của archive tương ứng. Hai nền nhận đúng cùng lựa chọn crop tham chiếu theo query và seed. Từ A1, identity score, confidence và context dùng chung kết quả ghép đích của nền đó. [Giao thức](runs/rcr-synchronized-arms-20261206/protocol.json) · [Khóa DEV](runs/rcr-synchronized-arms-20261206/selection-lock.json)

| Arm | Can thiệp |
| --- | --- |
| A0 | Điểm nền archive, khớp từng thứ hạng. |
| A1 | Grounding mới và tính lại identity score cùng coverage. FAFA tính lại Assigned FDA và chuẩn hóa caption phụ thuộc coverage. |
| A2 | Cộng điểm confidence danh tính từ bộ hiệu chỉnh TRAIN. Confidence cũng làm gate cho context ở A3–A5. |
| A3 | Thêm hybrid context tính trung bình trên hai thứ tự của cùng cặp crop. |
| A4 | Đọc hybrid context theo đúng thứ tự hai Subject dự đoán. |
| A5 | Thêm residual học từ checkpoint đã khóa vào raw hybrid trước chuẩn hóa. |

DEV chọn hệ số confidence **0,48** và hệ số context **1,44** theo checkpoint score trung bình của hai seed và hai nền. A3–A5 chia sẻ confidence, mặt nạ evidence, tâm theo median unbound của từng query và scale IQR fit trên TRAIN. Khóa cấu hình trước khi replay CONFIRM 188 và VAL 325. Hai cohort này đã được dùng ở các chiến dịch trước. [Grid DEV](runs/rcr-synchronized-arms-20261206/dev-grid.json) · [Manifest](runs/rcr-synchronized-arms-20261206/manifest.json)

Full mAP (%) trung bình seed 0 và 21.

| Nền | Cohort | A0 | A1 | A2 | A3 | A4 | A5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | DEV 128 | 61,394 | 64,992 | 64,618 | 65,564 | 65,724 | 65,268 |
| D | CONFIRM 188 | 69,308 | 69,446 | 69,606 | 70,241 | 70,486 | 70,470 |
| D | VAL 325 | 63,285 | 64,287 | 64,349 | 64,646 | 64,552 | 64,664 |
| FAFA | DEV 128 | 70,993 | 73,121 | 74,399 | 75,347 | 75,121 | 74,905 |
| FAFA | CONFIRM 188 | 77,221 | 77,870 | 78,235 | 78,611 | 79,259 | 79,264 |
| FAFA | VAL 325 | 76,473 | 76,329 | 76,619 | 76,723 | 77,187 | 77,344 |

Các chênh lệch dưới đây tính theo điểm phần trăm. CI 95% dùng bootstrap ghép cặp theo cụm album, giữ cặp seed trên cùng truy vấn.

- **A1−A0** trên DEV đạt +3,598 Full mAP trên D [0,476 đến 7,901] và +2,128 trên FAFA [0,596 đến 3,249]. Trên FAFA CONFIRM, A1 đạt +0,649 [0,149 đến 1,273]. Đối chứng giữ điểm Assigned FDA và chuẩn hóa caption cũ đạt +0,724 trên DEV, +0,012 trên CONFIRM và +0,021 trên VAL 325. Trên FAFA VAL 325, A1 đạt −0,145 [−0,493 đến 0,819]. [D DEV](runs/rcr-synchronized-arms-20261206/paired-D-dev.json) · [FAFA DEV](runs/rcr-synchronized-arms-20261206/paired-FAFA-dev.json) · [FAFA CONFIRM](runs/rcr-synchronized-arms-20261206/paired-FAFA-confirm.json)
- **A2−A1** trên FAFA đạt +0,365 Full mAP [0,109 đến 0,720] ở CONFIRM và +0,290 [0,039 đến 0,899] ở VAL 325. Trên D, CI Full mAP chứa 0 ở cả hai cohort và hiệu ứng trên DEV là −0,374 [−0,924 đến −0,007]. [D DEV](runs/rcr-synchronized-arms-20261206/paired-D-dev.json) · [FAFA CONFIRM](runs/rcr-synchronized-arms-20261206/paired-FAFA-confirm.json) · [FAFA VAL](runs/rcr-synchronized-arms-20261206/paired-FAFA-extra.json)
- **A4−A3** trên FAFA đạt +0,649 và +0,464 Full mAP ở CONFIRM và VAL 325, cả hai CI chứa 0. ID-R@1 trên FAFA tăng +1,862 [0,284 đến 3,743] và +0,923 [0,118 đến 3,704] tương ứng. Trong RELATIONAL của VAL 325, Full mAP tăng +2,721 [0,313 đến 4,868] trên D và +3,312 [−0,387 đến 15,000] trên FAFA. [FAFA CONFIRM](runs/rcr-synchronized-arms-20261206/paired-FAFA-confirm.json) · [D VAL](runs/rcr-synchronized-arms-20261206/paired-D-extra.json) · [FAFA VAL](runs/rcr-synchronized-arms-20261206/paired-FAFA-extra.json)
- **A5−A2** trên VAL 325 tăng Full mAP +0,315 [0,032 đến 0,670] trên D và +0,725 [0,196 đến 1,937] trên FAFA. Same-ID AP của chênh lệch này có CI chứa 0 trên cả hai nền. **A5−A4** ở CONFIRM là −0,016 trên D và +0,005 trên FAFA. Ở VAL 325 mức tăng lần lượt là +0,112 và +0,157, với hiệu ứng gần 0 ở seed 21 trên cả hai nền. Lợi ích riêng của learned residual còn nhỏ và thay đổi theo cohort. [Toàn bộ chênh lệch ghép cặp](runs/rcr-synchronized-arms-20261206/paired-effects.csv)
- **A5−A0** đạt +1,162 [−1,070 đến 3,470] và +1,378 [0,207 đến 2,358] trên D ở CONFIRM và VAL 325. Cùng hai cohort, FAFA đạt +2,043 [0,731 đến 3,419] và +0,870 [0,207 đến 3,047]. Trong RELATIONAL của VAL 325, hiệu ứng này là +8,707 [1,257 đến 14,490] trên D và +5,318 [1,609 đến 23,542] trên FAFA. [D CONFIRM](runs/rcr-synchronized-arms-20261206/paired-D-confirm.json) · [FAFA CONFIRM](runs/rcr-synchronized-arms-20261206/paired-FAFA-confirm.json) · [D VAL](runs/rcr-synchronized-arms-20261206/paired-D-extra.json) · [FAFA VAL](runs/rcr-synchronized-arms-20261206/paired-FAFA-extra.json)

RTX 4060 tính lại các thành phần FAFA phụ thuộc assignment. Kiểm tra replay khớp 78 bảng thứ hạng, gồm sáu đối chứng FAFA chỉ cập nhật coverage và ID. Đối chiếu 72 lượt chấm A0–A5 bằng evaluator chuẩn, khớp A0 với archive và giữ CandidateRecall@500 trong từng cấu hình. Bộ kiểm thử CPU lõi đạt 173 pass và 15 skip CUDA. Lượt TEST chính thức bằng 0. Manifest chứa fingerprint của source, input, cache GPU, export, cấu hình hiệu lực và các artifact của từng lần chạy. [Kết quả theo arm](runs/rcr-synchronized-arms-20261206/arms.csv) · [Rankings](runs/rcr-synchronized-arms-20261206/benchmark/) · [Kiểm tra replay](runs/rcr-synchronized-arms-20261206/verification.json) · [Kiểm thử CPU](runs/rcr-synchronized-arms-20261206/tests-core.log) · [Manifest](runs/rcr-synchronized-arms-20261206/manifest.json)

## Grounding theo selector và Context Reasoner trên RTX 4060

Chiến dịch `runs/rcr-grounded-context-20261206/` giữ export, thứ tự query, gallery, Top-500, partial Hungarian và score nền của FAFA + Assigned FDA và D đã khóa. Grounding mới học xếp hạng crop theo mô tả từng Subject bằng cosine SigLIP 2 body/head, vị trí trong ảnh và residual chiếu text–crop 48 chiều. Bộ giải cho phép NULL riêng từng Subject và chỉ nhận hai crop khác nhau. Nhánh context nhận assignment mới, đọc hành động theo người và quan hệ trái/phải theo thứ tự hai Subject. [Giao thức](runs/rcr-grounded-context-20261206/protocol.json) · [Khóa DEV](runs/rcr-grounded-context-20261206/round1/selection-lock.json) · [Fingerprint GPU](runs/rcr-grounded-context-20261206/gpu-sources.sha256)

- **Grounding.** Dùng 1.523 query canonical TRAIN có cache crop, gồm 571 query hai Subject. Tách 299 query hiệu chỉnh theo album tham chiếu. Trên 30 DUAL DEV qua selector, exact ownership tăng từ **0/30 lên 22/30** ở hai seed. Trên 75 Full Positive tương ứng, correctly complete FAFA tăng **0→37 và 3→37**. Với RELATIONAL DEV, correctly complete FAFA tăng từ **0/152 lên 129/152 và 128/152**, exact ownership từ **0/32 và 1/32 lên 25/32 và 24/32**. Cả hai seed dùng cùng BPJDet crop cache đã xác minh. [Fit và cấu hình](runs/rcr-grounded-context-20261206/selector-fit.json) · [DEV seed 0](runs/rcr-grounded-context-20261206/grounding-FAFA-dev-0.json) · [DEV seed 21](runs/rcr-grounded-context-20261206/grounding-FAFA-dev-21.json)
- **Reasoner đã khóa.** Chuẩn bị 448 cặp câu cùng ảnh trên TRAIN có hash quyết định duyệt, gồm 120 pure swaps. Nhánh được DEV chọn học từ 98 pure swaps sau khi dành 22 cặp để hiệu chỉnh theo album. Dùng `λ = 0,96`, cửa sổ 500 và gate theo minimum identity similarity fit từ TRAIN. Trên FAFA DEV, Full mAP tăng **+3,125 điểm**, CI 95% theo cụm album từ −0,201 đến +5,116. DUAL tăng +4,023, RELATIONAL tăng +8,479, Full R@1 tăng +4,297 và ID-R@1 tăng +3,516 điểm. Với cùng evidence, Full mAP cao hơn đối chứng bỏ binding 1,215 điểm và đối chứng chỉ gate identity 1,081 điểm. Cả hai CI DEV chứa 0. [Fit GPU](runs/rcr-grounded-context-20261206/reasoner-fit.json) · [Grid DEV](runs/rcr-grounded-context-20261206/round1/dev-grid.json) · [CI FAFA](runs/rcr-grounded-context-20261206/round1/paired-FAFA-dev.json) · [CI D](runs/rcr-grounded-context-20261206/round1/paired-D-dev.json)

### Replay retrieval với điểm nền giữ cố định

Các số là mức tăng Full mAP theo điểm phần trăm, trung bình seed 0 và 21. Cả ba cấu hình dùng cùng FAFA + Assigned FDA và khớp từng thứ hạng context off của archive. Mỗi recipe khóa trên DEV trước replay. CONFIRM 188 và VAL 325 là các cohort đã được dùng trong chiến dịch trước. CandidateRecall@500 giữ nguyên lần lượt 99,032% và 99,846%.

| Recipe | DEV 128 | CONFIRM 188, CI 95% | VAL 325, CI 95% |
| --- | ---: | ---: | ---: |
| Reasoner với gate min similarity | +3,125 | +1,741 [0,817 đến 2,799] | +0,404 [−0,056 đến 1,525] |
| Thêm confidence của selector | +2,326 | +1,130 [0,348 đến 2,139] | +0,566 [0,096 đến 1,567] |
| Gate học độ đúng của hai link danh tính | +3,180 | +2,045 [0,799 đến 3,390] | +0,373 [−0,144 đến 1,505] |

- **Gate theo độ tin cậy của hai link.** Fit logistic trên TRAIN với nhãn ID từ head đã căn. AUC trên phần TRAIN tách theo album đạt 0,967 và 0,964. DEV khóa hệ số 1,5. CONFIRM đạt Full mAP **79,266%** từ **77,221%**, DUAL tăng **11,570**, RELATIONAL tăng **6,779**, Full R@1 tăng **1,330** và ID-R@1 tăng **3,723** điểm. Hiệu ứng Full mAP so với gate đơn thuần là +0,643 điểm, CI chứa 0. Đối chứng backbone D có Full mAP tăng +1,286 điểm trên CONFIRM. [Khóa và fit](runs/rcr-grounded-context-20261206/round3/selection-lock.json) · [CONFIRM FAFA](runs/rcr-grounded-context-20261206/round3/paired-FAFA-confirm.json) · [CONFIRM D](runs/rcr-grounded-context-20261206/round3/paired-D-confirm.json)
- **Ổn định trên VAL 325.** Gate confidence của selector dùng hai median posterior từ TRAIN để giảm hiệu chỉnh khi ownership không chắc. DUAL tăng **2,547**, RELATIONAL tăng **1,834**, ID-R@1 tăng **1,538** và Full R@1 tăng **0,154** điểm. Chênh lệch bound so với bỏ binding là **+0,687 điểm Full mAP**, CI 95% từ +0,047 đến +1,520. Phần tăng chung 0,566 điểm còn dưới ngưỡng 1 điểm của giao thức. Nhánh đọc người thứ ba xử lý 10 truy vấn VAL 325 và thêm 0,124 điểm so với chỉ confidence. DEV có 0 truy vấn qua parser của nhánh này, nên chỉ báo kết quả chẩn đoán. [Khóa confidence](runs/rcr-grounded-context-20261206/round2/selection-lock.json) · [VAL theo query](runs/rcr-grounded-context-20261206/round2/paired-FAFA-extra.json)
- **Ablation residual học.** Dùng cùng grounding, gate và hệ số như recipe đầu. So với hybrid định sẵn gồm appearance và hình học, residual học thêm +0,067 điểm Full mAP trên CONFIRM và +0,049 điểm trên VAL 325. Hiệu ứng chính hiện được xác nhận ở việc phục hồi evidence và đọc đúng vai. [CONFIRM](runs/rcr-grounded-context-20261206/round1/reader-ablation-FAFA-confirm.json) · [VAL](runs/rcr-grounded-context-20261206/round1/reader-ablation-FAFA-extra.json)
- **Giám sát thứ hạng ảnh từ hình học TRAIN.** Thêm 224 cặp ảnh trên 78 query cùng ID. Ảnh âm có head của hai ID ở chiều trái/phải ngược điều kiện rõ ràng ít nhất 6% chiều rộng. Giữ checkpoint khởi tạo, 80 update, lịch cặp câu và regularization giống đối chứng chỉ câu. Phần TRAIN hiệu chỉnh đạt 42/42 cặp ảnh ngay từ checkpoint đầu. Thêm loss ảnh tăng margin trung bình từ 2,704 lên 3,513 và từ 2,613 lên 3,354. DEV chọn lại checkpoint cũ. Full mAP DEV tốt nhất của nhánh thêm loss ảnh tăng 2,907 điểm, thấp hơn 3,125 điểm của checkpoint đầu. Tín hiệu trên VAL 325 khi giữ hệ số chung là +0,223 điểm so với checkpoint đầu, CI từ 0 đến +0,495. [Nguồn cặp ảnh](runs/rcr-grounded-context-20261206/mixed-inputs.json) · [Fit GPU](runs/rcr-grounded-context-20261206/mixed-fit.json) · [Khóa DEV](runs/rcr-grounded-context-20261206/round4/selection-lock.json) · [Ablation VAL](runs/rcr-grounded-context-20261206/round4/reader-ablation-FAFA-extra.json)

### Hai phép thử trên query VAL ngoài các pilot trước

- **Cặp câu verified trên cùng ảnh.** 112 query ngoài DEV 128, CONFIRM 188 và VAL 325, dùng BPJDet và ghép danh tính dự đoán của D. Trên **26 pure swaps không chứa quan hệ trái/phải**, reasoner đúng **20/26 và 21/26**, có đúng hai crop ở 25/26 và đúng cả identity lẫn ownership ở 18/26 mỗi seed. Đối chứng hoán vị trung bình hòa cả 26. Hiệu ứng tính tie là 0,5 đạt **+30,77 điểm** với CI 95% từ +20,00 đến +50,00 trên 8 cụm album. Che toàn bộ evidence cho tie. Hybrid cố định đúng 17/26 và 19/26. [Nhãn và hash quyết định](runs/rcr-grounded-context-20261206/fresh-text/labels.json) · [Kết quả và CI](runs/rcr-grounded-context-20261206/fresh-text/fresh-results.json)
- **Hai ảnh × hai chiều trái/phải.** Tạo 32 nhóm từ ảnh thật và xác định hai nhãn hướng mỗi ảnh bằng GT head. Mô hình dự đoán cả grounding và matching rồi chấm đủ bốn ô. Kết quả đúng toàn nhóm **30/32 và 28/32**, đủ match **31/32 và 30/32**, đúng cả identity lẫn ownership **25/32 và 24/32**. Đây là phép thử nghĩa của quan hệ trái/phải, dùng 71 ảnh và 10 album ảnh đích. [Nguồn và nhãn hình học](runs/rcr-grounded-context-20261206/direction/direction-labels.json) · [Bốn điểm mỗi nhóm](runs/rcr-grounded-context-20261206/direction/direction-results.json)

Hai phép thử dùng query ngoài cohort pilot và tiếp tục dùng bộ checkpoint nền từng được chọn trên VAL. Audit tìm được 54 query VAL ở các cụm album tách khỏi cohort đã mở. Cả 54 là INDIVIDUAL và ảnh tham chiếu nằm ngoài cache pilot. Do đó chưa có cohort hai Subject tách album để xác nhận retrieval toàn gallery. Lượt TEST chính thức của chiến dịch bằng 0. Gate học độ đúng của hai link có checkpoint score DEV cao nhất và được lưu làm recipe pilot đã khóa. Bộ kiểm thử CPU có 171 pass và 15 skip CUDA. [Kiểm thử](runs/rcr-grounded-context-20261206/tests-final.log) · [Replay evaluator](runs/rcr-grounded-context-20261206/benchmark-replay.log) · [Rankings và provenance](runs/rcr-grounded-context-20261206/benchmark/round3/) · [Manifest chiến dịch](runs/rcr-grounded-context-20261206/manifest.json)

## Oracle Ladder và audit supervision trên D và FAFA + Assigned FDA

Chiến dịch `runs/rcr-binding-audit-20261206/` replay seed 0 và 21 từ khóa D mở rộng và bản FAFA + Assigned FDA mạnh. Dùng cùng export, evaluator, checkpoint grounding, BPJDet-S, SigLIP 2, Top-500 và score nền đã khóa. D VAL 325 khớp toàn bộ thứ hạng archive, FAFA CONFIRM khớp toàn bộ thứ hạng và FAFA VAL 325 khớp tất cả metric. Phép reranking chẩn đoán giữ base score và coverage gate, fit calibration trên TRAIN rồi so λ 0,12 và 0,48. TEST không có lượt mới. [Báo cáo](runs/rcr-binding-audit-20261206/REPORT.vi.md) · [Replay](runs/rcr-binding-audit-20261206/replay.json) · [Fingerprint và cấu hình](runs/rcr-binding-audit-20261206/manifest.json)

- **Grounding là lỗi chính đối với complete support DUAL unary.** Trên 50 liên kết Full Positive của DEV, O0 đúng đủ **0/50 và 6/50**. Oracle grounding với matching khóa tăng lên **38/50 và 37/50**. Oracle matching với grounding gốc cho **0/50 và 7/50**. Oracle cả hai đầu đạt **39/50** mỗi seed. Giao complete support ở O0 bằng 0 trong mọi cohort của cả D và FAFA. Relax điều kiện một crop mà giữ yêu cầu đủ hai Subject vẫn cho giao 0. FAFA và D dùng cùng binary membership theo seed. RELATIONAL có 452/536 Full Positive đủ slot cấu trúc ở O2 và 0/536 qua parser unary. O3 **BLOCKED_DATA** vì annotation chỉ có GT head. [Oracle Ladder](runs/rcr-binding-audit-20261206/ladder-summary.json) · [Audit theo candidate](runs/rcr-binding-audit-20261206/support-D-dev-0.json)
- **N3 có tín hiệu cơ chế.** Trên năm pure swaps VAL đã mở với detector support, N3 O0 trên D có 4 ties và 1 sai. O1 đúng 3/5, O2 đúng 4/5 ở cả hai seed, N4 hòa cả năm với O2. Trên TRAIN canonical, N3 oracle đạt 30/35, gồm 16/18 ngoài cohort 480. Chênh N3−N4 ở λ 0,12 với chung calibration trên các cohort D là +0,0010 / 0 / −0,0005 điểm Full mAP. Hiệu ứng retrieval do explicit binding **INCONCLUSIVE**. [Binding theo seed](runs/rcr-binding-audit-20261206/opened-val-binding.json) · [TRAIN canonical](runs/rcr-binding-audit-20261206/canonical-native-train.json) · [CI retrieval](runs/rcr-binding-audit-20261206/paired-retrieval.json)
- **Can thiệp nhỏ FAIL.** Ghép hai selector số ít vào hai detection được support bằng logits công khai giúp complete DUAL từ 0→19 và 6→25 ở DEV. Correctly complete chỉ từ 0→7 và 6→7. Sau cập nhật riêng coverage và điểm identity trên pool cố định, checkpoint score context off giảm 0,448 điểm trung bình với CI [−0,776, +0,023]. ID-R@1 seed 21 mất 2,344 điểm. Giữ D gốc và ưu tiên cải thiện khả năng phân biệt selector trước lần học reader tiếp theo. [Khóa trial](runs/rcr-binding-audit-20261206/grounding-trial-lock.json) · [Kết quả](runs/rcr-binding-audit-20261206/grounding-trial.json)
- **Thiếu nhãn ảnh âm có provenance.** Cả 842 context pairs TRAIN verified nối được đúng hash người duyệt. Có 60 pure swaps qua parser và 52 có thể căn ID với BPJDet canonical. Catalog Full Positive có 18.857 ảnh cùng ID bỏ chọn trong 842 query, còn phiếu không lưu quyết định âm hoặc xác nhận duyệt hết từng ảnh. Nối exact condition/selector/ID cho 0 image negatives và 0 nhóm 2×2. Main R1/R2/R3, scene, loss ablation, learned transfer và independent confirmation đều **BLOCKED_DATA**. Queue tối giản có 17 ô, gồm 7 ảnh TRAIN ưu tiên và 10 ô chéo của 5 nhóm 2×2. Có 8 album ứng viên context-held-out theo chiến dịch, 0 fully held-out đã xác nhận. [Audit nhãn](runs/rcr-binding-audit-20261206/supervision.json) · [Duyệt ảnh](runs/rcr-binding-audit-20261206/annotations/review.html) · [CSV](runs/rcr-binding-audit-20261206/annotations/review-template.csv) · [Tái lập](runs/rcr-binding-audit-20261206/REPLAY.md)

## Pilot kiểm chứng native binding và learned reader trên RTX 4060

Ngày 2026-12-06. Chạy P0 và P1 đủ seed 0/21 trên nền D đã khóa, rồi microfit P2 trên TRAIN oracle. Lượt trên TEST và lượt train Stage A canonical đều bằng 0. Các pilot bên dưới là nguồn đối chiếu. [Đặc tả của chiến dịch](runs/rcr-bound-reader-20261206/protocol.md) · [Báo cáo tiếng Việt](runs/rcr-bound-reader-20261206/REPORT.vi.md) · [Manifest](runs/rcr-bound-reader-20261206/manifest.json)

- **P0.** Replay D giữ đúng score, gallery và ranking. Trên 14 cặp đảo thuần DEV, E2 và order-only giảm từ 100% về 50% sau đổi tên và đảo thứ tự slot đồng bộ ở cả hai seed. E4 giữ raw H và đạt 64,3% / 78,6%, CI 95% [41,7%, 91,7%]. Kiểm hoán vị detection và visual-null cho cả hai view. Nhãn xếp cặp ảnh âm cùng danh tính đã xác minh và nhóm 2×2 đủ nhãn đều có số lượng 0. [Audit dữ liệu](runs/rcr-bound-reader-20261206/p0-provenance.json) · [Đối chứng shortcut](runs/rcr-bound-reader-20261206/p0-shortcut-metrics.json)
- **P1.** N3 native bound đạt 4/5 trên VAL oracle đã mở, so với 5 ties ở N1/N2/N4. N3 dùng assignment dự đoán trên cùng nhóm có 4 ties do fallback và 1 sai. Trên DEV, 3/3 cặp DUAL unary đã duyệt bị gán nhiều crop cùng một slot ở cả hai seed. Cùng `λ = 0,12`, N3−N0 Full mAP trung bình lần lượt +0,053, +0,146 và −0,025 điểm trên DEV 128, CONFIRM 188 và VAL 325. CI lần lượt [+0,009, +0,150], [+0,041, +0,229] và [−0,345, +0,114]. VAL 325 có +0,077 / −0,127 theo seed. Các đối chứng bỏ binding cho gain cùng độ lớn. Khóa triển khai DEV chọn `λ = 0,48` cho cả bốn arm. [Binding](runs/rcr-bound-reader-20261206/p1-binding-metrics.json) · [Effect và CI](runs/rcr-bound-reader-20261206/p1-retrieval-effects.json) · [Khóa DEV](runs/rcr-bound-reader-20261206/p1-dev-selection.json)
- **P2/P3.** R2 microfit `L_bind` riêng trên 17 nhóm TRAIN oracle ở 11 cụm đi từ 14/17 lên 17/17 ở cả hai seed. BF16 hữu hạn, 300 update mỗi seed, `ε = 0,1`. Main R1/R2/R3 hai loss, ablation loss, xác nhận 2×2 và transfer FAFA **BLOCKED_DATA**. Không promote reader theo microfit. N3 giữ làm đối chứng native, FAFA lấy đúng bản Assigned FDA mạnh đã khóa. [Microfit](runs/rcr-bound-reader-20261206/gpu/microfit.json) · [Xác minh thứ hạng](runs/rcr-bound-reader-20261206/verification.json) · [Patch](runs/rcr-bound-reader-20261206/implementation.patch)
- **Dữ liệu cần bổ sung.** Queue có 122 mục và 148 nhãn pending. Bảy mục TRAIN có cả hai ảnh đủ support ở cả hai seed để ưu tiên duyệt `L_img`. Tập hiện có 0 cặp query–Full Positive DUAL có đủ hai slot dự đoán ở cả hai seed. Endpoint chính cần thêm cặp đảo vai với assignment hợp lệ, và cohort độc lập cần provenance ngoài các VAL đã mở. [Duyệt ảnh và câu](runs/rcr-bound-reader-20261206/annotations/review.html) · [Phiếu CSV](runs/rcr-bound-reader-20261206/annotations/review-template.csv)

## Pilot Subject-Bound Context Reasoner trên RTX 4060

### Thiết kế và nguồn dữ liệu

Đã chạy factorial E0–E4, cộng mốc ROI 2×3 của schema 7, với seed 0 và 21. E1/E2 dùng CLS readout của snapshot v12 với adapter SigLIP 2 cho ảnh tham chiếu và ảnh đích. Worktree schema 7 hiện tại gộp token theo mask. E3/E4 dùng token của từng lần nhắc Subject để đọc crop đã ghép và scene, chấm action theo người và relation theo thứ tự hai lần nhắc. Cặp thiếu một đầu mút bị mask. Mẫu số action gồm toàn bộ thành viên đã được grounding, kể cả thành viên về NULL. Text của cặp đảo thuần giống nhau sau chuẩn hoá. [Giao thức đăng ký trước](scripts/experiments/subject_bound/protocol.json) · [Mô-đun reasoner](src/rcr/proposed/nn/subject_bound.py) · [Subject Pointer](src/rcr/proposed/nn/pointers.py)

- **Nền D.** Dùng hai projection crop 768→256 của pilot supervised contrastive và khóa mới nhất fit calibration trên 480 TRAIN. Giữ hẳn trọng số identity, coverage và native SigLIP 2 caption cosine, cùng coarse, Top-500 và assignment của từng seed. Replay khớp toàn bộ chỉ số DEV trong khóa và toàn bộ coarse/final rankings trên 325 VAL. Stage B chỉ nhận tensor đã đóng băng từ artifact và tối ưu reasoner. Các kết quả dưới đây dùng checkpoint D của pilot. [Khóa D](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/lock.json) · [Replay VAL seed 0](runs/rcr-subject-bound-20261205/remote/D-0-extra/base.json) · [Replay VAL seed 21](runs/rcr-subject-bound-20261205/remote/D-21-extra/base.json)
- **Đầu vào.** Dùng SigLIP 2 revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` và BPJDet cache `9a52fa35fcbc99c9684327c69c2e9c7b8d2b125a6dc0e5a853d7981c936f2f1d`. Kiểm SHA-256 của 26 shard crop, thứ tự 26.540 body và 24.822 head hợp lệ. ROIAlign 4×4 đọc patch gốc 16×16. Scene 8×8, mask, head validity và tọa độ khớp chính xác cho cả 4.952 ảnh. Crop dùng đủ 16 token từ cache pilot, nơi padding trong crop đã đi qua SigLIP 2. ROI dùng trọng số diện tích hợp lệ. Khác biệt tiền xử lý này thuộc phép so sánh hai nguồn đặc trưng. [Xác minh cache](runs/rcr-subject-bound-20261205/remote/cache-verification.json) · [Provenance crop gốc](runs/rcr-siglip2-identity-pilot-20261205/input-verification.json)
- **So sánh.** E1–E4 có cùng lịch batch và checksum từng lượt lấy mẫu trong mỗi seed, 79 optimizer updates, AdamW BF16 tất định, bốn epoch, nhiệt độ 0,12 và hệ số binding bằng 1. Có 17.690 lượt cặp ảnh và 883 lượt cặp câu ở seed 0, 17.483 và 904 ở seed 21. Dùng raw `H` cho cả hai softplus. Chuẩn hóa bằng mean và population std trên logit TRAIN có coverage, sàn std 0,05. Factorial dùng chung `λ = 0,12` trong `S_base + λ × C × tanh((H−μ)/σ)`. Checkpoint epoch 4 và lựa chọn triển khai theo checkpoint score được khóa trên DEV trước replay VAL. [Lịch seed 0](runs/rcr-subject-bound-20261205/remote/D-E4-0/history.json) · [Lịch seed 21](runs/rcr-subject-bound-20261205/remote/D-E4-21/history.json) · [Khóa DEV và grid](runs/rcr-subject-bound-20261205/remote/selection-lock.json)

| Cohort | Truy vấn | INDIVIDUAL | GROUP | DUAL | RELATIONAL | Album tham gia | Cụm album |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 480 | 120 | 120 | 120 | 120 | 287 | 195 |
| DEV | 128 | 32 | 32 | 32 | 32 | 87 | 29 |
| CONFIRM đã mở | 188 | 128 | 16 | 18 | 26 | 157 | 87 |
| VAL bổ sung đã mở | 325 | 194 | 47 | 42 | 42 | 157 | 40 |

Cụm lấy theo thành phần liên thông từ album của ảnh tham chiếu, đích gốc và toàn bộ Full Positive. Cả hai cohort VAL đều dùng để chẩn đoán. 323/325 truy vấn VAL bổ sung có ít nhất một album ảnh tham chiếu, ảnh đích hoặc Full Positive đã xuất hiện trong TRAIN, DEV hoặc CONFIRM. TRAIN dùng gallery 3.053 ảnh, các cohort VAL dùng cùng gallery theo thứ tự 1.899 ảnh. Số lượt chấm TEST và train canonical trong chiến dịch là 0. [Kiểm tra album](runs/rcr-subject-bound-20261205/album-audit.json)

### Factorial và lựa chọn DEV

Full mAP theo thứ tự seed 0 / 21. E0 là baseline đã khóa.

| Arm | DEV | CONFIRM 188 | VAL 325 |
| --- | ---: | ---: | ---: |
| E0 | 61,452 / 61,336 | 69,798 / 68,819 | 62,982 / 63,588 |
| E1 · ROI + CLS | 61,685 / 61,653 | 69,839 / 68,979 | 63,252 / 63,824 |
| E2 · Crop + CLS | 61,676 / 61,625 | 69,844 / 68,960 | 63,434 / 63,976 |
| E3 · ROI + Subject-Bound | 60,888 / 61,978 | 69,320 / 69,420 | 63,400 / 64,392 |
| E4 · Crop + Subject-Bound | 61,007 / 62,128 | 69,450 / 69,346 | 63,333 / 64,106 |

Hiệu ứng Full mAP tính theo điểm phần trăm, lấy trung bình hai seed, CI 95% ghép cặp với 8.000 lượt bootstrap theo cụm album.

| Hiệu ứng | DEV | CONFIRM 188 | VAL 325 |
| --- | ---: | ---: | ---: |
| E2 − E1 | −0,018 [−0,034; +0,001] | −0,007 [−0,035; +0,010] | +0,166 [+0,002; +0,612] |
| E3 − E1 | −0,236 [−0,945; +0,269] | −0,039 [−0,485; +0,413] | +0,358 [+0,066; +0,678] |
| E4 − E2 | −0,083 [−0,768; +0,789] | −0,004 [−0,565; +0,573] | +0,015 [−0,599; +0,286] |
| E4 − E3 | +0,135 [−0,267; +0,950] | +0,028 [−0,588; +0,754] | −0,176 [−0,555; −0,041] |
| E4 − E0 | +0,174 [−0,578; +1,115] | +0,090 [−0,472; +0,686] | +0,434 [−0,191; +0,715] |
| (E4 − E3) − (E2 − E1) | +0,153 [−0,252; +0,961] | +0,035 [−0,585; +0,763] | −0,343 [−0,962; −0,134] |

Crop có lợi cho CLS trên VAL 325 và làm giảm Full mAP của Subject-Bound trên chính tập này. Trên DEV, hiệu ứng E4 − E0 đổi chiều từ −0,445 đến +0,792 điểm giữa hai seed. Trên CONFIRM hai seed lần lượt −0,348 và +0,528. Với E4 trên VAL 325, Full mAP theo case là 65,435% INDIVIDUAL, 62,460% GROUP, 59,092% DUAL và 61,831% RELATIONAL. So với E0, DUAL giảm 0,597 điểm và RELATIONAL thay đổi −0,019 điểm. E4 có checkpoint score 62,962%, macro Full mAP 62,205%, Full R@1 55,692%, ID-R@1 85,385% và CandidateRecall@500 99,462%. Seed 0 sửa hai top-1 và làm sai một, seed 21 sửa năm và làm sai hai. [DEV](runs/rcr-subject-bound-20261205/remote/dev-factorial.json) · [CONFIRM](runs/rcr-subject-bound-20261205/remote/confirm-factorial.json) · [VAL bổ sung](runs/rcr-subject-bound-20261205/remote/extra-factorial.json)

DEV chọn E2 ở `λ = 0,48` cho replay triển khai, đạt 62,795% checkpoint score và 83,594% ID-R@1. So với E0, công thức đã khóa tăng Full mAP +0,444 điểm [−0,084; +0,981] trên CONFIRM và +1,437 điểm [+0,645; +2,542] trên VAL 325. Trên VAL 325, Full R@1 tăng +1,846 điểm và ID-R@1 tăng +0,615 điểm. Mốc schema 7 ROI 2×3 ở DEV đạt 61,215% và 61,550% Full mAP. Mốc này được huấn luyện lại với ngân sách và text của pilot. E4 dừng ở kiểm định factorial và diagnostics theo gate DEV. Vì vậy hai loss được đánh giá chung trong factorial, đóng góp riêng của từng loss vẫn chưa xác định. [Replay E2 trên CONFIRM](runs/rcr-subject-bound-20261205/remote/confirm-deployment-paired.json) · [Replay E2 trên VAL 325](runs/rcr-subject-bound-20261205/remote/extra-deployment-paired.json)

### Cosine, kiểm chứng vai và định danh

- **So với cosine.** Trên 122 truy vấn DEV có cặp cùng danh tính và coverage, raw `H` E4 xếp đúng 52,714% và 55,419% cặp, native global cosine đạt 91,122% và 91,291% trên chính support này. Trên VAL 325, các trung bình là 59,825% và 94,097%. Same-ID AP trong shortlist có coverage trên VAL 325 tăng từ 69,913% lên 70,290% với E4. S0 tắt cosine cả ở coarse lẫn fine, giữ trọng số phi ngữ nghĩa đã khóa, đạt Full mAP trung bình 13,378% DEV, 19,421% CONFIRM và 7,982% VAL 325. [S0 DEV seed 0](runs/rcr-subject-bound-20261205/remote/D-0-dev/S0.json) · [H và cosine seed 0](runs/rcr-subject-bound-20261205/remote/D-E4-0/extra-metrics.json) · [H và cosine seed 21](runs/rcr-subject-bound-20261205/remote/D-E4-21/extra-metrics.json)
- **Local Crop Cosine.** Giới hạn ở INDIVIDUAL có một Subject và một ID, dùng toàn bộ điều kiện đã duyệt với crop được assignment chọn. S2 nhận global body embedding và cùng câu chuẩn hóa, S3 nhận body patches và scene. Trên 194 truy vấn VAL bổ sung, Full mAP trung bình S1/S2/S3 là 64,819% / 64,926% / 65,435%. S3 − S2 đạt +0,509 điểm [−0,257; +1,104]. S3 sửa được một và ba trường hợp top-1 cả hai đối chứng cosine đều sai qua hai seed. So với S1, số sửa đúng là một và bốn, số đang đúng bị làm sai là không và hai. Trên 32 INDIVIDUAL DEV, hiệu ứng S3 đổi chiều theo seed. [CI ghép cặp cho S1–S3](runs/rcr-subject-bound-20261205/cosine-paired.json) · [Chẩn đoán seed 0](runs/rcr-subject-bound-20261205/remote/D-E4-0/extra-diagnostics.json) · [Chẩn đoán seed 21](runs/rcr-subject-bound-20261205/remote/D-E4-21/extra-diagnostics.json)
- **Cặp câu cùng ảnh.** Catalog có 69/164 cặp pure/rewrite ở TRAIN, 14/46 ở DEV, 10/32 ở CONFIRM và 21/60 ở VAL 325. Trong các cặp pure có coverage, E4 đúng 9/14 và 11/14 ở DEV, 6/9 và 3/9 ở CONFIRM, 8/21 và 12/21 ở VAL 325, với 0 ties. E2 đúng lần lượt 14/14, 9/9 và 20/21 ở cả hai seed, giữ nguyên số đúng khi đặt toàn bộ đặc trưng ảnh và geometry tham chiếu lẫn đích về 0. Đối chứng chỉ dùng chuỗi slot học trên TRAIN đạt 14/14 DEV và 21/21 VAL 325. Cosine toàn ảnh với text đã ẩn danh hòa toàn bộ cặp pure. So với cosine dùng câu gốc trên 21 cặp pure VAL 325, E4 sửa 7 và 9 lựa chọn sai, đồng thời làm sai 4 và 2 lựa chọn đang đúng. Đây là so sánh hai câu trên cùng ảnh. Độ đúng pure của E2 chịu ảnh hưởng rõ của dấu hiệu thứ tự Subject. Replay cuối dùng lại 183 vector câu đúng đã cache, xác minh số đúng, số ties và lỗi sửa/hỏng của toàn bộ 366 lượt cặp qua hai seed. [Che ảnh và đổi tên](runs/rcr-subject-bound-20261205/remote/visual-probes.json) · [Đối chứng chỉ dùng thứ tự slot](runs/rcr-subject-bound-20261205/slot-order-shortcut.json) · [Replay native](runs/rcr-subject-bound-20261205/remote/native-archive-verification.json)
- **Quan hệ có hướng và 2×2.** Trên VAL 325, E4 đúng 5/14 và 8/14 cặp pure thuộc RELATIONAL. Trên CONFIRM là 5/8 và 2/8. Can thiệp appearance-only và toàn bộ binding trên assignment dự đoán có rất ít cặp với đủ hai nhóm cùng kích thước để hoán đổi, nên đọc cùng chẩn đoán oracle. Có 0 nhóm 2×2 đủ bốn nhãn đã duyệt trong từng cohort. Image, Text và Group Accuracy vì vậy mang giá trị trống trong báo cáo. [Phép đo VAL 325](runs/rcr-subject-bound-20261205/remote/D-E4-0/extra-diagnostics.json)
- **Matching.** Trên Top-500 của D ở VAL 325, precision là 12,003% / 11,759%, recall 88,605% / 90,201% và Full Assignment Accuracy 31,493% / 29,526% trên các ảnh có ít nhất một cạnh ghép quan sát được. Mẫu số precision gồm toàn bộ cạnh dự đoán trong shortlist, kể cả ảnh sai danh tính. Các phân vị coverage, số NULL, lỗi ID và lỗi điều kiện ở top-1, cùng kết quả oracle và tập dự đoán khớp annotation được lưu theo seed. [Seed 0](runs/rcr-subject-bound-20261205/remote/D-E4-0/extra-diagnostics.json) · [Seed 21](runs/rcr-subject-bound-20261205/remote/D-E4-21/extra-diagnostics.json)
- **Oracle.** Khi cả hai Subject có đủ detector slot mang ID xác minh, đổi toàn bộ appearance và geometry làm logit đi đúng hướng trên 6/7 và 5/7 cặp pure của CONFIRM, 10/18 ở mỗi seed trên VAL 325. Hoán đổi riêng appearance trên VAL 325 đi đúng hướng 11/18 và 10/18. Che ảnh và geometry với oracle đầy đủ cho ties trên toàn bộ cặp đủ điều kiện. Trên 25.061 và 25.002 so sánh ảnh cùng ID của VAL 325, riêng H đạt 55,729% và 54,102% với oracle, so với 58,126% và 58,581% với assignment dự đoán trên cùng các cặp. Sửa assignment giúp chẩn đoán liên kết vai nhưng kết quả này chưa quy được hạn chế của H cho matching. [Can thiệp oracle](runs/rcr-subject-bound-20261205/remote/oracle-probe.json)
- **Same-ID AP toàn gallery.** Trên VAL 325, lọc cùng ID trong thứ hạng đầy đủ cho 69,564% ở E0, 69,920% ở E2, 70,063% ở E3 và 69,960% ở E4. E2 dùng `λ=0,48` đạt 70,643%. Báo cáo giữ cả số đo toàn gallery và số đo chỉ trên shortlist có coverage. [Same-ID AP toàn gallery](runs/rcr-subject-bound-20261205/same-id-full.json)

### Đối chứng FAFA + Assigned FDA

Dùng chính khóa Assigned FDA mạnh nhất với checkpoint và native caption cosine của từng seed. Replay bốn luồng CPU khớp từng thứ hạng CONFIRM và toàn bộ chỉ số đã lưu của VAL 325. E2 và E4 học lại trên các assignment FAFA cố định với cùng kiến trúc, SigLIP 2 crop, text, loss và lịch bốn epoch. Mỗi cặp context off/on dùng cùng shortlist, assignment, coverage và trọng số nền. [Khóa archive](runs/rcr-siglip2-pilot-20261205/locked-confirmation.json) · [Replay bốn luồng](runs/rcr-subject-bound-20261205/remote/fafa-replay-4threads.log) · [Khóa FAFA Stage B](runs/rcr-subject-bound-20261205/remote/fafa-lock.json)

Full mAP trung bình hai seed và chênh lệch so với context off trên cùng backbone ở `λ=0,12`.

| Backbone | Reasoner | CONFIRM 188 | Δ Full mAP [CI 95%] | VAL 325 | Δ Full mAP [CI 95%] |
| --- | --- | ---: | ---: | ---: | ---: |
| SigLIP 2 D | Off | 69,308% | — | 63,285% | — |
| SigLIP 2 D | E2 | 69,402% | +0,094 [−0,033; +0,227] | 63,705% | +0,419 [+0,205; +0,737] |
| SigLIP 2 D | E4 | 69,398% | +0,090 [−0,472; +0,686] | 63,719% | +0,434 [−0,191; +0,715] |
| FAFA + Assigned FDA | Off | 77,221% | — | 76,473% | — |
| FAFA + Assigned FDA | E2 | 77,079% | −0,142 [−0,601; +0,328] | 76,329% | −0,144 [−0,352; +0,091] |
| FAFA + Assigned FDA | E4 | 77,152% | −0,068 [−0,776; +0,511] | 76,068% | −0,405 [−0,908; −0,086] |

E4 trên FAFA VAL 325 thay đổi −0,502 và −0,308 điểm ở hai seed. Same-ID AP có coverage thay đổi −0,282 điểm [−0,815; +0,076]. Seed 0 sửa một top-1 và làm sai bốn, seed 21 sửa hai và làm sai ba. Trên shortlist FAFA, precision ghép là 7,869% / 8,261%, recall 90,900% / 91,358% và Full Assignment Accuracy 24,058% / 22,395%. Các arm FAFA thực hiện 80 updates mỗi seed do số truy vấn TRAIN còn coverage khác với D. E4 trên FAFA chạy được với chỉ SigLIP 2 trong reasoner. Kết quả giữ riêng theo nền chưa xác nhận lợi ích truy hồi trên đối chứng mạnh. Chênh lệch giữa hai nền đi cùng khác biệt về shortlist, assignment và phân phối điểm. [DEV](runs/rcr-subject-bound-20261205/remote/dev-backbone-transfer.json) · [CONFIRM](runs/rcr-subject-bound-20261205/remote/confirm-backbone-transfer.json) · [VAL 325](runs/rcr-subject-bound-20261205/remote/extra-backbone-transfer.json) · [Matching FAFA](runs/rcr-subject-bound-20261205/fafa-matching-audit.json)

### Hiệu năng và kiểm thử

SigLIP 2 frozen vision có 92.930.304 tham số và text có 282.303.744 tham số. CLS adapter có 3.231.509 tham số trainable, còn Subject-Bound có 1.647.362. Cả hai dùng chiều 256 và bốn attention heads, vì vậy so sánh kiến trúc có chênh lệch capacity và cách sử dụng ảnh tham chiếu. E4 Stage B mất 29,45 và 25,84 giây cho hai seed D, peak allocated 1.121,7 và 1.125,3 MiB VRAM. Chấm DEV gồm evaluator mất 10,52 và 11,22 giây. E2 mất 32,09 và 33,42 giây train và 13,22 và 14,16 giây chấm DEV. ROI 4×4 chiếm 622,44 MiB và dựng trong 48,35 giây từ cache patch. Bốn cache text mới cộng 59,05 MiB, thời gian chuẩn bị và kiểm tra khoảng 16,5 giây. Ảnh, head và body SigLIP 2 dùng cache vision từ pilot trước. [Cache](runs/rcr-subject-bound-20261205/remote/cache-verification.json) · [Tham số hai tower](runs/rcr-subject-bound-20261205/remote/visual-probes.json) · [Thời gian seed 0](runs/rcr-subject-bound-20261205/remote/D-E4-0/history.json) · [Thời gian seed 21](runs/rcr-subject-bound-20261205/remote/D-E4-21/history.json)

CPU core suite có 167 pass và 15 skip CUDA. Lượt chạy toàn bộ local có ba failure đã được ghi trong bàn giao Modal, liên quan đường dẫn scene cũ và helper tokenizer cũ. Cả ba tái hiện với source trước pilot này. RTX 4060 có 5 pass ở suite Subject-Bound. Smoke cả bốn arm kiểm gradient BF16, context-off và thứ hạng khi đổi chunk từ 64 sang 19. E4 giữ nguyên H và ranking khi đổi tên Subject trên 48 lượt truy vấn qua ba cohort và hai seed, với prompt native quy về thứ tự slot chuẩn. Replay trên T9 kiểm 16 frozen artifact và tái tạo đúng 44 bảng thứ hạng cùng toàn bộ chỉ số evaluator. Chênh lệch điểm lớn nhất khi tính lại `tanh` giữa hai runtime là `4,77e−7`, với 0 vị trí đổi hạng. [CPU core](runs/rcr-subject-bound-20261205/cpu-core-tests.log) · [Đối chiếu Modal trước pilot](runs/rcr-subject-bound-20261205/modal-pre-existing-check.log) · [GPU](runs/rcr-subject-bound-20261205/remote/gpu-tests-verified.log) · [Smoke](runs/rcr-subject-bound-20261205/remote/smoke.log) · [Replay trên T9](runs/rcr-subject-bound-20261205/local-verification.json)

### Quyết định nghiên cứu và kế hoạch canonical

Giữ SigLIP 2-only làm hướng nghiên cứu và FAFA + Assigned FDA làm đối chứng triển khai. E2 là recipe xếp hạng được DEV chọn trong pilot D. Độ nhạy của E4 khi hoán đổi visual binding trên assignment oracle xác nhận đường truyền từ người sang điểm, còn độ đúng hành động và quan hệ vẫn hạn chế. Những kết quả có thể đưa vào phần ablation hoặc phân tích lỗi của SIGIR gồm factorial ghép cặp, khác biệt crop phụ thuộc kiến trúc, và shortcut thứ tự tái hiện với CLS đã che ảnh. Tuyên bố method mới cải thiện referential reasoning cần thêm một phép kiểm độc lập.

1. Khóa một cohort VAL mới theo album ở cả ảnh tham chiếu, đích và Full Positive. Cân bằng thứ tự Subject ở câu đúng và sai, giữ đủ bốn nhãn được duyệt cho từng nhóm 2×2 và phân tầng theo khả năng quan sát đủ người của detector.
2. Giữ Subject Pointer và một lần đọc person evidence chia sẻ. Dùng action compatibility làm cấu hình tối giản để sàng lọc. Giữ head quan hệ có hướng nếu nó tăng đúng hướng trên các cặp đủ nhãn, đồng thời tăng Same-ID AP và checkpoint score trên cùng nền.
3. Khi có tín hiệu qua gate, chạy Stage A canonical trên TRAIN với grounding loss, identity loss, alignment, mining và sampling hiện tại. Thay đầu vào FAFA bằng global body/head SigLIP 2 và hai projection nhẹ dùng chung giữa query và target. Dùng native cosine trong baseline và khóa shortlist trước khi học Stage B. Kiểm loss riêng và hiệu ứng trên cả D lẫn FAFA trước khi khóa recipe canonical cho TEST.

Artifact, bản mã đã chạy và patch được lưu trong thư mục riêng của pilot. `AGENTS.md` ghi rõ các bước thường lệ có thể đảo ngược trong pilot đã được duyệt dùng lại quyền sẵn có. [Manifest](runs/rcr-subject-bound-20261205/manifest.json) · [Snapshot source](runs/rcr-subject-bound-20261205/source-snapshot.tgz) · [Patch](runs/rcr-subject-bound-20261205/subject-bound.patch) · [Chính sách](AGENTS.md)

## Tiếp quản dự án

Worktree `main` trên commit nền `3c0fc8d692f6afba086a77b1f9de7e424fa58145` chứa kiến trúc `siglip2-subject-aligned`, score schema 7. Luồng hiện tại dùng BPJDet-S, SigLIP 2 đóng băng cho grounding và scene ROI, FAFA FDA ở Top-500, ghép người bằng partial Hungarian và NULL, rồi xếp hạng với coverage và residual context. Warm-up học grounding và identity. Giai đoạn context dùng lại shortlist, assignment và coverage đã đóng băng. Pilot A–D nằm trong thư mục run riêng. Khi sang máy khác, chuyển cả patch worktree, các file local, và artifact cần dùng cùng commit nền. [Phương pháp](docs/proposed_method.md) · [Bàn giao source và vận hành](docs/operations_handoff.md#bàn-giao-đúng-source-cho-máy-mới)

### Kết quả và quyết định đang giữ

- **Giữ FAFA.** Pilot A–D đã hoàn tất trên RTX 4060 với seed 0 và 21, mỗi nhánh có một lượt khởi tạo và năm lượt tối ưu trên DEV. Sau CONFIRM 188 truy vấn VAL, đã mở rộng calibration từ 96 lên 480 truy vấn TRAIN rồi chấm 325 truy vấn VAL bổ sung. D (hai projection SigLIP 2 học trên TRAIN) giúp ID-R@1 tăng 10,462 điểm phần trăm so với cosine trực tiếp C. Trên tập mở rộng, D vẫn giảm 2,308 điểm ID-R@1 và 2,722 điểm Full mAP so với A (FAFA + Assigned FDA + native cosine). Cận dưới CI ghép cặp theo album của D vượt mức suy giảm chấp nhận ở cả năm chỉ số quyết định. DUAL giảm 5,670 điểm Full mAP và RELATIONAL giảm 4,310 điểm với CI rộng. Có 213/325 truy vấn chia sẻ album tham chiếu với DEV. [Pilot A–D](#pilot-thay-fafa-bằng-siglip-2-trên-rtx-4060) · [Kết quả mở rộng và CI](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/metrics.json)
- **Định danh là lỗi nổi bật của cosine SigLIP 2 trực tiếp.** Trong tập mở rộng, C mất 12,769 điểm ID-R@1 và 11,175 điểm Full Assignment Accuracy so với A. Trên ảnh đủ danh tính trong pool chung, C vẫn đạt 76,793% AP điều kiện so với 71,022% của A. Tắt riêng Assigned FDA trong A, giữ assignment và shortlist, giảm 0,784 điểm Full mAP. Công thức FAFA + Assigned FDA đã khóa của pilot trước đạt 76,473% Full mAP trên cùng 325 truy vấn và gallery, cao hơn D 13,188 điểm. [Đối chứng FDA và định danh](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/metrics.json) · [Replay đối chứng FAFA](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/archive-reference.json)
- **Hợp nhất thứ hạng cải thiện Full mAP trên tập con TEST.** Trên 384 truy vấn và 2.048 ảnh đã mở, công thức đã khóa giữ Top-500 của v12 + cosine rồi cộng `0,96 × 10/(10 + r_mới)`. Full mAP tăng từ 73,812% lên 78,065%, chênh lệch +4,253 điểm với CI 95% [+2,319, +6,567]. Thứ hạng bổ sung dùng Assigned FDA, cosine caption và điểm danh tính. Nền dùng chung giữ `H` v12. [Pilot TEST và khóa](#kết-quả-pilot-test-độc-lập) · [Số liệu ghép cặp](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/independent-test-paired.json)
- **Đóng góp của Context Reasoner phụ thuộc cấu hình.** Bật riêng `H` v12 trong công thức hợp nhất tăng 0,451 điểm Full mAP trên CONFIRM đã mở, CI [+0,009, +1,011]. Bật `H` schema 7 ở `tau_bg = 0` giảm 1,419 điểm trên DEV, CI [−7,002, +1,972]. Pilot câu viết lại cho tín hiệu giám sát câu nhưng hiệu ứng retrieval chưa ổn định. Pilot A–D đặt context weight bằng 0. [Ablation](#đóng-góp-của-context-reasoner) · [Pilot câu viết lại](#pilot-giám-sát-h-bằng-câu-đúng-và-câu-viết-lại)
- **Schema 7 đã qua smoke end-to-end.** Tập 58 ảnh và 24 truy vấn chạy qua train, retrieval và evaluator. Hai lượt BF16 khớp từng bit trên các artifact đã so. Suite máy local đạt 163 pass và bỏ qua 14 ca CUDA. Regression trên RTX 4060 đạt 46 pass. Còn bước chuẩn bị cache toàn bộ dữ liệu trước benchmark canonical. [Smoke và trạng thái benchmark](#trạng-thái-hiện-tại-của-rcr) · [Xác minh GPU](runs/rcr-siglip2-smoke-results/gpu-verification.json)

### Tài nguyên sẵn có trên T9

| Tài nguyên | Đường dẫn và cách dùng |
| --- | --- |
| Export canonical v0.1.0 | `dataset/data/final/` có 37.107 ảnh trong registry và 63.188 head box. TRAIN có 4.893 truy vấn và 17.000 ảnh gallery, VAL có 1.799 và 5.684, TEST có 2.307 và 7.868. Giữ cả export và thứ tự gallery. [Manifest](dataset/data/final/manifest.json) · [Băm export](docs/operations_handoff.md#dữ-liệu-và-file-ngoài-git) |
| Ảnh gốc và nhãn context | Ảnh PIPA ở `/Volumes/T9/Amazing/Datasets/PIPA/images/`, được trỏ từ `dataset/data/raw/images/{train,val,test,leftover}`. Catalog có 1.829 cặp câu, 1.800 đã xác minh, gồm 842 TRAIN, 301 VAL và 657 TEST. Dùng cặp TRAIN cho giám sát. [Catalog](dataset/data/final/context_pairs.jsonl) · [Dataset](dataset/README.md) |
| BPJDet và FAFA | `cache/detections/` và hai tar `cache/person-images.tar` (3,8 GiB), `cache/person-queries.tar` (90 MiB). Giải nén hai tar vào `cache/` khi cần thư mục theo YAML, rồi so provenance và thứ tự detection. Source BPJDet có ở `third_party/BPJDet/`. FAFA có checkpoint `checkpoints/fafa/tuned_recall_at1_step.pt` (2,5 GiB), dùng `prepare` để lấy checkout theo revision đã pin. [BPJDet revision và weights](src/rcr/common/bpjdet.py) · [FAFA revision](configs/person_encoder.yaml) |
| SigLIP 2 và cache scene | `google/siglip2-base-patch16-256` tại revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`, cache Hub dưới `cache/hf-hub/`. `cache/scene-siglip2.tar` (14 GiB) lưu cache scene thô của snapshot cũ. Cache canonical `cache/scene-siglip2-roi/` format 4 và `cache/text-siglip2/` cần dựng hoặc lấy từ run tương thích. GPU có hai cache này cho cohort pilot. [Cấu hình](configs/proposed.yaml) · [Hợp đồng feature](docs/feature_contracts.md) · [Mã chuyển scene pilot](runs/rcr-siglip2-pilot-20261205/convert_scene.py) |
| Cache crop A–D | `runs/rcr-siglip2-identity-pilot-20261205/crop-cache/` khoảng 706 MiB. Có global FP16 768 chiều cho 26.540 body và 24.822 head hợp lệ, cùng 26 shard body patch 4×4×768. Giữ `index.pt` cùng toàn bộ shard. Khớp cache BPJDet pilot theo detection ID, thứ tự ảnh và thứ tự slot trước khi dùng cho Context Reasoner. [Index](runs/rcr-siglip2-identity-pilot-20261205/crop-cache/index.pt) · [Fingerprint và kiểm tra](runs/rcr-siglip2-identity-pilot-20261205/input-verification.json) · [Manifest ảnh gốc đã đóng gói](runs/rcr-siglip2-identity-pilot-20261205/bundles/manifest.json) |
| Cohort đối chứng | `/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/` có manifest, export pilot và cache BPJDet/FAFA. TRAIN có 480 truy vấn, gallery 3.053 ảnh và 96 truy vấn calibration ở lượt đầu. VAL có 128 DEV và 188 CONFIRM trên gallery 1.899 ảnh. Pool matching cố định lấy Top-500 archive v12 seed 0. Cohort 325 bổ sung giữ nguyên gallery VAL. [Fingerprint gốc](../runs/rcr-context-science-20261205/pilot-input/subset.json) · [Manifest mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expanded-input/manifest.json) |
| Checkpoint và source replay | `runs/rcr-siglip2-pilot-20261205/{current-seed0,gate0-seed21}/` có `best.pt` và `selected.yaml` grounding. Hai checkpoint dùng chung cho A–D, với `tau_bg = 0` và `context_weight = 0` tại lúc chạy. Các YAML đã lưu trỏ về đường dẫn tuyệt đối của GPU. Dùng snapshot của từng run khi replay. [Checkpoint seed 0](runs/rcr-siglip2-pilot-20261205/current-seed0/best.pt) · [Checkpoint seed 21](runs/rcr-siglip2-pilot-20261205/gate0-seed21/best.pt) · [Source schema 7](runs/rcr-siglip2-pilot-20261205/source.tar.gz) · [Patch kiến trúc](runs/rcr-siglip2-smoke-results/rcr-architecture.patch) |
| Kết quả A–D và projection | `runs/rcr-siglip2-identity-pilot-20261205/{results,expanded-results}/` chứa lượt DEV, khóa, metadata của run, metrics, rankings, đối chiếu archive và SHA-256. Toàn bộ weight các lượt D nằm trong `results/projections.pt`, dùng lại cho lượt mở rộng. [CONFIRM 188](runs/rcr-siglip2-identity-pilot-20261205/results/) · [VAL bổ sung 325](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/) · [Projection D](runs/rcr-siglip2-identity-pilot-20261205/results/projections.pt) · [Log](runs/rcr-siglip2-identity-pilot-20261205/gpu-logs/) |
| Kết quả và archive khác | `runs/rcr-siglip2-pilot-20261205/` giữ bảng thứ hạng TEST pilot và phân tích `H`. `/Volumes/T9/runs/` chứa ba chiến dịch v12 và context. `/Volumes/T9/best_repo/outputs/` giữ archive nghiên cứu cũ. [TEST pilot](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/) · [Chẩn đoán context](../runs/rcr-context-science-20261205/results/context-diagnosis.json) · [Câu viết lại](../runs/rcr-context-pairs-rtx4060-20261205/campaign-summary.json) · [Báo cáo v12](../runs/rcr-v12-rtx4060-20261205/results/bao-cao.txt) · [Archive cũ](#artifact-của-phiên-nghiên-cứu-cũ) |

`runs/`, `cache/` và `checkpoints/` thuộc dữ liệu ngoài Git. Khi bàn giao sang máy khác, chuyển thư mục của run cần dùng và giữ đúng layout tương đối hoặc cập nhật đường dẫn trong cấu hình dùng cho lần chạy mới. Python local là `/opt/anaconda3/envs/binding-cpr/bin/python` 3.11.13. Lúc kiểm tra, ổ T9 còn khoảng 476 GiB trong khi volume chứa `/private/tmp` chỉ còn khoảng 18 MiB. Dùng thư mục tạm trên T9 cho tar, cache và pytest. [Khôi phục worktree và môi trường](docs/operations_handoff.md)

### GPU, dịch vụ và cách xác minh

- **Vast.ai.** RTX 4060 có 8.188 MiB VRAM. Kiểm tra lúc 22:19 giờ Việt Nam ngày 2026-12-05 thấy GPU rảnh, các bước pilot A–D đều trả mã 0. `/workspace` còn khoảng 551 MiB, `/dev/shm` còn 1,2 GiB. Đọc `/etc/vast-agents-guide.md` khi tiếp quản instance. Dùng endpoint SSH của Vast trong hướng dẫn vận hành. Alias `runpod-tcp` thuộc một máy RunPod cũ. [Kết nối Vast](docs/operations_handoff.md#chạy-trên-vastai) · [Log pilot](runs/rcr-siglip2-identity-pilot-20261205/gpu-logs/)
- **Môi trường và cache GPU.** Python là `/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python`, Torch `2.14.1+cu130` với CUDA 13.0. `HF_HOME` đã dùng là `/workspace/runs/rcr-v12-rtx4060-20261205/huggingface`. Cache scene ROI và text của pilot nằm ở `/workspace/runs/rcr-siglip2-pilot-20261205/{scene-roi-converted,text}/`, BPJDet và FAFA ở `/workspace/runs/rcr-context-science-20261205/pilot-input/cache/`. Cache crop và kết quả tạm ở `/dev/shm/rcr-siglip2-identity-pilot-20261205/`, với bản sao kiểm tra được trên T9. [Provenance và runtime](runs/rcr-siglip2-identity-pilot-20261205/results/run.json)
- **Modal, duyệt nhãn và theo dõi run.** Modal có hai workspace `longvuai1812/main` (profile local `rcr-t4`) và `vu181205/main` với volume dữ liệu, cache và model. Launcher còn cần đồng bộ đường dẫn scene ROI/text và smoke trước khi chạy schema 7 trên Modal. UI `RCR Context Pair Review` chạy trên Ubuntu qua SSH, cổng tunnel local 8092. W&B trong YAML dùng project `referential-composition-retrieval`. Dùng quyền GitHub, SSH và Modal đã cấp cho người tiếp quản. [Volume và launcher Modal](docs/operations_handoff.md#modal) · [UI và file quyết định duyệt](docs/operations_handoff.md#duyệt-nhãn-qua-ssh) · [Cấu hình W&B](configs/proposed.yaml)

Kiểm tra bản sao kết quả A–D ngay trên T9. Lệnh đọc các checksum đã ghi trên GPU và đối chiếu thứ hạng, metrics, khóa và artifact kèm theo.

```bash
(
  set -e
  for RCR_RESULT in results expanded-results; do
    (cd "runs/rcr-siglip2-identity-pilot-20261205/$RCR_RESULT" && LC_ALL=C shasum -a 256 -c gpu-sha256.txt)
  done
)
```

Khi cần chấm lại CONFIRM 188 từ thứ hạng trên GPU, dùng `pilot.py verify` với scratch gốc. `verify` kiểm fingerprint và tính lại retrieval metrics, matching counts từ artifact đã lưu. Lượt chạy mới dùng scratch riêng, đặt cache crop đã có vào `<scratch>/crops/`. `crops.py pack/encode` dựng crop khi cần. `pilot.py prepare/screen/confirm` chạy pilot gốc, `expand.py pack/run` mở rộng trên VAL. Giữ input và khóa đã lưu để kiểm tra lại cùng cấu hình. [Cache crop](runs/rcr-siglip2-identity-pilot-20261205/crops.py) · [CLI A–D](runs/rcr-siglip2-identity-pilot-20261205/pilot.py) · [CLI mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expand.py)

```bash
RCR_VAST_RUNS=/workspace/runs
RCR_VAST_SOURCE="$RCR_VAST_RUNS/rcr-siglip2-pilot-20261205"
RCR_VAST_PY="$RCR_VAST_RUNS/rcr-v12-rtx4060-20261205/.venv/bin/python"
PYTHONPATH="$RCR_VAST_SOURCE/source/src:$RCR_VAST_SOURCE/source:$RCR_VAST_SOURCE" \
  "$RCR_VAST_PY" "$RCR_VAST_RUNS/rcr-siglip2-identity-pilot-20261205/pilot.py" verify \
  /dev/shm/rcr-siglip2-identity-pilot-20261205
```

### Benchmark còn lại

Để chạy benchmark toàn bộ schema 7, chuẩn bị cache scene ROI format 4, cache text và các thư mục FAFA có provenance phù hợp. So sánh với baseline trên cùng export, query ID, thứ tự gallery và evaluator. Dùng TRAIN để fit và calibration, DEV/VAL để chọn, ghi `selected.yaml` hay khóa pilot trước khi xác nhận. Các cohort CONFIRM đã mở và tập con TEST 384 truy vấn dùng để đọc kết quả đã báo cáo. Giữ TEST canonical cho công thức cuối đã khóa. Lưu `run.json`, `rankings.pt`, `metrics.json`, cấu hình, seed và chênh lệch ghép cặp vào thư mục run mới. [Chính sách thí nghiệm](AGENTS.md) · [Giao thức benchmark](docs/benchmark_protocol.md) · [CLI chính](tools/run.py) · [Luồng build cache và train](docs/proposed_runs.md)

## Pilot thay FAFA bằng SigLIP 2 trên RTX 4060

Thí nghiệm so sánh A (FAFA matching + Assigned FDA + native cosine), B (FAFA matching + native cosine), C (cosine head/body SigLIP 2 + native cosine) và D (C với hai projection `768 → 256` học supervised contrastive từ nhãn TRAIN). Projection D chỉ nhận embedding crop, học bằng nhãn danh tính. Grounding dùng checkpoint seed 0 và 21 của pilot SigLIP 2 trước, logit background 0 và cùng scene ROI cache. Context Reasoner có hệ số 0. C và D dùng cosine trung bình hai view khi cả hai head hợp lệ, fallback body-only cùng luật partial Hungarian và NULL của repo. [Mã pilot](runs/rcr-siglip2-identity-pilot-20261205/pilot.py)

- **Dữ liệu và crop.** Dùng lại 3.053 ảnh TRAIN, 1.899 ảnh VAL, 128 truy vấn DEV và 188 CONFIRM của pilot trước. Grounding và cache FDA dùng lại theo cùng thứ tự gallery. Cắt trực tiếp theo pixel BPJDet-S từ ảnh gốc với kiểm tra kích thước, chuyển lossless sang RTX 4060 và đóng băng SigLIP 2 revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`. Cache mới giữ global embedding head/body 768 chiều và body patch 4×4×768 theo thứ tự detection. [Mã cache](runs/rcr-siglip2-identity-pilot-20261205/crops.py)
- **Matching có đối chứng.** Dùng Top-500 archive v12 seed 0 làm pool chung theo từng cohort. Chỉ đếm đúng một cặp khi detection ở ảnh tham chiếu thuộc danh tính của Subject được giao và detection đích mang cùng danh tính. Recall lấy tổng cạnh đúng trên số cạnh có thể ghép theo nhãn detector. Full Assignment Accuracy đo tỷ lệ ảnh ứng viên có ít nhất một cạnh có thể ghép được mà mọi cạnh đúng đều được chọn và các slot còn lại về NULL. Báo cả accuracy tính trên toàn pool để thấy tác động của các cặp chỉ có NULL.
- **Tối ưu và khóa.** Sinh ngưỡng riêng từ phân vị cạnh đúng và negative khó trên 96 truy vấn TRAIN calibration của archive. So ngưỡng cân bằng và ưu tiên recall trên cùng pool DEV. D học từ crop có nhãn trên toàn gallery TRAIN. Mỗi nhánh chạy một mốc khởi tạo và năm lượt tối ưu cho mỗi seed, thay trọng số coarse, cách viết native prompt, regularization và negative mining. Sáu lượt D còn thay lịch supervised contrastive. A thêm native FDA ở coarse, Assigned FDA ở fine. Retrieval dùng Top-500 riêng cho từng cấu hình và evaluator chung. Khóa phương án trước lượt CONFIRM của VAL.
- **Tiêu chí.** So C và D với A bằng bootstrap ghép cặp theo cụm album. Dung sai theo điểm phần trăm là 2 cho Matching Recall và Full Assignment Accuracy, 0,5 cho CandidateRecall@500, 1 cho ID-R@1 và Full mAP. Theo dõi riêng DUAL và RELATIONAL. Can thiệp tắt riêng Assigned FDA trên cùng pool, assignment và trọng số còn lại giúp đo tín hiệu điều kiện. So B với C/D trên pool matching chung để đo phần định danh.
- **Xác minh.** Cache cục bộ có 26.540 vector body, 24.822 head hợp lệ và 26 shard body patch. Cả 104 crop được lấy mẫu đều khớp từng pixel sau tiền xử lý. Hungarian khớp implementation repo ở 3.072 phép kiểm tra hai phía mỗi seed. Cả 48 lượt DEV đã chạy, mỗi seed chọn vòng 3 cho A/C/D và vòng 4 cho B theo cùng quy tắc. GPU đã kiểm checksum và tính lại đúng số liệu retrieval lẫn matching từ tám bảng thứ hạng CONFIRM đã lưu. [Kiểm tra cache](runs/rcr-siglip2-identity-pilot-20261205/input-verification.json) · [Khóa DEV](runs/rcr-siglip2-identity-pilot-20261205/results/lock.json) · [Log xác minh](runs/rcr-siglip2-identity-pilot-20261205/gpu-logs/verify.log)

### CONFIRM đầu tiên, 188 truy vấn

Các tỷ lệ lấy trung bình seed 0 và 21. Matching dùng pool cố định của archive. CandidateRecall và các chỉ số xếp hạng dùng Top-500 riêng. [Các lượt DEV](runs/rcr-siglip2-identity-pilot-20261205/results/dev.json) · [Kết quả đầy đủ và CI theo case](runs/rcr-siglip2-identity-pilot-20261205/results/metrics.json)

| Nhánh | Matching P | Matching R | Full Assignment | Cand. R@500 | ID-R@1 | Full mAP | Macro Full mAP | Full R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 7,10% | 90,51% | 54,88% | 99,03% | 88,56% | 70,23% | 63,10% | 61,97% |
| B | 18,37% | 79,96% | 57,85% | 99,57% | 86,70% | 68,41% | 60,93% | 60,37% |
| C | 3,45% | 82,26% | 41,08% | 97,57% | 74,47% | 62,34% | 51,92% | 55,32% |
| D | 6,68% | 86,36% | 51,26% | 99,83% | 86,17% | 67,10% | 60,32% | 59,04% |

C giảm 7,896 điểm Full mAP so với A, CI 95% [−11,920, −3,958]. D giảm 3,133 điểm, CI [−5,920, −0,336]. Matching Recall của D giảm 4,148 điểm, CI [−6,542, −1,707], và Full Assignment Accuracy giảm 3,617 điểm, CI [−5,385, −1,541]. Các khoảng của D giao dung sai đã đặt, dẫn đến lượt mở rộng bên dưới. [Thiết kế mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expand.py)

Tắt riêng Assigned FDA trong A, với cùng assignment, trọng số điểm còn lại và shortlist, đưa Full mAP trung bình từ 70,234% về 68,990%. Trên pool chung chỉ xếp các ảnh đủ danh tính, Assigned FDA tăng AP 0,157 điểm với CI [−0,691, +1,042]. Tắt FDA ở coarse trong cùng công thức đưa CandidateRecall@500 từ 99,033% lên 99,831%. C mất cả recall ghép người và ảnh đúng trong shortlist. D giữ shortlist tốt hơn A nhưng còn mất ghép người và ID-R@1. [Can thiệp FDA và hiệu ứng ghép cặp](runs/rcr-siglip2-identity-pilot-20261205/results/metrics.json)

Replay cấu hình FAFA + Assigned FDA đã khóa của đợt trước đạt 77,221% Full mAP trên đúng 188 truy vấn và gallery này. D thấp hơn archive đó 10,120 điểm, CI [−14,169, −6,002]. Cấu hình archive dùng công thức coarse và điểm ghép khác A trong bảng, nên kết quả là mốc chất lượng triển khai bên cạnh đối chứng A–D. [Đối chiếu archive](runs/rcr-siglip2-identity-pilot-20261205/results/archive-reference.json)

### CONFIRM mở rộng, 325 truy vấn VAL bổ sung

Calibration tăng từ 96 lên 480 truy vấn TRAIN. Giữ projection D và công thức coarse đã chọn từ 48 lượt DEV. Khóa ngưỡng và trọng số hiệu chỉnh bằng TRAIN/DEV trước khi chấm 325 query ID bổ sung, mỗi query giữ đủ Full Positive trong gallery 1.899 ảnh. Trong các truy vấn bổ sung, 213 có album ảnh tham chiếu đã xuất hiện ở DEV. Bootstrap ghép cặp dùng 8.000 mẫu trên 40 cụm album. Trên 43 truy vấn có album ảnh tham chiếu nằm ngoài cả DEV và CONFIRM đầu, D tăng 2,087 điểm Full mAP so với A, CI [−0,884, +6,086] trên 14 cụm. Nhóm này chủ yếu thuộc INDIVIDUAL. Cả hai lượt xác nhận thuộc VAL. [Khóa lượt mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/lock.json) · [Cohort](runs/rcr-siglip2-identity-pilot-20261205/expanded-input/manifest.json) · [Số liệu mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/metrics.json)

| Nhánh | Matching P | Matching R | Full Assignment | Cand. R@500 | ID-R@1 | Full mAP | Macro Full mAP | Full R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 11,01% | 90,41% | 28,98% | 99,85% | 87,85% | 66,01% | 65,75% | 61,08% |
| B | 27,39% | 71,81% | 34,66% | 99,81% | 87,69% | 61,26% | 61,87% | 54,77% |
| C | 6,37% | 84,37% | 17,81% | 98,96% | 75,08% | 63,19% | 58,79% | 57,38% |
| D | 11,89% | 88,53% | 30,18% | 99,46% | 85,54% | 63,29% | 61,95% | 55,08% |

| Chỉ số | D trừ A, điểm phần trăm | CI 95% theo album | Dung sai giảm |
| --- | ---: | ---: | ---: |
| Matching Recall | −1,883 | [−7,599, +3,060] | 2,0 |
| Full Assignment Accuracy | +1,204 | [−2,681, +3,198] | 2,0 |
| CandidateRecall@500 | −0,385 | [−0,784, 0,000] | 0,5 |
| ID-R@1 | −2,308 | [−4,098, +2,756] | 1,0 |
| Full mAP | −2,722 | [−4,716, +0,536] | 1,0 |

| Case | Truy vấn | Full mAP A | Full mAP B | Full mAP C | Full mAP D |
| --- | ---: | ---: | ---: | ---: | ---: |
| INDIVIDUAL | 194 | 66,32% | 60,48% | 68,25% | 64,82% |
| GROUP | 47 | 65,17% | 64,34% | 57,37% | 61,45% |
| DUAL | 42 | 65,36% | 62,65% | 51,66% | 59,69% |
| RELATIONAL | 42 | 66,16% | 60,03% | 57,87% | 61,85% |

**Quyết định của pilot là giữ FAFA.** Trên tập mở rộng, C giảm 12,769 điểm ID-R@1 so với A, CI [−17,956, −9,150], và 11,175 điểm Full Assignment Accuracy, CI [−12,588, −8,830]. D cải thiện ID-R@1 10,462 điểm so với C, CI [+6,466, +19,167], nhưng cả năm CI tổng thể của D trừ A vẫn đi qua dung sai. DUAL giảm 5,670 điểm Full mAP ở D, CI [−8,312, −3,524]. RELATIONAL giảm 4,310 điểm, CI [−9,893, +3,125].

Lỗi định danh là dấu hiệu chính ở C. Khi chỉ xếp ảnh đủ danh tính trong pool chung, C đạt 76,793% AP điều kiện so với 71,022% của A, trong khi ID-R@1 của C thấp hơn 12,769 điểm. Giữ assignment và shortlist của A rồi tắt riêng Assigned FDA đưa Full mAP từ 66,007% về 65,223%. Chênh lệch AP điều kiện trên các ảnh đủ danh tính khi bật FDA là −0,166 điểm, CI [−0,830, +0,664]. Hiệu ứng FDA trên thứ hạng tổng thể nhỏ hơn khoảng cách Full mAP của D. [Kiểm soát định danh và FDA](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/metrics.json)

Replay công thức FAFA + Assigned FDA đã khóa của pilot trước trên 325 truy vấn bổ sung đạt 76,473% Full mAP. D thấp hơn công thức này 13,188 điểm, CI 95% [−14,922, −8,389]. Đây là đối chiếu chất lượng với công thức FAFA hiện có trên cùng gallery và evaluator. [Đối chiếu archive mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/archive-reference.json)

Full mAP DEV từ lượt khởi tạo đến lượt được chọn tăng A 50,205→60,935%, B 46,916→57,056%, C 39,278→57,819% và D 45,122→57,515%. Snapshot source nền `3c0fc8d` có SHA-256 `e873fa3088b8424b9898946701e958385f6bd38a2be7a549787d5b006fbb0850`. Manifest crop có SHA-256 `be22a793c594bf66d8dae1dcd6d03df934b1bda49d7fce4dd8ccecaa6dbba42f`. Fingerprint 325 truy vấn VAL là `be11aeb7de2486bc88d0e5ef2e937ca5ebd8aa9392c07f4cb789c1d9aaffecd1`. GPU đã kiểm checksum và tính lại đúng số liệu từ tám bảng thứ hạng mở rộng đã lưu. [Kết quả DEV](runs/rcr-siglip2-identity-pilot-20261205/results/dev.json) · [Run và provenance](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/run.json) · [Log mở rộng](runs/rcr-siglip2-identity-pilot-20261205/gpu-logs/expanded.log)

Log GPU ở `/workspace/runs/rcr-siglip2-identity-pilot-20261205`, cache và kết quả ở `/dev/shm/rcr-siglip2-identity-pilot-20261205`. [Cache crop cục bộ](runs/rcr-siglip2-identity-pilot-20261205/crop-cache/index.pt) · [Băm artifact pilot](runs/rcr-siglip2-identity-pilot-20261205/results/gpu-sha256.txt) · [Băm artifact mở rộng](runs/rcr-siglip2-identity-pilot-20261205/expanded-results/gpu-sha256.txt)

## Pilot so sánh SigLIP 2 trên RTX 4060

Đợt chạy dùng 480 TRAIN, 128 DEV và 188 CONFIRM của pilot context trước, cùng thứ tự gallery 3.053 ảnh TRAIN và 1.899 ảnh VAL. Đã đối chiếu fingerprint của cả ba cohort. Mốc chính là v12 + cosine SigLIP 2, trung bình hai seed đạt 64,019% Full mAP DEV và 75,012% CONFIRM. Giao thức dùng chỉ số checkpoint của repo cho DEV và Full mAP ghép cặp theo album cho CONFIRM. Chính sách tự động hóa nằm trong [AGENTS.md](AGENTS.md).

- **Cache và train đối chứng.** Bộ ảnh pilot đã letterbox trước khi lưu. Lần trích trực tiếp dừng ở kiểm tra kích thước BPJDet. Đã chuyển 4.952 shard patch SigLIP 2 FP16 đã lưu sang scene ROI format 4 bằng hình học BPJDet gốc và kiểm tra thứ tự ảnh, kích thước patch và global vector. Giữ 233 cặp câu TRAIN hợp lệ. Seed 0 hoàn thành 6 epoch warm-up, 4 epoch context, 182 bước BF16. Checkpoint `398fa3ca10994ce6fdef911a28a691d0b527ddde492a94a499f016c87150ee26` đạt 35,965% Full mAP DEV.
- **Chẩn đoán grounding.** Cố định checkpoint và đổi ngưỡng nhận crop từ 1,357 về 0. Số truy vấn không có detection được nhận giảm từ 37/128 còn 3/128. Recall danh tính tham chiếu tăng từ 35,193% lên 65,665%, CandidateRecall@500 từ 84,766% lên 97,266% và Full mAP của coarse từ 37,806% lên 54,046%. Ghép thêm độ tương đồng danh tính và cosine caption đạt 58,684% Full mAP DEV. Ngưỡng −2 đạt cùng CandidateRecall@500 và 57,357% với cùng điểm ghép. Đây là các lượt thăm dò trên DEV.
- **Reranker trên shortlist gốc.** Học điểm ghép từ cặp TRAIN và chọn trên DEV nâng Full mAP từ 35,965% lên 42,016%. Kết quả tại ngưỡng 0 cho thấy ưu tiên sửa shortlist và grounding. Bản sao log, cấu hình và số liệu của đợt chạy lưu tại `runs/rcr-siglip2-pilot-20261205`. Thư mục GPU tương ứng là `/workspace/runs/rcr-siglip2-pilot-20261205`.
- **FAFA theo cặp người đã ghép.** Cố định ngưỡng grounding ở logit background 0. Trộn FDA và cosine caption đã chuẩn hóa để chọn Top-500. Tính lại FDA trên các detection đã được Hungarian ghép, rồi học điểm xếp hạng tuyến tính từ cặp TRAIN gồm ảnh đúng, ảnh sai điều kiện và ảnh thiếu danh tính. Seed 0 đạt 70,551% Full mAP và CandidateRecall@500 99,609% trên DEV với trọng số caption ở coarse 0,5. Một đối chứng giữ matching v12 và đổi riêng cosine/cap đạt 66,197% Full mAP DEV.
- **CONFIRM sau khi khóa hai seed.** DEV đạt 70,551% và 71,435%, trung bình 70,993%. CONFIRM đạt 77,122% và 77,319%, so với 74,865% và 75,159% của v12 + cosine. Hiệu ứng Full mAP trung bình là +2,209 điểm, CI 95% [−1,698, +6,163] trên 87 cụm album. Full R@1 tăng 3,191 điểm, ID-R@1 giảm 7,181 điểm. Full mAP theo case thay đổi INDIVIDUAL +4,857, RELATIONAL +2,259, GROUP −6,009 và DUAL −9,387 điểm. Đã lưu [khóa DEV](runs/rcr-siglip2-pilot-20261205/locked-confirmation.json) và [số liệu ghép cặp](runs/rcr-siglip2-pilot-20261205/assigned-paired.json). Dùng kết quả này để chẩn đoán và chuyển đánh giá xác nhận tiếp theo sang cohort độc lập.
- **Chuẩn bị kiểm tra độc lập.** Chọn ngẫu nhiên 96 truy vấn mỗi case từ TEST theo seed `20261205`. Gallery 2.048 ảnh giữ mọi ảnh tham chiếu và Full Positive của 384 truy vấn, sau đó bổ sung ảnh ngẫu nhiên từ cùng split. Hai phương án dùng cùng gallery, thứ tự và evaluator. Fingerprint `d24e3482fa664322d0519ce5b0cd3e34809306ffff169f3faa00aea9974cfe7a`. Đây là cấu hình TEST pilot, gallery TEST canonical có 7.868 ảnh. 65 kiểm thử retrieval và training chạy cục bộ đã đạt.
- **Khóa lượt đánh giá độc lập.** Tối ưu trên DEV để giữ điểm danh tính của đối chứng. Cấu hình chọn giữ Top-500 và điểm của v12 + cosine rồi cộng `0,96 × 10/(10 + r_mới)` cho mỗi ứng viên, với `r_mới` là thứ hạng từ mô hình SigLIP 2 đã học ở trên. Trung bình DEV hai seed là 69,029% Full mAP và 83,203% ID-R@1, so với 64,019% và 82,813% của v12 + cosine. Đã khóa trọng số, băm checkpoint và fingerprint TEST trước khi chấm. File khóa trên máy cục bộ và máy GPU khớp từng byte. [Khóa TEST pilot](runs/rcr-siglip2-pilot-20261205/locked-independent-test.json)
- **Chẩn đoán trên CONFIRM đã mở.** Áp dụng công thức đã khóa cho thấy Full mAP 76,310%, tăng 1,298 điểm so với đối chứng, CI 95% [−0,609, +3,407]. ID-R@1 giảm 3,191 điểm, thấp hơn mức giảm 7,181 điểm của mô hình độc lập. Phép đo dùng lại CONFIRM để theo dõi lỗi, sau khi đã khóa cấu hình cho TEST pilot. [Số liệu chẩn đoán](runs/rcr-siglip2-pilot-20261205/opened-confirm-fusion-diagnostic.json)
- **Dựng cache cho lượt độc lập.** Kết nối SSH đơn tải dữ liệu lên khoảng 48 KiB/s. Đã chuẩn bị CPU dự phòng và chuyển song song gói 340 MiB gồm ảnh letterbox lossless và cache FAFA/BPJDet. RTX 4060 dựng lại patch SigLIP 2 theo revision đã khóa. Cosine giữa vector ảnh dựng lại và vector archive trên 2.048 ảnh có giá trị nhỏ nhất 0,9999873 và trung bình 0,9999999. Dừng lượt CPU dự phòng khi lượt RTX 4060 đã chạy qua kiểm tra cache. [Đối chiếu vector](runs/rcr-siglip2-pilot-20261205/scene-rebuild-gpu.json)

### Kết quả pilot TEST độc lập

RTX 4060 đã chấm đủ hai seed 0 và 21 theo khóa DEV trên 384 truy vấn, mỗi case 96 truy vấn, với gallery 2.048 ảnh. Bảng lấy trung bình hai seed. Điểm hợp nhất dùng `0,96 × 10/(10 + r_mới)` trên Top-500 của v12 + cosine SigLIP 2. [Số liệu theo truy vấn](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/independent-test-metrics.json)

| Phương án | Full mAP | Full R@1 | ID-R@1 | CandidateRecall@500 |
| --- | ---: | ---: | ---: | ---: |
| v12 + cosine SigLIP 2 | 73,812% | 69,922% | 85,677% | 99,219% |
| Hợp nhất theo thứ hạng đã khóa | 78,065% | 76,432% | 85,938% | 99,219% |
| SigLIP 2 với FDA trên các cặp người đã ghép | 78,506% | 77,474% | 84,505% | 99,653% |

Hợp nhất tăng Full mAP **4,253 điểm phần trăm** so với v12 + cosine SigLIP 2. Hai seed tăng lần lượt 4,134 và 4,372 điểm. CI 95% ghép cặp là [+2,319, +6,567] trên 78 cụm album với 8.000 mẫu bootstrap. Full R@1 tăng 6,510 điểm, CI [+2,707, +10,455]. ID-R@1 tăng 0,260 điểm theo ước lượng điểm, CI [−2,513, +2,406]. [Kết quả ghép cặp](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/independent-test-paired.json)

Full mAP của phương án hợp nhất tăng ở cả bốn case. INDIVIDUAL tăng 5,604 điểm, GROUP tăng 2,387, DUAL tăng 4,133 và RELATIONAL tăng 4,888. Seed 0 sửa 35 truy vấn ở hạng nhất và làm sai 9 truy vấn đang đúng. Seed 21 có 34 truy vấn được sửa và 10 truy vấn bị làm sai. Phương án SigLIP 2 độc lập tăng 4,694 điểm Full mAP, CI [+1,825, +7,728], và giảm 1,172 điểm ID-R@1, CI [−4,872, +2,360]. Phạm vi xác nhận là gallery pilot. Gallery TEST canonical có 7.868 ảnh.

Đã đối chiếu 29 SHA-256 giữa GPU và máy cục bộ, gồm checkpoint hai nhánh trong từng seed, cấu hình đã chọn, mã evaluator và thứ hạng. SHA-256 của snapshot SigLIP 2 là `e873fa3088b8424b9898946701e958385f6bd38a2be7a549787d5b006fbb0850`, của `manifest.json` canonical là `30b9d0f017a09b586116de774a3b2056b1146850078b64de10b9739a26b641af` và của khóa độc lập là `07c98056ee6935bfb1683efc2a89911314d60a9cf91eefa1cb4ed6783979f399`. Replay CPU tái tạo toàn bộ thứ hạng hợp nhất, số liệu evaluator và bootstrap ghép cặp từ sáu bảng thứ hạng đã lưu. [Xác minh cục bộ](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/local-verification.json) · [Log GPU](runs/rcr-siglip2-pilot-20261205/independent-gpu-results/independent-gpu.log)

### Đóng góp của context reasoner

Điểm hợp nhất trên pilot TEST giữ `tanh(H_v12 đã chuẩn hóa + cosine)` trong nền dùng chung. Số tăng 4,253 điểm Full mAP đo tác động của việc cộng thứ hạng từ FDA trên các cặp người đã ghép, cosine caption và điểm danh tính. Nhánh tạo thứ hạng này đặt `context_weight = 0` và chỉ dùng grounding, matching cùng các điểm của reranker. [Điểm nền v12](runs/rcr-siglip2-pilot-20261205/legacy_holdout.py) · [Nhánh FDA](runs/rcr-siglip2-pilot-20261205/assigned_fda.py)

Replay hậu nghiệm dùng cùng Top-500, coverage, gallery 1.899 ảnh và trọng số đã khóa. Mỗi ô báo thay đổi Full mAP theo điểm phần trăm khi bật riêng `H`, lấy trung bình seed 0 và 21. CI 95% ghép cặp dùng 8.000 mẫu bootstrap trên 29 cụm album DEV và 87 cụm CONFIRM của VAL. [Báo cáo ablation](runs/rcr-siglip2-pilot-20261205/context-reasoner-analysis/report.json)

| Cấu hình bật `H` | DEV, 128 truy vấn | CONFIRM, 188 truy vấn |
| --- | ---: | ---: |
| v12 trên nền `S0` | +0,107 [−0,225, +0,890] | −0,670 [−2,062, +0,504] |
| v12 với cosine | +0,142 [−0,089, +0,374] | +0,406 [−0,277, +1,226] |
| v12 với cosine và điểm hợp nhất đã khóa | +0,081 [−0,017, +0,133] | +0,451 [+0,009, +1,011] |
| Schema 7 trên điểm gốc với `tau_bg = 0` | −1,419 [−7,002, +1,972] | — |

Trên CONFIRM, `H` v12 trong cấu hình hợp nhất đưa Full mAP từ 75,859% lên 76,310%, tăng ở cả hai seed. Full R@1 tăng 0,798 điểm và cả hai phía đạt 87,766% ID-R@1. Cận dưới của hiệu ứng Full mAP sát 0 trên cohort đã dùng. Trên DEV, cộng riêng thứ hạng mới khi tắt `H` vẫn tăng 5,070 điểm Full mAP, CI [+2,118, +9,255].

Với schema 7 ở ngưỡng 0, bật `H` đưa Full mAP từ 51,993% xuống 50,574%, thay đổi −1,444 và −1,394 điểm qua hai seed. RELATIONAL tăng 5,239 điểm trên 32 truy vấn DEV, còn INDIVIDUAL giảm 4,515, GROUP giảm 4,040 và DUAL giảm 2,361. Trên các cặp có coverage gồm một ảnh đúng và một ảnh đủ danh tính nhưng sai điều kiện, `H` schema 7 xếp đúng trung bình 59,326%, còn điểm nền gốc đạt 84,321%. Với v12 trên DEV, hai seed đạt 58,318% và 58,968% bằng `H` riêng, so với 92,131% bằng cosine SigLIP 2. [Mã tính](runs/rcr-siglip2-pilot-20261205/context-reasoner-analysis/analyze.py) · [Số liệu theo seed và case](runs/rcr-siglip2-pilot-20261205/context-reasoner-analysis/report.json)

Fingerprint DEV là `336702be71aa1626f1b7df9b00d471deceeee672e4a99666a7ccb61f91bd1b98`. Fingerprint CONFIRM là `41fbb319a67c969549bc249961535dbf07127c2fedd5a23d0918a0b658e19224`. Báo cáo lưu SHA-256 của evaluator, snapshot, khóa, bảng thứ hạng và checkpoint. Khi tính lại tanh của schema 7 trên CPU, sai lệch residual lớn nhất là `2,98e-8` và thứ hạng gốc khớp chính xác. [SHA-256 từ GPU](runs/rcr-siglip2-pilot-20261205/context-reasoner-analysis/gpu-sha256.txt)

## Trạng thái hiện tại của RCR

Kiến trúc đang dùng là `siglip2-subject-aligned`, với score schema 7. Mã triển khai nằm trong worktree `main` trên nền commit `3c0fc8d` và đã chạy qua luồng train, retrieval, evaluation trên RTX 4060. [Patch triển khai](runs/rcr-siglip2-smoke-results/rcr-architecture.patch) · [Phương pháp](docs/proposed_method.md)

1. **Grounding.** BPJDet-S cung cấp body/head boxes theo thứ tự slot dùng chung. SigLIP 2 đóng băng cung cấp mô tả Subject, ROI 2×3 mỗi người và scene 8×8. RoIAlign đọc lưới 16×16 trước pooling. Mỗi detection thuộc một Subject hoặc background. Một Subject có thể có nhiều thành viên.
2. **Retrieval và matching.** Native FAFA FDA tính điểm Top-500 một lần. Shared identity head dùng cosine body/head, fallback body-only, partial Hungarian và NULL assignment. Mô tả Subject quyết định membership. Việc ghép danh tính dùng membership và đặc trưng người.
3. **Context và ranking.** Context dùng assignment để đọc ROI và scene SigLIP của từng thành viên, có vai trò theo thứ tự xuất hiện trong câu, hình học có hướng và mask cho người thiếu. Điểm cuối là `z(S_coarse) + α × Coverage + λ × R(H)`, với `R(H)` qua chuẩn hóa và tanh. Coverage bằng 0 cho residual bằng 0. Bản triển khai đã bỏ LoRA, state loss, FAFA appearance injection và FDA fine score riêng.

Stage A huấn luyện grounding và identity head. Stage B đóng băng toàn bộ đường grounding và matching, dùng lại shortlist, assignment và coverage từ `frozen_candidates.pt`. Loss softplus giám sát trực tiếp `H` bằng cặp ảnh cùng danh tính và cặp câu viết lại đã xác minh. TRAIN cung cấp dữ liệu huấn luyện và calibration. VAL chọn checkpoint. TEST dùng `selected.yaml`. [Luồng chạy](docs/proposed_runs.md) · [Catalog cặp câu](dataset/data/final/context_pairs.jsonl)

### Smoke trên RTX 4060

Tập con có đủ INDIVIDUAL, GROUP, DUAL và RELATIONAL, gồm 58 ảnh gốc và 24 truy vấn từ export đã chốt. TRAIN có 16 truy vấn và 34 ảnh. VAL và TEST mỗi split có 4 truy vấn và 12 ảnh. Dùng lại BPJDet và FAFA từ cache tương thích, dựng mới scene ROI và text SigLIP trên GPU. Hai lượt train chính dùng BF16 trên PyTorch `2.14.1+cu130`. [Cấu hình smoke](runs/rcr-siglip2-smoke-tiny/smoke.yaml) · [Kết quả GPU](runs/rcr-siglip2-smoke-results/gpu-verification.json)

| Kiểm tra | Kết quả |
| --- | --- |
| Suite cục bộ | 163 pass, 14 ca CUDA bỏ qua trên máy cục bộ |
| Regression trên server | 46 pass, gồm các ca CUDA |
| Hai lượt BF16 | Mỗi lượt 3 epoch warm-up và 2 epoch context, đủ 20 bước optimizer. Mỗi epoch context dùng 75 cặp ảnh và 6 cặp câu |
| Tái lập | Weights, lịch sử train, assignment và coarse TRAIN, tensor điểm và thứ hạng VAL khớp từng bit |
| Thời gian và bộ nhớ | Train 9,12 và 8,88 giây, đỉnh CUDA allocated 141,6 MiB. Inference TEST 2,50 giây, đỉnh CUDA allocated 55,8 MiB |

Hai lượt FP16 trước đó cũng khớp từng bit. GradScaler bỏ qua hai bước context ở mỗi lượt FP16. Hai lượt BF16 thực hiện đủ số bước. Calibration offline, replay và xuất báo cáo đã chạy thành công trên artifact smoke. Full-mAP smoke là 1,0 ở cả VAL và TEST, mỗi split có 4 truy vấn. Benchmark trên toàn bộ dữ liệu và so sánh với baseline vẫn chưa chạy. [Log regression](runs/rcr-siglip2-smoke-results/gpu-regression.log) · [Kết quả FP16](runs/rcr-siglip2-smoke-results/gpu-fp16-verification.json)

### Artifact và lượt chạy đầy đủ

- Thư mục smoke trên server là `/workspace/runs/rcr-siglip2-smoke-tiny-20261205`. Hai lượt BF16 nằm ở `run-bf16-a/` và `run-bf16-b/`. `run-bf16-a/selected.yaml` trỏ đến checkpoint dùng cho smoke TEST. Checkpoint, `history.jsonl`, `performance.json` và thứ hạng theo split nằm cùng thư mục run.
- Dùng cấu hình chính để chuẩn bị `--cache-stage scene` và `--cache-stage text` trên toàn bộ dữ liệu. Scene ROI format 4 và text SigLIP có thư mục cache riêng. Ghép các cache với cùng fingerprint BPJDet trước khi train. Cache cảnh thô và checkpoint v12 thuộc schema của các snapshot lịch sử. [Cấu hình chính](configs/proposed.yaml) · [Hướng dẫn cache](docs/detection_cache.md) · [Hợp đồng feature và checkpoint](docs/feature_contracts.md)
- Với lượt đánh giá đầy đủ, lưu `selected.yaml` sau VAL và dùng chính cấu hình đó cho TEST. Đối chiếu với baseline trên cùng export, gallery và evaluator. [Giao thức benchmark](docs/benchmark_protocol.md)

Các mục v12 bên dưới ghi lại lần chạy và quyết định theo từng snapshot. Dùng revision được ghi trong mục tương ứng khi tái lập các kết quả đó. [Nguồn thí nghiệm v12](scripts/experiments/context_v12/README.md)

## Pilot giám sát H bằng câu đúng và câu viết lại

Dùng checkpoint warmup, Top-500 và pool ứng viên theo seed của pilot RTX 4060 ngay dưới đây. Mã chụp từ `76d80684d392edf94cbef9384384e77bc654fbaf` nằm trong `/workspace/runs/rcr-context-pairs-rtx4060-20261205`. Bản bàn giao kết quả trên T9 tại `/Volumes/T9/runs/rcr-context-pairs-rtx4060-20261205`.

- Tập con dùng 480 TRAIN, 128 DEV và 188 CONFIRM. Đối chiếu catalog SHA-256 `b1e7cf3fb199a115b6f9c5aa1ec8edf3507ff02ed62f20b199a549064c3e29ec` được 233 cặp TRAIN, 60 DEV và 42 CONFIRM. Hai câu của một cặp giữ nguyên ảnh tham chiếu, mô tả Subject, ảnh đích và assignment. TEST chính thức nằm ngoài pilot. CONFIRM tách album khỏi TRAIN và DEV, đã dùng ở pilot trước. [Catalog](dataset/data/final/context_pairs.jsonl)
- **A · Loss cùng câu** chấm logit H trước tanh cho ảnh đúng và ảnh đủ danh tính nhưng sai điều kiện. **B · Thêm cặp câu viết lại** cộng thêm softplus của `(H_câu_sai - H_câu_đúng) / 0,12` với trọng số 1 trên cặp có coverage. Cả hai nhánh dùng cùng lịch bốn epoch và cùng số bước trong từng seed, cùng loss phụ v12 và cùng khóa scale đã đo từ TRAIN. B chạy loss bổ sung trong luồng RNG riêng để giữ lịch dropout của loss chung. Checksum các batch dùng kiểm tra ứng viên trùng nhau.
- Điểm chính dùng S0 cộng hiệu chỉnh H với biên ±0,12. S0 đã chứa điểm state SigLIP 2 đã học trong coarse. Đối chứng thêm (S_0), v12 cũ và (S_0 +) cosine SigLIP 2 nguyên bản. Replay kết hợp chọn hệ số H từ tập `{0, 0.25, 0.5, 1}` theo Full mAP DEV, ưu tiên hệ số nhỏ khi hòa và khóa trước CONFIRM.
- Sàng lọc theo A/B ở seed 0. Chạy seed 21 nếu B tăng độ đúng phân biệt câu hoặc tăng Full mAP DEV. Nếu cùng không tăng, dừng huấn luyện bổ sung và chỉ chấm cặp câu giữ riêng trên CONFIRM. Ước lượng khoảng tin cậy ghép cặp theo cụm album. Báo cáo AP giữa các ảnh cùng danh tính, lỗi sai người, độ đúng xếp hai câu trên cùng ảnh và đối chứng chỉ đọc văn bản. Phép đo một ảnh × hai câu dùng hai nhãn đã duyệt, còn phép đảo vai hai ảnh đủ bốn nhãn cần thêm dữ liệu.

### Nhật ký pilot câu viết lại

- 2026-12-05 · Đã xác nhận server RTX 4060 rảnh và khớp dữ liệu pilot trước. Gói đầu vào gồm manifest và 286 ảnh tham chiếu gốc, tổng 95,7 MiB. Khởi chạy nhánh A seed 0 từ pool lưu sẵn. Hoàn thành 88 bước và ghi Full mAP DEV 62,077% ở epoch context cuối.
- 2026-12-05 · Tải checkpoint FAFA phát hành, kiểm tra SHA-256 đối chiếu bản cục bộ. Trích FAFA cho câu mới bằng các crop gốc và code đúng commit. Dùng checkpoint bao gồm đầy đủ trọng số vision và Q-Former, dựng cấu trúc từ source rồi nạp trực tiếp để tránh lưu thêm các checkpoint khởi tạo. Trước khi dùng cache bổ sung, đối chiếu từng vector từ sáu câu gốc với cache đang dùng.
- 2026-12-05 · Dựng khung mô hình FAFA trên thiết bị meta sau khi hàm khởi tạo trọng số CPU gặp lỗi `Illegal instruction`. Nạp đầy đủ trọng số với checksum `ce95da11b7624930d701d3f1e1b771014439c4059fa6798e82dce3973fcf7b71`. Kiểm tra sáu câu gốc cho cosine nhỏ nhất 0,9999993 và sai lệch thành phần lớn nhất 0,000231 so với cache cũ. Hoàn tất 335 vector truy vấn (hai Subject mỗi truy vấn) cho catalog pilot, ghi riêng `negative-fafa.pt`. Nhánh B seed 0 vượt epoch context đầu với assignment được dùng chung cho hai câu.
- 2026-12-05 · Hai nhánh seed 0 đều xong 88 bước và băm ứng viên từng batch khớp nhau. Trên DEV, A đúng 36/58 và B đúng 39/58 cặp có coverage, thêm 5,17 điểm phần trăm. Chênh lệch H trung bình giữa câu đúng và sai tăng từ 0,0136 lên 0,0608. Full mAP giảm 0,202 điểm. Qua tiêu chí sàng lọc nhờ phép đo cùng ảnh, tiếp tục seed 21 theo lịch đã khóa.
- 2026-12-05 · Cả hai nhánh seed 21 hoàn thành 89 bước. Bộ điều phối ban đầu giả định 88 bước cho mọi seed và dừng ở bước xác minh sau huấn luyện. Sửa để đối chiếu theo seed, kiểm tra băm toàn bộ batch, rồi tiếp tục từ bốn checkpoint đã ghi.
- 2026-12-05 · DEV cả hai seed cùng tăng độ đúng trên cặp câu: 36→39/58 và 30→43/58, trung bình +13,793 điểm. Full mAP trung bình từ 62,056% về 61,916%, hiệu ứng −0,140 điểm, CI 95% [−0,470, +0,073]. Riêng H trên phép xếp hai ảnh cùng danh tính giảm từ 66,982% về 63,938%. Trên 58 cặp có coverage, cosine nguyên bản đúng 23 và đối chứng chỉ đọc văn bản đúng 29, hòa 12. Chốt hệ số H kết hợp cosine bằng 1 theo grid DEV trước CONFIRM. Full mAP DEV của B + cosine cao hơn chỉ cosine 0,034 điểm, CI 95% [−0,021, +0,143]. [Báo cáo DEV](../runs/rcr-context-pairs-rtx4060-20261205/dev-report.json)

### Kết quả CONFIRM của pilot câu viết lại

RTX 4060 hoàn tất cả hai nhánh ở seed 0 và 21. Đã đồng bộ bốn checkpoint đã khóa, thứ hạng, điểm cặp câu, log và báo cáo về T9. Kiểm tra lại SHA-256 của checkpoint và băm ứng viên ở cả 88 batch seed 0 và 89 batch seed 21. Replay trên CPU tái lập số liệu CONFIRM với cùng Top-500, điểm coarse, FAFA binding và coverage. [Khóa DEV](../runs/rcr-context-pairs-rtx4060-20261205/locked-confirmation.json) · [Log](../runs/rcr-context-pairs-rtx4060-20261205/campaign.log)

CONFIRM gồm 188 truy vấn và gallery 1.899 ảnh. Các tỷ lệ lấy trung bình hai seed khi cấu hình có huấn luyện. Số lỗi danh tính là số truy vấn trên 188, theo thứ tự seed 0 và 21.

| Phương án | Full mAP | AP cùng danh tính | Full R@1 | Sai danh tính hạng nhất |
| --- | ---: | ---: | ---: | ---: |
| S0 · Tắt H | 74,606% | 79,805% | 68,617% | 15 |
| S0 + cosine SigLIP 2 | 74,606% | 80,700% | 68,085% | 17 |
| v12 | 73,936% | 80,193% | 67,021% | 17 / 18 |
| A · Loss cùng câu | 74,288% | 80,011% | 68,085% | 17 / 16 |
| B · Thêm cặp câu viết lại | 74,344% | 79,811% | 67,819% | 16 / 16 |
| A + cosine SigLIP 2 | 74,895% | 80,639% | 68,351% | 17 / 17 |
| B + cosine SigLIP 2 | 74,843% | 80,652% | 68,617% | 17 / 17 |
| v12 + cosine SigLIP 2 | 75,012% | 80,634% | 68,351% | 17 / 17 |

B tăng Full mAP 0,454 điểm ở seed 0 và giảm 0,342 điểm ở seed 21 so với A. Hiệu ứng trung bình là +0,056 điểm, CI 95% [−0,388, +0,536] trên 87 cụm album. AP cùng danh tính giảm 0,200 điểm, CI 95% [−0,535, −0,008]. Full mAP của B thấp hơn S0 ở cả hai seed, trung bình −0,262 điểm với CI 95% [−1,010, +0,202]. Khi thêm H của B vào cosine với hệ số 1 đã khóa, Full mAP tăng 0,237 điểm so với chỉ cosine, CI 95% [−0,053, +0,630]. Cosine nguyên bản đạt Full mAP gần bằng S0 ở CONFIRM, với CI 95% của chênh lệch [−0,608, +0,571] điểm. [Bảng điểm](../runs/rcr-context-pairs-rtx4060-20261205/metrics.csv) · [Số liệu theo truy vấn](../runs/rcr-context-pairs-rtx4060-20261205/campaign-summary.json)

Trên 42 cặp cùng ảnh, A đúng 22 và 21 cặp, B đúng 32 và 27 cặp. Độ đúng trung bình tăng từ 51,19% lên 70,24%, chênh +19,05 điểm với CI 95% [+1,47, +36,67] trên 22 cụm album. Mức tăng tập trung ở RELATIONAL, từ 11 lên 22 và từ 12 lên 20 trên 24 cặp. DUAL giảm từ 11 xuống 10 và từ 9 xuống 7 trên 18 cặp. v12 đúng 24 và 27 cặp, cosine nguyên bản đúng 21, còn đối chứng chỉ đọc văn bản đúng 29 và hòa 2.

Pilot cho thấy B nhạy hơn A với câu viết lại trên cùng ảnh. Điểm của đối chứng chỉ đọc văn bản gần mức của B, nên phép đo hiện tại chưa tách được lợi ích của tương tác ảnh–câu khỏi dấu hiệu trong cách viết. Hiệu ứng Full mAP đổi chiều qua hai seed và CI chứa 0. Kết quả này chưa đủ căn cứ chọn B cho retrieval. Phép thử hai ảnh × hai câu cần đủ bốn nhãn đã duyệt. TEST chính thức dành cho đánh giá độc lập.

## Thí nghiệm có đối chứng về context trên RTX 4060

### Thiết kế khóa trước khi huấn luyện

Pilot RTX 4060 trước cho QueryDelta tăng 0,187 điểm Full mAP trên 64 CONFIRM, CI 95% theo cụm album [−0,123, +0,685]. Một truy vấn đóng góp khoảng 70% mức tăng ròng và cả bốn cấu hình đạt 41/64 ở Full R@1. Phân vị 95 của độ lớn hiệu chỉnh QueryDelta là 0,0241, còn trung vị khoảng cách hai hạng đầu của nền là 0,0775. Độ chính xác riêng của H trên cặp cùng danh tính giảm dù Full mAP tăng nhẹ. Các quan sát này đặt ra ba câu hỏi có thể đo được về gradient học điều kiện, mức ảnh hưởng của H lên thứ hạng và lỗi sai danh tính. [Báo cáo pilot trước](../runs/rcr-v12-rtx4060-20261205/results/bao-cao.txt)

Đối chứng dùng loss, mô hình và điểm hợp nhất của v12 SigLIP 2 ở `76d80684d392edf94cbef9384384e77bc654fbaf`. Dùng chung checkpoint matching sau sáu epoch warmup. Mỗi cấu hình huấn luyện context có hai seed 0 và 21, bốn epoch context, cùng gallery và lịch lấy mẫu theo seed. Cố định pool ứng viên từ lần mining đầu tiên của từng seed cho tất cả nhánh. Ghi băm ứng viên đã lấy và kiểm tra điểm coarse, FAFA binding và coverage trên từng cohort.

| Thử nghiệm | Can thiệp | Giả thuyết cần kiểm tra |
| --- | --- | --- |
| E1 · Scale từ TRAIN | Giữ nguyên H của đối chứng đã học và tâm logit. Tính IQR của H từ các ứng viên cùng danh tính có coverage trên 96 truy vấn TRAIN cân bằng, rồi đổi riêng scale trong replay với cùng biên 0,12. | H đã có tín hiệu nhưng thang đo khóa từ đầu context làm hiệu chỉnh quá nhỏ. |
| E2 · Loss semantic dùng riêng hiệu chỉnh | Bỏ điểm nền trong loss cặp cùng danh tính, giữ tanh, hệ số và điểm hợp nhất khi retrieval. | Nền mạnh có thể giảm gradient trên những cặp mà H cần tự phân biệt. |
| E3 · Cặp có khả năng đổi thứ tự | Giữ loss gốc và giới hạn gradient semantic vào các cặp có khoảng cách nền nhỏ hơn hai lần biên hiệu chỉnh. Giữ nguyên các ứng viên được đưa vào batch. | Tập trung gradient vào các cặp mà H có thể thực sự đổi thứ tự. |
| E4 · Bỏ gradient guard sai danh tính | Giữ nguyên ứng viên, phần forward và chẩn đoán guard. Đặt gradient của hạng tử guard về 0. | Guard có thể kìm việc học điều kiện. Đo cả lợi ích và lỗi danh tính phát sinh. |
| E5 · Loss tương tác hai câu × hai ảnh | Thay trung bình bốn margin đối nghịch bằng softplus trên nửa sai khác kép của H. Giữ nguyên cặp, trọng số và gradient tại bốn logit bằng nhau. | Sai khác kép triệt tiêu thành phần chỉ phụ thuộc câu hoặc chỉ phụ thuộc ảnh. |
| E6 · Tương tác × guard | Kết hợp E4 và E5, tạo thiết kế 2×2 cùng đối chứng, E4 và E5. | Hiệu quả của loss tương tác có thể phụ thuộc guard sai danh tính. |

Chỉ dùng nhãn và truy vấn gốc. Chọn DEV và CONFIRM tách album của ảnh tham chiếu, ảnh đích và ảnh đúng. CONFIRM ưu tiên truy vấn có toàn bộ các album này nằm ngoài pilot RTX trước. Giữ nguyên gallery VAL chung cho mọi nhánh. Tập TEST chính thức dành cho đánh giá độc lập sau khi chốt phương án.

Chọn một phương án theo Full mAP DEV trung bình hai seed ở epoch context cuối, ưu tiên đối chứng khi bằng điểm. Khóa lựa chọn trước khi đọc CONFIRM. Chỉ số chính là Full mAP trên toàn gallery của pilot, với khoảng tin cậy bootstrap ghép cặp theo cụm album. Báo cáo riêng Full R@1, lỗi danh tính, AP khi chỉ xếp ảnh có đủ danh tính, tỷ lệ hai câu cùng chọn đúng ảnh và điểm nhu cầu tương tác trên cặp giữ nguyên mô tả Subject. Đo thêm trần Full mAP lý thuyết với biên hiệu chỉnh ±0,12 và đối chứng hoán vị H trong cùng mức coverage. Dùng bài Winoground để tham chiếu cách tách chấm theo ảnh, theo câu và theo cả nhóm ở bộ hai câu × hai ảnh. [Winoground](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html)

### Nhật ký chạy

- 2026-12-05 · Đã xác nhận RTX 4060 còn truy cập được, GPU rảnh, snapshot source và môi trường từ pilot trước còn trên máy chủ. Bắt đầu chuẩn bị bộ mẫu từ export canonical và hai archive FAFA. Mã thí nghiệm và kết quả lưu tại `/Volumes/T9/runs/rcr-context-science-20261205` và `/workspace/runs/rcr-context-science-20261205`.
- 2026-12-05 · Kiểm tra khả năng tách album trước train cho 423 INDIVIDUAL, 16 GROUP, 18 DUAL và 26 RELATIONAL hợp lệ ngoài album của pilot RTX trước. Để giữ tính độc lập của CONFIRM, lấy toàn bộ ba case hiếm và 128 INDIVIDUAL rải qua album. DEV giữ 32 truy vấn mỗi case. Báo cáo thêm macro Full mAP để thấy tác động của tỷ lệ case trên CONFIRM.
- 2026-12-05 · Đã đóng gói 480 TRAIN, 128 DEV và 188 CONFIRM từ nhãn gốc. Gallery có 3.053 ảnh TRAIN và 1.899 ảnh VAL. Rà soát nhãn trước khi chạy tìm được 40 cặp đối nghịch gốc trong TRAIN, 20 trong DEV và 9 trong CONFIRM. Cả 9 cặp CONFIRM thuộc INDIVIDUAL. Các cohort được chọn không có cặp giữ nguyên văn bản mô tả Subject. Do đó log hai mức đo riêng, đánh dấu phép đo chỉ đổi câu điều kiện là thiếu mẫu và giữ phép đo cặp gốc như chẩn đoán với cùng ảnh và danh tính.
- 2026-12-05 · Kiểm tra CPU đạt khớp Full mAP từ thứ hạng pilot đã lưu, kiểm tra replay trần biên điểm và scale. Gradient của loss hai câu × hai ảnh tại logit bằng nhau khớp loss bốn margin. Phép thử cộng hằng theo dòng và cột giữ đúng loss tương tác. Đã tạo phiên tmux ở server để tự dựng cache và chạy khi nhận đủ dữ liệu có SHA-256.
- 2026-12-05 · Server xác minh đủ 14 phần dữ liệu, tổng 763,8 MiB, rồi bắt đầu dựng cache cảnh SigLIP 2 cho 4.952 ảnh. Log tiến độ chung lưu ở `campaign.log`, log cache ở `scene.log` và log từng seed dưới `experiments/<arm>/seed-<seed>/` trong thư mục runs của đợt này.
- 2026-12-05 · Tạo cache cảnh xong trong 99,3 giây. Warmup hoàn thành 126 bước trong khoảng 254 giây. Full mAP DEV của nền ở các epoch 2, 4 và 6 lần lượt là 60,512%, 61,903% và 60,659%. Tất cả nhánh context nhập checkpoint thắng ở epoch 4 với SHA-256 `863f588a9119dd6cd8ee0f4250d32b2df52d06458f9b31ed23d2ef1049ac13a3`. Bắt đầu mining cố định cho v12 seed 0.
- 2026-12-05 · Replay oracle trên DEV dùng nhãn chỉ để đo trần điểm, giữ nguyên Top-500 và nền. Full mAP của nền 61,903%, trần với biên ±0,12 đạt 80,439%, còn oracle chỉ điều chỉnh các ảnh đủ danh tính đạt 76,270%. Nền sai điều kiện ở 35 hạng nhất và sai danh tính ở 18. Oracle chỉ điều chỉnh ảnh đủ danh tính đưa hai số này về 9 và 22. Phép đo cho thấy còn khoảng cải thiện trong giới hạn điểm hiện tại và có đánh đổi giữa sửa điều kiện với bảo toàn danh tính. Xem `warmup/dev-ceiling.json`.
- 2026-12-05 · v12 đối chứng seed 0 hoàn thành 88 batch qua bốn epoch context. Số cặp semantic hữu hiệu mỗi epoch là 4.985, 5.189, 4.832 và 4.753, với 16 cặp DUAL và 12 cặp RELATIONAL được dùng mỗi epoch. Full mAP DEV epoch 10 đạt 61,816% so với 61,903% khi tắt context trên cùng artifact. Bắt đầu lấy điểm của 96 truy vấn TRAIN cho phép hiệu chỉnh E1.
- 2026-12-05 · Theo yêu cầu dừng sớm, sửa lịch trước khi đọc CONFIRM. Mỗi nhánh bắt đầu với seed 0. Chạy seed 21 nếu Full mAP DEV tăng, hoặc AP chỉ trên ảnh đủ danh tính tăng và mức giảm Full mAP nằm trong độ chênh giữa hai seed đối chứng. Nhánh trượt chuyển ngay sang phép thử kế tiếp. CONFIRM chấm v12 và tối đa một nhánh thắng DEV có hai seed và cao hơn nền tắt context. Giữ riêng kết quả seed 0 của các nhánh đã dừng. So sánh tương tác 2×2 còn lại được ghi là thăm dò trên DEV nếu các nhánh bị sàng lọc.
- 2026-12-05 · Khi áp dụng lịch sàng lọc, đối chứng, E1 replay và E2 đã có số DEV hai seed. Đối chứng đạt 61,816% và 62,205%. E1 đạt 61,305% và 61,092%, đồng thời mỗi seed tăng từ 19 lên 23 lỗi hạng nhất sai danh tính. Dừng E1 trước CONFIRM. E2 đạt 62,103% và 62,358%, tăng lần lượt 0,287 và 0,154 điểm Full mAP. Giữ E2 trong tập ứng viên chọn trên DEV. Trên 16 cặp gốc có đủ coverage ở DEV, số cặp H xếp đúng hai chiều của E2 là 3 và 4, so với 2 và 0 ở đối chứng. Dữ liệu các cặp này giữ cùng ảnh tham chiếu và danh tính Subject.
- 2026-12-05 · E3 đã ghi xong cả hai checkpoint trước khi chuyển bộ điều phối. Phiên chuyển lịch thoát trước khi ghi kết quả sàng lọc. Mở lại launcher trong `rcr-context-science-resume`, ghi cả đầu ra lỗi vào `campaign.log` và dùng lại các checkpoint đã lưu. E3 tăng 0,017 điểm Full mAP ở seed 0, đủ điều kiện đọc seed 21 đã có. Seed 21 giảm 0,356 điểm. AP chỉ trên ảnh đủ danh tính giảm lần lượt 0,085 và 0,623 điểm. Chuyển sang E4.
- 2026-12-05 · E4 qua sàng lọc với mức tăng Full mAP 0,397 điểm ở seed 0, rồi đạt +0,045 điểm ở seed 21. Trung bình DEV của E4 và E2 chỉ chênh 0,00044 điểm Full mAP, với E4 cao hơn. Kết quả này ghi trước khi đọc E5, E6 và CONFIRM. Bắt đầu E5 seed 0.
- 2026-12-05 · Kiểm tra riêng logit H trên cặp đúng và sai điều kiện giữa các ảnh đủ danh tính, trung bình theo 123 truy vấn DEV có coverage. v12 đạt 58,318% và 58,968%. E2 đạt 67,383% và 66,312%. E4 đạt 58,298% và 58,906%. E2 và E4 đều giữ 19 lỗi sai danh tính hạng nhất ở mỗi seed. E1 giữ nguyên độ đúng của H, làm 9,803% logit có coverage bão hòa ở seed 0 và tăng bốn lỗi danh tính ở cả hai seed. E3 chỉ giữ 5.879/19.759 cặp semantic hữu hiệu ở seed 0 dù vẫn lấy cùng ứng viên.
- 2026-12-05 · E5 qua cổng với +0,005 điểm Full mAP ở seed 0. Trung bình sau hai seed gần như bằng đối chứng. E6 tăng 0,209 điểm trung bình, sát với E4. Hai nhánh có loss tương tác giữ nguyên số cặp gốc có sai khác kép dương ở DEV so với đối chứng tương ứng. Đã khóa E4 cho CONFIRM với Full mAP DEV trung bình 62,23094%, cao hơn E2 đúng 0,00044 điểm và E6 0,01203 điểm. File `locked-confirmation.json` ghi tiêu chí, băm checkpoint và tập nhánh được chấm trước khi chạy retrieval CONFIRM.
- 2026-12-05 · Quy tắc chuyển hướng nếu pilot chưa cho thấy gain xác nhận. Khi hiệu ứng Full mAP của nhánh được chọn thiếu nhất quán qua seed hoặc CI 95% so với v12 hay nền S0 chứa 0, dừng mở rộng huấn luyện context và thử replay điểm điều kiện từ cosine giữa hai embedding SigLIP 2 nguyên bản. Replay cố định Top-500, S0, coverage và biên ±0,12. Chuẩn hóa cosine theo median và IQR trong ứng viên có coverage của mỗi truy vấn, dùng hướng dẫn gốc. Chỉ chạy replay này trên DEV để thăm dò.
- 2026-12-05 · Chấm đủ hai seed v12 và E4 trên 188 CONFIRM. Băm checkpoint khi retrieval khớp file khóa, điểm coarse, FDA và coverage giống hệt nhau. Băm mẫu ứng viên từng batch khớp đối chứng cùng seed. E4 đạt −0,001 và +0,009 điểm Full mAP so với v12. Ảnh đứng đầu đổi ở một truy vấn của seed 0, giữ nguyên tính đúng sai top-1. Dừng mở rộng huấn luyện context theo tiêu chí trên. Đã chạy replay SigLIP 2 nguyên bản trên CPU, dùng cache đã có và ngừng tại bước thăm dò DEV.

### Kết quả và quyết định

| Cấu hình | Full mAP DEV | Thay đổi so với v12, điểm phần trăm | Quyết định |
| --- | ---: | ---: | --- |
| v12 | 62,010% | — | Đối chứng |
| E1 · Scale từ TRAIN | 61,305% | −0,511 | Dừng ở sàng lọc seed 0. Replay seed 21 trước khi đổi lịch giảm 1,112 điểm. |
| E2 · Loss semantic dùng riêng hiệu chỉnh | 62,231% | +0,220 | Gain cùng chiều ở hai seed. Độ đúng xếp cặp của H tăng 7,34–9,07 điểm. |
| E3 · Cặp có khả năng đổi thứ tự | 61,841% | −0,169 | Lọc bỏ khoảng 70% số cặp đóng góp gradient semantic ở seed 0. AP cùng danh tính giảm ở cả hai seed. |
| E4 · Bỏ gradient guard | 62,231% | +0,221 | Thắng theo giá trị Full mAP khóa trên DEV. |
| E5 · Loss tương tác | 62,010% | +0,00003 | Số cặp gốc có sai khác kép dương giữ nguyên qua hai seed. |
| E6 · Tương tác × guard | 62,219% | +0,209 | Phần tương tác thêm so với hiệu ứng cộng là −0,012 điểm Full mAP, CI 95% [−0,026, +0,008]. |

| Phương án trên CONFIRM | Full mAP | Macro Full mAP | AP cùng danh tính | Full R@1 | Sai danh tính hạng nhất |
| --- | ---: | ---: | ---: | ---: | --- |
| S0 · Tắt context | 74,606% | 71,154% | 79,805% | 68,617% | 15/188 |
| v12 | 73,936% | 69,540% | 80,193% | 67,021% | 17 và 18/188 |
| E4 · Bỏ gradient guard | 73,940% | 69,534% | 80,199% | 67,021% | 17 và 18/188 |

Full mAP CONFIRM của E4 tăng 0,004 điểm so với v12, CI 95% [−0,016, +0,028], và giảm 0,666 điểm so với S0, CI 95% [−2,071, +0,517]. Khoảng tin cậy ghép cặp dùng 8.000 mẫu bootstrap trên 87 cụm album, sau khi lấy hiệu ứng trung bình hai seed theo truy vấn. AP của E4 tăng 0,395 điểm nếu chỉ xếp các ảnh đã biết đủ danh tính so với S0, trong khi có thêm 2 và 3 lỗi sai danh tính hạng nhất. Ở CONFIRM ưu tiên S0 theo Full mAP và Full R@1.

| Case CONFIRM | Số truy vấn | E4 trừ v12, điểm Full mAP | E4 trừ S0, điểm Full mAP |
| --- | ---: | ---: | ---: |
| INDIVIDUAL | 128 | +0,013 | +0,005 |
| GROUP | 16 | 0,000 | −0,050 |
| DUAL | 18 | 0,000 | −5,282 |
| RELATIONAL | 26 | −0,036 | −1,152 |

Ba case hiếm có 16–26 truy vấn. Chẩn đoán cặp đối nghịch CONFIRM còn tám cặp gốc có coverage, đều là INDIVIDUAL, và không có cặp giữ nguyên mô tả Subject. v12 và E4 cùng đạt 0/8 cho tiêu chí cả hai câu chọn đúng ảnh. Ở cùng nền và giới hạn ±0,12, oracle dùng nhãn đạt 88,556% Full mAP. Mỗi seed của v12 nằm trong dải Full mAP của 16 replay hoán vị H trong cùng mức coverage. Trần điểm cho thấy dư địa cải thiện trong Top-500, còn chất lượng H và ảnh hưởng lên lỗi danh tính cần được đo đồng thời.

E2 cải thiện độ đúng của riêng H mạnh nhất trên DEV, nhưng AP cùng danh tính sau hợp nhất chỉ tăng trung bình 0,095 điểm và Full mAP tăng 0,220 điểm, CI 95% [−0,115, +0,874]. E4 hơn E2 0,00044 điểm ở tiêu chí chọn đã khóa. E2 vì vậy chỉ có kết quả DEV trong đợt này.

Replay SigLIP 2 đóng băng đạt 63,877% Full mAP DEV, tăng 1,974 điểm so với S0, CI 95% [+0,861, +4,094] trên 29 cụm album. Full R@1 tăng từ 58,594% lên 61,719%, với bốn truy vấn được sửa và không có truy vấn đang đúng bị làm sai. AP cùng danh tính tăng 2,103 điểm. Số lỗi sai điều kiện hạng nhất giảm từ 35 xuống 27, đồng thời số lỗi sai danh tính tăng từ 18 lên 22. Có 37 truy vấn tăng AP, 8 truy vấn giảm. Hai truy vấn tăng nhiều nhất chiếm khoảng 40% mức tăng ròng.

| Case DEV | Số truy vấn | SigLIP 2 đóng băng trừ S0, điểm Full mAP |
| --- | ---: | ---: |
| INDIVIDUAL | 32 | +0,208 |
| GROUP | 32 | +3,205 |
| DUAL | 32 | +1,091 |
| RELATIONAL | 32 | +3,392 |

Trên 123 truy vấn DEV đủ coverage để đo cặp cùng danh tính, cosine nguyên bản đạt 92,131% độ đúng xếp cặp, so với 58,318% của H v12 seed 0. Trong 16 cặp đối nghịch gốc đủ coverage, số cặp mà cả hai câu chọn đúng ảnh tăng từ 2 lên 14. Phép đo dùng text và ảnh toàn cục, chưa tách được đóng góp của grounding từng Subject. Đây là kết quả thăm dò trên DEV. Tập TEST chính thức chưa được dùng. [Replay SigLIP 2](../runs/rcr-context-science-20261205/results/frozen-siglip-dev/result.json)

Log, checkpoint và cấu hình đầy đủ nằm trên server tại `/workspace/runs/rcr-context-science-20261205`. Bản sao trên T9 gồm log từng seed, bảng điểm và artifact thứ hạng của các lượt CONFIRM. [Log chiến dịch](../runs/rcr-context-science-20261205/results/campaign.log) · [CSV](../runs/rcr-context-science-20261205/results/metrics.csv) · [Số liệu theo truy vấn](../runs/rcr-context-science-20261205/results/campaign-summary.json)

### Chẩn đoán vì sao H học điều kiện yếu

Đối chiếu hậu nghiệm trên checkpoint và thứ hạng đã lưu. Các phép tính dưới đây dùng nhãn gốc để chẩn đoán. Độ đúng xếp cặp được tính trong từng truy vấn giữa ảnh đúng và ảnh đủ danh tính nhưng sai điều kiện, sau đó lấy trung bình theo truy vấn.

- **Phản ứng với đổi lệnh.** Trên 16 cặp DEV có cùng ảnh tham chiếu và danh tính, với hai câu ưu tiên hai ảnh đích đối nghịch, H v12 seed 0 thích cùng một ảnh cho cả hai câu ở 14/16 cặp. Cosine SigLIP 2 chỉ làm vậy ở 2/16 cặp. Trên tám cặp CONFIRM, H chọn cùng ảnh cho hai câu ở 7/8 và 8/8 cặp qua hai seed. Các câu gốc có thể khác cả mô tả Subject. Chẩn đoán này cho thấy H ít đổi thứ tự khi đổi câu, chưa xác định đặc trưng ảnh nào gây ra lựa chọn đó.
- **Tác động của hàm loss.** V12 dùng softplus trên chênh lệch điểm hợp nhất giữa ảnh sai và đúng, chia cho nhiệt độ 0,12. Nền S0 đã xếp đúng 83,26% trong 19.759 lượt cặp TRAIN ở seed 0 và 81,37% trong 19.403 lượt ở seed 21. Từ số cặp E3 giữ lại, ít nhất 53,50% và 50,27% toàn bộ lượt cặp tương ứng đã có margin đúng từ 0,24 trở lên trước hiệu chỉnh. Khi chênh hiệu chỉnh bằng 0, một cặp có margin nền 0,24 nhận hệ số gradient sigmoid khoảng 0,119, so với 0,5 khi chỉ dùng hiệu chỉnh. Các cặp nền xếp sai xa có thể nhận gradient lớn dù biên hiệu chỉnh không đủ để lật thứ tự. E2 chỉ bỏ S0 trong loss semantic, dùng cùng ứng viên và cùng cách chấm cuối. H tăng từ 58,32% lên 67,38% và từ 58,97% lên 66,31% trên DEV. Đây là bằng chứng can thiệp về tác động của loss.
- **Kiểm tra grounding và matching.** Đối chiếu crop dự đoán với head-ID bằng hàm supervision của repo. Trên DEV, 84/128 truy vấn gán ít nhất một crop có ID đã biết vào sai Subject, 61/128 thiếu ít nhất một ID được yêu cầu theo phép đối chiếu. Hai nhóm có giao nhau. Trên CONFIRM, chọn các truy vấn chỉ yêu cầu một danh tính, grounding tham chiếu khớp chính xác, cả hai ảnh được so chỉ có một detection có đúng ID và coverage bằng 1. Trên 32 truy vấn có đủ cặp (870 cặp), H đạt 61,26% và 64,92%. Ngay trong nhóm có thể xác minh phép ghép, H còn nhiều lỗi điều kiện. Nhóm này thiên về cảnh đơn giản và chưa đo được tác động của việc sửa mọi assignment trong gallery.
- **Tách thứ tự và độ lớn hiệu chỉnh.** Trên DEV seed 0, trong từng truy vấn, giữ nguyên tập giá trị hiệu chỉnh của H trên các ứng viên có coverage rồi phân chúng theo thứ tự cosine SigLIP 2. Full mAP tăng từ 61,816% lên 62,948%, chênh +1,132 điểm, CI 95% theo cụm album [+0,441, +2,457]. Chiều ngược lại giữ thứ tự H và lấy tập giá trị của SigLIP 2 đã chuẩn hóa, đạt 60,637%. Chuẩn hóa H bằng đúng median/IQR theo truy vấn như lượt SigLIP 2 đạt 60,756%. Sai thứ tự ứng viên mà H ưu tiên góp phần trực tiếp vào mất điểm.

H của v12 dùng token câu, patch cảnh, người đã ghép và hình học rồi chấm từ CLS. Grounding giúp định vị người, còn độ tương thích giữa người, hành động và quan hệ đi qua readout được học. Lượt này có 480 truy vấn TRAIN, 88 batch context mỗi seed và 16 cặp DUAL cùng 12 cặp RELATIONAL đối nghịch được dùng ở epoch context đầu seed 0. Đóng góp riêng của ngân sách train, độ đa dạng lệnh và từng lớp attention vẫn là giả thuyết. [Mã tái lập](../runs/rcr-context-science-20261205/results/diagnose_context.py) · [Số liệu chẩn đoán](../runs/rcr-context-science-20261205/results/context-diagnosis.json)

## Chuẩn bị lượt train v12 đầy đủ

- `main` và `origin/main` ở `3c0fc8d` (`opt`), có tối ưu ranking và catalog cặp câu đã duyệt. Hai pilot context ở trên dùng snapshot `76d80684d392edf94cbef9384384e77bc654fbaf` (`new version`). `7b44c38` (`try`) là mốc v12 còn dùng CLIP, đã dùng điểm tanh và đầu vào FAFA top-k. `8c09fbb` lưu bản bàn giao trước và các script pilot đầu tiên trong repo này.
- Người dùng chốt train v12 từ đầu và dùng v11 làm đối chứng. Tên kiến trúc là `fafa-aligned-pair-cls-v12`. Người dùng chủ động khởi chạy lượt train đầy đủ sau khi chuẩn bị cache.
- Prod dùng truy vấn gốc và nhãn đã rà soát. Catalog câu viết lại đã duyệt được dùng trong pilot ở đầu tài liệu. Dữ liệu hoán đổi Subject thuộc luồng review riêng. Dùng VAL để chọn cấu hình. Các audit hiệu năng trong hồ sơ này dùng TRAIN và VAL.

### Thiết kế v12 đã chốt

- Chuyển đồng bộ vision và text từ CLIP sang `google/siglip2-base-patch16-256` revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`. Grounding và context dùng văn bản SigLIP 2. Scene của ảnh tham chiếu và ảnh đích dùng patch SigLIP 2, còn coarse dùng embedding toàn cục native 768 chiều của hai tower. Ảnh được letterbox về 256×256 và có lưới patch 16×16. BPJDet và FAFA vẫn cung cấp phát hiện người, đặc trưng định danh và điểm FDA. Context lấy trung bình top-6 token FAFA body theo truy vấn và trộn 50/50 với pooled head khi có head hợp lệ. [Cấu hình](configs/proposed.yaml), [mô hình](src/rcr/proposed/nn/model.py).
- Warmup 6 epoch, với `tau_bg = -2` cho giai đoạn warmup lẫn context. Ownership softmax dùng background logit `0`. Text tower đóng băng trọng số gốc và có LoRA ở hai lớp cuối trong warmup. Khi vào context, lấy matching base tốt nhất của warmup, sao chép binding cho nhánh lập luận đích và đóng băng matching base cùng text. Lượt train mới dùng thư mục output riêng. [Lịch train](docs/proposed_runs.md).
- Train context, mining, validation và retrieval dùng cùng công thức bên dưới. `B` là điểm FDA sau gộp Subject, `C` là coverage, `H` là logit context. `z` dùng population std trên toàn bộ ứng viên coarse hữu hạn trong Top-500 của từng truy vấn. Sort ổn định và nối phần đuôi coarse. Warmup đặt `b = 0`. Khi bắt đầu context, mining tất định trên TRAIN lấy logit từ positive và semantic negative có coverage để ước lượng `μ = median(H)` và `σ = max(IQR(H)/1.349, 1)` với sàn `1` từ YAML. Khóa hai giá trị cho phần còn lại của lượt train và lưu trong `context_scale.json`, checkpoint, resume và cấu hình triển khai. Score schema 6 lưu cả tâm và thang đo. Replay archive schema 4/5 vẫn dùng tham số tương ứng của archive. [Hàm điểm](src/rcr/proposed/scores.py), [ranking và mining](src/rcr/proposed/ranking.py).

```text
S0 = z(B + 0.06*C) + 0.125*z(coarse)
S  = S0 + b*tanh((H - μ)/σ)  nếu C > 0
S  = S0                     nếu C = 0
b  = 0.12 trong context
```

- Mining tách ứng viên cùng danh tính sai điều kiện và ứng viên sai định danh. Dành chỗ trong ngân sách batch cho cặp truy vấn gốc RELATIONAL và DUAL cùng ảnh tham chiếu, cùng thứ tự Subject, cùng hai ảnh đích có nhãn đối nghịch và cùng nằm trong support có coverage. Ưu tiên cặp gần đầu danh sách và có khoảng cách nền mà context có thể đảo. Loss bổ sung so sánh hai câu lệnh trên từng ảnh và hai ảnh cho từng câu lệnh, dùng logit trước tanh với hệ số `0.25`. Phạt logit chuẩn hóa vượt `±1.5` với hệ số `0.04`, giữ thứ tự nền đúng trước ứng viên sai định danh với hinge `0.5`. [Sampling](src/rcr/proposed/sampling.py), [loss](src/rcr/proposed/losses.py).
- `best.pt` chọn theo checkpoint score cao nhất trên validation qua cả hai giai đoạn, ưu tiên epoch trước khi bằng điểm. Checkpoint thắng ở warmup lưu `b = 0`. `candidate_partial_id` đếm ứng viên đã lấy thật trong cả nhánh bounded. Log thêm độ bão hòa `|x| ≥ 2`, số cặp đối nghịch đủ điều kiện và số cặp được dùng theo case. Diagnostics theo dõi grounding dự đoán, số top-1 sửa được hoặc bị đảo sai và độ chính xác trên cặp đổi câu. [Train](src/rcr/proposed/train.py), [diagnostics](src/rcr/proposed/diagnostics.py).

### Cache trước lượt train đầu tiên

| Cache | Việc cần làm |
| --- | --- |
| `cache/scene-siglip2` | Tạo mới trên toàn bộ gallery của export hiện tại. Cache `cache/scene` của CLIP phục vụ đối chứng v11. |
| `cache/person-queries` | Cập nhật trên cache sẵn có. Audit tại mốc này tìm thấy 1 truy vấn TRAIN đổi nội dung và 2 shard cần trích xuất. VAL và TEST khớp index. |
| `cache/detections`, `cache/person-images` | Dùng lại BPJDet và FAFA image cache khi cùng ảnh, crop và provenance. Máy macOS cục bộ lưu FAFA image ở `cache/person-images.tar`, còn config train trỏ vào thư mục `cache/person-images`. |
| `cache/train-supervision.json` | Train tự kiểm tra khóa cache từ detection và nhãn TRAIN rồi cập nhật khi cần. Modal preflight cũng thực hiện bước này. |

Từ root của repo trên máy CUDA có môi trường `proposed`, `person-encoder` và ảnh gốc.

```bash
CONFIG=configs/proposed.yaml
.venv-proposed/bin/python -m tools.run build-cache \
  --config "$CONFIG" --cache-stage scene
.venv-proposed/bin/python -m tools.run build-cache \
  --config "$CONFIG" --cache-stage fafa-query
```

Có thể tạo cache cảnh trên Modal L4 của `vu181205/main` sau khi đồng bộ đủ ảnh gốc và export. Chạy FAFA query trên máy có môi trường FAFA. Cả hai cache phải khớp export dùng để train. Các lệnh này đã được đối chiếu với CLI. Lần cập nhật tài liệu chưa chạy chúng. [Hướng dẫn cache](docs/detection_cache.md).

```bash
RCR_MODAL_GPU=L4 .venv-modal/bin/modal run \
  --profile vu181205 --env main modal_app.py \
  --stage scene --run-id siglip2-cache --allow-gpu
```

`modal_app.py`, `tools/modal_runtime.py`, `docs/modal.md` và `tests/test_modal_tools.py` là file local bị Git ignore. Launcher local hiện ánh xạ `data.fafa_image_cache`, `data.fafa_query_cache` và `cache.supervision_cache`, và có stage `scene`. Checkout mới cần mang theo launcher tương ứng nếu chạy theo lệnh Modal ở trên.

### Kiểm chứng bản SigLIP 2

- Đã kiểm tra toàn bộ 6.692 truy vấn TRAIN và VAL bằng tokenizer đúng revision. Năm câu điều kiện quá 64 token được chia khối và giữ đủ token. Ở các ví dụ đối chiếu với checkpoint gốc, ID token và embedding text khớp. Chính sách cuối chuyển chữ thường trước tokenize, giữ attention trên cả vị trí padding trong text tower native và dùng mask hợp lệ khi tổng hợp downstream. Báo cáo ở `runs/siglip2-l4-pilot/native-parity-final.json`.
- Suite local trước lần chỉnh tiền xử lý cuối đạt 429 pass, 55 skip do CUDA không có trên máy. Sau lần chỉnh, đã đối chiếu lại text với checkpoint gốc trên CPU và kiểm tra lint, `git diff --check`. Replay hai archive v11 và v12 schema 5 tái tạo bitwise điểm và thứ hạng toàn VAL, mỗi archive 1.799 truy vấn.
- Pilot SigLIP L4 chạy 6 warmup + 2 context trên 384 TRAIN và 192 VAL, lưu được 2.405 shard cảnh của tập con và cho retrieval khớp 192 thứ hạng validation đã chọn. Pilot dùng chính sách tiền xử lý text trước lần sửa cuối. Lượt CLIP đối chứng đã dừng theo yêu cầu người dùng, vì vậy kết quả hai app chỉ ghi lại bước kiểm tra pipeline. Bản tiền xử lý cuối được xác minh trên CPU và chưa có phép đo Full mAP trên toàn VAL. [Pilot SigLIP](https://modal.com/apps/vu181205/main/ap-NHnHfJbf0rcanj8BEplVaR), [lượt CLIP đã dừng](https://modal.com/apps/vu181205/main/ap-e7TwFLb7bYE7y1VLjCqhCT).

## Các thử nghiệm dẫn đến thiết kế v12

1. Sau bàn giao ngày 2026-12-04, pilot `runs/context-v12-l4/` dùng chung hàm điểm giữa loss và retrieve. So sánh linear, tanh, tanh theo coverage, log-conditional, residual neo theo checkpoint, nhiều sampler và loss trọng số AP/Smooth-AP. Arm `expanded_conservative` dùng `log_conditional` và mining có mục tiêu được chọn trên tập nhỏ. Trên 1.799 VAL, Full mAP ba seed sau fine-tune khoảng 60,08–60,11%, so với 60,21% của v12 cùng công thức trước cập nhật và 61,08% của v11 bounded. Bảng gốc ở `runs/context-v12-l4/val_official.csv`.
2. Công thức người dùng đề xuất cho v11 dùng `x = (H + 1.765439)/4.186147` và `R = 0.18 * [log(1 - 0.8*C*sigmoid(-2*x)) - log(1 - 0.4*C)]` cộng vào `S0`. Harness xác minh công thức số học, replay và fine-tune trên hai seed. Trên toàn VAL, log cố định đạt Full mAP 60,369%, log hiệu chỉnh từ TRAIN và chọn trên DEV đạt 60,700%, v11 bounded đạt 61,082%. Trên CONFIRM, các seed fine-tune log chưa vượt checkpoint score 57,092% của v11 bounded. Xem `runs/context-v11-log-tuning/{locked_recipes,replay,finetune}.json`.
3. Mốc `7b44c38` chuyển v12 CLIP sang top-6 FAFA body và pooled head, dùng bounded score hệ số `0.16`, ngưỡng `-2` xuyên suốt và train từ đầu. Người dùng cung cấp lần chạy tại `/Users/vulong1812/runs_82c6841887ad15ccb6230c5d6d84b91a051f779a`. Đường dẫn này hiện vắng trên máy. Artifact phân tích còn ở `runs/context-7b44-analysis/`. Base matching khớp archive trên VAL. Full mAP nền 59,930%, context ở hệ số `0.16` còn 59,648%, replay với `0.12` đạt 60,288%. Tỷ lệ `|x| ≥ 2` tăng từ khoảng 4% ở các archive lên 42,8%. Chỉ 28/150 cặp được `H` chọn đúng cả hai chiều, so với 70/150 ở v11. DUAL và RELATIONAL có lần lượt 15 và 12 cặp đối nghịch hai chiều đủ điều kiện trong audit TRAIN. Dò sampling/gradient, re-center, giãn scale, giảm gain, thay attention, pooled so với top-k, loss phụ trước tanh và lịch wrong-ID guard đều được lưu. Các arm fine-tune chưa vượt v11 bounded trên toàn VAL. Xem `calibration.json`, `training_contrasts.json`, `sampled_gradients.json` và `l4-val/latest_val.json` trong thư mục phân tích.
4. Các thử nghiệm readout theo Subject, loss đối nghịch hai chiều, hình học có hướng và vùng union hai người đã chạy trên L4. Người dùng đặt ngân sách tối đa 5 giờ tổng cho loạt thử nghiệm nhỏ lúc chờ run mới. Replay thăm dò thêm readout đối nghịch vào 311 truy vấn hai Subject đạt trung bình hai seed Full mAP 61,251%, so với v11 bounded 61,082%. Đây là replay thăm dò trên VAL. Xem `runs/context-followup-l4/two_subject_replay.json`, `runs/context-geometry-l4/val_official.csv` và [hướng dẫn tái lập](scripts/experiments/context_v12/README.md).
5. Audit cho thấy thay cách gộp token hoặc hiệu chỉnh `H` giúp phần hẹp. Thiết kế đã chốt tập trung vào hai điểm có thể can thiệp cùng nhau trong lượt train mới. Đồng bộ encoder ảnh và văn bản để tăng khả năng học tương ứng điều kiện với cảnh, và cấp cặp đối nghịch hai chiều để đo được việc đổi lệnh có thực sự đổi thứ hạng đích. Lợi ích của SigLIP 2 với context cần đo trên lượt train đầy đủ, cùng evaluator và đối chứng v11 đã lưu.

## Lịch sử nghiên cứu đến ngày 2026-12-04

### Mục tiêu tại mốc bàn giao cũ

- So sánh run RCR v12 mới với v11 và điều tra vì sao validation tăng ở epoch 6–8 rồi chững lại. Đọc cả luồng từ nhãn, tạo batch, matching và loss đến retrieval, calibration và chọn checkpoint.
- Tìm giải pháp xử lý nguyên nhân hệ thống, tránh chắp vá bằng cách tăng epoch hay chỉnh tham số rời rạc. Dùng GPU **NVIDIA L4 trên Modal của người dùng** cho các lần train nhỏ và so sánh có đối chứng trước khi người dùng chạy train thật.
- Chỉ dùng các truy vấn retrieval gốc và nhãn đã rà soát trong pilot. Người dùng đang kiểm tra dữ liệu **hoán đổi Subject**. Giữ dữ liệu này ngoài train và đánh giá cho đến khi người dùng xác nhận có thể dùng. Manifest của pilot có 0 ví dụ tổng hợp hoặc hoán đổi Subject.
- Mốc này hoàn thành các job pilot dùng chung checkpoint v11 và lưu kết quả trước khi đưa công thức vào CLI chính.

Baseline của pilot là checkpoint v11 với điểm context có giới hạn. Đây là cấu hình có Full mAP tốt nhất trên replay toàn VAL trong pilot. Hai seed fine-tune đầu ra context thắng v11 gốc theo checkpoint score trên tập xác nhận nhưng đều thua chính baseline mới trước khi cập nhật trọng số. Chưa chọn một checkpoint context mới để thay v11.

### Repository và revision ở mốc cũ

| Mốc | Revision hoặc trạng thái |
| --- | --- |
| Snapshot RCR ngày 2026-12-04 | `main` tại `4367f6b7bc6fda75a28a6c7449acd64e1625bb27`, commit `dataset`. `main...origin/main` có ahead/behind 0/0 tại thời điểm chụp trạng thái. |
| Run v12 được phân tích | `6a51dc972c94f3af1c821541aa51da3594ef8fe1`, commit `edit target evidence`. Architecture `fafa-aligned-pair-cls-v12`. |
| Run v11 được phân tích | `b5e2a1ed3ea1a82d28b97c7b4206229844fa42dc`, commit `upd`. Architecture `fafa-aligned-pair-cls-v11`. |
| Các thay đổi trung gian | `ebcf98b` thêm catalog context pairs. `8729ef5` đổi mining/sampling. `6a51dc9` đổi target evidence và attention. `4367f6b` thêm luồng duyệt dataset context pairs. |
| Workspace chứa artifact | `/Volumes/T9/best_repo`, branch `main`, HEAD `e4e29923a5caad0e9b85f6a41bb107cceba8f7c7`. Đây là repo SAGE/CPR với các thay đổi local riêng. Các thư mục kết quả RCR dưới `outputs/` bị Git ignore. |

Trước khi thêm tài liệu, worktree RCR có năm file modified và không có thay đổi staged.

- `dataset/README.md`
- `labelstudio/README.md`
- `labelstudio/context_pairs/app.html`
- `labelstudio/context_pairs/app.py`
- `tests/test_context_pair_review.py`

Giữ nguyên các thay đổi có sẵn ở cả hai repo. Phiên phân tích và pilot không thay đổi source của RCR, không commit và không push. `HANDOFF.md` là file mới tại gốc RCR.

### Dữ liệu, run và đường dẫn cần giữ

- v11 tại `/Users/vulong1812/Downloads/runs_b5e2a1ed3ea1a82d28b97c7b4206229844fa42dc/proposed`.
- v12 tại `/Users/vulong1812/Downloads/runs_6a51dc972c94f3af1c821541aa51da3594ef8fe1/proposed`.
- Mỗi run có `best.pt`, `config.yaml`, `selected.yaml`, `history.jsonl`, `hard_negatives.json`, `runtime.json`, `evaluation/epoch_*/` và `selected/val/{rankings.pt,metrics.json,run.json}`. Các artifact v11 hiện có đến epoch 14 và v12 đến epoch 25. Hai run GPU gốc dùng RTX 4060, seed 0.
- Dataset canonical tại `dataset/data/final`, version `0.1.0`, 4.893 train, 1.799 VAL, 2.307 TEST. Gallery VAL có 5.684 ảnh. Mỗi truy vấn loại ảnh tham chiếu của chính nó. Full Positive là ảnh có đủ người và thỏa toàn bộ điều kiện. Báo cáo dùng AP trên thứ tự đầy đủ của gallery. `checkpoint_score = (Full mAP + macro Full mAP qua bốn case) / 2`.
- Audit `runs/data_audit_final.json` của snapshot dùng cho hai run xác nhận catalog cùng danh tính có scope đầy đủ cho 4.893 train và 1.799 VAL. Điều này xác nhận phạm vi review, còn nhãn semantic vẫn dựa vào quyết định của người duyệt.
- Catalog `dataset/data/final/context_pairs.jsonl` trong snapshot đã kiểm tra là inventory câu điều kiện viết lại cho **cùng ảnh đích**. Lúc đo, cả 859 dòng train đều `pending_generation`. Một câu viết lại được duyệt sai trên ảnh đó chỉ cung cấp nhãn cho đúng cặp câu–ảnh đó. Đây là dữ liệu ngoài phạm vi pilot hiện tại.
- Cache local tại `cache/detections`, `cache/scene`, `cache/person-queries`, `cache/person-images.tar`. ID FAFA `64ca7419706c423b85cc158571a0e17a`, scene `296b07989ca74b95a79cd22e08650442`, detection `12f87c03fab408b55ed59df620eeb1f41f8f3fc747c3936fdf4ea50d4ac6a6ba`. Fingerprint VAL của pilot `f7d03bfa85f5611850fb3e81a87fd96e6d459251b69905bc1a6af5ee9a7783c1`.

### Luồng của các run archive

1. `rcr.common.data.load_rcr_data` đọc export và split. `inference_samples` bỏ nhãn nội bộ trước khi chuyển truy vấn cho model. CLIP encode mô tả chọn người và câu thay đổi. FAFA query cache dùng điều kiện theo Subject qua `subject_conditions`. Danh tính GT, case và Full Positive là nhãn train/eval, không đưa vào scorer khi suy luận.
2. Grounding dự đoán ownership của crop tham chiếu. `exclusive_membership` nhận crop theo `tau_bg`, còn xác suất ownership dùng background logit 0. Dense coarse kết hợp nhánh identity và nhánh state qua `combine_scores` và giữ Top-500.
3. `partial_identity_matching` chọn assignment Hungarian rời rạc từ identity dự đoán. Mapping đóng băng trong scoring. `B` là điểm FAFA FDA, lấy top-6 token body theo truy vấn và pooling `subject_mean` trên Subject. `C` là coverage của assignment. `H` là điểm CLS của context reasoner. Khi không có match, `H=0`.
4. v11 dùng vector trung bình top-6 token FAFA đã chọn theo truy vấn cho target body và pooled head nếu thấy đầu. Scene đọc reference trước khi person đọc scene. v12 dùng đặc trưng body/head đã gộp cho context và đổi thứ tự attention thành person đọc reference rồi đọc scene. FDA, assignment, coverage và nền coarse được kiểm chứng giống nhau.
5. Scorer gốc tính điểm fine `B + a*C + b*H` với `binding_scale=1`. Khi `eta>0`, retrieval tính `z(fine) + eta*z(coarse)` trên phần finite của cùng Top-500, dùng population std. Sort ổn định giữ thứ tự coarse khi hòa, rồi nối đuôi coarse. Train context v12 dùng pairwise softplus trên `(B + 0.06*C + 0.05*H) / 0.1`, thiếu chuẩn hóa và coarse fusion của điểm triển khai. Rejection hinge bắt đầu ở epoch 11, chỉ phạt một số lần `H` làm xấu thứ tự wrong-ID.

#### File và entry point chính ở mốc cũ

| File trong RCR | Vai trò |
| --- | --- |
| `configs/proposed.yaml` và `tools/run.py` | YAML và entry point `train`, `retrieve`, `run`, `calibrate`. |
| `src/rcr/proposed/train.py` | `_evaluate`, `_train`, `split_reasoning_binding`, `_load_warmup_base`. Chuyển phase, đóng băng base, chọn checkpoint và lưu artifact. |
| `src/rcr/proposed/nn/model.py` | `RCRModel.encode_query`, `match_target`, `fafa_evidence`, `score_aligned_context`, `score_target`, `freeze_matching_base`. |
| `src/rcr/proposed/nn/{binding,composition,reasoning,grounding,encoders}.py` | `EvidenceBinding`, `StructuredComposition`, `FineReasoner`, grounding và text encoder. |
| `src/rcr/proposed/matching.py`, `src/rcr/proposed/scores.py` | Ownership, Hungarian assignment, pooling FDA, `linear_score_components`, `combine_scores`. |
| `src/rcr/proposed/{sampling,batch,losses}.py` | `CandidateIndex`, `sample_candidates`, `build_batch`, `compute_loss`, `_context_scores`, `rejection_hinge_loss`. |
| `src/rcr/proposed/{ranking,calibration,replay,contracts,resume}.py` | `retrieve_rankings`, `mine_hard_negatives`, `_score_target_components`, `normalize_fusion_rows`, `fuse_fine_coarse_scores`, provenance của score schema/checkpoint và resume. |
| `src/rcr/proposed/cache/{native,store,scene}.py` | Đọc token FAFA theo người được match, cache query/gallery và CLIP scene cache. |
| `src/rcr/evaluation/{evaluate,metrics}.py` | `TopMSelectionEvaluator`, `selection_metrics` và AP toàn gallery. |
| `src/rcr/dataset/context_pairs.py` và `labelstudio/context_pairs/` | Luồng review câu viết lại đang làm riêng. Không trộn thay đổi review vào công việc ranker. |
| `docs/{benchmark_protocol,proposed_method,proposed_runs,full_positive_audit,modal}.md` | Protocol, phương pháp, cách chạy, nguồn nhãn và trạng thái tích hợp Modal. |

### Chẩn đoán từ hai run gốc

| Run được chọn | Full mAP VAL | Macro Full mAP | Checkpoint score | Full R@1 |
| --- | ---: | ---: | ---: | ---: |
| v11 epoch 12 | 61,07% | 55,49% | 58,28% | 57,25% |
| v12 epoch 18 | 60,51% | 55,43% | 57,97% | 56,81% |

- Cùng VAL, cùng gallery và seed. CandidateRecall@500 chính thức của cả hai là 98,77%. Chênh lệch Full mAP v12 trừ v11 là −0,56 điểm phần trăm, khoảng tin cậy 95% theo album [−1,29 đến +0,19]. Đây là chênh lệch quan sát ở hai run, chưa đủ để khẳng định suy giảm toàn bộ phân phối.
- 32/32 tensor matching base, 10/10 tensor text, toàn bộ coarse order, Top-500 và điểm coarse, `B`, `C` giống bitwise ở hai checkpoint đã chọn. Hai lịch sử warmup giống nhau tới epoch 6. Score replay tại mọi tổ hợp `H=0` sau warmup cũng trùng nhau.
- Checkpoint score v12 epoch 6 là 56,217% với `tau_bg=0` trong `_evaluate` khi binding còn dùng chung. Khi vào context, hệ thống lấy lại frozen base tốt nhất, tách binding và dùng `tau_bg=-2`. Replay base sau chuyển phase với `H=0` đã đạt 57,544%. Epoch 8 đạt 57,725%. Khoảng **88% bước nhảy** đến từ khác biệt giao thức đo. Đến epoch 10 lựa chọn tốt nhất lại tắt `H`. V12 chỉ thêm khoảng 0,426 điểm checkpoint score so với baseline `H=0` tốt nhất tại epoch 18, v11 thêm 0,733 điểm tại epoch 12.
- Trung bình epoch 7–14, cặp semantic hữu hiệu ghi trong log giảm từ khoảng 71.854 ở v11 xuống 6.749 ở v12, trên khoảng 4.693 lượt query hữu hiệu mỗi epoch ở cả hai. Replay ước lượng khoảng 216.969 so với 39.856 cặp khác nhau trong 8 epoch. V11 dùng batch ứng viên tới 32 ảnh, còn nhánh context v12 thường ở giới hạn 4–5 ảnh. V12 lấy một negative cùng ID cho mỗi positive và tối đa một lần redraw. Tỷ lệ vi phạm trong cặp đã lấy tăng từ 17,84% với uniform đến 25,14% với redraw, nhưng số lần gặp lỗi nền vẫn giảm mạnh vì số cặp ít. Rejection wrong-ID chỉ bắt đầu epoch 11 nên không giải thích bước chuyển ở epoch 8. Negative wrong-ID khó v11 hay nằm rất gần đầu pool coarse v12, còn v12 chọn ngẫu nhiên từ pool đó.
- Khi giữ `a=.06` và `eta=.125`, tắt context cho 57,507% checkpoint score ở cả hai. Với `b=.005`, v11 đạt 58,004%, v12 đạt 57,876%. Với `b=.05` đang dùng khi train, replay chỉ còn 50,316% và 45,149%. Đây là dấu hiệu lệch hàm điểm train–retrieve và lệch thang điểm, không phải bằng chứng rằng đổi riêng hệ số sẽ làm `H` học tốt hơn.
- Trên các cặp cùng ID có coverage ở Top-500, `H` đứng riêng xếp đúng positive trước negative trung bình 76,57% ở v11 và 67,67% ở v12 trên 1.746 query đủ điều kiện. Đây là phép đo năng lực riêng của nhánh, khác với lợi ích biên trên score hoàn chỉnh.
- Audit đổi **câu điều kiện gốc** ở VAL giữ cùng ảnh tham chiếu, cùng Subject đã sắp thứ tự, cùng mô tả chọn người và hai ảnh đích. Trong 227 cặp, 217 cặp có coverage ở cả hai đích. Chọn đúng cả hai chiều đạt 173/217 với FAFA `B`, 115/217 với `H` v11 và 58/217 với `H` v12. Chênh lệch v12 so với v11 −26,3 điểm, CI [−33,6 đến −18,9]. Có 194/217 cặp thuộc INDIVIDUAL. Phép audit này dùng truy vấn gốc, không hoán đổi Subject và không cấp cặp đổi câu cho pilot L4.
- Nền chung sai hạng nhất 795/1.799 lần. Trong đó 547 ảnh đã đủ danh tính nhưng sai điều kiện, 248 ảnh thiếu danh tính. Giữ Top-500, oracle dùng nhãn danh tính cho 67,48% Full mAP, oracle chỉ sửa thứ tự điều kiện trong nhóm đủ người cho 87,76%, nền là 59,93%. Đây là trần giả định để xác định phần có khả năng cải thiện. 45 truy vấn thiếu Full Positive có coverage trong Top-500, trong đó 6 truy vấn không có Full Positive nào trong shortlist.
- Pilot CPU 2×2 trên 96 train và 96 VAL, dùng kiến trúc v11/v12 × lấy mẫu thưa/dày, dùng đặc trưng cache thật. V11 có tín hiệu `H` phân biệt cặp tốt hơn trong thử nghiệm ngắn. Tăng mật độ cặp một mình không tái lập toàn bộ lợi ích. V11/v12 đồng thời khác đầu vào, thứ tự attention và sampling nên chưa có kết luận nhân quả riêng cho mỗi yếu tố.

### Công thức replay v11 đã kiểm chứng

Dùng checkpoint v11 `best.pt`. Tách score nền cố định khỏi hiệu chỉnh do context học được, rồi đo trên chính score dùng để xếp hạng. Ký hiệu `z` là chuẩn hóa theo query trên cùng support coarse hữu hạn của Top-500, dùng population std và quy tắc eps của repository.

```text
S0 = z(B + 0.06*C) + 0.125*z(coarse)
R  = 0.16*tanh((H - 0.013627292588353157) / 4.114328861236572)
S  = S0 + R
R  = 0 khi C = 0
tau_bg = -2
```

Tâm và độ lệch chuẩn của `H` lấy từ các cặp train pilot. Phần coarse ngoài Top-500 nối lại theo thứ tự ban đầu. Các thống kê `z` luôn dùng toàn shortlist hợp lệ, kể cả khi tính bằng nhiều batch. Công thức này đã chạy trong harness/replay. `score_recipe.json` là tham số bàn giao, chưa phải YAML dùng trực tiếp với CLI RCR. Giữ SHA256 checkpoint v11 `3a90e7c92c97ae8a44e49419e3410a44e27f05c9cb41a9ef64b4fb78b64ece2e` khi tái lập.

### Pilot Modal L4 và các phương án đã thử

Pilot bắt đầu từ **checkpoint v11 đã huấn luyện context** để so fine-tune nhỏ từ cùng điểm xuất phát. Dùng 627 query train có cặp hợp lệ trong Top-500 từ 640 query chọn trước, 160 DEV thuộc 54 album và 304 CONFIRM thuộc 67 album khác. DEV/CONFIRM lấy đều bốn case. Khi tính Full mAP chung của pilot, trung bình theo case được tái trọng số theo tỉ lệ case trên VAL toàn bộ. So sánh pilot trên cùng cohort. Số toàn VAL ở bảng sau dùng evaluator chính thức.

| Nhánh seed 0 | Checkpoint score DEV tốt nhất | Kết luận thực nghiệm |
| --- | ---: | --- |
| v11 gốc / v12 gốc | 61,770% / 59,847% | Baseline archive trên DEV. |
| v11 + công thức mới, chưa fine-tune | 62,404% | Baseline mạnh để phân biệt lợi ích đổi score và lợi ích học thêm. |
| `legacy` | 61,410% | Fine-tune đối chứng với loss/score cũ trong ngân sách pilot. |
| `aligned_uniform` | 61,270% | Học theo score triển khai, lấy negative ngẫu nhiên. |
| `aligned_hard` | 61,691% | Hard mining mạnh hơn uniform trên DEV ở cùng ngân sách. |
| `aligned_ap` | 60,887% | Thêm trọng số theo mức thay đổi AP khi đảo cặp, cập nhật toàn nhánh context. |
| `ap_score_head` | 62,569% | Chỉ cập nhật MLP `reasoner.score`, LR 6e-5. Điểm tốt nhất sau 79 updates ở epoch 1. |
| `ap_slow` / `ap_more_headroom` | 61,836% / 61,767% | LR thấp hơn hoặc giới hạn context 0,24 vẫn dưới baseline mạnh. |
| Calibration global / theo cấu trúc query | 62,236% / 62,092% | Học hệ số kết hợp điểm trên nhãn train, giữ `H` v11. Cả hai dưới baseline DEV và không được chọn qua cổng DEV của job refinement. |

Trong kiểm tra sampler trước train, chọn negative khó tăng số cặp vi phạm baseline từ 642 lên 1.304 trên cùng 6.497 phép so, và số negative ở top 10 của `S0` từ 1.130 lên 2.598. Pilot chỉ refresh trong tập ứng viên train đã giữ từ Top-500, trung bình khoảng 37 ảnh mỗi query. Loss thấp hơn hoặc nhiều vi phạm hơn chưa đảm bảo Full mAP tăng.

Trên 304 query xác nhận, checkpoint score của v11 archive là 54,926%, v12 archive 56,919%, v11 với công thức mới 57,092%. `ap_score_head` đạt 56,795% và 56,766% ở seed 0 và 21, cả hai chọn epoch 1 từ DEV. So với baseline cùng công thức trước cập nhật, trung bình hai seed giảm 0,312 điểm, CI theo album [−0,673 đến −0,057]. Hai seed đều mất 2 kết quả Full R@1 so với baseline đó. Kết quả phù hợp với hiện tượng cập nhật làm suy giảm thứ hạng tốt sẵn có trong pilot nhỏ. Chưa có bằng chứng về nguyên nhân gradient, overfit hay thiếu đa dạng nhãn riêng biệt.

| Replay toàn VAL, 1.799 query | Full mAP | Checkpoint score | Full R@1 |
| --- | ---: | ---: | ---: |
| v11 archive | 61,066% | 58,277% | 57,254% |
| v12 archive | 60,509% | 57,970% | 56,809% |
| v11 + calibration global học trên L4 | 60,996% | 58,407% | 56,976% |
| **v11 + công thức có giới hạn** | **61,082%** | **58,458%** | **57,421%** |

- Công thức cố định tăng Full mAP so với v12 **+0,573 điểm**, CI [+0,076 đến +1,074]. Checkpoint score tăng +0,488 điểm, CI [−0,185 đến +1,263]. So với v11, Full mAP gần như ngang và checkpoint score +0,181 điểm với CI chứa 0. RELATIONAL giảm khoảng 0,97 điểm Full mAP so với v12, dù INDIVIDUAL, GROUP và DUAL tăng.
- Replay calibration global toàn VAL là phép phân tích bổ sung sau khi job refinement không promote. Calibration đạt điểm quan sát cao hơn v12 nhưng thấp hơn công thức cố định. Replay riêng 378 query ở 154 album chưa vào hai cohort pilot chỉ có 1 DUAL, 6 RELATIONAL, 8 GROUP và 363 INDIVIDUAL. Không dùng macro của nhóm đó để khẳng định cải thiện cho các case hiếm.
- Công thức đã được khám phá bằng các kết quả VAL trước đây. Replay toàn VAL dùng đúng archive và tham số cố định của pilot, nhưng chưa phải đánh giá TEST độc lập. Pilot nhỏ chưa cho thấy một nhánh cập nhật trọng số context có thể thay thế baseline đã chọn.

#### Modal và kiểm tra sai số

- Pipeline upload tensor đã đóng gói, dùng lại scene cache có SHA256 `2218f44576e439e0fd4030c1aec981f4c6c6c1f4e53cdf8261b93acbed19498f`. Cache person mặc định cũ trên Modal không khớp v11/v12 nên không dùng làm input matching. CLIP revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` trên `rcr-models` mã hóa 1.104 truy vấn gốc bằng L4. Worker dùng Torch 2.6.0+cu124, lượng CUDA peak được ghi là khoảng 1,60 GiB cho pilot chính.
- Lần mã hóa CLIP đầu lỗi vì tensor token còn ở CPU khi model ở GPU. `batch_frozen_clip` chuyển token/mask cùng device và lệnh kế tiếp hoàn thành.
- Lần screen đầu dừng vì max sai số `H` của pack vượt ngưỡng. Đối chiếu lại trên 80.000 cặp DEV và 152.000 cặp CONFIRM cho MAE khoảng 0,000329 và 0,000301. Tương ứng chỉ 1 và 2 cặp có sai số >0,02. V11 tái lập không đổi Full R@1 ở cả hai cohort. Checkpoint score thay đổi −0,00015 điểm phần trăm ở DEV và bằng archive ở CONFIRM. Pack dùng FP16 cho một số đặc trưng nên không yêu cầu từng `H` bitwise. Kiểm tra thêm 10.624 cặp train cho MAE điểm nền 2,75e-8 và xác nhận 100% wrong-ID đã giữ có trong shortlist đã lưu.
- Volume kết quả `rcr-runs` dưới `/_pilots/rcr-l4-original-context-20261204/{inputs,results}`. Scene đọc từ `rcr-cache`, weights CLIP từ `rcr-models`. Các lượt chạy dưới đây đã hoàn tất. [Mã hóa CLIP](https://modal.com/apps/longvuai1812/main/ap-B2UDB8Oq6j8qG5bEOuZ4yb) · [Fine-tune và xác nhận](https://modal.com/apps/longvuai1812/main/ap-KJTdbJN7RtnTre5jCF6sdF) · [Calibration](https://modal.com/apps/longvuai1812/main/ap-kikQpNVr7fHLH5VncbiO8o)

### Artifact của phiên nghiên cứu cũ

Các thay đổi code đã thực hiện là **script thí nghiệm trong workspace artifact**. Source RCR và hai run tải xuống được đọc để tái lập. `source/` trong pilot chứa snapshot `src/rcr` từ `6a51dc9` và ba file model/binding/scores của v11 để chạy đúng kiến trúc đó.

- `/Volumes/T9/best_repo/outputs/rcr_run_diagnostics/` có `analyze_runs.py`, `replay_sampling.py`, `pilot_context.py`, `controlled_change.py`, `error_budget.py`, `bounded_replay.py` và script ghi biểu đồ/tóm tắt. Bắt đầu từ `verification.json`, `epochs.csv`, `sampling_replay.csv`, `paired_bootstrap.csv`, `controlled_change_summary.csv` và `oracle_shortlist.csv`.
- `/Volumes/T9/best_repo/outputs/rcr_l4_context_pilot/` có `pack_native.py`, `prepare_text.py`, `prepare.py`, `verify_inputs.py`, `modal_pilot.py`, `train_pilot.py`, `refine_pilot.py`, `replay_full_val.py` và `summarize_results.py`. `inputs/manifest.json` và `input_verification.json` ghi provenance và nhóm dữ liệu. `score_recipe.json` chứa công thức thắng trên replay.
- `results/screen.json` ghi tất cả nhánh và lựa chọn trên DEV. `confirm.json`, `confirm_per_query.csv`, `confirm_intervals.csv` và `confirm_flips.csv` lưu kết quả xác nhận. `full_val_replay.csv` và `full_val_intervals.csv` dùng để báo cáo bảng toàn VAL. `refine_screen.json` ghi thử nghiệm học hệ số.
- `results/ap_score_head-seed0.pt` và `ap_score_head-seed21.pt` chỉ chứa state của MLP được cập nhật. Chúng có ý nghĩa khi nạp lên checkpoint v11 qua `load_trained` của harness.
- Môi trường local đang dùng `/opt/anaconda3/envs/binding-cpr/bin/python`. Modal client ở `/Volumes/T9/referential-composition-retrieval/.venv-modal/bin/modal`. Sử dụng profile được cấu hình sẵn trong workspace của người dùng với quyền đã cấp. Handoff không chứa token hay secret.

Lệnh đọc lại kết quả công thức từ artifact, chạy từ `/Volumes/T9/best_repo`.

```bash
PILOT_DIR=outputs/rcr_l4_context_pilot
RCR_REPO=/Volumes/T9/referential-composition-retrieval
V11_RUN=/Users/vulong1812/Downloads/runs_b5e2a1ed3ea1a82d28b97c7b4206229844fa42dc/proposed
V12_RUN=/Users/vulong1812/Downloads/runs_6a51dc972c94f3af1c821541aa51da3594ef8fe1/proposed
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PILOT_DIR/source/src" \
  /opt/anaconda3/envs/binding-cpr/bin/python "$PILOT_DIR/replay_full_val.py" \
  --old "$V11_RUN/selected/val/rankings.pt" \
  --new "$V12_RUN/selected/val/rankings.pt" \
  --final-dir "$RCR_REPO/dataset/data/final" \
  --results "$PILOT_DIR/results" --calibrate
```

### Kiểm thử, giới hạn và đề xuất tại mốc cũ

- Ở snapshot `4367f6b`, 6 kiểm thử CPU nhắm vào fusion, evidence alignment, sampling, hinge, gradient và import warmup base đã đạt trong 18,29 giây. Chạy với `PYTHONPATH=src:.`, `PYTHONDONTWRITEBYTECODE=1` và `pytest -q -p no:cacheprovider`. Ruff `--no-cache` đạt trên các script chẩn đoán và pilot. Công thức tính độ thay đổi AP khi đảo cặp đã được đối chiếu với AP chính xác trên mọi thứ tự nhị phân độ dài 7.
  - `tests/test_retrieval.py::test_fusion_matches_fp64_reference_and_preserves_ties_and_tail`
  - `tests/test_retrieval.py::test_aligned_evidence_is_bound_once_and_injected_into_the_assigned_slots`
  - `tests/test_training.py::test_uniform_ablation_pairs_the_positive_and_rejection_draws`
  - `tests/test_training.py::test_rejection_hinge_reduction_counts_zero_pairs_and_queries_and_masks_nonfinite`
  - `tests/test_training.py::test_predicted_person_token_context_has_finite_checkpointed_cpu_amp_gradients`
  - `tests/test_body_head.py::test_warmup_base_import_skips_warmup_and_resumes_without_source`
- Bước được đề xuất khi người dùng cho phép sửa source là tích hợp công thức thắng thành một chế độ score riêng, dùng chung trong ranking, replay và validation. Lưu đủ `tau_bg`, Top-M, support, `mu/sigma` và cap vào score schema cùng provenance. Giữ khả năng đọc artifact cũ. Kiểm tra chế độ tắt hiệu chỉnh tái tạo baseline chính xác, score độc lập với chunk size, tie/tail đúng giao thức và không dùng GT tại inference.
- Đo cuối warmup và đầu context dưới cùng ngưỡng nhận crop để so đúng. Khi cần đánh giá train đầy đủ, so ít nhất với v11 gốc, v12 gốc và **v11 với công thức thắng trước train**. Khóa cấu hình trên VAL, dùng nhiều seed và báo cáo riêng từng case, lỗi hạng đầu được sửa và kết quả đúng bị phá. Chỉ dùng TEST cho đánh giá cuối sau khi khóa cấu hình.
- Khi muốn tách nguyên nhân kiến trúc, giữ cố định nền, score, ngân sách cặp, seed và thứ tự attention. Đổi riêng evidence token FAFA sang pooled, sau đó nếu cần đổi riêng attention. Hai run cũ và pilot CPU chưa giải quyết câu hỏi nhân quả này. Các lần cập nhật toàn context trên pilot L4 chưa vượt baseline tốt nhất, vì vậy cần bằng chứng holdout trước khi mở rộng train.
- Nhánh quan hệ còn yếu. Phép đổi câu audit chủ yếu đo INDIVIDUAL. Cặp train tự nhiên hai chiều hiếm ở DUAL/RELATIONAL, lần lượt 22/16 trong 688 cặp từ nhãn gốc. Giữ dữ liệu hoán đổi Subject ngoài các lần thử trong khi người dùng review. Nếu cần bổ sung giám sát về vai và quan hệ, chờ người dùng duyệt nguồn nhãn và phạm vi được phép sử dụng.
- Phiên pilot này dùng launcher riêng vì launcher chính khi đó ánh xạ các khóa cache của schema cũ. Cập nhật launcher local cho schema hiện tại được ghi ở phần cache phía trên.
- `--warmup-base` chỉ nhập matching base đã huấn luyện và khởi tạo lại phần context trong training workflow. Muốn dùng context v11 đã học làm đối chứng thì giữ/check đúng checkpoint v11 đầy đủ hoặc tái lập qua harness đã pin code. Không suy diễn kết quả fine-tune từ v11 thành kết quả train từ đầu. Người dùng muốn xem pilot trước khi chạy train thật, nên giữ train lớn và thay đổi production cho yêu cầu kế tiếp.
