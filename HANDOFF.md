# Bàn giao nghiên cứu RCR

Cập nhật ngày 2026-12-05 theo giờ Việt Nam. Repository làm việc là `/Volumes/T9/referential-composition-retrieval`. Các artifact của phiên nghiên cứu trước nằm dưới `/Volumes/T9/best_repo/outputs/`. Hai đường dẫn thuộc hai repository khác nhau.

## Pilot giám sát H bằng câu đúng và câu viết lại

Dùng checkpoint warmup, Top-500 và pool ứng viên theo seed của pilot RTX 4060 ngay dưới đây. Mã chụp từ `76d80684d392edf94cbef9384384e77bc654fbaf` nằm trong `/workspace/runs/rcr-context-pairs-rtx4060-20261205`. Bản bàn giao kết quả trên T9 tại `/Volumes/T9/runs/rcr-context-pairs-rtx4060-20261205`.

- Tập con dùng 480 TRAIN, 128 DEV và 188 CONFIRM. Đối chiếu catalog SHA-256 `b1e7cf3fb199a115b6f9c5aa1ec8edf3507ff02ed62f20b199a549064c3e29ec` được 233 cặp TRAIN, 60 DEV và 42 CONFIRM. Hai câu của một cặp giữ nguyên ảnh tham chiếu, mô tả Subject, ảnh đích và assignment. TEST chính thức nằm ngoài pilot. CONFIRM tách album khỏi TRAIN và DEV, đã dùng ở pilot trước. [Catalog](dataset/data/final/context_pairs.jsonl)
- **A · Loss cùng câu** chấm logit H trước tanh cho ảnh đúng và ảnh đủ danh tính nhưng sai điều kiện. **B · Thêm cặp câu viết lại** cộng thêm softplus của `(H_câu_sai - H_câu_đúng) / 0,12` với trọng số 1 trên cặp có coverage. Cả hai nhánh dùng cùng lịch bốn epoch, 88 bước mỗi seed, cùng loss phụ v12 và cùng khóa scale đã đo từ TRAIN. B chạy loss bổ sung trong luồng RNG riêng để giữ lịch dropout của loss chung. Checksum các batch dùng kiểm tra ứng viên trùng nhau.
- Điểm chính dùng S0 cộng hiệu chỉnh H với biên ±0,12. S0 đã chứa điểm state SigLIP 2 đã học trong coarse. Đối chứng thêm (S_0), v12 cũ và (S_0 +) cosine SigLIP 2 nguyên bản. Replay kết hợp chọn hệ số H từ tập `{0, 0.25, 0.5, 1}` theo Full mAP DEV, ưu tiên hệ số nhỏ khi hòa và khóa trước CONFIRM.
- Sàng lọc theo A/B ở seed 0. Chạy seed 21 nếu B tăng độ đúng phân biệt câu hoặc tăng Full mAP DEV. Nếu cùng không tăng, dừng huấn luyện bổ sung và chỉ chấm cặp câu giữ riêng trên CONFIRM. Ước lượng khoảng tin cậy ghép cặp theo cụm album. Báo cáo AP giữa các ảnh cùng danh tính, lỗi sai người, độ đúng xếp hai câu trên cùng ảnh và đối chứng chỉ đọc văn bản. Phép đo một ảnh × hai câu dùng hai nhãn đã duyệt, còn phép đảo vai hai ảnh đủ bốn nhãn cần thêm dữ liệu.

### Nhật ký pilot câu viết lại

- 2026-12-05 · Đã xác nhận server RTX 4060 rảnh và khớp dữ liệu pilot trước. Gói đầu vào gồm manifest và 286 ảnh tham chiếu gốc, tổng 95,7 MiB. Khởi chạy nhánh A seed 0 từ pool lưu sẵn. Hoàn thành 88 bước và ghi Full mAP DEV 62,077% ở epoch context cuối.
- 2026-12-05 · Tải checkpoint FAFA phát hành, kiểm tra SHA-256 đối chiếu bản cục bộ. Trích FAFA cho câu mới bằng các crop gốc và code đúng commit. Dùng checkpoint bao gồm đầy đủ trọng số vision và Q-Former, dựng cấu trúc từ source rồi nạp trực tiếp để tránh lưu thêm các checkpoint khởi tạo. Trước khi dùng cache bổ sung, đối chiếu từng vector từ sáu câu gốc với cache đang dùng.
- 2026-12-05 · Dựng khung mô hình FAFA trên thiết bị meta sau khi hàm khởi tạo trọng số CPU gặp lỗi `Illegal instruction`. Nạp đầy đủ trọng số với checksum `ce95da11b7624930d701d3f1e1b771014439c4059fa6798e82dce3973fcf7b71`. Kiểm tra sáu câu gốc cho cosine nhỏ nhất 0,9999993 và sai lệch thành phần lớn nhất 0,000231 so với cache cũ. Hoàn tất 335 vector truy vấn (hai Subject mỗi truy vấn) cho catalog pilot, ghi riêng `negative-fafa.pt`. Nhánh B seed 0 vượt epoch context đầu với assignment được dùng chung cho hai câu.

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

## Trạng thái để tiếp tục

- Source v12 hiện ở `76d80684d392edf94cbef9384384e77bc654fbaf` (`new version`). `main` khớp `origin/main` và worktree sạch trước khi cập nhật tài liệu này. `7b44c38` (`try`) là mốc v12 còn dùng CLIP, đã dùng điểm tanh và đầu vào FAFA top-k. `8c09fbb` lưu bản bàn giao trước và các script pilot đầu tiên trong repo này.
- Người dùng chốt train v12 từ đầu và dùng v11 làm đối chứng. Tên kiến trúc là `fafa-aligned-pair-cls-v12`. Yêu cầu gần nhất là kiểm tra code, lưu lịch sử và để người dùng chủ động chạy. Các lượt GPU thử nghiệm đã kết thúc hoặc đã được dừng. Bản SigLIP cuối đang chờ lượt train đầy đủ và còn hai bước chuẩn bị cache bên dưới.
- Prod dùng truy vấn gốc và nhãn đã rà soát. Dữ liệu hoán đổi Subject và câu viết lại thuộc luồng review riêng, chờ người dùng xác nhận trước khi đưa vào thí nghiệm. Dùng VAL để chọn cấu hình. Các audit hiệu năng trong hồ sơ này dùng TRAIN và VAL.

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

## Các thử nghiệm dẫn đến thiết kế hiện tại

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
