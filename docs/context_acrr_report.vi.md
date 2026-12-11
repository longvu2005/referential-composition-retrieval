# Assignment-Conditioned Residual Reasoning cho RCR

## Phương pháp

ACRR bổ sung phần dư phụ thuộc assignment vào độ tương thích từ SigLIP 2 đóng băng. Reader dùng token contextual của câu điều kiện gốc, một vector cho mỗi detection và một vector toàn ảnh. Subject Pointer lấy token tại các lần nhắc Subject. Các biến thể guided attention, token ownership và direct interaction dùng chung visual evidence. Thí nghiệm thêm tọa độ chuẩn hóa qua layer tuyến tính và có đối chứng bỏ tọa độ.

Gọi $a_{si}$ là chỉ báo người $i$ thuộc Subject $s$, $k_s$ là số người quan sát được và $n_s$ là số slot được yêu cầu. Reader $F_\theta$ cộng unary text–person và kernel cặp có thứ tự trên hai người khác nhau. Các hạng được chuẩn hóa theo số slot yêu cầu. Cạnh bao gồm thành viên cùng Subject, thành viên khác Subject và những người ngoài assignment. Scene điều kiện hóa vector người. Mỗi Subject có thể chứa nhiều người và các slot NULL vẫn nằm trong mẫu số.

Phân phối unbound lấy đều các assignment rời nhau trên toàn bộ người quan sát được và giữ số người quan sát được của từng Subject. Với $N$ người khả dụng, moment unary là $k_s/N$ và moment cặp là $k_s(k_r-\mathbf 1_{s=r})/[N(N-1)]$ cho hai người khác nhau. Dùng lại cùng kernel để lấy kỳ vọng chính xác. Kỳ vọng $\bar F$ chỉ hoán đổi phân bổ trên tập đã chọn và giữ nguyên người ngoài tập. Khi chỉ có một Subject được gán, $\bar F=F_{\mathrm{bound}}$. Mỗi thành phần bằng 0 khi không có cách gán đối chứng tương ứng.

$$
\Delta=F_{\mathrm{bound}}-F_{\mathrm{unbound}}
=(\bar F-F_{\mathrm{unbound}})+(F_{\mathrm{bound}}-\bar F).
$$

Phép phân rã này tổng quát hóa kỳ vọng và độ lệch của đầu 771 tham số từ hai hoán vị singleton sang các tập rời nhau, nhóm khác kích thước và assignment có NULL. Phần chọn người vẫn có thể mang tín hiệu nếu điều kiện đối xứng hoặc chỉ nhắc một Subject. Kernel theo tập kế thừa tính đối xứng theo thứ tự đầu vào. Chỉ số Subject dùng để nối pointer và membership. Việc thay chuỗi số trong đầu vào SigLIP 2 vẫn có thể đổi contextual token và được đo riêng. [Reader và marginal](../scripts/experiments/context_acrr/model.py) · [Đối chứng kernel](../tests/test_context_acrr.py)

Với $U$ là hợp những người quan sát được trong assignment và vector $k$
cố định, phân phối đều của ACRR cho
$\bar F=\mathbb E[F_\theta\mid U]$ và $F_{\mathrm{unbound}}=\mathbb E[F_\theta]$.
Do đó $\mathbb E[\Delta_{\mathrm{role}}\mid U]=0$,
$\mathbb E[\Delta_{\mathrm{selection}}]=0$ và
$\mathbb E[\Delta_{\mathrm{selection}}\Delta_{\mathrm{role}}]=0$.
Tổng hai phần giữ đúng toàn bộ sai khác bound–unbound. Hai phần trực
giao dưới phân phối đối chứng, còn hiệu quả trên assignment dự đoán
phụ thuộc phân phối matching và chất lượng reader.

Các đối chứng 2×2 dùng cách chấm đồng thời hai chiều của Winoground. ARO và các nghiên cứu phân rã lỗi compositional retrieval cho thấy cần đo riêng sai phân vai và sai thứ hạng giữa ảnh. Điểm riêng của ACRR là lấy kỳ vọng theo assignment người trong cùng ảnh dưới cardinality và NULL cố định, rồi đo hiệu ứng trên retrieval giữ nguyên identity matching. Bằng chứng về novelty của công thức và bằng chứng về hiệu quả retrieval cần được đánh giá riêng. [SigLIP 2](https://arxiv.org/abs/2502.14786) · [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) · [Winoground](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html) · [ARO](https://openreview.net/forum?id=KRLUvxh8uaX) · [Shared-Content Interference](https://arxiv.org/abs/2611.30538)

CORA mã hóa quan hệ qua scene graph. Grounded Image Text Matching đo lỗi
ghép chủ thể và quan hệ. Revisiting Compositionality học alignment từ
patch và token đóng băng, còn BiVLC cho thấy cần đo cả hai chiều trên
nhóm có cặp ảnh khó. Để định vị ACRR, đóng góp cần kiểm chứng là ba lần
đọc cùng một kernel, với hai kỳ vọng đúng theo tập người và số slot,
trên bài toán retrieval đã khóa matching danh tính.
[CORA](https://arxiv.org/abs/2406.11820) · [Grounded Image Text Matching](https://arxiv.org/abs/2308.01236) · [Revisiting Compositionality](https://arxiv.org/abs/2604.11496) · [BiVLC](https://arxiv.org/abs/2406.09952)

## Dữ liệu và giao thức

- TRAIN canonical gồm 4.893 query với 17.000 ảnh gallery. Một lượt fit đầy đủ đưa 12.300 hàng Full Positive và 390.053 cặp ảnh cùng ID vào objective. Những cặp ảnh này là preference có trọng số yếu từ catalog đã khớp quyết định nộp. Cả 4.893 catalog phủ toàn bộ ứng viên cùng ID theo audit. Quyết định lưu tập ảnh được chọn, nên số ảnh âm tường minh xác minh độc lập là 0. Đối chứng `verified-only` bỏ toàn bộ preference catalog. [Audit TRAIN](../runs/rcr-acrr-20261207/inputs/train-audit.json) · [Phạm vi review](full_positive_audit.md)
- Các loss đầy đủ chạm 13.536 ảnh, 469 album ảnh tham chiếu, 533 album ảnh đích và 223 cụm album. Bốn case có 3.590 INDIVIDUAL, 444 GROUP, 394 DUAL và 465 RELATIONAL. Trọng số semantic được cân bằng theo case rồi theo query. 357.208 cặp ảnh có ít nhất một assignment đối chứng về tập người hoặc phân vai. Có 842 cặp câu verified, 248 pure swap và 230 pure swap đủ hai tập quan sát được để huấn luyện assignment. [Phạm vi có assignment đối chứng](../runs/rcr-acrr-20261207/continuation/structural-support-train.json)
- Sau chuẩn hóa trong từng batch, INDIVIDUAL chiếm 35,8–36,3% trọng số semantic qua ba seed dù có 73,4% query. GROUP chiếm 19,9–20,3%, DUAL 21,8–22,3%, RELATIONAL 21,7–22,1%. Các cặp câu verified gồm 390 DUAL và 452 RELATIONAL. Trong 230 pure swap dùng trong loss, DUAL có 91 cặp và RELATIONAL có 139 cặp. [Audit trọng số và supervision](../runs/rcr-acrr-20261207/role-objectives/train-balance.json)
- Queue TRAIN gồm 96 nhóm, 49 RELATIONAL và 47 DUAL. Hai ô của ảnh gốc ở mỗi nhóm có nhãn và hash. Cả 192 ô của ảnh còn lại đang thiếu nhãn. Số nhóm **hai ảnh × hai câu** đủ nhãn để fit và ablate là 0. Biến thể **một ảnh × hai câu × hai assignment** dùng pure swap đã duyệt, khi hai tập có cùng kích thước và đều quan sát đủ thành viên. Sai phân bốn điểm loại số hạng chỉ phụ thuộc câu hoặc chỉ phụ thuộc assignment. [Queue và nhãn](../runs/rcr-context-binding-20261207/annotation-queue/) · [Mã loss](../scripts/experiments/context_acrr/train.py)
- Calibration dùng TRAIN 480 và chọn trên DEV 128. Canonical VAL có 1.799 query, 5.684 ảnh, Top-500 và hai checkpoint D+A4 khóa. VAL canonical đã được mở trong các nghiên cứu trước. TEST được giữ cho xác nhận cuối. Một pilot lịch sử đã mở 384 query với gallery 2.048 ảnh. Danh sách 1.923 query canonical ngoài pilot được xác định từ hai danh sách ID. [Giao thức](benchmark_protocol.md) · [Phạm vi TEST lịch sử](../runs/rcr-acrr-20261207/continuation/test-exposure.json)

## Sàng lọc trên DEV

Các lượt sàng lọc dùng cùng evidence, subset TRAIN lồng nhau theo case và số update được ghi theo checkpoint. Bảng dưới dùng cùng D seed 0. Baseline D+A4 đạt 65,974% và D + confidence đạt 63,957%. Biến thể Shared dùng toàn câu nhưng không phân biệt pointer giữa các Subject. Pure swap trong bảng là chẩn đoán oracle trên 66 cặp VAL có đủ detection đã căn, được lưu riêng với kết quả DEV retrieval.

| Thay đổi so với guided, set, width 32 | Tham số | Residual thay A4 có cổng, Full mAP % | D+A4 + residual, Full mAP % | Pure swap |
| --- | ---: | ---: | ---: | ---: |
| Guided | 80.128 | 63,957 | 65,776 | 41/66 |
| Pointer | 78.080 | 64,514 | 65,831 | 39/66 |
| Learned ownership | 80.128 | 64,166 | 65,460 | 41/66 |
| Direct token–person | 80.128 | 63,957 | 65,974 | 37/66 |
| Shared | 78.080 | 63,957 | 66,393 | 0/66, 66 hòa |
| Light unary | 76.032 | 63,778 | 65,319 | 41/66 |
| Attention trên cạnh | 82.176 | 63,854 | 65,614 | 37/66 |
| Width 16 | 38.528 | 63,957 | 65,999 | 42/66 |
| Width 64 | 172.544 | 64,723 | 66,089 | 42/66 |
| Bỏ tọa độ | 80.000 | 63,086 | 65,572 | 38/66 |

Shared tăng Full mAP ở một seed dù hòa toàn bộ phép đổi assignment. Kết quả này đặt giới hạn lên cách diễn giải mAP. Guided attention, ownership và reader attention trên cạnh chưa có lợi ích lặp lại trong sàng lọc. Pooler SigLIP đóng băng trên vector ROI là một đối chứng cho person stream. Nó đạt 64,460% với full residual cộng D+A4 ở hai seed D, so với 63,588% bằng ROI gốc và 64,943% D+A4. Toàn bộ các biến thể chỉ dùng một vector người mỗi detection. [Sàng lọc](../runs/rcr-acrr-20261207/continuation/screen/) · [Hiệu chỉnh bổ sung](../runs/rcr-acrr-20261207/continuation/posterior-screen/)

| Ngân sách | Quy mô định trước | Query thực sự vào loss | Cặp ảnh vào loss | DEV Full mAP % với D+A4 + residual | Pure swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 650 update | 480 | 480 | 34.417 | 66,198 | 43/66 |
| 650 update | 1.200 | 1.200 | 106.505 | 66,069 | 39/66 |
| 650 update | 2.400 | 2.398 | 129.140 | 66,192 | 38/66 |
| 650 update | 4.893 | 4.869 | 139.455 | 65,038 | 48/66 |
| 1 epoch | 480 | 480 | 34.417 | 66,299 | 40/66 |
| 1 epoch | 1.200 | 1.200 | 106.505 | 66,295 | 36/66 |
| 1 epoch | 2.400 | 2.400 | 195.332 | 65,471 | 39/66 |
| 1 epoch | 4.893 | 4.893 | 390.053 | 65,374 | 43/66 |

Ở 650 update, tập lớn nhất cho độ đúng đảo vai cao nhất nhưng Full mAP thấp hơn ba tập nhỏ. Đối chứng một epoch cũng thiếu xu hướng tăng Full mAP. Các kết quả này chưa ủng hộ giả thuyết rằng tăng quy mô của supervision hiện tại sẽ tự cải thiện retrieval. Width lớn hơn có tín hiệu biên nhỏ ở một seed và số tham số tăng hơn bốn lần so với width 16. [Số lượt và log fit](../runs/rcr-acrr-20261207/continuation/first-fits/)

| Loss, sàng lọc width 32 | D+A4 + residual, Full mAP % | Pure swap |
| --- | ---: | ---: |
| Semantic image | 66,194 | 32/66 |
| Semantic image + verified text | 64,823 | 40/66 |
| Semantic + verified text + binding, có native | 65,776 | 41/66 |
| Semantic + verified text + binding, raw residual | 65,680 | 41/66 |
| Verified-only | 65,974 | 38/66 |

Semantic-only và binding-only tạo các đối chứng cho khả năng phân vai. Ở hai seed D, binding-only cho 64,782% khi cộng full residual vào D+A4 và chọn gain 0 khi thay A4. Objective dùng kỳ vọng tập cho preference ảnh và giữ binding ở cặp verified cải thiện full residual trên DEV so với counterpart cùng reader từ 63,830 lên 64,518%. Thang native 12 đưa biên SigLIP vào softplus và đổi trọng số gradient theo biên pretrained. Trong thử nghiệm cùng budget, hiệu quả biên DEV là +0,096 điểm phần trăm và độ đúng pure swap giữ nguyên.

Công thức cổng danh tính nhân hiệu chỉnh với logistic $P(\mathrm{ID}\mid q,I)$ fit trên TRAIN. Đối chứng thứ hai fit xác suất phân vai đúng khi tập người đã chọn khớp oracle. Có 2.521 assignment đúng trong 2.559 ô đủ điều kiện ở 218 query TRAIN. Công thức hỗn hợp dùng một gain cho $p_{\mathrm{ID}}(\Delta_{\mathrm{selection}}+p_{\mathrm{role}}\Delta_{\mathrm{role}})$. Với cấu hình khóa, điểm DEV thay đổi khoảng 0,006 điểm so với full residual cộng A4. Tích xác suất điều kiện nhân danh tính giảm retrieval mạnh trên DEV. Native từ câu gốc được thử bằng cách thay đúng thành phần caption D ở fine score và giữ nguyên shortlist. Native câu gốc cùng confidence đạt 58,776% trên DEV. [Hiệu chỉnh và provenance](../runs/rcr-acrr-20261207/continuation/posterior-screen/pointer-crossover-full.calibration.json)

Khóa kiểm chứng dùng Pointer, reader set, width 32, ROI gốc, 1.885 update mỗi seed và objective đổi câu × assignment. Trên DEV ghép hai seed D, lựa chọn cộng vào D+A4 đạt 65,330%, phần vai đạt 65,150% và tổng phần dư đạt 63,830%. Chạy canonical VAL theo khóa để đo xem hiệu ứng selection có lặp lại và phân vai có chuyển được vào ranking. Các hệ số hiệu chỉnh của từng seed được fit bằng đúng quy trình TRAIN. [Khóa](../runs/rcr-acrr-20261207/continuation/selection-lock.json)

### Đối chứng lưu trữ trên cùng DEV 128 query, 1.899 ảnh

Replay dùng evaluator hiện tại, cùng thứ tự gallery và phần đuôi ranking như D+A4 khóa. Mỗi dòng là trung bình hai seed matching. Khoảng tin cậy 95% ghép theo cụm album. Macro Full mAP bằng Full mAP vì mỗi case có 32 query.

| Phương pháp | Full mAP % | Full R@1 % | ID-R@1 % | Same-ID AP % | Δ Full mAP [CI 95%], điểm |
| --- | ---: | ---: | ---: | ---: | ---: |
| D+A4 | 64,943 | 59,766 | 85,547 | 73,692 | 0 |
| D+A4 + Single | 67,384 | 62,109 | 85,938 | 75,434 | +2,441 [+0,172 đến +4,627] |
| SGTS + Single | 67,225 | 61,719 | 83,594 | 75,655 | +2,281 [−3,102 đến +6,779] |
| S3H + Single | 68,931 | 63,281 | 87,109 | 76,749 | +3,988 [+1,114 đến +6,372] |
| Head 771 | 63,186 | 55,859 | 82,031 | 72,747 | −1,758 [−5,701 đến +1,992] |
| Head 771 + Single | 67,237 | 61,328 | 84,766 | 75,958 | +2,293 [−1,840 đến +5,353] |
| D+A4 + ACRR selection | 65,330 | 60,547 | 85,547 | 73,804 | +0,386 [−0,280 đến +0,778] |
| D+A4 + ACRR role | 65,150 | 60,547 | 85,938 | 73,984 | +0,207 [−0,095 đến +0,689] |
| D+A4 + tổng residual | 63,830 | 58,594 | 86,719 | 72,272 | −1,113 [−4,088 đến +0,392] |
| Native câu gốc + residual có cổng | 58,553 | 49,609 | 81,250 | 69,657 | −6,391 [−12,542 đến −2,967] |

ACRR selection không dùng Single Subject. So với head 771 đứng riêng, lợi thế quan sát được cần đọc cùng CI và kết quả chẩn đoán vai. Các cache evidence khóa cho Single, SGTS, S3H và head 771 nằm ở cohort pilot. Bảng canonical dùng D+A4 và các ablation ACRR trên gallery đầy đủ. [Kết quả, từng case và hiệu ứng ghép cặp](../runs/rcr-acrr-20261207/continuation/dev-comparison.json)

## Chẩn đoán quan hệ

Trên các pure swap DEV có chung support và cùng assignment dự đoán, ACRR đúng 10/12 và 8/10. A4 đúng 7/12 và 7/10, SGTS 7/12 và 6/10, S3H 10/12 và 9/10, đầu 771 đúng 11/12 và 9/10. Tie tính là sai. So sánh này dùng toàn bộ tín hiệu vai của reader, kể cả khi readout retrieval khóa chỉ đọc selection. [Pure swap ghép đúng support](../runs/rcr-acrr-20261207/continuation/diagnostic/dev-pure-swap-comparison.json)

Trong canonical VAL với seed fit 0 và seed D 0, assignment dự đoán cho 257 cặp câu đủ hai Subject. Residual chọn đúng 154 cặp so với 116 của SigLIP 2 native, chênh +14,79 điểm phần trăm [CI 95% +6,73 đến +22,43]. Trên 189 cặp còn khớp assignment oracle, hiệu ứng là +17,46 điểm [+9,68 đến +29,87]. Pure swap đúng 42/67 với assignment dự đoán và 45/66 với oracle. Phép hai câu × hai assignment đúng đủ bốn đối chiếu ở 39/67. Che toàn bộ bằng chứng thị giác đưa trị tuyệt đối lớn nhất của residual xuống $1{,}91\times 10^{-6}$. Đổi tên Subject đồng bộ vẫn đổi residual trung bình tuyệt đối 0,244 trên cùng ảnh, nên bất biến hoán vị slot của kiến trúc chưa bảo đảm bất biến với chuỗi tên mới từ SigLIP 2. [Chẩn đoán và coverage](../runs/rcr-acrr-20261207/continuation/canonical/pointer-crossover-full-d0/readings.binding.json) · [CI ghép theo album](../runs/rcr-acrr-20261207/continuation/diagnostic/pointer-crossover-full-canonical-text-paired-d0.json)

Trên 32 nhóm hai ảnh × hai câu trái/phải đã kiểm bằng GT head từ archive, checkpoint khóa seed 0 đạt 1/32 với residual và 2/32 với native cộng residual ở cả hai seed matching. Native toàn ảnh đạt 0/32, A4 đạt 30/32 và 28/32. Đây là test hình học đã mở từ trước. Độ đúng trong test này chưa đủ để khẳng định chuyển giao sang quan hệ có hướng tổng quát. [Bốn điểm mỗi nhóm](../runs/rcr-acrr-20261207/continuation/diagnostic/pointer-crossover-full-spatial.json)

Trong phép đo giữ nguyên ảnh và chỉ đảo hai tập, assignment tham chiếu được ưu tiên ở 20/27 ca có hướng không gian và 9/15 ca có hướng phi không gian, trên các caption đã gắn tag và có hai tập quan sát được. Hai câu đối xứng có độ lệch swap trung bình 4,424 theo thang thô của reader. Số ca đối xứng quá ít để ước lượng khả năng tổng quát hóa, và độ lệch quan sát cho thấy checkpoint chưa bất biến theo nghĩa của các câu này. [Các ca và margin](../runs/rcr-acrr-20261207/continuation/diagnostic/pointer-crossover-full-relations.json)

Đối chứng cộng tuyến tính trực tiếp tổng hai phần dùng thang cố định và cùng lưới gain trên TRAIN. Trên canonical VAL seed fit 0 và D 0, công thức cộng vào D+A4 đạt 55,236% Full mAP, giảm 1,127 điểm [−1,594 đến −0,411]. Công thức thay A4 đạt 54,832%, giảm 1,531 điểm [−2,060 đến −0,746]. Bỏ tanh chưa khôi phục hiệu quả của tổng phần dư. [Đối chứng tuyến tính](../runs/rcr-acrr-20261207/continuation/linear-readout-val-d0.json)

### Các lần đọc và hội nhập điểm trên canonical VAL, seed fit 0 và D 0

| Điểm fine trên cùng shortlist | Full mAP % | Macro Full mAP % |
| --- | ---: | ---: |
| D+A4 | 56,363 | 54,523 |
| D + confidence, caption native đã có trong D | 55,793 | 52,894 |
| D + confidence, native của nguyên câu | 49,074 | 47,698 |
| Bound hoặc unbound thay A4, gain TRAIN bằng 0 | 55,793 | 52,894 |
| Residual thay A4, không cổng | 53,814 | 50,082 |
| Residual thay A4, có $P(\mathrm{ID})$ | 55,167 | 51,529 |
| Native của nguyên câu + residual có cổng | 48,721 | 47,020 |
| D+A4 + tổng residual | 55,635 | 52,930 |
| D+A4 + residual theo posterior của allocation | 55,607 | 52,854 |
| Tích xác suất với native | 42,706 | 44,802 |
| Tích xác suất với native + residual | 42,029 | 42,004 |

Trên ảnh cùng ID trong shortlist, residual cải thiện Brier của xác suất điều kiện từ 0,07122 xuống 0,06954 và ECE từ 0,06210 xuống 0,04946. Brier của xác suất Full trên toàn shortlist tăng từ 0,005929 lên 0,005945 và Full mAP giảm. Kết quả ưu tiên cổng hiệu chỉnh trên điểm D đã khóa cho nghiên cứu hiện tại. Cấu hình readout bound và unbound chọn gain 0 trên TRAIN, mặc dù vẫn có tín hiệu phân biệt trong phép đo cặp câu trên một ảnh. [Metric và calibration](../runs/rcr-acrr-20261207/continuation/canonical/pointer-crossover-full-d0/run.json) · [Chi tiết ranking](../runs/rcr-acrr-20261207/continuation/canonical/pointer-crossover-full-d0/metrics.json)

Trung bình hai seed D cho cùng checkpoint fit seed 0, `D + confidence`
đạt 55,904% Full mAP, dùng tổng residual có cổng thay A4 đạt 55,365%,
và dùng xác suất tích với native cùng residual đạt 41,927%. Cách cộng
residual vào D+A4 theo posterior phân vai đạt 55,788% so với 55,819%
khi dùng riêng cổng danh tính. [Bảng ablation theo hai seed D](../runs/rcr-acrr-20261207/canonical-resume/ablations-val-summary.json)

## Hoàn tất canonical VAL với ba seed fit

Đã chấm đủ 1.799 query và 5.684 ảnh cho sáu tổ hợp seed ACRR 0/7/21 và
seed D 0/21. RTX 4060 tính điểm ACRR trên Top-500 đã khóa. Đưa hai lượt
fit seed 21 sang evaluator trên Mac sau lỗi `Illegal instruction` ở PyTorch
CPU trên máy GPU. Lượt fit seed 0, D seed 21 chạy được trên cả hai máy và
khớp từng thứ hạng đã lưu cùng tất cả metric. Giao thức giữ khóa cũ, trung
bình các seed trên cùng query rồi bootstrap 8.000 lần theo 80 cụm album.
[Khóa cũ](../runs/rcr-acrr-20261207/continuation/selection-lock.json) · [Kết quả đủ seed](../runs/rcr-acrr-20261207/canonical-resume/)

| Canonical VAL | Full mAP % | Macro Full mAP % | Full R@1 % | ID-R@1 % | Same-ID AP % | Δ Full mAP, điểm [CI 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D+A4 | 56,514 | 54,376 | 51,918 | 79,794 | 68,229 | 0 |
| D+A4 + selection | 56,463 | 54,218 | 51,983 | 79,841 | 68,114 | −0,051 [−0,282 đến +0,173] |
| D+A4 + role | 56,414 | 54,089 | 51,668 | 79,906 | 68,061 | −0,100 [−0,210 đến −0,013] |
| D+A4 + tổng residual | 55,852 | 52,861 | 51,130 | 79,767 | 67,542 | −0,662 [−1,032 đến −0,315] |

| Full mAP % | INDIVIDUAL (1.320) | GROUP (168) | DUAL (149) | RELATIONAL (162) |
| --- | ---: | ---: | ---: | ---: |
| D+A4 | 57,680 | 51,647 | 51,530 | 56,647 |
| D+A4 + selection | 57,691 | 51,706 | 51,690 | 55,783 |
| D+A4 + role | 57,680 | 51,647 | 51,115 | 55,915 |
| D+A4 + tổng residual | 57,476 | 51,394 | 49,351 | 53,223 |

Tổng residual giảm ở cả sáu tổ hợp seed. ID-R@1 đổi −0,028 điểm [−0,938
đến +1,042], trong khi Same-ID AP giảm 0,687 điểm [−1,185 đến −0,245].
Macro Full mAP giảm 1,515 điểm [−2,249 đến −0,967]. Trên GROUP, selection
tăng 0,059 điểm [−0,728 đến +0,919]. Chỉ có năm query VAL với nhiều thành
viên ở hai Subject, trong đó bốn query lệch kích thước. Cả năm thuộc
cùng một cụm album, nên số liệu chỉ mô tả cohort này. Tương tự, hai ca
đối xứng được gắn nhãn thuộc một cụm album.
[Selection và nhóm nhiều thành viên](../runs/rcr-acrr-20261207/canonical-resume/selection-val-summary.json) · [Role](../runs/rcr-acrr-20261207/canonical-resume/role-val-summary.json) · [Tổng residual và CI](../runs/rcr-acrr-20261207/canonical-resume/residual-val-summary.json)

Reader 78.080 tham số mất 73,2–76,7 µs trên mỗi ứng viên, tương đương
36,6–38,4 ms cho 500 ứng viên trên RTX 4060. Phép đo gồm tra đặc trưng,
native và ba lần đọc từ cache. Chi phí mã hóa ảnh, văn bản, grounding và
matching nằm ngoài phép đo. D+A4 + Single, SGTS + Single, S3H + Single và
head 771 được đối chiếu trên cùng DEV và gallery 1.899 ảnh. Các kho đặc
trưng của bốn đối chứng này chỉ phủ cohort pilot. Bảng VAL đầy đủ dùng
D+A4 làm nền.
[Bảng DEV theo giao thức chung](../runs/rcr-acrr-20261207/continuation/dev-comparison.json) · [Các lượt đo RTX 4060](../runs/rcr-acrr-20261207/canonical-resume/selection-val-summary.json)

### Kiểm tra lỗi phân vai và danh tính

Trên canonical VAL, pure swap với assignment dự đoán đúng 39–43 trong
66–67 cặp đủ support tùy tổ hợp seed. Ma trận hai câu × hai assignment
đúng đủ bốn biên ở 39–42 cặp. Hai phép đo dùng cùng một ảnh cho mỗi cặp.
[Binding theo seed](../runs/rcr-acrr-20261207/canonical-resume/verification.json)

Dùng danh tính GT chỉ để chặn phần bù trên ảnh sai người cải thiện tổng
residual 0,082 và 0,032 điểm Full mAP ở hai seed D. Với cùng cổng oracle,
đọc lại cả assignment dự đoán và assignment GT trên CPU, giữ nguyên
SigLIP, hộp BPJDet, shortlist và hệ số TRAIN. Assignment GT cải thiện
0,306 điểm [−0,017 đến +0,801] và 0,165 điểm [−0,184 đến +0,641]. So với
D+A4, tổng residual còn giảm 0,358 và 0,472 điểm. Mức phục hồi có CI cắt
qua 0, còn phần suy giảm của reader cùng ID vẫn thấy ở cả hai seed D.
[Oracle D seed 0](../runs/rcr-acrr-20261207/canonical-resume/identity-oracle-d0.json) · [Oracle D seed 21](../runs/rcr-acrr-20261207/canonical-resume/identity-oracle-d21.json)

## Loss phân vai và tọa độ trên cạnh

Ba thử nghiệm dùng cùng Pointer/Set 78.080 tham số, đủ 4.893 query TRAIN
và 1.885 update. Loss bốn biên áp dụng riêng cho 230 pure swap đã duyệt
với hai tập quan sát đủ. Regularizer đổi tên dùng 859 câu TRAIN có hai
Subject, trong đó 852 có assignment quan sát được. Đổi số và pointer
đồng bộ chỉ khi huấn luyện. Ở nhánh tọa độ tương đối, cạnh $i\to j$ nhận
$W(b_j-b_i)$ từ cùng bốn tọa độ hộp. Kỳ vọng bound–unbound khớp vì hình
thức kernel vẫn gồm các hạng unary và cặp.
[Giao thức](../runs/rcr-acrr-20261207/role-objectives/protocol.md) · [Mã loss](../scripts/experiments/context_acrr/train.py)

| DEV 128, seed fit 0, hai seed D | Full mAP % | Same-ID AP % | ID-R@1 % | Pure swap | Hai ảnh × hai câu trái/phải |
| --- | ---: | ---: | ---: | ---: | ---: |
| D+A4 | 64,943 | 73,692 | 85,547 | — | 30/32 và 28/32 |
| ACRR gốc + D+A4 | 63,830 | 72,272 | 86,719 | 11/14 và 9/12 | 2/32 và 2/32 |
| Loss bốn biên + D+A4 | 63,614 | 72,029 | 86,328 | 11/14 và 9/12 | 2/32 và 2/32 |
| Bốn biên và đổi tên + D+A4 | 63,607 | 71,992 | 86,328 | 10/14 và 8/12 | 2/32 và 2/32 |
| Bốn biên và cạnh tương đối + D+A4 | 65,042 | 73,450 | 87,891 | 11/14 và 9/12 | 3/32 và 3/32 |

Nhánh cạnh tương đối tăng Full mAP 1,212 điểm [0,031 đến 3,282] so với
ACRR gốc. Hiệu ứng so với D+A4 là +0,099 điểm [−2,184 đến +1,564].
Phạt đổi tên giảm độ lệch tương đối của residual từ 12,7–13,6% xuống
6,9–7,4% so với cùng loss bốn biên. Full mAP của hai nhánh đó đều thấp
hơn bản gốc trên DEV. Cột ngoài cùng chỉ chấm điểm ngữ nghĩa SigLIP 2
cộng residual ở 32 nhóm trái/phải đã mở từ trước. Các cột retrieval dùng
cùng Top-500 DEV và điểm nền D+A4.
[Từng seed, metric ghép cặp và ma trận 2×2](../runs/rcr-acrr-20261207/role-objectives/role-comparison.json)

Lặp nhánh tọa độ trên cạnh với seed fit 7 và 21. Full mAP DEV trung bình
ba seed là 64,703%, tăng 0,770 điểm [−0,085 đến +2,168] so với ACRR gốc
và giảm 0,241 điểm [−2,072 đến +0,933] so với D+A4. Hiệu ứng theo fit seed
lần lượt là +1,212, −0,131 và +1,229 điểm so với ACRR gốc. Pure swap trên
cùng support tăng từ 58/78 lên 64/78 lượt chấm. Số nhóm hai ảnh × hai câu
trái/phải đúng theo seed fit lần lượt là 3, 0 và 9 trên 32 ở cả hai seed D.
Khóa ba checkpoint, calibration từng seed và Top-500 trước lượt chẩn đoán
trên canonical VAL.
[DEV ghép theo seed và album](../runs/rcr-acrr-20261207/role-objectives/relative-replicates-dev.json) · [Khóa canonical](../runs/rcr-acrr-20261207/role-objectives/canonical-lock.json)

Audit lại queue TRAIN theo đúng ảnh tham chiếu, ảnh đích, câu và tập
danh tính theo Subject. Trong 96 nhóm, cả 192 ô của ảnh thứ hai vẫn thiếu
phán quyết. Harness hỗ trợ ablation `--image-crossover off`, `contrast`
và `strict` khi có đủ nhãn hai ảnh × hai câu. Kiểm thử kiểm tra hai cách
xếp thứ tự ô dương và loss bốn biên. Dữ liệu thật trong lượt này cho
0 nhóm đã xác minh đủ bốn ô.
[Audit từng ô](../runs/rcr-acrr-20261207/role-objectives/queue-audit.json) · [Kiểm thử ACRR](../tests/test_context_acrr.py)

### Chuyển giao tọa độ trên cạnh sang canonical VAL

Sáu lượt dùng cùng export, thứ tự gallery, Top-500, bảng assignment và
điểm nền khóa. Mọi điểm ACRR được tính trên RTX 4060 rồi replay bằng
evaluator của repository trên Mac. Chữ ký SHA-256 khớp từng file điểm và
binding. Bảng VAL so cả recipe loss bốn biên và tọa độ trên cạnh với recipe
ACRR gốc. So sánh riêng vị trí của projection ở cùng loss nằm trong bảng DEV.
[Khóa](../runs/rcr-acrr-20261207/role-objectives/canonical-lock.json) · [Kiểm tra điểm GPU](../runs/rcr-acrr-20261207/role-objectives/canonical-gpu-sha256.txt)

| Canonical VAL | Full mAP % | Macro Full mAP % | Full R@1 % | ID-R@1 % | Same-ID AP % | Δ Full mAP so với D+A4, điểm [CI 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D+A4 | 56,514 | 54,376 | 51,918 | 79,794 | 68,229 | 0 |
| D+A4 + tổng residual ACRR gốc | 55,852 | 52,861 | 51,130 | 79,767 | 67,542 | −0,662 [−1,032 đến −0,315] |
| D+A4 + tổng residual cạnh tương đối | 56,078 | 53,494 | 51,278 | 79,757 | 67,722 | −0,436 [−0,686 đến −0,157] |
| D+A4 + selection cạnh tương đối | 56,481 | 54,354 | 51,946 | 79,665 | 68,195 | −0,033 [−0,253 đến +0,183] |
| D+A4 + role cạnh tương đối | 56,400 | 54,060 | 51,705 | 79,943 | 68,046 | −0,114 [−0,250 đến +0,033] |
| Tổng residual cạnh tương đối thay A4, có cổng | 55,554 | 51,951 | 50,686 | 79,628 | 67,279 | −0,960 [−1,381 đến −0,560] |

| Full mAP % | INDIVIDUAL | GROUP | DUAL | RELATIONAL |
| --- | ---: | ---: | ---: | ---: |
| D+A4 | 57,680 | 51,647 | 51,530 | 56,647 |
| D+A4 + ACRR gốc | 57,476 | 51,394 | 49,351 | 53,223 |
| D+A4 + cạnh tương đối | 57,490 | 51,456 | 50,823 | 54,206 |

So ghép với ACRR gốc, tổng residual cạnh tương đối tăng 0,226 điểm Full
mAP [+0,059 đến +0,431], 0,633 điểm Macro Full mAP [+0,187 đến +1,180]
và 0,180 điểm Same-ID AP [+0,013 đến +0,357]. RELATIONAL phục hồi
0,983 điểm [+0,157 đến +1,612] so với ACRR gốc, còn thấp hơn D+A4 2,441
điểm [−4,336 đến −0,507]. Pure swap trên assignment dự đoán đạt 244/399
lượt chấm, so với 249/399 của ACRR gốc. Phép strict hai câu × hai
assignment đạt 241/399 so với 240/399. Các mẫu số gộp sáu tổ hợp seed trên
cùng các nhóm, có phép lặp theo seed. Reader giữ 78.080 tham số và mất
36,5–38,2 ms/query cho Top-500 từ cache trên RTX 4060.
[Sáu lượt và CI theo album](../runs/rcr-acrr-20261207/role-objectives/canonical-comparison.json) · [Biểu đồ](../runs/rcr-acrr-20261207/role-objectives/paired-canonical-full-map.png)

Trên các nhóm gắn tag, tổng residual cạnh tương đối đổi −0,583 điểm Full
mAP ở 30 ca có hướng không gian và −2,906 điểm ở 16 ca có hướng phi
không gian. Khoảng tin cậy rộng ở cả hai nhóm. Hai ca đối xứng và năm
ca nhiều thành viên ở hai Subject mỗi nhóm chỉ phủ một cụm album, nên
báo điểm quan sát và để trống CI.
[Chẩn đoán theo loại quan hệ và số thành viên](../runs/rcr-acrr-20261207/role-objectives/canonical-comparison.json)

Giữ ACRR làm hướng nghiên cứu và D+A4 làm recipe production. Cạnh tương
đối cải thiện retrieval so với ACRR gốc, trong khi pure swap trên
canonical VAL và RELATIONAL so với D+A4 vẫn hạn chế. Bằng chứng ưu tiên
cho vòng sau là bốn phán quyết đã xác minh của từng cặp ảnh TRAIN, đặc
biệt ở quan hệ có hướng và đối xứng. Canonical TEST có 0 lượt chấm trong
chiến dịch ACRR. Bộ kiểm thử lõi có 121 pass và 1 skip CUDA trên Mac,
gồm 14 kiểm thử ACRR. Suite đầy đủ trong lượt replay ghi bốn lỗi cũ của
launcher Modal. Smoke CLI xác nhận bật hoặc tắt loss 2×2 cập nhật đúng
audit số nhóm và ảnh.
[Kiểm thử lõi](../runs/rcr-acrr-20261207/role-objectives/pytest-core-final.log) · [Lỗi Modal đã có](../runs/rcr-acrr-20261207/role-objectives/pytest-all-resume.log) · [Smoke 2×2](../runs/rcr-acrr-20261207/role-objectives/crossover-smoke.log)
