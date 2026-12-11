# Suy luận ngữ cảnh gắn với Subject trong RCR

Ngày 07-12-2026. Các lượt học và mã hóa mới chạy trên RTX 4060 8 GiB. Các lượt replay dùng evaluator của repo và điểm nền đã khóa. Mã thí nghiệm, bảng điểm theo seed, checkpoint, thứ hạng và toàn bộ lưới hiệu chỉnh được lưu trong các thư mục riêng. [Mã](../scripts/experiments/context_binding/) · [Run](../runs/rcr-context-binding-20261207/) · [Bảng đầy đủ](../runs/rcr-context-binding-20261207/leaderboard.csv)

## Kết luận

SGTS có hai vấn đề khác nhau trên RELATIONAL. Trên phần Top-500 cùng danh tính có support, H thô của SGTS phân biệt ảnh đúng điều kiện tốt hơn H của S3H theo nhãn benchmark. Khi đưa H vào thứ hạng chung, SGTS đẩy nhiều ảnh sai danh tính lên trên ảnh dương hơn. Đặt cổng theo nhãn danh tính thật để chẩn đoán thu hẹp mức mất DEV từ **−4,73 xuống −0,10 điểm** và đổi mức mất VAL 325 từ **−4,94 thành +1,00 điểm**. Trong khi đó, phần điểm đổi dấu theo vai của SGTS phân biệt ảnh cùng danh tính kém hơn H đầy đủ, và chỉ đạt khoảng ngẫu nhiên trên pure swap của VAL 325. Cần xử lý đồng thời cách hợp nhất điểm và khả năng chuyển giao của bằng chứng vai. [Replay can thiệp](../runs/rcr-context-binding-20261207/phase1/integration.json) · [Đối chứng H thô](../runs/rcr-context-binding-20261207/phase1/factorial.json)

Ứng viên mới gần nhất với tiêu chí DEV dùng mã vai phản đối xứng, đầu năng lượng 771 tham số, bộ hiệu chỉnh theo danh tính và Single Subject đã khóa. Qua ba seed, DEV đạt **+2,39 Full mAP** [−2,34 đến +5,37], **−0,12 RELATIONAL** [−9,46 đến +7,34] và **−1,56 ID-R@1** điểm phần trăm. Cả ba seed giảm RELATIONAL trên hai cohort chẩn đoán đã mở. Đây là ứng viên để phân tích và chưa đủ căn cứ để thay D+A4 hoặc trình bày như một phương pháp SIGIR đã được xác nhận. S3H + Single vẫn là mốc hiệu năng mạnh của recipe đã khóa. [Cấu hình](../runs/rcr-context-binding-20261207/nuisance-control/results.json) · [Hiệu ứng ghép qua ba seed](../runs/rcr-context-binding-20261207/nuisance-replicates-diagnostics/paired-summary.json)

## 1. Giao thức

- Giữ hai checkpoint D+A4 seed 0 và 21, export, ID truy vấn, thứ tự gallery, Top-500, membership, assignment, score nền và confidence theo từng seed. Toàn bộ thứ hạng D+A4 replay khớp archive. Khôi phục H đảo từ `2*h_unbound - h_bound` có sai khác làm tròn dưới dung sai và giữ exact rankings. Mọi phép so hai Subject dùng cùng support của A4 và SGTS. [Khóa baseline](../runs/rcr-context-reasoner-20261206/baseline-lock.json) · [Replay](../runs/rcr-context-binding-20261207/phase1/factorial.json)
- Học selector và đầu năng lượng bằng các nhóm canonical TRAIN có crop đã căn theo head-ID. Hiệu chỉnh từ TRAIN 480 bằng điểm benchmark, phát triển trên DEV 128. CONFIRM 188 và VAL 325 chỉ dùng chẩn đoán với hệ số đã khóa. Toàn bộ 1.799 truy vấn canonical VAL đã có thứ hạng trong archive cũ. Số lượt TEST canonical trong chiến dịch là **0**. [Giao thức benchmark](benchmark_protocol.md) · [Khóa chẩn đoán](../runs/rcr-context-binding-20261207/locks/diagnostic-protocol.json)
- CI 95% dùng 8.000 mẫu bootstrap theo cụm album, ghép baseline và arm trên từng truy vấn trước khi gộp seed. DEV có 32 truy vấn mỗi case nên Macro Full mAP bằng Full mAP. Các kết quả điều chỉnh hoặc chọn sau khi quan sát DEV được ghi là thăm dò.

## 2. Chẩn đoán SGTS

### Điểm H hay hiệu chỉnh điểm

Với cả ba H, tính $E=(H_b+H_s)/2$, $B=(H_b-H_s)/2$ và $X=E-\operatorname{median}_q E+B$. So cùng công thức $S=S_D+0{,}48g+\lambda\,g^\eta\tanh(cX/s)$. Thang $s$ dùng RMS TRAIN hoặc độ lệch chuẩn hai thứ tự trong từng truy vấn. Mỗi tổ hợp H, normalization và cổng nhận 30 lượt hiệu chỉnh trên cùng TRAIN. Các điểm kiểm can thiệp cố định $\lambda=1{,}44$ và thay riêng $c\in\{0{,}25,1,4\}$, $\eta\in\{0,1\}$. [Bảng factorial, fixed và calibrated](../runs/rcr-context-binding-20261207/phase1/factorial.json)

| H, RMS TRAIN | Cổng | c = 0,25 | c = 1 | c = 4 | Hiệu chỉnh TRAIN |
| --- | ---: | ---: | ---: | ---: | ---: |
| A4 | g | −0.55 | +0.06 | +0.14 | +1.01 |
| A4 | 1 | −0.49 | +0.06 | −0.24 | +2.60 |
| S3H | g | +0.61 | +3.17 | +2.76 | +1.40 |
| S3H | 1 | +1.35 | +2.40 | −0.62 | +3.75 |
| SGTS | g | −2.81 | −2.77 | −3.37 | −4.49 |
| SGTS | 1 | −5.14 | −4.43 | −6.24 | −6.09 |

Trên DEV, H thô với cùng normalization theo RMS TRAIN, cùng cổng và cùng scale $c=1$ cho RELATIONAL **−2,77** điểm với SGTS và **+3,17** với S3H, chênh **5,94 điểm**. Sau hiệu chỉnh cùng ngân sách, nhánh SGTS có cổng đạt −4,49 RELATIONAL và S3H +1,40. Bỏ cổng ở scale cố định $c=1$ làm SGTS giảm thêm 1,66 điểm. SGTS vẫn kém với cổng chung và trên các scale kiểm tra, vì vậy khác biệt ở H cho các ứng viên cạnh tranh cũng quan trọng. [Chi tiết theo seed và CI](../runs/rcr-context-binding-20261207/phase1/factorial.json)

### Cùng assignment, cùng bằng chứng và cùng ảnh

Trong các cặp ảnh đúng và sai theo nhãn benchmark, giữ danh tính và support cố định, AUC query-balanced của H trên DEV seed 0/21 là **81,9/83,3% SGTS**, **73,6/73,2% S3H**, **65,7/64,4% A4**. Với SGTS, chỉ giữ $E$ cho **81,7/83,1%**, còn chỉ giữ $B$ cho **57,0/59,8%**. Khi dùng điểm cuối của SGTS đã lưu, số cặp DEV RELATIONAL ảnh dương–ảnh sai ID bị xếp ngược thêm là **2.069/2.166**, trong khi chỉ **94/95** cặp được sửa. Số tương ứng với ảnh cùng ID ngoài Full-positive là **327/321** bị đảo sai và **201/214** được sửa. Các cặp có thể chia sẻ ảnh và truy vấn. Cổng danh tính oracle chỉ là can thiệp hậu nghiệm, không phải mô hình suy luận. [AUC và phân rã](../runs/rcr-context-binding-20261207/phase1/factorial.json) · [Các lần đảo thứ tự](../runs/rcr-context-binding-20261207/phase1/integration.json)

Trên câu đúng và câu viết lại đã duyệt, giữ nguyên ảnh và hai slot, SGTS trên DEV RELATIONAL đúng **16/22** và **15/21** cặp có chung mask kiểm. Chỉ đọc hình học cho **19/22** và **19/21**, còn chỉ đọc appearance cho **7/22** và **7/21**. Chú thích thủ công token unary theo Subject và cho các token quan hệ dùng chung, trước khi xem điểm, tạo 100 bản câu có mask chẩn đoán. Khi thay mask ở cả hai nhánh, bản mềm giảm còn **12/22** và **12/21**. Khi thay riêng đầu vào appearance và giữ nguyên mã hình học, bản mềm tăng lên **19/22** và **18/21**. Giữ appearance và thay riêng mã hình học giảm còn 8/22 và 8/21. Đầu cố định nhạy với sự thay đổi phân phối của mã ngôn ngữ dùng cho hình học. Kết quả tách được lợi ích của sở hữu token đối với appearance, nhưng oracle này do một lượt đọc của tác nhân và không có kiểm tra đồng thuận giữa annotator. [Mask](../scripts/experiments/context_binding/oracle_dev.json) · [Can thiệp từng nhánh](../runs/rcr-context-binding-20261207/phase1/ownership-factorial.json) · [Đối chiếu quyết định đã duyệt](../runs/rcr-context-binding-20261207/phase1/review-provenance.json)

Pure swap RELATIONAL trên đúng support DEV cho SGTS **3/4, 2/3** và S3H **3/4, 2/3**, S3H có một tie ở mỗi seed. Với VAL 325, SGTS còn **4/9, 5/11**, S3H **4/9, 4/11** với hai ties mỗi seed. Các mẫu rất nhỏ và có nhiều album lặp. Có thể đọc S3H trên câu đảo thuần bằng cách đảo assignment của cùng H. Nhánh S3H cho rewrite tự do cần các prompt/cue parser tái mã hóa, nên phép so trực tiếp đó không nằm trong kết quả. [Kết quả pure swap](../runs/rcr-context-binding-20261207/phase1/ownership-factorial.json)

Tóm lại, hội nhập điểm sai ID là nguyên nhân lớn nhất quan sát được cho khoảng cách retrieval của SGTS cũ. Mô hình H còn thiếu bằng chứng quan hệ ổn định trên nhóm khó và chịu crosstalk giữa nhánh crop semantics và nhánh hình học. Dữ liệu hiện tại chưa tách được mức đóng góp riêng của mọi loại biểu diễn hình ảnh, nhãn thiếu và trường hợp không quan sát được. S3H hữu ích để nhận diện cue cần đo như bố trí người thứ ba, hướng đầu và tương tác tiếp xúc. Các can thiệp mới không thêm quy tắc hoặc cue theo predicate vào S3H.

## 3. Năng lượng phụ thuộc assignment

Gọi $q$ là câu điều kiện đã thay mọi tên Subject bằng cụm phi định danh, $x$ là ảnh ứng viên và $a$ là assignment cố định của D. SGTS đánh dấu vị trí lần nhắc và dùng chín hệ số chung để điều tiết attention của text tower đóng băng. Với token $j$ và Subject $k$, $m_{kj}=\sigma(w^\top f(j,k))$. Text tower thêm $\log m_{kj}$ vào attention key logits để tạo vector $t_k$. Vector $t$ đến từ câu đầy đủ.

Mỗi view crop $v^{(r)}_{a(k)}$ tạo affinity $u_k^{(r)}(a)=\langle t_k,v^{(r)}_{a(k)}\rangle$. Tính $U(a)$ bằng trung bình trên người thuộc Subject, sau đó trung bình các Subject. Với hai Subject thêm $M(a)=\min_k\operatorname{mean}_r u_k^{(r)}(a)$ và $J_r=\langle t,v^{(r)}_{\rm union}\rangle-\langle t,v_{\rm scene}\rangle$. Chiếu $t$ lên PCA 24 chiều fit trên TRAIN để được $z=[1,z_0]$. Biểu diễn có hướng của ứng viên mã vai là $z_- = P_-(\phi(q_{12})-\phi(q_{21}))/2$, với $q_{12}$ và $q_{21}$ đổi chỗ hai marker chung qua cùng text tower. PCA của $P_-$ dùng hai dấu trên TRAIN. Nhánh gốc dùng $z_- = o(q)z_0$, trong đó $o(q)\in\{+1,-1\}$ là hướng theo lần nhắc đầu trong câu.

Với hai slot, $a'$ đổi hai người. Đặt $\bar U=(U(a)+U(a'))/2$, $U_-=(U(a)-U(a'))/2$ và tương tự với $M$. Với một Subject, $\bar U$ là trung bình trên người được gán và tối đa bốn người đối chứng. Đây là kỳ vọng của affinity trung bình khi lấy tập thành viên cùng kích thước đều từ các detection khả dụng. Khi đó $U_-=U(a)-\bar U$. Khác biệt giữa bound và marginal đi vào học biểu diễn, kể cả khi thiếu nhãn phủ định một cách gán cụ thể.

$$
\begin{aligned}
E &= w_u^\top\bar U + w_c\langle t,v_{\rm scene}\rangle + w_m\bar M
        + w_j^\top J + z^\top W_e g_e(x)+ z^\top W_w g_w(x),\\
B &= w_u^\top U_- + w_m M_- + z_-^\top W_o g_o(x,a),\\
H(q,x,a) &= E+B.
\end{aligned}
$$

$g_e$ gồm các moment đối xứng của box thân và đầu như khoảng cách chuẩn hóa, kích thước và overlap. $g_o$ gồm các moment đổi dấu như lệch tâm, tỉ lệ kích thước log, chênh đầu và chân. Chúng đi qua cùng basis tuyến tính/tanh cho mọi câu. $g_w$ pool các detection ngoài assignment bằng khoảng cách đến hai đầu và trục đoạn nối. Các node và cạnh dùng chung trọng số. $J,M,g_e,g_o,g_w$ bằng 0 khi chỉ có một Subject. Hai tầng cardinality đã chạy là một và hai Subject, GROUP hỗ trợ nhiều thành viên của một Subject. Trường hợp ba Subject trở lên cần dựng thêm plan và kiểm thử.

Đổi assignment riêng làm $B$ đổi dấu và giữ $E$. Đổi tên Subject cùng hoán vị tương ứng làm $z_-$ và $g_o$ cùng đổi dấu, đồng thời giữ mọi affinity gắn đúng người. Vì vậy $H$ bất biến với phép đổi tên. Nhánh mirror đọc hiệu embedding crop đầu gốc–lật và chiếu lên tám trục PCA từ TRAIN. Cùng đầu tuyến tính theo ngôn ngữ đọc moment hướng tới đầu kia của cạnh. [Mã công thức](../scripts/experiments/context_binding/model.py) · [Mã vai](../scripts/experiments/context_binding/encode_role.py)

### Loss và provenance

$$
\begin{aligned}
L_{\rm rank} &= -\frac1{|Q|}\sum_q \frac1{|P_q|}\sum_{x\in P_q}
\log\frac{\exp(H_x+z_{\rm scene}(x))}{\sum_{u\in C_q}\exp(H_u+z_{\rm scene}(u))},\\
L_{\rm role} &= \mathbb E_{(q,x)\in V_{\rm pure}}\operatorname{softplus}(-2B(q,x)),\\
L_{\rm cf} &= \mathbb E_{(q^+,q^-,x)\in V_{\rm rew}}\operatorname{softplus}\big(H(q^-,x)-H(q^+,x)\big),\\
L &= L_{\rm rank}+0{,}35L_{\rm role}+0{,}25L_{\rm cf}.
\end{aligned}
$$

Tập $C_q$ nằm trong catalog đối chiếu với quyết định đã nộp cho 2.209 truy vấn. 5.196 hàng dương và 41.793 hàng bỏ chọn có provenance scope. Hàng bỏ chọn trong catalog là giám sát yếu vì UI lưu tập đã chọn, không lưu phán quyết tường minh trên từng ảnh. Trong 842 quyết định câu TRAIN có hash khớp có 749 ảnh đích dùng được, gồm 226 pure swap và 523 rewrite. Chỉ các pure swap được chấp nhận mới là assignment âm. Các cặp rewrite dùng chung ảnh và assignment. Đổi tên được bảo đảm bằng cấu trúc, nên không cần loss bất biến riêng. `no_rank` dùng riêng các quyết định câu đã duyệt. Có **0** nhóm ghép chính xác một điều kiện/vai với cả ảnh dương lẫn ảnh âm được xác minh độc lập. [Audit](../runs/rcr-context-binding-20261207/supervision.json) · [Nhãn và hash](../runs/rcr-context-binding-20261207/train-verified.json)

Mã SGTS cũ từng áp loss đảo crop cho mọi ảnh dương. Đây là rủi ro supervision với câu đối xứng, dù đối chứng mới `no_selector_role` cho thấy việc đổi loss của selector một mình chưa phục hồi RELATIONAL. Các mô hình mới dùng selector fit từ cả hai chế độ `verified` và `semantic` làm đối chứng và không lấy S3H làm teacher.

### Đưa vào ranking

Nhánh chung chuẩn hóa và hiệu chỉnh hai thành phần $E,B$ trên TRAIN. Đối với ứng viên gần tiêu chí DEV nhất, lấy $p=\sigma(\beta^\top f_{\rm id})$ từ logistic TRAIN dùng các thành phần danh tính D, coverage và confidence. Gọi $c_i$ là caption score chuẩn hóa đã có trong D. Với trọng số $w_i\propto (1-p_i)\mathbb 1_{\mathcal S}(i)$ chuẩn hóa trên support của từng truy vấn, tính

$$
\begin{aligned}
 D_i^{\rm ctx}&=E_i+0{,}5 B_i-
 \frac{\operatorname{Cov}_w(c,E)}{\operatorname{Var}_w(c)+0{,}25}(c_i-\bar c_w),\\
 R_i&=1{,}44\sqrt{p_i}\log\!\left[\max\!\left(0{,}05,\frac{1+\tanh(0{,}5\,\widetilde D_i^{\rm ctx}/1{,}60770)}2\right)\right].
\end{aligned}
$$

$\widetilde D_i^{\rm ctx}$ trừ median của support. Điểm cuối là $S=S_D+0{,}48g+R$, với $R=0$ ngoài support hai Subject. Nhánh một Subject ở cấu hình này dùng Single Subject đã khóa, gồm fallback và hiệu chỉnh TRAIN. Lưới của biến thể này không có điểm đáp ứng ngân sách giảm ID-R@1 1 điểm trên các truy vấn hai Subject của TRAIN, nên script giữ điểm cao nhất để phân tích. Điểm được giữ giảm 2,29 điểm ID-R@1 trên nhóm đó. Đầu thống nhất chạy cùng năng lượng cho cả bốn case là đối chứng riêng. [Hệ số và toàn bộ lưới](../runs/rcr-context-binding-20261207/nuisance-control/results.json)

Nhánh marginal log thử $H_b-\log((e^{H_b}+e^{H_s})/2)=\log(2\sigma(2B))$. Nó giới hạn phần thưởng do một assignment có margin lớn. Nhánh dùng soft cap này và các mức cổng chung không phục hồi RELATIONAL của H mới trên DEV. [Các lượt marginal log](../runs/rcr-context-binding-20261207/assignment-readout/results.json)

## 4. Kết quả

**DEV 128, điểm tuyệt đối (%)**

| Phương án | Full mAP | Macro Full | REL | DUAL | IND | GROUP | Same-ID AP | ID-R@1 | Full-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 63.92 | 63.92 | 53.87 | 64.70 | 68.00 | 69.09 | 73.64 | 84.38 | 57.42 |
| D + confidence | 63.42 | 63.42 | 54.25 | 62.34 | 68.00 | 69.09 | 73.05 | 84.38 | 57.42 |
| D+A4 | 64.94 | 64.94 | 56.25 | 66.42 | 68.00 | 69.09 | 73.69 | 85.55 | 59.77 |
| D+A4 + Single | 67.38 | 67.38 | 56.25 | 66.42 | 75.06 | 71.80 | 75.43 | 85.94 | 62.11 |
| SGTS + Single | 67.22 | 67.22 | 51.53 | 70.51 | 75.06 | 71.80 | 75.66 | 83.59 | 61.72 |
| S3H + Single | 68.93 | 68.93 | 59.42 | 69.44 | 75.06 | 71.80 | 76.75 | 87.11 | 63.28 |
| Đầu thống nhất, bỏ hình học | 65.28 | 65.28 | 50.55 | 68.22 | 70.93 | 71.44 | 73.95 | 84.38 | 60.16 |
| Mã vai + Single, seed 0 | 67.24 | 67.24 | 55.65 | 66.44 | 75.06 | 71.80 | 75.96 | 84.77 | 61.33 |

**Δ Full mAP / Δ RELATIONAL, điểm phần trăm so với D+A4**

| Phương án | DEV 128 | CONFIRM 188 đã mở | VAL 325 đã mở |
| --- | ---: | ---: | ---: |
| D+A4 + Single | +2.44 / +0.00 | +1.39 / +0.00 | +4.75 / +0.00 |
| SGTS + Single | +2.28 / −4.73 | +2.86 / +2.09 | +4.18 / −4.94 |
| S3H + Single | +3.99 / +3.17 | +2.43 / +4.08 | +5.98 / +5.30 |
| SGTS + Single, veto danh tính | +2.70 / −1.28 | +1.45 / −1.78 | +4.54 / −3.63 |
| SGTS + Single, marginal log | +2.54 / −2.79 | +2.72 / +1.65 | +4.96 / −0.15 |
| Mã vai + Single, seed 0 | +2.29 / −0.61 | +0.84 / −0.30 | +4.74 / −1.33 |
| **Mã vai + Single, trung bình 3 seed** | +2.39 / −0.12 | +0.83 / −0.82 | +4.61 / −1.46 |

**Ablation đầu thống nhất, Δ Full / Δ RELATIONAL**

| Đầu hoặc can thiệp | Tham số đầu | DEV | CONFIRM đã mở | VAL 325 đã mở |
| --- | ---: | ---: | ---: | ---: |
| Năng lượng thống nhất | 771 | −1.76 / −4.57 | +1.34 / −4.09 | +3.39 / −0.95 |
| Dừng gradient rank vào cạnh có hướng | 771 | −0.84 / −4.60 | +0.30 / −3.85 | +2.77 / +0.41 |
| Bỏ loss pure swap | 771 | −1.09 / −5.61 | +0.76 / −3.45 | +3.70 / +0.10 |
| Bỏ loss rewrite | 771 | −1.21 / −5.49 | +1.22 / −4.21 | +3.65 / −0.06 |
| Bỏ loss ảnh cùng ID | 771 | −1.13 / −0.44 | −0.48 / −3.46 | +1.04 / −1.69 |
| Bỏ hình học đầu/thân | 208 | +0.34 / −5.71 | +0.87 / −2.21 | +3.43 / −2.76 |
| Bỏ người ngoài assignment | 571 | −0.87 / −5.81 | +1.44 / −3.10 | +3.56 / +0.20 |
| Bỏ crop union | 768 | −1.75 / −4.63 | +1.01 / −4.24 | +3.65 / −0.39 |
| Chỉ thành phần marginal | 483 | −1.26 / −4.44 | +0.76 / −2.92 | +3.03 / −0.02 |
| Chỉ đọc người và cảnh | 5 | −0.41 / −6.48 | +1.11 / −1.27 | +3.52 / −3.02 |
| Selector chỉ học semantic | 771 | −0.80 / −5.30 | +0.61 / −3.11 | +3.89 / +1.64 |
| Mã vai hai hướng | 771 | −1.52 / −5.61 | +1.28 / −0.78 | +3.81 / −0.24 |
| Crop đầu phản chiếu | 1163 | −4.18 / −11.02 | −0.05 / −5.37 | +2.14 / −5.83 |
| Mã vai và phản chiếu | 1163 | −4.13 / −9.38 | +1.30 / +0.45 | +2.20 / −5.09 |
| Mã vai, phản chiếu, dừng gradient rank vào toàn bộ B | 1163 | −5.05 / −13.52 | +0.50 / +0.29 | +1.75 / −3.65 |
| Mã vai, phản chiếu, bỏ scene offset trong loss | 1163 | −3.07 / −7.93 | +0.65 / −1.01 | +2.61 / −3.31 |

![Chênh lệch Full mAP và RELATIONAL trên DEV với CI ghép theo album](../runs/rcr-context-binding-20261207/dev-paired-effects.png)

Bảng lưu **278 tổ hợp cohort và arm**, gồm thay H, normalization, scale, cổng, loss, mã vai, crop phản chiếu và cách đưa điểm vào ranking. Mỗi hàng có metric tuyệt đối, CI và chênh theo seed baseline. [Bảng đầy đủ](../runs/rcr-context-binding-20261207/leaderboard.csv) · [Chi tiết](../runs/rcr-context-binding-20261207/metrics.json)

Seed đầu 7 đạt +2,90 Full và +1,03 RELATIONAL trên DEV với cùng hệ số seed 0. Hai seed còn lại đạt −0,61 và −0,80 RELATIONAL. Đến CONFIRM và VAL 325, cả ba seed giảm RELATIONAL. ID-R@1 trung bình giảm 1,56 điểm DEV, 2,66 điểm CONFIRM và 0,21 điểm VAL 325. Mức tăng Full riêng trên DEV vì vậy không xác nhận được độ ổn định của binding hoặc identity. [Ba seed ghép cặp](../runs/rcr-context-binding-20261207/nuisance-replicates-diagnostics/paired-summary.json)

## 5. Tổng quát hóa, shortcut và chi phí

- **Fold giữ album trong TRAIN.** Fit lại cả selector, PCA và đầu trên các album được chọn, purge sáu nhóm có album candidate đụng fold. Chấm 487 nhóm giữ riêng, gồm 96 RELATIONAL, 100 DUAL, 207 INDIVIDUAL và 84 GROUP, tổng cộng 76 album ảnh. Ba seed của đầu cho RELATIONAL $H_b$ đạt 60,36–61,70% AP, $E$ đạt 65,30–68,62%, cosine SigLIP 2 toàn ảnh đạt 83,64%. Hiệu ứng của $H_b$ so với cosine là **−22,44 điểm** [−29,80 đến −9,60]. Đầu chỉ đọc người đạt 83,56–83,57% DUAL và đúng 24/25 pure swap DUAL. Trên cùng fold, nó còn 74,30–74,32% RELATIONAL và đúng 18/34 pure swap RELATIONAL. Tín hiệu binding chuyển giao cho DUAL rõ hơn cho RELATIONAL. Phép thử dùng danh tính và box đã biết để cố định cặp, metric AP trong catalog khác Full mAP của retrieval. [Biên bản split](../runs/rcr-context-binding-20261207/album-holdout.json) · [Kết quả ba seed](../runs/rcr-context-binding-20261207/album-fold/summary.json)
- **Shortcut.** Khi xóa cả appearance lẫn hình học, SGTS và các đầu mới hòa mọi câu đối chứng. Khi giữ hình học, phép thử vẫn có thông tin ảnh. Lỗi số học của SGTS khi đổi tên và hoán vị cách đọc detection không vượt $9{,}54\times10^{-7}$. Test dựng lại feature của mô hình mới đổi tên kèm slot, hoán vị bank detection, hoán vị người ngoài assignment và kiểm marginal GROUP đều đạt. Các phép thử không chứng minh mô hình miễn nhiễm với thiên lệch ảnh theo album, cách diễn đạt mẫu hoặc detector bỏ sót người. [SGTS và oracle](../runs/rcr-context-binding-20261207/phase1/ownership-factorial.json) · [Kiểm tra feature](../runs/rcr-context-binding-20261207/invariant-replay.log)
- **Chi phí.** Đầu gốc và đầu mã vai có 771 tham số, đầu thêm mirror có 1.163. Selector có 9 hệ số dùng ở inference và dùng thêm các hệ số trộn tạm trong lúc fit. Posterior danh tính cho readout gần tiêu chí DEV nhất có 9 hệ số, Single đã khóa có 5 tham số. Đầu mã vai seed 0 mất 4,19 giây cho 320 update head với đỉnh bộ nhớ đã cấp phát khoảng 804 MiB. Forward head trên 27–30 nghìn hàng DEV mất khoảng 1,57 ms trên GPU sau khi đã dựng toàn bộ feature. Selector `verified` mất khoảng 53,38 giây tính cả setup, mã hóa 1.867 câu mất 3,12 giây. Hai hướng marker mất thêm 2,16 giây cho 1.867 câu. Cache ảnh trước đó gồm 205.149 lượt crop resize và encode trong 1.853 giây, cộng 47.328 lượt bổ sung trong 411 giây. Số forward head không bao gồm đọc cache, tạo crop hoặc evaluator. [Checkpoint và runtime](../runs/rcr-context-binding-20261207/role-evidence/eval-dev/results.json) · [Log selector](../runs/rcr-context-binding-20261207/ownership-fit.log) · [Cache ảnh](../runs/rcr-context-optim-20261207/regions/views-768.log)

## 6. Đóng góp và mức sẵn sàng cho SIGIR

- **Composed retrieval và bảo toàn thực thể.** CIRR, CIRCO, i-CIR và CPR đã nghiên cứu ground truth nhiều ảnh, hard negatives theo instance và bảo toàn danh tính. Đóng góp tiềm năng của RCR là buộc các điều kiện có vai phải được chứng minh trên nhiều người đã được định danh trong ảnh, với cùng candidate và assignment ở đối chứng. [CIRR](https://arxiv.org/abs/2108.04024) · [CIRCO](https://arxiv.org/abs/2303.15247) · [i-CIR](https://arxiv.org/abs/2510.25387) · [CPR/FAFA](https://proceedings.nips.cc/paper_files/paper/2025/hash/a98687476af649c9777fbaccfb6662d6-Abstract-Conference.html)
- **Grounding và suy luận quan hệ.** MAttNet đã học phân bổ văn bản vào appearance, vị trí và quan hệ. ReCLIP kiểm tra điểm yếu không gian của CLIP rồi dùng bộ giải quan hệ, còn VSR có benchmark riêng cho nhiều quan hệ không gian. Việc trộn các view, moment box hay attention vào kiến trúc RCR tự nó không tạo novelty. Phần đáng kiểm tra là cùng một năng lượng có thể tách mức tương thích ảnh khỏi bằng chứng vai bằng marginal hóa assignment, với phép đổi vai giữ cố định ảnh. [MAttNet](https://arxiv.org/abs/1801.08186) · [ReCLIP](https://arxiv.org/abs/2204.05991) · [VSR](https://aclanthology.org/2023.tacl-1.37/)
- **Counterfactual.** Winoground, ARO và SugarCrepe đã thiết lập vai trò của hoán đổi, hard negatives và đối chứng không nhìn ảnh. Điểm mới tiềm năng ở đây là ghép hai can thiệp bằng cùng phép chiếu, đổi assignment ở ảnh cố định để đo đúng vai và đổi ảnh ở danh tính cố định để đo đúng điều kiện, rồi theo dõi riêng ảnh sai ID trong ranking. Điều này vẫn cần đủ bốn nhãn trên ô hai ảnh × hai câu và cải thiện retrieval xuyên cohort. [Winoground](https://arxiv.org/abs/2204.03162) · [ARO](https://arxiv.org/abs/2210.01936) · [SugarCrepe](https://arxiv.org/abs/2306.14610)

**Chưa đủ cho paper phương pháp SIGIR.** Evidence mạnh nhất là phép can thiệp phân biệt chất lượng H trong same-ID và lỗi do hợp nhất vào ranking. Head đã học còn thua cosine tự nhiên trên RELATIONAL giữ album. Việc đạt +2 điểm Full trên một số cấu hình chủ yếu dựa vào lợi ích của phần Single Subject. Để kiểm tra đóng góp phương pháp, ưu tiên nhãn RELATIONAL đối xứng và có hướng với hai ảnh cùng các danh tính, hai câu và đủ bốn phán quyết. Sau đó fit một đầu nhỏ mà mỗi loại loss nhận đúng loại bằng chứng, khóa recipe trước khi chấm một cohort chưa mở. TEST canonical dành cho bước sau khi thỏa cổng phương pháp. [Queue TRAIN](../runs/rcr-context-binding-20261207/annotation-queue/review.jsonl) · [Phiếu ghi nhãn](../runs/rcr-context-binding-20261207/annotation-queue/labels.csv)
