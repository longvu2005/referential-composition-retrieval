# Research Base RCR D+A4+Single

D+A4+Single là baseline phát triển trong harness thí nghiệm. D+A4 tiếp tục phục vụ production. Canonical TEST có 0 lượt chấm cho Research Base. Kiến trúc đích sẽ bảo toàn semantic alignment của SigLIP 2 và học tương tác theo assignment. Lượt này khóa và đo baseline chuyển tiếp.

Thực nghiệm có hai bản Single. Bản **768 px lịch sử** dùng đúng checkpoint, text, ba crop view và scene trước đây. Bản **cache** dùng một global body vector mỗi detection và một global scene vector mỗi ảnh. Bản cache dùng cùng assignment D và readout đã hiệu chỉnh, với hệ số body gộp từ đầu lịch sử. Mỗi bản có phạm vi đánh giá riêng. [Giao thức](../runs/rcr-research-base-20261208/protocol.md)

## Đặc trưng và grounding

BPJDet-S đóng băng cung cấp body box, observed head box và thứ tự detection. SigLIP 2 Base/16-256 đóng băng xuất vector pooled 768 chiều cho body, head và toàn ảnh. Pipeline cắt ở box pixel, letterbox BICUBIC tới 256×256 và lưu crop ở FP16. Head thiếu có mask và vector 0. Viết \(x^b_j,x^h_j,v_I\) cho các vector này và \(B_j=(x_1/W,y_1/H,x_2/W,y_2/H)\) cho box chuẩn hóa.

Với các prompt pooled, kho văn bản dùng tokenizer đã khóa. Mỗi khối có tối đa 63 token nội dung và EOS. Nếu \(\mathbf e_k\) là pooled output và \(\ell_k\) là số token hữu hiệu gồm EOS của khối \(k\), vector native là

\[
t=\operatorname{L2Norm}\!\left(\sum_k \ell_k\mathbf e_k\right).
\]

Contextual token 768 chiều của mô tả Subject tiếp tục đi vào grounding. SubjectGrounding dùng scene token và ROI 2×3 sẵn có của **ảnh tham chiếu**. Bản cache Single đọc global body, global scene và pooled text ở ảnh đích. Không dựng visual cache mới. [Hợp đồng đặc trưng](feature_contracts.md)

Ký hiệu \(U_{si}\) là membership của detection tham chiếu \(i\) ở Subject \(s\). **Residual Selector** chạy trên truy vấn có hai mô tả selector đơn và có detection tham chiếu. Đặt \(c_b,c_h\) là cosine trung bình giữa hai prompt selector và body, head; khi thiếu head dùng \(c_b\). Logit selector là

\[
\ell_{si}=18(0.8c_b+0.2c_h)+1.6e_{si}
+\operatorname{MLP}_{16\to32\to1}
   ([10\,c_{\mathrm{per\ prompt}},\,g_{\mathrm{box}},\,e_{\mathrm{cues}}])
+4\cos(W_t\bar t_s,W_v[x^b_i;x^h_i]).
\]

\(g_{\mathrm{box}}\) có 9 chiều, \(e_{\mathrm{cues}}\) có 3 chiều và \(e_{si}\) là cue tường minh đầu tiên. MLP dùng GELU. Hai projection residual có chiều ra 48. Joint MAP tối đa hóa tổng hai logit, mỗi Subject có cột NULL riêng, cấm dùng chung detection thật. Posterior dùng cho confidence là \(\exp(\ell_{\max}-\operatorname{LSE}_{\mathrm{valid}}(\ell))\), với \(\ell\) ở đây là tổng logit cho một cấu hình. Khi hai detection thật khác nhau và MAP duy nhất, \(U\) là one-hot theo mỗi Subject.

**SubjectGrounding** xử lý phần còn lại, gồm cả ứng viên selector có NULL hay tie. Với \(z_s\) là masked mean của token mô tả sau projection, \(R_i\) và \(V\) là ROI và scene đã projection, \(G_i\) là projection hình học và \(\xi_{ip}=-\|(\operatorname{center}(p)-\operatorname{center}(i))/(\operatorname{size}(i)+0.25)\|_2^2\) là bias cho scene patch \(p\), reader tính

\[
r_{si}=\mathrm{MHA}_{\mathrm{ROI}}(z_s+G_i,R_i,R_i),\qquad
L_{si}=\mathrm{LN}(z_s+G_i+r_{si}),
\]
\[
b_{si}=\mathrm{LN}\!\left(L_{si}+
  \operatorname{sigmoid}(W_g r_{si}+b_g)
  \odot \mathrm{MHA}_{\mathrm{scene}}(L_{si},V,V;\xi_i)\right),\qquad
\ell_{si}=\operatorname{MLP}_{768\to256\to1}([b_{si};z_s;b_{si}\odot z_s]).
\]

Mask loại padding. Chỉ slot có ROI hợp lệ mới được gán foreground. Thêm logit background \(0\) rồi lấy argmax qua Subject và background, với background thắng tie tại ngưỡng. Mỗi detection thắng foreground nhận \(U_{si}=\operatorname{softmax}(0,\boldsymbol\ell_i)_s\) cho đúng một Subject. Mỗi Subject được sở hữu nhiều detection. Grounding chỉ đọc mô tả Subject. [Ownership](../src/rcr/proposed/ownership.py) · [Residual Selector](../src/rcr/proposed/nn/selector.py) · [SubjectGrounding](../src/rcr/proposed/nn/grounding.py) · [EvidenceBinding](../src/rcr/proposed/nn/binding.py)

## Identity D, shortlist và assignment

Hai projection danh tính \(W_b,W_h\) không bias có shape \(256\times768\) và dùng chung ở tham chiếu/đích. Với mỗi view \(v\), embedding danh tính là \(z_i^v=\operatorname{L2Norm}(W_v\operatorname{L2Norm}(x_i^v))\). Checkpoint D học theo trung bình supervised contrastive loss của hai view. Với \(P_v(i)\) là tập crop đồng danh tính khác \(i\) trong batch view \(v\) và \(\tau_{\rm id}=0.14\),

\[
\mathcal L_{\rm id} =
-\frac12\sum_{v\in\{b,h\}}\frac1{|\mathcal B_v|}
\sum_{i\in\mathcal B_v}\frac1{|P_v(i)|}\sum_{j\in P_v(i)}
\log\frac{\exp((z_i^v)^\top z_j^v/\tau_{\rm id})}
{\sum_{k\in\mathcal B_v\setminus\{i\}}\exp((z_i^v)^\top z_k^v/\tau_{\rm id})}.
\]

Batch head chỉ dùng crop có head. Cosine \(C_{ij}\) là trung bình hai view nếu có cả hai head, còn lại là cosine body. Đặt \(M\) là số Subject, \(p_{si}=U_{si}/\max(\sum_i U_{si},10^{-6})\), \(w_i=M^{-1}\sum_s p_{si}\). Kể cả Subject có hàng trống vẫn góp một vị trí trong mẫu số \(M\). Với \(t_D\) là prompt caption production lấy từ câu thay đổi,

\[
C_{\rm coarse}(I)=\sum_i w_i\max_j C_{ij}-(1-\sum_i w_i),\qquad
C_{\rm cap}(I)=\cos(t_D,v_I).
\]

Max của ảnh không có người là \(-1\). Hai cột được chuẩn hóa z-score population trên gallery hợp lệ, loại ảnh tham chiếu, độ lệch chuẩn chặn dưới ở \(10^{-6}\). Top-500 lấy theo \(0.25\,Z_I(C_{\rm coarse})+0.75\,Z_I(C_{\rm cap})\).

Với từng ứng viên Top-500, partial Hungarian tối đa hóa tổng utility trên detection tham chiếu đã chọn. Target thật chỉ dùng một lần, private NULL có utility 0. Cạnh thật hợp lệ khi \(C_{ij}>\eta\), với utility \((\sum_s p_{si})(C_{ij}-\eta)\). Chỉ số NULL lưu dưới dạng \(-1\). Một assignment \(a(i)\) tạo cả coverage, điểm danh tính và tập người dùng cho context. Trong thứ tự detection BPJDet, ma trận của ảnh đích là

\[
A_{sj}=\mathbf1[\exists i : U_{si}>0,\ a(i)=j],\qquad
P_s=\{j:A_{sj}=1\},\qquad A\in\{0,1\}^{M\times N_I}.
\]

Mỗi association có thể để lại một phần nhóm bị thiếu. Từ cùng \(a\),

\[
\operatorname{coverage}=\frac1M\sum_s\sum_i p_{si}\mathbf1[a(i)\ne-1],\qquad
C_{\rm match}=\sum_{i:a(i)\ne-1} w_i C_{i,a(i)},\qquad
S_D=\omega^\top[Z_I(C_{\rm coarse}),Z_I(C_{\rm cap}),\operatorname{coverage},Z_{\rm top}(C_{\rm match})].
\]

Ở route đủ điều kiện selector, confidence \(g\) chỉ có support nếu mỗi Subject có đúng một target đã ghép. Khi mỗi Subject sở hữu đúng một detection tham chiếu, vector \(f\) gồm min và mean cosine đã ghép, min margin với target hợp lệ khác tốt nhất, mean margin với target đảo chỗ, posterior selector và cờ cả hai target có head. Sau hiệu chỉnh TRAIN, \(g=\operatorname{sigmoid}(\beta^\top((f-\mu)/\sigma_f)+b)\). Khi thiếu vector logistic nhưng đủ support, \(g=\operatorname{clip}((\min C_{\rm owned}-\eta)/m_{\rm id},0,1)\), với cạnh NULL đóng góp \(-1\) vào min. Ngoài support \(g=0\).

| Seed D | \(\eta\) | \(\omega\) theo thứ tự bốn cột | \(m_{\rm id}\) | \(\sigma_{\rm A4}\) |
| --- | ---: | --- | ---: | ---: |
| 0 | 0,280281 | 0,383955 · 1,322194 · 0,325027 · 0,749076 | 0,359839 | 0,354590 |
| 21 | 0,277710 | 0,382585 · 1,339995 · 0,327305 · 0,755600 | 0,378103 | 0,355896 |

Các hệ số trong bảng làm tròn khi trình bày. Dùng [khóa recipe](../runs/rcr-research-base-20261208/recipe-lock.json) để lấy số đầy đủ. [Projection và loss](../src/rcr/proposed/identity.py) · [Matcher](../src/rcr/proposed/matching.py) · [Điểm nền](../src/rcr/proposed/scores.py)

## A4 và Single

**DUAL và RELATIONAL.** Giữ Bound Hybrid Context A4 trên support production, với điều kiện parse được và hai target đã ghép theo thứ tự Subject. A4 đọc role prompt đã có của từng Subject và cùng scene. Đặt \(b,h,c,v\) lần lượt là cosine body đúng vai, head đúng vai, body chéo vai và scene. Mỗi giá trị lấy tổng theo role chia số prompt role khác 0, tối thiểu 1. Head thiếu dùng body. \(d\) là trung bình \(\tanh(\mathrm{sign}\cdot(x_{\rm actor}-x_{\rm other})/0.035)\) trên cạnh ngang đã parse, lấy mốc head nếu có, còn lại dùng mốc body. \(p\) là trung bình cue vị trí tường minh trên các role có cue. Nếu thiếu loại cue tương ứng, thành phần đó bằng 0.

\[
H_{\rm A4}=0.65(0.85\cdot10b+0.15\cdot10h)
+0.35\cdot10(b-v)+0.5\cdot10(b-c)+1.1d+0.3p.
\]

\(H_{\rm swap}\) đọc lại cùng hàm khi đổi hai target. \(m_{\rm A4}(q)=\operatorname{median}_{I\in\mathrm{support}}((H_{\rm A4}+H_{\rm swap})/2)\). Context readout là \(R_{\rm A4}=\tanh((H_{\rm A4}-m_{\rm A4})/\sigma_{\rm A4})\) trên support và bằng 0 ở ngoài. A4 có 0 tham số trainable. [A4](../src/rcr/proposed/nn/reasoning.py) · [Điều kiện](../src/rcr/proposed/conditions.py)

**INDIVIDUAL và GROUP.** Harness route theo số Subject công khai, dùng Single nếu query có một Subject và grounding có thành viên. Prompt Single lịch sử chuẩn hóa câu thay đổi, thay mention của Subject bằng `a person` hoặc `a group of people` theo số thành viên tham chiếu, rồi thêm `a photo where`. Giữ cách tạo prompt này để tái lập đối chứng. Bản cache dùng cùng prompt và text tower, tái sử dụng vector lịch sử khi khớp đúng prompt.

Viết \(t_S\) cho vector prompt, \(c_j=\cos(t_S,x^b_j)\), \(c_g=\cos(t_S,v_I)\) và \(m_b=|P_1|^{-1}\sum_{j\in P_1} c_j\) với \(P_1\ne\varnothing\). Bản cache đọc

\[
H_b=k_b m_b+k_g c_g,\qquad
H_u=k_b\frac{m_b+\sum_{j\notin P_1} c_j}{1+N_I-|P_1|}+k_g c_g,
\]

trong đó \(k_b=29.4984054565\) là tổng ba hệ số body của đầu lịch sử và \(k_g=6.6744871140\) là hệ số scene. Phần \(H_u\) đọc group đúng một lần và mỗi người ngoài group đúng một lần. Tập \(P_1\) gồm toàn bộ link thật. Mean lấy theo người quan sát được khi assignment thiếu thành viên. Cosine scene chỉ nằm trong \(H_b,H_u\) của prompt Single \(t_S\). \(C_{\rm cap}\) của prompt production \(t_D\) vẫn chỉ đi vào \(S_D\).

Bản 768 px thay ba cosine body trùng nhau bằng cosine từ tight, wide và upper. Giữ trung bình tối đa 6 target đã ghép theo thứ tự slot và tối đa 4 người ngoài group lớn nhất. Với \(\mathbf v=(c_{\rm tight},c_{\rm wide},c_{\rm upper},c_g)\), đầu `single-nogeo` chấm \(H=\alpha\,\mathbf w^\top\mathbf v\), gồm bốn trọng số và một scale lưu trong checkpoint. \(H_u\) lấy trung bình một lần đọc group cùng các lần đọc singleton ngoài group, tất cả dùng cùng đầu. Bản cache kế thừa đúng năm scalar này, triển khai hiệu dụng bằng hai hệ số và bổ sung 0 tham số fit.

Đặt \(m_S(q)=\operatorname{median}_{I:|P_1(I)|>0}H_u(q,I)\) trong Top-500, theo `torch.nanmedian`. Nếu query có ít nhất một ứng viên đã ghép, dùng

\[
R_S(q,I)=
\begin{cases}
\tanh((H_b-m_S(q))/3.817),& |P_1|>0,\\[2pt]
1.25\,\tanh((0.7249+29.8401\,\overline c_I-m_S(q))/3.817),& |P_1|=0 .
\end{cases}
\]

\(\overline c_I\) là mean global body cosine trên toàn bộ detection, bằng 0 nếu ảnh không có detection. Fallback chỉ chấm ứng viên, giữ nguyên NULL. Query không có prompt Single hoặc không có bất kỳ ứng viên đã ghép nào nhận \(R_S=0\); query từ hai Subject cũng nhận \(R_S=0\). Ablation body-only thay \(H_b,H_u\) bằng cùng affine \(0.7249+29.8401\,c\) trên mean body tương ứng, giữ fallback. [Reader cache](../scripts/experiments/research_base/single.py) · [Single lịch sử](../scripts/experiments/context_general/evaluate_all.py)

## Ranking

\[
S_{\rm base\ research}=S_D+0.48g+1.44gR_{\rm A4}+2.88R_S.
\]

Rerank ổn định trong Top-500, dùng coarse order khi tie và nối nguyên coarse tail. Tắt Single khôi phục D+A4. Tắt A4 và Single khôi phục \(S_D+0.48g\), ghi riêng là D+confidence. D thô là \(S_D\). Các nhánh dùng cùng query, gallery, shortlist, assignment, confidence và evaluator. Single không đọc nhãn Full, danh tính GT hay query type khi tính score. [Runner](../scripts/experiments/research_base/run.py) · [Giao thức benchmark](benchmark_protocol.md)

## Tái lập lịch sử

Single 768 px khớp từng thứ hạng archive cho **2.242 lượt xếp hạng query** gộp hai seed D 0/21. Tất cả đối chứng D+A4 cũng khớp. Sai khác điểm lớn nhất là \(4.77\times10^{-7}\). Mỗi cohort giữ nguyên export, query ID, ordered gallery và view gốc.

| Cohort lịch sử | Số query | Δ Full mAP so với D+A4, điểm phần trăm |
| --- | ---: | ---: |
| TRAIN pilot | 480 | +2,116 |
| DEV | 128 | +2,441 |
| CONFIRM đã mở | 188 | +1,394 |
| VAL pilot đã mở | 325 | +4,753 |

Hai bank lịch sử có scene 768 px cho 1.879/5.684 ảnh canonical VAL. Trong các ứng viên Single có ít nhất một link thật, 253.613/416.832 ở seed 0 và 281.028/456.534 ở seed 21 thiếu scene 768 px trong hai bank. Đây là cận dưới cho số ứng viên thiếu ít nhất một đặc trưng bắt buộc. Kết quả 768 px được báo cáo trên cohort gốc. Bảng canonical dùng bản cache. [Biên bản replay 768 px](../runs/rcr-research-base-20261208/historical-single.json) · [Độ phủ view](../runs/rcr-research-base-20261208/historical-768-coverage.json)

## Kết quả trên canonical VAL

Đánh giá đầy đủ 1.799 query trên gallery 5.684 ảnh registered, giữ toàn bộ thứ hạng sau khi loại ảnh tham chiếu. Bảng tính trung bình hai seed matching, 0 và 21, với một checkpoint Single chung. Macro lấy trung bình đều bốn query type. Same-ID AP lấy thứ hạng sau khi chỉ giữ các ảnh ID-positive và chấm theo tập Full Positive.

| Phương pháp | Full mAP % | Macro Full mAP % | Full R@1 % | ID-R@1 % | Same-ID AP % |
| --- | ---: | ---: | ---: | ---: | ---: |
| D | 55,787 | 52,297 | 51,001 | 78,988 | 67,787 |
| D+confidence | 55,904 | 52,633 | 51,140 | 79,377 | 67,659 |
| D+A4 | 56,514 | 54,376 | 51,918 | 79,794 | 68,229 |
| D+A4+Single cache, bỏ fallback | 59,755 | 55,934 | 55,392 | 77,738 | 72,787 |
| D+A4+Single cache, body-only proxy | 60,726 | 56,309 | 56,003 | 78,544 | 73,336 |
| **D+A4+Single cache** | **60,896** | **56,434** | **56,392** | **78,210** | **73,775** |

| Query type | Query | D+A4 Full mAP % | D+A4+Single cache Full mAP % | Δ theo cặp, điểm [CI 95%] |
| --- | ---: | ---: | ---: | ---: |
| INDIVIDUAL | 1.320 | 57,680 | 63,322 | +5,643 [3,732 đến 6,936] |
| GROUP | 168 | 51,647 | 54,235 | +2,588 [−1,613 đến 6,635] |
| DUAL | 149 | 51,530 | 51,530 | 0 [0 đến 0] |
| RELATIONAL | 162 | 56,647 | 56,647 | 0 [0 đến 0] |

- **Hiệu ứng chính.** Full mAP tăng 4,382 điểm [2,771 đến 5,605], với +4,700 ở seed 0 và +4,064 ở seed 21. Macro Full mAP tăng 2,058 điểm [0,694 đến 3,235], Full R@1 tăng 4,475 [2,023 đến 6,382] và Same-ID AP tăng 5,547 [4,715 đến 6,653]. Bootstrap 8.000 lượt gieo seed 94 trên 80 thành phần album liên thông, ghép arm và seed theo query trước khi lấy mẫu. [Số liệu ghép cặp và từng seed](../runs/rcr-research-base-20261208/paired-summary.json) · [CI macro](../runs/rcr-research-base-20261208/macro-full-map-ci.json)
- **Đánh đổi danh tính.** ID-R@1 đổi −1,584 điểm [−4,121 đến +0,066], với điểm ước lượng âm ở cả hai seed. Trong 168 lượt query chuyển từ đúng sang sai ID ở hạng 1, 158 lượt có ứng viên hạng 1 mới được Single chấm bằng link thật và 10 lượt dùng fallback. DUAL và RELATIONAL giữ nguyên từng thứ hạng. Phần tăng Full mAP đo được trong baseline đến từ Single, với bằng chứng rõ nhất ở INDIVIDUAL. [Chuyển trạng thái ID-R@1](../runs/rcr-research-base-20261208/id-r1-transitions.json)
- **Ablation.** Fallback thêm 1,141 điểm Full mAP [0,339 đến 1,826] và 0,472 điểm ID-R@1 [0,000 đến 0,874] so với cùng reader tắt fallback. Nhánh chính hơn body-only proxy 0,170 điểm Full mAP [−0,101 đến +0,452]. Trên DEV 128 cùng giao thức, bản cache đạt 67,825% và bản 768 px đạt 67,384% Full mAP, chênh +0,441 điểm [−0,193 đến +1,499]. Hai kết quả cho phép dùng cache làm mốc thực nghiệm với chi phí thấp, còn chênh lệch chất lượng giữa hai bộ view chưa được xác định chắc. [Đối chứng DEV và VAL](../runs/rcr-research-base-20261208/paired-summary.json)
- **Độ phủ và chi phí.** Cả hai seed đọc 1.488 query một Subject, trong đó 1.462/1.464 có prompt và ứng viên có link. Có 267.941/288.264 ứng viên Single ghép được một phần người sở hữu tham chiếu, với tối đa 15/27 target thật cùng một Subject. Trong 1.480 prompt Single duy nhất, 452 tái dùng vector lịch sử và 1.028 dùng text cache bổ sung từ đúng SigLIP 2 đóng băng. Đọc và kiểm tra Top-500 từ cache mất 3,90/3,84 ms trên mỗi query canonical VAL ở RTX 4060. Thời gian này gồm dựng mask và đọc Single, đo sau khi đã có shortlist, assignment và text. Bản cache thêm 0 tham số fit. [Biên bản seed 0](../runs/rcr-research-base-20261208/evaluation/val-0/run.json) · [Biên bản seed 21](../runs/rcr-research-base-20261208/evaluation/val-21/run.json)

Canonical VAL từng được dùng trong nghiên cứu này. Kết quả trên bốn loại truy vấn là mốc cho các thử nghiệm tiếp theo. Cơ chế fallback không buộc được ứng viên NULL phải có danh tính đúng. Hiệu ứng còn lại trên ID-R@1 xác nhận nhu cầu đo tích hợp context và identity độc lập. Chưa có đối chứng assignment đủ để quy mức tăng của Single cho khả năng suy luận quan hệ.

## Xác minh cache và regression

- D+A4 chạy lại từ cache trên RTX 4060 ở hai seed 0/21. Tất cả các tensor điểm được kiểm tra có sai khác tuyệt đối tối đa bằng 0. Coarse order, Top-500, membership, target slot, assignment, complete mask, context mask và ranking cuối đều khớp archive. Evaluator cũng khớp. [Seed 0](../runs/rcr-research-base-20261208/gpu/verify-d-0.json) · [Seed 21](../runs/rcr-research-base-20261208/gpu/verify-d-21.json)
- CPU replay từ thành phần FP32 có sai khác điểm cuối tối đa \(1.91\times10^{-6}\). Sáu vị trí của seed 0 và bốn vị trí của seed 21 đổi thứ hạng vì điểm hòa hoặc gần hòa, với khoảng cách điểm tối đa \(4.77\times10^{-7}\) trong các cặp bị đảo. Bảng benchmark dùng điểm D+A4 GPU đã xác minh và tie-break của production. Tắt Single khớp từng thứ hạng đó. Tắt cả hai reader khớp từng thứ hạng \(S_D+0.48g\). [Seed 0](../runs/rcr-research-base-20261208/evaluation/val-0/run.json) · [Seed 21](../runs/rcr-research-base-20261208/evaluation/val-21/run.json)
- Harness kiểm tra 899.500 assignment ứng viên mỗi seed, gồm quyền sở hữu duy nhất, target chỉ dùng một lần, padding và NULL. Toàn bộ 311 query hai Subject mỗi seed giữ nguyên ranking D+A4. Kiểm thử đơn vị xác minh nhóm nhiều thành viên, nhóm không đều, NULL, permutation đồng bộ của detection và link, cùng fallback khi ảnh thiếu detection. [Kiểm thử](../tests/test_research_base.py)
- Suite ngoài module Modal đạt 124 pass và 1 skip CUDA trên Mac. Lượt RTX 4060 chạy test CUDA và ba test research base, đạt 4 pass. Module Modal chạy riêng đạt 26 pass và 4 lỗi cũ ở cấu hình FAFA, file `configs/calibration.yaml` và import `rcr.proposed.batch`. [Log chính](../runs/rcr-research-base-20261208/pytest-core.log) · [Log RTX 4060](../runs/rcr-research-base-20261208/pytest-rtx4060.log) · [Log Modal](../runs/rcr-research-base-20261208/pytest-modal-tools.log)
- RTX 4060 đọc trực tiếp cache canonical VAL và xác minh fingerprint của detector, body/head, scene, token và native text. Kiểm tra thực tế có 5.684/5.684 ảnh VAL với crop và global scene và 1.344/1.344 ROI tham chiếu. Snapshot này có global scene cho 17.000 ảnh TRAIN, crop TRAIN và file ROI TRAIN đều có độ phủ 0. Bộ cache đầy đủ đã được kiểm tra ở lần chuyển trước có 17.000 ảnh TRAIN, 5.684 ảnh VAL, 5.013 tham chiếu có ROI, 7.739 mục token và 15.017 native prompt. Máy lưu bộ đầy đủ từ chối kết nối SSH trong lượt này và tài khoản Modal đang có không thấy volume đã lưu gói. Các checkpoint lịch sử được tái sử dụng, với 0 optimizer update mới. [Độ phủ snapshot VAL](../runs/rcr-research-base-20261208/evaluation/val-0/run.json) · [Biên bản cache TRAIN và VAL](../runs/rcr-modal-da4-train-cache-20261207/verification.json)

## Tái lập và bàn giao

Khóa thực nghiệm gắn export canonical VAL `f7d03bfa85f5611850fb3e81a87fd96e6d459251b69905bc1a6af5ee9a7783c1`, ordered gallery `6950a307164d154931a88b54d82995aefb173b1256dd403a5c11050311a117be`, SHA-256 query IDs, hai checkpoint D, đầu Single, cache index, evaluator, source phụ thuộc và effective config theo seed. D+A4 chạy từ source archive `baseline-source-v2.tgz`. Source mới nằm trong `analysis-source.tgz`. Có bản sao hai checkpoint D đã xác minh trong thư mục của Research Base. [Khóa](../runs/rcr-research-base-20261208/recipe-lock.json) · [Đối chiếu SHA-256](../runs/rcr-research-base-20261208/SHA256SUMS)

Lệnh replay từ thư mục gốc repo với môi trường Python đã cài dependencies. Chọn một output mới.

```bash
export PYTHONPATH=src:.
run=runs/rcr-research-base-20261208
replay=runs/rcr-research-base-replay
mkdir -p "$replay"
python -m scripts.experiments.research_base.replay_single \
  --output "$replay/historical-single.json"
python -m pytest -q tests/test_research_base.py
```

Lệnh tái chạy D+A4 từ tensor cache, gồm config gốc và checkpoint theo seed, đã lưu trong [verify-d.bash](../runs/rcr-research-base-20261208/gpu/verify-d.bash). Lệnh đọc lại Single DEV và VAL từ cache có trong [read-single.bash](../runs/rcr-research-base-20261208/gpu/read-single.bash). Hai script ghi đường dẫn snapshot, cache và môi trường trên máy RTX 4060 dùng cho lượt này. Từ máy có các reading đã lưu, phần evaluator chạy bằng CPU.

```bash
dev_data=/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/dev
for seed in 0 21; do
  python -m scripts.experiments.research_base.run evaluate \
    --data "$dev_data" \
    --baseline "runs/rcr-context-reasoner-20261206/baseline/dev-$seed.pt" \
    --readings "$run/gpu/dev/dev-$seed.pt" \
    --lock "$run/recipe-lock.json" --output "$replay/evaluation/dev-$seed"
  python -m scripts.experiments.research_base.run evaluate \
    --data dataset/data/final \
    --baseline "runs/rcr-acrr-20261207/continuation/baseline/val-$seed.pt" \
    --readings "$run/gpu/val/val-$seed.pt" \
    --lock "$run/recipe-lock.json" --output "$replay/evaluation/val-$seed"
done
python -m scripts.experiments.research_base.compare \
  --dev-data "$dev_data" --val-data dataset/data/final \
  --legacy-dev runs/rcr-context-binding-20261207/phase1/dev/a4_single.pt \
  --evaluations "$replay/evaluation" --lock "$run/recipe-lock.json" \
  --output "$replay/paired-summary.json"
```

| File | Mục đích |
| --- | --- |
| `scripts/experiments/research_base/replay_single.py` | Replay đường tính 768 px và kiểm tra archive trên bốn cohort |
| `scripts/experiments/research_base/verify_d.py` | Chạy D+A4 từ cache và so các tensor cùng evaluator với archive |
| `scripts/experiments/research_base/single.py` | Đọc tập target theo assignment, global cosine, mask và fallback |
| `scripts/experiments/research_base/run.py` | Khóa đầu vào, đọc cache, chấm và lưu thứ hạng theo seed |
| `scripts/experiments/research_base/compare.py` | Tổng hợp metric, ghép seed và bootstrap theo album |
| `tests/test_research_base.py` | Kiểm tra referential binding, nhóm, permutation và NULL |
| `docs/research_base.vi.md` và `HANDOFF.md` | Công thức thực tế, hướng dẫn replay, quyết định và giới hạn baseline |

## Giả thuyết tiếp theo

1. Hoàn tất 192 phán quyết ảnh thứ hai của queue 96 nhóm TRAIN hai ảnh × hai câu. Giữ riêng Full Positive, catalog preference, verified opposite và pure swap. Queue hiện thiếu nhãn cần thiết để dùng objective 2×2. Khoảng 390.053 cặp catalog preference thuộc loại preference theo benchmark. [Audit 2×2](../runs/rcr-acrr-20261207/role-objectives/queue-audit.json)
2. Đo đóng góp của referential binding trong Single bằng đối chứng cùng text, scene, fallback và shortlist. Chỉ thay \(P_s\) bằng tập đối chứng giữ số thành viên. Đối chứng người bất kỳ ở các cohort cũ cho CI của phần lợi ích trên tập held-out chứa 0. Báo cáo riêng nhóm và NULL. [Ablation Single trước đây](context_general_report.vi.md)
3. Kiểm nghiệm hiệu chỉnh context theo độ chắc chắn về danh tính trên assignment cố định. Fit và kiểm tra calibration tách theo album TRAIN, rồi so riêng ID-R@1, Full mAP và Same-ID AP với readout hiện tại. Confidence \(g\) lịch sử có support ở route selector hai Subject. Phần Single cần một đo lường phù hợp với membership nhiều người và NULL. [Chuyển trạng thái ID-R@1](../runs/rcr-research-base-20261208/id-r1-transitions.json)
4. Kiểm tra semantic preservation của \(H_{\rm local}\) trước khi thêm reader. Ưu tiên learned token relevance trên nguyên câu với không gian pooled SigLIP 2 đóng băng. Đo riêng role swap có nhãn, đổi tên Subject đồng bộ, quan hệ đối xứng và nhóm. Dùng toàn bộ TRAIN hợp lệ cho phần fit sau khi khôi phục quyền truy cập cache đầy đủ.
5. Thêm một shared set reader nhỏ \(R_\theta(T,I,A)\) trên body, scene, box và relative coordinates nếu \(H_{\rm local}\) giữ được semantic alignment. Kiểm tra within-group, cross-Subject và bystander theo cùng giao thức. Giữ selection và role counterfactual làm giám sát và chẩn đoán. Full VAL của ACRR cộng residual giảm mAP, kể cả sau cải thiện tọa độ cạnh. Data scaling trước đây chưa ủng hộ giả thuyết thiếu số lượng TRAIN. Giữ ACRR, S3H và GFPR làm đối chứng trong harness. [Báo cáo ACRR](context_acrr_report.vi.md)
