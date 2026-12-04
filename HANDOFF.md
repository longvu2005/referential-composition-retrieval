# Bàn giao nghiên cứu RCR

Cập nhật ngày 2026-12-04 theo giờ Việt Nam. Repository làm việc là `/Volumes/T9/referential-composition-retrieval`. Phiên Codex trước chạy công cụ từ `/Volumes/T9/best_repo` và lưu kết quả thí nghiệm dưới `outputs/` ở đó. Hai đường dẫn thuộc hai repository khác nhau.

## Mục tiêu và yêu cầu hiện tại

- So sánh run RCR v12 mới với v11 và điều tra vì sao validation tăng ở epoch 6–8 rồi chững lại. Đọc cả luồng từ nhãn, tạo batch, matching và loss đến retrieval, calibration và chọn checkpoint.
- Tìm giải pháp xử lý nguyên nhân hệ thống, tránh chắp vá bằng cách tăng epoch hay chỉnh tham số rời rạc. Dùng GPU **NVIDIA L4 trên Modal của người dùng** cho các lần train nhỏ và so sánh có đối chứng trước khi người dùng chạy train thật.
- Chỉ dùng các truy vấn retrieval gốc và nhãn đã rà soát trong pilot. Người dùng đang kiểm tra dữ liệu **hoán đổi Subject**. Giữ dữ liệu này ngoài train và đánh giá cho đến khi người dùng xác nhận có thể dùng. Manifest của pilot có 0 ví dụ tổng hợp hoặc hoán đổi Subject.
- Yêu cầu mới nhất là ghi lại ngữ cảnh trong `HANDOFF.md`. Việc bàn giao chỉ tạo tài liệu, không sửa source. Các job pilot đã hoàn thành. Chưa đưa công thức mới vào CLI chính, chưa chạy train đầy đủ cho phương pháp mới và chưa dùng split TEST.

Baseline cho bước tiếp theo là checkpoint v11 với điểm context có giới hạn. Đây là cấu hình có Full mAP tốt nhất trên replay toàn VAL trong pilot. Hai seed fine-tune đầu ra context thắng v11 gốc theo checkpoint score trên tập xác nhận nhưng đều thua chính baseline mới trước khi cập nhật trọng số. Chưa chọn một checkpoint context mới để thay v11.

## Repository, revision và trạng thái Git

| Mốc | Revision hoặc trạng thái |
| --- | --- |
| RCR hiện tại | `main` tại `4367f6b7bc6fda75a28a6c7449acd64e1625bb27`, commit `dataset`. `main...origin/main` có ahead/behind 0/0 tại thời điểm chụp trạng thái. |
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

## Dữ liệu, run và đường dẫn cần giữ

- v11 tại `/Users/vulong1812/Downloads/runs_b5e2a1ed3ea1a82d28b97c7b4206229844fa42dc/proposed`.
- v12 tại `/Users/vulong1812/Downloads/runs_6a51dc972c94f3af1c821541aa51da3594ef8fe1/proposed`.
- Mỗi run có `best.pt`, `config.yaml`, `selected.yaml`, `history.jsonl`, `hard_negatives.json`, `runtime.json`, `evaluation/epoch_*/` và `selected/val/{rankings.pt,metrics.json,run.json}`. Các artifact v11 hiện có đến epoch 14 và v12 đến epoch 25. Hai run GPU gốc dùng RTX 4060, seed 0.
- Dataset canonical tại `dataset/data/final`, version `0.1.0`, 4.893 train, 1.799 VAL, 2.307 TEST. Gallery VAL có 5.684 ảnh. Mỗi truy vấn loại ảnh tham chiếu của chính nó. Full Positive là ảnh có đủ người và thỏa toàn bộ điều kiện. Báo cáo dùng AP trên thứ tự đầy đủ của gallery. `checkpoint_score = (Full mAP + macro Full mAP qua bốn case) / 2`.
- Audit `runs/data_audit_final.json` của snapshot dùng cho hai run xác nhận catalog cùng danh tính có scope đầy đủ cho 4.893 train và 1.799 VAL. Điều này xác nhận phạm vi review, còn nhãn semantic vẫn dựa vào quyết định của người duyệt.
- Catalog `dataset/data/final/context_pairs.jsonl` trong snapshot đã kiểm tra là inventory câu điều kiện viết lại cho **cùng ảnh đích**. Lúc đo, cả 859 dòng train đều `pending_generation`. Một câu viết lại được duyệt sai trên ảnh đó chỉ cung cấp nhãn cho đúng cặp câu–ảnh đó. Đây là dữ liệu ngoài phạm vi pilot hiện tại.
- Cache local tại `cache/detections`, `cache/scene`, `cache/person-queries`, `cache/person-images.tar`. ID FAFA `64ca7419706c423b85cc158571a0e17a`, scene `296b07989ca74b95a79cd22e08650442`, detection `12f87c03fab408b55ed59df620eeb1f41f8f3fc747c3936fdf4ea50d4ac6a6ba`. Fingerprint VAL của pilot `f7d03bfa85f5611850fb3e81a87fd96e6d459251b69905bc1a6af5ee9a7783c1`.

## Luồng cần hiểu trước khi sửa

1. `rcr.common.data.load_rcr_data` đọc export và split. `inference_samples` bỏ nhãn nội bộ trước khi chuyển truy vấn cho model. CLIP encode mô tả chọn người và câu thay đổi. FAFA query cache dùng điều kiện theo Subject qua `subject_conditions`. Danh tính GT, case và Full Positive là nhãn train/eval, không đưa vào scorer khi suy luận.
2. Grounding dự đoán ownership của crop tham chiếu. `exclusive_membership` nhận crop theo `tau_bg`, còn xác suất ownership dùng background logit 0. Dense coarse kết hợp nhánh identity và nhánh state qua `combine_scores` và giữ Top-500.
3. `partial_identity_matching` chọn assignment Hungarian rời rạc từ identity dự đoán. Mapping đóng băng trong scoring. `B` là điểm FAFA FDA, lấy top-6 token body theo truy vấn và pooling `subject_mean` trên Subject. `C` là coverage của assignment. `H` là điểm CLS của context reasoner. Khi không có match, `H=0`.
4. v11 dùng vector trung bình top-6 token FAFA đã chọn theo truy vấn cho target body và pooled head nếu thấy đầu. Scene đọc reference trước khi person đọc scene. v12 dùng đặc trưng body/head đã gộp cho context và đổi thứ tự attention thành person đọc reference rồi đọc scene. FDA, assignment, coverage và nền coarse được kiểm chứng giống nhau.
5. Scorer gốc tính điểm fine `B + a*C + b*H` với `binding_scale=1`. Khi `eta>0`, retrieval tính `z(fine) + eta*z(coarse)` trên phần finite của cùng Top-500, dùng population std. Sort ổn định giữ thứ tự coarse khi hòa, rồi nối đuôi coarse. Train context v12 dùng pairwise softplus trên `(B + 0.06*C + 0.05*H) / 0.1`, thiếu chuẩn hóa và coarse fusion của điểm triển khai. Rejection hinge bắt đầu ở epoch 11, chỉ phạt một số lần `H` làm xấu thứ tự wrong-ID.

### File và entry point chính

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

## Chẩn đoán từ hai run gốc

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

## Công thức đã kiểm chứng và lý do chọn

Dùng checkpoint v11 `best.pt`. Tách score nền cố định khỏi hiệu chỉnh do context học được, rồi đo trên chính score dùng để xếp hạng. Ký hiệu `z` là chuẩn hóa theo query trên cùng support coarse hữu hạn của Top-500, dùng population std và quy tắc eps của repository.

```text
S0 = z(B + 0.06*C) + 0.125*z(coarse)
R  = 0.16*tanh((H - 0.013627292588353157) / 4.114328861236572)
S  = S0 + R
R  = 0 khi C = 0
tau_bg = -2
```

Tâm và độ lệch chuẩn của `H` lấy từ các cặp train pilot. Phần coarse ngoài Top-500 nối lại theo thứ tự ban đầu. Các thống kê `z` luôn dùng toàn shortlist hợp lệ, kể cả khi tính bằng nhiều batch. Công thức này đã chạy trong harness/replay. `score_recipe.json` là tham số bàn giao, chưa phải YAML dùng trực tiếp với CLI RCR. Giữ SHA256 checkpoint v11 `3a90e7c92c97ae8a44e49419e3410a44e27f05c9cb41a9ef64b4fb78b64ece2e` khi tái lập.

## Pilot Modal L4 và các phương án đã thử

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

### Modal và kiểm tra sai số

- Pipeline upload tensor đã đóng gói, dùng lại scene cache có SHA256 `2218f44576e439e0fd4030c1aec981f4c6c6c1f4e53cdf8261b93acbed19498f`. Cache person mặc định cũ trên Modal không khớp v11/v12 nên không dùng làm input matching. CLIP revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` trên `rcr-models` mã hóa 1.104 truy vấn gốc bằng L4. Worker dùng Torch 2.6.0+cu124, lượng CUDA peak được ghi là khoảng 1,60 GiB cho pilot chính.
- Lần mã hóa CLIP đầu lỗi vì tensor token còn ở CPU khi model ở GPU. `batch_frozen_clip` chuyển token/mask cùng device và lệnh kế tiếp hoàn thành.
- Lần screen đầu dừng vì max sai số `H` của pack vượt ngưỡng. Đối chiếu lại trên 80.000 cặp DEV và 152.000 cặp CONFIRM cho MAE khoảng 0,000329 và 0,000301. Tương ứng chỉ 1 và 2 cặp có sai số >0,02. V11 tái lập không đổi Full R@1 ở cả hai cohort. Checkpoint score thay đổi −0,00015 điểm phần trăm ở DEV và bằng archive ở CONFIRM. Pack dùng FP16 cho một số đặc trưng nên không yêu cầu từng `H` bitwise. Kiểm tra thêm 10.624 cặp train cho MAE điểm nền 2,75e-8 và xác nhận 100% wrong-ID đã giữ có trong shortlist đã lưu.
- Volume kết quả `rcr-runs` dưới `/_pilots/rcr-l4-original-context-20261204/{inputs,results}`. Scene đọc từ `rcr-cache`, weights CLIP từ `rcr-models`. Các lượt chạy dưới đây đã hoàn tất. [Mã hóa CLIP](https://modal.com/apps/longvuai1812/main/ap-B2UDB8Oq6j8qG5bEOuZ4yb) · [Fine-tune và xác nhận](https://modal.com/apps/longvuai1812/main/ap-KJTdbJN7RtnTre5jCF6sdF) · [Calibration](https://modal.com/apps/longvuai1812/main/ap-kikQpNVr7fHLH5VncbiO8o)

## Những gì đã tạo và cách tra cứu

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

## Kiểm thử, giới hạn và hướng tiếp theo

- Tại HEAD hiện tại, 6 kiểm thử CPU nhắm vào fusion, evidence alignment, sampling, hinge, gradient và import warmup base đã đạt trong 18,29 giây. Chạy với `PYTHONPATH=src:.`, `PYTHONDONTWRITEBYTECODE=1` và `pytest -q -p no:cacheprovider`. Ruff `--no-cache` đạt trên các script chẩn đoán và pilot. Công thức tính độ thay đổi AP khi đảo cặp đã được đối chiếu với AP chính xác trên mọi thứ tự nhị phân độ dài 7. Full suite chưa được chạy trong lượt bàn giao.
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
- `tools/modal_runtime.py` còn ánh xạ khóa `data.person_image_cache`, `data.person_query_cache` và `cache.supervision_file` của schema cũ. YAML hiện tại dùng `data.fafa_image_cache`, `data.fafa_query_cache` và `cache.supervision_cache`. Đã dùng launcher pilot riêng để tránh sai cache/schema. Sửa tương thích và chạy preflight trước khi dùng launcher RCR chính cho job mới.
- `--warmup-base` chỉ nhập matching base đã huấn luyện và khởi tạo lại phần context trong training workflow. Muốn dùng context v11 đã học làm đối chứng thì giữ/check đúng checkpoint v11 đầy đủ hoặc tái lập qua harness đã pin code. Không suy diễn kết quả fine-tune từ v11 thành kết quả train từ đầu. Người dùng muốn xem pilot trước khi chạy train thật, nên giữ train lớn và thay đổi production cho yêu cầu kế tiếp.
