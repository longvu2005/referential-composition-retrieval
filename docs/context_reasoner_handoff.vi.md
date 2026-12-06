# Bàn giao tiếp tục nghiên cứu RCR Context Reasoner

Cập nhật ngày 07-12-2026, giờ Việt Nam. Workspace là `/Volumes/T9/referential-composition-retrieval`. Đợt nghiên cứu gần nhất lưu tại `runs/rcr-context-repair-20261206/`. [Bàn giao lịch sử](../HANDOFF.md) · [Chính sách repository](../AGENTS.md) · [Giao thức benchmark](benchmark_protocol.md)

## Prompt có thể gửi cho AI tiếp quản

```text
Tiếp quản nghiên cứu RCR Context Reasoner tại /Volumes/T9/referential-composition-retrieval.
Đọc docs/context_reasoner_handoff.vi.md, AGENTS.md, docs/benchmark_protocol.md
và phần mới nhất của HANDOFF.md. Lấy D+A4 SigLIP 2-only với Unified Subject
Assignment làm nền. Đối chiếu runs/rcr-context-reasoner-20261206/baseline-lock.json
và replay recipe explicit_roles theo lệnh trong tài liệu bàn giao.

Mục tiêu bắt buộc là +2 điểm Full mAP và +5 điểm RELATIONAL mAP so với D+A4 đã
khóa. Yêu cầu cùng chiều ở seed 0 và 21, CI 95% ghép theo album loại trừ 0 trên
cohort xác nhận độc lập. Chỉ chỉnh Context Reasoner và trả một H_ctx cho ranking.
Sử dụng TRAIN để fit và hiệu chỉnh, DEV để phát triển. CONFIRM 188 và VAL 325
đã mở là chẩn đoán. Dành canonical TEST cho recipe cuối đã khóa.

Trạng thái bàn giao là BLOCKED_DATA. Champion cùng calibration tăng +1,911 Full
và +3,020 RELATIONAL trên DEV. Bản hiệu chỉnh scale trên TRAIN tăng +2,191 Full
và +2,862 RELATIONAL trên DEV. RELATIONAL tốt nhất của một arm khác là +3,167.
Toàn bộ 1.799 query VAL canonical đã xuất hiện trong archive đánh giá.

Kiểm tra trước xem queue train-annotation-2x2.csv đã có nhãn mới được duyệt
hay cohort mới giữ riêng theo album chưa. Ưu tiên hard negatives cùng danh
tính cho hành động, người nhận và người thứ ba. Chỉ sử dụng nhãn có provenance
đủ mạnh. Tiếp tục các thí nghiệm có giả thuyết từ audit, dùng GPU đã cấp và
ghi kết quả vào run mới. Giữ log thất bại, cập nhật HANDOFF.md và báo cáo tiếng Việt.
```

## Việc đã hoàn thành

1. **Chốt baseline tích hợp.** Replay Top-500 archive khớp cả sáu bảng thứ hạng. Sau đó chạy lại coarse retrieval với ownership mới và dùng đúng một assignment cho identity, coverage, confidence và context. Các mức tăng bên dưới lấy lượt tích hợp này làm nền. Ba cohort DEV và diagnostic dùng đúng thứ tự gallery 1.899 ảnh. Baseline TRAIN riêng gồm 480 query, gallery 3.053 ảnh. [Khóa baseline tích hợp](../runs/rcr-context-reasoner-20261206/baseline-lock.json) · [Replay archive](../runs/rcr-context-reasoner-20261206/parity/replay.json)
2. **Phân tách lỗi assignment, semantic và reranking.** Oracle giữ nguyên gate A4 đạt +11,023 điểm Full mAP và +18,930 RELATIONAL trên DEV. Chỉ nâng ảnh dương cho +1,360 và +3,891. Chỉ hạ phần bù catalog cho +10,551 và +17,701. Hạ trong nhóm cùng danh tính cho +5,760 và +11,188. Kiểm oracle assignment có đúng target slot ở 182/193 Full Positive kiểm được tại seed 0. Phần bù catalog ở đây là đối chứng đánh giá. [Oracle](../runs/rcr-context-repair-20261206/bottlenecks.json) · [Đối chiếu ảnh](../runs/rcr-context-repair-20261206/dev-failures.jpg) · [Audit assignment](../runs/rcr-context-reasoner-20261206/full-text-pilot/report.json)
3. **Khôi phục supervision có nguồn.** Audit tìm 842 quyết định cặp câu TRAIN khớp hash, 698 cặp đủ hai slot, 165 pure swaps. Ghép mệnh đề tư thế loại trừ nhau từ positive review thu được 663 trường hợp cùng danh tính. Sau lọc cache có 429 phép so sánh từ 89 query, còn 319 cặp fit sau khi dành album hiệu chỉnh. Đây là đối chứng suy ra từ nhãn tư thế đã duyệt. Ghép điều kiện đầy đủ giữa hai ảnh từ review cũ cho 0 ca âm có nhãn trực tiếp. [Audit](../runs/rcr-context-reasoner-20261206/supervision.json) · [Provenance tư thế](../runs/rcr-context-repair-20261206/pose-pairs-expanded.json)
4. **Xây và khóa pilot mới.** Mã nghiên cứu trong `scripts/experiments/context_repair/` kết hợp ngữ nghĩa vùng tương tác, mâu thuẫn tư thế, người thứ ba và biên phân vai của SigLIP 2. Recipe `explicit_roles` dùng cùng shortlist, target slots, confidence, `S_base`, λ và calibration A4 trong so sánh chính. Replay DEV khớp từng thứ hạng ở cả hai seed. [Mã](../scripts/experiments/context_repair/) · [Khóa chọn mô hình](../runs/rcr-context-repair-20261206/selection-lock.json) · [Checkpoint pilot](../runs/rcr-context-repair-20261206/pilot-champion.pt)
5. **Kiểm tra kết quả và tái lập.** Regression lõi và harness đạt 110 pass, một test CUDA được skip trên CPU. Fit lại predictor tư thế seed 0 trên RTX 4060 khớp từng trọng số và vector prompt. Bộ launcher Modal lịch sử được tách khỏi suite lõi. Manifest kiểm SHA-256 của 75 artifact, bao gồm output, test và snapshot mã. [Log CPU](../runs/rcr-context-repair-20261206/tests/cpu-final.log) · [Đối chiếu](../runs/rcr-context-repair-20261206/tests/verification.json) · [Manifest](../runs/rcr-context-repair-20261206/manifest.json)

### Số liệu dùng làm mốc

| Cohort | D+A4 Full mAP seed 0 / 21 | D+A4 RELATIONAL mAP seed 0 / 21 | Vai trò |
| --- | ---: | ---: | --- |
| DEV 128 | 65,974% / 63,912% | 55,878% / 56,632% | Phát triển |
| CONFIRM 188 | 70,596% / 69,997% | 54,168% / 52,305% | Chẩn đoán đã mở |
| VAL 325, tên `extra` trong file | 63,862% / 64,924% | 69,854% / 68,772% | Chẩn đoán đã mở |

Các số 65,724%, 70,486% và 64,552% trong tài liệu cũ là pilot với shortlist archive cố định. Dùng file `baseline/{cohort}-{seed}.pt` của lượt tích hợp để nối tiếp các so sánh gần nhất.

| Pilot so với A4 khóa | Δ Full mAP và CI 95% | Δ RELATIONAL và CI 95% | Δ DUAL | Δ Same-ID AP | Δ ID-R@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `explicit_roles`, DEV, calibration chung | +1,911 [−0,014 đến +3,841] | +3,020 [+1,013 đến +6,656] | +4,624 | +1,497 | +1,953 |
| `explicit_roles`, DEV, scale fit trên TRAIN | +2,191 [+0,491 đến +4,167] | +2,862 [+0,765 đến +6,790] | +5,904 | +1,720 | +2,344 |
| Cùng bản trên so với A4 cũng fit scale | +2,076 [+0,361 đến +4,079] | +2,836 [+0,749 đến +6,790] | +5,469 | +1,597 | +2,344 |
| Recipe cố định trên CONFIRM 188 | +0,408 [+0,025 đến +0,876] | +1,288 [−1,071 đến +4,912] | +2,402 | +0,419 | +0,266 |
| Recipe cố định trên VAL 325 | +0,399 [+0,023 đến +1,089] | +1,361 [−0,001 đến +3,088] | +1,724 | +0,453 | +0,154 |

Đơn vị là điểm phần trăm, trung bình hai seed. CI ghép theo query qua hai seed rồi bootstrap 8.000 lần theo cụm album. Recipe cố định trên DEV tăng Full mAP +2,007 và +1,816, RELATIONAL +3,092 và +2,949. Arm RELATIONAL cao nhất là `selective_bound` với `witness_veto=joint`, tăng +3,167 RELATIONAL và +1,675 Full. Bản scale TRAIN chỉ được đánh giá trên DEV. H-only cặp câu verified của champion đạt 43/50 và 42/49, A4 đạt 40/50 và 40/49. Visual-null hòa toàn bộ. Text-only đạt 19/50 và 20/49. Trên 12 pure swaps DEV, champion đạt 9/12 và 8/12 so với 7/12 ở mỗi seed. Hai diagnostic giữ số đảo vai đúng bằng A4. [Tổng hợp khoa học](../runs/rcr-context-repair-20261206/scientific-summary.json) · [Leaderboard](../runs/rcr-context-repair-20261206/leaderboard.csv) · [Kiểm tra H-only](../runs/rcr-context-repair-20261206/verified-pair-check.json) · [Replay diagnostic](../runs/rcr-context-repair-20261206/held-diagnostic/report.json)

### Recipe cần tái lập

- Phạm vi thay đổi là biểu diễn điều kiện, evidence và logic nội bộ của Context Reasoner cùng đối chứng normalization. Đóng băng BPJDet-S, hai encoder SigLIP 2, selector grounding, D projection, threshold, Partial Hungarian/NULL, ownership, coverage, confidence, coarse retrieval, Top-500 và mọi thành phần `S_base`. Dùng duy nhất một `H_ctx` cho ranking. FAFA, FDA, CLIP và backbone bổ sung nằm ngoài recipe thử nghiệm.
- Ranking khóa là `S = S_base + 0.48*g + 1.44*g*tanh((H_bound - median_q(H_unbound))/sigma)`. `H_unbound` là trung bình của hai thứ tự crop cùng cặp. Tâm lấy trên support A4 của từng query. `sigma` gốc theo seed 0 và 21 lần lượt là `0.35458990931510925` và `0.3558959364891052`. Recipe scale TRAIN dùng `0.40556755661964417` và `0.35061532258987427`, fit trên 14 query TRAIN đủ support mỗi seed. Cùng lưới λ của cả hai phương pháp gồm `0`, `0.36`, `0.72`, `1.08`, `1.44`. [Khóa recipe](../runs/rcr-context-repair-20261206/selection-lock.json) · [Scale TRAIN và grid](../runs/rcr-context-repair-20261206/train-calibration.json)
- Gọi `C` là H của A4 cộng hiệu chỉnh vùng và cap hình học, rồi lấy penalty mạnh hơn giữa tư thế và witness. Với `G` là phần hình học đã cap và `V = C − G`, recipe lấy `H = G + mean(V) + rho*(V - mean(V)) + 0.45*directed_native_margin`. `rho=1` cho predicate có hướng đã parse, `rho=1/3` ở các điều kiện còn lại. `directed_native_margin` bật cho predicate phi không gian có hướng. `attribute_contrast=true`, `witness_veto=mismatch`. Code chính ở `conjunction.py`, `binding.py` và `diagnostic.py`.
- Vùng pixel đọc tối đa 36 ứng viên có assignment đầy đủ theo thứ hạng A4 khóa. Sau đó vẫn rerank toàn bộ shortlist gốc. Chủ yếu dùng crop từ RGB letterbox 256×256 có sẵn và SigLIP 2 đúng revision. Prompt cảnh thay số Subject bằng từ chỉ người theo thứ tự mạch câu. [Kế hoạch vùng](../runs/rcr-context-repair-20261206/regions-plan.json) · [Kiểm độ phân giải](../runs/rcr-context-repair-20261206/detail-evaluation/report.json)
- `pilot-champion.pt` chứa công thức cùng predictor tư thế hai seed và tham chiếu khóa D+A4. Inference tái lập dùng thêm các bank vùng, scene và text. Production hiện dùng checkpoint D+A4 schema điểm 8. [Checkpoint nền](../runs/rcr-d-a4-production-20261206/checkpoints/) · [Biên bản tích hợp](../runs/rcr-d-a4-production-20261206/manifest.json)

## Phép thử đã loại hoặc giới hạn

| Hướng đã chạy | Bằng chứng quyết định |
| --- | --- |
| Thay H bằng native global cosine | H-only phân biệt tốt nhiều ảnh cùng ID theo catalog. Khi thay H, DEV giảm 2,721 Full mAP và 3,733 RELATIONAL. |
| Native local, patch pooling, vùng union cũ, learned residual từ cặp câu | Mức tăng nhỏ. Champion cũ chỉ +0,234 Full và +0,266 RELATIONAL trên DEV. Hai diagnostic không giữ gain RELATIONAL. |
| Học absolute truth hoặc pairwise từ cặp câu với thêm crop | H-only trên TRAIN calibration cải thiện nhẹ. Retrieval gần A4 hoặc giảm. |
| Thêm loss xếp hạng ảnh cho predictor tư thế | Độ đúng tư thế trên TRAIN giữ riêng tăng ở một seed, giảm ở seed kia so với chỉ CE nhãn tư thế. DEV Full mAP giảm. Champion giữ predictor chỉ CE. |
| Dùng lại ảnh gốc với crop giống thumbnail | Đã thử 167 cặp vùng, 24 query mỗi seed. Native accuracy chỉ nhích, hiệu quả rerank nhỏ hoặc giảm. |
| Fit biên đảo vai tuyến tính | Anchor và learned đều đúng 23/34 cặp TRAIN calibration. Learned kém phương án giữ native role margin có điều kiện. |
| Đọc chiều sâu `front/behind` từ box | Đúng 9/11 trên TRAIN giữ riêng so với 6/11 thủ công. Chỉ bốn query DEV đủ support, mAP gần đối chứng. |
| Bỏ phân vai hoặc chỉ cap geometry | Bỏ phân vai có thể tăng DUAL nhưng làm RELATIONAL yếu hơn phiên bản bound. Cap geometry riêng hầu như không tăng. |

[Ablation đợt đầu](../runs/rcr-context-reasoner-20261206/atomic-pilot/report.json) · [Ablation vùng ảnh](../runs/rcr-context-repair-20261206/region-pilot/report.json) · [Ablation tư thế](../runs/rcr-context-repair-20261206/pose-pilot/report.json) · [Ablation phân vai](../runs/rcr-context-repair-20261206/binding-clauses/report.json)

## Điểm bắt đầu cho lượt tiếp theo

1. **Kiểm tra đầu vào mới.** Queue có 18 ca TRAIN ở 18 album ảnh ứng viên, gồm 10 RELATIONAL và 8 DUAL. Có 8 ca nhắc người thứ ba. Mỗi hàng có hai câu đã có nhãn đúng/sai trên ảnh gốc và hash review. Hai cột `candidate_truth_sentence_1` và `candidate_truth_sentence_2` trên ảnh thứ hai đang `pending`. Với từng câu, lưu đánh giá đúng, sai, mơ hồ hoặc thiếu evidence cùng provenance của quyết định. Chỉ tạo test 2×2 hoàn chỉnh khi cả bốn ô có nhãn xác định. Tie tính là sai trong strict group accuracy. [Queue TRAIN](../runs/rcr-context-repair-20261206/train-annotation-2x2.csv)
2. **Ưu tiên phân biệt ngữ nghĩa trên ảnh cùng ID.** Nguồn hiện có nghiêng về cặp câu trên cùng ảnh và tư thế. Audit hiện có 43 query TRAIN qua parser người thứ ba, trong đó mẫu trực tiếp người đứng giữa hai Subject không có ca TRAIN tương đương qua parser. Với nhãn mới, ưu tiên sự khác nhau ở người thực hiện, người nhận, hành động với đồ vật, hoặc cùng vị trí nhưng sai người hoặc sai trang phục. Đối chứng witness nên kiểm tra rằng cùng một detection ngoài hai slot đã gán đồng thời thỏa vị trí và mô tả. So với scorer `mismatch`, đo riêng ảnh sai mô tả ở đúng vị trí và ảnh đúng mô tả ở sai vị trí. Dùng cặp ảnh verified để kiểm H-only trước khi xét rerank. [Mã witness](../scripts/experiments/context_repair/witnesses.py) · [Oracle theo query](../runs/rcr-context-repair-20261206/bottlenecks.json)
3. **Giữ cohort xác nhận thật sự độc lập.** 1.799/1.799 query VAL đã có trong archive, thuộc 80 cụm album theo audit. Cần một cohort có Full Positives đã duyệt và đủ RELATIONAL, giữ riêng theo album tham chiếu, đích và positive trước khi fit hoặc chọn recipe. Nếu có cohort mới, khóa gallery, query, evaluator và recipe trước lượt chấm. Một lần thất bại sẽ chuyển cohort đó sang chẩn đoán. [Audit VAL](../runs/rcr-context-reasoner-20261206/supervision.json)
4. **Giao thức thử tiếp.** Chỉ dùng public Subject slots và evidence visual khi inference. Dữ liệu thiếu trong Full Positives chỉ dùng để tìm ca cần duyệt hoặc đo oracle. Tập TRAIN dùng fit và calibration. DEV dùng chọn phương án, ưu tiên seed 0 rồi xác nhận seed 21. Mọi arm cần cùng base, candidate pool, evaluator và budget hiệu chỉnh. Báo cáo toàn cohort cùng common support, macro, Full R@1, ID-R@1, Same-ID AP, cases, spatial/non-spatial, strict swap và visual-null/text-only/unbound. Giữ bootstrap ghép theo album. Nếu chưa có nhãn mới hoặc cohort mới, các phép thử còn khả thi vẫn là pilot chẩn đoán và trạng thái xác nhận vẫn `BLOCKED_DATA`.

Tiêu chí bổ trợ là +2 điểm Macro Full mAP, +3 DUAL, +2 Same-ID AP, +10 verified role-swap và ID-R@1 giảm tối đa 1 điểm. Tiêu chí chính là +2 Full mAP và +5 RELATIONAL mAP trên xác nhận độc lập, cùng chiều theo seed và CI 95% ghép album loại trừ 0. Hai đợt Context Reasoner này có 0 lượt chấm canonical TEST. Chỉ promote sau khi đạt tiêu chí chính, qua đối chứng shortcut và hoàn tất quy trình khóa. Trong đợt kế tiếp, tạo run mới và ghi thêm vào `HANDOFF.md`.

## Đường dẫn và artifact để tái lập

| Nguồn | Đường dẫn từ root repository, trừ khi ghi rõ |
| --- | --- |
| Config và mã production | `configs/proposed.yaml`, `src/rcr/proposed/{ranking.py,scores.py,conditions.py,nn/reasoning.py}` |
| Baseline khóa, checkpoints và snapshot nền | `runs/rcr-context-reasoner-20261206/{baseline-lock.json,baseline/,baseline-source-v2.tgz}`, `runs/rcr-d-a4-production-20261206/checkpoints/` |
| Export cho DEV và TRAIN pilot | `/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/dev` |
| Export diagnostic 188 | `/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/confirm` |
| Export diagnostic 325 | `runs/rcr-siglip2-identity-pilot-20261205/expanded-input/final` |
| Detector khóa trên pilot | `/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/cache/detections` |
| SigLIP crop và scene | `runs/rcr-siglip2-identity-pilot-20261205/crop-cache`, `runs/rcr-grounded-context-20261206/context-features.pt` |
| Canonical export và nhãn | `dataset/data/final`, `dataset/data/work/positives/positive_sets.jsonl`, `dataset/data/work/context_pairs/{candidates,reviewed}.jsonl` |
| Các bank để replay champion | `runs/rcr-context-repair-20261206/{regions-plan.json,regions-thumbnail.pt,diagnostic-text.pt,pose-reader-gpu.pt,diagnostic-reviews.json}` |
| Artifact giữ lại | `runs/rcr-context-repair-20261206/{selection-lock.json,pilot-champion.pt,manifest.json,leaderboard.csv,scientific-summary.json}` |
| Mã thí nghiệm và test | `scripts/experiments/context_repair/`, `scripts/experiments/context_reasoner/`, `tests/test_context_repair.py` |

Thư mục `runs/` thuộc gitignore và có dữ liệu cần chuyển riêng khi đổi máy. Worktree đang có thay đổi chưa commit ở các module production và harness. Git HEAD `3c0fc8d692f6afba086a77b1f9de7e424fa58145` chỉ mô tả commit nền. Dùng snapshot và SHA-256 để tái lập trạng thái đã chạy. `experiment-source.zip` chứa harness repair và test của đợt này, chạy cùng source nền và harness `context_reasoner/`. Nếu AI chỉ đọc tài liệu qua chat, gửi kèm bản bàn giao, hai lock, `scientific-summary.json` và `leaderboard.csv`. Để chạy, cấp quyền truy cập workspace, các cache và các file `.pt` theo bảng. [Snapshot repair](../runs/rcr-context-repair-20261206/experiment-source.zip) · [Snapshot nền](../runs/rcr-context-reasoner-20261206/baseline-source-v2.tgz)

### Lệnh replay DEV trên CPU cùng workspace

Lệnh dùng các cache đã lưu và tạo một thư mục kết quả mới. Đầu ra chuẩn là Full mAP 67,9809% ở seed 0 và 65,7278% ở seed 21 cho `selected`, với toàn bộ rankings khớp `dev-locked-replay/rankings.pt`.

```bash
cd /Volumes/T9/referential-composition-retrieval
export PYTHONPATH=src:.
RCR_PY=/opt/anaconda3/envs/binding-cpr/bin/python
RCR_PILOT=/Volumes/T9/runs/rcr-context-science-20261205/pilot-input
RCR_PREV=runs/rcr-context-reasoner-20261206
RCR_REPAIR=runs/rcr-context-repair-20261206
RCR_REPLAY_DIR="$(mktemp -d "$PWD/runs/rcr-handoff-replay.XXXXXX")"

"$RCR_PY" -m scripts.experiments.context_repair.diagnostic evaluate \
  --lock "$RCR_REPAIR/selection-lock.json" \
  --plan "$RCR_REPAIR/regions-plan.json" \
  --regions "$RCR_REPAIR/regions-thumbnail.pt" \
  --text "$RCR_REPAIR/diagnostic-text.pt" \
  --detections "$RCR_PILOT/cache/detections" \
  --crops runs/rcr-siglip2-identity-pilot-20261205/crop-cache \
  --scene runs/rcr-grounded-context-20261206/context-features.pt \
  --pose "$RCR_REPAIR/pose-reader-gpu.pt" \
  --reviews "$RCR_REPAIR/diagnostic-reviews.json" \
  --baseline dev-0 "$RCR_PREV/baseline/dev-0.pt" "$RCR_PILOT/dev" \
  --baseline dev-21 "$RCR_PREV/baseline/dev-21.pt" "$RCR_PILOT/dev" \
  --out "$RCR_REPLAY_DIR/dev"

"$RCR_PY" - "$RCR_REPLAY_DIR/dev/rankings.pt" \
  "$RCR_REPAIR/dev-locked-replay/rankings.pt" <<'PY'
import sys
import torch

new, known = [torch.load(p, weights_only=True, map_location="cpu") for p in sys.argv[1:]]
for seed in ("dev-0", "dev-21"):
    assert torch.equal(new[seed]["selected"], known[seed]["selected"]), seed
    print(seed, "rankings exact")
PY
```

Kiểm thử lõi từ root repo với cùng `RCR_PY` và `PYTHONPATH`. Thư mục tạm nằm trên T9 để tránh lỗi hết dung lượng của ổ hệ thống.

```bash
RCR_TEST_DIR="$(mktemp -d "$PWD/runs/rcr-handoff-tests.XXXXXX")"
"$RCR_PY" -m pytest -q --basetemp="$RCR_TEST_DIR/pytest" \
  --ignore=tests/test_modal_tools.py \
  scripts/experiments/context_reasoner/test_context_reasoner.py tests
```

### Môi trường GPU đã cấp

- Máy RTX 4060 8 GiB, SSH `ssh -p 10533 root@90.84.236.149` bằng cấu hình SSH đã được cấp. Đọc `/etc/vast-agents-guide.md` trên máy trước khi chạy. Kiểm tra read-only ngày 07-12 truy cập được server và các cache nêu dưới.
- Python `/venv/main/bin/python`. Dependency đã dùng ở `/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages`. Snapshot `src` production ở `/workspace/runs/rcr-context-reasoner-20261206/baseline-source-v2/src`. Các helper nghiên cứu trước ở `/workspace/runs/rcr-context-reasoner-20261206/clauses-src`.
- Cache crop `/dev/shm/rcr-siglip2-identity-pilot-20261205/crops`. HF snapshot offline ở `/dev/shm/rcr-siglip2-hf`. Vùng pixel đã dùng đúng `google/siglip2-base-patch16-256` revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` và BF16 trên RTX 4060.
- Lúc kiểm tra, `/workspace` còn khoảng 37 MiB và `/dev/shm` còn 3,8 MiB. Tái sử dụng cache, stream tensor ra volume T9 và lưu log riêng. Nếu mount hoặc cache tạm mất, đối chiếu fingerprint trước khi phục hồi cache. Dùng một GPU đã cấp, seed xác định và artifact mới cho thí nghiệm mới.
