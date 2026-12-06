# Context Reasoner trên D+A4 tích hợp

Các lượt nghiên cứu và kết quả nằm trong `runs/rcr-context-reasoner-20261206/`. Baseline gọi scorer production và lưu đầy đủ query ID, gallery, checkpoint, coarse order, Top-500, assignment, confidence và H. Sáu lượt VAL dùng export pilot đã lưu. Hai lượt TRAIN dùng cho chuẩn hóa. [Giao thức chuẩn](../../../docs/benchmark_protocol.md) · [Bàn giao](../../../HANDOFF.md)

| Bước | Entry point | Artifact chính |
| --- | --- | --- |
| Baseline tích hợp trên RTX 4060 | `run_baseline.bash`, `baseline.py` | `baseline/*.pt`, `baseline-lock.json`, `baseline-source-v2.tgz` |
| Ceiling, support, margin và saturation | `diagnose.py` | `oracle-{dev,confirm,extra}.json` |
| Đối chiếu quyết định TRAIN và lịch sử VAL | `supervision.py` | `supervision.json` |
| Thu đặc trưng ở các crop đã gán | `evidence.py`, `pack_scores.py` | `evidence-request.json`, `evidence-gpu.pt`, `semantic-features.pt` |
| Bổ sung crop canonical và fit reader | `extra_evidence.py`, `fit.py` | `extra-train-manifest.json`, `verified-fit-full.pt`, `fit-full.pt` |
| Mệnh đề theo actor, replay và chọn DEV | `clauses.py`, `pack_scores.py`, `evaluate.py` | `atomic-features.pt`, `atomic-pilot/`, `selection-lock.json`, `pilot-champion.pt` |
| Kiểm chứng recipe đã khóa | `held_replay.py`, `spatial_2x2.py` | `held-diagnostic/`, `spatial-2x2.json` |
| Bàn giao | `summary.py`, `annotation_queue.py` | `scientific-summary.json`, `leaderboard.csv`, `annotation-queue.csv` |

Các stage CUDA dùng lại cùng revision SigLIP 2. Stage trích xuất gửi tensor qua stdout và log qua stderr. `baseline-lock.json` ghi cấu hình hiệu lực và đường dẫn cache của từng lượt. `manifest.json` ghi hash của các snapshot nguồn, phiên bản export, input train và kết quả. Visual-null và text-only dùng kiểm tra cặp câu đã duyệt. So sánh ảnh theo phần bù catalog thuộc chẩn đoán evaluator.

Lệnh tái chấm DEV từ run đang lưu

```bash
PYTHONPATH=src:. python -m scripts.experiments.context_reasoner.evaluate \
  --final-dir /Volumes/T9/runs/rcr-context-science-20261205/pilot-input/dev \
  --baseline-dir runs/rcr-context-reasoner-20261206/baseline \
  --features runs/rcr-context-reasoner-20261206/atomic-features.pt \
  --learned runs/rcr-context-reasoner-20261206/fit-full.pt \
  --seed 0 21 --out runs/rcr-context-reasoner-20261206/replay-dev
```

Mỗi dòng queue chỉ định một ảnh đích cần duyệt. Người duyệt đối chiếu mô tả với ảnh tham chiếu và đánh giá đầy đủ điều kiện ở ảnh đích. Các nhãn cần ghi là `positive`, `negative`, `ambiguous` hoặc `insufficient_evidence`. Cặp huấn luyện ảnh chỉ hình thành sau khi có quyết định được ghi và băm.
