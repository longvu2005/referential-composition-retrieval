# Điều phối Codex và Claude Code cho RCR

Bộ điều phối chạy cục bộ từ thư mục gốc của repo, với Python 3.11 trở lên. Dùng một Codex đã đăng nhập ChatGPT và một Claude Code đã đăng nhập thuê bao trong cùng môi trường hệ điều hành. Quyền truy cập Keychain và mạng của hai CLI phải hoạt động từ terminal chạy bộ điều phối.

```sh
python -m tools.research_supervisor init
python -m tools.research_supervisor doctor
python -m tools.research_supervisor start
```

Chạy `init` một lần. Nếu CLI Claude chỉ có trong VS Code, `init` tìm bản CLI đi kèm extension. Có thể chỉ định đường dẫn bằng `init --claude-bin /đường/dẫn/claude`. Cấu hình cục bộ ở `runs/rcr-cooperative/config.json`. Các trường `command` là mảng đối số, dùng đăng nhập hiện có của mỗi CLI. Sửa `model` và `effort` theo model mà từng tài khoản được dùng. Giá trị khởi tạo là Codex `gpt-6.2-sol` / `max` và Claude `claude-opus-5-5` / `high`. Giá trị cấu hình là yêu cầu gửi đi. Model và effort quan sát được xuất hiện riêng trong checkpoint và nhật ký.

`doctor` chỉ đọc trạng thái đăng nhập và hạn mức. `start` chạy ở foreground trong một terminal VS Code. Lần đầu cả hai khả dụng, mỗi CLI phải trả kết quả kiểm tra đọc chính sách chung trước khi khởi tạo nghiên cứu. Từ terminal khác, dùng:

```sh
python -m tools.research_supervisor status
python -m tools.research_supervisor pause
python -m tools.research_supervisor resume
python -m tools.research_supervisor redirect "Ưu tiên quan hệ có hướng và giữ identity"
python -m tools.research_supervisor stop
```

`pause` khóa việc cấp task mới. `resume` mở lại khóa của người dùng và vẫn kiểm tra cả hai hạn mức. `redirect` đổi mục tiêu trong phạm vi chiến dịch sau khi công việc đã cấp xong. `stop` đợi các lượt agent đang chạy và để pilot độc lập hoàn tất. Sau `stop`, chạy `resume` rồi `start` để mở lại. Khởi động lại máy, đóng terminal hoặc mất tiến trình điều phối cần chạy lại `start`; checkpoint vẫn nằm trên đĩa.

Khi đổi tài khoản Codex, dùng `doctor` với cùng profile mà supervisor sẽ dùng và đợi tiến trình cũ nhả khóa trước khi khởi động lại. Có thể ghim profile bằng lệnh `codex.command` bắt đầu với `env CODEX_HOME=...`. Nếu task Codex đang dở có rollout cục bộ, đưa riêng rollout đó vào thư mục phiên của profile mới và xác minh App Server đọc được phiên. Khai báo ID nguồn trong mảng `codex.continuation_sessions` của cấu hình cục bộ để supervisor fork lịch sử khi cấp lại đúng task. Các task đã hoàn tất giữ nguyên receipt.

## Cách hai agent làm việc

- Hai agent đề xuất và phản biện độc lập. Sau đó lead luân phiên viết bản giao thức chung, peer đọc đúng bản này và đề xuất sửa trực tiếp, rồi lead tích hợp thành giao thức thực thi. Giữ khác biệt về dự đoán bằng các arm hoặc phép thử phân biệt. Điểm review chỉ là căn cứ tham khảo. Chủ pilot triển khai giao thức chung, còn peer duyệt độc lập đúng digest.
- Phản biện đề xuất chọn `approve`, `revise` hoặc `reject`. Preflight phân biệt yêu cầu sửa triển khai, bác bỏ thiết kế khoa học và thiếu đầu vào bên ngoài. Sửa triển khai được thử tối đa hai lần với receipt cũ và digest mới, rồi chuyển câu hỏi còn mở sang kế hoạch tích lũy nếu hết lượt. Reviewer duyệt độc lập đúng digest trước khi runner chạy.
- `WAITING_TASK` giữ quyền sở hữu lượt đang chờ receipt. Worker có thể gắn lại một lần với run ID đã khóa mà không cấp pilot thứ hai. Worker đã kết thúc với lỗi có thể trở về chuẩn bị một hiện thực mới, tách thư mục và preflight lại. `BLOCKED_EXTERNAL` giữ checkpoint khi chưa xác minh được quyền sở hữu, kết quả từ xa hoặc đầu vào bắt buộc. Lỗi kỹ thuật không phải kết quả âm.
- Sau pilot, giữ hai phân tích độc lập rồi hợp nhất thành một câu hỏi nối tiếp, với bất đồng và chứng cứ được lưu trong checkpoint và ARA. Hai verdict `keep` hỗ trợ kiểm chứng mạnh hơn, hai `discard` thu hẹp giả thuyết, còn kết quả một phần hoặc bất đồng dẫn tới phép thử phân biệt có mục tiêu. Runner hiện chỉ hỗ trợ TRAIN. Một yêu cầu xác nhận trên split khác là nhu cầu bằng chứng cần ghi lại, không tự mở TEST.
- Chỉ bộ điều phối có quyền ghi file pilot và cấp runner. Cả hai agent đọc cùng AGENTS, HANDOFF, ARA và ledger. Khi có kết quả, hai agent phân tích độc lập và lưu bất đồng trong ARA. Quyết định `keep` phục vụ nghiên cứu. Promotion production và chấm TEST vẫn theo giao thức hiện hành.
- Skill được định tuyến theo giai đoạn. Supervisor đọc bản nguồn và tài liệu tham chiếu, rồi yêu cầu client dùng đúng nguồn. Nhật ký phân biệt skill được tải để cấp task, skill mà client phát hiện được và việc áp dụng do agent báo cáo có artifact. Các lượt xác minh CLI được ghi riêng.
- [Nhật ký Orchestra](../ORCHESTRA_LOG.md) ghi hoạt động và lý do chờ. [HANDOFF](../HANDOFF.md) giữ điểm tiếp quản. [ARA](../ara/PAPER.md) giữ provenance khoa học. Checkpoint và receipt nằm trong `runs/rcr-cooperative/`. Kết quả thực nghiệm dùng [ledger hiện có](../runs/rcr-sigir-20261208/ledger.jsonl).

## Hạn mức và điều kiện tiếp tục

Codex dùng `account/read` và `account/rateLimits/read` qua App Server. Để cấp lượt mới, tín hiệu `ordinaryUsageAllowed` phải là `true`, với các cửa sổ liên quan chưa chạm giới hạn. Claude dùng `auth status --json` và `/usage` ở chế độ JSON không tương tác. Claude Code 2.1.337 trả báo cáo `/usage` với 0 token mô hình trong môi trường này. Vì nội dung của báo cáo là văn bản, parser chỉ chấp nhận định dạng thuê bao nhận diện được, đủ cửa sổ bắt buộc và không có tín hiệu usage credits. Các trường quota bị thiếu hiện `UNKNOWN`. Trường reset của Claude giữ nguyên cách hiển thị của CLI.

Supervisor kiểm tra lại trước mỗi giai đoạn và trong lúc chờ. Khi một trong hai hết hạn mức, nó đợi cả hai có tín hiệu còn lượt thuê bao mới. Giờ reset chỉ để quan sát. Lỗi xác thực, tín hiệu mạng rõ ràng và trạng thái không xác định đều giữ hệ thống ở trạng thái chờ riêng. Cơ chế khác biệt về định dạng CLI, gói thuê bao hoặc việc bật chi tiêu ngoài thuê bao có thể yêu cầu xác minh thủ công rồi chạy lại `doctor`. Supervisor dùng đúng hai phiên đã đăng nhập. [Codex App Server](https://learn.chatgpt.com/docs/app-server#account-rate-limits) · [Claude Code /usage](https://code.claude.com/docs/en/costs#using-the-usage-command)

Giới hạn lượt công cụ của một task Claude (`error_max_turns`) được phân biệt với quota thuê bao. Khi cả hai agent vẫn AVAILABLE, supervisor tiếp tục cùng session qua `--resume`, bảo toàn stream trước và yêu cầu kết luận từ bằng chứng đã có với tối đa tám lượt công cụ bổ sung. Có tối đa ba lần cấp task cho mỗi giai đoạn; không tự mở lại toàn bộ khảo sát. Receipt cũ từng gắn UNKNOWN chỉ được phân loại lại khi stream có terminal `error_max_turns` đúng session.

`control.json` có thể giữ `pending_objective` với `after_cycle` để áp dụng chỉ đạo mới sau khi vòng hiện tại kết thúc. Supervisor cập nhật objective và revision cùng lúc tại ranh giới đó, giữ nguyên giao thức và kết quả của vòng cũ. Chỉ đạo ngày 08-12-2026 đặt `after_cycle: 2`: từ RCR-C0003 ưu tiên Full/Macro mAP, identity là chẩn đoán và guardrail linh hoạt. Watcher `reload-policy-at-boundary.py` nạp bản supervisor hỗ trợ thay đổi này khi RCR-C0002 kết thúc; không hủy task hiện hành.

## Runner và tiến trình có sẵn

Cấu hình ban đầu theo dõi E016 qua artifact cuối đã quy định. Đăng ký các job đã khởi chạy bên ngoài trong `prior_runs`, với các trường `id`, `artifact` và `required_key`. Job do supervisor cấp có receipt riêng. Nếu thiếu receipt hoặc lịch sử lượt đã cấp chưa đọc được, supervisor giữ checkpoint ở trạng thái chờ đối soát. Kiểm tra phiên, GPU và artifact theo [hướng dẫn vận hành hiện có](operations_handoff.md) trước khi thay cấu hình chạy.

`runner` là mảng đối số với `{pilot_dir}`. Runner chạy ở thư mục pilot, nhận `RCR_PILOT_DIR` và `RCR_PILOT_SPLIT`, chờ job thật hoàn tất, và ghi `results.json` gồm `split` và `metrics`. `runner_splits` mặc định chỉ cho phép TRAIN.

Runner RTX 4060 hiện có ở [`tools/research_runner.py`](../tools/research_runner.py), được cấu hình bằng đường dẫn tuyệt đối tới Python và script. Nó chụp source, chuyển các cache TRAIN local, xác minh SHA-256 từ xa, rồi chạy pilot độc lập trong `/dev/shm/rcr-cooperative`. Không dùng các cache server cũ có fingerprint khác. Không chuyển VAL hay TEST. Mọi lựa chọn kiến trúc và giao thức vẫn qua phản biện của hai agent.

Pilot nhận các đường dẫn môi trường sau:

| Biến | Nội dung |
| --- | --- |
| `RCR_TRAIN_PERSON_DIR` | Slim person packs `train-{0,21}.pt` của TRAIN 480 |
| `RCR_TRAIN_PACK_DIR` | Unified packs `train-{0,21}.pt` (TRAIN 480) và `trainpg3-{0,21}.pt` (toàn TRAIN, predicted grounding) |
| `RCR_TRAIN_ARCHIVE_DIR` | Archives `train-pg3-{0,21}.pt` giữ query/gallery/assignment metadata |
| `RCR_TRAIN_A4_DIR` | Sidecar E014 `a4-{0,21}.pt`; pilot vẫn phải xác minh alignment với pack |
| `RCR_TRAIN_PAIRS_JSON` | Cặp TRAIN đã xác minh từ `train-verified.json` |
| `RCR_REPO_ROOT`, `RCR_SRC` | Snapshot source, gồm helpers trong `scripts/experiments/` và `src/` |
| `RCR_PILOT_DIR` | Thư mục artifact riêng của pilot |

PYTHONPATH chứa repo snapshot, `src` và helpers SIGIR remote. HF_HOME trỏ cache SigLIP 2 sẵn có, ở chế độ offline. Ảnh cho phép đo thị giác mới cần bước chuẩn bị TRAIN riêng theo giao thức đã duyệt; runner không tự lấy ảnh hoặc model khác. Hàm `stage_train_inputs()` chỉ chuẩn bị và kiểm cache, không chạy thí nghiệm; receipt cục bộ ở `runs/rcr-cooperative/staged-train-inputs.json` khi được gọi bởi watcher staging.

Worker từ xa dùng khóa và receipt để tránh chạy trùng, tiếp tục khi kết nối SSH theo dõi bị ngắt, và runner local thu artifact khi xong. Sau sáu lỗi đọc receipt liên tiếp, runner báo lỗi để đối soát thay vì tự chạy lại. `runner-inputs.json`, `remote-receipt.json` và `remote.log` giữ provenance trong thư mục pilot. `/dev/shm` là vùng tạm; kết quả phải được thu về T9. E016 được dùng làm lượt khôi phục đầu tiên để kiểm chứng runner trước chu kỳ pilot mới.

Pilot mới dùng fingerprint của cache và snapshot source để đặt thư mục gửi lên và kiểm receipt. Nếu worker đã nhả khóa mà thiếu terminal receipt, supervisor giữ vòng ở bước đối soát. Các run cũ giữ nguyên thư mục và receipt để phục hồi theo artifact gốc.

Giao thức cần dữ liệu thị giác TRAIN có thể khai báo dòng riêng `TRAIN_VISUAL_INPUTS=geometry-plan`. Sau preflight, runner cung cấp `RCR_TRAIN_VISUAL_DIR` chứa `images.json` (khóa image ID, đường dẫn ảnh WebP 256 px lossless và box xyxy theo slot detection), `text.pt` (sample IDs và các vector theo thứ tự Subject 1, Subject 2, caption), `source.json` và `verified.json`. Bundle bao phủ tập con trong plan TRAIN đã lưu. Pilot phải đối chiếu theo ID với shortlist theo seed, đo coverage trên support chung trước khi fit và ghi fingerprint bundle cùng kết quả.

Trước mỗi pilot mới, runner commit riêng `protocol.md` và `pilot.py` đã được duyệt, giữ nguyên các thay đổi đang stage khác trong workspace. Commit này được ghi trong `runner-inputs.json` trước thực thi. Lượt phục hồi E016 tiếp tục giao thức đã khóa từ trước; log ghi rõ đổi backend CPU sang CUDA và không trộn hai lần chạy.
