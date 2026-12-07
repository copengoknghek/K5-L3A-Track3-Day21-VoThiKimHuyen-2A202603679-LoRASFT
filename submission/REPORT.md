# LAB 21 · Báo cáo (1 trang)

Nhóm: Võ Thị Kim Huyền (cá nhân) · Máy: Colab Tesla T4 GPU (Bước 2–4) + Windows CPU (Bước 0–1 & smoke test) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX (mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3A-Track3-Day21-VoThiKimHuyen-2A202603679-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/10vHBK7jJ-BRvyReRMamTwJjjn_aGvhka?usp=sharing · Công cụ AI đã dùng: Antigravity (hướng dẫn từng bước, xử lý lỗi OOM/môi trường và kiểm tra deliverable; mọi số liệu chạy live từ `results/`)

## 1 · Mask audit
Ở chế độ `decision`, chỉ đúng quyết định cuối của assistant (`<tool_call>…</tool_call><|im_end|>`, chiếm 37/1.194 token = 3,1% trên mẫu `A-0002` bước 3/4) được tính loss; toàn bộ system prompt, tool schema, yêu cầu người dùng, các lượt trước đó, khối `<think>` rỗng và mọi `<tool_response>` đều bị mask (`-100`). Kết quả tool (`<tool_response>`) tuyệt đối bị loại khỏi loss vì đó là phản hồi từ môi trường/database chứ không phải lời model sinh ra — train trên nó sẽ dạy model tự bịa observation (như ở chế độ `everything`, 100% token mang loss). Việc tách mỗi quyết định thành một dòng đảm bảo prompt lúc inference luôn là prefix chính xác của text lúc train (`True`), tránh lỗi lệch `<think>` ở các lượt giữa khi render cả trajectory (chỉ 1/4 lượt khớp prefix).

## 2 · Train
Config: LoRA `r=16`, `α=32`, `dropout=0.05`, `target_modules="all-linear"` (7 lớp linear Attention + MLP, 10.092.544 / 606.142.464 = 1,67% tham số trainable), `lr=2e-4` (cosine, `warmup=10`), `effective_batch=8`, `1 epoch`, `fp16` trên Tesla T4, `seed=21`, contract `tool` · rows: 1.040 (lọc 1.058 → 782 PASS → 727 sau khử trùng → 1.040 dòng quyết định; 34.400 / 1.118.648 = 3,08% token supervised; tách theo `task_id` với 0% rò rỉ dev) · thời gian: 11,3 phút (`678,4s`, 130 bước; chạy thử `--smoke` 32 dòng trước).
Training loss giảm nhanh từ `0.6453` (step 5) xuống `0.0080` (step 35) và `0.0046` (step 130), cho thấy LoRA khớp tốt mẫu trong tập train; nhưng không dùng loss để kết luận chất lượng vì loss thấp vẫn có thể vi phạm luật vận hành hoặc rớt độ ổn định nhiều lượt trên dev.

## 3 · Base vs adapted trên cùng dev task IDs (k = 3, 60 dev tasks / contract, tất cả run `live`)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (`base-tool-zero`: 0.07) | 0.27 (`0.2667`) | 13283 |
| adapted | zero | 0.98 (`0.9833`) | 3405 |
| regression: contract còn lại (`sql`, prompt `few`) | base → adapted | 0.17 (`0.1667`) → 0.30 (`0.3000`) | 1816 → 1354 |

Kết luận: LoRA SFT thắng áp đảo prompt mạnh nhất của base trên contract `tool`, nâng `pass^3` từ `0.27` lên `0.98` (+0,71, `pass^1` từ `0.30` → `0.99`) trong khi dùng prompt `zero` ngắn gần bằng một nửa (`1055` vs `1920` prompt tok/call) và giảm `tokens / solved` gần 4 lần (`13283` → `3405`). Base tuy đạt `format = 1.00` nhưng thường bỏ bước `get_shipment` hoặc không hoàn tất đổi xe/huỷ lô; adapted chỉ hỏng 2/180 lượt. Trên contract `sql` không được train, adapter không gây regression mà còn tăng `pass^3` từ `0.17` lên `0.30` (+0,13) nhờ giảm mạnh lỗi sai format khối ```` ```sql ```` (từ 58 xuống 4 lượt, `format: 0.68 → 0.98`), đổi lại chỉ tốn ~11 phút train và ~40 MB trọng số adapter.

## 4 · Export (30 dev tasks, k = 3, `same_task_ids = true`)

| file | MB | pass^k |
|---|---|---|
| trước export (HF · cùng 30 task) | — | 1.00 |
| `n21-f16.gguf` | 1198.2 | 0.97 (`0.9667`, `pass^1 = 0.99`) |
| `n21-Q8_0.gguf` | 639.4 | 0.97 (`0.9667`, `pass^1 = 0.99`) |
| `n21-Q4_K_M.gguf` | 396.7 | 0.93 (`0.9333`, `pass^1 = 0.98`) |

Chat template nằm trọn trong file GGUF (`template_in_gguf = true`, 4.168 ký tự) và `format = 1.00` trên cả 3 file. Chuyển sang GGUF `f16` chỉ lệch nhẹ `-0.03` (1/90 lượt không hoàn tất đổi xe) do merge `fp16` và khác biệt runtime `llama-server` vs HF; `Q8_0` giảm gần 47% dung lượng mà giữ nguyên `pass^3 = 0.97`; còn `Q4_K_M` gọn hơn 3 lần nhưng tụt thêm 1 task (`0.93`, xuất hiện 1 lỗi chọn sai loại xe `truck` thay vì `van`).

## 5 · Điều chúng tôi chưa chắc
Phép đo mới chạy với một cấu hình cố định, một seed train (`seed = 21`), `k = 3` lượt tại `temperature = 0.7`, trên 60 dev task (Bước 3) và lát cắt 30 task (Bước 4) của dữ liệu tổng hợp LogiX-VN — chưa kiểm định độ ổn định qua nhiều seed hay phân phối dữ liệu thật ngoài miền. Ngoài ra, Bước 3 cần hạ `--batch 4` trên Colab T4 để tránh OOM ở prompt `few` dài, và regression check mới đo trên `sql` cùng miền LogiX-VN nên chưa khẳng định adapter không làm giảm năng lực ở các tác vụ tổng quát khác (như hội thoại tự do hay suy luận toán/code).
