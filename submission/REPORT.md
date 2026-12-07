# LAB 21 · Báo cáo (1 trang)

Nhóm: Võ Thị Kim Huyền (cá nhân) · Máy: Colab Tesla T4 GPU (Bước 2–4) + Kaggle Tesla T4 GPU (Bonus) + Windows CPU (Bước 0–1 & smoke test) · Adapter: live do nhóm train (`adapters/n21-lora`)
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

## 6 · Thí nghiệm mở rộng (Bonus · tất cả đều chạy `live`, lưu tại `results/bonus/`)

### 6.1 · Export với `--no-template-kwargs` (+2đ · 10 dev tasks, `k = 3`, `results/bonus/export-no-kwargs*.json`)

| File GGUF | Có `enable_thinking=False` (CP4) | `--no-template-kwargs` (`template_kwargs_sent=false`) | Format | `tok / solved` |
|---|---:|---:|---:|---:|
| trước export (HF · cùng 10 task) | `1.00` | `1.00` | `1.00` | — |
| `n21-f16.gguf` (1198.2 MB) | `0.97` (`pass^1=0.99`) | **`0.30`** (`pass^1=0.40`) | `0.94` | `4262` |
| `n21-Q4_K_M.gguf` (396.7 MB) | `0.93` (`pass^1=0.98`) | **`0.10`** (`pass^1=0.33`) | `0.89` | `5007` |

Giải thích: Khi bỏ `enable_thinking=False`, chat template mặc định trong GGUF của Qwen3 tự bật chế độ `<think>...</think>`, gây **lệch prefix train–inference** (lúc train luôn có khối `<think>\n\n</think>\n\n` rỗng). Model sinh chuỗi suy luận dài chạm trần `max_new_tokens=160` trước khi kịp đóng `</think>` và đưa ra câu trả lời cuối (lỗi `không có câu trả lời cuối` chiếm **16/30 lượt** ở cả `f16` và `Q4_K_M`), kéo `pass^3` tụt mạnh dù trọng số file GGUF không hề thay đổi.

### 6.2 · So sánh `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương (+3đ · 60 dev tasks, `k = 3`, `results/bonus/qv-*.json`)

| Cấu hình (`contract=tool`, `1.040` dòng) | Trainable params | Thời gian | `tool/zero pass^3` (`pass^1`) | `tok / solved` | `sql/few pass^3` (`format`) |
|---|---:|---:|---:|---:|---:|
| **`all-linear`** (`r=16, α=32`, bài chính) | `10.092.544` (1,67%) | 11,3 phút | **`0.98`** (`0.99`) | **3405** | **`0.30`** (`0.98`) |
| **`q_proj,v_proj`** (`r=70, α=140`, Bonus) | `10.035.200` (1,66%) | 9,3 phút | **`0.93`** (`0.97`) | 3482 | **`0.25`** (`0.91`) |

Giải thích: Ở cùng ngân sách tham số (khớp **99,4%** với tỉ lệ $\alpha/r = 2$) và loss cuối đều rất thấp (`0.0036` vs `0.0046`), chỉ gắn LoRA lên Attention (`q_proj,v_proj`) thua `all-linear` trên **cả contract được train (`0.93` vs `0.98`, tăng từ 2 lên 6/180 lượt hỏng) lẫn contract regression (`0.25` vs `0.30`, vẫn còn 16 lỗi sai format ```` ```sql ````)**. Kết quả xác nhận trực tiếp luận điểm *"LoRA Without Regret"*: phân bổ rank trên toàn bộ các lớp linear (cả Attention và MLP) hiệu quả hơn dồn rank cao vào riêng Attention.

### 6.3 · Train cả hai contract (`--contracts tool sql`) (+5đ · 60 dev tasks, `k = 3`, `results/bonus/both-*.json`)

Train `r=16, α=32, all-linear, lr=2e-4, 1 epoch` trên `1.407` dòng (`1.040 tool + 367 sql`, `3,76%` supervised tokens, `10.092.544` params, `14,1 phút`, 176 bước, loss `0.8039 → 0.0011`):

| Run | `pass^1` | `pass^3` | Format | `tok / solved` | So với baseline |
|---|---:|---:|---:|---:|---|
| `bonus-both-tool-zero` | `0.99` | **`0.98`** (`0.9833`) | `1.00` | `3434` | Giữ nguyên `0.98` của tool-only (0% nhiễu chéo) |
| `bonus-both-sql-zero` | `0.97` | **`0.97`** (`0.9667`) | `1.00` | **`298`** | Tăng vọt từ `0.17` (base) / `0.30` (tool-only), rẻ gấp 6× |
| `bonus-both-sql-few` | `0.81` | **`0.75`** (`0.7500`) | `1.00` | `626` | Thấp hơn `sql/zero` do lệch prompt (train bằng `zero`) |

**Lúc đó đo regression bằng gì?** Khi cả `tool` và `sql` đều đã đưa vào tập train, bộ LogiX **không còn contract held-out nào để đo regression**. Muốn kiểm tra catastrophic forgetting bắt buộc phải dùng **benchmark ngoài miền (out-of-domain)** chưa xuất hiện trong SFT — ví dụ: năng lực tổng quát (GSM8K, MMLU, IFEval, coding), một contract nghiệp vụ thứ 3 chưa train, hoặc bộ câu hỏi hội thoại tiếng Việt tự do để kiểm tra xem model có bị over-trigger `<tool_call>` / ```` ```sql ```` khi không cần thiết hay không.
