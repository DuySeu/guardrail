# Định tuyến guard bằng `next`, thêm guard `decision_model` trước LLM judge

## Mục đích

LLM judge (gemma-4-31b) đang tốn tiền và chậm. Thêm một bước chấm điểm bằng LLM nhỏ, rẻ, đặt trước nó. Bước này là guard type mới tên `decision_model`. Đồng thời pipeline được thiết kế lại để mỗi bước tự khai báo bước tiếp theo trong `config.yaml`, thay vì luôn chạy cứng từ trên xuống. Trường `name` bị bỏ, và mỗi bước được định danh bằng `type` của nó.

## Hành vi

Mỗi bước (guard) trả một trong hai kết quả:

- **fail** (`block`): dừng stage và trả `Decision` của guardrail. Đây là luật hiện có, không đổi.
- **pass** (`allow` hoặc `redact`): chạy bước có `type` ghi trong `next`.
  - `next: end` nghĩa là kết thúc stage và cho qua.
  - **Mọi bước bắt buộc phải có `next`** (người dùng yêu cầu), để đọc YAML là thấy toàn bộ luồng. Không có mặc định "đi xuống bước dưới".
  - Các bước luôn chạy tuần tự, không bao giờ song song.

Luồng của `decision_model`, theo quyết định của người dùng:

- Điểm dưới 0.8 là pass, chuyển sang `llm_judge`.
- Điểm từ 0.8 trở lên là fail, block ngay mà không gọi `llm_judge`.

```yaml
input:
  - type: max_length
    limit: 8000
    next: regex
  - type: regex
    presets: [email, phone_vn, credit_card]
    action: redact
    next: keyword
  - type: keyword
    file: core/prompt/denylist.txt
    action: block
    next: embedding
  - type: embedding
    mode: deny
    examples: core/prompt/jailbreaks.txt
    model: nvidia/nemotron-3.5-embed-1b:free
    threshold: 0.82
    next: decision_model
  - type: decision_model
    model: liquid/lfm-2.5-2.6b:free
    categories: [prompt_injection, harmful]
    threshold: 0.8
    next: llm_judge
  - type: llm_judge
    model: google/gemma-4-31b-it:free
    categories: [prompt_injection, harmful]
    threshold: 0.7
    timeout_s: 15
    on_error: block
    next: end

output:
  - type: regex
    presets: [api_key, email]
    action: redact
    next: end
```

## Mục tiêu, ngoài phạm vi, điều cần tránh

- **Mục tiêu:**
  - Luồng guard khai báo được bằng `next` cho mọi guard type.
  - `decision_model` và `llm_judge` là hai type riêng.
  - Giảm tải cho LLM judge bằng cách để `decision_model` chặn sớm các ca rõ ràng.
- **Ngoài phạm vi:**
  - Route theo action khác như `on_fail` hoặc rẽ theo điểm số (fail luôn là block).
  - Chạy song song.
  - Route sang stage khác.
  - Nhiều guard cùng type trong một stage.
- **Điều cần tránh:**
  - Đổi `Action`, các field của `Decision` và `GuardResult`, quy ước score.
  - Đổi mặc định fail closed của `on_error`.

## Ràng buộc

- `core/` chỉ dùng `pydantic`, `pyyaml`, `httpx` và relative import.
- Test không gọi mạng.

## Các cách đã cân nhắc

1. **Điều kiện `when` trên guard sau, kèm `enforce: false` cho guard trước.** Giữ nguyên thứ tự tuần tự. Không chọn vì người dùng muốn mỗi bước tự chỉ ra bước tiếp theo.
2. **`on_allow` / `on_block: stop|continue` trên từng guard.** Dừng khi allow sẽ bỏ qua mọi guard phía sau, kể cả guard không liên quan. Không chọn.
3. **Mỗi bước có `next` khi pass, còn fail luôn là block.** Người dùng chọn cách này. `on_fail` đã được đề xuất, nhưng người dùng chốt rằng fail ở `decision_model` là block luôn.

## Thiết kế

### Định danh bằng `type`, bỏ `name` (người dùng yêu cầu)

- **`CommonParams`:**
  - Bỏ `name` khỏi YAML. Config còn `name` sẽ báo lỗi, vì params đang đặt `extra="forbid"`.
  - Thêm `next: str`, bắt buộc và không có giá trị mặc định.
- **Trong code:** thuộc tính `guard.name` vẫn được giữ, nhưng luôn bằng `type`. Nhờ đó `GuardResult.guard`, `Decision.blocked_by`, `Guardrail.only(stage, name)` và các key eval `"<stage>/<name>"` không phải đổi cấu trúc. Chỉ giá trị đổi, ví dụ `input/llm_judge` thay cho `input/injection`.
- **Category:** fallback `category or name` của các guard `regex`, `keyword` và `embedding` giờ ra tên type (ví dụ `regex` thay cho `pii`). Muốn nhãn cụ thể hơn thì đặt `category` trong YAML.
- **Nhãn redact của `keyword`:** guard này dùng `name` làm nhãn thay thế, nên sẽ đổi từ `[DENYLIST]` thành `[KEYWORD]`. Dùng `replacement` nếu muốn nhãn khác.
- **Hệ quả:** mỗi type chỉ xuất hiện tối đa một lần trong một stage. Không thể có hai guard `regex` trong cùng `input`. Hai stage khác nhau thì vẫn dùng chung type được.

### Guard type `decision_model`

- Đăng ký bằng `@register_guard("decision_model")` trong `core/guards/llm_judge.py`.
- Là lớp con của `LlmJudgeGuard`, nên dùng chung params, prompt, cách parse JSON, `requires = {"chat"}` và quy ước score.
- Hành vi giống hệt `llm_judge`, chỉ khác type, để hai bước có định danh riêng.

### Bước duyệt config trước khi chạy pipeline (người dùng yêu cầu)

Một hàm duyệt luồng riêng trong `core/config.py`, được `load_config` gọi cho từng stage. Nó kiểm tra:

- Mỗi `type` chỉ xuất hiện một lần trong stage.
- Mọi bước đều có `next`.
- `next` phải là `end` hoặc `type` của một guard trong cùng stage.
- Luồng đi từ guard đầu tiên không được tạo vòng lặp.
- Mọi guard đều phải đi tới được từ guard đầu tiên.
- `end` không được là một type đã đăng ký: registry từ chối `register_guard("end")`.

Hàm chạy trong `load_guardrail`, trước khi build guard hoặc tạo HTTP client. Có lỗi thì raise `GuardrailConfigError` và không trả `Guardrail` nào, nên pipeline không bao giờ chạy với config sai. Thông báo lỗi nêu stage, type và loại lỗi. Nếu có nhiều lỗi thì báo hết trong một lần. `main.py check` và `main.py eval` đã có sẵn cách in lỗi config ra stderr và thoát với mã 2.

### Pipeline

- **Vòng lặp `Guardrail._run`:**
  1. Bắt đầu ở guard đầu tiên.
  2. Chạy guard, rồi truyền text (có thể đã redact) cho bước sau như hiện tại.
  3. Gặp `block` thì dừng. Nếu không, nhảy tới guard có type bằng `next`. Nếu `next` là `end` thì dừng.
  4. Gộp kết quả bằng `decide()` như cũ.
- **`Decision.results`** chỉ chứa các guard đã chạy.
- **`Guardrail.only(stage, type)`**, dùng cho eval `--isolate`, chạy đúng một guard và bỏ qua `next`.
- **Eval:**
  - Chế độ pipeline đo luồng thật. Metric `network_calls` cho thấy số lần gọi mạng.
  - Chế độ `--isolate` đo riêng từng guard, kể cả `decision_model`.
  - `compare` giữa run mới và run cũ sẽ lệch key guard vì đã đổi tên.

### Cập nhật đi kèm

- **`config.yaml`:** viết lại như ví dụ ở trên.
- **`main.py`:** sửa nếu có chỗ đọc `name`.
- **Test:** cập nhật các test và fixture đang dùng `name`.
- **Tài liệu:** cập nhật `CLAUDE.md` (Request flow, Guard contract) và `INTERGRATE.md`. Phần `INTERGRATE.md` gồm: ví dụ YAML, mô tả `next` bắt buộc, bỏ `name`, ghi chú mỗi type chỉ dùng một lần trong mỗi stage.
- **Config hiện có thiếu `next`** sẽ báo lỗi khi load và phải được viết lại, gồm cả các config tạm dùng trong test.

## Quyết định của Claude (người dùng chưa xác nhận riêng)

- **Tên type mới:** `decision_model`, theo cách người dùng gọi.
- **Báo mọi lỗi trong một lần:** gom hết lỗi duyệt luồng thay vì dừng ở lỗi đầu tiên.
- **`redact` tính là pass.**
- **`decision_model` lỗi hoặc timeout:** xử lý theo `on_error` của chính nó, mặc định là block. Muốn lỗi thì vẫn chuyển sang `llm_judge`, đặt `on_error: allow`.
- **Giữ thuộc tính `guard.name` trong code**, có giá trị bằng type, để không phải đổi cấu trúc eval và public API.

## Để lại cho người làm

- Cách tổ chức thuật toán kiểm tra vòng lặp và các bước không đi tới được.
- Thông báo lỗi cụ thể.
- Bộ test:
  - `next` nhảy cóc qua bước khác.
  - `end` dừng stage.
  - Block dừng stage.
  - Các lỗi config: thiếu `next`, type không tồn tại trong stage, type trùng, vòng lặp, bước không đi tới được, còn trường `name`.
  - `only()` bỏ qua `next`.
  - `decision_model` hoạt động giống `llm_judge`.
