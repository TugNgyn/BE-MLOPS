# LearnGuard Backend

Git repository riêng cho M6 API, M7 persistence, M8 advisor brief và phần audit/observability được gọi từ API. FastAPI phục vụ predictions, Advisor Brief, chat, review/feedback, audit và evaluation; login/JWT/RBAC được bật mặc định. Xem [hướng dẫn cấu hình và kiểm chứng](docs/IMPROVEMENTS.md).

## Boundaries

- Backend phục vụ advisor dashboard; không có endpoint dành cho sinh viên hay hành động tự động tới sinh viên.
- M4/M5 batch ML và M1–M3 data engineering thuộc repository `ml-data`.
- Backend đọc prediction đã được batch ghi vào persistence; riêng luồng dự đoán lại có xác nhận được phép cập nhật một dòng kèm lịch sử theo [hợp đồng bổ sung](docs/PREDICTION_REFRESH.md). Khi tách deployment, trao đổi qua API hoặc schema/event contract đã version hóa; không import mã Python nội bộ từ repo ML/data.
- M8 chạy trong tiến trình backend theo system design; LLM chỉ nhận context tối thiểu và brief luôn qua advisor review.

## Module map

- `src/learnguard_backend/api/`: app factory, controllers, auth và request/response DTO.
- `src/learnguard_backend/main.py`: ASGI entrypoint cho uvicorn.
- `src/learnguard_backend/db/`: records, repository interfaces và session contract.
- `src/learnguard_backend/services/briefs.py`: brief generation/validation/fallback contract.
- `src/learnguard_backend/services/llm.py`: client LLM dùng LiteLLM, hỗ trợ chat completion đồng bộ/bất đồng bộ và chuẩn hóa usage/cost/latency.
- `src/learnguard_backend/observability.py`: audit, request metrics và run summary contracts.
- `src/learnguard_backend/settings.py`: backend-only runtime configuration.

Auth cần JWT_SECRET ngẫu nhiên ít nhất 32 ký tự và tài khoản tạo bằng CLI. Prediction/brief/chat endpoints có kiểm soát truy cập; audit và evaluation dành cho admin. Chưa có Dockerfile cho toàn bộ stack.

Hợp đồng schema database giữa data pipeline và backend (ingest `prediction-batch.v1`, schema bảng, enums, chính sách PII) định nghĩa tại [`docs/DB_CONTRACT.md`](docs/DB_CONTRACT.md).

## Chạy backend

Cài package ở chế độ editable (một lần):

```bash
pip install -e .
```

Khởi chạy server:

```bash
uvicorn learnguard_backend.main:app --reload
```

Health check tại `http://127.0.0.1:8000/health`, tài liệu OpenAPI tự sinh tại `/docs`. Chạy bộ test:

```bash
python -m unittest discover -s tests -v
```

## Authentication

Set `DATABASE_URL` and a randomly generated `JWT_SECRET` of at least 32
characters before starting the API. `JWT_EXPIRE_MINUTES` defaults to 480.

- `POST /auth/login` takes `{"email": "...", "password": "..."}` and returns
  `access_token`, `token_type` (`bearer`), `expires_in` (seconds), `role`, and
  `display_name`. Invalid credentials return 401 with `INVALID_CREDENTIALS`.
  The next attempt after `LOGIN_MAX_ATTEMPTS` failures (default 5) for the
  same email and IP within `LOGIN_WINDOW_SECONDS` (default 900) returns 429
  with `TOO_MANY_ATTEMPTS` and a `Retry-After` header. Independently, after
  `LOGIN_MAX_FAILURES_PER_EMAIL` failures (default 20) for one email from any
  IP within the window, that email is locked for one window; each further
  lockout doubles the duration (capped at 24 hours). Rate-limited requests
  skip password verification and write at most one `login_failed` audit row
  with reason `TOO_MANY_ATTEMPTS` per email per window.
  Attempt counters live in process memory: they reset on restart and are
  not shared between processes, so run a single uvicorn worker (the assumed
  deployment) or the effective limits multiply by the worker count.
- `GET /auth/me` returns `user_id`, `email`, `role`, and `display_name`.
  Send `Authorization: Bearer <access_token>` on protected routes. A 401
  has code `AUTH_REQUIRED`, `TOKEN_EXPIRED`, or `TOKEN_INVALID`.
- Advisors may use only `/auth*`, `/predictions*`, and `/briefs*` (including
  chat); every other route group, including `/evaluations*` (run and status
  too), `/audit-logs`, and any group added later, requires `admin` and
  returns 403 with `FORBIDDEN` for an advisor. Error bodies use
  `{"detail": {"code": "...", "message": "..."}}`.
- Public endpoints are `GET /health`, `GET /docs`, `GET /redoc`,
  `GET /openapi.json`, and `POST /auth/login`. `DOCS_ENABLED` (default
  `true` for development) controls the three documentation routes; set
  `DOCS_ENABLED=false` in production so they return 404.
- `APP_ENV` defaults to `development`. With `APP_ENV=production` the API
  refuses to start when `AUTH_REQUIRED=false`.

### Seed test accounts

With the database schema applied and `DATABASE_URL` set, provide
`SEED_ADVISOR_EMAIL`, `SEED_ADVISOR_PASSWORD`, `SEED_ADMIN_EMAIL`, and
`SEED_ADMIN_PASSWORD` through the environment. Passwords must contain at
least 12 characters and fit within bcrypt's 72-byte limit. Set
`SEED_ADVISOR_NAME` and `SEED_ADMIN_NAME` to customize the display names.

```bash
python -m learnguard_backend.seed_users
```

The command reports `created <email>` or `exists <email>`. Set
`SEED_FORCE=true` to reset an existing account's password, role, display
name, and active flag (reactivating it) and report `updated <email>`.
Without `SEED_FORCE`, existing accounts are left untouched.

## AI failure handling and metrics

Fallbacks, the status gate, prompt-injection refusal, the demo-only fault
switch and `GET /metrics` are described in
[`docs/ai-failure-handling.md`](docs/ai-failure-handling.md).

## LLM configuration

Tạo file cấu hình một lần bằng PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Trong `.env`, thay `LLM_API_KEY` bằng FPT serverless API key của bạn rồi lưu file. Settings tự đọc `.env` ở thư mục gốc backend; biến môi trường đã được đặt trong process sẽ được ưu tiên hơn giá trị trong file. `.env` được Git bỏ qua; không commit hoặc chia sẻ file này.

Mẫu `.env.example` dùng FPT với model `GLM-5.3-Flash`:

```dotenv
LLM_MODEL=openai/GLM-5.3-Flash
LLM_API_BASE=https://token-api.fpt.ai/v1
LLM_API_KEY=replace_with_your_fpt_api_key
```

Tiền tố `openai/` cho LiteLLM biết cần dùng client tương thích OpenAI; request tới FPT gửi model ID `GLM-5.3-Flash`. Endpoint theo [tài liệu FPT](https://docs.fptcloud.com/docs/fpt-ai-factory/services/serverless-inference/tutorials/call-the-api/). Khởi động lại backend sau khi đổi cấu hình. Các thiết lập khác gồm `LLM_TIMEOUT_SECONDS` mặc định `30`, `LLM_MAX_RETRIES` mặc định `2`, và có thể cấu hình qua `.env`.

LLM-as-judge của pipeline đánh giá dùng bộ biến `JUDGE_PROVIDER`, `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` riêng; đổi provider của brief/chat không tự thay cấu hình judge.

### Ollama fallback tự host

Fallback Ollama được bật khi `LLM_FALLBACK_MODEL` được cấu hình. Khởi chạy service bằng Docker Compose và tải model một lần:

```powershell
docker compose -f compose.ollama.yml up -d
docker compose -f compose.ollama.yml exec ollama ollama pull qwen2.5:3b
```

`.env.example` cấu hình model fallback là `ollama/qwen2.5:3b` tại `http://localhost:11434`. Backend thử lại bằng Ollama khi provider chính gặp lỗi; fallback có timeout riêng `LLM_FALLBACK_TIMEOUT_SECONDS` (mặc định `120` giây) để chờ model local nạp/chạy inference. Nếu cả hai lỗi, `LLMFailoverError` được ném ra thay vì trả kết quả giả. Đặt `LLM_FALLBACK_MODEL` rỗng hoặc bỏ biến này để tắt fallback. Model được giữ trong volume `ollama_models`; dịch vụ chỉ bind vào loopback máy chủ. Tùy chỉnh `OLLAMA_PORT` nếu cổng mặc định `11434` đã được sử dụng và cập nhật `LLM_FALLBACK_API_BASE` tương ứng.

Client mặc định giới hạn `8.000` token đầu vào (`LLM_MAX_INPUT_TOKENS`) và `1.000` token đầu ra (`LLM_MAX_OUTPUT_TOKENS`). Mẫu cấu hình FPT đặt ngân sách đầu vào `16.000` token cho tổng hướng dẫn hệ thống, dữ liệu sinh viên, lịch sử chat và câu hỏi hiện tại; chat tự thu gọn ngữ cảnh và bỏ lượt cũ khi cần. Giới hạn này tách biệt với mức tối đa `4.000` ký tự của một câu hỏi. Mẫu dùng giới hạn đầu ra `8.192`, `LLM_REASONING_EFFORT=low` và `LLM_REASONING_TOKEN_RESERVE=4096`: ngân sách chat bằng ngân sách câu trả lời theo intent cộng phần dự phòng reasoning, tối đa bằng giới hạn tổng đã cấu hình. Điều này tránh GLM dùng hết mức 200–800 token trước khi có câu trả lời JSON. Model không cần reasoning có thể bỏ hai biến này để giữ ngân sách nhỏ như trước.

Đầu vào được đếm bằng LiteLLM theo model trước khi gửi; request vượt giới hạn bị từ chối. Giới hạn đầu ra được truyền tới provider. Brief, chat và chốt brief dùng JSON mode; đầu ra bị cắt (`finish_reason=length`) vẫn bị loại, kể cả khi phần còn lại parse được. [Tài liệu GLM](https://docs.z.ai/api-reference/llm/chat-completion) mô tả reasoning effort và JSON mode.

Các bước điều phối trong backend dùng service dùng chung bằng cách import `get_llm_service()` từ `learnguard_backend.services.llm`. Factory khởi tạo cấu hình từ environment ở lần gọi đầu tiên và tái sử dụng một instance trong suốt vòng đời process:

```python
from learnguard_backend.services.llm import get_llm_service

llm = get_llm_service()
result = llm.complete(
    [{"role": "user", "content": "Summarize this orchestration step."}],
    temperature=0.2,
)
# Trong luồng async: result = await llm.acomplete(messages, temperature=0.2)
```

Gọi `complete(messages, ...)` hoặc `await acomplete(messages, ...)`; các tùy chọn riêng của model/provider có thể truyền tiếp dưới dạng keyword arguments. Kết quả bao gồm nội dung, model thực tế, usage, latency và cost nếu provider cung cấp. Khi fallback được cấu hình, lỗi provider chính sẽ kích hoạt thử model fallback; nếu cả hai thất bại, client ném `LLMFailoverError` và giữ nguyên lỗi của từng provider để chẩn đoán. Nếu không cấu hình fallback, lỗi provider chính được truyền lại như trước. Các thay đổi environment được áp dụng sau khi khởi động lại backend. `tenacity` được khai báo trực tiếp vì LiteLLM cần dependency này để thực hiện retry trong một số luồng lỗi.

## Dự đoán lại theo yêu cầu cố vấn

Đã có luồng tính lại → xem trước → xác nhận → lưu lịch sử trong hồ sơ sinh viên.
ML chạy bằng subprocess trong repo `ml-data`, dùng mô hình/bộ xử lý đã được
quản trị cấu hình và dữ liệu cuối ngày 27. Không huấn luyện hay gọi LLM.
Chỉ người tạo bản xem trước được xác nhận; bản xem trước có hạn 15 phút, kiểm
tra đồng thời và lưu dự đoán/nhật ký/trạng thái tóm tắt trong cùng giao dịch.

Cần `alembic upgrade head` (revision `5c6d7e8f9012`) và các biến `ML_RESCORE_*`.
Xem [cấu hình, API và cách kiểm thử](docs/PREDICTION_REFRESH.md). Chưa cấu hình
thì API trả 503; không tự chọn mô hình benchmark hoặc chuyển sang mock.

### Điều khiển demo bằng nút bấm

Trang frontend `/demo-control` bật/tắt lỗi local không cần sửa env hoặc restart mỗi cảnh. Xem [DEMO_CONTROL.md](docs/DEMO_CONTROL.md): admin + loopback, cờ opt-in `DEMO_CONTROL_ENABLED`, tự khôi phục, một worker và HTTP 503 có kiểm soát. Mặc định tắt; không dùng production.

## Trung bình lớp để so sánh hồ sơ

`GET /predictions/{code_module}/{code_presentation}/class-statistics?cutoff_day=27`
trả trung bình các chỉ số học tập và lượt tương tác theo ngày của toàn bộ sinh viên
đang đăng ký học tại mốc quan sát. Endpoint dùng cùng xác thực cố vấn như `/predictions`,
đọc `studentRegistration.csv`, `studentVle.csv`, `assessments.csv`, `studentAssessment.csv`
từ `OULAD_DATA_DIR` và ghi audit `class_statistics`. Không cần bảng hay migration mới.
Mỗi chỉ số có `mean`, `sample_size`, `missing_count`; giá trị thiếu không bị coi là 0.
Xem hợp đồng chi tiết ở `../frontend/docs/API_CONTRACT.md` mục 1.15.

## Thống kê vận hành cho quản trị viên

`GET /admin/statistics` trả số lượt gọi LLM, tỷ lệ thành công, độ trễ trung bình của
lượt thành công, số brief theo trạng thái và tỷ lệ chấp nhận trên số đã duyệt.
Số liệu lấy từ DB theo toàn bộ lịch sử; tỷ lệ không có mẫu số là `null`.
Endpoint chỉ dành cho admin, không cần bảng hoặc migration mới. Xem hợp đồng ở
`../frontend/docs/API_CONTRACT.md` mục 1.16.

## Sổ hỗ trợ và lịch sử hồ sơ

Sau `alembic upgrade head`, cố vấn dùng `GET`/`POST /predictions/{m}/{p}/{s}/support`
để lưu trạng thái công việc, hành động đã chọn và ghi chú. `GET /predictions/{m}/{p}/{s}/history`
gom các mốc dữ liệu, bản tóm tắt, quyết định và hỗ trợ thành dòng thời gian.
Migration `6d7e8f901234` chỉ thêm hai bảng backend-owned. Ghi chú không được gửi tới LLM;
mỗi lần ghi có phiên bản kiểm tra xung đột và UUID chống lưu trùng khi retry.
Xem `../frontend/docs/API_CONTRACT.md` mục 1.17.
