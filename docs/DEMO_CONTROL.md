# Trang điều khiển demo local

Mở frontend `/demo-control` ở màn hình phụ, đăng nhập tài khoản **admin**. Màn hình chính có thể dùng tài khoản cố vấn ở cửa sổ riêng; cả hai phải gọi **cùng một backend**. Trang chỉ có ở Vite development trên localhost, không có trong bản build production.

## Chạy

Backend: `.env` đặt `DEMO_CONTROL_ENABLED=true`, giữ `AUTH_REQUIRED=true` và `APP_ENV=development`. Chạy **một** tiến trình uvicorn, không nhiều worker. CORS phải chứa đúng origin frontend.

Ví dụ từ thư mục backend:

```bash
DEMO_CONTROL_ENABLED=true CORS_ORIGINS=http://127.0.0.1:5182,http://localhost:5182 .venv/bin/uvicorn learnguard_backend.main:app --host 127.0.0.1 --port 8000
```

Frontend, từ thư mục frontend:

```bash
VITE_USE_MOCK=false VITE_USE_MOCK_AUTH=false VITE_BACKEND_API_URL=http://127.0.0.1:8000 npm run dev -- --host 127.0.0.1 --port 5182 --strictPort
```

Sau đăng nhập admin, mở `http://127.0.0.1:5182/demo-control`. Phiên đăng nhập lưu theo tab, nên cửa sổ điều khiển đăng nhập riêng. Giữ nguyên tài khoản người dùng; không có tài khoản/mật khẩu mặc định mới.

## Các nút

- LLM: bình thường / timeout / phản hồi hỏng / dẫn chứng không hợp lệ. Chọn rồi tạo lại brief, gửi chat mới hoặc chốt hội thoại. Khi lỗi bật, không gọi provider thật. Tắt lỗi quay về provider/cấu hình gốc; nếu chưa có provider thì vẫn trả dự phòng, không giả lập thành công.
- API: bật lỗi trả HTTP **503 thật** cho predictions, briefs, evaluations, audit và health. Frontend thật hiển thị lỗi khi có yêu cầu mới. Auth và trang điều khiển vẫn truy cập được để khôi phục.
- Khôi phục tất cả: tắt cả hai lỗi. Hữu dụng khi bật đồng thời LLM và API.
- Chọn thời hạn 1/3/5/10 phút. Hết hạn tự xóa lỗi ở yêu cầu tiếp theo; GET/poll không gia hạn. Khởi động lại backend cũng xóa trạng thái.

## Kịch bản quay

1. Màn hình chính tải danh sách bình thường.
2. Màn hình phụ bấm Bật lỗi API 503.
3. Màn hình chính bấm Tải lại hoặc đổi bộ lọc → thấy lỗi.
4. Màn hình phụ bấm Khôi phục API.
5. Màn hình chính thử lại → dữ liệu tải được.
6. Với LLM, chọn hồ sơ `scored` rồi bật timeout và tạo lại tóm tắt; không dùng `manual_review`/`insufficient_data` vì các hồ sơ này chặn trước LLM.

Lời dẫn chính xác: **nhóm chèn lỗi phản hồi HTTP 503 có kiểm soát vào backend đang chạy rồi gỡ lỗi để phục hồi**. Đây không phải dừng/crash tiến trình, lỗi mạng hay mất DB. Không nói hệ điều hành tự khởi động lại dịch vụ trong cảnh này.

## Giới hạn và bảo vệ

- Mặc định tắt; bật trong production khiến app từ chối khởi động.
- Endpoint kiểm tra vai admin, IP loopback, không nhận forwarded/proxy headers. Không công khai qua Nginx/ngrok/tunnel, không truy cập qua địa chỉ LAN.
- Mỗi tiến trình có trạng thái riêng; không dùng nhiều worker và không reload mã trong lúc quay.
- Cả hai tab poll/chạy request vào cùng backend; dữ liệu cũ đã hiển thị không tự biến mất khi bật lỗi.
- Yêu cầu đang chạy không bị hủy. Bật lỗi chỉ áp dụng yêu cầu mới.
- Không sửa DB/model, không đổi điểm, không xóa lịch sử. Các thao tác brief/chat do người dùng thực hiện vẫn được lưu/audit theo cơ chế hiện có.
- Trạng thái nút được lấy từ server, poll mỗi 2 giây. Nếu mất kết nối, UI báo chưa rõ trạng thái, không giả định đã khôi phục. Khôi phục cần tiến trình backend còn hoạt động.
- Nhật ký thao tác ở trang điều khiển chỉ trong tab; server ghi log thay đổi. Không thay thế audit bền vững cho production.
