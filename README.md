# Vietnamese-QA-System

Hệ thống hỏi đáp trên tài liệu tiếng Việt bằng **BM25 Retrieval + XLM-RoBERTa Extractive QA**.

## Công nghệ
- Model: checkpoint fine-tuned XLM-RoBERTa (UIT-ViQuAD 2.0)
- Backend: FastAPI
- Frontend: HTML, CSS, JavaScript thuần
- Đọc file: pypdf (PDF), python-docx (DOCX), UTF-8 (TXT)
- Tìm đoạn liên quan: BM25 (cài đặt bằng Python standard library)

## Cấu trúc
```text
Vietnamese-QA-System/
├── xlmr_viquad_best_model/       # checkpoint đã train của bạn
├── uploads/                      # tự tạo khi chạy, lưu file đã upload
├── backend/
│   ├── app/
│   │   ├── core/config.py
│   │   ├── schemas/qa_schema.py
│   │   ├── services/qa_service.py
│   │   ├── services/document_service.py
│   │   ├── api/qa.py
│   │   └── static/{index.html,css/style.css,js/app.js}
│   └── requirements.txt
├── .venv/
└── README.md
```

## Cài đặt
Chạy từ thư mục gốc `Vietnamese-QA-System`:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

Đặt thư mục `xlmr_viquad_best_model` ngang hàng với `backend`, bên trong cần có file model/tokenizer được xuất từ notebook, ví dụ `config.json`, `model.safetensors` (hoặc `pytorch_model.bin`) và các file tokenizer.

## Chạy
```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Giao diện: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

## Luồng hoạt động
1. Người dùng upload PDF/DOCX/TXT.
2. Backend trích xuất text. PDF lấy text theo từng trang; DOCX lấy đoạn văn và bảng; TXT đọc UTF-8.
3. Văn bản được chia thành các chunk có overlap, lưu trong thư mục `uploads/` và metadata `uploads/documents.json`.
4. BM25 xếp hạng các chunk theo mức độ liên quan với câu hỏi.
5. Backend gửi lần lượt các chunk đứng đầu vào checkpoint XLM-RoBERTa.
6. Trả câu trả lời, tên tài liệu, trang/đoạn nguồn và highlight span.

## API
### Upload tài liệu
`POST /api/documents/upload` — `multipart/form-data`, field `file`.

### Danh sách tài liệu
`GET /api/documents`

### Xóa tài liệu
`DELETE /api/documents/{document_id}`

### Hỏi trên tài liệu
`POST /api/qa/ask`
```json
{
  "question": "Tài liệu đề cập những mục tiêu nào?",
  "document_ids": null
}
```
`document_ids: null` nghĩa là tìm trên tất cả tài liệu; truyền danh sách ID nếu muốn giới hạn phạm vi.

### API cũ khi tự nhập Context
`POST /api/qa/predict` vẫn được giữ để kiểm thử trực tiếp mô hình.

## Giới hạn MVP cần biết
- PDF scan chỉ chứa ảnh không thể trích xuất text bằng pypdf; cần bổ sung OCR (ví dụ Tesseract) ở giai đoạn sau.
- BM25 là truy xuất từ khóa, chưa phải semantic/vector search. Nếu câu hỏi dùng từ đồng nghĩa hoặc diễn đạt quá khác tài liệu, kết quả truy xuất có thể bỏ sót đoạn đúng.
- DOCX không có phân trang tin cậy trong cấu trúc file nên giao diện hiển thị số đoạn thay vì số trang.
- Giới hạn upload hiện tại: 20 MB/file. Tài liệu lưu trong `uploads/`; xóa thư mục này sẽ xóa dữ liệu upload.
- Threshold mặc định là 0.0; nếu checkpoint có `best_info.json` với trường `threshold`, hệ thống đọc giá trị đó. Không nên tự thay threshold nếu chưa đánh giá lại trên validation set.
- Logit margin của QA không phải xác suất confidence đã hiệu chuẩn.

## Ghi chú
Hệ thống không train lại model. XLM-RoBERTa vẫn là model Extractive QA đã fine-tune; BM25 chỉ là tầng tìm đoạn context phù hợp để đưa vào model.
# Vietnamese_QA
