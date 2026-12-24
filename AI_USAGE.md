# Sử dụng công cụ AI trong nghiên cứu

Tài liệu này tách hai việc khác nhau: (1) công cụ AI hỗ trợ nhóm làm nghiên cứu, và (2) LLM là **đối tượng nghiên cứu** (các mô hình chạy trong HyTri). Nội dung tương ứng trong tiểu luận: Phụ lục D.

## 1. Công cụ AI hỗ trợ nhóm

| Công cụ | Dùng vào việc gì | Không dùng vào việc gì |
|---|---|---|
| Claude (Anthropic), trợ lý hội thoại có chạy mã | Viết và sửa script phân tích (`reproduction/scripts/`), script kiểm định thống kê; soạn và biên tập văn bản tiểu luận, bài báo, bảng giải trình, các tệp hướng dẫn; đọc đối chiếu nhận xét của giảng viên; kiểm tra chéo số liệu giữa các tài liệu; biên dịch LaTeX và dựng tệp Word. | Không sinh số liệu thực nghiệm bằng tay hoặc bằng ước đoán: mọi con số trong phần kết quả đều do script chạy trên dữ liệu đã lưu. Không gán nhãn dữ liệu. Không chạy các LLM được nghiên cứu (việc đó do nhóm chạy trên Kaggle). |

Nhóm quyết định câu hỏi nghiên cứu, giả thuyết, cấu hình thực nghiệm, việc chạy LLM trên Kaggle, và mọi kết luận được đưa vào bài.

### Cách nhóm kiểm tra kết quả do AI hỗ trợ

1. **Mọi con số đều sinh ra từ script trong kho.** Script đọc dữ liệu công khai (MFCI-Bench, commit `9dced35`) và cache LLM đã lưu (Release `repro-v1`, có SHA-256), không có số nhập tay.
2. **Đối chiếu với lượt chạy độc lập.** `verify_repro.py` chạy lại 4 cấu hình bằng mã HyTri trong kho và so từng build với kết quả do notebook Kaggle tự tính: khớp 450/450 build, sai khác lớn nhất bằng 0, ở cả 4 mô hình.
3. **Đối chiếu khẳng định với số liệu.** `evidence_check.py` tính lại 19 khẳng định chính và so với con số in trong bài (xem [Evidence/README.md](Evidence/README.md)).
4. **Cài đặt trên máy sạch.** Clone mới, môi trường mới, chạy theo [INSTALL.md](INSTALL.md): khớp toàn bộ.
5. **Kiểm tra lỗi do AI gây ra.** Các lỗi đã phát hiện và sửa trong quá trình làm, ví dụ: một script dùng closure Python sai làm điểm validation bằng điểm test (phát hiện vì kết quả trùng bất thường, đã sửa); câu chữ khẳng định mạnh hơn số liệu (giảng viên chỉ ra ở các lần đánh giá, đã sửa và ghi trong [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md)); dùng Wilcoxon cho kết luận không thua kém (nhóm tự phát hiện ở lần nộp 3, đã thay bằng kiểm định đúng).
6. **Giảng viên đánh giá độc lập** qua ba lần đánh giá, có tự tính lại số liệu từ dữ liệu thô.
7. **Thành viên tự chạy lại và đếm tay.** Trước khi nộp bản cuối, mỗi thành viên tự chạy lại một kết quả thuộc phần mình trình bày trên máy của mình (danh sách ở [CONTRIBUTIONS.md](CONTRIBUTIONS.md), mục 4.2). Đinh Thanh Tùng đếm tay số build được giúp và bị hại ở Defects4J (lợi ích ARI lớn hơn 0,01 và nhỏ hơn −0,01) từ tệp `per_build_<tag>.csv`, khớp với script: qwen 11/13, gpt-oss 11/16, deepseek 17/3, qwen3-coder 18/4.

| Thành viên | Đã kiểm phần nào |
|---|---|
| Chu Thanh Lâm | `evidence_check.py`: 19/19 khẳng định khớp |
| Trương Quốc Việt | `verify_repro.py qwen`: khớp Kaggle 450/450 build |
| Nguyễn Đức Tân | `run_baselines450.py`: BuildSheriff 0,6174 |
| Đặng Nhật Minh | `final_review_analysis.py`: cổng trên 78 build, kết quả theo nguồn |
| Nguyễn Hữu Đạt | `selective_v2_same_branch.py`, `demo_one_build.py` |
| Vũ Dương Minh | `val_independence.py`: tính độc lập của hai tập validation |
| Tạ Công Minh | `selective_analysis.py`: kiểm định không thua kém |
| Đinh Thanh Tùng | Demo `synthetic_bears_8110`; đếm tay bảng giúp/hại Defects4J |

## 2. LLM là đối tượng nghiên cứu

### Mô hình và cấu hình

| Mô hình | Bản dùng | Cách chạy | Lượng tử hóa |
|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct | `Qwen/Qwen2.5-Coder-7B-Instruct` (Hugging Face) | Transformers, fp16, batch 16 | không |
| gpt-oss-20b | `ggml-org/gpt-oss-20b-GGUF`, tệp `gpt-oss-20b-MXFP4.gguf` | llama.cpp b12831, `reasoning_effort=low`, chỉ đọc kênh final | MXFP4 |
| DeepSeek-Coder-V2-Lite-Instruct | `bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF` @ `8f248fa`, Q5_K_M, SHA-256 `3de21719…` | llama.cpp b12831 | Q5_K_M |
| Qwen3-Coder-30B-A3B-Instruct | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` @ `b17cb02`, Q4_K_M, SHA-256 `fadc3e5f…`; chat template chính thức của Qwen @ `b2cff646` | llama.cpp b12831 | Q4_K_M |
| Embedding | `BAAI/bge-large-en-v1.5` | sentence-transformers, chuẩn hóa vector | không |

Chung cho mọi mô hình: giải mã greedy (nhiệt độ 0, `top_k=1`, seed 0); tối đa 96 token (chuẩn hóa) và 110 token (hypothesis); mỗi lời gọi xử lý một failure; diff cắt còn tối đa 2 tệp × 16 dòng. Mã đầy đủ: `notebooks/kaggle_full465/` và `notebooks/kaggle_valdisjoint/`.

### Prompt

Chuẩn hóa failure (system): `You normalize CI test failures into concise JSON. Return ONLY valid JSON.`
User: tên test, loại và thông điệp ngoại lệ (≤ 300 ký tự), stack trace (≤ 600 ký tự), rồi yêu cầu trả về `{"category": ..., "normalized_signature": "<Exception>@<Class.method> -> <concise cause>"}`.

Sinh hypothesis (system): `You diagnose CI test failures given changed files and diff. Return ONLY valid JSON.`
User: danh sách tệp thay đổi (≤ 15), đoạn diff liên quan, tên test, ngoại lệ (≤ 250 ký tự), stack (≤ 500 ký tự), rồi yêu cầu trả về `{"suspected_change": ..., "mechanism": ..., "confidence": 0.0-1.0}`.

Nguyên văn nằm trong hàm `make_norm_prompt` và `make_hyp_prompt` của các script Kaggle.

### Số lượt gọi, token và chi phí

| Lượt chạy | Mô hình | Số lời gọi | Token vào / ra | Thời gian LLM (giờ GPU) |
|---|---|---:|---:|---:|
| 465 build | Qwen2.5-Coder-7B | 10.880 | không ghi (Transformers) | 4,9 |
| 465 build | gpt-oss-20b | 10.880 | 7.729.587 / 1.703.736 | 5,0 |
| 465 build | DeepSeek-Coder-V2-Lite | 10.880 | 9.051.533 / 761.830 | 3,6 |
| 465 build | Qwen3-Coder-30B-A3B | 10.880 | 7.342.669 / 891.784 | 2,7 |
| 78 build validation | mỗi mô hình | 1.154 | gpt-oss 600.905 / 156.222; DeepSeek 677.017 / 73.744; Qwen3-Coder 577.382 / 82.258 | 0,3–0,5 |

Chi phí API: **0**. Mọi mô hình chạy trên GPU T4 miễn phí của Kaggle; không dùng API trả phí. Các lượt chạy Kaggle do Chu Thanh Lâm và Nguyễn Đức Tân thực hiện, trên tài khoản Kaggle cá nhân của hai thành viên này. Số liệu lấy từ trường `meta` và `build_timings` của cache.

### Chế độ Live và Replay

- **Live**: chạy các script Kaggle ở trên để gọi lại LLM (cần GPU).
- **Replay**: mọi phân tích đọc cache đã lưu (`reproduction/cache/llm_cache_<tag>.json`), không gọi LLM. Đây là chế độ mặc định của `reproduction/run_all.sh`. Xem [REPRODUCE.md](REPRODUCE.md).
