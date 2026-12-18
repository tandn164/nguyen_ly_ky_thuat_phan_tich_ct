# Đề xuất nghiên cứu tiếp theo (Research Blueprint)

Nhóm 06KH, đề tài HyTri-Selective. Tài liệu này nêu phương án phát triển công trình sau học phần. Mọi phương án công bố sẽ được thống nhất với giảng viên trước khi gửi bài hoặc đăng arXiv.

## 1. Kết quả hiện có có thể kế thừa

- **Gói tái lập hoàn chỉnh**: 450 build test của MFCI-Bench, cache đầu ra của 4 LLM cục bộ (465 + 78 build), script tính lại mọi bảng trên CPU, kiểm chứng 15 khẳng định chính (`Evidence/`).
- **Bản vá HyTri** (hai lỗi âm thầm) và số đo ảnh hưởng; issue đã gửi tác giả.
- **Chẩn đoán thang đo S_semantic** và bộ so sánh 5 cách chuẩn hóa.
- **Cổng gọi LLM không cần huấn luyện**, kèm khung đánh giá: so với cổng lý tưởng, kiểm định không thua kém theo cụm lỗi gốc, thực nghiệm đăng ký trước.
- **Bài báo tiếng Anh** khuôn IEEE và tiểu luận chi tiết.

## 2. Hạn chế khoa học cần tiếp tục giải quyết

| Hạn chế | Bằng chứng hiện có | Ảnh hưởng tới kết luận |
|---|---|---|
| Không thua kém chỉ chứng minh được ở 2/4 mô hình | Sec. X bài báo; cận dưới −0,0135 và −0,0114 ở DeepSeek, Qwen3-Coder | Chưa thể nói Selective "giữ nguyên chất lượng" một cách tổng quát |
| Cổng gần trùng "build là Bears" | AUC trong Bears 0,62–0,67 | Chưa rõ cổng có tổng quát sang benchmark khác không |
| Validation không vừa độc lập vừa đại diện | Tập 15 build trùng lỗi gốc; tập 78 build không có build Bears stack yếu | Không chọn được ngưỡng cổng; P4 không đạt |
| Benchmark không có build một lỗi thật, Bears từ một dự án | MFCI-Bench | Giới hạn tính khái quát |
| Một embedding, một lần chạy, không có GPT-4o trên cùng build | — | Không tách được ảnh hưởng của embedding và biến thiên giữa các lần chạy |

## 3. Bài toán và câu hỏi nghiên cứu tiếp theo

Bài toán: xây dựng một cổng gọi LLM cho gom nhóm failure CI **có bảo đảm không thua kém** so với luôn gọi LLM, với chi phí gọi tối thiểu, và đánh giá nó trên dữ liệu CI thật.

- **RQ-A.** Có thể dự đoán build nào được lợi từ LLM tốt hơn độ tin cậy stack (AUC trong cùng nguồn) bằng các đặc trưng rẻ có sẵn trước khi gọi LLM không?
- **RQ-B.** Có thể chọn ngưỡng cổng sao cho bảo đảm (theo xác suất) mức thua kém không quá δ so với luôn gọi LLM, chỉ dùng một tập hiệu chỉnh nhỏ, không cần biết trước nguồn dữ liệu không?
- **RQ-C.** Chẩn đoán thang đo và cổng có giữ được trên build CI thật (có build một lỗi) và với embedding khác không?

## 4. Phương pháp, mô hình toán học, thuật toán dự kiến

- **Cổng có bảo đảm rủi ro**: dùng khung kiểm soát rủi ro không phụ thuộc phân phối (conformal risk control / learn-then-test) để chọn ngưỡng t sao cho E[ARI(luôn gọi) − ARI(Selective)] ≤ δ với xác suất ≥ 1 − α trên tập hiệu chỉnh, lấy mẫu theo cụm lỗi gốc.
- **Đặc trưng cho cổng**: độ tin cậy stack, tỷ lệ failure stack ngắn, độ phân tán điểm S_semantic thô trong build, độ bất đồng giữa các tín hiệu chương trình; mô hình logistic một tham số mỗi đặc trưng để giữ tính không cần huấn luyện nhiều.
- **Chuẩn hóa không phụ thuộc k ≥ 2**: so z-score theo build, chuẩn hóa theo phân phối nền ước lượng trên toàn kho, và whitening toàn cục; phân tích điều kiện khi nào chuẩn hóa theo build tách sai build một lỗi.
- **Thống kê**: kiểm định không thua kém theo cụm, khoảng tin cậy đồng thời qua nhiều mô hình, phân tích công suất để xác định cỡ validation cần thiết.

## 5. Thực nghiệm cần bổ sung

| Thực nghiệm | Mục đích | Tài nguyên | Trạng thái hiện tại |
|---|---|---|---|
| Validation lớn hơn, phân tầng theo độ tin cậy stack, không trùng lỗi gốc | Chọn được ngưỡng cổng; đủ công suất cho kiểm định không thua kém | Kaggle GPU, vài giờ mỗi mô hình | Đã có quy trình (`build_val_disjoint.py`) và tập 78 build |
| Build CI thật có build một lỗi (ví dụ từ GitHub Actions) | Kiểm tra C3 và cổng ngoài benchmark tổng hợp | Thu thập dữ liệu, gán nhãn lỗi gốc | Chưa làm |
| Embedding thứ hai (ví dụ e5 hoặc gte) | Tách ảnh hưởng của embedding | Kaggle GPU khoảng 1 giờ (chỉ tính lại embedding từ văn bản đã lưu) | Chưa làm; notebook `kaggle_reembed_alt_model.ipynb` đã có khung |
| 3 lần chạy mỗi mô hình | Đo biến thiên giữa các lần chạy | 40–60 giờ GPU | Chưa làm |
| GPT-4o trên cùng 450 build | So sánh trực tiếp với bài gốc | Chi phí API | Chưa làm; ngoài phạm vi suy luận cục bộ |
| Tìm lại tài liệu trên Google Scholar/Scopus 2023–2026 | Cập nhật tổng quan | Không cần GPU | Chưa làm |

## 6. Dự kiến công bố

- Hướng 1 (gần): bài ngắn hoặc bài công cụ/tái lập (replication / artifact track) tại hội nghị kỹ nghệ phần mềm, nội dung chính là C1–C3 và gói tái lập.
- Hướng 2 (đầy đủ): bài hội nghị hoặc tạp chí về cổng gọi LLM có bảo đảm không thua kém (RQ-A, RQ-B) trên benchmark và dữ liệu CI thật.
- Địa chỉ cụ thể, danh sách tác giả và thời điểm đăng arXiv sẽ thống nhất với giảng viên.

## 7. Kế hoạch thực hiện

| Giai đoạn | Thời gian dự kiến | Công việc |
|---|---|---|
| 1 | Tháng 1/2027 | Validation phân tầng; embedding thứ hai; hoàn thiện kiểm định không thua kém có công suất |
| 2 | Tháng 2–3/2027 | Cổng có bảo đảm rủi ro (RQ-B); thu thập build CI thật |
| 3 | Tháng 4/2027 | Đánh giá trên dữ liệu thật (RQ-C); viết bài |

Hiện chưa có thành viên đăng ký tiếp tục nghiên cứu cùng giảng viên sau học phần (xem [CONTRIBUTIONS.md](../CONTRIBUTIONS.md)); kế hoạch trên để mở cho người kế thừa.
