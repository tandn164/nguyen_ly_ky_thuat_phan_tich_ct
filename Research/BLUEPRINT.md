# Đề xuất nghiên cứu tiếp theo (Research Blueprint)

Nhóm 13 CNTT (đề tài 06KH), đề tài HyTri-Selective. Tài liệu này nêu phương án phát triển công trình sau học phần. Mọi phương án công bố sẽ được thống nhất với giảng viên trước khi gửi bài hoặc đăng arXiv.

## 1. Kết quả hiện có có thể kế thừa

- **Gói tái lập hoàn chỉnh**: 450 build test của MFCI-Bench, cache đầu ra của 4 LLM cục bộ (465 + 78 build), script tính lại mọi bảng trên CPU, kiểm chứng 19 khẳng định chính (`Evidence/`).
- **Bản vá HyTri** (hai lỗi âm thầm) và số đo ảnh hưởng; issue đã gửi tác giả.
- **Chẩn đoán thang đo S_semantic** và bộ so sánh 5 cách chuẩn hóa.
- **Cổng gọi LLM không cần huấn luyện**, kèm khung đánh giá: so với cổng lý tưởng, kiểm định không thua kém theo cụm lỗi gốc, thực nghiệm đăng ký trước.
- **Bài báo tiếng Anh** khuôn IEEE và tiểu luận chi tiết.

## 2. Hạn chế khoa học cần tiếp tục giải quyết

| Hạn chế | Bằng chứng hiện có | Ảnh hưởng tới kết luận |
|---|---|---|
| Không thua kém chỉ được ủng hộ ở 2/4 mô hình; cổng không gọi LLM lần nào trên 78 build mới | Sec. X bài báo; cận dưới −0,0135 và −0,0114 ở DeepSeek, Qwen3-Coder | Chưa thể nói Selective "giữ nguyên chất lượng" một cách tổng quát |
| Cổng gần trùng "build là Bears" | AUC trong Bears 0,62–0,67 | Chưa rõ cổng có tổng quát sang benchmark khác không |
| Validation không vừa độc lập vừa đại diện | Tập 15 build trùng lỗi gốc; tập 78 build không có build Bears stack yếu | Không chọn được ngưỡng cổng; P4 không đạt |
| Benchmark không có build một lỗi thật, Bears từ một dự án | MFCI-Bench | Giới hạn tính khái quát |
| Một embedding, một lần chạy, không có GPT-4o trên cùng build | — | Không tách được ảnh hưởng của embedding và biến thiên giữa các lần chạy |

## 3. Bài toán và câu hỏi nghiên cứu tiếp theo

Bài toán: xây dựng một cổng gọi LLM cho gom nhóm failure CI **có bảo đảm không thua kém** so với luôn gọi LLM, với chi phí gọi tối thiểu, và đánh giá nó trên dữ liệu CI thật.

- **RQ-A.** Có thể dự đoán build nào được lợi từ LLM tốt hơn độ tin cậy stack (AUC trong cùng nguồn) bằng các đặc trưng rẻ có sẵn trước khi gọi LLM không?
  Tín hiệu thử ngay, không cần GPU: độ bất đồng giữa các tín hiệu chương trình (PDM, overlap, đối chiếu dòng diff) trong build, và khoảng cách giữa ngưỡng cụm với các điểm hợp nhất (build có nhiều cặp sát ngưỡng là nơi LLM dễ đổi kết quả). Chọn luật trên một tập (450 build test) rồi thử trên tập kia (78 build), và ngược lại.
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
| Preregistration mới, viết trước khi xem bất kỳ kết quả nào trên tập đánh giá | Khắc phục điểm yếu của thực nghiệm 5.7 (khi viết P1, P3 đã biết kết quả test của cấu hình tương tự) | Tập dữ liệu chưa từng dùng; đóng băng giả thuyết, biên δ và quy tắc kết luận trong commit trước khi chạy | Chưa làm |
| Ưu tiên RQ-A: cổng không dựa trên ngưỡng tuyệt đối của độ tin cậy stack | Trên 78 build mới cổng ngưỡng 0,3 không gọi LLM lần nào, mất 0,015 đến 0,044 ARI | Không cần GPU (dùng cache 78 + 465 build đã có) | Chưa làm |
| Unit test cho đường gọi LLM (ví dụ kiểm tra `_call_openai` thật sự được gọi và kết quả hypothesis không rỗng) | Phát hiện sớm lỗi âm thầm kiểu RQ1 | Không cần GPU | Chưa làm |
| Đọc toàn văn Ziftci et al. (arXiv 2604.12108) và Fleming et al. (Clinical Trials, 2011) về chọn biên không thua kém | Căn cứ chọn δ theo lợi ích lâm sàng/thực tiễn thay vì theo độ nhạy trọng số | Không cần GPU | Chưa làm |
| Tìm lại tài liệu trên Google Scholar/Scopus 2023–2026 | Cập nhật tổng quan | Không cần GPU | Chưa làm |

## 6. Dự kiến công bố

- Hướng 1 (gần): bài ngắn hoặc bài công cụ/tái lập (replication / artifact track) tại hội nghị kỹ nghệ phần mềm, nội dung chính là C1–C3 và gói tái lập.
- Hướng 2 (đầy đủ): bài hội nghị hoặc tạp chí về cổng gọi LLM có bảo đảm không thua kém (RQ-A, RQ-B) trên benchmark và dữ liệu CI thật.
- Loại nơi nộp dự kiến: Hướng 1 nhắm track tái lập hoặc track kết quả âm tính của hội nghị kỹ nghệ phần mềm (ví dụ ICSME, SANER, MSR); Hướng 2 nhắm track chính của hội nghị hạng A (ASE, ICSE, FSE) hoặc tạp chí (EMSE, TOSEM). Danh sách này là đề xuất để trao đổi với giảng viên.
- Điều kiện phải đạt trước khi nộp Hướng 2: (1) đăng ký trước mới, đẩy lên kho trước khi chấm bất kỳ cấu hình nào trên tập đánh giá; (2) tập đánh giá chưa từng dùng, phân tầng theo độ tin cậy stack, lấy từ nhiều dự án (các lỗi gây stack cụt của Bears đều đã nằm trong test); (3) chỉ số chính là phần lợi ích giữ lại, kèm biên không thua kém theo từng nguồn; (4) kết quả với embedding thứ hai; (5) kiểm thử tự động cho cổng, chuẩn hóa và các hàm thống kê (hiện kho có ba kiểm thử, chỉ cho chỉ số đa nhãn).
- Địa chỉ cụ thể, danh sách tác giả và thời điểm đăng arXiv sẽ thống nhất với giảng viên.

## 7. Kế hoạch thực hiện

| Giai đoạn | Thời gian dự kiến | Công việc |
|---|---|---|
| 1 | Tháng 1/2027 | Validation phân tầng; embedding thứ hai; hoàn thiện kiểm định không thua kém có công suất |
| 2 | Tháng 2–3/2027 | Cổng có bảo đảm rủi ro (RQ-B); thu thập build CI thật |
| 3 | Tháng 4/2027 | Đánh giá trên dữ liệu thật (RQ-C); viết bài |

Hiện chưa có thành viên đăng ký tiếp tục nghiên cứu cùng giảng viên sau học phần (xem [CONTRIBUTIONS.md](../CONTRIBUTIONS.md)); kế hoạch trên để mở cho người kế thừa.
