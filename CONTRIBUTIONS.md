# Phân công và đóng góp của thành viên

Nhóm 06KH, học phần IT5440. Đề tài: HyTri-Selective với LLM mã nguồn mở cục bộ. Giảng viên: PGS.TS. Huỳnh Quyết Thắng.

Tệp này ghi phân công theo ba giai đoạn của đề tài. Vai trò ghi theo phân loại CRediT. Nội dung tương ứng trong tiểu luận: Phụ lục C.

## 1. Tổng hợp vai trò

| Thành viên | MSSV | Vai trò chính (CRediT) |
|---|---|---|
| Chu Thanh Lâm (trưởng nhóm) | 20242427M | Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, Writing – original draft, Writing – review & editing, Project administration |
| Trương Quốc Việt | 20242426M | Conceptualization, Methodology, Investigation, Writing – review & editing |
| Nguyễn Đức Tân | 20242419M | Methodology, Investigation, Validation, Writing – review & editing |
| Đặng Nhật Minh | 20242192M | Investigation (tổng quan tài liệu), Validation |
| Nguyễn Hữu Đạt | 20242429M | Investigation (tổng quan tài liệu), Validation |
| Vũ Dương Minh | 20242312M | Investigation (tổng quan tài liệu), Validation |
| Tạ Công Minh | 20242415M | Investigation (tổng quan tài liệu), Validation |
| Đinh Thanh Tùng | 20242320M | Investigation (tìm kiếm tài liệu), Validation |

## 2. Giai đoạn 1: nghiên cứu tài liệu và xây dựng RQ (đến báo cáo tiến độ lần 1, 18–19/11/2026)

Theo kế hoạch phân công tuần 1 của nhóm.

| Thành viên | Phần việc được giao | Đầu ra |
|---|---|---|
| Đặng Nhật Minh | Bài báo HyTri: bối cảnh CI, bài toán test failure triage, phân biệt với fault localization và crash deduplication, động cơ của HyTri | Tóm tắt bài toán, định nghĩa, động cơ; điểm khác biệt với công trình trước |
| Nguyễn Hữu Đạt | Bài báo HyTri: các tín hiệu tương đồng, suy luận LLM, kết hợp trọng số, phân cụm; benchmark, baseline, kết quả, hạn chế | Sơ đồ quy trình HyTri; bảng tín hiệu và kết quả |
| Chu Thanh Lâm | Bài báo VLP: kiến trúc, liên kết truy vết, phát hiện sai lệch; điều phối và tổng hợp chung | Mô tả kiến trúc VLP; báo cáo tiến độ lần 1 tổng hợp |
| Vũ Dương Minh | Bài báo VLP: bug study, phân loại lỗi, benchmark, mô-đun kiểm chứng, nghiên cứu người dùng, hạn chế | Bảng dữ liệu, thực nghiệm, kết quả; nhận xét |
| Tạ Công Minh | Bài báo Tool-Guided Repair: pipeline sinh mã C, GCC, CodeQL, vòng lặp sửa | Sơ đồ GCC–CodeQL–repair; bảng loại lỗi |
| Nguyễn Đức Tân | Bài báo Tool-Guided Repair: retrieval mẫu sửa, quality score, KLEE, kết quả | Mô tả retrieval và KLEE; bảng kết quả, hạn chế |
| Đinh Thanh Tùng | Tìm kiếm và tổng hợp tài liệu liên quan; từ khóa; phân loại tài liệu | Danh sách tài liệu bổ sung, bảng tổng quan, từ khóa |
| Trương Quốc Việt | Dự thảo RQ và phương pháp nghiên cứu ban đầu | Tài liệu RQs & Methodology; ma trận RQ–phương pháp–bằng chứng |

## 3. Giai đoạn 2: thực nghiệm, tiểu luận, bài báo (11/2026 – 12/2026)

Chu Thanh Lâm làm chính; Trương Quốc Việt và Nguyễn Đức Tân cùng tham gia các phần việc dưới đây.

| Phần việc | Thực hiện |
|---|---|
| Chọn hướng HyTri với LLM cục bộ, viết lại 4 RQ và giả thuyết | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Kiểm toán mã HyTri, phát hiện và vá hai lỗi (RQ1), mở issue trên MFCI-Bench | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Chạy 4 LLM trên Kaggle (465 build và 78 build validation), lưu bộ đệm đầu ra | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Chạy lại 4 công cụ nền, phân tích RQ2–RQ4, hiệu chỉnh, cổng Selective | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Thực nghiệm đăng ký trước, phân tích không thua kém, lợi ích theo build, độc lập validation | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Viết tiểu luận, bài báo, slide các lần báo cáo, bảng giải trình | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |
| Gói tái lập (scripts, INSTALL, REPRODUCE, Evidence) | Chu Thanh Lâm (chính), Trương Quốc Việt, Nguyễn Đức Tân |

## 4. Giai đoạn 3: hoàn thiện và bảo vệ (18/12 – 26/12/2026)

| Thành viên | Việc |
|---|---|
| Chu Thanh Lâm | Điều phối nộp lần 3 và bản cuối; trình bày mở đầu, phương pháp, triết lý khoa học; demo trực tiếp |
| Trương Quốc Việt | Trình bày thiết lập thực nghiệm và RQ1 |
| Nguyễn Đức Tân | Trình bày RQ2, RQ3 và nguyên nhân thang đo |
| Nguyễn Hữu Đạt | Trình bày RQ4 cổng Selective |
| Đặng Nhật Minh | Trình bày thực nghiệm đăng ký trước và kiểm định không thua kém |
| Vũ Dương Minh | Trình bày lợi ích theo build và cổng so với cổng lý tưởng |
| Tạ Công Minh | Trình bày độc lập của validation và so sánh 4 LLM |
| Đinh Thanh Tùng | Trình bày đe dọa tính hợp lệ và đóng góp |

Tài liệu ôn chung cho cả nhóm do trưởng nhóm chuẩn bị.

## 5. Công cụ AI

Nhóm dùng trợ lý AI (Claude, Anthropic) để hỗ trợ viết script và biên tập văn bản; chi tiết và cách kiểm chứng ở [AI_USAGE.md](AI_USAGE.md).

## 6. Thành viên muốn tiếp tục nghiên cứu với giảng viên

Hiện chưa có thành viên đăng ký tiếp tục nghiên cứu sau học phần. Đề xuất hướng tiếp theo vẫn được ghi trong [Research/BLUEPRINT.md](Research/BLUEPRINT.md) để nhóm khác hoặc học viên sau có thể kế thừa.
