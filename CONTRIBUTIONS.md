# Phân công và đóng góp của thành viên

Nhóm 13 CNTT (đề tài 06KH), học phần IT5440. Đề tài: HyTri-Selective với LLM mã nguồn mở cục bộ. Giảng viên: PGS.TS. Huỳnh Quyết Thắng.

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

Chu Thanh Lâm, Trương Quốc Việt và Nguyễn Đức Tân cùng thực hiện các phần việc dưới đây.

| Phần việc | Thực hiện |
|---|---|
| Chọn hướng HyTri với LLM cục bộ, viết lại 4 RQ và giả thuyết | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |
| Kiểm toán mã HyTri, phát hiện và vá hai lỗi (RQ1), mở issue trên MFCI-Bench | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |
| Chạy 4 LLM trên Kaggle (465 build và 78 build validation), lưu bộ đệm đầu ra | Chu Thanh Lâm, Nguyễn Đức Tân (chạy trên tài khoản Kaggle cá nhân của hai người) |
| Chạy lại 4 công cụ nền, phân tích RQ2–RQ4, hiệu chỉnh, cổng Selective | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |
| Thực nghiệm đăng ký trước, phân tích không thua kém, lợi ích theo build, độc lập validation | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |
| Viết tiểu luận, bài báo, slide các lần báo cáo, bảng giải trình | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |
| Gói tái lập (scripts, INSTALL, REPRODUCE, Evidence) | Chu Thanh Lâm, Trương Quốc Việt, Nguyễn Đức Tân |

## 4. Giai đoạn 3: hoàn thiện và bảo vệ (18/12 – 26/12/2026)

### 4.1. Nộp lần 3 và bản cuối (18/12 – 24/12)

Chu Thanh Lâm điều phối nộp lần 3 (18/12) và bản cuối theo góp ý ngày 23/12 (24/12).

### 4.2. Phân công bảo vệ (26/12)

Mỗi thành viên phụ trách trình bày một phần, tự chạy lại một kết quả thuộc phần mình và trả lời câu hỏi được giao (5 câu thầy báo trước trong góp ý ngày 23/12). Các thành viên đã tự chạy lại kết quả dưới đây trên máy của mình trước khi nộp bản cuối.

| Thành viên | Phần trình bày (slide bảo vệ) | Kết quả tự chạy lại | Câu hỏi phụ trách |
|---|---|---|---|
| Chu Thanh Lâm | Mở đầu, đóng góp, kết luận (slide 1, 2, 3, 19, 20); demo trực tiếp | Đã chạy `evidence_check.py`: 19/19 PASS | Câu hỏi chung về quá trình làm |
| Trương Quốc Việt | Thiết lập thực nghiệm, RQ1 hai lỗi trong mã HyTri (slide 4–5) | Đã chạy `verify_repro.py qwen`: khớp 450/450 build | Câu 5: lỗi `_call_openai` tìm ra thế nào, kiểm thử nào bắt được |
| Nguyễn Đức Tân | RQ2 so với công cụ nền (slide 6, 17) | Đã chạy `run_baselines450.py`: BuildSheriff 0,6174 | Câu 4: vì sao NoLLM cao hơn số trong bài HyTri |
| Đặng Nhật Minh | RQ3 thang đo và hiệu chỉnh (slide 7–8) | Đã chạy `final_review_analysis.py`: Selective trên 78 build bằng NoLLM 0,6796 | |
| Nguyễn Hữu Đạt | RQ4 cổng Selective, Selective v2 (slide 9, 10, 14) | Đã chạy `selective_v2_same_branch.py` (v2: 0,7199 / 0,7231 / 0,7420 / 0,7285) và `demo_one_build.py` | |
| Vũ Dương Minh | Đăng ký trước, tính độc lập của validation (slide 11, 15) | Đã chạy `val_independence.py` | Câu 2: khi viết đăng ký trước nhóm đã biết gì về tập test |
| Tạ Công Minh | Kiểm định không thua kém (slide 12) | Đã chạy `selective_analysis.py`: không thua kém đạt 2/4 mô hình | Câu 3: vì sao biên 0,01, nếu biên bằng nửa lợi ích thì sao |
| Đinh Thanh Tùng | Cổng trên 78 build mới, đe dọa tính hợp lệ, triết lý khoa học (slide 13, 16, 18, 21) | Đã chạy demo build `synthetic_bears_8110` (ARI 0 lên 0,5714); đếm tay số build giúp/hại ở Defects4J từ `per_build_<tag>.csv`, khớp script: 11/13, 11/16, 17/3, 18/4 | Câu 1: cổng còn giá trị gì khi trên dữ liệu mới không gọi LLM lần nào |

Bảng này thay cho bảng người trình bày ghi trong bản nộp lần 3. Tài liệu ôn và tài liệu phân công cho cả nhóm do trưởng nhóm chuẩn bị với hỗ trợ của AI (xem [AI_USAGE.md](AI_USAGE.md)); mỗi thành viên tự đọc và tự chạy lại phần của mình.

## 5. Công cụ AI

Nhóm dùng trợ lý AI (Claude, Anthropic) để hỗ trợ viết script và biên tập văn bản; chi tiết và cách kiểm chứng ở [AI_USAGE.md](AI_USAGE.md).

## 6. Thành viên muốn tiếp tục nghiên cứu với giảng viên

Hiện chưa có thành viên đăng ký tiếp tục nghiên cứu sau học phần. Đề xuất hướng tiếp theo vẫn được ghi trong [Research/BLUEPRINT.md](Research/BLUEPRINT.md) để nhóm khác hoặc học viên sau có thể kế thừa.
