# Đăng ký trước: thực nghiệm validation mở rộng (HyTri-Selective, LLM cục bộ)

Ngày viết: 14/12/2026. Tệp này phải được commit và đẩy lên kho **trước** khi chạy bất kỳ LLM nào trên tập validation mới. Dấu thời gian của commit là bằng chứng thời điểm đặt giả thuyết. Mọi thay đổi sau khi chạy sẽ được ghi ở mục "Sai lệch so với kế hoạch", không sửa đè lên nội dung bên dưới.

## 1. Bối cảnh

- Kết quả hiện có (tiểu luận v4, bài báo v2) dùng 15 build validation, trong đó chỉ 5 build Bears quyết định mọi lựa chọn liên quan tới LLM.
- H2 đến H4 trong tiểu luận là giả thuyết xác nhận đặt sau (kết quả 450 build có từ 30/11/2026, giả thuyết viết 09/12/2026).
- Thực nghiệm dưới đây là thực nghiệm đầu tiên có giả thuyết viết trước.

## 2. Dữ liệu

- Nguồn: MFCI-Bench bản phát hành v1.0.0 (dữ liệu ghim ở commit 9dced35).
- Tập validation mới: lấy ngẫu nhiên (seed 20261214) từ 50 đến 150 build, chia đều ba nguồn Defects4J-Real, Bears-Real, BugSwarm-Real. Điều kiện: không build nào trùng 450 build test, và **không lỗi gốc nào trùng** lỗi gốc của tập test. Nếu một nguồn không đủ build thỏa điều kiện, lấy tối đa có thể và ghi lại số thực tế.
- Tập test giữ nguyên 450 build của bài HyTri. Tập test chỉ được chạy **một lần** sau khi đã cố định mọi lựa chọn ở mục 3.

## 3. Những gì được chọn trên validation mới (và chỉ trên đó)

1. Bộ trọng số và λ của nhánh gọi LLM: lưới {code_default, paper_fixed_diff, static_balanced} × λ ∈ {0,1; 0,2}.
2. Cách chuẩn hóa S_semantic: {Min-Max, z-score + sigmoid}.
3. Ngưỡng cổng của Selective: {0,2; 0,3; 0,4; 0,5}.
4. Tiêu chí chọn: ARI trung bình trên validation; hòa thì chọn cấu hình đơn giản hơn (λ lớn hơn, Min-Max, ngưỡng 0,3).

## 4. Giả thuyết và điều kiện bác bỏ (viết trước)

- **P1 (lợi ích của LLM sau hiệu chỉnh).** Trên tập test, cấu hình được chọn ở mục 3 (luôn gọi LLM) cao hơn HyTri-NoLLM. Bác bỏ nếu khoảng tin cậy 95% bootstrap theo cụm lỗi gốc của chênh lệch ARI chứa 0 ở từ 3/4 mô hình trở lên.
- **P2 (chọn lọc không làm mất chất lượng).** Selective (nhánh bỏ qua = NoLLM, nhánh gọi = cấu hình ở mục 3) kém cấu hình luôn gọi cùng nhánh không quá 0,01 ARI. Bác bỏ nếu, ở bất kỳ mô hình nào, chênh lệch trung bình nhỏ hơn −0,01 và Wilcoxon có ý nghĩa sau Holm (α = 0,05).
- **P3 (z-score so với Min-Max).** Nếu z-score + sigmoid được chọn trên validation, nó không thấp hơn Min-Max trên test. Bác bỏ nếu Min-Max cao hơn có ý nghĩa sau Holm ở từ 2/4 mô hình trở lên.
- **P4 (tính ổn định của lựa chọn).** Cấu hình chọn trên validation mới trùng với cấu hình tốt nhất trên test ở ít nhất 3/4 mô hình. Đây là giả thuyết mô tả; nếu không đạt, bài sẽ báo cáo rằng validation không dự đoán được test.

## 5. Phân tích

- Wilcoxon theo cặp build, hai phía, Holm trong từng mô hình; rank-biserial; bootstrap 10.000 lần theo build và theo cụm lỗi gốc.
- Báo cáo đủ cả kết quả âm tính. Không thêm cấu hình mới sau khi đã chạy test.

## 6. Sai lệch so với kế hoạch

(Chưa có. Ghi ở đây, kèm ngày, nếu có thay đổi sau khi bắt đầu chạy.)
