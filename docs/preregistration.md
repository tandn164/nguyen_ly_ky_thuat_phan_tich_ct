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

Ghi ngày 15/12/2026, sau khi chạy. Phần 1 đến 5 ở trên giữ nguyên như bản commit 7e61564.

1. **Cỡ tập validation.** Bears chỉ có 26 build thỏa điều kiện không trùng lỗi gốc với tập test, nên mỗi nguồn lấy 26 build (tổng 78 build, 2.657 failure), đúng quy tắc "lấy tối đa có thể" ở mục 2. Nhật ký chọn: `reproduction/results/val_disjoint_selection.json`.
2. **Notebook Kaggle.** Dùng đúng bốn kernel của lượt chạy 465 build. Chỉ đổi tệp đầu vào, tên tệp đầu ra, sửa lỗi `max()` trên danh sách rỗng (tập mới không có build test) và bỏ bước chấm điểm trên Kaggle. Prompt, mô hình, lượng tử hóa và tham số giải mã không đổi.
3. **Họ phép kiểm của Holm.** Mục 5 ghi "Holm trong từng mô hình" nhưng không nói gồm những phép kiểm nào. Nhóm áp dụng Holm trên các phép kiểm xác nhận của cùng mô hình: P1, P2, và P3 nếu áp dụng.
4. **Cách hiểu P4.** "Cấu hình" được hiểu là lựa chọn ở mục 3.1 và 3.2 (trọng số, λ, chuẩn hóa). Kết quả khi tính cả ngưỡng cổng cũng được báo cáo; hai cách cho cùng kết luận (1/4).
5. **Ngưỡng cổng gần như không chọn được.** Trên 78 build validation, ở ngưỡng 0,2 và 0,3 cổng không gọi LLM build nào; ở 0,4 và 0,5 chỉ gọi 1 và 2 build. Lý do: build Bears của tập mới có độ tin cậy stack từ 0,40 trở lên, khác 124 build Bears của tập test (đều dưới 0,3). Lựa chọn ngưỡng vì vậy chủ yếu do luật hòa quyết định.

6. **Phân tích lại P2 bằng kiểm định không thua kém (ghi ngày 17/12/2026, sau khi đã có kết quả).** Điều kiện bác bỏ P2 ở mục 4 chỉ bác bỏ khi Selective kém có ý nghĩa; không bác bỏ theo cách này chỉ có nghĩa là "chưa thấy kém hơn", không đủ để kết luận không thua kém. Wilcoxon cũng không phù hợp vì 87–89% build có chênh lệch bằng 0. Nhóm giữ nguyên kết luận P2 theo đúng điều kiện đã đăng ký, và báo cáo thêm kiểm định không thua kém một phía với biên 0,01 (cận dưới khoảng tin cậy một phía 95% bằng bootstrap theo cụm lỗi gốc, kiểm định hoán vị đổi dấu theo cụm, Holm trên 4 mô hình). Với cấu hình chọn theo kế hoạch này, không thua kém chỉ chứng minh được ở 1/4 mô hình (Qwen3-Coder-30B-A3B). Đây là phân tích làm sau khi xem kết quả, không phải giả thuyết đăng ký trước. Script: `reproduction/scripts/selective_analysis.py`.

7. **Những gì đã biết về tập test khi viết mục 4 (ghi ngày 23/12/2026, theo góp ý của giảng viên).** Khi viết P1 và P3, nhóm đã có kết quả trên 450 build test của Calibrated, Min-Max only và z-score + sigmoid (trọng số mặc định, λ = 0,2). Các kết quả này nằm trong commit `4955dcf`, đẩy lên 35 giây sau commit đăng ký `7e61564`, và đều cao hơn NoLLM. Kiểm tra lại cho thấy cả 12 cấu hình của lưới ở mục 3 đều cao hơn NoLLM trên test ở cả bốn mô hình (+0,009 đến +0,053), nên P1 và P3 gần như không thể sai. Phần của thực nghiệm còn có thể sai là P4 (validation có chọn trúng cấu hình tốt nhất trên test không) và việc chọn ngưỡng cổng. Cả 12 cấu hình cũng cao hơn NoLLM trên 78 build mới (+0,002 đến +0,055). Bổ sung: trên 78 build mới, cổng ngưỡng 0,3 không gọi LLM lần nào, nên Selective bằng NoLLM (0,6796) và mất toàn bộ lợi ích của LLM (0,015 đến 0,044 ARI). Đính chính cách gọi: mục 1 gọi H2 đến H4 là "giả thuyết xác nhận đặt sau"; cách gọi đúng là "giả thuyết hậu nghiệm", vì "xác nhận" chỉ dùng cho giả thuyết định trước. Script: `reproduction/scripts/final_review_analysis.py`. Các mục 1 đến 5 giữ nguyên.

## 7. Kết quả (15/12/2026)

Script: `reproduction/scripts/val_disjoint_confirm.py`; số liệu: `reproduction/results/val_disjoint/val_disjoint_confirm.json`.

- **P1 không bị bác bỏ.** Cấu hình chọn trên validation (luôn gọi LLM) cao hơn NoLLM (0,7044) ở cả bốn mô hình, +0,015 đến +0,036. Khoảng tin cậy 95% theo cụm lỗi gốc chỉ chứa 0 ở Qwen3-Coder-30B-A3B (1/4, ngưỡng bác bỏ 3/4).
- **P2 không bị bác bỏ.** Chênh lệch giữa Selective và cấu hình luôn gọi cùng nhánh từ −0,009 đến +0,001; gpt-oss-20b kém 0,0089 và có ý nghĩa sau Holm, nhưng chưa vượt ngưỡng 0,01.
- **P3 không bị bác bỏ.** z-score + sigmoid được chọn ở gpt-oss-20b và DeepSeek-Coder-V2-Lite; Min-Max không cao hơn có ý nghĩa ở mô hình nào.
- **P4 không đạt.** Cấu hình chọn trên validation trùng cấu hình tốt nhất trên test ở 1/4 mô hình (gpt-oss-20b); hạng của cấu hình được chọn trên test là 5, 1, 10, 11 trong 12. Validation 78 build không dự đoán được cấu hình tốt nhất trên test.

