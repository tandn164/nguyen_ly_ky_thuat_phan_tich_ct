# Bảng đối chiếu tính mới (Matrix of Novelty)

Số trong ngoặc vuông là số thứ tự tài liệu tham khảo của tiểu luận (xem [README.md](README.md) của thư mục này). Quy trình tìm kiếm, từ khóa và tiêu chí chọn tài liệu: tiểu luận mục 2.0 và Phụ lục A, tóm tắt ở mục 4 dưới đây.

## 1. Đối chiếu theo đặc điểm

✓ = có; ◐ = có một phần; trống = không có.

| Công trình | Gom nhóm failure theo lỗi gốc | Build nhiều lỗi (CI) | Hợp nhất nhiều tín hiệu chương trình | Dùng LLM | LLM mã nguồn mở chạy cục bộ | Kiểm toán artifact đã công bố | Chẩn đoán thang đo điểm embedding | Gọi LLM có chọn lọc | Không cần huấn luyện cổng | Kiểm định theo cụm lỗi gốc / không thua kém |
|---|---|---|---|---|---|---|---|---|---|---|
| ReBucket [4], TraceSim [5] | ✓ (crash) | | ◐ (stack) | | | | | | ✓ | |
| BuildSheriff [6] | ✓ | ✓ | ✓ | | | | | | ✓ | |
| Golagha và cs. [39], An và cs. (SAP HANA) [40], Song và cs. [45] | ✓ | ◐ | ✓ | | | | | | ✓ | |
| GPTrace [7] | ✓ (crash) | | | ✓ (embedding) | ◐ | | | | ✓ | |
| HyTri [1] | ✓ | ✓ | ✓ | ✓ (GPT-4o) | | | | | ✓ | |
| LogSage [16], Valenzuela-Toledo và cs. [41] | | ◐ (CI) | | ✓ | ◐ | | | | | |
| Ethayarajh [18], All-but-the-Top [19], BERT-flow [20], whitening [21], Ait-Saada và Nadif [42] | | | | ◐ (embedding) | ✓ | | ✓ (bất đẳng hướng) | | ✓ | |
| Fox và Shaw [46], Montague và Aslam [47], Jain và cs. [48] | | | ✓ (hợp nhất điểm) | | | | ✓ (chuẩn hóa điểm) | | ✓ | |
| FrugalGPT [22], RouteLLM [23], Moslem và Kelleher [43] | | | | ✓ | ◐ | | | ✓ | (cần dữ liệu huấn luyện bộ định tuyến) | |
| Selective classification [24], Udayagiri và cs. [44] | | | | ◐ | | | | ✓ | ◐ | |
| Arcuri và Briand [28] | | | | | | | | | | ◐ (hướng dẫn thống kê SE) |
| **Nhóm 13 CNTT, đề tài 06KH (công trình này)** | ✓ | ✓ | ✓ | ✓ | ✓ (4 mô hình) | ✓ | ✓ | ✓ | ✓ | ✓ |

## 2. Kế thừa gì, giải quyết hạn chế nào, đóng góp mới ở đâu

| Đóng góp | Kế thừa từ | Hạn chế của công trình trước | Phần mới của nhóm | Giới hạn của phần mới |
|---|---|---|---|---|
| C1. Kiểm toán artifact HyTri | Mã HyTri [1], benchmark MFCI-Bench [27] | Bài HyTri báo cáo lợi ích của GPT-4o nhưng artifact công bố có lỗi âm thầm: nhánh hypothesis không bao giờ gọi LLM; trọng số diff thiếu khóa | Phát hiện, vá và đo ảnh hưởng của hai lỗi trên 450 build × 4 LLM (ARI 0,559 → 0,70); gửi issue cho tác giả | Không chạy lại GPT-4o nên không biết số của bài gốc sinh từ mã nào |
| C2. Nghiên cứu thay thế đa mô hình | HyTri [1]; các LLM mã nguồn mở [11], [34]–[36] | HyTri chỉ dùng GPT-4o (chi phí, gửi mã ra bên thứ ba), nêu mô hình mở là hướng tương lai; không so với chính nhánh không-LLM của nó | So 4 LLM cục bộ với nhánh NoLLM của chính HyTri trên cùng 450 build: phần lớn lợi thế đến từ hợp nhất tín hiệu (NoLLM +0,087 so với BuildSheriff), LLM cục bộ mặc định không thêm gì có ý nghĩa | Một embedding, một lần chạy mỗi mô hình |
| C3. Chẩn đoán thang đo S_semantic | Bất đẳng hướng của embedding [18]–[21], [42]; chuẩn hóa điểm khi hợp nhất [46]–[48] | Các công trình embedding đo bất đẳng hướng trên NLP; HyTri trộn cosine thô với tín hiệu chương trình đã hiệu chỉnh mà không chuẩn hóa | Chứng minh trên bài toán gom nhóm failure: (cos+1)/2 nén 94–100% cặp vào vùng ≥ 0,80, làm S_semantic gần như hằng số; Min-Max theo build (chuẩn hóa theo truy vấn kinh điển) phục hồi ARI; nêu điều kiện k ≥ 2 và đo rủi ro trên 1.741 build con một lỗi | Bản thân phép chuẩn hóa không mới; z-score tốt hơn Min-Max ở 2/4 mô hình (thăm dò) |
| C4. Gọi LLM có chọn lọc | Selective classification [24], cascade/routing [22], [23], [43], [44]; độ tin cậy stack của HyTri [1] | Bộ định tuyến cần dữ liệu huấn luyện hoặc nhãn chất lượng; HyTri gọi LLM cho mọi build | Cổng không cần huấn luyện, tái dùng độ tin cậy stack có sẵn; gọi LLM ở 27,6% build, giảm nửa thời gian; phân tích so với cổng lý tưởng (thu 61–75% lợi ích) và kiểm định không thua kém theo cụm lỗi gốc | Không thua kém chỉ được ủng hộ ở 2/4 mô hình; trên 78 build mới cổng không gọi LLM lần nào; trên benchmark này cổng gần trùng cổng "là Bears" (AUC trong Bears 0,62–0,67) |
| Phương pháp đánh giá | Hướng dẫn thống kê SE [28], bootstrap [32], Holm [30] | Bài HyTri báo cáo trung bình, không có kiểm định theo cụm khi build dùng chung lỗi gốc | Bootstrap theo cụm lỗi gốc, kiểm định không thua kém một phía, thực nghiệm có giả thuyết đăng ký trước trên tập validation không trùng lỗi gốc | Validation 78 build không phân biệt được các cấu hình gần nhau (P4 không đạt) |

## 3. Khoảng trống nghiên cứu nhóm nhắm tới

1. Chưa có đánh giá nào cho thấy lợi ích LLM trong gom nhóm failure CI còn lại bao nhiêu khi bỏ LLM thương mại và so với chính nhánh không-LLM của hệ thống.
2. Chưa có chẩn đoán vì sao điểm tương đồng từ embedding làm hại khi hợp nhất với tín hiệu chương trình trong bài toán này, và cách sửa không cần nhãn.
3. Chưa có tiêu chí gọi LLM không cần huấn luyện cho gom nhóm failure, kèm đánh giá đúng chuẩn về việc nó có làm mất chất lượng hay không.

## 4. Chiến lược tìm kiếm (tóm tắt)

| Mục | Nội dung |
|---|---|
| Nguồn | ACM Digital Library, IEEE Xplore, arXiv, ACL Anthology, Google Scholar; mở rộng bằng snowballing [29] từ bài HyTri |
| Từ khóa chính | failure clustering, test failure triage, crash deduplication, CI build failure, multi-fault, root cause, LLM, open-weight / local LLM, embedding anisotropy, score normalization, selective prediction, LLM routing / cascade |
| Giai đoạn | Ưu tiên 2019–2026 cho LLM và CI; không giới hạn năm cho tài liệu nền (thống kê, chuẩn hóa điểm, bất đẳng hướng) |
| Tiêu chí chọn | (1) nói về gom nhóm/triage failure, hoặc về tín hiệu mà HyTri dùng (embedding, LLM, định tuyến); (2) có đánh giá thực nghiệm hoặc là tài liệu phương pháp chuẩn; (3) bài đã bình duyệt hoặc tiền ấn phẩm được trích dẫn rộng |
| Tiêu chí loại | Không liên quan bài toán; không có đánh giá; trùng lặp; không truy cập được toàn văn |
| Nhật ký đầy đủ | Tiểu luận Phụ lục A |
