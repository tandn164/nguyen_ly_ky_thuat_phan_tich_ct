# HyTri-Selective: phân loại lỗi CI đa lỗi với LLM mã nguồn mở cục bộ

Đề tài **Nhóm 13 CNTT (đề tài 06KH), học phần IT5440** (Nguyên lý và Kỹ thuật Phân tích Chương trình, Đại học Bách Khoa Hà Nội), định hướng Khoa học. Giảng viên: PGS.TS. Huỳnh Quyết Thắng.

Bài báo tiếng Anh: *How Much of LLM-Guided CI Failure Triage Survives Local Models? An Audit and Replacement Study of HyTri* (xem [bai-bao/main.pdf](bai-bao/main.pdf)).

Nhóm đánh giá lại HyTri (Broide và cộng sự, ASE 2026) khi thay GPT-4o bằng LLM mã nguồn mở chạy cục bộ, trên đúng **450 build test** của MFCI-Bench, với 4 mô hình: Qwen2.5-Coder-7B-Instruct, gpt-oss-20b, DeepSeek-Coder-V2-Lite-Instruct, Qwen3-Coder-30B-A3B-Instruct (embedding BAAI/bge-large-en-v1.5).

Thành viên và phân công: [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Sản phẩm chính thức

| Sản phẩm | Đường dẫn |
|---|---|
| Bài báo khoa học (PDF, LaTeX, hình) | [bai-bao/main.pdf](bai-bao/main.pdf), [bai-bao/main.tex](bai-bao/main.tex), [bai-bao/fig/](bai-bao/fig/) |
| Báo cáo tiểu luận (PDF, Word) | [tiểu luận/tieu-luan-v7.pdf](tiểu%20luận/tieu-luan-v7.pdf), [tiểu luận/tieu-luan-v7.docx](tiểu%20luận/tieu-luan-v7.docx); bản cũ (v3 đến v6, v6 là bản nộp lần 3) trong [tiểu luận/LUU-TRU/](tiểu%20luận/LUU-TRU/) |
| Slide bảo vệ (PDF, PowerPoint) | [slide/Slide_Nhom6KH_IT5440_BaoVe.pdf](slide/Slide_Nhom6KH_IT5440_BaoVe.pdf), [slide/Slide_Nhom6KH_IT5440_BaoVe.pptx](slide/Slide_Nhom6KH_IT5440_BaoVe.pptx); slide các lần báo cáo tiến độ giữ trong [slide/](slide/) |
| Tài liệu tham khảo, chiến lược tìm kiếm, bảng đối chiếu tính mới | [Reference/README.md](Reference/README.md), [Reference/NOVELTY_MATRIX.md](Reference/NOVELTY_MATRIX.md) |
| Mã nguồn và công cụ | [hytri/](hytri/) (HyTri đã vá), [scripts/](scripts/), [notebooks/](notebooks/) (chạy LLM trên Kaggle), [reproduction/](reproduction/) |
| Cài đặt | [INSTALL.md](INSTALL.md) |
| Tái lập (ví dụ nhỏ, tính lại từ dữ liệu đã lưu, chạy lại LLM) | [REPRODUCE.md](REPRODUCE.md) |
| Hồ sơ kiểm chứng (khẳng định ↔ bằng chứng) | [Evidence/README.md](Evidence/README.md) |
| Giả thuyết đăng ký trước | [docs/preregistration.md](docs/preregistration.md) |
| Bảng giải trình nhận xét của giảng viên | [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) |
| Phân công và đóng góp | [CONTRIBUTIONS.md](CONTRIBUTIONS.md) |
| Sử dụng công cụ AI | [AI_USAGE.md](AI_USAGE.md) |
| Đề xuất nghiên cứu tiếp theo | [Research/BLUEPRINT.md](Research/BLUEPRINT.md) |

Ánh xạ với cấu trúc gợi ý trong thông báo: Paper → `bai-bao/`; Report → `tiểu luận/`; Code → `hytri/`, `scripts/`, `notebooks/`, `reproduction/`; Presentation → `slide/`; Reference, Evidence, Research giữ nguyên tên.

## Kết quả chính (ARI trung bình trên 450 build test)

| Phương pháp | Qwen2.5-7B | gpt-oss-20b | DeepSeek-V2-Lite | Qwen3-30B |
|---|---:|---:|---:|---:|
| BuildSheriff (không LLM) | 0,6174 | 0,6174 | 0,6174 | 0,6174 |
| HyTri-NoLLM | 0,7044 | 0,7044 | 0,7044 | 0,7044 |
| HyTri + LLM (mặc định) | 0,7014 | 0,6805 | 0,7147 | 0,6906 |
| HyTri + LLM (hiệu chỉnh, Calibrated) | 0,7196 | 0,7209 | 0,7227 | 0,7198 |
| HyTri-Selective v2 (gọi LLM ở 27,6% build) | 0,7199 | 0,7231 | 0,7420 | 0,7285 |

1. Mã HyTri công bố có hai lỗi âm thầm; một lỗi làm nhánh hypothesis không bao giờ gọi LLM (ARI 0,559 nếu không vá).
2. Phần lớn lợi thế của HyTri so với BuildSheriff đến từ hợp nhất tín hiệu chương trình (NoLLM +0,087); LLM cục bộ ở cấu hình mặc định không thêm gì có ý nghĩa.
3. Nguyên nhân là thang đo của điểm embedding (nén vào vùng ≥ 0,80); trên tập test chuẩn hóa Min-Max theo build phục hồi, LLM sau hiệu chỉnh thêm +0,015 đến +0,018. Cấu hình chọn trên 78 build validation mới cũng hơn NoLLM trên tập test (+0,015 đến +0,036; tập test đã dùng trong các phân tích trước). Trên 78 build mới, Min-Max kém cấu hình mặc định ở gpt-oss-20b (0,724 so với 0,765).
4. Trên tập test, cổng Selective giảm khoảng một nửa thời gian. Kiểm định không thua kém (biên 0,01, theo cụm lỗi gốc; cần cả cận dưới và p Holm) chỉ được ủng hộ ở 2/4 mô hình, và ở BugSwarm không mô hình nào đạt biên. So với cấu hình luôn gọi LLM cùng nhánh, đây là phép so khác với H4 (so với Calibrated theo ước lượng điểm). Trên 78 build mới, cổng không gọi LLM lần nào nên mất toàn bộ lợi ích (0,015 đến 0,044 ARI): cổng không chuyển được sang tập có phân bố stack khác.

Tái lập trên CPU: xem [REPRODUCE.md](REPRODUCE.md). Kiểm chứng 19 khẳng định chính: `python reproduction/scripts/evidence_check.py`.

## Cấu trúc kho

```text
bai-bao/          Bài báo tiếng Anh (LaTeX, PDF, hình, script vẽ hình)
tiểu luận/        Tiểu luận, bảng giải trình (bản LUU-TRU_* là bản pilot cũ, giữ để đối chiếu)
slide/            Slide bảo vệ và slide các lần báo cáo tiến độ
Reference/        Tài liệu tham khảo, chiến lược tìm kiếm, bảng đối chiếu tính mới
hytri/            Mã HyTri, đã vá trực tiếp 2 lỗi (xem bên dưới)
scripts/          Mã đánh giá dùng chung: run_rqs_clean.py, export_pilot_45.py, run_evaluation.py, ...
notebooks/        Script chạy LLM trên Kaggle: kaggle_full465/ (465 build), kaggle_valdisjoint/ (78 build)
reproduction/     Gói tái lập: script phân tích, kết quả từng build, hướng dẫn
Evidence/         Hồ sơ kiểm chứng khẳng định khoa học
Research/         Đề xuất nghiên cứu tiếp theo
docs/             Giả thuyết đăng ký trước, tài liệu phụ
data/, results/   Tập pilot 45 build và kết quả pilot (lịch sử, các lần báo cáo đầu)
```

## Các bản vá trong `hytri/`

1. `hytri/llm/openai_client.py`: thêm `_call_openai()`. Bản gốc gọi hàm này ở `ensemble/hypothesis.py` và `clustering/change_aware.py` nhưng không định nghĩa, nên lỗi bị `except` nuốt và nhánh hypothesis không bao giờ gọi LLM.
2. `hytri/ensemble/pipeline.py`: thêm khóa `diff_line` vào trọng số mặc định và dùng đúng bảy trọng số công bố trong bài. Bản gốc thiếu khóa này nên `aggregator.py` lấy mặc định 0,1.
3. `hytri/similarity/semantic.py`: thêm tùy chọn `calibration_mode="minmax"` (chuẩn hóa Min-Max theo build). Mặc định `"none"` giữ nguyên hành vi gốc.

Các script đánh giá (`run_rqs_clean.py`) truyền trọng số tường minh cho từng cấu hình, nên kết quả trong tiểu luận không phụ thuộc vào trọng số mặc định ở mục 2.

## Kết quả pilot (lịch sử)

`data/pilot_45_builds.json` (15 validation + 30 test) và `results/` là kết quả của lần báo cáo 2, đã được thay bằng kết quả 450 build ở trên. `results/pilot_test15_baselines.csv` là 4 công cụ nền trên 15 build **test** đầu của tập pilot (trước đây tên là `pilot_baselines_15.csv`, dễ nhầm là tập validation).

```bash
python scripts/run_rqs_clean.py --dataset data/pilot_45_builds.json --cache data/llm_cache_qwen.json --baselines results/test_baselines_30.csv --out-prefix clean
```

## Dữ liệu

MFCI-Bench: https://github.com/LiorBroideBGU/MFCI-Bench (giấy phép dữ liệu xem `DATA_LICENSES.md` của kho đó). Bộ dữ liệu đầy đủ khoảng 40 GB không đưa vào kho này.
