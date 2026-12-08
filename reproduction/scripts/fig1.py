from _paths import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrow
plt.rcParams['font.family'] = 'Liberation Serif'
fig = plt.figure(figsize=(20, 9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 200); ax.set_ylim(0, 90); ax.axis('off')
def box(x, y, w, h, fc, ec, lw=2.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
def txt(x, y, s, size=15, color='#222', weight='normal', ha='left', va='top'):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, linespacing=1.45)
def arrow(x, y, dx, color='#555'):
    ax.add_patch(FancyArrow(x, y, dx, 0, width=1.6, head_width=4, head_length=1.8, length_includes_head=True, color=color, lw=0))
GREEN, RED, NAVY = '#1f7a4d', '#c00000', '#1f3864'
box(2, 43, 30, 29, '#f2f2f2', '#222')
txt(4, 69, '1. Đầu vào', 17, weight='bold'); txt(4, 64, 'Build CI thất bại:\n• Danh sách test lỗi\n• Stack trace\n• Git diff (file sửa)', 15)
arrow(33, 57.5, 4)
box(38, 43, 34, 29, '#f2f2f2', '#2e6f8e')
txt(40, 69, '2. Tín hiệu tĩnh + động', 17, '#2e6f8e', 'bold')
txt(40, 64, '• Stack trace (PDM)\n• Trùng file sửa đổi\n• Đối chiếu dòng diff\n• Thông báo & tên test\n(Chạy CPU, dưới 0,1 s/build)', 15)
arrow(73, 57.5, 4)
box(78, 44, 30, 27, NAVY, NAVY)
txt(93, 66.5, '3. Cổng điều phối', 17, 'white', 'bold', ha='center')
txt(93, 61.5, 'Stack trace có đủ rõ không?\n(c_pdm hoặc c_overlap ≥ 0,3)', 15, 'white', ha='center')
txt(93, 51.5, 'Ngưỡng 0,3 đến 0,5 cho\nkết quả như nhau trên validation', 13, '#d9e2f3', ha='center')
txt(115, 80, 'CÓ (đủ rõ)', 15, GREEN, 'bold', ha='center'); arrow(109, 75, 12, GREEN)
txt(115, 46, 'KHÔNG (cụt)', 15, RED, 'bold', ha='center'); arrow(109, 41, 12, RED)
box(122, 62, 41, 26, '#eef5f0', GREEN)
txt(124, 86, 'Nhánh stack sâu (322/450 build test)', 16.5, GREEN, 'bold')
txt(124, 81, '• Bỏ qua LLM (tiết kiệm 10 đến 38 s/build)\n• Dùng tín hiệu tĩnh + động với trọng số\n  của HyTri-NoLLM (Selective v2)\n• Gồm toàn bộ Defects4J và BugSwarm', 14.5)
box(122, 29, 41, 27, '#fbf0f0', RED)
txt(124, 54, 'Nhánh stack cụt (124/450 build test)', 16.5, RED, 'bold')
txt(124, 49, '• Gọi LLM cục bộ (4 mô hình) + bge-large\n• Chuẩn hóa Min-Max cho S_semantic\n• Trọng số của nhánh gọi (Calibrated hoặc\n  Min-Max only) chọn trên validation\n• Thực tế: cả 124 build đều thuộc Bears', 14.5)
arrow(164, 75, 5, GREEN); arrow(164, 41, 5, RED)
box(170, 33, 28, 46, '#f2f2f2', '#222')
txt(172, 76, '4. Phân cụm\n& đánh giá', 17, weight='bold')
txt(172, 65, '• Gom cụm HAC\n• ARI, NMI, B³ F1,\n  thời gian chạy\n• Wilcoxon + Holm,\n  bootstrap, kích\n  thước hiệu ứng', 14.5)
box(2, 2, 196, 16, '#f7f7f7', '#bbbbbb', 1.5)
box(4, 4, 32, 12, '#1a1a1a', '#1a1a1a')
txt(20, 13, 'Quy trình tách dữ liệu', 16, 'white', 'bold', ha='center'); txt(20, 8.6, '(chống rò rỉ và quá khớp)', 14, 'white', ha='center')
box(40, 4, 42, 12, 'white', '#555')
txt(61, 13, '465 build MFCI-Benchmark', 16, weight='bold', ha='center'); txt(61, 8.6, '3 nguồn: Defects4J, Bears, BugSwarm', 14, ha='center')
arrow(83, 10, 5)
box(89, 4, 50, 12, '#fbf0f0', RED)
txt(114, 13, '15 build Validation (5/nguồn, 0 build trùng)', 16, RED, 'bold', ha='center'); txt(114, 8.6, 'Lưới 24 cấu hình, chọn nhánh và ngưỡng của Selective', 14, ha='center')
arrow(140, 10, 5)
box(146, 4, 50, 12, '#eef5f0', GREEN)
txt(171, 13, '450 build Test (150/nguồn)', 16, GREEN, 'bold', ha='center'); txt(171, 8.6, 'Đúng tập đánh giá của bài HyTri; báo cáo RQ1 đến RQ4', 14, ha='center')
fig.savefig(RES / 'hinh1_v2.png', dpi=140)
