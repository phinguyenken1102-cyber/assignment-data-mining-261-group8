# CO3029 Data Mining 261 – Group 8

Gợi ý thứ tự đọc bài báo. Phương pháp chính là **hồi quy** mức ưu tiên từ tiêu đề, hội nghị và năm. Sau đó 35% bài có điểm thấp nhất nhận `priority = 0` (không gợi ý).

## Nội dung
| File | Vai trò |
|---|---|
| `train.csv`, `Test_fixed.csv`, `Submission.csv` | Dữ liệu và file mẫu của cuộc thi |
| `src/common.py` | Đọc dữ liệu, metric cuộc thi, các mô hình, công thức kết hợp |
| `src/embed.py` | Tạo embedding tiêu đề |
| `src/finetune.py` | Tinh chỉnh mô hình ngôn ngữ (không bắt buộc chạy lại) |
| `src/evaluate.py` | Kiểm định nội bộ |
| `src/make_submission.py` | Tạo file nộp |
| `outputs/ft*.npy` | Dự đoán đã lưu của các mô hình tinh chỉnh |
| `outputs/submission_*.csv` | File nộp v3, v4, v5 |

## Cách chạy (Python 3.13)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/embed.py
.venv/bin/python src/evaluate.py
.venv/bin/python src/make_submission.py v3
.venv/bin/python src/make_submission.py v4
.venv/bin/python src/make_submission.py v5
```
`embed.py` tự tải khoảng 2 GB mô hình từ Hugging Face ở lần chạy đầu. Các bước trên dùng dự đoán tinh chỉnh đã lưu trong `outputs/ft*.npy`.

### Huấn luyện lại phần tinh chỉnh (không bắt buộc)
```bash
for m in specter2 bge mpnet; do for s in 0 1; do .venv/bin/python src/finetune.py oof $s $m; .venv/bin/python src/finetune.py test $s $m; done; done
```
Lệnh này ghi đè `outputs/ft*.npy`. Kết quả có thể lệch nhỏ giữa các máy, nên file nộp có thể không trùng hoàn toàn.

## Phương pháp
- **v3** = Ridge, SVR, Extra Trees trên TF-IDF + Ridge, SVR trên embedding SPECTER2 + 3 × SPECTER2 tinh chỉnh.
- **v4** = z(nhóm TF-IDF) + z(nhóm SPECTER2) + z(hồi quy kernel trên BGE) + 3 × z(SPECTER2, BGE, MPNet tinh chỉnh).
- **v5** = v4 + z(hồi quy kernel trên Qwen3).
- Mỗi thành phần được chuẩn hóa z-score trước khi cộng. Seed: 42 cho Extra Trees; 0 và 1 cho tinh chỉnh và chia dữ liệu.

## Kết quả kiểm định nội bộ
5 phần phân tầng theo nhãn, bài trùng tiêu đề nằm cùng phần, 2 lần chia. Chấm bằng metric cuộc thi trên 300 lần rút 298 bài train không thuộc ICLP, vì test không có ICLP.

| Bản | Score | Relevance | Coverage |
|---|---|---|---|
| TF-IDF | 0,6113 | 0,4956 | 0,7990 |
| + embedding SPECTER2 | 0,6264 | 0,5091 | 0,8155 |
| v3 | 0,6317 | 0,5131 | 0,8231 |
| v4 | 0,6375 | 0,5182 | 0,8298 |
| v5 | 0,6390 | 0,5191 | 0,8322 |

Độ lệch chuẩn giữa các lần rút khoảng 0,02. Trọng số và mức cắt được chọn trên chính các dự đoán này, nên điểm có thể hơi lạc quan.

Điểm Public trên Kaggle: v3 = 0,64937, v4 = 0,66139.

## Mô hình có sẵn (đã ghim phiên bản trong code)
[allenai/specter2_base](https://huggingface.co/allenai/specter2_base), [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5), [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

## Phần cứng
Apple M2, RAM 8 GB, GPU MPS. Trên GPU/CPU khác, embedding có thể lệch rất nhỏ ở phần thập phân.
