# CO3029 Data Mining 261 – Group 8: gợi ý thứ tự đọc bài báo

Dự đoán mức ưu tiên bằng **hồi quy** trên tiêu đề, hội nghị và năm, rồi cho `priority = 0` với 35% bài có điểm thấp nhất.

## Dữ liệu
- `train.csv`, `Test_fixed.csv`: từ trang cuộc thi. `Submission.csv`: file mẫu.
- Mô hình có sẵn: [`allenai/specter2_base`](https://huggingface.co/allenai/specter2_base), revision `3447645e1def9117997203454fa4495937bfbd83`.
- `data_external/`: tóm tắt/TLDR lấy từ OpenAlex và Semantic Scholar theo DOI/mã bài. **Chỉ dùng trong thí nghiệm so sánh, không dùng trong bài nộp** vì làm giảm điểm kiểm định chéo.

## Cài đặt (Python 3.13)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Chạy lại bài nộp v5 (mới nhất)
Làm các bước của v4 bên dưới (trừ lệnh cuối), thêm `finetune.py oof 1` cho `bge` và `mpnet`, rồi:
```bash
.venv/bin/python src/embed_qwen.py
.venv/bin/python src/ensemble_v5.py
```
v5 = v4 + z(hồi quy kernel trên `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`).

Đã thử nhưng không dùng: BGE-large tinh chỉnh (bản kết hợp 0,6369 so với 0,6372 khi không có), cắt danh sách bằng mô hình P(nhãn > 1) riêng.

## Chạy lại bài nộp v4
Cần các file `ft*_oof_*.npy`, `ft*_test_*.npy` (đã lưu trong `outputs/`). Muốn huấn luyện lại thì chạy:
```bash
for s in 0 1; do .venv/bin/python src/finetune.py oof $s; for m in specter2 bge mpnet; do .venv/bin/python src/finetune.py test $s $m; done; done
for m in bge mpnet; do .venv/bin/python src/finetune.py oof 0 $m; done
```
Sau đó:
```bash
.venv/bin/python src/embed.py
.venv/bin/python src/embed_bge.py
.venv/bin/python src/evaluate.py
.venv/bin/python src/ensemble_v4.py
```
Công thức: z(TF-IDF) + z(SPECTER2 + Ridge/SVR) + z(hồi quy kernel trên BGE) + 3·z(SPECTER2, BGE, MPNet tinh chỉnh).

Mô hình có sẵn dùng thêm: `BAAI/bge-base-en-v1.5` (revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`), `sentence-transformers/all-mpnet-base-v2` (revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`).

Điểm Public của v3: 0,64 (một lần nộp, không dùng để chọn tham số).

Đã thử nhưng không dùng: tín hiệu bài có ID liền kề (phần dư tương quan 0,13, điểm gần như không tăng) và tác giả.

## Chạy lại bài nộp v3
```bash
.venv/bin/python src/embed.py
.venv/bin/python src/finetune.py test 0
.venv/bin/python src/finetune.py test 1
.venv/bin/python src/make_submission.py --models ridge_tfidf svr_tfidf et_tfidf ridge_emb svr_emb finetuned finetuned finetuned --keep 0.65 --out submission_v3_finetuned.csv
```
`finetuned` lặp 3 lần nghĩa là trọng số 3. Mỗi mô hình được chuẩn hóa z-score trước khi cộng.

## Kiểm định nội bộ
```bash
.venv/bin/python src/finetune.py oof 0
.venv/bin/python src/finetune.py oof 1
.venv/bin/python src/evaluate.py
```
- 5 phần phân tầng theo nhãn, bài trùng tiêu đề nằm cùng phần, 2 lần chia (seed 0 và 1).
- Chấm bằng metric cuộc thi trên 300 lần rút 298 bài train không thuộc ICLP, vì test không có ICLP.

| Mô hình (giữ 65%) | Score | 
|---|---|
| TF-IDF (Ridge + SVR + Extra Trees) – v1 | 0,6113 |
| + embedding SPECTER2 (Ridge + SVR) – v2 | 0,6264 |
| + SPECTER2 tinh chỉnh, trọng số 3 – v3 | 0,6317 |
| + BGE, MPNet tinh chỉnh và hồi quy kernel – v4 (đủ 2 lượt OOF) | 0,6375 |
| + hồi quy kernel trên Qwen3 – v5 | 0,6390 |
| Tất cả mô hình v2 + tóm tắt | 0,6253 |

Độ lệch chuẩn giữa các lần rút khoảng 0,02. Trọng số và mức cắt được chọn trên chính các dự đoán OOF này nên điểm có thể hơi lạc quan.

## Phần cứng và giới hạn
Đã chạy trên Apple M2, RAM 8 GB, GPU MPS. Tinh chỉnh mất khoảng 66 giây mỗi phần, tức khoảng 5,5 phút cho mỗi lệnh `oof`. Kết quả tinh chỉnh có thể lệch nhỏ giữa các máy; dự đoán đã dùng được lưu ở `outputs/ft_*.npy`, nên có thể bỏ qua bước `finetune.py` để tạo lại đúng file nộp.
