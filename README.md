# DS310 - Lab 3: Question Answering (UIT-ViQuAD 2.0)

## Cấu trúc mã nguồn

- `prepare_offline.py`: tải bộ dữ liệu UIT-ViQuAD 2.0 từ Google Drive và lưu trọng số 6 mô hình từ Hugging Face (`phobert`, `mbert`, `xlmr`, `viclsr`, `qwen3b`, `seallm15b`), kèm thống kê số lượng mẫu theo từng tập dữ liệu.
- `train_qa.py`: đọc dữ liệu phẳng (`train/train.json`, `dev/dev.json`, `test/Private_Test_ref.json`), mã hóa đầu vào theo cửa sổ trượt cho cả fast tokenizer và slow tokenizer (PhoBERT), fine-tune mô hình Question Answering với `bf16`/`fp16` và `batch_size` theo VRAM GPU, hậu xử lý logits để chọn span và ngưỡng không có đáp án trên `dev`, sau đó đánh giá trên `dev` và `test/ground_truth_private_test.json`.
- `prompt_llm.py`: trích xuất câu trả lời theo chế độ `zero-shot` và `few-shot` (lấy mẫu cân bằng câu có/không có đáp án từ `train/train.json`) bằng batch inference, chuẩn hóa chuỗi đầu ra và đánh giá trên `dev` hoặc `private_test` (lọc theo tập ID có trong `test/ground_truth_private_test.json`).
- `evaluate-v2.0.py`: tính độ đo Exact Match (EM) và F1 (tổng thể, `HasAns`, `NoAns` và ngưỡng tối ưu `best_exact`/`best_f1`) với hàm chuẩn hóa văn bản tiếng Việt (chuyển chữ thường, bỏ dấu câu, chuẩn hóa khoảng trắng).
- `summarize.py`: tổng hợp các tệp `outputs/**/summary.json` thành bảng kết quả Markdown (`results_<split>.md`) và CSV (`results_<split>.csv`).
- `notebooks/01_prepare_data_and_models.ipynb`: clone mã nguồn, cài `gdown`, chạy `prepare_offline.py` và kiểm tra dung lượng thư mục dữ liệu/mô hình.
- `notebooks/02_train_and_evaluate.ipynb`: nạp gói dữ liệu/mô hình cục bộ ở chế độ offline, chạy `train_qa.py`, `prompt_llm.py`, `summarize.py` và nén thư mục `outputs/` thành `lab3_results.tar.gz`.
- `requirements.txt`: danh sách thư viện Python phụ thuộc.

## Các mô hình được định nghĩa

- **Fine-tuning (4 mô hình Transformer)**:
  - `phobert`: `vinai/phobert-base-v2` (`max_len=256`, `stride=64`, `lr=3e-5`)
  - `mbert`: `bert-base-multilingual-cased` (`max_len=384`, `stride=128`, `lr=3e-5`)
  - `xlmr`: `xlm-roberta-base` (`max_len=384`, `stride=128`, `lr=2e-5`)
  - `viclsr`: `huynhtin/ViCLSR` (`max_len=384`, `stride=128`, `lr=1.5e-5`)
- **Prompting (2 mô hình LLM)**:
  - `qwen3b`: `Qwen/Qwen2.5-3B-Instruct`
  - `seallm15b`: `SeaLLMs/SeaLLMs-v3-1.5B-Chat`

## Cấu trúc dữ liệu đầu vào (`data/`)

- `train/train.json`: 22.765 mẫu (15.388 có đáp án, 7.377 không có đáp án) — định dạng phẳng.
- `dev/dev.json`: 5.692 mẫu (3.852 có đáp án, 1.840 không có đáp án) — định dạng phẳng.
- `test/Private_Test_ref.json`: 7.301 mẫu đầu vào dự đoán — định dạng phẳng.
- `test/ground_truth_private_test.json`: 3.712 mẫu nhãn chuẩn (2.596 có đáp án, 1.116 không có đáp án) — định dạng SQuAD 2.0 lồng nhau.
