# DS310 - Thực hành Lab 3: Question Answering (UIT-ViQuAD 2.0)

Cấu trúc project cơ bản cho bài thực hành **Lab 3 - Question Answering** môn **DS310 (Xử lý ngôn ngữ tự nhiên cho Khoa học dữ liệu)**.

## 1. Cấu trúc thư mục

```text
LAB3/
├── Lab3 - Question Answering - DrQA.pdf   # Đề bài Lab 3
├── README.md                              # Hướng dẫn sử dụng
├── requirements.txt                       # Thư viện cần thiết
├── .env.example                           # Mẫu biến môi trường cho API LLM
├── configs/
│   └── models.yaml                        # Cấu hình 4 mô hình Transformer & LLM
├── data/                                  # Chứa train.json, dev.json, private_test.json
├── scripts/
│   ├── download_data.py                   # Tải & kiểm tra dữ liệu từ Google Drive
│   └── evaluate-v2.0.py                   # Script đánh giá chuẩn SQuAD 2.0 (EM, F1)
├── src/
│   ├── data_utils.py                      # Đọc dữ liệu & tokenize (hỗ trợ cả Fast + PhoBERT Slow tokenizer)
│   ├── postprocess.py                     # Hậu xử lý logits -> span + ngưỡng câu không có đáp án
│   ├── train_qa.py                        # Fine-tuning & đánh giá mBERT, XLM-R, PhoBERT, ViCLSR
│   ├── prompt_llm.py                      # Zero-shot & Few-shot prompting cho 2 LLM tự chọn
│   └── summarize_results.py               # Tổng hợp bảng kết quả EM / F1 cho báo cáo
├── notebooks/
│   └── Lab3_QA_Colab.ipynb                # Notebook chạy trực tiếp trên Google Colab GPU
├── tests/
│   └── test_smoke.py                      # Smoke test kiểm tra logic pipeline
└── outputs/                               # Checkpoint, predictions, metrics, bảng tổng hợp
```

## 2. Cài đặt môi trường

### Cách 1: Chạy cục bộ (Python >= 3.10)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Cách 2A: Chạy trên Kaggle GPU **RTX PRO 6000 (Internet OFF — Khuyến nghị, nhanh nhất!)**
Do Kaggle RTX PRO 6000 không bật được Internet, dùng quy trình **2 Notebook chuẩn Kaggle**:
1. **Notebook Bước 1 — Chuẩn bị gói Offline (CPU + Internet ON, tốn 0 giờ GPU)**:
   - Mở [notebooks/01_Kaggle_Prepare_Offline_Bundle.ipynb](notebooks/01_Kaggle_Prepare_Offline_Bundle.ipynb) trên Kaggle (chọn **Accelerator: None**, **Internet: ON**).
   - Điền `REPO_URL` GitHub của bạn và bấm **Save Version → Save & Run All** để tải sẵn `code/`, `data/` (UIT-ViQuAD 2.0) và 4 mô hình Transformer (~4.6 GB).
2. **Notebook Bước 2 — Huấn luyện & Đánh giá Offline (RTX PRO 6000 + Internet OFF)**:
   - Mở [notebooks/02_Kaggle_Run_RTX_Pro_6000_Offline.ipynb](notebooks/02_Kaggle_Run_RTX_Pro_6000_Offline.ipynb) (chọn **Accelerator: GPU RTX PRO 6000**, **Internet: OFF**).
   - Gắn **Output của Notebook Bước 1** vào `+ Add Input`, và gắn thêm **2 LLM** từ tab **Models** của Kaggle (ví dụ `Qwen2.5-7B-Instruct` + `Qwen2.5-14B-Instruct` hoặc `Gemma-2-9B-it`).
   - Chạy toàn bộ pipeline hoàn toàn offline (**không cần `pip install`**), dùng `--gpu-profile rtx6000 --offline` (tự bật **BF16**).

### Cách 2B: Chạy trên Kaggle GPU T4 x2 / P100 (Internet ON)
1. Push repo này lên GitHub.
2. Mở [notebooks/Lab3_QA_Kaggle.ipynb](notebooks/Lab3_QA_Kaggle.ipynb) → chọn **Accelerator: GPU T4 x2** (hoặc **P100**) và bật **Internet: ON**.
3. Cài nhanh bằng `pip install -q -r requirements-kaggle.txt` và train DDP bằng `torchrun --nproc_per_node=2 -m src.train_qa --model ...`.

### Cách 3: Chạy trên Google Colab
1. Upload thư mục `LAB3` lên Google Drive.
2. Mở [notebooks/Lab3_QA_Colab.ipynb](notebooks/Lab3_QA_Colab.ipynb) bằng Google Colab, chọn Runtime có GPU (T4 / L4 / A100).
3. Chạy lần lượt các cell.

### Thời gian chạy dự kiến (UIT-ViQuAD 2.0 trên Kaggle)

| Tác vụ | **RTX PRO 6000 (96GB, BF16, Offline)** | GPU T4 x2 (DDP) | GPU P100 (1 GPU) |
|---|---:|---:|---:|
| Fine-tune `PhoBERT` (3 epochs, max_len=256) | ~4–7 phút | ~20–30 phút | ~35–45 phút |
| Fine-tune `mBERT` (3 epochs, max_len=384) | ~6–10 phút | ~25–35 phút | ~40–55 phút |
| Fine-tune `XLM-R` (3 epochs, max_len=384) | ~8–12 phút | ~35–45 phút | ~55–75 phút |
| Fine-tune `ViCLSR` (Large, 3 epochs) | ~20–35 phút | ~1.5–2.5 giờ | ~2.5–3.5 giờ |
| Prompting 1 LLM local HF (Zero + Few-shot) | ~10–25 phút | ~35–60 phút | ~50–90 phút |

## 3. Tải bộ dữ liệu UIT-ViQuAD 2.0

```powershell
python scripts/download_data.py --output-dir data
```

Hoặc tải thủ công từ Google Drive của đề bài và đặt các file `train`, `dev`, `private_test` (`.json`) vào thư mục `data/`, sau đó kiểm tra lại:

```powershell
python scripts/download_data.py --output-dir data --inspect-only
```

## 4. Fine-tuning 4 mô hình Transformer

| Key | Mô hình | Hugging Face ID | Ghi chú |
|---|---|---|---|
| `mbert` | mBERT | `bert-base-multilingual-cased` | Fast tokenizer, `max_length=384` |
| `xlmr` | XLM-R | `xlm-roberta-base` | Fast tokenizer, `max_length=384` |
| `phobert` | PhoBERT | `vinai/phobert-base-v2` | Slow tokenizer (tự ánh xạ offset), `max_length=256` |
| `viclsr` | ViCLSR | `huynhtin/ViCLSR` | XLM-R Large backbone, bật `gradient_checkpointing` |

Chạy từng mô hình (tự động train trên `train`, tìm ngưỡng `no-answer` trên `dev`, và đánh giá trên `private_test`):

```powershell
python -m src.train_qa --model mbert
python -m src.train_qa --model xlmr
python -m src.train_qa --model phobert
python -m src.train_qa --model viclsr
```

Chạy thử nhanh với tập nhỏ để kiểm tra trước khi train full:

```powershell
python -m src.train_qa --model mbert --max-train-samples 100 --max-eval-samples 30 --epochs 1
```

## 5. Zero-shot & Few-shot Prompting với 2 mô hình LLM

Copy `.env.example` thành `.env` và điền API key nếu sử dụng API (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`).

**Ví dụ LLM 1 — Gemini 2.5 Flash (API):**
```powershell
python -m src.prompt_llm --provider gemini --model-name gemini-2.5-flash --mode zero-shot --eval-split private_test --sleep 4.0
python -m src.prompt_llm --provider gemini --model-name gemini-2.5-flash --mode few-shot --num-shots 4 --eval-split private_test --sleep 4.0
```

**Ví dụ LLM 2 — OpenAI-compatible (OpenAI / Groq / OpenRouter / Ollama) hoặc HuggingFace local:**
```powershell
# Dùng HuggingFace trên GPU Colab (ví dụ Qwen2.5-3B-Instruct):
python -m src.prompt_llm --provider huggingface --model-name Qwen/Qwen2.5-3B-Instruct --mode zero-shot --eval-split private_test
python -m src.prompt_llm --provider huggingface --model-name Qwen/Qwen2.5-3B-Instruct --mode few-shot --num-shots 4 --eval-split private_test

# Hoặc dùng OpenAI / Groq / OpenRouter:
python -m src.prompt_llm --provider openai_compatible --model-name llama-3.3-70b-versatile --base-url https://api.groq.com/openai/v1 --mode zero-shot --eval-split private_test
```

> `prompt_llm.py` có hỗ trợ tự động lưu checkpoint mỗi 20 câu và **resume** nếu chạy bị gián đoạn.

## 6. Đánh giá độc lập & Tổng hợp bảng kết quả

Chạy script đánh giá chuẩn SQuAD 2.0 (`evaluate-v2.0.py`):

```powershell
python scripts/evaluate-v2.0.py data/private_test.json outputs/finetune/mbert/predictions_private_test.json --na-prob-file outputs/finetune/mbert/na_probs_private_test.json
```

Tổng hợp toàn bộ kết quả Fine-tuning & Prompting ra bảng Markdown + CSV đúng format đề bài:

```powershell
python -m src.summarize_results --split private_test
```

## 7. Checklist nộp bài (theo đề Lab 3)

- [ ] Huấn luyện trên `train`, `dev` và đánh giá trên `private_test` với độ đo **EM** và **F1-score**
- [ ] Đủ 4 mô hình Fine-tuning: `mBERT`, `XLM-R`, `PhoBERT`, `ViCLSR`
- [ ] Đủ Zero-shot và Few-shot prompting với 2 mô hình LLM tự chọn
- [ ] Đặt tên file báo cáo đúng quy định: `BTTH3_MSSV.pdf`
- [ ] Kèm link Google Drive chứa mã nguồn & kết quả project khi nộp trên Moodle
