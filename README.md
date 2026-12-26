# Phân tích cảm xúc đánh giá phim IMDb bằng Deep Learning

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Tiến%20độ-Khởi%20tạo-blue)

## 1. Giới thiệu

Đây là dự án bài tập lớn môn Deep Learning, tập trung vào bài toán phân tích cảm xúc (Sentiment Analysis) trên các đánh giá phim bằng tiếng Anh thuộc bộ dữ liệu IMDb.

Thay vì chỉ dựa vào sự xuất hiện của các từ tích cực hoặc tiêu cực, đề tài hướng đến việc sử dụng mạng nơ-ron hồi tiếp để học mối quan hệ giữa các từ trong câu và phân loại cảm xúc của toàn bộ đoạn đánh giá.

Mô hình chính được yêu cầu là LSTM kết hợp lớp Embedding và Linear. Bên cạnh đó, dự án sẽ thực nghiệm với GRU, Bidirectional LSTM và vector từ GloVe nhằm tìm hiểu sự khác biệt giữa các kiến trúc và phương pháp biểu diễn văn bản.

> **Trạng thái hiện tại:** Repository đang ở giai đoạn khởi tạo. Các notebook và module xử lý bài tập chưa được triển khai; chưa có mô hình huấn luyện hay kết quả thực nghiệm.

## 2. Thông tin đề tài

| Nội dung | Mô tả |
| --- | --- |
| Đề tài số | 03 |
| Bài toán | Phân loại nhị phân (Binary Classification) |
| Lĩnh vực | Xử lý ngôn ngữ tự nhiên (NLP) |
| Dữ liệu | IMDb Movie Reviews |
| Đầu vào | Văn bản đánh giá phim bằng tiếng Anh |
| Đầu ra | Tích cực (Positive – 1) hoặc tiêu cực (Negative – 0) |
| Mô hình chính | Embedding + LSTM + Linear |
| Mở rộng | GRU, BiLSTM và GloVe |

Ví dụ minh họa đầu vào và nhãn mong đợi (không phải dự đoán từ mô hình đã huấn luyện):

| Đánh giá phim | Nhãn mong đợi |
| --- | --- |
| This movie was absolutely amazing! | Positive |
| The movie was boring and disappointing. | Negative |

## 3. Mục tiêu

- Tìm hiểu quy trình xử lý dữ liệu văn bản trong Deep Learning.
- Xây dựng mô hình LSTM đáp ứng yêu cầu phân loại cảm xúc.
- Thực nghiệm và so sánh LSTM với GRU và Bidirectional LSTM.
- Khảo sát ảnh hưởng của vector từ được huấn luyện trước GloVe.
- Đánh giá kết quả bằng các chỉ số phân loại và phân tích những trường hợp dự đoán sai.

## 4. Bộ dữ liệu

Sử dụng [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) do Stanford cung cấp.

| Tập dữ liệu gốc | Số lượng |
| --- | ---: |
| Train – có nhãn | 25.000 |
| Test – có nhãn | 25.000 |
| Train – chưa có nhãn | 50.000 |
| Tổng số mẫu có nhãn | 50.000 |

Hai lớp tích cực và tiêu cực được phân bố cân bằng trong các tập có nhãn. Dữ liệu chưa có nhãn không bắt buộc sử dụng.

Dự kiến giữ nguyên tập test chính thức và tách tập validation từ tập train. Tập test chỉ được sử dụng để đánh giá cuối cùng, tránh rò rỉ dữ liệu trong quá trình lựa chọn mô hình.

## Lưu trữ dữ liệu trên Google Drive

- [Thư mục dữ liệu DL-Coursework](https://drive.google.com/drive/folders/1ZkUZOs2apLfbBU3q2xM5ixrUrbVFYVuV)
- [IMDb — raw](https://drive.google.com/drive/folders/1bRik7_e3WRHEdgg3s8no6chmYvzZ71Of)
- [GloVe — embeddings](https://drive.google.com/drive/folders/1NHepTGOe3Is39KiTRMl0uGOF6qrX-558)

GitHub quản lý mã nguồn, notebook, báo cáo và cấu hình; Google Drive dành cho dữ liệu và trọng số dung lượng lớn. Các thư mục Drive đã được khởi tạo, nhưng hai file nén cần được tải lên từ máy thực nghiệm. Quyền truy cập Drive do chủ sở hữu cấp khi nộp bài.

Sau khi tải file từ Drive, đặt `aclImdb_v1.tar.gz` vào `data/raw/` và `glove.6B.zip` vào `data/embeddings/`, rồi chạy:

```powershell
py -3.12 scripts/download_data.py --glove
```

Không cần commit các file dữ liệu lên GitHub. Giữ nguyên cấu hình .gitignore.

## 5. Quy trình thực hiện dự kiến

```mermaid
flowchart TD
    A[Dữ liệu IMDb] --> B[Khám phá dữ liệu]
    B --> C[Tiền xử lý văn bản]
    C --> D[Biểu diễn từ]
    D --> E[LSTM]
    D --> F[GRU]
    D --> G[Bidirectional LSTM]
    E --> H[Huấn luyện và đánh giá]
    F --> H
    G --> H
    H --> I[So sánh kết quả và báo cáo]
```

| Giai đoạn | Nội dung cần thực hiện |
| --- | --- |
| Khám phá dữ liệu | Kiểm tra nhãn, độ dài văn bản và đặc điểm dữ liệu |
| Tiền xử lý | Chuẩn bị văn bản, bộ từ vựng và chuỗi đầu vào |
| Mô hình cơ sở | Xây dựng Embedding + LSTM + Linear |
| Mở rộng | Thực nghiệm GRU, BiLSTM và GloVe |
| Đánh giá | So sánh chỉ số, thời gian huấn luyện và lỗi dự đoán |
| Báo cáo | Tổng hợp phương pháp, kết quả thực tế và nhận xét |

## 6. Cấu trúc repository

```text
DL-Coursework/
├── data/
│   ├── raw/
│   ├── processed/
│   └── embeddings/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_LSTM.ipynb
│   ├── 04_GRU.ipynb
│   ├── 05_BiLSTM.ipynb
│   ├── 06_GloVe_Experiments.ipynb
│   └── 07_Model_Comparison.ipynb
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
├── scripts/
│   └── download_data.py
├── configs/
├── checkpoints/
├── results/
│   ├── figures/
│   └── metrics/
├── app/
├── report/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

| Thư mục | Vai trò |
| --- | --- |
| `data/` | Lưu dữ liệu gốc, dữ liệu đã xử lý và vector từ |
| `notebooks/` | Thực hiện từng giai đoạn của bài tập |
| `src/` | Chứa các module Python dùng chung |
| `scripts/` | Công cụ hỗ trợ tải dữ liệu |
| `configs/` | Lưu cấu hình thực nghiệm |
| `checkpoints/` | Lưu trọng số mô hình |
| `results/` | Lưu biểu đồ và chỉ số đánh giá |
| `app/` | Dành cho ứng dụng minh họa nếu triển khai thêm |
| `report/` | Tài liệu và khung báo cáo |

## 7. Công nghệ sử dụng

| Công nghệ | Mục đích |
| --- | --- |
| Python | Ngôn ngữ lập trình |
| PyTorch | Xây dựng và huấn luyện mô hình |
| NumPy, Pandas | Xử lý dữ liệu |
| NLTK | Hỗ trợ xử lý ngôn ngữ tự nhiên |
| Scikit-learn | Đánh giá mô hình |
| Matplotlib, Seaborn | Trực quan hóa |
| Jupyter, IPykernel | Môi trường thực nghiệm |

## 8. Cài đặt và chuẩn bị dữ liệu

Hướng dẫn dưới đây sử dụng Windows PowerShell. Cần có Git, Python 3.12 (khuyến nghị), kết nối Internet và đủ dung lượng lưu trữ.

### Bước 1: Tải mã nguồn

```powershell
git clone https://github.com/HoangThongTom/DL-Coursework.git
cd DL-Coursework
```

### Bước 2: Tạo môi trường ảo

```powershell
py -3.12 -m venv .venv
```

### Bước 3: Cài đặt thư viện

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Bước 4: Tải bộ dữ liệu IMDb

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
```

Script tải và giải nén dữ liệu vào `data/raw/aclImdb/`. Cấu trúc dữ liệu chính sau khi giải nén:

```text
aclImdb/
├── train/
│   ├── pos/
│   ├── neg/
│   └── unsup/
└── test/
    ├── pos/
    └── neg/
```

### Bước 5: Tải GloVe (khi thực hiện phần mở rộng)

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py --glove
```

Vector từ GloVe được lưu tại `data/embeddings/`. Không cần tải phần này ngay khi bắt đầu nếu chỉ thực hiện mô hình LSTM cơ sở.

### Bước 6: Mở notebook

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Có thể mở trực tiếp notebook trong VS Code và chọn Python interpreter thuộc môi trường `.venv`. Bắt đầu từ `01_EDA.ipynb` rồi tiếp tục theo thứ tự. Các notebook hiện chỉ là khung trống để thực hiện bài tập.

> Dữ liệu tải về và trọng số mô hình được lưu cục bộ, không đưa lên GitHub. Việc cài đặt thư viện và tải dữ liệu cần được thực hiện trên máy chạy dự án.

## 9. Kế hoạch thực nghiệm

| Mã | Kiến trúc | Phương pháp biểu diễn từ |
| --- | --- | --- |
| EXP-01 | LSTM | Embedding học trong quá trình huấn luyện |
| EXP-02 | GRU | Embedding học trong quá trình huấn luyện |
| EXP-03 | BiLSTM | Embedding học trong quá trình huấn luyện |
| EXP-04 | LSTM | GloVe |
| EXP-05 | GRU | GloVe |
| EXP-06 | BiLSTM | GloVe |

Đây là kế hoạch so sánh đề xuất, có thể điều chỉnh theo thời gian và tài nguyên tính toán. Các thực nghiệm nên sử dụng cùng cách chia dữ liệu để kết quả có thể so sánh được.

Các chỉ số dự kiến gồm Accuracy, Precision, Recall, F1-score, ROC-AUC và thời gian huấn luyện. Kết quả sẽ được bổ sung sau khi thực nghiệm thực tế; chưa có cơ sở để kết luận mô hình nào tốt nhất.

## 10. Tiến độ thực hiện

- [x] Khởi tạo cấu trúc dự án.
- [x] Khai báo các thư viện cần thiết.
- [x] Chuẩn bị script tải dữ liệu.
- [x] Chuẩn bị khung báo cáo.
- [ ] Cài đặt môi trường và tải dữ liệu trên máy thực nghiệm.
- [ ] Khám phá và tiền xử lý dữ liệu.
- [ ] Xây dựng, huấn luyện và đánh giá LSTM.
- [ ] Thực nghiệm GRU và Bidirectional LSTM.
- [ ] Thực nghiệm với GloVe.
- [ ] So sánh mô hình và phân tích kết quả.
- [ ] Hoàn thiện báo cáo.

## 11. Tài liệu tham khảo

- [IMDb Large Movie Review Dataset – Stanford](https://ai.stanford.edu/~amaas/data/sentiment/)
- [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/)
- [Tài liệu PyTorch](https://docs.pytorch.org/)
- [Tài liệu Scikit-learn](https://scikit-learn.org/stable/)

---

Dự án phục vụ mục đích học tập và thực hành môn Deep Learning.
