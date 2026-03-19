## Project Title: Fromzero - AUTOSCALING ANALYSIS

Dự án tập trung vào việc phân tích dữ liệu log NASA và xây dựng hệ thống dự báo nhằm tối ưu hóa việc tự động điều chỉnh quy mô (Autoscaling) dựa trên các mô hình Machine Learning (Prophet, XGBoost).

---

## Prerequisites

* **Python Version:** 3.12.7
* **RAM tối thiểu:** 8GB
* **Docker:** Không yêu cầu.

---

## Installation

**Cài đặt các thư viện cần thiết:**
Mở terminal tại thư mục gốc của dự án và chạy:

```bash
pip install -r requirements.txt

```

---

## How to Run 
Vui lòng thực hiện theo đúng thứ tự 3 bước sau:

### Bước 1: Tiền xử lý dữ liệu

Mở và chạy các file Notebook trong thư mục `preprocessing_data` theo thứ tự:

1. Chạy `transform_to_csv.ipynb`: Chuyển đổi dữ liệu log thô sang CSV.
2. Chạy `feature_extract.ipynb`: Trích xuất các đặc trưng quan trọng.
*(Lưu ý: File `label_scale_test.ipynb` là file thử nghiệm tối ưu, có thể bỏ qua).*

### Bước 2: Huấn luyện và Lưu Model

Di chuyển vào thư mục `model/` để huấn luyện các mô hình dự báo:

* Chạy các file `Prophet_...ipynb` hoặc `XGBoost_...ipynb` để tạo và lưu model vào thư mục `result_model`.
* Chạy `thresholds.ipynb` để thiết lập các ngưỡng kích hoạt.

### Bước 3: Khởi chạy API và Dashboard

Cần mở 2 terminal song song để chạy cả hai thành phần:

* **Chạy API:** ```bash
cd api
uvicorn api:app --reload
```
*API sẽ chạy tại: [http://127.0.0.1:8000](http://127.0.0.1:8000)*


```


* **Chạy Dashboard:** ```bash
cd dashboard
streamlit run app.py
```
*Truy cập giao diện tại: http://localhost:8501*


```



> **LƯU Ý DỮ LIỆU:** Trên giao diện Dashboard, chỉ được phép nhập khung thời gian trong khoảng:
> **1995-08-23 00:00:00** đến **1995-08-31 23:59:53**

---

## Cấu trúc thư mục (Project Structure)

```text
code_v2/
├── api/                # Chứa api.py (Xử lý logic & Recommendation)
├── dashboard/          # Chứa app.py (Giao diện Streamlit)
├── data/               # Chứa dữ liệu thô (raw) và sạch (clean)
├── img_res/            # Kết quả trực quan hóa
├── model/              # Lưu Notebook huấn luyện & kết quả model (.pkl/.json)
├── preprocessing_data/ # Các bước xử lý dữ liệu đầu vào
└── README.md           # Hướng dẫn sử dụng

```

