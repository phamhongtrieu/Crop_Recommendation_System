# Hệ thống khuyến nghị cây trồng (Crop Recommendation System)

Đồ án Học máy dự đoán loại cây trồng từ 7 đặc trưng nông nghiệp và khí hậu:
`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.

Dataset gồm **2.200 mẫu, 22 loại cây**, mỗi loại 100 mẫu. Dữ liệu được chia có
phân tầng theo nhãn: **1.760 mẫu train và 440 mẫu test**, `random_state=42`.

Hiện đã huấn luyện **Logistic Regression, Decision Tree, KNN, SVM và Random Forest**.
Backend hiện sử dụng **Random Forest** tại
`models/random_forest/model.joblib`.

## Cấu trúc thư mục

```text
data/
  raw/Crop_recommendation.csv        # Dataset gốc
  processed/                        # X_train, X_test, y_train, y_test (CSV)
notebooks/
  01_exploratory_data_analysis.ipynb
  02_data_preprocessing.ipynb
models/
  common.py                         # Đọc dữ liệu, thời gian và phiên bản thư viện
  reporting.py                      # Tổng hợp kết quả đánh giá thành Excel
  model_evaluation_results.xlsx     # Báo cáo chung cho các mô hình đã đánh giá
  logistic_regression/
    train.py
    evaluate.ipynb
    export_excel.py
    model.joblib
    training_results.joblib
    model_metadata.json
    evaluation_results.json
  decision_tree/
    train.py
    evaluate.ipynb
    export_excel.py
    model.joblib
    training_results.joblib
    model_metadata.json
    evaluation_results.json
    best_decision_tree.png
    best_decision_tree.svg
  knn/
    train.py
    evaluate.ipynb
    export_excel.py
    model.joblib
    training_results.joblib
    model_metadata.json
    evaluation_results.json
  svm/
    train.py
    evaluate.ipynb
    export_excel.py
    model.joblib
    training_results.joblib
    model_metadata.json
    evaluation_results.json
  random_forest/
    train.py
    evaluate.ipynb
    export_excel.py
    model.joblib
    training_results.joblib
    model_metadata.json
    evaluation_results.json
    feature_importance.csv
    feature_importance.png
    feature_importance.svg
src/
  input_config.py                   # Min/Max từ CSV raw, dùng chung cho Frontend/Backend
  preprocessing.py                  # Làm sạch và chia dữ liệu
  download_data.py                   # Tải dataset
  test_model.py                      # Kiểm tra Logistic Regression, checkpoint và Excel
backend/                            # REST API FastAPI
frontend/                           # Giao diện Streamlit
tests/                              # Kiểm tra Backend
```

## Cài đặt

Chạy các lệnh từ **thư mục gốc dự án**, nơi có README này. Nếu đã có môi trường
`.venv` đang hoạt động, kích hoạt môi trường đó:

```powershell
.\.venv\Scripts\Activate.ps1
```

Trên máy mới, dùng **Python 3.12.9** để khớp metadata của các mô hình. Chỉ tạo
môi trường khi đường dẫn `.venv` chưa tồn tại:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Cài dependencies khi thiết lập môi trường:

```powershell
python -m pip install -r requirements-artifact.txt
python -m pip check
```

Nếu PowerShell chặn activation, thay `python` bằng `.\.venv\Scripts\python.exe`
trong các lệnh. Linux/macOS dùng `source .venv/bin/activate`.

Các phiên bản được ghi trong metadata của các mô hình:

| Thành phần | Phiên bản |
| --- | --- |
| Python | 3.12.9 |
| scikit-learn | 1.9.0 |
| NumPy | 2.5.2 |
| pandas | 3.0.5 |
| Joblib | 1.5.3 |

`requirements-artifact.txt` ghim bốn thư viện ML trên và bao gồm
`requirements.txt`. File requirements chung dùng dependencies Backend/Frontend,
đồng thời bổ sung notebook, biểu đồ, Excel và công cụ tải dataset. Đây chưa phải
lockfile đầy đủ; quy trình cài mới toàn bộ môi trường chưa được xác minh.

## Chạy ứng dụng

Backend nạp `models/random_forest/model.joblib` một lần khi khởi động. Nếu dùng model
được bàn giao, có thể chạy ứng dụng ngay mà không cần train lại.

Trên Windows, nhấp đúp `run_app.bat` ở thư mục gốc để mở Backend và Frontend
trong hai cửa sổ riêng, dùng Python từ `.venv` có sẵn. Hoặc chạy từ PowerShell:

```powershell
.\run_app.bat
```

File chờ hai dịch vụ sẵn sàng rồi tự mở <http://localhost:8501> trong trình
duyệt; nếu dịch vụ đã chạy thì dùng lại. Cửa sổ khởi chạy giữ thông báo để
đọc lỗi nếu có. Nhấn `Ctrl+C` trong từng cửa sổ dịch vụ để dừng.
Nhấp đúp file bằng File Explorer của Windows; trong VS Code, mở Terminal
và chạy `.\run_app.bat`. Nếu muốn chạy riêng từng dịch vụ, dùng các lệnh dưới đây.

Terminal 1, tại thư mục gốc và trong môi trường đã kích hoạt:

```powershell
python -m uvicorn backend.app:app --reload --port 8000
```

Terminal 2, tại cùng thư mục gốc:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

- Giao diện: <http://localhost:8501>.
- Tài liệu API: <http://127.0.0.1:8000/docs>.
- Trạng thái model: <http://127.0.0.1:8000/health>.

Khi model nạp được, `/health` trả `{"status":"ok","model_loaded":true}`.
Nếu model thiếu hoặc không nạp được, `model_loaded` là `false` và `/predict`
trả HTTP 503 với đầu vào hợp lệ. Khởi động lại Backend sau khi thay model.

URL Backend mặc định trên Frontend là `http://127.0.0.1:8000`. Nút Random chỉ
điền dữ liệu mẫu; nhấn **Dự đoán** để gửi yêu cầu tới API.
Giao diện tập trung vào form và kết quả, không có sidebar cấu hình. Khi cần đổi
địa chỉ Backend, đặt biến môi trường `CROP_API_URL` trước khi chạy Frontend.

## Đầu vào và kết quả API

`POST /predict` nhận đúng bảy trường số JSON sau. Hai đầu khoảng đều được chấp
nhận; trường thừa, chuỗi số, boolean, null, NaN và Infinity bị từ chối với HTTP 422.

| Input | Min | Max | Step |
| --- | ---: | ---: | ---: |
| Nitrogen (N) | 0 | 140 | 1 |
| Phosphorus (P) | 5 | 145 | 1 |
| Potassium (K) | 5 | 205 | 1 |
| Temperature (°C) | 8.825674745 | 43.67549305 | 0.01 |
| Humidity (%) | 14.25803981 | 99.98187601 | 0.01 |
| pH | 3.504752314 | 9.93509073 | 0.01 |
| Rainfall (mm) | 20.21126747 | 298.5601175 | 0.01 |

Mỗi ô nhập có slider bên dưới và hiển thị khoảng giá trị cho phép. Ô nhập số và
slider đồng bộ hai chiều; thay đổi giá trị sẽ xóa kết quả dự đoán cũ.
Giá trị ngoài khoảng hoặc không hữu hạn sẽ được báo lỗi và chặn nút **Dự đoán**.
`Step` là bước tăng/giảm của ô số và slider. Min/Max được chấp nhận ở cả hai đầu
và được kiểm tra tại Frontend lẫn Backend. Random chỉ chọn dòng CSV nằm trong
range hiện tại, giữ nguyên các giá trị của dòng được chọn.
Min/Max được tính trực tiếp từ toàn bộ `data/raw/Crop_recommendation.csv` bằng
`src/input_config.py`, giữ nguyên độ chính xác của CSV và dùng chung cho Frontend/Backend.
CSV raw cần có khi khởi động ứng dụng; khởi động lại sau khi thay dữ liệu raw.

Đây là phạm vi quan sát trong dữ liệu raw. Đơn vị N/P/K và chu kỳ tổng hợp rainfall chưa được
xác minh từ nguồn dataset; Frontend gửi nguyên giá trị đầu vào.

Ví dụ gọi API bằng PowerShell, sau khi Backend đã chạy:

```powershell
$body = @{
    N = 90; P = 42; K = 43; temperature = 20.87974371
    humidity = 82.00274423; ph = 6.502985292; rainfall = 202.9355362
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

Mẫu này được Random Forest hiện tại dự đoán là `rice`. Kết quả gồm
`recommended_crop` và `top_3`, mỗi phần tử có `crop` và `probability`.
Backend truyền 7 đặc trưng gốc vào Random Forest. Giao diện hiển thị điểm lấy từ
`probability` với nhãn **Xác suất dự đoán**,
dưới dạng phần trăm cho cây được đề xuất và Top 3. Giá trị lấy trực tiếp từ
`predict_proba`, không chuẩn hóa riêng tổng Top 3 và không phải tỷ lệ đảm bảo
cây trồng sẽ phát triển tốt. Chú thích trên giao diện: “Giá trị do mô hình ước lượng,
không phải tỷ lệ trồng thành công.” Trường JSON `probability` vẫn giữ nguyên.

## Chuẩn bị dữ liệu

Dữ liệu gốc và bốn CSV processed đã có trong dự án. Nếu cần tải lại dataset:

```powershell
python -m src.download_data
```

Chạy các cell trong [02_data_preprocessing.ipynb](notebooks/02_data_preprocessing.ipynb)
để làm sạch và tạo `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` trong
`data/processed/`. Notebook dùng `clean_data` và `split_data` từ
`src/preprocessing.py`, chia có phân tầng 80/20 và giữ nguyên thang đo đặc trưng.
Các bước tải lại và lưu CSV có thể ghi đè dữ liệu hiện có.

## Huấn luyện và đánh giá

Các thuật toán dùng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
và GridSearchCV với hai chỉ số Accuracy, F1-macro. Siêu tham số được chọn theo
**F1-macro validation trung bình** (`refit="f1_macro"`), sau đó mô hình tốt nhất
được fit lại trên toàn bộ train. Tập test chỉ dùng để đánh giá cuối cùng.

### Logistic Regression

Sử dụng **hồi quy logistic đa lớp (Multinomial Logistic Regression)** để phân loại
22 loại cây. Mô hình dùng hàm softmax để tính xác suất của từng lớp.

Chạy từ thư mục gốc:

```powershell
python -m models.logistic_regression.train
```

Script dùng `Pipeline(StandardScaler, LogisticRegression)` với `solver="lbfgs"`,
`max_iter=5000`, `random_state=42`. StandardScaler được fit riêng trên train của
từng fold. Lưới tham số: `model__C = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`.

Sau khi train, mở [evaluate.ipynb của Logistic Regression](models/logistic_regression/evaluate.ipynb),
chọn kernel Python của môi trường dự án và chạy **Run All**. Notebook hiển thị
siêu tham số tốt nhất, bảng tổng hợp, toàn bộ kết quả GridSearch và lưu JSON cùng
metadata.

### Decision Tree

```powershell
python -m models.decision_tree.train
```

DecisionTreeClassifier dùng `random_state=42` và nhận đặc trưng gốc.
Lưới tham số hiện tại gồm **8 tổ hợp**:

```python
param_grid = {
    "criterion": ["entropy"],
    "max_depth": [8, 12],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 3],
}
```

Sau khi train, chạy **Run All** trong
[evaluate.ipynb của Decision Tree](models/decision_tree/evaluate.ipynb).
Phần 6 vẽ toàn bộ cây có siêu tham số tốt nhất và lưu
[PNG](models/decision_tree/best_decision_tree.png) cùng
[SVG](models/decision_tree/best_decision_tree.svg). Mở SVG để phóng to từng nút.

### KNN

```powershell
python -m models.knn.train
```

KNN dùng `Pipeline(StandardScaler, KNeighborsClassifier)`. StandardScaler được
fit riêng trên train của từng fold; pipeline đã lưu nhận đặc trưng gốc và tự
chuẩn hóa khi dự đoán. Lưới tham số gồm **16 tổ hợp**, tương ứng **80 lượt fit CV**:

```python
param_grid = {
    "knn__n_neighbors": [3, 5, 11, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],
}
```

`p=1` dùng khoảng cách Manhattan, `p=2` dùng khoảng cách Euclidean.
Sau khi train, chạy **Run All** trong
[evaluate.ipynb của KNN](models/knn/evaluate.ipynb) để xem siêu tham số tốt nhất,
bảng tổng hợp, toàn bộ kết quả GridSearch và lưu metadata cùng kết quả JSON.

### SVM

```powershell
python -m models.svm.train
```

SVM dùng `Pipeline(StandardScaler, SVC(kernel="rbf"))`. StandardScaler được
fit riêng trên train của từng fold; pipeline đã lưu nhận đặc trưng gốc và tự
chuẩn hóa khi dự đoán. Lưới tham số gồm **16 tổ hợp**, tương ứng **80 lượt fit CV**:

```python
param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
}
```

Sau khi train, chạy **Run All** trong
[evaluate.ipynb của SVM](models/svm/evaluate.ipynb) để xem siêu tham số tốt nhất,
bảng tổng hợp, toàn bộ kết quả GridSearch và lưu metadata cùng kết quả JSON.

### Random Forest

```powershell
python -m models.random_forest.train
```

RandomForestClassifier dùng `random_state=42`, nhận đặc trưng gốc và thử
**12 tổ hợp** tham số:

```python
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt"],
    "criterion": ["entropy"],
}
```

Sau khi train, chạy **Run All** trong
[evaluate.ipynb của Random Forest](models/random_forest/evaluate.ipynb).
Phần 6 có bảng và biểu đồ **Feature Importance**, lấy từ
`model.feature_importances_` của rừng tốt nhất đã fit trên tập train.
Độ quan trọng được tính bằng mức giảm độ hỗn tạp trung bình (MDI), có tổng bằng 1.
Cột `Std_across_trees` và thanh sai số thể hiện độ lệch chuẩn giữa các cây.

Kết quả được lưu thành [CSV](models/random_forest/feature_importance.csv),
[PNG](models/random_forest/feature_importance.png),
[SVG](models/random_forest/feature_importance.svg) và trong `evaluation_results.json`.

### Các file kết quả và báo cáo Excel

Mỗi thuật toán lưu kết quả trong thư mục riêng:

| File | Nội dung |
| --- | --- |
| `train.py` | Tìm siêu tham số, fit và lưu mô hình tốt nhất |
| `evaluate.ipynb` | Đánh giá mô hình, xem bảng kết quả và lưu JSON |
| `export_excel.py` | Tổng hợp các kết quả đã đánh giá vào Excel chung |
| `model.joblib` | Mô hình tốt nhất đã fit; Logistic Regression, KNN và SVM lưu cả scaler trong pipeline |
| `training_results.joblib` | Dictionary gồm `search` (GridSearchCV đã fit), `finished_at`, `versions` |
| `model_metadata.json` | Đặc trưng, nhãn, tham số, phiên bản thư viện và điểm CV/test |
| `evaluation_results.json` | Hai bảng `Tong_hop` và `GridSearch`; Random Forest lưu thêm Feature Importance |

Sau khi chạy notebook đánh giá, xuất báo cáo chung:

```powershell
python -m models.reporting
```

Các lệnh `python -m models.logistic_regression.export_excel`,
`python -m models.decision_tree.export_excel`,
`python -m models.knn.export_excel`,
`python -m models.svm.export_excel` và
`python -m models.random_forest.export_excel` đều xuất cùng báo cáo.
Kết quả nằm tại [models/model_evaluation_results.xlsx](models/model_evaluation_results.xlsx):

| Sheet | Nội dung |
| --- | --- |
| `Tong_hop` | Bảng 13 cột cho các mô hình; bên dưới là lý do chọn Random Forest để dự đoán |
| `Tieu_chi` | Giải thích các cột tổng hợp |
| `GridSearch` | Các cấu hình đã thử, điểm CV, độ lệch chuẩn và cột `Selected` |

Chỉ các thư mục có `evaluation_results.json` mới được tổng hợp. Chạy lại train
sẽ ghi đè model/checkpoint và xóa metadata cùng kết quả JSON cũ của thuật toán;
Decision Tree còn xóa hình cây cũ; Random Forest xóa bảng và hình Feature Importance cũ.
Sau đó cần chạy lại notebook và xuất Excel.
Đóng file Excel trước khi xuất báo cáo.
Phần lý do chọn mô hình được tạo lại mỗi lần xuất Excel từ các chỉ số đã lưu,
gồm kết quả CV/test, độ ổn định, khoảng cách train/validation và khả năng tích hợp.

### Kết quả đã lưu

Các chỉ số dưới đây lấy từ `model_metadata.json` của từng thuật toán:

| Mô hình | CV F1-macro | Test Accuracy | Test F1-macro |
| --- | ---: | ---: | ---: |
| Logistic Regression | 97,76% | 98,41% | 98,40% |
| Decision Tree | 98,17% | 98,64% | 98,62% |
| KNN | 97,54% | 98,18% | 98,17% |
| SVM | 98,46% | 99,09% | 99,09% |
| Random Forest | 99,43% | 99,55% | 99,55% |

Logistic Regression được chọn với `C=100`. Decision Tree được chọn với `criterion="entropy"`,
`max_depth=12`, `min_samples_split=10`, `min_samples_leaf=1`;
cây đã fit có độ sâu 11, 40 lá và 79 nút.
KNN được chọn với `knn__n_neighbors=5`, `knn__weights="distance"`, `knn__p=1`.
SVM được chọn với kernel RBF, `svc__C=1`, `svc__gamma=1`.
Random Forest được chọn với `n_estimators=100`, `max_depth=20`,
`min_samples_leaf=1`, `max_features="sqrt"`, `criterion="entropy"`.
Theo Feature Importance (MDI), ba đặc trưng có độ quan trọng cao nhất trong rừng
này là `humidity` (22,37%), `K` (19,40%) và `rainfall` (19,15%).
Điểm CV là điểm dùng trong tìm siêu tham số; điểm test là đánh giá holdout.

## Kiểm thử

Chạy toàn bộ kiểm thử Backend, Frontend và model:

```powershell
python -m pytest tests frontend/test_app.py src/test_model.py -q
```

Chỉ kiểm tra Logistic Regression, checkpoint và Excel:

```powershell
python -m pytest src/test_model.py -q
```

Các kiểm thử Logistic Regression cần có model, checkpoint, metadata, CSV processed và báo cáo
Excel tương ứng. `src/test_model.py` đối chiếu model đã lưu với checkpoint,
kiểm tra điểm test, xác suất và các bảng Excel. Kiểm thử không ghi đè các artifact đã lưu.
