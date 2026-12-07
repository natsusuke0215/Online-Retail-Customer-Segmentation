# Ma trận Khuyến nghị Mô hình Phân khúc Khách hàng Online Retail (Nhóm 29)

Tài liệu này tổng hợp định lượng và khuyến nghị vận hành dựa trên kết quả kiểm định thống nhất trên hai mốc thời gian không chồng lấn:
- **Development (`N = 2.716`)**: giao dịch quá khứ trước `2011-06-01`, theo dõi 90 ngày `[2011-06-01, 2011-08-30)`.
- **Final (`N = 3.314`)**: giao dịch quá khứ trước `2011-09-01`, theo dõi 90 ngày `[2011-09-01, 2011-11-30)`.

> **Lưu ý phương pháp luận:** Mọi phép đo doanh thu và tỷ lệ mua lại trong 90 ngày đều là **quan sát out-of-time** theo hợp đồng `docs/temporal_handoff.md`, **không phải** causal uplift hay ROI thực nghiệm từ chiến dịch can thiệp.

---

## 1. Bảng Tổng hợp 4 Trục Đánh giá (Giai đoạn Final, `N = 3.314`)

| Trục / Tiêu chí | K-Means (`k=4`, `k-means++`, `n_init=20`) | Agglomerative (`k=4`, `Ward`, `euclidean`) | DBSCAN (`eps=0.45`, `min_samples=8`) | GMM (`k=4`, `full`, `n_init=10`, `reg_covar=1e-6`) | Baseline (`top_monetary` / `rfm_score`) |
| --- | --- | --- | --- | --- | --- |
| **1. Runtime & Khả năng mở rộng** | **0.1841s** (`0.2435s` Dev); $O(N \cdot k \cdot I)$; hỗ trợ `.predict()` trực tiếp cho khách mới | **0.1560s** (`0.0938s` Dev); $O(N^2)$ bộ nhớ cho Ward; **không có `.predict()` chuẩn** ngoài mẫu | **0.0338s** (`0.0266s` Dev); $O(N \log N)$ nếu dùng KD-Tree; **không có `.predict()` chuẩn** ngoài mẫu | **0.9590s** (`0.5886s` Dev); EM đa khởi tạo `n_init=10`; hỗ trợ `.predict()` & `.predict_proba()` | Xếp hạng $O(N \log N)$, không cần huấn luyện |
| **2a. Hình học Nội tại — Development** | **Sil=0.3544** · **DBI=1.0197** · **CHI=1972.8** | Sil=0.3089 · DBI=1.0440 · CHI=1656.8 | Sil=0.2243 · DBI=1.4610 · CHI=1422.8 *(3 cụm + 130 noise = 4.79%)* | Sil=0.1906 · DBI=1.7908 · CHI=1181.1 *(BIC=-2,885.6)* | — |
| **2b. Hình học Nội tại — Final** | **Sil=0.3620** · **DBI=0.9909** · **CHI=2558.3** | Sil=0.3337 · DBI=1.0733 · CHI=2118.7 | Sil=0.1586 · DBI=1.3000 · CHI=1205.6 *(4 cụm + 126 noise = 3.80%)* | Sil=0.1793 · DBI=1.6611 · CHI=1589.4 *(BIC=-75.71)* | — |
| **3a. Dự báo 90 ngày (Top-15%, `n=407`) — Dev** | **Mua lại: 88.70%** · **DT: 65.84%** (`£1,007,611`) | Mua lại: 85.01% · DT: 65.05% (`£995,499`) | Mặc định: 87.22% / **30.05%** · *VIP-Aware:* 87.96% / **64.58%** | Mua lại: 88.45% · DT: 63.67% (`£974,330`) | `top_monetary`: 83.05% / **66.41%**<br>`rfm_score`: **90.17%** / 64.11% |
| **3b. Dự báo 90 ngày (Top-15%, `n=497`) — Final** | Mua lại: **92.35%** · DT: **60.60%** (`£1,511,853`) | Mua lại: 88.33% · DT: **61.94%** (`£1,545,301`) | Mặc định: 89.94% / **30.67%** · *VIP-Aware:* 90.54% / **62.13%** | Mua lại: **92.56%** · DT: **60.80%** (`£1,516,942`) | `top_monetary`: 88.33% / **62.79%**<br>`rfm_score`: **92.96%** / 60.36% |
| **4. Độ nhạy tiền xử lý (ARI trên Final)** | `RobustScaler`: **0.9507**<br>Giữ trùng: **0.9990**<br>Giữ mã phí: **0.9828** | `RobustScaler`: **0.4475**<br>Giữ trùng: **0.7394**<br>Giữ mã phí: **0.6890** | `RobustScaler`: **0.0381** *(sụp còn 1 cụm)*<br>Giữ trùng: **0.9989** · Mã phí: **0.9869** | `RobustScaler`: **0.9855**<br>Giữ trùng: **1.0000**<br>Giữ mã phí: **0.9796** | Phụ thuộc thứ tự đơn/tổng chi tiêu |

---

## 2. Kết quả Kiểm định Bootstrap 95% CI (`1.000` lần lấy mẫu có hoàn lại — Final, `N = 3.314`)

Nguồn: `reports/temporal/final/bootstrap_ci_comparison.csv` và `reports/figures/bootstrap_ci_and_sensitivity.png`.

| So sánh (Mô hình Top-15% − Baseline Top-15%) | Δ Tỷ lệ mua lại (pp) | 95% CI Mua lại (pp) | Ý nghĩa? | Δ Tỷ trọng Doanh thu 90d (pp) | 95% CI Doanh thu (pp) | Ý nghĩa? |
| --- | ---: | --- | :---: | ---: | --- | :---: |
| `kmeans` vs `top_monetary` | **+4.02** | `[+1.21, +6.44]` | **Có** | **-2.19** | `[-3.14, -0.74]` | **Có** |
| `kmeans` vs `rfm_score` | -0.60 | `[-2.62, +1.01]` | Không | +0.24 | `[-0.57, +1.36]` | Không |
| `agglomerative` vs `top_monetary` | 0.00 | `[-1.01, +1.61]` | Không | -0.85 | `[-1.30, +0.38]` | Không |
| `agglomerative` vs `rfm_score` | **-4.63** | `[-6.84, -1.01]` | **Có** | **+1.58** | `[+0.21, +3.11]` | **Có** |
| `dbscan` (mặc định) vs `top_monetary` | +1.61 | `[-1.01, +3.42]` | Không | **-32.12** | `[-42.78, -20.33]` | **Có** |
| `dbscan_vip_aware` vs `top_monetary` | **+2.21** | `[+0.40, +4.43]` | **Có** | -0.66 | `[-1.86, +0.32]` | Không |
| `dbscan_vip_aware` vs `rfm_score` | -2.41 | `[-4.43, +0.40]` | Không | **+1.76** | `[+0.22, +2.78]` | **Có** |
| `gmm` vs `top_monetary` | **+4.23** | `[+1.20, +6.84]` | **Có** | **-1.98** | `[-3.29, -0.79]` | **Có** |
| `gmm` vs `rfm_score` | -0.40 | `[-2.82, +1.81]` | Không | +0.44 | `[-1.00, +1.58]` | Không |

### Rút ra thống kê cốt lõi:
1. **Đánh đổi Tần suất giữ chân vs Giá trị đơn sỉ (Repurchase vs Revenue):** K-Means và GMM đạt tỷ lệ mua lại 90 ngày cao hơn có ý nghĩa thống kê **+4.02 pp** và **+4.23 pp** so với `top_monetary`, vì không bị kéo lệch bởi khách sỉ mua một lần giá trị rất lớn rồi rời bỏ; đổi lại `top_monetary` nắm giữ nhiều hơn khoảng **2 pp** doanh thu thuần 90 ngày từ các đơn sỉ đơn lẻ đó.
2. **Giá trị gia tăng của Clustering so với Heuristic đơn giản:** Ở bài toán chọn Top-15% ngân sách thuần túy, K-Means/GMM bám sát `rfm_score` (khác biệt doanh thu chỉ `+0.24` đến `+0.44 pp`, không khác biệt thống kê) **nhưng** cung cấp thêm cấu trúc chân dung 4 phân khúc hành vi phục vụ thiết kế thông điệp CRM riêng biệt. Trong khi đó, `agglomerative` vượt trội `rfm_score` **+1.58 pp** doanh thu (`p < 0.05`) nhờ tách cực sắc cụm Champion lõi (`n=275`, 8.3% dân số nhưng tạo **52.40%** doanh thu 90 ngày).
3. **Tầm quan trọng sống còn của hậu xử lý Noise cho DBSCAN:** Luật mặc định xếp `Noise = -1` cuối cùng làm DBSCAN đánh rơi **-32.12 pp** doanh thu 90 ngày (`[ -42.78, -20.33 ]`) vì 126 khách hàng nhiễu mật độ thưa tại Final đóng góp tới **36.50%** tổng doanh thu 90 ngày (`£7,226.30`/khách). Cơ chế `dbscan_vip_aware` (chỉ tách `Monetary ≥ P90 & Frequency ≥ 5` quá khứ) khắc phục hoàn toàn thất thoát này, đưa doanh thu về **62.13%** (ngang `top_monetary` không khác biệt thống kê, và vượt `rfm_score` **+1.76 pp**).

---

## 3. Phân tích Độ nhạy & Đồng thuận Cấu trúc (ARI)

- **Đồng thuận chéo giữa 4 mô hình (Pairwise ARI trên Final):**
  - `dbscan` ↔ `gmm`: **ARI = 0.8221** (`0.8777` trên Dev) — cả hai mô hình cùng phát hiện mạnh cấu trúc dải phẳng rời rạc `Frequency = 1` (~1,352–1,379 khách), `Frequency = 2` (~640–652 khách) và vùng tần suất cao `F ≥ 3`.
  - `kmeans` ↔ `agglomerative`: **ARI = 0.6572** (`0.5927` trên Dev) — hai phương pháp dựa trên phương sai Euclid (Inertia / Ward) chia không gian lồi theo cả ba chiều `R, F, M` đồng thời.
- **Độ nhạy với bộ chuẩn hóa (`RobustScaler` vs `StandardScaler`):**
  - **GMM (`ARI = 0.9855` Final)** và **K-Means (`ARI = 0.9507` Final)** gần như bất biến khi đổi sang `RobustScaler`.
  - **Agglomerative (`ARI = 0.4475` Final)** biến động mạnh do cơ chế hợp nhất tham lam cục bộ ở cây phân cấp Ward.
  - **DBSCAN (`ARI = 0.0381` Final)** sụp đổ hoàn toàn thành **1 cụm duy nhất** nếu giữ nguyên bán kính `eps=0.45` sau khi đổi thang đo sang `RobustScaler` — minh chứng DBSCAN bắt buộc phải hiệu chỉnh lại `eps` theo k-distance mỗi khi thay đổi scaler.
- **Độ nhạy với dữ liệu trùng lặp (`+2,431` dòng / `+£11,760.37` Final) & mã phí phi hàng hóa (`+937` dòng / `+£80,558.82` Final):**
  - K-Means (`ARI = 0.983–0.999`), DBSCAN (`0.987–0.999`), và GMM (`0.980–1.000`) **ổn định rất cao** cả về nhãn lẫn doanh thu Top-15% (`|Δ DT| ≤ 0.49 pp`). Agglomerative nhạy hơn về ranh giới cụm (`ARI = 0.689–0.739`), nhưng chỉ tiêu doanh thu Top-15% chỉ xê dịch `-0.63` đến `-1.33 pp`.

---

## 4. Ma trận Khuyến nghị Triển khai theo Bài toán Nghiệp vụ

| Kịch bản / Mục tiêu Doanh nghiệp | Mô hình Khuyến nghị | Lý do kỹ thuật & định lượng | Rủi ro cần kiểm soát |
| --- | --- | --- | --- |
| **Hệ thống Phân khúc Cốt lõi / Production CRM tự động gán nhãn khách hàng mới** | **K-Means (`k=4`)** *(Khuyến nghị chính)* | Hình học tách biệt tốt nhất (`Sil=0.3620`, `DBI=0.9909`), tốc độ nhanh (`0.18s`), có `.predict()` trực tiếp theo tâm cụm, ổn định tuyệt đối trước mã phí/dòng trùng/scaler (`ARI ≥ 0.95` trên Final), đạt **92.35%** tỷ lệ mua lại và **60.60%** doanh thu Top-15%. | Giả định cụm lồi; có xu hướng gộp nhóm `F=1` mới mua lẫn với nhóm tần suất vừa nếu không tách theo `Recency`. |
| **Cá nhân hóa Mức độ Ưu tiên & Phát hiện Khách hàng Vùng Biên / Churn Risk** | **GMM (`k=4`, `full`, `n_init=10`)** | Cung cấp vector **xác suất hậu nghiệm mềm** `P(cluster | x)` và `entropy` giúp nhận diện khách chuyển pha trước khi rời bỏ; đạt tỷ lệ mua lại Top-15% cao nhất mô hình (**92.56%**), bất biến nhất với dữ liệu nhiễu/scaler (`ARI ≥ 0.98` trên Final). | Không tăng `k ≥ 5` với `covariance='full'` khi `Frequency` rời rạc vì sẽ tách dải phẳng `F=3` thành cụm vi mô; kiểm soát `reg_covar` và dùng `n_init ≥ 10`. |
| **Chiến dịch VIP Tier / Ngân sách Chăm sóc Siêu hẹp (< 10% khách)** | **Agglomerative (`Ward, k=4`)** | Phân rã rõ cấu trúc cây phân cấp ở nhiều mức `k`; cụm Champion (`n=275`, chiếm **8.30%**) gom **96.73%** người mua lại và tạo **52.40%** doanh thu 90 ngày (`£4,754`/khách), giúp vượt `rfm_score` **+1.58 pp** (`p < 0.05`) ở Top-15%. | Phức tạp $O(N^2)$ không mở rộng lên hàng trăm nghìn khách hàng; nhạy cảm với thay đổi scaler/làm sạch (`ARI=0.45–0.74`); cần gán lân cận nếu scoring khách mới. |
| **Kiểm toán Gian lận, Đơn Sỉ B2B Ngoại lệ & Tách Khách hàng Mua 1 Lần** | **DBSCAN (`eps=0.45, ms=8`) + `VIP-Aware`** | Là thuật toán **duy nhất** không ép điểm ngoại lệ vào cụm thường và tự động bóc tách rạch ròi các dải `F=1`, `F=2`, `F ≥ 3`; nhóm Noise (`3.80%`) giúp lộ diện đúng các khách B2B/VIP đặc thù (`£7,226`/khách). | **Tuyệt đối không** dùng luật xếp Noise cuối mặc định cho chăm sóc khách hàng (`-32.12 pp` doanh thu); luôn ghép bộ lọc `VIP-Aware` hoặc chạy k-distance lại khi đổi scaler. |
