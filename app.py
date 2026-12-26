import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Cấu hình trang Streamlit
st.set_page_config(
    page_title="Phân tích Chất lượng Không khí (2012–2024)",
    page_icon="🌫️",
    layout="wide",
)

NOTEBOOK_CITY_SUMMARY = pd.DataFrame(
    {
        "Aqi": [250.40, 249.35, 249.03, 247.32, 246.84],
        "Pm2.5": [106.04, 105.49, 104.83, 105.95, 104.74],
        "Pm10": [159.84, 160.60, 159.23, 160.45, 160.99],
        "No2": [52.51, 52.28, 52.92, 52.67, 52.32],
    },
    index=["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
)
NOTEBOOK_CITY_SUMMARY.index.name = "City"

NOTEBOOK_SEASON_SUMMARY = pd.DataFrame(
    {
        "Aqi": [250.71, 248.68, 247.73, 247.25],
        "Pm2.5": [104.48, 105.90, 105.35, 105.91],
        "Pm10": [159.08, 159.35, 160.90, 161.53],
    },
    index=["Thu", "Đông", "Xuân", "Hạ"],
)
NOTEBOOK_SEASON_SUMMARY.index.name = "Season"

NOTEBOOK_YEAR_TOP5 = pd.DataFrame(
    {
        "Aqi": [255.64, 254.92, 252.22, 249.95, 249.38],
        "Pm2.5": [105.99, 104.99, 105.97, 106.67, 104.77],
    },
    index=[2015, 2022, 2016, 2017, 2020],
)
NOTEBOOK_YEAR_TOP5.index.name = "Year"

NOTEBOOK_AQI_CAT = pd.Series(
    {
        "1. Tốt": 2433,
        "2. Trung bình": 2366,
        "3. Kém": 4780,
        "4. Xấu": 4773,
        "5. Nguy hại": 9393,
    },
    name="count",
)
NOTEBOOK_AQI_CAT.index.name = "Aqi Category"


def phan_loai_aqi(aqi):
    if aqi <= 50:
        return "1. Tốt"
    elif aqi <= 100:
        return "2. Trung bình"
    elif aqi <= 200:
        return "3. Kém"
    elif aqi <= 300:
        return "4. Xấu"
    else:
        return "5. Nguy hại"


def xac_dinh_mua(thang):
    if thang in [3, 4, 5]:
        return "Xuân"
    elif thang in [6, 7, 8]:
        return "Hạ"
    elif thang in [9, 10, 11]:
        return "Thu"
    else:
        return "Đông"


@st.cache_data
def load_dataset(uploaded_file=None):
    """Đọc dữ liệu từ file upload hoặc file Air_Quality_Data_2012_2024.csv theo đúng 3.ipynb."""
    df = None
    source_label = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        source_label = f"Uploaded: {uploaded_file.name}"
    else:
        try:
            df = pd.read_csv("Air_Quality_Data_2012_2024.csv")
            source_label = "File: Air_Quality_Data_2012_2024.csv"
        except FileNotFoundError:
            source_label = "Chế độ đối chiếu output 3.ipynb (chưa tìm thấy CSV)"

    if df is not None:
        df = df.copy()
        df["Aqi Category"] = df["Aqi"].apply(phan_loai_aqi)
        df["Date"] = pd.to_datetime(df["Date"])
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Season"] = df["Month"].apply(xac_dinh_mua)

    return df, source_label


def cleaning_metrics(df):
    """Tính các chỉ số kiểm tra & làm sạch dữ liệu đúng như cell 6 của 3.ipynb."""
    null_counts = df.isnull().sum()
    question_counts = (df.astype(str) == "?").sum()
    dup_all = int(df.duplicated().sum())
    dup_key = int(df.duplicated(subset=["Date", "City"]).sum())
    return null_counts, question_counts, dup_all, dup_key


# Sidebar điều hướng & nguồn dữ liệu
st.sidebar.title("🧭 Điều hướng")
page = st.sidebar.radio(
    "Chọn trang:",
    [
        "Tổng quan",
        "Phân tích",
        "Phân tích tương quan giữa các biến",
        "Mô hình hồi quy",
        "Câu hỏi thống kê",
    ],
)

uploaded_csv = st.sidebar.file_uploader(
    "Tải lên Air_Quality_Data_2012_2024.csv (tùy chọn)",
    type=["csv"],
)

df, source_label = load_dataset(uploaded_csv)
st.sidebar.caption(f"Nguồn dữ liệu: {source_label}")

st.title("🌫️ Air Quality Data Analysis (2012–2024)")
st.caption("Xây dựng bám sát logic và kết quả từ notebook `3.ipynb` (pandas, numpy, matplotlib, scikit-learn).")


# ==========================================
# TRANG 1: TỔNG QUAN
# ==========================================
if page == "Tổng quan":
    st.header("1. Tổng quan dữ liệu & Làm sạch dữ liệu")

    if df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số bản ghi", f"{len(df):,}")
        c2.metric("Số cột gốc", "8")
        c3.metric("AQI Trung bình", f"{round(df['Aqi'].mean())}")
        c4.metric("AQI Trung vị", f"{df['Aqi'].median():.1f}")

        st.subheader("Ý nghĩa các cột dữ liệu (từ `df.info()`)")
        col_desc = pd.DataFrame(
            {
                "Cột": ["Pm2.5", "Pm10", "No2", "So2", "Co", "Aqi", "Date", "City"],
                "Kiểu (3.ipynb)": [
                    "float64",
                    "float64",
                    "float64",
                    "float64",
                    "float64",
                    "int64",
                    "str -> datetime",
                    "str -> object",
                ],
                "Ý nghĩa": [
                    "Bụi mịn có đường kính khí động học <= 2.5 µm",
                    "Bụi lơ lửng có đường kính khí động học <= 10 µm",
                    "Nồng độ khí Nitơ điôxít (NO2)",
                    "Nồng độ khí Lưu huỳnh điôxít (SO2)",
                    "Nồng độ khí Cacbon monoxit (CO)",
                    "Chỉ số chất lượng không khí (số nguyên)",
                    "Ngày quan trắc (định dạng YYYY-MM-DD)",
                    "Thành phố quan trắc",
                ],
            }
        )
        st.dataframe(col_desc, width="stretch", hide_index=True)

        st.subheader("Chỉ số làm sạch dữ liệu (Cell 6)")
        null_counts, question_counts, dup_all, dup_key = cleaning_metrics(df)
        m1, m2 = st.columns(2)
        m1.metric("Số dòng trùng lặp hoàn toàn", dup_all)
        m2.metric("Số bản ghi trùng khóa (Date + City)", dup_key)

        clean_table = pd.DataFrame(
            {
                "Giá trị thiếu (NaN)": null_counts,
                "Ký tự lỗi ('?')": question_counts,
            }
        )
        st.dataframe(clean_table, width="stretch")

        st.subheader("Thống kê số ngày theo mức độ AQI")
        st.dataframe(df["Aqi Category"].value_counts().sort_index(), width="stretch")

        st.subheader("Xem trước dữ liệu (iloc / loc)")
        st.dataframe(df.head(10), width="stretch")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số bản ghi", "23,745")
        c2.metric("Số cột gốc", "8")
        c3.metric("AQI Trung bình", "249")
        c4.metric("AQI Trung vị", "248.0")

        st.info(
            "Chưa có file `Air_Quality_Data_2012_2024.csv` trong thư mục chạy. Đang hiển thị các chỉ số đối chiếu từ output của `3.ipynb`."
        )

        col_desc = pd.DataFrame(
            {
                "Cột": ["Pm2.5", "Pm10", "No2", "So2", "Co", "Aqi", "Date", "City"],
                "Kiểu (3.ipynb)": ["float64", "float64", "float64", "float64", "float64", "int64", "str", "str"],
                "Ý nghĩa": [
                    "Bụi mịn <= 2.5 µm",
                    "Bụi lơ lửng <= 10 µm",
                    "Khí Nitơ điôxít",
                    "Khí Lưu huỳnh điôxít",
                    "Khí Cacbon monoxit",
                    "Chỉ số chất lượng không khí",
                    "Ngày quan trắc",
                    "Thành phố",
                ],
            }
        )
        st.dataframe(col_desc, width="stretch", hide_index=True)

        st.subheader("Chỉ số làm sạch dữ liệu (Output Cell 6)")
        clean_cols = ["Pm2.5", "Pm10", "No2", "So2", "Co", "Aqi", "Date", "City"]
        st.dataframe(
            pd.DataFrame({"Giá trị thiếu (NaN)": [0] * 8, "Ký tự lỗi ('?')": [0] * 8}, index=clean_cols),
            width="stretch",
        )
        st.dataframe(NOTEBOOK_AQI_CAT, width="stretch")


# ==========================================
# TRANG 2: PHÂN TÍCH
# ==========================================
elif page == "Phân tích":
    st.header("2. Phân tích & Trực quan hóa dữ liệu")

    if df is not None:
        cities = sorted(df["City"].dropna().unique().tolist())
        seasons = ["Xuân", "Hạ", "Thu", "Đông"]
        years = sorted(df["Year"].dropna().unique().tolist())

        f1, f2, f3 = st.columns(3)
        selected_cities = f1.multiselect("Thành phố", cities, default=cities)
        available_seasons = [s for s in seasons if s in df["Season"].unique()]
        selected_seasons = f2.multiselect("Mùa", available_seasons, default=available_seasons)
        year_range = f3.slider(
            "Khoảng năm",
            min_value=int(min(years)),
            max_value=int(max(years)),
            value=(int(min(years)), int(max(years))),
        )

        filtered = df[
            (df["City"].isin(selected_cities))
            & (df["Season"].isin(selected_seasons))
            & (df["Year"].between(year_range[0], year_range[1]))
        ]

        if filtered.empty:
            st.warning("Không có bản ghi nào khớp với bộ lọc hiện tại.")
        else:
            st.caption(f"Đang hiển thị {len(filtered):,} bản ghi sau lọc.")

            col_left, col_right = st.columns(2)

            with col_left:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.hist(filtered["Aqi"], bins=25, color="skyblue", edgecolor="black")
                mean_val = filtered["Aqi"].mean()
                ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Trung bình: {mean_val:.2f}")
                ax.set_title("Phân phối chỉ số chất lượng không khí AQI (2012–2024)")
                ax.set_xlabel("Chỉ số AQI")
                ax.set_ylabel("Số ngày (Tần suất)")
                ax.legend()
                ax.grid(axis="y", linestyle=":", alpha=0.6)
                st.pyplot(fig)
                plt.close(fig)

            with col_right:
                city_aqi = filtered.groupby("City")["Aqi"].mean().sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8, 4.5))
                colors = ["#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c", "#428bca"]
                ax.bar(city_aqi.index, city_aqi.values, color=colors[: len(city_aqi)])
                ax.set_title("Chỉ số AQI trung bình theo Thành phố (2012–2024)")
                ax.set_xlabel("Thành phố")
                ax.set_ylabel("AQI Trung bình")
                if len(city_aqi) > 0:
                    ax.set_ylim(max(0, city_aqi.min() - 8), city_aqi.max() + 4)
                ax.grid(axis="y", linestyle=":", alpha=0.6)
                st.pyplot(fig)
                plt.close(fig)

            st.subheader("Boxplot phân bố tứ phân vị AQI theo Thành phố")
            box_cities = selected_cities if selected_cities else cities
            data_box = [filtered[filtered["City"] == c]["Aqi"] for c in box_cities]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.boxplot(data_box, patch_artist=True, boxprops=dict(facecolor="lightgreen"))
            ax.set_xticks(range(1, len(box_cities) + 1))
            ax.set_xticklabels(box_cities)
            ax.set_title("Phân bố tứ phân vị của chỉ số AQI theo Thành phố")
            ax.set_xlabel("Thành phố")
            ax.set_ylabel("Chỉ số AQI")
            ax.grid(axis="y", linestyle=":", alpha=0.6)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Xu hướng AQI trung bình theo Năm")
            year_aqi = filtered.groupby("Year")["Aqi"].mean()
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(year_aqi.index, year_aqi.values, marker="o", color="#d9534f", linewidth=2)
            ax.set_title("Biến động AQI trung bình qua các năm")
            ax.set_xlabel("Năm")
            ax.set_ylabel("AQI Trung bình")
            ax.set_xticks(year_aqi.index)
            ax.grid(True, linestyle=":", alpha=0.6)
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Chưa có file CSV. Hiển thị biểu đồ đối chiếu từ số liệu của `3.ipynb`.")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c", "#428bca"]
        ax.bar(NOTEBOOK_CITY_SUMMARY.index, NOTEBOOK_CITY_SUMMARY["Aqi"], color=colors)
        ax.set_title("Chỉ số AQI trung bình theo Thành phố (2012–2024)")
        ax.set_xlabel("Thành phố")
        ax.set_ylabel("AQI Trung bình")
        ax.set_ylim(240, 253)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        st.pyplot(fig)
        plt.close(fig)


# ==========================================
# TRANG 3: PHÂN TÍCH TƯƠNG QUAN GIỮA CÁC BIẾN
# ==========================================
elif page == "Phân tích tương quan giữa các biến":
    st.header("3. Phân tích tương quan giữa các biến số")

    if df is not None:
        num_cols = ["Pm2.5", "Pm10", "No2", "So2", "Co", "Aqi"]
        selected_num = st.multiselect("Chọn các biến số:", num_cols, default=num_cols)

        if len(selected_num) >= 2:
            corr = df[selected_num].corr(method="pearson")

            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(selected_num)))
            ax.set_yticks(range(len(selected_num)))
            ax.set_xticklabels(selected_num)
            ax.set_yticklabels(selected_num)
            for i in range(len(selected_num)):
                for j in range(len(selected_num)):
                    ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
            fig.colorbar(im, ax=ax, label="Hệ số tương quan Pearson")
            ax.set_title("Ma trận tương quan giữa các biến")
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Biểu đồ phân tán (Scatter) kiểm tra quan hệ với Aqi")
            x_options = [c for c in selected_num if c != "Aqi"]
            if x_options:
                x_var = st.selectbox("Chọn biến trục X:", x_options, index=0)
                sample_df = df[[x_var, "Aqi"]].sample(min(3000, len(df)), random_state=42)
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.scatter(sample_df[x_var], sample_df["Aqi"], alpha=0.35, s=12, color="#2b6cb0")
                ax.set_xlabel(x_var)
                ax.set_ylabel("Aqi")
                ax.set_title(f"Phân tán {x_var} và Aqi (mẫu {len(sample_df)} dòng)")
                ax.grid(True, linestyle=":", alpha=0.6)
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.warning("Hãy chọn ít nhất 2 biến số.")
    else:
        st.info("Cần file `Air_Quality_Data_2012_2024.csv` để tính ma trận tương quan `df.corr()` trực tiếp từ dữ liệu.")


# ==========================================
# TRANG 4: MÔ HÌNH HỒI QUY
# ==========================================
elif page == "Mô hình hồi quy":
    st.header("4. Mô hình hồi quy tuyến tính (scikit-learn)")
    st.markdown(
        "Bám sát các import trong Cell 4 của `3.ipynb`: `train_test_split`, `LinearRegression`, `mean_squared_error`, `r2_score`."
    )

    if df is not None:
        features = ["Pm2.5", "Pm10", "No2", "So2", "Co"]
        selected_features = st.multiselect("Biến đầu vào (X):", features, default=features)
        test_size = st.slider("Tỷ lệ tập kiểm tra (test_size):", 0.1, 0.4, 0.2, 0.05)

        if selected_features:
            X = df[selected_features]
            y = df["Aqi"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = float(np.sqrt(mse))

            m1, m2, m3 = st.columns(3)
            m1.metric("R² Score", f"{r2:.4f}")
            m2.metric("MSE", f"{mse:.2f}")
            m3.metric("RMSE", f"{rmse:.2f}")

            coef_df = pd.DataFrame(
                {"Biến": selected_features, "Hệ số (coef_)": model.coef_}
            )
            st.write(f"Hệ số chặn (intercept_): `{model.intercept_:.4f}`")
            st.dataframe(coef_df, width="stretch", hide_index=True)

            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.scatter(y_test, y_pred, alpha=0.35, s=12, color="#008080")
            min_v, max_v = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
            ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5, label="Đường y = y_pred")
            ax.set_xlabel("Giá trị AQI thực tế (y_test)")
            ax.set_ylabel("Giá trị AQI dự đoán (y_pred)")
            ax.set_title("So sánh AQI thực tế và dự đoán")
            ax.legend()
            ax.grid(True, linestyle=":", alpha=0.6)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Thử nghiệm dự đoán nhanh AQI")
            st.caption(
                "Lưu ý: Do các cột trong bộ dữ liệu có tương quan rất thấp (R² ≈ 0), giá trị dự đoán sẽ dao động quanh mức trung bình (~248.6)."
            )
            p_cols = st.columns(len(selected_features))
            user_input = {}
            for i, col in enumerate(selected_features):
                user_input[col] = p_cols[i].number_input(
                    col,
                    min_value=float(df[col].min()),
                    max_value=float(df[col].max()),
                    value=float(round(df[col].mean(), 2)),
                )
            if st.button("Dự đoán AQI"):
                X_new = pd.DataFrame([user_input])
                pred_val = float(model.predict(X_new)[0])
                st.success(f"Chỉ số AQI dự đoán: **{pred_val:.2f}** ({phan_loai_aqi(pred_val)})")
        else:
            st.warning("Hãy chọn ít nhất 1 biến đầu vào.")
    else:
        st.info("Cần file `Air_Quality_Data_2012_2024.csv` để huấn luyện và đánh giá mô hình `LinearRegression`.")


# ==========================================
# TRANG 5: CÂU HỎI THỐNG KÊ
# ==========================================
elif page == "Câu hỏi thống kê":
    st.header("5. Câu hỏi thống kê (từ output của `3.ipynb`)")

    q1, q2, q3 = st.columns(3)
    q1.metric("Số ngày New York có AQI > 300", "1,900 ngày")
    q2.metric("Bản ghi bụi vượt ngưỡng cao", "9,422 bản ghi")
    q3.metric("Chênh lệch AQI Max - Min (TP)", "3.56 điểm")

    st.subheader("Q1. Thành phố nào ô nhiễm cao nhất / thấp nhất?")
    st.dataframe(
        NOTEBOOK_CITY_SUMMARY
        if df is None
        else df.groupby("City")[["Aqi", "Pm2.5", "Pm10", "No2"]].mean().sort_values(by="Aqi", ascending=False).round(2),
        width="stretch",
    )
    st.write("Kết luận từ `3.ipynb`: **New York** cao nhất (AQI = 250.40), **Phoenix** thấp nhất (AQI = 246.84).")

    st.subheader("Q2. Xếp hạng ô nhiễm trung bình theo mùa?")
    st.dataframe(
        NOTEBOOK_SEASON_SUMMARY
        if df is None
        else df.groupby("Season")[["Aqi", "Pm2.5", "Pm10"]].mean().sort_values(by="Aqi", ascending=False).round(2),
        width="stretch",
    )
    st.write("Kết luận từ `3.ipynb`: Cao nhất **Mùa Thu** (250.71), thấp nhất **Mùa Hạ** (247.25).")

    st.subheader("Q3. Top 5 năm có AQI trung bình cao nhất?")
    st.dataframe(
        NOTEBOOK_YEAR_TOP5
        if df is None
        else df.groupby("Year")[["Aqi", "Pm2.5"]].mean().sort_values(by="Aqi", ascending=False).round(2).head(5),
        width="stretch",
    )
    st.write("Kết luận từ `3.ipynb`: Cao nhất **Năm 2015** (255.64), thấp nhất **Năm 2021** (242.27).")