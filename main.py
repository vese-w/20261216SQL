from __future__ import annotations

import re
from csv import Error as DialectError, Sniffer
from dataclasses import dataclass
from datetime import date
from io import StringIO
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path(__file__).resolve().parent
DATA_FILES = {
    "orders": "03_ord.csv",
    "items": "04_ord_item.csv",
    "products": "02_prod.csv",
    "customers": "01_customers.csv",
}
AMOUNT_FORMAT = "%,.2f"
UNKNOWN = "未提供"
SILVER = "銀卡會員"
MEMBERSHIP_FEATURES = ["gender", "registration_date", "age", "purchase_amount", "purchase_quantity"]
PURCHASE_TOTALS = ["purchase_amount", "purchase_quantity"]
PAID_STATUSES = {"已付款", "paid"}


@dataclass(frozen=True)
class DashboardData:
    orders: pd.DataFrame
    items: pd.DataFrame
    customers: pd.DataFrame
    products: pd.DataFrame


ROLE_CONFIG: dict[str, dict[str, Any]] = {
    "orders": {
        "title": "訂單資料",
        "fields": {
            "order_id": ("訂單編號", ["order_id", "orderid", "訂單編號", "訂單id", "訂單號", "id"]),
            "date": ("訂單日期", ["order_date", "orderdate", "purchase_date", "created_at", "date", "訂單日期", "下單日期"]),
            "status": ("訂單狀態", ["status", "order_status", "訂單狀態", "狀態"]),
            "payment_status": ("付款狀態", ["payment_status", "付款狀態"]),
            "customer_id": ("顧客編號", ["customer_id", "customerid", "user_id", "顧客編號", "客戶編號"]),
            "amount": ("訂單金額（若有）", ["total_amount", "order_total", "order_value", "amount", "sales", "revenue", "訂單金額", "總金額", "銷售額"]),
        },
    },
    "items": {
        "title": "訂單明細",
        "fields": {
            "order_id": ("訂單編號", ["order_id", "orderid", "訂單編號", "訂單號"]),
            "product_id": ("商品編號", ["product_id", "productid", "sku", "商品編號", "商品id"]),
            "quantity": ("數量", ["quantity", "qty", "count", "數量"]),
            "unit_price": ("單價", ["unit_price", "price", "item_price", "單價", "價格"]),
            "line_total": ("明細金額（若有）", ["line_total", "subtotal", "item_total", "total", "明細金額", "小計"]),
        },
    },
    "products": {
        "title": "商品資料",
        "fields": {
            "product_id": ("商品編號", ["product_id", "productid", "sku", "商品編號", "商品id"]),
            "category": ("商品類別", ["category", "product_category", "category_name", "商品類別", "類別", "分類"]),
            "product_name": ("商品名稱（選填）", ["product_name", "name", "商品名稱", "品名"]),
            "list_price": ("商品定價", ["unit_price", "list_price", "price", "商品定價", "商品單價", "單價"]),
        },
    },
    "customers": {
        "title": "顧客資料",
        "fields": {
            "customer_id": ("顧客編號", ["customer_id", "customerid", "user_id", "顧客編號", "客戶編號"]),
            "region": ("地區／州／縣市", ["region", "state", "city", "province", "country", "地區", "縣市", "城市"]),
            "gender": ("性別", ["gender", "sex", "性別"]),
            "registration_date": ("註冊日期", ["registration_date", "signup_date", "registered_at", "註冊日期", "註冊時間"]),
            "age": ("年齡", ["age", "customer_age", "年齡"]),
            "membership_level": ("會員等級", ["membership_level", "membership_tier", "會員等級", "會員級別"]),
        },
    },
}


@st.cache_data(scope="session", show_spinner=False)
def read_csv(raw: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp950", "big5", "latin1"):
        try:
            content = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        header = next((line for line in StringIO(content) if line.strip()), "")
        try:
            delimiter = Sniffer().sniff(header, delimiters=",;\t|").delimiter
        except DialectError:
            delimiter = ","
        return pd.read_csv(StringIO(content), sep=delimiter, dtype="string", keep_default_na=False)
    raise ValueError("無法讀取這份 CSV，請確認檔案編碼與分隔符號。")


def canonical(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", str(value).strip().lower())


def guess_column(columns: list[str], aliases: list[str], *, partial: bool = True) -> str | None:
    normalized = {canonical(col): col for col in columns}
    for alias in aliases:
        if canonical(alias) in normalized:
            return normalized[canonical(alias)]
    if partial:
        for alias in aliases:
            key = canonical(alias)
            if len(key) > 2:
                for norm, original in normalized.items():
                    if key in norm:
                        return original
    return None


def number_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().str.replace(r"^(?:NT\$|[$€£¥])|[,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype("Float64")


def load_role(role: str, name: str, raw: bytes, *, local: bool) -> tuple[pd.DataFrame, dict[str, str | None]]:
    frame = read_csv(raw)
    columns = [str(col) for col in frame.columns]
    mapping: dict[str, str | None] = {}
    title = ROLE_CONFIG[role]["title"]
    with st.sidebar.expander(f"欄位對應 · {title}"):
        st.caption(f"{name} · {len(frame):,} 筆")
        for field, (label, aliases) in ROLE_CONFIG[role]["fields"].items():
            options = [None, *columns]
            guess = guess_column(columns, aliases, partial=field not in {"amount", "status"})
            mapping[field] = st.selectbox(
                label, options, index=options.index(guess),
                format_func=lambda option: option if option is not None else "（不使用）",
                key=f"mapping_{local}_{role}_{field}_{name}",
            )
    return frame, mapping


def selected_column(frame: pd.DataFrame, mapping: dict[str, str | None], field: str) -> pd.Series | None:
    column = mapping.get(field)
    if column is None or column not in frame.columns:
        return None
    return frame[column]


def clean_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)


def local_dates(series: pd.Series) -> pd.Series:
    values = clean_text(series)
    has_offset = values.str.contains(r"(?:T| )\d{2}:\d{2}.*(?:Z|[+-]\d{2}(?::?\d{2})?)$", na=False)
    dates = pd.to_datetime(values.mask(has_offset), format="mixed", errors="coerce")
    offset_dates = pd.to_datetime(values.where(has_offset), format="mixed", errors="coerce", utc=True)
    return dates.combine_first(offset_dates.dt.tz_convert("Asia/Taipei").dt.tz_localize(None))


def prepare_customers(raw: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    customer_id = selected_column(raw, mapping, "customer_id")
    if customer_id is None:
        return pd.DataFrame(columns=["customer_id", "region", "gender", "membership_level", "age", "registration_date"])

    customers = pd.DataFrame({"customer_id": clean_text(customer_id)})
    for field in ("region", "gender", "membership_level"):
        column = selected_column(raw, mapping, field)
        customers[field] = clean_text(column) if column is not None else pd.NA
    age = selected_column(raw, mapping, "age")
    customers["age"] = number_series(age) if age is not None else float("nan")
    registration = selected_column(raw, mapping, "registration_date")
    customers["registration_date"] = local_dates(registration).dt.normalize() if registration is not None else pd.NaT
    return customers.dropna(subset=["customer_id"]).drop_duplicates("customer_id")


def prepare_products(raw: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    product_id = selected_column(raw, mapping, "product_id")
    if product_id is None:
        return pd.DataFrame(columns=["product_id", "category", "product_name", "list_price"])

    products = pd.DataFrame({"product_id": clean_text(product_id)})
    category = selected_column(raw, mapping, "category")
    products["category"] = clean_text(category) if category is not None else pd.NA
    name = selected_column(raw, mapping, "product_name")
    products["product_name"] = clean_text(name).fillna(products["product_id"]) if name is not None else products["product_id"]
    price = selected_column(raw, mapping, "list_price")
    products["list_price"] = number_series(price) if price is not None else float("nan")
    return products.dropna(subset=["product_id"]).drop_duplicates("product_id")


def prepare_data(
    frames: dict[str, pd.DataFrame],
    mappings: dict[str, dict[str, str | None]],
) -> DashboardData:
    raw, mapping = frames["orders"], mappings["orders"]
    order_key = selected_column(raw, mapping, "order_id")
    if order_key is None:
        raise ValueError("請在「訂單資料」欄位對應中指定訂單編號。")

    orders = pd.DataFrame({"order_id": clean_text(order_key)})
    date = selected_column(raw, mapping, "date")
    orders["date"] = local_dates(date) if date is not None else pd.NaT
    for field in ("status", "payment_status", "customer_id"):
        column = selected_column(raw, mapping, field)
        orders[field] = clean_text(column) if column is not None else pd.NA
    amount = selected_column(raw, mapping, "amount")
    orders["sales"] = number_series(amount) if amount is not None else float("nan")
    orders["purchase_sales"] = float("nan")
    orders["ordered_quantity"] = float("nan")
    orders = orders.dropna(subset=["order_id"]).drop_duplicates("order_id")

    customers = prepare_customers(frames.get("customers", pd.DataFrame()), mappings.get("customers", {}))
    products = prepare_products(frames.get("products", pd.DataFrame()), mappings.get("products", {}))
    if not customers.empty:
        orders = orders.merge(customers[["customer_id", "region", "gender"]], on="customer_id", how="left")

    for field in ("status", "payment_status", "region", "gender"):
        orders[field] = orders.get(field, pd.Series(UNKNOWN, index=orders.index)).astype("string").fillna(UNKNOWN)

    items = pd.DataFrame(columns=["order_id", "product_id", "category", "quantity", "sales", "recorded_subtotal"])
    if "items" not in frames:
        return DashboardData(orders, items, customers, products)

    raw, mapping = frames["items"], mappings["items"]
    item_order = selected_column(raw, mapping, "order_id")
    if item_order is None:
        return DashboardData(orders, items, customers, products)

    items = pd.DataFrame({"order_id": clean_text(item_order)})
    product_id = selected_column(raw, mapping, "product_id")
    items["product_id"] = clean_text(product_id) if product_id is not None else pd.NA
    quantity = selected_column(raw, mapping, "quantity")
    items["quantity"] = number_series(quantity) if quantity is not None else float("nan")
    unit_price = selected_column(raw, mapping, "unit_price")
    line_total = selected_column(raw, mapping, "line_total")
    items["recorded_subtotal"] = number_series(line_total) if line_total is not None else float("nan")
    items["sales"] = items["recorded_subtotal"]
    if line_total is None and unit_price is not None:
        items["sales"] = number_series(unit_price) * (items["quantity"] if quantity is not None else 1)
    items = items.loc[items["order_id"].isin(orders["order_id"])].copy()
    if quantity is not None:
        quantities = items.groupby("order_id")["quantity"]
        complete_totals = quantities.sum(min_count=1).where(quantities.count().eq(quantities.size()))
        orders["ordered_quantity"] = orders["order_id"].map(complete_totals)

    categories = products.set_index("product_id")["category"]
    items["category"] = items["product_id"].map(categories).astype("string").fillna("未分類")
    item_sales = items.groupby("order_id")["sales"]
    totals = item_sales.sum(min_count=1)
    complete_totals = totals.where(item_sales.count().eq(item_sales.size()))
    orders["purchase_sales"] = orders["order_id"].map(complete_totals)
    orders["sales"] = orders["order_id"].map(totals).combine_first(orders["sales"])
    return DashboardData(orders, items, customers, products)


def sales_by_order(items: pd.DataFrame) -> pd.Series:
    return items.groupby("order_id")["sales"].sum(min_count=1)


def load_data() -> DashboardData | None:
    with st.sidebar:
        st.header("資料來源")
        local = st.radio(
            "CSV 來源", ["專案 CSV", "上傳 CSV"], key="data_source",
            index=0 if (DATA_DIR / DATA_FILES["orders"]).is_file() else 1,
        ) == "專案 CSV"
        files: dict[str, tuple[str, bytes]] = {}
        for role, name in DATA_FILES.items():
            if local:
                path = DATA_DIR / name
                if path.is_file():
                    try:
                        files[role] = name, path.read_bytes()
                    except OSError as exc:
                        st.error(f"無法讀取 {name}。{exc.strerror or ''}")
                        return None
                else:
                    st.warning(f"找不到 {name}。")
            else:
                title = ROLE_CONFIG[role]["title"]
                label = f"{title} CSV" + ("（必填）" if role == "orders" else "")
                upload = st.file_uploader(label, type="csv", key=f"upload_{role}")
                if upload is not None:
                    files[role] = upload.name, upload.getvalue()

    if "orders" not in files:
        st.info("請選擇「上傳 CSV」並提供訂單資料。可一併上傳明細、商品及顧客資料。")
        return None

    frames: dict[str, pd.DataFrame] = {}
    mappings: dict[str, dict[str, str | None]] = {}
    for role, (name, raw) in files.items():
        try:
            frames[role], mappings[role] = load_role(role, name, raw, local=local)
        except (ValueError, pd.errors.ParserError):
            st.error(f"無法讀取 {name}。請確認檔案包含欄名且使用一致的分隔符號與編碼。")
            return None

    try:
        return prepare_data(frames, mappings)
    except ValueError as exc:
        st.error(str(exc))
        return None


def filter_data(orders: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    filtered = orders.copy()
    with st.sidebar:
        st.header("篩選條件")
        valid_dates = orders["date"].dropna()
        if not valid_dates.empty:
            first, last = valid_dates.min().date(), valid_dates.max().date()
            dates = st.date_input(
                "訂單日期（台北時間）", value=(first, last), min_value=first,
                max_value=last, key="date_range", format="YYYY/MM/DD",
            )
            if isinstance(dates, tuple) and len(dates) == 2 and dates != (first, last):
                start, end = dates
                filtered = filtered[filtered["date"].dt.date.between(start, end)]
        for field, label in [("status", "訂單狀態"), ("payment_status", "付款狀態"), ("region", "顧客地區")]:
            values = sorted(orders[field].unique())
            if values != [UNKNOWN]:
                selected = st.multiselect(label, values, placeholder="全部", key=f"filter_{field}")
                if selected:
                    filtered = filtered[filtered[field].isin(selected)]

        detail = items[items["order_id"].isin(filtered["order_id"])]
        if not items.empty:
            categories = st.multiselect(
                "商品類別", sorted(items["category"].unique()), placeholder="全部", key="filter_category",
            )
            if categories:
                detail = detail[detail["category"].isin(categories)]
                filtered = filtered[filtered["order_id"].isin(detail["order_id"])].copy()
                filtered["sales"] = filtered["order_id"].map(sales_by_order(detail))
    return filtered, detail


def show_table(frame: pd.DataFrame, alt: str, *, amounts: tuple[str, ...] = ()) -> None:
    st.dataframe(
        frame,
        hide_index=True,
        column_config={name: st.column_config.NumberColumn(format=AMOUNT_FORMAT) for name in amounts},
        alt=alt,
    )


def show_chart(
    data: pd.DataFrame, label: str, value: str, *, style: Literal["line", "bar"], key: str,
) -> None:
    if data.empty:
        st.info("目前篩選條件下沒有可繪製的資料。")
        return

    horizontal = style == "bar"
    top_label = data.loc[data[value].idxmax(), label]
    series = {
        "type": style,
        "name": value,
        "encode": {
            "x": value if horizontal else label,
            "y": label if horizontal else value,
            "tooltip": [value],
        },
    }
    if not horizontal:
        series["areaStyle"] = {"opacity": 0.12}
        series["symbolSize"] = 6

    category_axis = {"type": "category", "inverse": horizontal, "axisLabel": {"hideOverlap": True}}
    value_axis = {"type": "value", "axisLabel": {"formatter": "compact"}}
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "grid": {"top": 16, "right": 22, "bottom": 18, "left": 12, "containLabel": True},
            "tooltip": {"trigger": "axis", "valueFormatter": AMOUNT_FORMAT},
            "xAxis": value_axis if horizontal else category_axis,
            "yAxis": category_axis if horizontal else value_axis,
            "series": [series],
        },
        height=300 if not horizontal else max(150, 65 + 25 * len(data)),
        key=key,
        alt=f"{value}依{label}分布，{top_label}最高。",
    )


def sales_breakdown(
    frame: pd.DataFrame, field: str, label: str, title: str,
) -> None:
    st.subheader(title)
    totals = frame.groupby(field)["sales"].sum(min_count=1).dropna().sort_values(ascending=False)
    data = totals.rename("營收").rename_axis(label).reset_index()
    show_chart(data, label, "營收", style="bar", key=f"sales_{field}")


def revenue_page(orders: pd.DataFrame, items: pd.DataFrame) -> None:
    dated = orders.dropna(subset=["date"])
    with st.container(border=True):
        st.subheader("年度營收摘要")
        if dated.empty:
            st.info("需要有效的訂單日期才能彙整年度營收。")
        else:
            years = dated.groupby(dated["date"].dt.strftime("%Y"))
            summary = years["sales"].sum(min_count=1).rename("總營收").to_frame()
            summary["訂單數"] = years.size()
            summary["平均訂單營收"] = summary["總營收"] / summary["訂單數"]
            summary = summary.rename_axis("年度").sort_index(ascending=False).reset_index()
            show_table(summary, "各年度營收、訂單數與平均訂單營收。", amounts=("總營收", "平均訂單營收"))

    with st.container(border=True):
        st.subheader("每月營收趨勢")
        if dated["sales"].notna().any():
            months = dated.resample("MS", on="date")["sales"]
            monthly = months.sum(min_count=1).mask(months.size().eq(0), 0)
            data = pd.DataFrame({"月份": monthly.index.strftime("%Y-%m"), "營收": monthly.to_numpy()})
            show_chart(data, "月份", "營收", style="line", key="monthly_revenue")
        else:
            st.info("需要有效的訂單日期與金額才能繪製每月營收趨勢。")

    gender, category = st.columns(2, gap="medium")
    with gender, st.container(border=True):
        sales_breakdown(orders, "gender", "顧客性別", "依性別區分營收")
    with category, st.container(border=True):
        sales_breakdown(items, "category", "商品分類", "依商品分類區分營收")


def membership_training(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    known_orders = orders[orders["customer_id"].isin(customers["customer_id"])]
    if not known_orders["payment_status"].ne(UNKNOWN).any():
        return pd.DataFrame()
    is_paid = known_orders["payment_status"].str.casefold().isin(PAID_STATUSES)
    paid = known_orders.loc[is_paid].set_index("customer_id")[["purchase_sales", "ordered_quantity"]]
    paid.columns = PURCHASE_TOTALS
    paid = paid.where(paid.ge(0)).replace(float("inf"), pd.NA)
    purchases = paid.groupby(level=0)
    complete = purchases.count().eq(purchases.size(), axis="index")
    totals = purchases.sum(min_count=1).where(complete)
    if not paid.empty and totals.dropna().empty:
        return pd.DataFrame()

    profiles = customers.join(totals, on="customer_id")
    profiles.loc[~profiles["customer_id"].isin(totals.index), PURCHASE_TOTALS] = 0
    unknown_status = known_orders.loc[known_orders["payment_status"].eq(UNKNOWN), "customer_id"]
    training = profiles.loc[
        ~profiles["customer_id"].isin(unknown_status),
        ["membership_level", *MEMBERSHIP_FEATURES],
    ].replace(UNKNOWN, pd.NA).dropna()
    valid_age = training["age"].gt(0) & training["age"].lt(float("inf")) & training["age"].mod(1).eq(0)
    valid_quantity = training["purchase_quantity"].mod(1).eq(0)
    return training.loc[valid_age & valid_quantity]


def membership_features(profiles: pd.DataFrame) -> pd.DataFrame:
    features = profiles[MEMBERSHIP_FEATURES].copy()
    features["registration_date"] = features["registration_date"].map(lambda value: value.toordinal())
    return features


@st.cache_resource(scope="session", show_spinner="正在訓練銀卡會員分類模型…")
def fit_membership_model(training: pd.DataFrame) -> tuple[Pipeline, float | None]:
    features = membership_features(training)
    silver = training["membership_level"].eq(SILVER)
    preparation = ColumnTransformer([
        ("numeric_features", StandardScaler(), ["registration_date", "age", *PURCHASE_TOTALS]),
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
    ])
    model = make_pipeline(preparation, LogisticRegression())

    n_splits = min(5, int(silver.value_counts().min()))
    auc = None
    if n_splits >= 2:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        auc = float(cross_val_score(model, features, silver, cv=splitter, scoring="roc_auc", error_score="raise").mean())

    return model.fit(features, silver), auc


def membership_page(orders: pd.DataFrame, customers: pd.DataFrame) -> None:
    training = membership_training(orders, customers)
    if training.empty or training["membership_level"].eq(SILVER).nunique() != 2:
        st.info("需要可串接的顧客、訂單及訂單明細 CSV。請對應性別、註冊日期、年齡、會員等級、付款狀態、數量與金額，並提供銀卡會員和其他會員的顧客資料。")
        return

    st.caption("購買紀錄以已付款訂單計算，金額採折扣後的小計，不含運費。沒有已付款訂單時，金額與數量可填 0。")
    today = pd.Timestamp.now(tz="Asia/Taipei").date()
    min_registration = min(date(1900, 1, 1), training["registration_date"].min().date())
    with st.form("membership_prediction", width=720):
        person, joined, age_col = st.columns([1, 2, 1])
        gender = person.selectbox(
            "性別", sorted(training["gender"].unique()), index=None,
            placeholder="選擇性別", key="predict_gender",
        )
        registration = joined.date_input(
            "註冊日期", value=None, min_value=min_registration, max_value=today,
            format="YYYY/MM/DD", key="predict_registration",
        )
        age = age_col.number_input("年齡", min_value=1, step=1, value=None, key="predict_age")

        left, right = st.columns(2)
        amount = left.number_input(
            "曾購買的金額總數", min_value=0.0, value=None, step=0.01,
            placeholder="例如 8500.00", key="predict_amount",
        )
        quantity = right.number_input(
            "曾購買的數量", min_value=0, value=None, step=1,
            placeholder="例如 9", key="predict_quantity",
        )
        submitted = st.form_submit_button("預測銀卡會員", type="primary", key="predict_silver")

    if not submitted:
        return
    if gender is None or not isinstance(registration, date) or age is None or amount is None or quantity is None:
        st.warning("請填寫全部五個欄位。")
        return
    if registration > today or not isfinite(amount) or age < 1 or amount < 0 or quantity < 0:
        st.warning("請確認註冊日期、年齡、購買金額與數量均有效。")
        return
    if quantity == 0 and amount > 0:
        st.warning("購買數量為 0 時，購買金額也須為 0。")
        return

    profile = pd.DataFrame([[gender, registration, age, amount, quantity]], columns=MEMBERSHIP_FEATURES)
    model, auc = fit_membership_model(training)
    probability = float(model.predict_proba(membership_features(profile))[0, 1])
    result = "較符合銀卡會員" if probability >= 0.5 else "較符合其他會員等級"
    with st.container(border=True, width=720):
        st.subheader(result)
        st.metric("模型估計的銀卡分類機率", f"{probability:.1%}")
        st.caption(f"以 {len(training):,} 位顧客的會員等級快照訓練。銀卡分類門檻為 50%。")
        if auc is None:
            st.caption("交叉驗證需要銀卡與其他會員各至少 2 位顧客。")
        else:
            st.caption(f"依會員類別分層交叉驗證的 ROC AUC 為 {auc:.2f}。0.50 相當於隨機排序。")
            if auc <= 0.5:
                st.warning("此資料的驗證結果顯示區分能力有限，請將此分數視為分類示範。")

        numeric_inputs = {
            "registration_date": pd.Timestamp(registration), "age": age,
            "purchase_amount": amount, "purchase_quantity": quantity,
        }
        for field, value in numeric_inputs.items():
            if not training[field].min() <= value <= training[field].max():
                st.warning("輸入的日期、年齡、購買金額或件數超出歷史資料範圍，這筆估計的可靠性較低。")
                break


def order_amount_training(items: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    unit_prices = items["product_id"].map(catalog["list_price"])
    quantity = items["quantity"].where(items["quantity"].gt(0))
    details = pd.DataFrame({
        "order_id": items["order_id"],
        "list_amount": unit_prices * quantity,
        "actual_subtotal": items["recorded_subtotal"].where(items["recorded_subtotal"].ge(0)),
    }).replace(float("inf"), pd.NA)
    grouped = details.groupby("order_id")
    complete = grouped.count().eq(grouped.size(), axis="index")
    totals = grouped.sum(min_count=1).where(complete).dropna()
    return totals.loc[totals["list_amount"].gt(0)]


@st.cache_resource(scope="session", show_spinner="正在訓練訂單金額模型…")
def fit_order_amount_model(training: pd.DataFrame) -> tuple[LinearRegression, float | None]:
    features = training[["list_amount"]]
    target = training["actual_subtotal"]
    model = LinearRegression(fit_intercept=False, positive=True)
    mae = None
    if len(training) >= 2:
        splitter = KFold(n_splits=min(5, len(training)), shuffle=True, random_state=42)
        errors = cross_val_score(
            model, features, target, cv=splitter, scoring="neg_mean_absolute_error", error_score="raise",
        )
        mae = float(-errors.mean())
    return model.fit(features, target), mae


def order_amount_page(items: pd.DataFrame, products: pd.DataFrame) -> None:
    valid_prices = products["list_price"].ge(0) & products["list_price"].lt(float("inf"))
    catalog = products.loc[valid_prices].set_index("product_id").sort_values("product_name")
    if catalog.empty:
        st.info("請提供商品 CSV，並在欄位對應中指定商品編號與定價。")
        return

    training = order_amount_training(items, catalog)
    if training.empty:
        st.info("需要可串接的訂單與明細 CSV。請對應訂單編號、商品編號、數量與實際折扣後小計。")
        return

    st.caption("選擇商品並填寫數量。模型會依商品定價與歷史訂單估算折扣後的商品金額，不含運費。")
    labels = {product.Index: f"{product.product_name}（{product.Index}）" for product in catalog.itertuples()}
    with st.container(border=True, width=720):
        selected = st.multiselect(
            "訂單商品", catalog.index.tolist(), format_func=labels.__getitem__,
            placeholder="搜尋並選擇一項或多項商品", key="order_prediction_products",
        )
        if selected:
            st.subheader("商品數量")
        quantities = {
            product_id: st.number_input(
                f"{labels[product_id]} 的數量", min_value=1, value=1, step=1,
                key=f"order_prediction_quantity_{product_id}",
            )
            for product_id in selected
        }
        submitted = st.button(
            "預測訂單金額", key="predict_order_amount", type="primary", disabled=not selected,
        )

    if not submitted:
        return

    list_amount = sum(float(catalog.loc[product_id, "list_price"]) * qty for product_id, qty in quantities.items())
    if not isfinite(list_amount):
        st.warning("訂單小計無法計算，請檢查商品定價與輸入數量。")
        return

    model, mae = fit_order_amount_model(training)
    prediction = float(model.predict(pd.DataFrame({"list_amount": [list_amount]}))[0])
    with st.container(border=True, width=720):
        st.metric("預測訂單金額（折扣後，不含運費）", f"{prediction:,.2f}")
        st.caption(f"選購商品的未折扣小計為 {list_amount:,.2f}。模型使用 {len(training):,} 筆歷史訂單訓練。")
        if mae is not None:
            st.caption(f"以歷史訂單交叉驗證，平均絕對誤差為 {mae:,.2f}。")
        if not training["list_amount"].min() <= list_amount <= training["list_amount"].max():
            st.warning("未折扣小計超出歷史訂單範圍，這筆估計的可靠性較低。")


def main() -> None:
    st.set_page_config(page_title="電商營運儀表板", layout="wide")
    st.title("電商營運儀表板", anchor=False)
    page = st.sidebar.radio("頁面", ["年度營收分析", "銀卡會員預測", "訂單金額預測"], key="dashboard_page")
    st.header(page, anchor=False)
    data = load_data()
    if data is None:
        return
    if page == "銀卡會員預測":
        membership_page(data.orders, data.customers)
        return
    if page == "訂單金額預測":
        order_amount_page(data.items, data.products)
        return

    orders, items = filter_data(data.orders, data.items)
    if orders.empty:
        st.info("沒有符合條件的訂單，請調整篩選條件或檢查 CSV 欄位對應。")
        return

    st.caption("營收依明細小計彙總，缺少明細金額時使用已對應的訂單金額。預設涵蓋所有付款與訂單狀態。")
    revenue_page(orders, items)


if __name__ == "__main__":
    main()
