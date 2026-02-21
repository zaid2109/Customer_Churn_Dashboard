import io
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
          :root {
            --brand: #2563eb;
            --brand-600: #1d4ed8;
            --danger: #dc2626;
            --text: #111827;
            --muted: #6b7280;
            --card: #f3f4f6;
            --border: #e5e7eb;
          }

          html, body, [class*="stApp"]  {
            background: #ffffff !important;
            color: var(--text);
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
          }

          .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1400px;
          }

          h1, h2, h3 {
            font-weight: 800 !important;
            letter-spacing: -0.02em;
          }

          h2 {
            margin-top: 0.4rem;
          }

          .executive-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 16px 18px;
            box-shadow: 0 10px 24px rgba(17, 24, 39, 0.06);
          }

          .kpi-label {
            font-size: 12px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--muted);
            font-weight: 700;
          }

          .kpi-value {
            font-size: 34px;
            font-weight: 900;
            color: var(--text);
            margin-top: 10px;
            line-height: 1.05;
          }

          .kpi-delta {
            font-size: 12px;
            margin-top: 8px;
            font-weight: 700;
          }

          .tone-blue { color: var(--brand); }
          .tone-red { color: var(--danger); }
          .tone-muted { color: var(--muted); }

          .actionbar-label {
            font-size: 12px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--muted);
            font-weight: 800;
            margin-bottom: 6px;
          }

          div[data-testid="stExpander"] > details {
            border-radius: 14px;
            border: 1px solid var(--border);
            background: #ffffff;
          }

          div[data-testid="stAlert"] {
            border-radius: 14px;
          }

          /* Reduce clutter */
          div[data-testid="stToolbar"] { visibility: hidden; height: 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Tenure",
    "PlanType",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "SupportCalls",
    "ContractType",
    "Churn",
]


DISPLAY_COLUMNS = {
    "customer_id": "CustomerID",
    "gender": "Gender",
    "age": "Age",
    "tenure": "Tenure",
    "plan_type": "PlanType",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
    "support_calls": "SupportCalls",
    "contract_type": "ContractType",
    "churn": "Churn",
}


@dataclass
class CleaningReport:
    input_rows: int
    input_cols: int
    duplicates_removed: int
    rows_removed_empty: int
    missing_values_fixed: int
    yesno_converted: int
    detected_numeric: List[str]
    detected_categorical: List[str]


def _normalize_col(col: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(col).strip().lower())


def align_and_validate_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    normalized_map: Dict[str, str] = {_normalize_col(c): c for c in df.columns}

    required_normalized = {_normalize_col(c): c for c in REQUIRED_COLUMNS}
    rename_map: Dict[str, str] = {}
    missing: List[str] = []

    for norm_req, canonical in required_normalized.items():
        if norm_req in normalized_map:
            rename_map[normalized_map[norm_req]] = canonical
        else:
            missing.append(canonical)

    if missing:
        return df, missing, rename_map

    df2 = df.rename(columns=rename_map).copy()
    return df2, [], rename_map


def coerce_yes_no_to_binary(series: pd.Series) -> Tuple[pd.Series, int]:
    if series.dtype == bool:
        return series.astype(int), int(series.notna().sum())

    s = series.copy()
    converted = 0

    def _map(v):
        nonlocal converted
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            if v in [0, 1]:
                return int(v)
            return v
        val = str(v).strip().lower()
        if val in {"yes", "y", "true", "1"}:
            converted += 1
            return 1
        if val in {"no", "n", "false", "0"}:
            converted += 1
            return 0
        return v

    s = s.map(_map)
    return s, converted


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    input_rows, input_cols = df.shape

    df2 = df.copy()

    dup_before = len(df2)
    df2 = df2.drop_duplicates()
    duplicates_removed = dup_before - len(df2)

    rows_before = len(df2)
    df2 = df2.dropna(how="all")
    rows_removed_empty = rows_before - len(df2)

    yesno_converted_total = 0
    if "Churn" in df2.columns:
        df2["Churn"], conv = coerce_yes_no_to_binary(df2["Churn"])
        yesno_converted_total += conv

    for col in ["Gender", "PlanType", "PaymentMethod", "ContractType"]:
        if col in df2.columns:
            df2[col] = df2[col].astype(str).str.strip().str.title()

    numeric_candidates = [
        "Age",
        "Tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SupportCalls",
    ]

    for col in numeric_candidates:
        if col in df2.columns:
            df2[col] = pd.to_numeric(df2[col], errors="coerce")

    missing_before = int(df2.isna().sum().sum())

    for col in df2.columns:
        if col == "CustomerID":
            continue
        if pd.api.types.is_numeric_dtype(df2[col]):
            df2[col] = df2[col].fillna(df2[col].median())
        else:
            df2[col] = df2[col].fillna("Unknown")

    missing_after = int(df2.isna().sum().sum())
    missing_values_fixed = max(0, missing_before - missing_after)

    detected_numeric = [c for c in df2.columns if pd.api.types.is_numeric_dtype(df2[c]) and c != "Churn"]
    detected_categorical = [c for c in df2.columns if (not pd.api.types.is_numeric_dtype(df2[c])) and c not in {"CustomerID"}]

    report = CleaningReport(
        input_rows=input_rows,
        input_cols=input_cols,
        duplicates_removed=duplicates_removed,
        rows_removed_empty=rows_removed_empty,
        missing_values_fixed=missing_values_fixed,
        yesno_converted=yesno_converted_total,
        detected_numeric=detected_numeric,
        detected_categorical=detected_categorical,
    )

    return df2, report


def build_preprocessor(feature_df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_features = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    categorical_features = [c for c in feature_df.columns if c not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def train_models(df: pd.DataFrame, model_name: str) -> Dict:
    feature_cols = [
        "Gender",
        "Age",
        "Tenure",
        "PlanType",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "SupportCalls",
        "ContractType",
    ]

    X = df[feature_cols].copy()
    y = df["Churn"].astype(int)

    preprocessor, num_feats, cat_feats = build_preprocessor(X)

    if model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced",
            max_depth=10,
        )
    else:
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
        )

    model = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model.named_steps["classifier"], "predict_proba") else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0, output_dict=True),
    }

    return {
        "model": model,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "num_feats": num_feats,
        "cat_feats": cat_feats,
        "feature_cols": feature_cols,
    }


def get_feature_importance(trained: Dict) -> pd.DataFrame:
    model: Pipeline = trained["model"]
    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]

    feature_names = []

    num_features = trained["num_feats"]
    cat_features = trained["cat_feats"]

    feature_names.extend(num_features)

    if len(cat_features) > 0:
        ohe: OneHotEncoder = pre.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(cat_features)
        feature_names.extend(list(cat_names))

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False).head(20).reset_index(drop=True)
    return fi


def compute_kpis(df: pd.DataFrame, scored: pd.DataFrame) -> Dict[str, float]:
    total_customers = float(len(df))
    churn_rate = float(df["Churn"].mean() * 100.0) if len(df) else 0.0

    revenue_lost = float(df.loc[df["Churn"] == 1, "MonthlyCharges"].sum())

    high_risk = float((scored["churn_probability"] >= 0.8).sum()) if len(scored) else 0.0
    revenue_at_risk = float(scored.loc[scored["churn_probability"] >= 0.8, "MonthlyCharges"].sum()) if len(scored) else 0.0

    return {
        "total_customers": total_customers,
        "churn_rate": churn_rate,
        "revenue_lost": revenue_lost,
        "high_risk_customers": high_risk,
        "revenue_at_risk": revenue_at_risk,
    }


def generate_recommendations(df: pd.DataFrame, scored: pd.DataFrame) -> List[Dict[str, str]]:
    recs: List[Dict[str, str]] = []

    if "Tenure" in df.columns:
        short_tenure = (df["Tenure"] <= 6).mean() * 100
        if short_tenure > 25:
            recs.append(
                {
                    "title": "Improve onboarding for new customers",
                    "impact": "High Impact",
                    "why": f"{short_tenure:.1f}% of customers have tenure ≤ 6 months, and early-tenure churn risk is typically elevated.",
                    "action": "Launch a 14-day onboarding journey + in-app tips + CSM check-in for new signups.",
                }
            )

    if "ContractType" in df.columns:
        month_to_month = df["ContractType"].astype(str).str.contains("month", case=False, na=False).mean() * 100
        if month_to_month > 20:
            recs.append(
                {
                    "title": "Move month-to-month customers to annual",
                    "impact": "Urgent",
                    "why": f"{month_to_month:.1f}% of customers are month-to-month; this segment is usually 2–3× higher churn.",
                    "action": "Offer 1–2 months free on annual + highlight savings + lock-in price.",
                }
            )

    if "SupportCalls" in df.columns:
        high_support = (df["SupportCalls"] >= 3).mean() * 100
        if high_support > 10:
            recs.append(
                {
                    "title": "Reduce repeat support calls",
                    "impact": "High Impact",
                    "why": f"{high_support:.1f}% of customers made ≥3 support calls; repeated issues correlate strongly with churn.",
                    "action": "Prioritize root-cause fixes + proactive outreach + SLA improvements.",
                }
            )

    if len(scored):
        high_risk = scored[scored["churn_probability"] >= 0.8]
        if len(high_risk) > 0:
            expected_gain = float(high_risk["MonthlyCharges"].sum())
            recs.append(
                {
                    "title": "Call high-risk customers today",
                    "impact": "Urgent",
                    "why": f"{len(high_risk)} customers have churn probability ≥ 80%.",
                    "action": f"Contact these accounts and offer tailored retention packages. Potential monthly revenue saved: ${expected_gain:,.0f}.",
                }
            )

    if not recs:
        recs.append(
            {
                "title": "No critical churn hotspots detected",
                "impact": "Medium Impact",
                "why": "Current data does not show strong concentration of risk in a single driver.",
                "action": "Monitor weekly and run targeted A/B tests on pricing and onboarding messaging.",
            }
        )

    return recs[:6]


def make_pdf_bytes(kpis: Dict[str, float], metrics: Dict, recs: List[Dict[str, str]]) -> Optional[bytes]:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()

        story = []
        story.append(Paragraph("Customer Churn Executive Report", styles["Title"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("KPI Summary", styles["Heading2"]))
        story.append(Paragraph(f"Total Customers: {kpis['total_customers']:,.0f}", styles["BodyText"]))
        story.append(Paragraph(f"Churn Rate: {kpis['churn_rate']:.2f}%", styles["BodyText"]))
        story.append(Paragraph(f"Revenue Lost (Monthly): ${kpis['revenue_lost']:,.0f}", styles["BodyText"]))
        story.append(Paragraph(f"High Risk Customers (>=80%): {kpis['high_risk_customers']:,.0f}", styles["BodyText"]))
        story.append(Paragraph(f"Expected Revenue at Risk (Monthly): ${kpis['revenue_at_risk']:,.0f}", styles["BodyText"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Model Performance", styles["Heading2"]))
        story.append(Paragraph(f"Accuracy: {metrics['accuracy']*100:.2f}%", styles["BodyText"]))
        story.append(Paragraph(f"Precision: {metrics['precision']*100:.2f}%", styles["BodyText"]))
        story.append(Paragraph(f"Recall: {metrics['recall']*100:.2f}%", styles["BodyText"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Recommendations", styles["Heading2"]))
        for r in recs:
            story.append(Paragraph(f"<b>{r['impact']}</b> — {r['title']}", styles["BodyText"]))
            story.append(Paragraph(f"Why: {r['why']}", styles["BodyText"]))
            story.append(Paragraph(f"Action: {r['action']}", styles["BodyText"]))
            story.append(Spacer(1, 8))

        doc.build(story)
        buffer.seek(0)
        return buffer.read()
    except Exception:
        return None


def kpi_card(label: str, value: str, delta: Optional[str] = None, tone: str = "neutral"):
    # Design rule: blue highlight; red only for churn alerts.
    delta_class = "tone-muted"
    if tone == "bad":
        delta_class = "tone-red"
    elif tone in {"good", "warn", "neutral"}:
        delta_class = "tone-blue"

    delta_html = f"<div class='kpi-delta {delta_class}'>{delta}</div>" if delta else ""

    st.markdown(
        f"""
        <div class="executive-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Customer Churn Dashboard",
        page_icon="📉",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_global_styles()

    if "dataset" not in st.session_state:
        st.session_state["dataset"] = None
    if "dataset_name" not in st.session_state:
        st.session_state["dataset_name"] = None

    header_left, header_filters, header_upload, header_actions = st.columns([3.0, 4.0, 2.2, 2.0])
    with header_left:
        st.markdown("# Customer Churn Dashboard")
        st.caption("Upload your CSV → automatic cleaning → churn prediction → executive insights")

    with header_filters:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        date_range = st.selectbox(
            "Date Range",
            ["Last 30 Days", "Last 90 Days", "Last 6 Months", "Last Year"],
            index=0,
        )

    with header_upload:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        st.markdown("<div class='actionbar-label'>Upload CSV</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            accept_multiple_files=False,
            help="Required columns: CustomerID, Gender, Age, Tenure, PlanType, PaymentMethod, MonthlyCharges, TotalCharges, SupportCalls, ContractType, Churn",
            key="header_uploader",
        )

    with header_actions:
        st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
        action_c1, action_c2 = st.columns(2)
        with action_c1:
            reset_clicked = st.button("Reset", use_container_width=True)
        with action_c2:
            export_clicked = st.button("Export PDF", use_container_width=True)

    with st.sidebar:
        st.subheader("Model")
        model_choice = st.selectbox("Choose model", ["Random Forest", "Logistic Regression"], index=0)

    if reset_clicked:
        st.session_state["dataset"] = None
        st.session_state["dataset_name"] = None

    if uploaded is not None:
        try:
            raw_df_uploaded = pd.read_csv(uploaded)
            st.session_state["dataset"] = raw_df_uploaded
            st.session_state["dataset_name"] = getattr(uploaded, "name", "uploaded.csv")
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

    if st.session_state["dataset"] is None:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.info("Upload a CSV file using the **Upload CSV** control in the top bar. Your dashboard will update automatically.")
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

        # Fallback uploader (some layouts can visually compress the top bar on small screens)
        fallback = st.file_uploader("Upload CSV (fallback)", type=["csv"], key="fallback_uploader")
        if fallback is not None:
            try:
                raw_df_uploaded = pd.read_csv(fallback)
                st.session_state["dataset"] = raw_df_uploaded
                st.session_state["dataset_name"] = getattr(fallback, "name", "uploaded.csv")
                st.rerun()
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                st.stop()

        st.stop()

    raw_df = st.session_state["dataset"]
    dataset_name = st.session_state["dataset_name"] or "dataset"

    aligned_df, missing, _ = align_and_validate_columns(raw_df)
    if missing:
        st.error("Missing required columns: " + ", ".join([f"'{m}'" for m in missing]))
        st.stop()

    cleaned_df, report = clean_data(aligned_df)

    if cleaned_df["Churn"].isna().any():
        st.error("Column 'Churn' contains values that could not be interpreted. Use Yes/No or 0/1.")
        st.stop()

    if cleaned_df["Churn"].nunique() < 2:
        st.warning("Churn column has only one class in your file. Model metrics may be unreliable.")

    trained = train_models(cleaned_df, model_choice)
    model = trained["model"]

    X_full = cleaned_df[trained["feature_cols"]].copy()
    churn_probability = model.predict_proba(X_full)[:, 1]

    scored = cleaned_df[["CustomerID", "MonthlyCharges", "Tenure", "PlanType", "PaymentMethod", "ContractType", "SupportCalls"]].copy()
    scored["churn_probability"] = churn_probability
    scored["risk_band"] = pd.cut(
        scored["churn_probability"],
        bins=[-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf],
        labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
    )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    preview_col, download_col = st.columns([3.5, 1.5])
    with preview_col:
        with st.expander(f"Dataset preview — {dataset_name}", expanded=False):
            st.dataframe(raw_df.head(25), use_container_width=True, hide_index=True)
    with download_col:
        st.download_button(
            "Download scored customers (CSV)",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="churn_scored_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

    plan_options = sorted(scored["PlanType"].dropna().unique().tolist()) if "PlanType" in scored.columns else []
    contract_options = sorted(scored["ContractType"].dropna().unique().tolist()) if "ContractType" in scored.columns else []
    gender_options = sorted(cleaned_df["Gender"].dropna().unique().tolist()) if "Gender" in cleaned_df.columns else []
    geography_col = None
    for cand in ["Geography", "Region", "State", "City", "Country"]:
        if cand in cleaned_df.columns:
            geography_col = cand
            break
    geography_options = sorted(cleaned_df[geography_col].dropna().unique().tolist()) if geography_col else []

    st.subheader("Filters")
    st.caption("Use filters to focus on specific segments. All charts and KPIs update automatically.")
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 1.2])
    with f1:
        date_range = st.selectbox("Date Range", ["Last 30 Days", "Last 90 Days", "Last 6 Months", "Last Year"], index=0)
    with f2:
        segment = st.multiselect("Customer Segment", options=gender_options, default=gender_options)
    with f3:
        selected_plans = st.multiselect("Plan Type", options=plan_options, default=plan_options)
    with f4:
        selected_geos = st.multiselect("Geography", options=geography_options, default=geography_options)

    # Note: Without a date column, Date Range is a UI filter placeholder for executive UX.
    mask = pd.Series(True, index=scored.index)
    if segment:
        mask &= cleaned_df["Gender"].isin(segment)
    if selected_plans:
        mask &= scored["PlanType"].isin(selected_plans)
    if geography_col and selected_geos:
        mask &= cleaned_df[geography_col].isin(selected_geos)

    scored_f = scored.loc[mask].copy()
    cleaned_f = cleaned_df.loc[mask].copy()

    kpis = compute_kpis(cleaned_f, scored_f)

    # Generate recommendations early so PDF export in header can use the latest filtered view
    recs = generate_recommendations(cleaned_f, scored_f)

    if export_clicked:
        pdf_bytes_header = make_pdf_bytes(kpis, trained["metrics"], recs)
        if pdf_bytes_header is None:
            st.warning("PDF export requires `reportlab`. Install it and restart to enable PDF export.")
        else:
            st.download_button(
                "Download PDF report",
                data=pdf_bytes_header,
                file_name="churn_executive_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    st.subheader("Executive Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("Total Customers", f"{kpis['total_customers']:,.0f}", delta="vs previous period", tone="neutral")
    with k2:
        churn_tone = "bad" if kpis["churn_rate"] >= 20 else "warn" if kpis["churn_rate"] >= 12 else "good"
        kpi_card("Churn Rate", f"{kpis['churn_rate']:.2f}%", delta="churn alert" if churn_tone == "bad" else "within range", tone=churn_tone)
    with k3:
        kpi_card("Revenue Lost (Monthly)", f"${kpis['revenue_lost']:,.0f}", delta="churn impact", tone="bad")
    with k4:
        kpi_card("High Risk Customers", f"{kpis['high_risk_customers']:,.0f}", delta=">= 80% risk", tone="warn")
    with k5:
        kpi_card("Expected Revenue at Risk", f"${kpis['revenue_at_risk']:,.0f}", delta="high-risk accounts", tone="bad")

    with st.expander("Data cleaning report", expanded=False):
        st.write(
            {
                "Input rows": report.input_rows,
                "Input columns": report.input_cols,
                "Duplicates removed": report.duplicates_removed,
                "Empty rows removed": report.rows_removed_empty,
                "Missing values fixed": report.missing_values_fixed,
                "Yes/No converted": report.yesno_converted,
                "Detected numeric": report.detected_numeric,
                "Detected categorical": report.detected_categorical,
            }
        )

    st.divider()

    st.subheader("Churn Insights")
    g1, g2, g3 = st.columns([1.3, 1.0, 1.0])
    with g1:
        # Trend proxy if no date column: bucket by tenure
        churn_by_tenure = cleaned_f.copy()
        churn_by_tenure["tenure_bucket"] = pd.cut(
            churn_by_tenure["Tenure"],
            bins=[-np.inf, 3, 6, 12, 24, 48, np.inf],
            labels=["0-3", "3-6", "6-12", "12-24", "24-48", "48+"],
        )
        trend = churn_by_tenure.groupby("tenure_bucket", observed=True)["Churn"].mean().reset_index()
        trend["churn_rate"] = trend["Churn"] * 100
        fig = px.line(trend, x="tenure_bucket", y="churn_rate", markers=True, title="Churn vs Tenure (proxy trend)")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with g2:
        seg = cleaned_f.groupby("PlanType")["Churn"].mean().sort_values(ascending=False).reset_index()
        seg["churn_rate"] = seg["Churn"] * 100
        fig = px.bar(seg, x="PlanType", y="churn_rate", title="Churn by Plan Type")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with g3:
        pay = cleaned_f.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False).reset_index()
        pay["churn_rate"] = pay["Churn"] * 100
        fig = px.bar(pay, x="PaymentMethod", y="churn_rate", title="Churn by Payment Method")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Prediction Panel")
    m1, m2, m3 = st.columns([1.0, 1.0, 1.2])

    with m1:
        metrics = trained["metrics"]
        st.markdown("**Model performance (holdout test set)**")
        st.write(
            {
                "Accuracy": f"{metrics['accuracy']*100:.2f}%",
                "Precision": f"{metrics['precision']*100:.2f}%",
                "Recall": f"{metrics['recall']*100:.2f}%",
            }
        )
        cm = np.array(metrics["confusion_matrix"])
        cm_fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix")
        cm_fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(cm_fig, use_container_width=True)

    with m2:
        dist = scored_f["risk_band"].value_counts().reindex(["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"], fill_value=0)
        dist_df = dist.reset_index()
        dist_df.columns = ["risk_band", "customers"]
        fig = px.bar(dist_df, x="risk_band", y="customers", title="Risk score distribution")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with m3:
        fi = get_feature_importance(trained)
        if len(fi):
            fig = px.bar(fi.iloc[::-1], x="importance", y="feature", orientation="h", title="Top drivers (feature importance)")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance not available for this model.")

    st.subheader("Top High-Risk Customers")
    top = scored_f.sort_values("churn_probability", ascending=False).head(10).copy()

    def _risk_reason(row):
        reasons = []
        if row.get("Tenure", 999) <= 6:
            reasons.append("Low tenure")
        if row.get("SupportCalls", 0) >= 3:
            reasons.append("High support calls")
        if str(row.get("ContractType", "")).lower().find("month") >= 0:
            reasons.append("Month-to-month")
        return ", ".join(reasons) if reasons else "Multiple factors"

    def _suggest_action(row):
        if row.get("SupportCalls", 0) >= 3:
            return "Proactive support outreach"
        if row.get("Tenure", 999) <= 6:
            return "Onboarding assistance"
        if str(row.get("ContractType", "")).lower().find("month") >= 0:
            return "Annual plan incentive"
        return "Retention offer"

    top["risk_score"] = (top["churn_probability"] * 100).round(1)
    top["reason"] = top.apply(_risk_reason, axis=1)
    top["suggested_action"] = top.apply(_suggest_action, axis=1)

    st.dataframe(
        top[["CustomerID", "risk_score", "reason", "suggested_action", "PlanType", "ContractType", "PaymentMethod", "Tenure", "MonthlyCharges"]],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Business Recommendations")
    for r in recs:
        tone = "🟢" if r["impact"] == "High Impact" else "🟡" if r["impact"] == "Medium Impact" else "🔴"
        st.markdown(f"### {tone} {r['title']}")
        st.markdown(f"**Why:** {r['why']}")
        st.markdown(f"**Action:** {r['action']}")

    st.divider()

    st.subheader("Export")
    pdf_bytes = make_pdf_bytes(kpis, trained["metrics"], recs)
    if pdf_bytes is None:
        st.warning("PDF export requires `reportlab`. Install it and restart to enable PDF export.")
    else:
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name="churn_executive_report.pdf",
            mime="application/pdf",
        )


if __name__ == "__main__":
    main()
