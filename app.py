import math
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="Car Crash Atlas", layout="wide")

DATA_PATH = "car_crashes.csv"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

    :root {
      --bg-1: #f5f9ff;
      --bg-2: #e9f1ff;
      --bg-3: #dbe9ff;
      --card: #ffffff;
      --accent: #1e4bd1;
      --accent-2: #2c7bff;
      --accent-3: #5ab0ff;
      --text: #0e1c3a;
      --muted: #4c5d7a;
      --border: rgba(30, 75, 209, 0.15);
    }

    .stApp {
      background: radial-gradient(1200px 800px at 10% 10%, #ffffff 0%, var(--bg-1) 40%, var(--bg-2) 100%);
      color: var(--text);
      font-family: "Space Grotesk", sans-serif;
    }
    h1, h2, h3, h4 {
      font-family: "DM Serif Display", serif;
      color: #0a1b3b;
      letter-spacing: 0.4px;
    }
    .hero {
      background: linear-gradient(135deg, rgba(30,75,209,0.12), rgba(90,176,255,0.25));
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 20px 24px;
      position: relative;
      overflow: hidden;
      animation: floatIn 900ms ease both;
      box-shadow: 0 18px 40px rgba(30, 75, 209, 0.12);
    }
    .hero:after {
      content: "";
      position: absolute;
      width: 360px;
      height: 360px;
      border-radius: 50%;
      right: -120px;
      top: -140px;
      background: radial-gradient(circle, rgba(90,176,255,0.5), rgba(90,176,255,0));
      filter: blur(2px);
      animation: pulseGlow 4s ease-in-out infinite;
    }
    .pill {
      display: inline-block;
      padding: 6px 12px;
      border-radius: 999px;
      background: rgba(30, 123, 255, 0.12);
      color: #1e4bd1;
      font-size: 12px;
      letter-spacing: 0.6px;
      text-transform: uppercase;
      border: 1px solid rgba(30, 75, 209, 0.2);
    }
    .card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px 18px;
      box-shadow: 0 10px 24px rgba(30, 75, 209, 0.12);
      animation: fadeUp 800ms ease both;
    }
    .metric-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px 16px;
      box-shadow: 0 10px 22px rgba(30, 75, 209, 0.1);
      animation: floatIn 700ms ease both;
    }
    .glow {
      text-shadow: 0 0 16px rgba(90, 176, 255, 0.6);
    }
    .fade-up { animation: fadeUp 800ms ease both; }
    .stPlotlyChart { animation: fadeUp 800ms ease both; }
    /* Interactive inputs */
    .stButton>button, .stDownloadButton>button, .stForm button, .stTextInput input,
    .stSelectbox div[data-baseweb="select"], .stMultiSelect div[data-baseweb="select"],
    .stSlider div[role="slider"], .stNumberInput input, .stDateInput input {
      transition: all 220ms ease;
      border-radius: 12px;
    }
    .stButton>button, .stDownloadButton>button, .stForm button {
      background: linear-gradient(135deg, #1e4bd1, #2c7bff);
      color: white;
      border: 0;
      box-shadow: 0 12px 26px rgba(30, 75, 209, 0.25);
    }
    .stButton>button:hover, .stDownloadButton>button:hover, .stForm button:hover {
      transform: translateY(-2px) scale(1.05);
      box-shadow: 0 18px 34px rgba(30, 75, 209, 0.35);
    }
    .stButton>button:active, .stDownloadButton>button:active, .stForm button:active {
      transform: translateY(1px) scale(0.99);
    }
    .stSelectbox div[data-baseweb="select"], .stMultiSelect div[data-baseweb="select"] {
      background: #ffffff;
      border: 1px solid var(--border);
      box-shadow: inset 0 0 0 1px rgba(255,255,255,0.6);
    }
    .stSelectbox div[data-baseweb="select"]:hover,
    .stMultiSelect div[data-baseweb="select"]:hover {
      transform: translateY(-2px) scale(1.02);
      border-color: rgba(30, 75, 209, 0.45);
      box-shadow: 0 14px 26px rgba(30, 75, 209, 0.15);
    }
    .stSelectbox div[data-baseweb="select"] * ,
    .stMultiSelect div[data-baseweb="select"] * {
      color: var(--text) !important;
    }
    .stMultiSelect span[data-baseweb="tag"] {
      background: rgba(30, 123, 255, 0.12);
      color: #1e4bd1;
      border: 1px solid rgba(30, 75, 209, 0.25);
    }
    .stSlider .rc-slider-track {
      background: linear-gradient(90deg, #1e4bd1, #2c7bff);
    }
    .stSlider .rc-slider-handle {
      border: 2px solid #1e4bd1;
      box-shadow: 0 0 12px rgba(30,75,209,0.45);
      animation: pulseGlow 2.2s ease-in-out infinite;
    }
    .stSlider .rc-slider-handle:focus,
    .stSlider .rc-slider-handle:hover {
      transform: scale(1.12);
    }
    .stNumberInput input, .stTextInput input, .stDateInput input {
      background: #ffffff;
      color: var(--text);
      border: 1px solid var(--border);
    }
    .stNumberInput input:focus, .stTextInput input:focus, .stDateInput input:focus {
      border-color: rgba(30, 123, 255, 0.6);
      box-shadow: 0 0 0 3px rgba(30, 123, 255, 0.18);
    }
    /* Sidebar anim */
    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #ffffff, #eaf2ff);
      border-right: 1px solid var(--border);
      animation: slideIn 700ms ease both;
    }
    @keyframes slideIn {
      from { transform: translateX(-12px); opacity: 0; }
      to { transform: translateX(0); opacity: 1; }
    }
    @keyframes fadeUp {
      from { transform: translateY(12px); opacity: 0; }
      to { transform: translateY(0); opacity: 1; }
    }
    @keyframes floatIn {
      0% { transform: translateY(14px) scale(0.98); opacity: 0; }
      100% { transform: translateY(0) scale(1); opacity: 1; }
    }
    @keyframes pulseGlow {
      0%, 100% { transform: scale(1); opacity: 0.75; }
      50% { transform: scale(1.08); opacity: 1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


df = load_data(DATA_PATH)
numeric_cols = [
    "total",
    "speeding",
    "alcohol",
    "not_distracted",
    "no_previous",
    "ins_premium",
    "ins_losses",
]

st.markdown(
    """
    <div class="hero">
        <div class="pill">Crash Safety Intelligence</div>
        <h1 class="glow">Car Crash Atlas</h1>
        <div class="fade-up">Interactive analytics, machine learning, and spatial exploration of U.S. crash risk factors.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

STATE_NAMES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

st.sidebar.header("Controls")
st.sidebar.caption("Filter data and tune models")
state_options = [STATE_NAMES.get(code, code) for code in df["abbrev"].tolist()]
state_map = {STATE_NAMES.get(code, code): code for code in df["abbrev"].tolist()}
state_filter_names = st.sidebar.multiselect(
    "States",
    state_options,
    default=state_options,
)
cluster_k = st.sidebar.slider("K-Means clusters", 2, 6, 3)
train_size = st.sidebar.slider("Train size", 0.5, 0.9, 0.8, 0.05)
top_n = st.sidebar.slider("Top N states", 5, 20, 10)

state_filter = [state_map[name] for name in state_filter_names]
work_df = df[df["abbrev"].isin(state_filter)].reset_index(drop=True)


def kpi(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div style="color: var(--muted); font-size: 12px;">{label}</div>
          <div style="font-size: 26px; font-weight: 600;">{value}</div>
          <div style="color: var(--muted); font-size: 12px;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown("## Snapshot")
row = st.columns(4)
with row[0]:
    kpi("Avg Total", f"{work_df['total'].mean():.2f}", "crashes per billion miles")
with row[1]:
    kpi("Avg Speeding", f"{work_df['speeding'].mean():.2f}", "share of speeding")
with row[2]:
    kpi("Avg Alcohol", f"{work_df['alcohol'].mean():.2f}", "share of alcohol")
with row[3]:
    kpi("Avg Insurance Losses", f"{work_df['ins_losses'].mean():.2f}", "losses per insured driver")

tabs = st.tabs(["Overview", "Geography", "Drivers", "ML Lab", "Data"])

with tabs[0]:
    st.markdown("## Overview")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("### Crash Factors by State")
        melted = work_df.melt(
            id_vars=["abbrev"],
            value_vars=["speeding", "alcohol", "not_distracted", "no_previous"],
            var_name="factor",
            value_name="value",
        )
        fig = px.bar(
            melted,
            x="abbrev",
            y="value",
            color="factor",
            barmode="group",
            color_discrete_sequence=["#1e4bd1", "#2c7bff", "#5ab0ff", "#8ed0ff"],
        )
        fig.update_layout(
            height=420,
            legend_title="Factor",
            xaxis_title="State",
            yaxis_title="Rate",
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("### Distribution of Total Crashes")
        fig2 = px.histogram(
            work_df,
            x="total",
            nbins=18,
            color_discrete_sequence=["#2c7bff"],
        )
        fig2.update_layout(
            height=420,
            template="plotly_white",
            xaxis_title="Total",
            yaxis_title="Count",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns([1, 1])
    with c3:
        st.markdown("### Insurance Premiums vs Losses")
        fig3 = px.scatter(
            work_df,
            x="ins_premium",
            y="ins_losses",
            size="total",
            color="alcohol",
            hover_name="abbrev",
            color_continuous_scale="Blues",
        )
        fig3.update_layout(
            height=380,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        st.markdown("### Correlation Heatmap")
        cor = work_df[numeric_cols].corr()
        fig4 = go.Figure(
            data=go.Heatmap(
                z=cor.values,
                x=cor.columns,
                y=cor.index,
                colorscale="Blues",
                zmin=-1,
                zmax=1,
            )
        )
        fig4.update_layout(
            height=380,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig4, use_container_width=True)

with tabs[1]:
    st.markdown("## Geography")
    st.markdown("<div class='card'>Visualize how risk spreads across the U.S.</div>", unsafe_allow_html=True)

    geo_metric = st.selectbox(
        "Map metric",
        ["total", "speeding", "alcohol", "not_distracted", "no_previous", "ins_premium", "ins_losses"],
        index=0,
    )
    fig5 = px.choropleth(
        work_df,
        locations="abbrev",
        locationmode="USA-states",
        color=geo_metric,
        scope="usa",
        color_continuous_scale="Turbo",
        hover_name="abbrev",
    )
    fig5.update_layout(
        height=520,
        template="plotly_white",
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(color="#0e1c3a"),
    )
    st.plotly_chart(fig5, use_container_width=True)

with tabs[2]:
    st.markdown("## Drivers and Rankings")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### Top States by Total Crashes")
        top_states = work_df.sort_values("total", ascending=False).head(top_n)
        fig6 = px.bar(
            top_states,
            x="total",
            y="abbrev",
            orientation="h",
            color="total",
            color_continuous_scale="Blues",
        )
        fig6.update_layout(
            height=420,
            template="plotly_white",
            yaxis_title="State",
            xaxis_title="Total",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig6, use_container_width=True)

    with right:
        st.markdown("### Average Factor Radar")
        avg = work_df[["speeding", "alcohol", "not_distracted", "no_previous"]].mean()
        fig7 = go.Figure()
        fig7.add_trace(
            go.Scatterpolar(
                r=avg.values,
                theta=avg.index,
                fill="toself",
                line_color="#1e4bd1",
            )
        )
        fig7.update_layout(
            height=420,
            template="plotly_white",
            polar=dict(radialaxis=dict(visible=True, range=[0, avg.max() * 1.2])),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig7, use_container_width=True)

    st.markdown("### Factor Spread by State")
    fig8 = px.box(
        work_df.melt(
            id_vars=["abbrev"],
            value_vars=["speeding", "alcohol", "not_distracted", "no_previous"],
            var_name="factor",
            value_name="value",
        ),
        x="factor",
        y="value",
        color="factor",
        color_discrete_sequence=["#1e4bd1", "#2c7bff", "#5ab0ff", "#8ed0ff"],
    )
    fig8.update_layout(
        height=360,
        template="plotly_white",
        xaxis_title="Factor",
        yaxis_title="Rate",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(color="#0e1c3a"),
    )
    st.plotly_chart(fig8, use_container_width=True)

with tabs[3]:
    st.markdown("## Machine Learning Lab")
    ml_left, ml_right = st.columns([1, 1])

    with ml_left:
        st.markdown("### Clustering States")
        X = work_df[numeric_cols].values
        X_scaled = StandardScaler().fit_transform(X)
        kmeans = KMeans(n_clusters=cluster_k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        work_df = work_df.copy()
        work_df["cluster"] = labels

        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        work_df["pc1"] = X_pca[:, 0]
        work_df["pc2"] = X_pca[:, 1]

        sil = silhouette_score(X_scaled, labels) if len(np.unique(labels)) > 1 else float("nan")
        st.markdown(f"<div class='card'>Silhouette score: <b>{sil:.3f}</b></div>", unsafe_allow_html=True)

        fig9 = px.scatter(
            work_df,
            x="pc1",
            y="pc2",
            color="cluster",
            hover_name="abbrev",
            color_continuous_scale="Blues",
            title="Clusters (PCA projection)",
        )
        fig9.update_layout(
            height=380,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig9, use_container_width=True)

    with ml_right:
        st.markdown("### Predicting Total Crashes")
        features = ["speeding", "alcohol", "not_distracted", "no_previous", "ins_premium", "ins_losses"]
        X = work_df[features]
        y = work_df["total"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)

        st.markdown(
            f"<div class='card'>R2: <b>{r2:.3f}</b> &nbsp;|&nbsp; MAE: <b>{mae:.3f}</b></div>",
            unsafe_allow_html=True,
        )

        coef_df = pd.DataFrame({"feature": features, "coefficient": model.coef_})
        fig10 = px.bar(
            coef_df,
            x="feature",
            y="coefficient",
            color="coefficient",
            color_continuous_scale="RdBu",
            title="Feature Impact (Linear Regression)",
        )
        fig10.update_layout(
            height=380,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            font=dict(color="#0e1c3a"),
        )
        st.plotly_chart(fig10, use_container_width=True)

with tabs[4]:
    st.markdown("## Dataset")
    st.dataframe(work_df, use_container_width=True, height=360)
    st.markdown(
        "<div class='fade-up' style='color: var(--muted);'>Use the sidebar to filter states and recompute models instantly.</div>",
        unsafe_allow_html=True,
    )
