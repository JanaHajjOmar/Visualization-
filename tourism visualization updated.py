
import streamlit as st
import pandas as pd
import numpy as np
import re
import plotly.express as px

st.set_page_config(page_title="Tourism Facilities Explorer", layout="wide")

st.title("🏝️ Tourism Facilities Explorer")
st.caption("Interactive insights on cafés, restaurants, hotels, and co‑occurrence patterns — upload your CSV to begin.")

# ===============================
# Helpers
# ===============================
def detect_column(df, candidates, regex=None, required=True):
    """
    Try to find a column by exact candidates first, then optional regex.
    Returns the first match or None (if required=False).
    """
    cols = list(df.columns)
    # exact match first (case-insensitive)
    for c in candidates:
        for col in cols:
            if str(col).strip().lower() == c.strip().lower():
                return col
    # regex match
    if regex is not None:
        pattern = re.compile(regex, re.I)
        for col in cols:
            if pattern.search(str(col)):
                return col
    if required:
        raise ValueError(f"Required column not found. Tried candidates={candidates} regex={regex}")
    return None

def get_numeric(df, col):
    s = pd.to_numeric(df[col], errors="coerce")
    return s

def detect_exists_pairs(df):
    """
    Detect pairs like "<Feature> - exists" and "<Feature> - does not exist".
    Returns: features list, exists_map, not_exists_map
    """
    exists_cols = [c for c in df.columns if re.search(r"\s-\s*exists$", str(c), re.I)]
    not_exists_cols = [c for c in df.columns if re.search(r"\s-\s*does\s*not\s*exist$", str(c), re.I)]

    def base_name(col):
        return re.sub(r"\s-\s*(exists|does\s*not\s*exist)$", "", str(col), flags=re.I).strip()

    exists_map = {base_name(c): c for c in exists_cols}
    not_exists_map = {base_name(c): c for c in not_exists_cols}
    features = sorted(set(exists_map.keys()) & set(not_exists_map.keys()))
    # coerce to {0,1}
    for b in features:
        for c in (exists_map[b], not_exists_map[b]):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0,1).astype(int)
    return features, exists_map, not_exists_map

def jaccard_matrix(X):
    A = X.values
    n1 = A.sum(axis=0, keepdims=True)          # (1, F)
    n11 = (A.T @ A).astype(float)              # (F, F)
    union = (n1 + n1.T) - n11
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(union > 0, n11 / union, 0.0)
    return pd.DataFrame(J, index=X.columns, columns=X.columns)

# ===============================
# File uploader
# ===============================
uploaded = st.file_uploader("Upload your CSV file", type=["csv"])

if not uploaded:
    st.info("Upload a CSV to view the visuals. Expected columns include **Town**, **Tourism Index**, and totals like **Total number of cafes/restaurants/hotels**, plus binary columns like '**… - exists**' / '**… - does not exist**'.")
    st.stop()

df = pd.read_csv(uploaded)

# ===============================
# Column detection
# ===============================
# Town
TOWN_COL = detect_column(df, ["Town"], regex=r"\b(town|city|district|area|governorate)\b")

# Key totals
CAF_COL  = detect_column(df, ["Total number of cafes"], regex=r"\b(total\s+number\s+of\s+caf[eé]s?)\b")
RES_COL  = detect_column(df, ["Total number of restaurants"], regex=r"\b(total\s+number\s+of\s+restaurants?)\b")
HOT_COL  = detect_column(df, ["Total number of hotels"], regex=r"\b(total\s+number\s+of\s+hotels?)\b", required=False)

# Tourism index
INDEX_COL = detect_column(df, ["Tourism Index"], regex=r"\b(index|score)\b")

# Coerce numerics
for c in [CAF_COL, RES_COL, HOT_COL, INDEX_COL]:
    if c is not None:
        df[c] = get_numeric(df, c)

# Existence pairs for heatmap
features, exists_map, not_exists_map = detect_exists_pairs(df)

# ===============================
# Sidebar controls
# ===============================
st.sidebar.header("Controls")
top_n = st.sidebar.slider("Top N towns (for Top‑N visuals)", min_value=5, max_value=20, value=10, step=1)
metric_for_top = st.sidebar.selectbox("Top‑N by:", ["Tourism Index", "Total number of cafes", "Total number of restaurants"] + ([HOT_COL] if HOT_COL else []), index=0)

# ===============================
# 1) Top Towns by Cafés and Restaurants (merged grouped bars)
# ===============================
st.subheader("Top Towns by Cafés and Restaurants")

# Aggregate per town in case of duplicates
agg_food = (
    df.groupby(TOWN_COL, dropna=False)[[CAF_COL, RES_COL]]
      .sum()
      .reset_index()
      .fillna(0)
)

# Rank towns separately for each metric
agg_food["rank_cafes"] = agg_food[CAF_COL].rank(method="first", ascending=False)
agg_food["rank_rest"]  = agg_food[RES_COL].rank(method="first", ascending=False)

# Keep top-N by either cafés or restaurants
mask_top = (agg_food["rank_cafes"] <= top_n) | (agg_food["rank_rest"] <= top_n)
top_food = agg_food.loc[mask_top].copy()
top_food["best_rank"] = top_food[["rank_cafes", "rank_rest"]].min(axis=1)
top_food = top_food.sort_values(["best_rank", CAF_COL, RES_COL], ascending=[True, False, False])

# Long format for grouped bars
food_long = top_food.melt(id_vars=[TOWN_COL], value_vars=[CAF_COL, RES_COL], var_name="Category", value_name="Count")
food_long["Category"] = food_long["Category"].replace({
    CAF_COL: "Cafés",
    RES_COL: "Restaurants"
})

fig1 = px.bar(
    food_long,
    x=TOWN_COL, y="Count",
    color="Category",
    barmode="group",
    title="Top Towns by Cafés and Restaurants"
)
fig1.update_layout(xaxis_title="Town", yaxis_title="Count", hovermode="x unified", bargap=0.2)
fig1.update_xaxes(tickangle=45, tickfont=dict(size=10))
st.plotly_chart(fig1, use_container_width=True)

# ===============================
# 2) Hotels/Restaurants/Cafés in Top‑N Towns by Tourism Index
# ===============================
st.subheader(f"Number of Hotels, Restaurants, and Cafés in Top {top_n} Towns by Tourism Index")

# Aggregate by town for index and totals
agg_all = (
    df.groupby(TOWN_COL, dropna=False)[[INDEX_COL, CAF_COL, RES_COL] + ([HOT_COL] if HOT_COL else [])]
      .agg({INDEX_COL: "mean", CAF_COL: "sum", RES_COL: "sum", **({HOT_COL: "sum"} if HOT_COL else {})})
      .reset_index()
      .dropna(subset=[INDEX_COL])
)

top_by_index = agg_all.sort_values(INDEX_COL, ascending=False).head(top_n)

# Melt for grouped bars
value_cols = [c for c in [HOT_COL, RES_COL, CAF_COL] if c is not None]
display_map = {CAF_COL: "Cafés", RES_COL: "Restaurants"}
if HOT_COL: display_map[HOT_COL] = "Hotels"

long_top = top_by_index.melt(id_vars=[TOWN_COL, INDEX_COL], value_vars=value_cols, var_name="Category", value_name="Count")
long_top["Category"] = long_top["Category"].map(display_map)

fig2 = px.bar(
    long_top,
    x=TOWN_COL, y="Count",
    color="Category",
    barmode="group",
    title=f"Facilities in Top {top_n} Towns by Tourism Index"
)
fig2.update_layout(xaxis_title="Town", yaxis_title="Count", hovermode="x unified", bargap=0.2)
fig2.update_xaxes(tickangle=45, tickfont=dict(size=10))
st.plotly_chart(fig2, use_container_width=True)

# ===============================
# 3) Facility Co-occurrence Heatmap (Jaccard on 'exists' binaries)
# ===============================
st.subheader("Facility Co-occurrence Heatmap (Jaccard)")

if len(features) == 0:
    st.info("No binary '... - exists' / '... - does not exist' pairs detected. Please ensure your CSV contains such columns.")
else:
    # Binary matrix X using 'exists' columns
    X = pd.DataFrame({b: df[exists_map[b]].astype(int).values for b in features})
    
    # Adaptive slider bounds
    max_feat = min(30, len(features))
    min_feat = 2 if len(features) < 5 else 5
    default_feat = min(20, max_feat)
    
    k = st.slider(
        "Max features (by prevalence)",
        min_value=min_feat,
        max_value=max_feat,
        value=default_feat,
        step=1
    )
    
    topk_features = X.sum().sort_values(ascending=False).head(k).index
    Xk = X[topk_features]

    # Jaccard matrix
    A = Xk.values
    n1 = A.sum(axis=0, keepdims=True)
    n11 = (A.T @ A).astype(float)
    union = (n1 + n1.T) - n11
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(union > 0, n11 / union, 0.0)
    J = pd.DataFrame(J, index=Xk.columns, columns=Xk.columns)

    fig3 = px.imshow(
        J,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title="Co-occurrence Heatmap (Jaccard)"
    )
    fig3.update_layout(xaxis_title="Facility", yaxis_title="Facility")
    st.plotly_chart(fig3, use_container_width=True)


# ===============================
# Footer / data peek
# ===============================
with st.expander("Preview first 20 rows"):
    st.dataframe(df.head(20))
