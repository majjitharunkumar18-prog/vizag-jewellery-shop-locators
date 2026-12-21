from pathlib import Path
from html import escape
from urllib.parse import quote_plus

import folium
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import DBSCAN
from streamlit_folium import st_folium

try:
    from streamlit_js_eval import get_geolocation
except ImportError:
    get_geolocation = None

st.set_page_config(page_title="Vizag Jewellery Finder", page_icon="💎", layout="wide")

# ---------- COLOURS AND STYLES ----------
THEME = {"theme.base": "light", "theme.primaryColor": "#6B1541",
         "theme.backgroundColor": "#FBFAF8",
         "theme.secondaryBackgroundColor": "#F3ECEF", "theme.textColor": "#231A20"}
if st.get_option("theme.primaryColor") != THEME["theme.primaryColor"]:
    for option, value in THEME.items():
        st._config.set_option(option, value)
    st.rerun()

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&display=swap');
h1,h2,h3 {font-family:'Marcellus',Georgia,serif; color:#6B1541 !important;}
h1 {border-bottom:3px solid #B8862B; padding-bottom:.4rem;}
[data-testid="stSidebar"] {background:#3D0C26;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {color:#F6E7C1 !important;}
[data-testid="stSidebar"] button p {color:#3D0C26 !important;}
[data-testid="stMetric"] {background:#fff; border-top:3px solid #B8862B;
    border-radius:6px; padding:12px 16px;}
[data-testid="stMetricValue"] {color:#6B1541;}
.stButton button, .stDownloadButton button, .stLinkButton a {
    background:#6B1541; border:1px solid #B8862B; border-radius:8px;}
.stButton button p, .stDownloadButton button p, .stLinkButton a p {
    color:#FFF4D6 !important; font-weight:600;}
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {
    background:#8E2258; border-color:#E0B24F;}
.banner {background:linear-gradient(100deg,#3D0C26,#8E2258); border-bottom:5px solid #D4A437;
    border-radius:12px; padding:22px 28px; margin-bottom:18px;}
.banner .title {font-family:'Marcellus',Georgia,serif; color:#F9DC8C; font-size:2.3rem;}
.banner .sub {color:#FFFFFF; font-size:1.05rem;}
[data-testid="stWidgetLabel"] p {font-weight:600;}
.stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p {color:#6B1541;}
.stTabs [aria-selected="true"] p {color:#8E2258; font-weight:700;}
</style>""", unsafe_allow_html=True)

CSV_NAME = "vizag_55_shops_demo.csv"
CSV_PATH = Path(__file__).parent / CSV_NAME
REQUIRED = ["Shop Name", "Area", "Address", "Phone", "Latitude", "Longitude", "Source URL"]
EARTH_RADIUS_KM = 6371.0088
NO_PHONE = "Not available"


# ---------- DATA ----------
def clean_data(raw):
    df = raw.copy()
    for col in REQUIRED:
        df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    names = {"dwaraka nagar": "Dwarakanagar", "dwarakanagar": "Dwarakanagar",
             "gajuwaka": "Gajuwaka", "new gajuwaka": "New Gajuwaka"}
    df["Area"] = df["Area"].map(lambda x: names.get(x.casefold(), x or "Unknown"))
    df["Phone"] = df["Phone"].replace("", NO_PHONE)
    for col, limit in [("Latitude", 90), ("Longitude", 180)]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[~df[col].between(-limit, limit), col] = np.nan
    df = df[df["Shop Name"].ne("")]
    key = df["Shop Name"].str.casefold() + "|" + df["Address"].str.casefold()
    return df[~key.duplicated()].reset_index(drop=True)


def distance_km(lat, lon, lats, lons):
    lat1, lon1 = np.radians([lat, lon])
    lat2, lon2 = np.radians(lats), np.radians(lons)
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def show_map(df, key, origin=None, cluster_col=None, radius=None):
    points = df.dropna(subset=["Latitude", "Longitude"])
    center = origin or ([points["Latitude"].mean(), points["Longitude"].mean()]
                        if len(points) else [17.72, 83.30])
    m = folium.Map(location=center, zoom_start=12, tiles=st.session_state["tiles"])
    colors = ["purple", "green", "blue", "orange", "darkred", "cadetblue"]
    for _, row in points.iterrows():
        color = "purple"
        if cluster_col:
            label = int(row[cluster_col])
            color = "gray" if label == -1 else colors[label % len(colors)]
        folium.Marker(
            [row["Latitude"], row["Longitude"]],
            tooltip=escape(row["Shop Name"]),
            popup=folium.Popup(f"<b>{escape(row['Shop Name'])}</b><br>{escape(row['Address'])}"
                               f"<br>Phone: {escape(row['Phone'])}", max_width=300),
            icon=folium.Icon(color=color),
        ).add_to(m)
    if origin:
        folium.Marker(origin, tooltip="You are searching from here",
                      icon=folium.Icon(color="red", icon="home")).add_to(m)
        if radius:
            folium.Circle(origin, radius=radius * 1000, color="#B8862B", fill=True,
                          fill_opacity=0.08).add_to(m)
    return st_folium(m, height=480, use_container_width=True, key=key,
                     returned_objects=["last_object_clicked_tooltip"])


def shop_card(i, row):
    with st.container(border=True):
        st.subheader(row["Shop Name"])
        distance = f"**{row['Distance (km)']:.2f} km** away, " if "Distance (km)" in row else ""
        st.write(f"{distance}{row['Area']}")
        st.caption(row["Address"])
        a, b, c = st.columns(3)
        query = quote_plus(f"{row['Shop Name']}, {row['Address']}")
        a.link_button("🧭 Directions", f"https://www.google.com/maps/dir/?api=1&destination={query}")
        if row["Phone"] != NO_PHONE:
            b.link_button("📞 Call", "tel:" + row["Phone"].replace(" ", ""))
        else:
            b.caption("Phone not listed")
        saved = st.session_state["saved"]
        shop_id = f"{row['Shop Name']}|{row['Address']}"
        if c.button("💛 Saved" if shop_id in saved else "🤍 Save", key=f"save_{i}"):
            saved.symmetric_difference_update({shop_id})
            st.rerun()


def download(label, df, name):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), name, "text/csv")


def table(df):
    st.dataframe(df, width="stretch", hide_index=True,
                 column_config={"Source URL": st.column_config.LinkColumn(display_text="Open")})


st.session_state.setdefault("saved", set())

# ---------- SIDEBAR ----------
with st.sidebar:
    st.title("💎 Vizag Jewellery")
    page = st.radio("Go to", ["🏠 Dashboard", "📍 Nearby Shops", "🗺️ Shop Map",
                              "📂 Raw Dataset", "🧹 Data Cleaning",
                              "🤖 Clustering", "📊 Analytics"])
    styles = {"Standard": "OpenStreetMap", "Light": "CartoDB positron", "Dark": "CartoDB dark_matter"}
    st.session_state["tiles"] = styles[st.selectbox("Map style", list(styles))]
    upload = st.file_uploader("Upload your own CSV", type=["csv"])
    st.write(f"💛 Saved shops: {len(st.session_state['saved'])}")

if upload is None and not CSV_PATH.exists():
    st.error(f"Place {CSV_NAME} beside this Python file or upload a CSV.")
    st.stop()
try:
    raw = pd.read_csv(upload if upload is not None else CSV_PATH, dtype=str,
                      keep_default_na=False, encoding="utf-8-sig")
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    st.stop()
missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(f"Missing columns: {', '.join(missing)}")
    st.stop()

clean = clean_data(raw)
mapped = clean.dropna(subset=["Latitude", "Longitude"])
counts = clean["Area"].value_counts().rename_axis("Area").reset_index(name="Shops")

st.markdown('<div class="banner"><div class="title">💎 Vizag Jewellery Finder</div>'
            '<div class="sub">Explore shop records, clean data and find nearby shops.</div></div>',
            unsafe_allow_html=True)
if upload is None:
    st.info("Demo dataset: some coordinates are simulated, so distances and clusters are "
            "for demonstration until shop locations are verified.")

# ---------- PAGES ----------
if page == "🏠 Dashboard":
    a, b, c, d = st.columns(4)
    a.metric("Total shops", len(clean))
    b.metric("Areas", clean["Area"].nunique())
    c.metric("Shops on map", len(mapped))
    d.metric("Phones listed", int(clean["Phone"].ne(NO_PHONE).sum()))
    st.subheader("Find a shop")
    text = st.text_input("Search by shop name, area or address", placeholder="Example: Tanishq")
    areas = st.multiselect("Filter by area", sorted(clean["Area"].unique()))
    view = clean
    if text:
        blob = clean["Shop Name"] + " " + clean["Area"] + " " + clean["Address"]
        view = view[blob.str.contains(text, case=False, regex=False)]
    if areas:
        view = view[view["Area"].isin(areas)]
    st.caption(f"{len(view)} shops found")
    table(view)
    saved_ids = clean["Shop Name"] + "|" + clean["Address"]
    saved_df = clean[saved_ids.isin(st.session_state["saved"])]
    if len(saved_df):
        st.subheader("Your saved shops")
        table(saved_df)
        download("Download saved shops", saved_df, "saved_shops.csv")

elif page == "📍 Nearby Shops":
    if mapped.empty:
        st.warning("No valid coordinates are available.")
        st.stop()
    mode = st.radio("Search from", ["Select an area", "Use my location", "Enter coordinates"],
                    horizontal=True)
    lat = lon = None
    if mode == "Select an area":
        area = st.selectbox("Your area", sorted(mapped["Area"].unique()))
        pts = mapped[mapped["Area"].eq(area)]
        lat, lon = float(pts["Latitude"].median()), float(pts["Longitude"].median())
    elif mode == "Enter coordinates":
        lat = st.number_input("Latitude", -90.0, 90.0, 17.7289, format="%.6f")
        lon = st.number_input("Longitude", -180.0, 180.0, 83.3147, format="%.6f")
    elif get_geolocation is None:
        st.warning("Run: pip install streamlit-js-eval, then restart the app.")
    else:
        location = get_geolocation()
        if location and "coords" in location:
            lat, lon = location["coords"]["latitude"], location["coords"]["longitude"]
            st.success("Location found.")
        else:
            st.info("Allow location access in your browser, or choose an area instead.")
    if lat is None:
        st.stop()
    if st.button("🔍 Find Nearby Shops", type="primary"):
        st.session_state["searched"] = True
    if not st.session_state.get("searched"):
        st.stop()

    a, b, c = st.columns(3)
    radius = a.slider("Distance (km)", 1, 20, 5)
    limit = b.slider("Number of shops", 3, 20, 6)
    phone_only = c.toggle("Only shops with phone")
    name = st.text_input("Search shop name")

    result = mapped.copy()
    result["Distance (km)"] = distance_km(lat, lon, result["Latitude"], result["Longitude"])
    result = result[result["Distance (km)"] <= radius]
    if phone_only:
        result = result[result["Phone"].ne(NO_PHONE)]
    if name:
        result = result[result["Shop Name"].str.contains(name, case=False, regex=False)]
    result = result.sort_values("Distance (km)").head(limit)

    if result.empty:
        st.info("No shops found. Increase the distance or clear the filters.")
    else:
        cards, on_map = st.tabs(["Shop cards", "Map"])
        with cards:
            cols = st.columns(2)
            for n, (i, row) in enumerate(result.iterrows()):
                with cols[n % 2]:
                    shop_card(i, row)
        with on_map:
            show_map(result, "nearby_map", [lat, lon], radius=radius)
        download("Download these results", result, "nearby_shops.csv")
        st.caption("Distances are straight-line estimates, not driving distances.")

elif page == "🗺️ Shop Map":
    area = st.selectbox("Filter by area", ["All areas"] + sorted(mapped["Area"].unique()))
    selected = mapped if area == "All areas" else mapped[mapped["Area"].eq(area)]
    st.caption(f"{len(selected)} shops. Click a marker to see its details below the map.")
    clicked = (show_map(selected, "all_map") or {}).get("last_object_clicked_tooltip")
    if clicked:
        for i, row in selected[selected["Shop Name"].map(escape).eq(clicked)].iterrows():
            shop_card(i, row)

elif page == "📂 Raw Dataset":
    st.write(f"Original records: {len(raw)}")
    table(raw)
    download("Download raw CSV", raw, "raw_shops.csv")

elif page == "🧹 Data Cleaning":
    a, b, c = st.columns(3)
    a.metric("Before cleaning", len(raw))
    b.metric("After cleaning", len(clean))
    c.metric("Removed rows", len(raw) - len(clean))
    st.write("Cleaning removes extra spaces and duplicate branches, standardizes area names, "
             "fills missing phone numbers and validates coordinates.")
    before, after = st.tabs(["Before", "After"])
    with before:
        table(raw)
    with after:
        table(clean)
    st.subheader("Missing values after cleaning")
    st.dataframe(clean.isna().sum().rename("Missing"), width="stretch")
    download("Download cleaned CSV", clean, "cleaned_shops.csv")

elif page == "🤖 Clustering":
    if len(mapped) < 2:
        st.warning("At least two records with coordinates are needed.")
        st.stop()
    eps = st.slider("Neighbourhood radius (km)", 0.1, 5.0, 1.0, 0.1)
    min_samples = st.slider("Minimum shops per cluster", 2, 10, 3)
    clustered = mapped.copy()
    model = DBSCAN(eps=eps / EARTH_RADIUS_KM, min_samples=min_samples, metric="haversine")
    clustered["Cluster"] = model.fit_predict(np.radians(clustered[["Latitude", "Longitude"]].to_numpy()))
    labels = clustered["Cluster"]
    a, b, c = st.columns(3)
    a.metric("Clusters", labels[labels >= 0].nunique())
    b.metric("Grouped shops", int((labels >= 0).sum()))
    c.metric("Noise points", int((labels == -1).sum()))
    show_map(clustered, "cluster_map", cluster_col="Cluster")
    st.caption("Cluster -1 (grey) means noise.")
    table(clustered[["Shop Name", "Area", "Cluster", "Latitude", "Longitude"]])
    download("Download cluster results", clustered, "shop_clusters.csv")

else:
    top = st.slider("Areas to show", 1, max(len(counts), 2), min(10, len(counts)))
    st.subheader("Shops by area")
    st.bar_chart(counts.head(top).set_index("Area"), color="#6B1541")
    table(counts)
    st.subheader("Data coverage")
    phones = int(clean["Phone"].ne(NO_PHONE).sum())
    st.progress(len(mapped) / max(len(clean), 1), text=f"Coordinates: {len(mapped)} of {len(clean)}")
    st.progress(phones / max(len(clean), 1), text=f"Phone numbers: {phones} of {len(clean)}")
    st.bar_chart(pd.DataFrame(
        {"Available": [len(mapped), phones],
         "Unavailable": [len(clean) - len(mapped), len(clean) - phones]},
        index=["Coordinates", "Phone"]), color=["#6B1541", "#D4A437"])
