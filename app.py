import streamlit as st
import pandas as pd
import numpy as np
import folium
import requests
import html
from math import radians, sin, cos, asin, sqrt
from pathlib import Path
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from streamlit_geolocation import streamlit_geolocation
from streamlit_folium import st_folium
import plotly.express as px

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Vizag Jewellery GeoFinder",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- PREMIUM UI --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#07111f 0%,#0b1728 55%,#101c30 100%); color:#edf3fb;}
[data-testid="stSidebar"] {background:#0b1626; border-right:1px solid #20344b;}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:#f5f7fb;}
.hero {padding:26px 28px; border:1px solid #29415b; border-radius:20px;
background:linear-gradient(115deg,rgba(17,39,62,.98),rgba(22,48,69,.88));
box-shadow:0 12px 35px rgba(0,0,0,.22); margin-bottom:18px;}
.hero-kicker {color:#45d6c5; letter-spacing:2px; font-size:11px; font-weight:800;}
.hero-title {font-family:'Manrope'; font-size:32px; font-weight:800; margin:5px 0; color:#fff;}
.hero-sub {color:#b8c8d9; font-size:14px;}
.metric-card {background:linear-gradient(145deg,#13263b,#102033); border:1px solid #29415b;
border-radius:16px; padding:17px 18px; min-height:105px;}
.metric-label {color:#9db2c8; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:1px;}
.metric-value {font-family:'Manrope'; font-size:27px; font-weight:800; color:#f5c76b; margin-top:5px;}
.metric-note {color:#8fa5ba; font-size:11px; margin-top:2px;}
.section-head {font-family:'Manrope'; color:#f4c76b; font-weight:800; font-size:18px; margin:12px 0 8px;}
div.stButton > button {background:linear-gradient(90deg,#d9a94f,#f2d18a); color:#101827;
border:0; border-radius:10px; font-weight:800; min-height:42px;}
div.stButton > button:hover {background:#ffe0a0; color:#101827; border:0;}
.stDownloadButton button {background:#173b4a; color:#e8ffff; border:1px solid #2b7881; border-radius:10px;}
div[data-testid="stDataFrame"] {border:1px solid #29415b; border-radius:12px;}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {background:#12243a; border-color:#29415b;}
.small-muted {color:#9db2c8; font-size:12px;}
</style>
""", unsafe_allow_html=True)

VIZAG_CENTER = (17.7126, 83.2185)
DATA_FILE = Path(__file__).parent / "vizag_jewellery_shops_verified_starter.csv"

REQUIRED_COLUMNS = [
    "Shop_ID", "Shop_Name", "Address", "Area", "Phone",
    "Latitude", "Longitude", "Source", "Last_Verified"
]

# -------------------- HELPERS --------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two coordinates, in kilometres."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    return 6371 * 2 * asin(sqrt(a))

def clean_dataset(data):
    data = data.copy()
    for col in REQUIRED_COLUMNS:
        if col not in data.columns:
            data[col] = ""
    for col in ["Shop_ID", "Shop_Name", "Address", "Area", "Phone", "Source"]:
        data[col] = data[col].fillna("").astype(str).str.strip()
    data["Latitude"] = pd.to_numeric(data["Latitude"], errors="coerce")
    data["Longitude"] = pd.to_numeric(data["Longitude"], errors="coerce")
    data["Last_Verified"] = data["Last_Verified"].fillna("").astype(str)
    data = data.drop_duplicates(subset=["Shop_Name", "Address"], keep="first")
    data = data[data["Shop_Name"].ne("") & data["Address"].ne("")]
    return data.reset_index(drop=True)

def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return clean_dataset(pd.read_csv(uploaded_file))
    if DATA_FILE.exists():
        return clean_dataset(pd.read_csv(DATA_FILE))
    return pd.DataFrame(columns=REQUIRED_COLUMNS)

def add_distance(data, user_lat, user_lon):
    data = data.copy()
    valid = data["Latitude"].notna() & data["Longitude"].notna()
    data["Distance_km"] = np.nan
    data.loc[valid, "Distance_km"] = data.loc[valid].apply(
        lambda r: haversine_km(user_lat, user_lon, r["Latitude"], r["Longitude"]), axis=1
    )
    return data

def geocode_missing(data):
    """Geocode missing shop coordinates using OpenStreetMap Nominatim.
    This is a one-time/manual action and is rate-limited; it is not a live feed.
    """
    geolocator = Nominatim(user_agent="vizag_jewellery_geofinder_student_project")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1, swallow_exceptions=True)
    data = data.copy()
    total = int((data["Latitude"].isna() | data["Longitude"].isna()).sum())
    progress = st.progress(0)
    status = st.empty()
    done = 0
    for idx, row in data.iterrows():
        if pd.notna(row["Latitude"]) and pd.notna(row["Longitude"]):
            continue
        query = f'{row["Address"]}, Visakhapatnam, Andhra Pradesh, India'
        try:
            loc = geocode(query, timeout=15)
            if loc:
                data.at[idx, "Latitude"] = loc.latitude
                data.at[idx, "Longitude"] = loc.longitude
        except Exception:
            pass
        done += 1
        progress.progress(min(done / max(total, 1), 1.0))
        status.caption(f"Checking address {done} of {total}...")
    status.caption("Coordinate lookup finished. Please verify map pins before using distances.")
    return data

def make_map(data, user_location=None):
    if user_location:
        center = (user_location[0], user_location[1])
        zoom = 12 if 17.0 < user_location[0] < 18.5 and 82.5 < user_location[1] < 84.0 else 6
    elif data["Latitude"].notna().any():
        center = (data["Latitude"].dropna().mean(), data["Longitude"].dropna().mean())
        zoom = 12
    else:
        center, zoom = VIZAG_CENTER, 11

    m = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB dark_matter", control_scale=True)

    if user_location:
        folium.Marker(
            user_location, tooltip="Your current location",
            popup="Your current location (browser permission granted)",
            icon=folium.Icon(color="green", icon="user", prefix="fa")
        ).add_to(m)
        folium.Circle(user_location, radius=250, color="#38d6c5",
                      fill=True, fill_opacity=0.12, tooltip="Approx. 250 m area").add_to(m)

    valid = data.dropna(subset=["Latitude", "Longitude"])
    for _, r in valid.iterrows():
        dist_text = f'<br><b>Distance:</b> {r["Distance_km"]:.2f} km' if "Distance_km" in r and pd.notna(r["Distance_km"]) else ""
        popup_html = (
            f'<div style="font-family:Arial;min-width:190px">'
            f'<b>{html.escape(str(r["Shop_Name"]))}</b><br>'
            f'{html.escape(str(r["Area"]))}<br>'
            f'{html.escape(str(r["Address"]))}{dist_text}</div>'
        )
        folium.Marker(
            [r["Latitude"], r["Longitude"]],
            tooltip=str(r["Shop_Name"]),
            popup=folium.Popup(popup_html, max_width=300),
            icon=folium.Icon(color="orange", icon="shopping-bag", prefix="fa")
        ).add_to(m)
    return m

# -------------------- HEADER --------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">GEOSPATIAL INTELLIGENCE • VISAKHAPATNAM</div>
  <div class="hero-title">💎 Vizag Jewellery GeoFinder</div>
  <div class="hero-sub">Discover jewellery stores, explore nearby locations and analyse distances on an interactive map.</div>
</div>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 💎 GeoFinder")
    st.caption("Control centre")
    uploaded = st.file_uploader("Upload jewellery shop CSV", type=["csv"])
    st.divider()
    st.markdown("### 🔎 Explore shops")
    search_text = st.text_input("Search shop or address", placeholder="e.g. Tanishq, Asilmetta")
    area_filter = st.selectbox("Choose area", ["All areas", "Asilmetta", "Dwaraka Nagar", "Gajuwaka",
        "Siripuram", "Jagadamba", "MVP Colony", "Madhurawada", "Gopalapatnam",
        "Ram Nagar", "Daba Gardens", "Dondaparthi", "Other"])
    radius = st.selectbox("Nearby radius", [1, 3, 5, 10, 20, 50], index=2)
    st.divider()
    st.caption("Location is requested only when you press the location button. Your browser may ask permission.")

# -------------------- LOAD DATA --------------------
df = load_data(uploaded)
if df.empty:
    st.warning("No dataset found. Upload the CSV file or place vizag_jewellery_shops_verified_starter.csv beside app.py.")
    st.stop()

# -------------------- LOCATION --------------------
st.markdown('<div class="section-head">📍 Your location</div>', unsafe_allow_html=True)
loc_col, info_col = st.columns([1, 2])
with loc_col:
    location = streamlit_geolocation()
with info_col:
    st.markdown(
        "<div class='small-muted'>Select the location button and allow location access in your browser. "
        "This works on localhost and on an HTTPS deployed website. If permission is denied, enter coordinates manually.</div>",
        unsafe_allow_html=True
    )

user_location = None
if isinstance(location, dict):
    lat = location.get("latitude")
    lon = location.get("longitude")
    if lat is not None and lon is not None:
        try:
            user_location = (float(lat), float(lon))
            st.success(f"Location received • {user_location[0]:.5f}, {user_location[1]:.5f} • Accuracy: {location.get('accuracy', 'unknown')} m")
        except (TypeError, ValueError):
            user_location = None

with st.expander("Location not working? Enter coordinates manually"):
    manual_col1, manual_col2 = st.columns(2)
    with manual_col1:
        manual_lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=17.7126, format="%.6f")
    with manual_col2:
        manual_lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=83.2185, format="%.6f")
    if st.button("Use these coordinates"):
        st.session_state["manual_user_location"] = (manual_lat, manual_lon)
        st.rerun()

if st.session_state.get("manual_user_location") and user_location is None:
    user_location = st.session_state["manual_user_location"]

# -------------------- COORDINATE ENRICHMENT --------------------
missing_coords = int((df["Latitude"].isna() | df["Longitude"].isna()).sum())
with st.expander(f"🧭 Prepare shop coordinates ({missing_coords} missing)"):
    st.write("Addresses can be looked up using OpenStreetMap Nominatim. This is a manual, rate-limited lookup, not continuous live tracking. Verify every returned pin.")
    if st.button("Geocode missing shop addresses", disabled=(missing_coords == 0)):
        df = geocode_missing(df)
        df.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
        st.success("Updated coordinates saved to the local CSV. Download the updated dataset below.")
        st.rerun()

# -------------------- FILTERS & DISTANCE --------------------
if user_location:
    df = add_distance(df, *user_location)
else:
    df["Distance_km"] = np.nan

filtered = df.copy()
if search_text:
    mask = (
        filtered["Shop_Name"].str.contains(search_text, case=False, na=False) |
        filtered["Address"].str.contains(search_text, case=False, na=False) |
        filtered["Area"].str.contains(search_text, case=False, na=False)
    )
    filtered = filtered[mask]
if area_filter != "All areas":
    filtered = filtered[filtered["Area"].str.casefold() == area_filter.casefold()]
if user_location and radius:
    filtered = filtered[
        filtered["Distance_km"].isna() | (filtered["Distance_km"] <= radius)
    ]
if user_location:
    filtered = filtered.sort_values("Distance_km", na_position="last")

# -------------------- KPI CARDS --------------------
total = len(df)
mapped = int(df["Latitude"].notna().sum())
areas = int(df["Area"].replace("", np.nan).nunique())
nearest = df["Distance_km"].min() if user_location and df["Distance_km"].notna().any() else np.nan

k1, k2, k3, k4 = st.columns(4)
metrics = [
    (k1, "TOTAL LISTINGS", f"{total}", "Rows in loaded dataset"),
    (k2, "MAPPED SHOPS", f"{mapped}", "Have latitude & longitude"),
    (k3, "AREAS COVERED", f"{areas}", "Unique listed areas"),
    (k4, "NEAREST DISTANCE", f"{nearest:.2f} km" if pd.notna(nearest) else "—", "From selected user location")
]
for col, label, value, note in metrics:
    with col:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div>"
                    f"<div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",
                    unsafe_allow_html=True)

# -------------------- MAP & RESULTS --------------------
map_col, result_col = st.columns([1.55, 1])
with map_col:
    st.markdown('<div class="section-head">🗺️ Interactive shop map</div>', unsafe_allow_html=True)
    map_data = filtered if not filtered.empty else df
    st_folium(make_map(map_data, user_location), width=None, height=560, returned_objects=[])
with result_col:
    st.markdown('<div class="section-head">📌 Nearby shop results</div>', unsafe_allow_html=True)
    if not user_location:
        st.info("Enable your location to calculate nearby distances.")
    elif filtered.empty:
        st.warning(f"No shops found within {radius} km. Try a larger radius or check your location.")
    else:
        show_cols = ["Shop_Name", "Area", "Distance_km"]
        display = filtered.dropna(subset=["Distance_km"])[show_cols].head(12).copy()
        if not display.empty:
            display["Distance_km"] = display["Distance_km"].map(lambda x: f"{x:.2f} km")
            st.dataframe(display, use_container_width=True, hide_index=True, height=420)
        else:
            st.info("No mapped shop coordinates yet. Geocode addresses first.")

# -------------------- ANALYTICS --------------------
st.markdown('<div class="section-head">📊 Shop intelligence</div>', unsafe_allow_html=True)
chart1, chart2 = st.columns(2)
with chart1:
    area_counts = df.groupby("Area", dropna=False).size().reset_index(name="Shop_Count")
    area_counts = area_counts[area_counts["Area"].ne("")]
    if not area_counts.empty:
        fig = px.bar(area_counts.sort_values("Shop_Count", ascending=True), x="Shop_Count", y="Area",
                     orientation="h", title="Jewellery shops by area", text="Shop_Count",
                     color="Shop_Count", color_continuous_scale=["#287c83", "#f0c36b"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", height=390, coloraxis_showscale=False,
                          margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig, use_container_width=True)
with chart2:
    if user_location and df["Distance_km"].notna().any():
        dist_data = df.dropna(subset=["Distance_km"]).sort_values("Distance_km").head(15)
        fig2 = px.bar(dist_data, x="Distance_km", y="Shop_Name", orientation="h",
                      title="15 closest mapped shops", color="Distance_km",
                      color_continuous_scale=["#42cdbb", "#f0c36b"])
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)", height=390,
                           coloraxis_showscale=False, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Distance chart appears after location is enabled and shop coordinates are available.")

# -------------------- DATA TABLE & DOWNLOAD --------------------
st.markdown('<div class="section-head">🧾 Shop directory</div>', unsafe_allow_html=True)
table_cols = ["Shop_ID", "Shop_Name", "Area", "Address", "Phone",
              "Latitude", "Longitude", "Distance_km", "Source", "Last_Verified"]
table = filtered[[c for c in table_cols if c in filtered.columns]].copy()
st.dataframe(table, use_container_width=True, hide_index=True, height=350)

download_df = df.copy()
st.download_button(
    "⬇️ Download updated shop dataset",
    data=download_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="vizag_jewellery_shops_updated.csv",
    mime="text/csv"
)

st.markdown("""
<div class="small-muted">
<b>Data note:</b> The supplied starter CSV is a preliminary business-listing dataset, not a guaranteed live feed.
Verify shop existence, branch address and phone details before presenting results. Geocoding supplies approximate
address coordinates and can return an incorrect pin. Distances calculated here are straight-line (Haversine)
distances, not road distances. Browser location requires user permission and a secure HTTPS connection
(or localhost). No background tracking is performed.
</div>
""", unsafe_allow_html=True)
