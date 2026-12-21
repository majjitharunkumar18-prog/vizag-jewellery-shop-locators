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

# ==========================================
# PART 2 - REAL-WORLD DATA COLLECTION
# ==========================================

st.divider()
st.header("🌐 Jewellery Shop Data Collection")

st.write(
    "Fetch available jewellery shop listings "
    "from OpenStreetMap for Visakhapatnam."
)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Visakhapatnam approximate bounding box
OVERPASS_QUERY = """
[out:json][timeout:60];
(
  nwr["shop"="jewelry"](17.55,83.00,17.90,83.35);
  nwr["shop"="jewellery"](17.55,83.00,17.90,83.35);
);
out center tags;
"""

def fetch_jewellery_shops():

    response = requests.post(
        OVERPASS_URL,
        data={"data": OVERPASS_QUERY},
        timeout=90
    )

    response.raise_for_status()
    data = response.json()

    shops = []

    for item in data.get("elements", []):

        tags = item.get("tags", {})

        # Extract coordinates
        if item["type"] == "node":
            latitude = item.get("lat")
            longitude = item.get("lon")
        else:
            center = item.get("center", {})
            latitude = center.get("lat")
            longitude = center.get("lon")

        if latitude is None or longitude is None:
            continue

        shop_name = tags.get("name", "Unknown Shop")

        address_parts = [
            tags.get("addr:housenumber", ""),
            tags.get("addr:street", ""),
            tags.get("addr:suburb", ""),
            tags.get("addr:city", "Visakhapatnam")
        ]

        address = ", ".join(
            part for part in address_parts if part
        )

        shops.append({
            "Shop_ID": f'{item["type"]}_{item["id"]}',
            "Shop_Name": shop_name,
            "Address": address,
            "Area": tags.get(
                "addr:suburb",
                tags.get("addr:district", "Not Available")
            ),
            "Latitude": latitude,
            "Longitude": longitude,
            "Phone": tags.get(
                "phone",
                tags.get("contact:phone", "Not Available")
            ),
            "Website": tags.get(
                "website",
                tags.get("contact:website", "Not Available")
            ),
            "Source": "OpenStreetMap",
            "OSM_ID": item["id"]
        })

    return pd.DataFrame(shops)


# FETCH BUTTON
if st.button("🔍 Fetch Jewellery Shops", use_container_width=True):

    try:
        with st.spinner("Fetching real-world shop listings..."):

            df = fetch_jewellery_shops()

            if not df.empty:

                # Remove duplicate records
                df = df.drop_duplicates(
                    subset=["Shop_ID"]
                )

                # Save CSV
                df.to_csv(
                    "vizag_jewellery_shops.csv",
                    index=False
                )

                st.session_state["shop_data"] = df

                st.success(
                    f"Successfully fetched {len(df)} listings!"
                )

            else:
                st.warning(
                    "No jewellery listings found in this area."
                )

    except requests.exceptions.RequestException as error:
        st.error(f"Data collection error: {error}")

    except Exception as error:
        st.error(f"Unexpected error: {error}")


# DISPLAY DATA
if "shop_data" in st.session_state:

    shop_df = st.session_state["shop_data"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Listings", len(shop_df))

    col2.metric(
        "Available Coordinates",
        shop_df[["Latitude", "Longitude"]]
        .dropna()
        .shape[0]
    )

    col3.metric(
        "Unique Shops",
        shop_df["Shop_Name"].nunique()
    )

    st.subheader("📋 Collected Shop Directory")

    st.dataframe(
        shop_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = shop_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Shop Dataset",
        data=csv_data,
        file_name="vizag_jewellery_shops.csv",
        mime="text/csv",
        use_container_width=True
    )

# ==========================================
# PART 3 - DATA CLEANING & VALIDATION
# ==========================================

st.divider()
st.header("🧹 Data Cleaning & Validation")

st.write(
    "Clean, validate and prepare jewellery shop records."
)

if "shop_data" in st.session_state:

    raw_df = st.session_state["shop_data"].copy()

    st.subheader("📊 Original Dataset")

    col1, col2 = st.columns(2)

    col1.metric("Original Records", len(raw_df))

    col2.metric(
        "Duplicate Records",
        int(raw_df.duplicated(subset=["Shop_ID"]).sum())
    )

    # --------------------------------------
    # CLEANING PROCESS
    # --------------------------------------

    clean_df = raw_df.copy()

    # Remove duplicate IDs
    clean_df = clean_df.drop_duplicates(
        subset=["Shop_ID"]
    )

    # Clean text columns
    text_columns = [
        "Shop_Name",
        "Address",
        "Area",
        "Phone",
        "Website"
    ]

    for column in text_columns:

        clean_df[column] = (
            clean_df[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Remove records without shop names
    clean_df = clean_df[
        (clean_df["Shop_Name"] != "") &
        (clean_df["Shop_Name"].str.lower() != "unknown shop")
    ]

    # Convert coordinates into numeric values
    clean_df["Latitude"] = pd.to_numeric(
        clean_df["Latitude"],
        errors="coerce"
    )

    clean_df["Longitude"] = pd.to_numeric(
        clean_df["Longitude"],
        errors="coerce"
    )

    # Validate coordinates
    valid_coordinates = (
        clean_df["Latitude"].between(-90, 90) &
        clean_df["Longitude"].between(-180, 180)
    )

    clean_df.loc[
        ~valid_coordinates,
        ["Latitude", "Longitude"]
    ] = np.nan

    # Standardize empty values
    for column in ["Phone", "Website", "Address", "Area"]:

        clean_df[column] = clean_df[column].replace(
            "", "Not Available"
        )

    # Add validation status
    clean_df["Coordinate_Status"] = np.where(
        clean_df["Latitude"].notna() &
        clean_df["Longitude"].notna(),
        "Available",
        "Missing"
    )

    # --------------------------------------
    # CLEANING REPORT
    # --------------------------------------

    st.subheader("✨ Cleaning Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Clean Records", len(clean_df))

    col2.metric(
        "Removed Records",
        len(raw_df) - len(clean_df)
    )

    col3.metric(
        "Valid Coordinates",
        int(
            (clean_df["Coordinate_Status"] == "Available").sum()
        )
    )

    col4.metric(
        "Missing Coordinates",
        int(
            (clean_df["Coordinate_Status"] == "Missing").sum()
        )
    )

    st.subheader("📋 Cleaned Dataset")

    st.dataframe(
        clean_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------
    # SAVE CLEAN DATA
    # --------------------------------------

    st.session_state["clean_data"] = clean_df

    clean_csv = clean_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        data=clean_csv,
        file_name="vizag_jewellery_shops_cleaned.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success("Data cleaning completed successfully!")

else:

    st.warning(
        "First complete Part 2 and fetch jewellery shop data."
    )

# ==========================================
# PART 4 - LIVE LOCATION DETECTION
# ==========================================

st.divider()

st.header("📍 Live Location Detection")

st.write(
    "Allow browser location permission to find "
    "your current location."
)

st.info(
    "Live GPS works on HTTPS websites or localhost. "
    "Your browser will ask permission."
)

# Initialize location state
if "user_latitude" not in st.session_state:
    st.session_state.user_latitude = None

if "user_longitude" not in st.session_state:
    st.session_state.user_longitude = None

# ------------------------------------------
# LIVE GPS
# ------------------------------------------

st.subheader("🌍 Detect My Current Location")

location_data = streamlit_geolocation()

if location_data:

    latitude = location_data.get("latitude")
    longitude = location_data.get("longitude")

    if latitude is not None and longitude is not None:

        st.session_state.user_latitude = float(latitude)
        st.session_state.user_longitude = float(longitude)

        st.success("Current location detected successfully!")

# ------------------------------------------
# MANUAL LOCATION
# ------------------------------------------

st.subheader("✏️ Manual Location Entry")

col1, col2 = st.columns(2)

with col1:

    manual_lat = st.number_input(
        "Enter Latitude",
        min_value=-90.0,
        max_value=90.0,
        value=17.6868,
        format="%.6f"
    )

with col2:

    manual_lon = st.number_input(
        "Enter Longitude",
        min_value=-180.0,
        max_value=180.0,
        value=83.2185,
        format="%.6f"
    )

if st.button("📌 Use Manual Location"):

    st.session_state.user_latitude = manual_lat
    st.session_state.user_longitude = manual_lon

    st.success("Manual location saved!")

# ------------------------------------------
# DISPLAY LOCATION
# ------------------------------------------

if (
    st.session_state.user_latitude is not None
    and st.session_state.user_longitude is not None
):

    st.subheader("📌 Your Location Details")

    col1, col2 = st.columns(2)

    col1.metric(
        "Latitude",
        f"{st.session_state.user_latitude:.6f}"
    )

    col2.metric(
        "Longitude",
        f"{st.session_state.user_longitude:.6f}"
    )

    st.success("Location is ready for distance analysis.")

else:

    st.warning(
        "Location not detected yet. Allow GPS permission "
        "or enter coordinates manually."
    )

# ==========================================
# PART 5 - DISTANCE CALCULATION
# ==========================================

st.divider()

st.header("📏 Nearby Jewellery Shop Finder")

st.write(
    "Find jewellery shops near your current location."
)

# ------------------------------------------
# HAVERSINE DISTANCE FUNCTION
# ------------------------------------------

def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)

    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_lon / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )

    return earth_radius * c


# ------------------------------------------
# CHECK LOCATION AND DATA
# ------------------------------------------

if (
    "clean_data" in st.session_state
    and st.session_state.user_latitude is not None
    and st.session_state.user_longitude is not None
):

    distance_df = st.session_state["clean_data"].copy()

    user_lat = st.session_state.user_latitude
    user_lon = st.session_state.user_longitude

    # Remove missing coordinates
    distance_df = distance_df.dropna(
        subset=["Latitude", "Longitude"]
    ).copy()

    if not distance_df.empty:

        # ----------------------------------
        # CALCULATE DISTANCE
        # ----------------------------------

        distance_df["Distance_KM"] = distance_df.apply(
            lambda row: calculate_distance(
                user_lat,
                user_lon,
                float(row["Latitude"]),
                float(row["Longitude"])
            ),
            axis=1
        )

        # Sort nearest to farthest
        distance_df = distance_df.sort_values(
            by="Distance_KM"
        )

        # ----------------------------------
        # FILTER OPTIONS
        # ----------------------------------

        st.subheader("🔎 Search Nearby Shops")

        col1, col2 = st.columns(2)

        with col1:

            radius = st.selectbox(
                "Select Search Radius",
                [1, 3, 5, 10, 20, 50],
                index=3
            )

        with col2:

            search_name = st.text_input(
                "Search Shop Name",
                placeholder="Enter jewellery shop name"
            )

        # Apply radius filter
        nearby_df = distance_df[
            distance_df["Distance_KM"] <= radius
        ].copy()

        # Apply name filter
        if search_name.strip():

            nearby_df = nearby_df[
                nearby_df["Shop_Name"].str.contains(
                    search_name,
                    case=False,
                    na=False
                )
            ]

        # ----------------------------------
        # NEAREST SHOP
        # ----------------------------------

        st.subheader("🏆 Nearest Jewellery Shop")

        nearest_shop = distance_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Nearest Shop",
            str(nearest_shop["Shop_Name"])
        )

        col2.metric(
            "Distance",
            f'{nearest_shop["Distance_KM"]:.2f} KM'
        )

        col3.metric(
            "Nearby Shops",
            len(nearby_df)
        )

        # ----------------------------------
        # NEARBY SHOP RESULTS
        # ----------------------------------

        st.subheader(
            f"📍 Shops Within {radius} KM"
        )

        if not nearby_df.empty:

            nearby_df["Distance_KM"] = nearby_df[
                "Distance_KM"
            ].round(2)

            display_columns = [
                "Shop_Name",
                "Area",
                "Address",
                "Distance_KM",
                "Phone"
            ]

            st.dataframe(
                nearby_df[display_columns],
                use_container_width=True,
                hide_index=True
            )

            # Download results
            nearby_csv = nearby_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Nearby Shops",
                data=nearby_csv,
                file_name="nearby_jewellery_shops.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                f"No shops found within {radius} KM."
            )

        # ----------------------------------
        # DISTANCE CHART
        # ----------------------------------

        st.subheader("📊 Distance Analysis")

        chart_data = distance_df.head(10).copy()

        fig = px.bar(
            chart_data,
            x="Shop_Name",
            y="Distance_KM",
            title="10 Nearest Jewellery Shops",
            color="Distance_KM",
            color_continuous_scale=[
                "#20C9B7",
                "#DDB45D",
                "#9277E8"
            ],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#0B1424",
            plot_bgcolor="#14243A",
            font_color="#F0F3F8",
            xaxis_title="Jewellery Shops",
            yaxis_title="Distance (KM)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "No shops have valid coordinates. "
            "Check the dataset first."
        )

else:

    st.warning(
        "Complete Part 2, Part 3 and Part 4 first. "
        "Fetch shop data and set your location."
    )

# ==========================================
# PART 6 - INTERACTIVE MAP
# ==========================================

st.divider()

st.header("🗺️ Interactive Jewellery Shop Map")

st.write(
    "Explore jewellery shops and your current location."
)

if (
    "clean_data" in st.session_state
    and st.session_state.user_latitude is not None
    and st.session_state.user_longitude is not None
):

    map_df = st.session_state["clean_data"].copy()

    # Keep only valid coordinates
    map_df = map_df.dropna(
        subset=["Latitude", "Longitude"]
    )

    if not map_df.empty:

        user_lat = st.session_state.user_latitude
        user_lon = st.session_state.user_longitude

        # ----------------------------------
        # CREATE MAP
        # ----------------------------------

        jewellery_map = folium.Map(
            location=[user_lat, user_lon],
            zoom_start=13,
            tiles="CartoDB positron"
        )

        # ----------------------------------
        # USER LOCATION MARKER
        # ----------------------------------

        folium.Marker(
            location=[user_lat, user_lon],
            popup="Your Current Location",
            tooltip="You are here",
            icon=folium.Icon(
                color="blue",
                icon="user",
                prefix="fa"
            )
        ).add_to(jewellery_map)

        # ----------------------------------
        # SHOP MARKERS
        # ----------------------------------

        for _, shop in map_df.iterrows():

            shop_name = str(shop["Shop_Name"])
            address = str(shop["Address"])
            area = str(shop["Area"])
            phone = str(shop["Phone"])

            popup_html = f"""
            <div style="width:220px">
                <h4>{shop_name}</h4>
                <b>Area:</b> {area}<br>
                <b>Address:</b> {address}<br>
                <b>Phone:</b> {phone}<br>
                <b>Latitude:</b> {shop['Latitude']}<br>
                <b>Longitude:</b> {shop['Longitude']}
            </div>
            """

            folium.Marker(
                location=[
                    shop["Latitude"],
                    shop["Longitude"]
                ],
                popup=folium.Popup(
                    popup_html,
                    max_width=300
                ),
                tooltip=shop_name,
                icon=folium.Icon(
                    color="orange",
                    icon="shopping-bag",
                    prefix="fa"
                )
            ).add_to(jewellery_map)

        # ----------------------------------
        # DISPLAY MAP
        # ----------------------------------

        st.subheader("📍 Shop Location Explorer")

        st_folium(
            jewellery_map,
            width=None,
            height=600,
            use_container_width=True
        )

        # ----------------------------------
        # MAP LEGEND
        # ----------------------------------

        col1, col2 = st.columns(2)

        with col1:
            st.info("🔵 Blue Marker – Your Location")

        with col2:
            st.warning("🟠 Orange Marker – Jewellery Shop")

        st.success(
            f"Displaying {len(map_df)} mapped shop locations."
        )

    else:

        st.warning(
            "No valid shop coordinates available for mapping."
        )

else:

    st.warning(
        "Please complete Parts 2, 3 and 4 before opening the map."
    )

# ==========================================
# PART 7 - PROFESSIONAL ANALYTICS DASHBOARD
# ==========================================

st.divider()

st.header("📊 Jewellery Business Analytics")

st.write(
    "Explore jewellery shop statistics across Visakhapatnam."
)

if "clean_data" in st.session_state:

    analytics_df = st.session_state["clean_data"].copy()

    # --------------------------------------
    # DATA PREPARATION
    # --------------------------------------

    analytics_df["Area"] = (
        analytics_df["Area"]
        .fillna("Not Available")
        .astype(str)
    )

    analytics_df["Shop_Name"] = (
        analytics_df["Shop_Name"]
        .fillna("Unknown")
        .astype(str)
    )

    valid_gps = analytics_df.dropna(
        subset=["Latitude", "Longitude"]
    )

    total_shops = len(analytics_df)

    total_areas = analytics_df[
        analytics_df["Area"] != "Not Available"
    ]["Area"].nunique()

    gps_shops = len(valid_gps)

    missing_gps = total_shops - gps_shops

    # --------------------------------------
    # KPI CARDS
    # --------------------------------------

    st.subheader("📌 Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Shops",
        total_shops
    )

    col2.metric(
        "Areas Covered",
        total_areas
    )

    col3.metric(
        "GPS Available",
        gps_shops
    )

    col4.metric(
        "GPS Missing",
        missing_gps
    )

    st.divider()

    # --------------------------------------
    # AREA FILTER
    # --------------------------------------

    st.subheader("🔎 Analytics Filters")

    available_areas = sorted(
        analytics_df["Area"].unique().tolist()
    )

    selected_areas = st.multiselect(
        "Select Areas",
        available_areas,
        default=available_areas
    )

    filtered_df = analytics_df[
        analytics_df["Area"].isin(selected_areas)
    ].copy()

    # --------------------------------------
    # AREA-WISE ANALYSIS
    # --------------------------------------

    st.subheader("📍 Area-wise Shop Distribution")

    area_counts = (
        filtered_df.groupby("Area")
        .size()
        .reset_index(name="Shop_Count")
        .sort_values("Shop_Count", ascending=False)
    )

    if not area_counts.empty:

        fig_area = px.bar(
            area_counts,
            x="Area",
            y="Shop_Count",
            color="Shop_Count",
            title="Jewellery Shops by Area",
            color_continuous_scale=[
                "#20C9B7",
                "#DDB45D",
                "#9277E8"
            ],
            template="plotly_dark"
        )

        fig_area.update_layout(
            paper_bgcolor="#0B1424",
            plot_bgcolor="#14243A",
            font_color="#F0F3F8",
            xaxis_title="Area",
            yaxis_title="Number of Shops"
        )

        st.plotly_chart(
            fig_area,
            use_container_width=True
        )

    else:

        st.info("No area records available.")

    # --------------------------------------
    # TOP AREAS
    # --------------------------------------

    st.subheader("🏆 Top Jewellery Shop Areas")

    top_areas = area_counts.head(10)

    if not top_areas.empty:

        fig_top = px.pie(
            top_areas,
            names="Area",
            values="Shop_Count",
            title="Top 10 Areas by Shop Count",
            hole=0.45,
            template="plotly_dark",
            color_discrete_sequence=[
                "#DDB45D",
                "#20C9B7",
                "#9277E8",
                "#FF7B72",
                "#5B9BD5",
                "#E8A0BF"
            ]
        )

        fig_top.update_layout(
            paper_bgcolor="#0B1424",
            font_color="#F0F3F8"
        )

        st.plotly_chart(
            fig_top,
            use_container_width=True
        )

    # --------------------------------------
    # GPS DATA QUALITY
    # --------------------------------------

    st.subheader("🌐 Location Data Quality")

    gps_quality = pd.DataFrame({
        "GPS Status": [
            "Available",
            "Missing"
        ],
        "Records": [
            gps_shops,
            missing_gps
        ]
    })

    fig_gps = px.bar(
        gps_quality,
        x="GPS Status",
        y="Records",
        color="GPS Status",
        title="GPS Coordinate Availability",
        color_discrete_map={
            "Available": "#20C9B7",
            "Missing": "#FF7B72"
        },
        template="plotly_dark"
    )

    fig_gps.update_layout(
        paper_bgcolor="#0B1424",
        plot_bgcolor="#14243A",
        font_color="#F0F3F8"
    )

    st.plotly_chart(
        fig_gps,
        use_container_width=True
    )

    # --------------------------------------
    # DISTANCE ANALYTICS
    # --------------------------------------

    st.subheader("📏 Distance Analytics")

    if (
        st.session_state.user_latitude is not None
        and st.session_state.user_longitude is not None
        and not valid_gps.empty
    ):

        distance_analysis = valid_gps.copy()

        user_lat = st.session_state.user_latitude
        user_lon = st.session_state.user_longitude

        distance_analysis["Distance_KM"] = (
            distance_analysis.apply(
                lambda row: calculate_distance(
                    user_lat,
                    user_lon,
                    float(row["Latitude"]),
                    float(row["Longitude"])
                ),
                axis=1
            )
        )

        distance_analysis = distance_analysis.sort_values(
            "Distance_KM"
        )

        fig_distance = px.histogram(
            distance_analysis,
            x="Distance_KM",
            nbins=15,
            title="Jewellery Shops Distance Distribution",
            color_discrete_sequence=["#20C9B7"],
            template="plotly_dark"
        )

        fig_distance.update_layout(
            paper_bgcolor="#0B1424",
            plot_bgcolor="#14243A",
            font_color="#F0F3F8",
            xaxis_title="Distance (KM)",
            yaxis_title="Number of Shops"
        )

        st.plotly_chart(
            fig_distance,
            use_container_width=True
        )

        st.metric(
            "Average Shop Distance",
            f'{distance_analysis["Distance_KM"].mean():.2f} KM'
        )

    else:

        st.info(
            "Set your location and ensure shop coordinates "
            "are available to view distance analytics."
        )

    # --------------------------------------
    # FILTERED DATA TABLE
    # --------------------------------------

    st.subheader("📋 Filtered Shop Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------
    # EXPORT ANALYTICS
    # --------------------------------------

    analytics_csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Analytics Data",
        data=analytics_csv,
        file_name="vizag_jewellery_analytics.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success(
        "Analytics dashboard generated successfully!"
    )

else:

    st.warning(
        "Please complete Part 2 and Part 3 first."
    )

# ==========================================
# PART 8 - FINAL INTEGRATION & DATA MANAGEMENT
# ==========================================

st.divider()

st.header("⚙️ Data Management Center")

st.write(
    "Upload, validate, preview and download "
    "your jewellery shop datasets."
)

# ------------------------------------------
# CSV UPLOAD
# ------------------------------------------

st.subheader("📂 Upload Jewellery Shop Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    help="Upload a jewellery shop dataset in CSV format."
)

if uploaded_file is not None:

    try:

        uploaded_df = pd.read_csv(uploaded_file)

        required_columns = [
            "Shop_Name",
            "Latitude",
            "Longitude"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in uploaded_df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        else:

            uploaded_df["Latitude"] = pd.to_numeric(
                uploaded_df["Latitude"],
                errors="coerce"
            )

            uploaded_df["Longitude"] = pd.to_numeric(
                uploaded_df["Longitude"],
                errors="coerce"
            )

            # Validate coordinates
            valid_coordinates = (
                uploaded_df["Latitude"].between(-90, 90)
                & uploaded_df["Longitude"].between(-180, 180)
            )

            uploaded_df.loc[
                ~valid_coordinates,
                ["Latitude", "Longitude"]
            ] = np.nan

            # Remove duplicate records
            if "Shop_ID" in uploaded_df.columns:

                uploaded_df = uploaded_df.drop_duplicates(
                    subset=["Shop_ID"]
                )

            else:

                uploaded_df = uploaded_df.drop_duplicates(
                    subset=["Shop_Name", "Latitude", "Longitude"]
                )

            st.session_state["clean_data"] = uploaded_df
            st.session_state["shop_data"] = uploaded_df

            st.success(
                "Dataset uploaded and validated successfully!"
            )

    except Exception as error:

        st.error(f"Unable to process CSV: {error}")


# ------------------------------------------
# DATASET PREVIEW
# ------------------------------------------

if "clean_data" in st.session_state:

    final_df = st.session_state["clean_data"].copy()

    st.subheader("📊 Final Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        len(final_df)
    )

    col2.metric(
        "Available Columns",
        len(final_df.columns)
    )

    if {"Latitude", "Longitude"}.issubset(final_df.columns):

        gps_count = len(
            final_df.dropna(
                subset=["Latitude", "Longitude"]
            )
        )

    else:

        gps_count = 0

    col3.metric(
        "GPS Records",
        gps_count
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        final_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------
    # FINAL CSV DOWNLOAD
    # --------------------------------------

    final_csv = final_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Final Dataset",
        data=final_csv,
        file_name="vizag_jewellery_final_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )

    # --------------------------------------
    # PROJECT STATUS
    # --------------------------------------

    st.subheader("✅ Project Status")

    status_items = [
        "Project Setup",
        "Shop Data Collection",
        "Data Cleaning",
        "Live Location Module",
        "Distance Calculation",
        "Interactive Map",
        "Analytics Dashboard",
        "Data Management"
    ]

    for item in status_items:

        st.write(f"✅ {item}")

    # --------------------------------------
    # RESET DATA
    # --------------------------------------

    st.divider()

    if st.button(
        "🗑️ Reset Uploaded Dataset",
        use_container_width=True
    ):

        for key in ["shop_data", "clean_data"]:
            st.session_state.pop(key, None)

        st.success(
            "Dataset cleared from the current session. "
            "Fetch or upload data again."
        )

        st.rerun()

else:

    st.info(
        "Fetch shop listings in Part 2 or upload a CSV "
        "to view the final dataset."
    )


# ------------------------------------------
# FOOTER
# ------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:20px;">

        <h3 style="color:#DDB45D;">
            💎 Vizag Jewellery Shop Locator
        </h3>

        <p style="color:#20C9B7;">
            Discover • Explore • Calculate • Analyze
        </p>

        <p style="color:#AAB7C7; font-size:13px;">
            Built with Python, Streamlit, Pandas and Folium
        </p>

    </div>
    """,
    unsafe_allow_html=True
)

