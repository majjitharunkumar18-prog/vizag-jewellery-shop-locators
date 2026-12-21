from pathlib import Path
from html import escape

import folium
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.cluster import DBSCAN
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Vizag Jewellery Finder",
    page_icon="💎",
    layout="wide"
)

# ---------------- JEWELLERY PREMIUM THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --gold: #D8B56D;
    --gold-light: #F1D99B;
    --teal: #55C7B5;
    --text: #F4F0E8;
    --muted: #B7C0CC;
    --border: rgba(216,181,109,0.24);
}
.stApp {
    background: radial-gradient(circle at 12% 0%, #202B3A 0%, #101722 38%, #090E16 100%);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}
.block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1500px; }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; letter-spacing: .2px; }
h1 { color: var(--gold-light) !important; font-weight: 800 !important; }
h2 { color: var(--gold) !important; }
h3 { color: #E8D8B5 !important; }
p, label, [data-testid="stMarkdownContainer"] { color: var(--text); }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A27 0%, #0A111B 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color: var(--gold-light) !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #D7DCE4; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #B98D43 0%, #E6C985 52%, #C59B50 100%);
    color: #17130C !important;
    border: 1px solid #F0D99F !important;
    border-radius: 11px;
    min-height: 2.65rem;
    font-weight: 800;
    letter-spacing: .15px;
    box-shadow: 0 5px 16px rgba(190,145,66,.18);
    transition: all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #F1D99B, #D8B56D) !important;
    border-color: #FFF0C8 !important;
    color: #100E0A !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(216,181,109,.28);
}
.stButton > button:focus, .stDownloadButton > button:focus {
    box-shadow: 0 0 0 3px rgba(216,181,109,.25) !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B293A, #131D2A);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 17px 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,.16);
}
[data-testid="stMetricLabel"] { color: #C4CCD6 !important; }
[data-testid="stMetricValue"] { color: var(--gold-light) !important; font-weight: 800; }
[data-testid="stMetricDelta"] { color: var(--teal) !important; }
.stTextInput input, .stNumberInput input, .stTextArea textarea {
    background: #172333 !important; color: #F8F5EE !important;
    border: 1px solid #46566B !important; border-radius: 9px !important;
}
[data-baseweb="select"] > div {
    background: #172333 !important; color: #F8F5EE !important;
    border: 1px solid #46566B !important; border-radius: 9px !important;
}
[data-testid="stFileUploader"] {
    background: #172333; border: 1px dashed var(--gold);
    border-radius: 12px; padding: 12px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
}
[data-testid="stDataFrame"] [role="columnheader"] {
    background: #263449 !important; color: #F1D99B !important;
}
[data-testid="stAlert"] { border-radius: 11px; }
hr { border-color: rgba(216,181,109,.22) !important; }
a { color: var(--teal) !important; }
[data-testid="stRadio"] label { color: #E9E4DA !important; }
[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { color: #E9E4DA !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--gold) !important; }
</style>
""", unsafe_allow_html=True)


# ---------------- DATASET PATH ----------------

CSV_NAME = "vizag_55_shops_demo.csv"

CSV_PATH = Path(__file__).parent / CSV_NAME

REQUIRED = [
    "Shop Name",
    "Area",
    "Address",
    "Phone",
    "Latitude",
    "Longitude",
    "Source URL"
]

EARTH_RADIUS_KM = 6371.0088


# ---------------- LOAD DATASET ----------------

def read_data(upload):

    if upload is not None:

        return pd.read_csv(
            upload,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

    return pd.read_csv(
        CSV_PATH,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


# ---------------- DATA CLEANING ----------------

def clean_data(raw):

    df = raw.copy()

    # Remove extra spaces

    for col in REQUIRED:

        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Standardize area names

    area_names = {
        "dwaraka nagar": "Dwarakanagar",
        "dwarakanagar": "Dwarakanagar",
        "gajuwaka": "Gajuwaka",
        "new gajuwaka": "New Gajuwaka"
    }

    df["Area"] = df["Area"].map(
        lambda x: area_names.get(
            x.casefold(),
            x or "Unknown"
        )
    )

    # Handle missing phone numbers

    df["Phone"] = df["Phone"].replace(
        "",
        "Not available"
    )

    # Convert coordinates into numbers

    df["Latitude"] = pd.to_numeric(
        df["Latitude"],
        errors="coerce"
    )

    df["Longitude"] = pd.to_numeric(
        df["Longitude"],
        errors="coerce"
    )

    # Validate coordinates

    df.loc[
        ~df["Latitude"].between(-90, 90),
        "Latitude"
    ] = np.nan

    df.loc[
        ~df["Longitude"].between(-180, 180),
        "Longitude"
    ] = np.nan

    # Remove records without shop names

    df = df[
        df["Shop Name"].ne("")
    ].copy()

    # Remove duplicate branches

    df["_key"] = (
        df["Shop Name"].str.casefold()
        + "|"
        + df["Address"].str.casefold()
    )

    df = (
        df.drop_duplicates("_key")
        .drop(columns="_key")
        .reset_index(drop=True)
    )

    return df


# ---------------- VALID COORDINATES ----------------

def with_coordinates(df):

    return df.dropna(
        subset=["Latitude", "Longitude"]
    ).copy()


# ---------------- HAVERSINE DISTANCE ----------------

def distance_km(
    lat,
    lon,
    shop_lats,
    shop_lons
):

    lat1, lon1 = np.radians(
        [lat, lon]
    )

    lat2 = np.radians(
        np.asarray(shop_lats, dtype=float)
    )

    lon2 = np.radians(
        np.asarray(shop_lons, dtype=float)
    )

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        +
        np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    return (
        2
        * EARTH_RADIUS_KM
        * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


# ---------------- CREATE INTERACTIVE MAP ----------------

def make_map(
    df,
    origin=None,
    cluster_col=None,
    user_location=None
):

    points = with_coordinates(df)

    if origin is not None:

        center = list(origin)

    elif not points.empty:

        center = [
            points["Latitude"].mean(),
            points["Longitude"].mean()
        ]

    else:

        center = [17.72, 83.30]

    m = folium.Map(
        location=center,
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
        prefer_canvas=True
    )

    colors = [
        "orange",
        "darkpurple",
        "cadetblue",
        "green",
        "darkred",
        "beige",
        "darkgreen",
        "lightblue",
        "pink"
    ]

    for _, row in points.iterrows():

        color = "orange"

        if cluster_col is not None:

            label = int(row[cluster_col])

            if label == -1:

                color = "gray"

            else:

                color = colors[
                    label % len(colors)
                ]

        name = escape(
            str(row["Shop Name"])
        )

        address = escape(
            str(row["Address"])
        )

        phone = escape(
            str(row["Phone"])
        )

        popup = folium.Popup(
            f"<b>{name}</b><br>"
            f"{address}<br>"
            f"Phone: {phone}",
            max_width=300
        )

        folium.Marker(
            location=[
                row["Latitude"],
                row["Longitude"]
            ],
            tooltip=name,
            popup=popup,
            icon=folium.Icon(
                color=color
            )
        ).add_to(m)

    # Show selected search center

    if origin is not None:

        folium.Marker(
            location=list(origin),
            tooltip="Search center",
            icon=folium.Icon(
                color="red",
                icon="home"
            )
        ).add_to(m)

    # Show the user's permission-based current location
    if user_location is not None:
        folium.Marker(
            location=list(user_location),
            tooltip="Your current location",
            popup="Your current location (shared by browser permission)",
            icon=folium.Icon(
                color="blue",
                icon="user",
                prefix="fa"
            )
        ).add_to(m)

    return m


def show_map(
    df,
    key,
    origin=None,
    cluster_col=None,
    user_location=None
):

    st_folium(
        make_map(
            df,
            origin,
            cluster_col,
            user_location
        ),
        height=480,
        use_container_width=True,
        returned_objects=[],
        key=key
    )


# ---------------- CSV DOWNLOAD ----------------

def csv_bytes(df):

    return (
        df.to_csv(index=False)
        .encode("utf-8-sig")
    )


# ---------------- LEFT SIDEBAR ----------------

with st.sidebar:

    st.title("💎 Vizag Jewellery")

    st.caption("Shop Finder")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📂 Raw Dataset",
            "🧹 Data Cleaning",
            "📍 Nearby Shops",
            "🗺️ Shop Map",
            "🤖 Clustering",
            "📊 Analytics"
        ]
    )

    st.divider()

    upload = st.file_uploader(
        "Optional CSV upload",
        type=["csv"]
    )


# ---------------- CHECK DATASET ----------------

if upload is None and not CSV_PATH.exists():

    st.error(
        f"Place {CSV_NAME} beside this Python file "
        "or upload a CSV."
    )

    st.stop()


try:

    raw = read_data(upload)

except Exception as exc:

    st.error(
        f"Could not read CSV: {exc}"
    )

    st.stop()


missing = [
    col for col in REQUIRED
    if col not in raw.columns
]

if missing:

    st.error(
        f"Missing columns: {', '.join(missing)}"
    )

    st.stop()


# ---------------- PREPARE DATA ----------------

clean = clean_data(raw)

mapped = with_coordinates(clean)


# ---------------- MAIN HEADING ----------------

st.title("💎 Vizag Jewellery Finder")

st.markdown(
    "<div style='color:#D8B56D;font-size:14px;font-weight:800;letter-spacing:1.5px;'>DISCOVER • COMPARE • EXPLORE</div>",
    unsafe_allow_html=True
)
st.caption(
    "Explore jewellery stores across Visakhapatnam, analyse shop locations "
    "and discover nearby listings."
)

if upload is None:

    st.info(
        "Demo dataset: some coordinates are simulated. "
        "Map distances and clusters are for demonstration "
        "until shop locations are verified."
    )


# ==================================================
# PAGE 1 - DASHBOARD
# ==================================================

if page == "🏠 Dashboard":

    st.header("Dashboard")

    a, b, c, d = st.columns(4)

    a.metric(
        "Total Shops",
        len(clean)
    )

    b.metric(
        "Total Areas",
        clean["Area"].nunique()
    )

    c.metric(
        "Map Records",
        len(mapped)
    )

    d.metric(
        "Phones Listed",
        clean["Phone"].ne(
            "Not available"
        ).sum()
    )

    st.divider()

    st.subheader("Shops by Area")

    counts = (
        clean["Area"]
        .value_counts()
        .rename_axis("Area")
        .reset_index(name="Shops")
    )

    st.bar_chart(
        counts.set_index("Area")
    )

    st.subheader("Shop Overview")

    st.dataframe(
        clean,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# PAGE 2 - RAW DATASET
# ==================================================

elif page == "📂 Raw Dataset":

    st.header("Raw Dataset")

    st.write(
        f"Original records: {len(raw)}"
    )

    st.dataframe(
        raw,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Raw CSV",
        csv_bytes(raw),
        "raw_shops.csv",
        "text/csv"
    )


# ==================================================
# PAGE 3 - DATA CLEANING
# ==================================================

elif page == "🧹 Data Cleaning":

    st.header("Data Cleaning")

    a, b, c = st.columns(3)

    a.metric(
        "Before Cleaning",
        len(raw)
    )

    b.metric(
        "After Cleaning",
        len(clean)
    )

    c.metric(
        "Removed Rows",
        len(raw) - len(clean)
    )

    st.subheader("Cleaning Operations")

    st.write("""
    - Remove extra spaces
    - Standardize area names
    - Remove duplicate shop records
    - Handle missing phone numbers
    - Convert latitude and longitude to numbers
    - Validate coordinate ranges
    """)

    left, right = st.columns(2)

    with left:

        st.subheader("Before Cleaning")

        st.dataframe(
            raw.head(15),
            use_container_width=True,
            hide_index=True
        )

    with right:

        st.subheader("After Cleaning")

        st.dataframe(
            clean.head(15),
            use_container_width=True,
            hide_index=True
        )

    st.subheader(
        "Missing Values After Cleaning"
    )

    st.dataframe(
        clean.isna()
        .sum()
        .rename("Missing")
        .to_frame(),
        use_container_width=True
    )

    st.download_button(
        "Download Cleaned CSV",
        csv_bytes(clean),
        "cleaned_shops.csv",
        "text/csv"
    )


# ==================================================
# PAGE 4 - NEARBY SHOPS
# ==================================================

elif page == "📍 Nearby Shops":

    st.header("Nearby Shops")

    if mapped.empty:

        st.warning(
            "No valid coordinates are available."
        )

        st.stop()

    mode = st.radio(
        "Search From",
        [
            "Select an area",
            "Enter coordinates",
            "Use my current location"
        ],
        horizontal=True
    )

    current_location = None

    if mode == "Select an area":

        areas = sorted(
            mapped["Area"]
            .unique()
            .tolist()
        )

        default = (
            areas.index("VIP Road")
            if "VIP Road" in areas
            else 0
        )

        area = st.selectbox(
            "Select your area",
            areas,
            index=default
        )

        area_points = mapped[
            mapped["Area"].eq(area)
        ]

        # Approximate area search center

        lat = float(
            area_points["Latitude"].median()
        )

        lon = float(
            area_points["Longitude"].median()
        )

        st.caption(
            "The search center is estimated "
            "from shops in this area."
        )

    elif mode == "Enter coordinates":

        lat = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=17.7289,
            format="%.6f"
        )

        lon = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=83.3147,
            format="%.6f"
        )

    else:
        st.info(
            "Click the location button below and allow your browser to share your location. "
            "Your location is used only to find nearby shops."
        )
        location_data = streamlit_geolocation()

        if (
            isinstance(location_data, dict)
            and location_data.get("latitude") is not None
            and location_data.get("longitude") is not None
        ):
            lat = float(location_data["latitude"])
            lon = float(location_data["longitude"])
            current_location = (lat, lon)
            accuracy = location_data.get("accuracy")
            st.success("Current location received successfully.")
            if accuracy is not None:
                st.caption(f"Reported location accuracy: about {float(accuracy):.0f} metres.")
        else:
            st.warning(
                "Location not received yet. Press the location button and allow permission. "
                "If permission was denied, enable Location for this site in your browser settings."
            )
            st.stop()

    radius = st.selectbox(
        "Search radius (km)",
        [1, 3, 5, 10, 20],
        index=2
    )

    # Find nearby shops button

    if st.button(
        "🔍 Find Nearby Shops",
        type="primary"
    ):

        st.session_state["nearby_search"] = (
            lat,
            lon,
            radius
        )

        st.session_state["nearby_map"] = False

    if "nearby_search" in st.session_state:

        (
            search_lat,
            search_lon,
            search_radius
        ) = st.session_state["nearby_search"]

        result = mapped.copy()

        # Calculate distances

        result["Distance (km)"] = distance_km(
            search_lat,
            search_lon,
            result["Latitude"],
            result["Longitude"]
        )

        # Filter by radius

        result = result[
            result["Distance (km)"]
            <= search_radius
        ]

        # Sort nearest shops first

        result = result.sort_values(
            "Distance (km)"
        )

        st.subheader(
            "Nearby Jewellery Shops"
        )

        st.caption(
            f"{len(result)} shops within "
            f"{search_radius} km."
        )

        if result.empty:

            st.info(
                "No shops found. "
                "Try a larger radius."
            )

        else:

            display = result[
                [
                    "Shop Name",
                    "Area",
                    "Address",
                    "Phone",
                    "Distance (km)"
                ]
            ].copy()

            display["Distance (km)"] = (
                display["Distance (km)"]
                .round(2)
            )

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )

            # View map button

            if st.button(
                "🗺️ View locations on map"
            ):

                st.session_state["nearby_map"] = True

            if st.session_state.get(
                "nearby_map",
                False
            ):

                show_map(
                    result,
                    "nearby_map_view",
                    (
                        None
                        if mode == "Use my current location"
                        else (search_lat, search_lon)
                    ),
                    user_location=(
                        (search_lat, search_lon)
                        if mode == "Use my current location"
                        else None
                    )
                )

            st.caption(
                "Distances are straight-line "
                "estimates, not driving distances."
            )


# ==================================================
# PAGE 5 - SHOP MAP
# ==================================================

elif page == "🗺️ Shop Map":

    st.header("Shop Map")

    if mapped.empty:

        st.warning(
            "No valid coordinates are available."
        )

    else:

        st.info(
            "You can optionally share your current location to show your position on the map."
        )
        location_data = streamlit_geolocation()
        current_location = None
        if (
            isinstance(location_data, dict)
            and location_data.get("latitude") is not None
            and location_data.get("longitude") is not None
        ):
            current_location = (
                float(location_data["latitude"]),
                float(location_data["longitude"])
            )
            st.success("Your current location is ready and will appear as a blue marker.")

        area = st.selectbox(
            "Filter by area",
            ["All areas"]
            +
            sorted(
                mapped["Area"]
                .unique()
                .tolist()
            )
        )

        if area == "All areas":

            selected = mapped

        else:

            selected = mapped[
                mapped["Area"].eq(area)
            ]

        st.caption(
            f"Showing {len(selected)} map markers."
        )

        show_map(
            selected,
            "all_shops_map",
            user_location=current_location
        )


# ==================================================
# PAGE 6 - DBSCAN CLUSTERING
# ==================================================

elif page == "🤖 Clustering":

    st.header(
        "DBSCAN Shop Clusters"
    )

    st.write(
        "Group shops using their "
        "geographic coordinates."
    )

    if len(mapped) < 2:

        st.warning(
            "At least two records with "
            "coordinates are needed."
        )

        st.stop()

    # DBSCAN parameters

    eps_km = st.slider(
        "Neighborhood radius (km)",
        0.1,
        5.0,
        1.0,
        0.1
    )

    min_samples = st.slider(
        "Minimum shops per cluster",
        2,
        10,
        3
    )

    clustered = mapped.copy()

    # Convert coordinates to radians

    coords = np.radians(
        clustered[
            [
                "Latitude",
                "Longitude"
            ]
        ].to_numpy()
    )

    # Train DBSCAN

    model = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=min_samples,
        metric="haversine"
    )

    clustered["Cluster"] = (
        model.fit_predict(coords)
    )

    labels = clustered["Cluster"]

    a, b, c = st.columns(3)

    a.metric(
        "Clusters",
        labels[labels >= 0].nunique()
    )

    b.metric(
        "Grouped Shops",
        (labels >= 0).sum()
    )

    c.metric(
        "Noise Points",
        (labels == -1).sum()
    )

    st.caption(
        "Cluster -1 means a point "
        "was classified as noise."
    )

    st.subheader("Cluster Results")

    st.dataframe(
        clustered[
            [
                "Shop Name",
                "Area",
                "Cluster",
                "Latitude",
                "Longitude"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Cluster Map")

    show_map(
        clustered,
        "cluster_map",
        cluster_col="Cluster"
    )

    st.download_button(
        "Download Cluster Results",
        csv_bytes(clustered),
        "shop_clusters.csv",
        "text/csv"
    )


# ==================================================
# PAGE 7 - ANALYTICS
# ==================================================

elif page == "📊 Analytics":

    st.header("Analytics")

    counts = (
        clean["Area"]
        .value_counts()
        .rename_axis("Area")
        .reset_index(name="Shops")
    )

    st.subheader(
        "Area Wise Shop Counts"
    )

    st.bar_chart(
        counts.set_index("Area")
    )

    st.dataframe(
        counts,
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Data Coverage"
    )

    coverage = pd.DataFrame({

        "Field": [
            "Coordinates",
            "Phone"
        ],

        "Available": [
            len(mapped),
            int(
                clean["Phone"]
                .ne("Not available")
                .sum()
            )
        ],

        "Unavailable": [
            len(clean) - len(mapped),
            int(
                clean["Phone"]
                .eq("Not available")
                .sum()
            )
        ]

    }).set_index("Field")

    st.bar_chart(coverage)