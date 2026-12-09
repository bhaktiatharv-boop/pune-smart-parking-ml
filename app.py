import os
import math
import json
import urllib.request
import urllib.parse
from datetime import datetime, timezone, timedelta
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import folium
from streamlit_folium import st_folium

from db_manager import (
    init_db,
    get_all_lots,
    adjust_slot_count,
    create_booking,
    cancel_booking,
    get_bookings,
    get_events,
    reset_demo_database,
)

st.set_page_config(
    page_title="Pune Smart Parking & ML Allocation",
    page_icon="🅿️",
    layout="wide",
)

init_db()

# Manager / Server Credentials & Optional Live Traffic Key
MANAGER_PIN = "admin123"
TOMTOM_API_KEY = ""

PUNE_ORIGINS = {
    "Swargate Bus Hub": (18.5018, 73.8636),
    "Shivajinagar Station": (18.5314, 73.8446),
    "Pune Railway Station": (18.5289, 73.8744),
    "Kothrud (Paud Road)": (18.5074, 73.8077),
    "Deccan Gymkhana": (18.5167, 73.8415),
    "Baner (Balewadi High Street)": (18.5642, 73.7769),
    "Aundh (Parihar Chowk)": (18.5580, 73.8075),
    "Wakad (Hinjawadi Bridge)": (18.5987, 73.7654),
    "Hinjawadi Phase 1": (18.5913, 73.7389),
    "Koregaon Park (Lane 5)": (18.5362, 73.8940),
    "Kalyani Nagar": (18.5463, 73.9033),
    "Kharadi (EON IT Park)": (18.5515, 73.9510),
    "Magarpatta City (Hadapsar)": (18.5158, 73.9272),
    "Katraj Chowk": (18.4529, 73.8552),
    "Sinhagad Road (Manik Baug)": (18.4735, 73.8224),
    "📍 Custom Pune Area / Address...": None,
}

def get_pune_now():
    ist = timezone(timedelta(hours=5, minutes=30))
    return datetime.now(ist)

def auto_detect_pune_traffic(hour, is_weekend, lot_id):
    busy_corridor = lot_id in ["PUN_01", "PUN_03"]
    if is_weekend:
        if 17 <= hour <= 21:
            return 3, "Weekend Evening Mall & Dining Rush"
        elif 12 <= hour <= 16:
            return 2, "Weekend Afternoon Shopper Flow"
        else:
            return 1, "Weekend Off-Peak Smooth Flow"
    else:
        if (9 <= hour <= 11) or (17 <= hour <= 20):
            return 3, "Weekday Office & Peak Corridor Rush"
        elif (12 <= hour <= 16) or (21 <= hour <= 22):
            if busy_corridor and hour >= 16:
                return 3, "Evening IT/Mall Corridor Buildup"
            return 2, "Moderate Daytime City Traffic"
        else:
            return 1, "Late Night / Early Morning Clear Roads"

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)) * 1.25, 1)

@st.cache_data(ttl=3600)
def geocode_pune_place(place_query):
    q = urllib.parse.quote(f"{place_query}, Pune, Maharashtra, India")
    url = f"https://nominatim.openstreetmap.org/search?q={q}&format=json&limit=1"
    req = urllib.request.Request(url, headers={"User-Agent": "PuneSmartParkingStudentApp/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            results = json.loads(resp.read().decode())
            if results:
                return float(results[0]["lat"]), float(results[0]["lon"])
    except Exception:
        pass
    return None

@st.cache_data(ttl=300)
def get_road_route(lat1, lon1, lat2, lon2):
    if TOMTOM_API_KEY:
        tt_url = (
            f"https://api.tomtom.com/routing/1/calculateRoute/"
            f"{lat1},{lon1}:{lat2},{lon2}/json?traffic=true&key={TOMTOM_API_KEY}"
        )
        try:
            with urllib.request.urlopen(tt_url, timeout=4) as resp:
                data = json.loads(resp.read().decode())
                route = data["routes"][0]
                summary = route["summary"]
                coords = [(pt["latitude"], pt["longitude"]) for pt in route["legs"][0]["points"]]
                dist_km = round(summary["lengthInMeters"] / 1000, 1)
                live_mins = max(5, int(round(summary["travelTimeInSeconds"] / 60)))
                delay_mins = int(round(summary.get("trafficDelayInSeconds", 0) / 60))
                return coords, dist_km, live_mins, delay_mins, True
        except Exception:
            pass

    url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            route = data["routes"][0]
            coords = [(pt[1], pt[0]) for pt in route["geometry"]["coordinates"]]
            dist_km = round(route["distance"] / 1000, 1)
            base_mins = int(round(route["duration"] / 60))
            return coords, dist_km, base_mins, 0, False
    except Exception:
        dist_km = haversine_km(lat1, lon1, lat2, lon2)
        return [(lat1, lon1), (lat2, lon2)], dist_km, int(round((dist_km / 22) * 60)), 0, False

@st.cache_resource
def load_ml_artifact():
    model_path = os.path.join("models", "pune_rf_model.pkl")
    return joblib.load(model_path)

@st.cache_data
def load_historical_data():
    data_path = os.path.join("data", "pune_parking_data.csv")
    return pd.read_csv(data_path)

def render_analytics_section(hist_df, lots_df, key_prefix="user"):
    """Renders empty-slot graphs & insights (aggregated trends only — raw CSV stays hidden from users)."""
    st.subheader("Historical Empty-Spot Insights Across Pune")
    chart_lot = st.selectbox(
        "Filter Analytics by Location",
        ["All Pune Locations"] + lots_df["lot_name"].tolist(),
        key=f"{key_prefix}_analytics_filter",
    )
    filtered_df = hist_df if chart_lot == "All Pune Locations" else hist_df[hist_df["lot_name"] == chart_lot]

    hourly_avg = (
        filtered_df.groupby("hour", as_index=False)["available_slots"]
        .mean()
        .round(1)
        .sort_values("hour")
    )
    top_3_hours = hourly_avg.sort_values("available_slots", ascending=False).head(3)
    best_hours_str = ", ".join(
        [f"{int(r['hour']):02d}:00 ({r['available_slots']:.0f} free)" for _, r in top_3_hours.iterrows()]
    )

    dom_avg = (
        filtered_df.groupby("day_of_month", as_index=False)["available_slots"]
        .mean()
        .round(1)
        .sort_values("day_of_month")
    )
    top_3_days = dom_avg.sort_values("available_slots", ascending=False).head(3)
    best_days_str = ", ".join(
        [f"Day {int(r['day_of_month'])} ({r['available_slots']:.0f} free)" for _, r in top_3_days.iterrows()]
    )

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_avg = (
        filtered_df.groupby("day_name", as_index=False)["available_slots"]
        .mean()
        .round(1)
    )
    dow_avg["day_name"] = pd.Categorical(dow_avg["day_name"], categories=dow_order, ordered=True)
    dow_avg = dow_avg.sort_values("day_name")
    emptiest_weekday = dow_avg.sort_values("available_slots", ascending=False).iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.info(f"**🕒 Hours with Most Empty Spots:**\n\n{best_hours_str}")
    k2.info(f"**📅 Days of Month with Most Empty Spots:**\n\n{best_days_str} (Mid-month lull)")
    k3.info(f"**🗓️ Emptiest Day of Week:**\n\n{emptiest_weekday['day_name']} (Avg {emptiest_weekday['available_slots']:.0f} free slots)")

    g1, g2 = st.columns(2)
    with g1:
        fig_hour = px.bar(
            hourly_avg,
            x="hour",
            y="available_slots",
            title="Average Empty Spots by Hour of Day (00:00 – 23:00)",
            labels={"hour": "Hour of Day", "available_slots": "Avg Available Slots"},
            color="available_slots",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    with g2:
        fig_dom = px.line(
            dom_avg,
            x="day_of_month",
            y="available_slots",
            markers=True,
            title="Average Empty Spots by Day of the Month (1st – 31st)",
            labels={"day_of_month": "Day of Month", "available_slots": "Avg Available Slots"},
        )
        fig_dom.update_traces(line_color="#00CC96", line_width=3)
        st.plotly_chart(fig_dom, use_container_width=True)

    fig_dow = px.bar(
        dow_avg,
        x="day_name",
        y="available_slots",
        title="Average Empty Spots by Day of the Week",
        labels={"day_name": "Day of Week", "available_slots": "Avg Available Slots"},
        color="available_slots",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig_dow, use_container_width=True)

artifact = load_ml_artifact()
rf_model = artifact["model"]
lot_mapping = artifact["lot_mapping"]
metrics = artifact["metrics"]
hist_df = load_historical_data()

if "last_banner" not in st.session_state:
    st.session_state.last_banner = None
if "is_manager" not in st.session_state:
    st.session_state.is_manager = False

# ==========================================
# SIDEBAR: USER END vs. MANAGER/SERVER END
# ==========================================
with st.sidebar:
    st.header("🔐 Portal Access")
    portal_mode = st.radio(
        "Select Interface Mode",
        ["🚗 Driver / User End", "🖥️ Manager / Server End"],
        index=1 if st.session_state.is_manager else 0,
    )

    if portal_mode == "🖥️ Manager / Server End":
        if not st.session_state.is_manager:
            pin_input = st.text_input("Enter Manager PIN", type="password", placeholder="Hint: admin123")
            if st.button("Unlock Server Dashboard", use_container_width=True):
                if pin_input == MANAGER_PIN:
                    st.session_state.is_manager = True
                    st.rerun()
                else:
                    st.error("Invalid Manager PIN.")
            st.info("Raw ML dataset, gate sensor controls, and SQLite tables are restricted to authorized managers.")
        else:
            st.success("✅ Authenticated as Parking Manager")
            if st.button("🔒 Lock & Return to User End", use_container_width=True):
                st.session_state.is_manager = False
                st.rerun()
    else:
        st.session_state.is_manager = False
        st.caption("Public Driver Portal: View live availability, route ETA, ML predictions, empty-slot graphs & book spots.")

# ==========================================
# SHARED HEADER & LIVE KPI STRIP
# ==========================================
st.title("🅿️ Pune Smart Parking & ML Occupancy System")
role_tag = "🖥️ SERVER & MANAGER CONSOLE" if st.session_state.is_manager else "🚗 DRIVER / USER PORTAL"
st.caption(f"{role_tag} • Real-Time Slot Tracking & ML Arrival Prediction")

if st.session_state.last_banner:
    st.success(st.session_state.last_banner)
    st.session_state.last_banner = None

lots_df = get_all_lots()
cols = st.columns(len(lots_df))
for idx, row in lots_df.iterrows():
    avail_ratio = row["current_available"] / row["total_capacity"]
    status_badge = "🟢 Empty" if avail_ratio > 0.45 else ("🟠 Filling Fast" if avail_ratio >= 0.15 else "🔴 Almost Full")
    cols[idx].metric(
        label=f"{row['lot_name']} ({row['area']})",
        value=f"{row['current_available']} / {row['total_capacity']} Free",
        delta=f"{status_badge} • Rs. {row['base_rate_inr']}/hr",
        delta_color="off",
    )

st.divider()

# ==========================================
# VIEW A: DRIVER / USER END (PUBLIC)
# ==========================================
if not st.session_state.is_manager:
    u_tab1, u_tab2, u_tab3 = st.tabs([
        "🚗 1. Approach, Route & ML Prediction",
        "🎟️ 2. Book Parking Slot (Advance Rs.)",
        "📊 3. Empty-Slot Graphs & Insights",
    ])

    with u_tab1:
        left_col, right_col = st.columns([1.1, 1.4])

        with left_col:
            st.subheader("Plan Your Arrival")
            origin_choice = st.selectbox("Your Starting Location in Pune", list(PUNE_ORIGINS.keys()))

            if origin_choice == "📍 Custom Pune Area / Address...":
                custom_text = st.text_input("Type any Pune area or landmark", placeholder="e.g., Karve Nagar, Camp, Pimpri")
                if custom_text.strip():
                    geocoded = geocode_pune_place(custom_text.strip())
                    if geocoded:
                        origin_coords = geocoded
                        origin_name = custom_text.strip().title()
                    else:
                        st.warning("Could not pinpoint that exact street; defaulting to Shivajinagar Station.")
                        origin_coords = PUNE_ORIGINS["Shivajinagar Station"]
                        origin_name = "Shivajinagar Station"
                else:
                    origin_coords = PUNE_ORIGINS["Shivajinagar Station"]
                    origin_name = "Shivajinagar Station"
            else:
                origin_coords = PUNE_ORIGINS[origin_choice]
                origin_name = origin_choice

            selected_lot_name = st.selectbox("Select Pune Destination", lots_df["lot_name"].tolist())
            selected_lot = lots_df[lots_df["lot_name"] == selected_lot_name].iloc[0]
            lot_id = selected_lot["lot_id"]

            now = get_pune_now()
            arrival_hour = st.slider("Expected Arrival Hour (24h)", 0, 23, now.hour)
            day_of_month = st.slider("Day of Month (1–31)", 1, 31, now.day)
            day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            day_name = st.selectbox("Day of Week", day_names, index=now.weekday())
            dow = day_names.index(day_name)
            is_weekend = 1 if dow >= 5 else 0

            route_coords, dist_km, base_mins, live_delay, used_tomtom = get_road_route(
                origin_coords[0], origin_coords[1], selected_lot["lat"], selected_lot["lon"]
            )

            if used_tomtom:
                traffic_level = 3 if live_delay >= 8 else (2 if live_delay >= 3 else 1)
                traffic_reason = f"Live TomTom Traffic (+{live_delay} min delay)"
                eta_mins = base_mins
            else:
                traffic_level, traffic_reason = auto_detect_pune_traffic(arrival_hour, is_weekend, lot_id)
                traffic_multiplier = 1.0 if traffic_level == 1 else (1.35 if traffic_level == 2 else 1.75)
                eta_mins = max(5, int(round(base_mins * traffic_multiplier)))

            t_badge = ["Low (Smooth)", "Moderate", "Heavy Congestion"][traffic_level - 1]
            st.caption(f"🛰️ **Live Pune Traffic:** `{t_badge}` (*{traffic_reason}*)")

            input_df = pd.DataFrame([{
                "lot_code": lot_mapping[lot_id],
                "hour": arrival_hour,
                "day_of_week": dow,
                "day_of_month": day_of_month,
                "is_weekend": is_weekend,
                "traffic_level": traffic_level,
                "total_capacity": int(selected_lot["total_capacity"]),
            }])
            predicted_free = int(round(rf_model.predict(input_df)[0]))
            predicted_free = max(0, min(int(selected_lot["total_capacity"]), predicted_free))
            pred_ratio = predicted_free / int(selected_lot["total_capacity"])

            st.markdown("### Live vs. Arrival Prediction")
            m1, m2, m3 = st.columns(3)
            m1.metric("Live Free Now", f"{selected_lot['current_available']} slots", f"Cap: {selected_lot['total_capacity']}")
            m2.metric(f"Predicted at {arrival_hour:02d}:00", f"{predicted_free} slots", f"{predicted_free - int(selected_lot['current_available']):+d} vs now")
            m3.metric("Road Distance & ETA", f"{dist_km} km", f"~{eta_mins} mins drive")

            if pred_ratio < 0.20:
                alt_candidates = lots_df[lots_df["lot_id"] != lot_id].copy()
                alt_candidates["free_ratio"] = alt_candidates["current_available"] / alt_candidates["total_capacity"]
                best_alt = alt_candidates.sort_values("free_ratio", ascending=False).iloc[0]
                st.warning(
                    f"⚠️ **High Congestion Alert:** {selected_lot_name} is predicted to be **Almost Full** ({predicted_free} slots left). "
                    f"**Smart Reroute:** Head to **{best_alt['lot_name']} ({best_alt['area']})** instead — **{best_alt['current_available']} green spots** open right now!"
                )
            else:
                st.info(
                    f"🌱 **Eco-Impact:** Pre-booking your spot saves ~**11 mins** of circling and prevents **~0.42 kg CO₂** emissions."
                )

        with right_col:
            st.subheader("Pune Live Parking Map & Approach Route")
            st.markdown(
                "**Marker Legend:** &nbsp; 🟢 **Empty (>45% Free)** &nbsp; | &nbsp; "
                "🟠 **Filling Fast (15%–45% Free)** &nbsp; | &nbsp; 🔴 **Almost Full (<15% Free)** &nbsp; | &nbsp; 🔵 **Your Origin**"
            )

            pune_map = folium.Map(location=[18.5250, 73.8650], zoom_start=12, tiles="OpenStreetMap")

            folium.Marker(
                location=origin_coords,
                tooltip=f"Start: {origin_name}",
                popup=f"<b>Your Location:</b> {origin_name}",
                icon=folium.Icon(color="blue", icon="user", prefix="fa"),
            ).add_to(pune_map)

            route_color = "#16A34A" if traffic_level == 1 else ("#EA580C" if traffic_level == 2 else "#DC2626")
            folium.PolyLine(
                locations=route_coords,
                color=route_color,
                weight=5,
                opacity=0.85,
                tooltip=f"Driving Route: {dist_km} km (~{eta_mins} mins)",
            ).add_to(pune_map)

            for _, row in lots_df.iterrows():
                avail = row["current_available"]
                cap = row["total_capacity"]
                ratio = avail / cap

                if ratio > 0.45:
                    color, status_text = "green", "EMPTY (Plenty of Spots)"
                elif ratio >= 0.15:
                    color, status_text = "orange", "FILLING FAST"
                else:
                    color, status_text = "red", "ALMOST FULL"

                if row["lot_id"] == lot_id:
                    folium.Circle(
                        location=[row["lat"], row["lon"]],
                        radius=550,
                        color=route_color,
                        fill=True,
                        fill_opacity=0.12,
                    ).add_to(pune_map)

                popup_html = (
                    f"<b>{row['lot_name']}</b> ({row['area']})<br>"
                    f"Status: <b>{status_text}</b><br>"
                    f"Available: <b>{avail} / {cap}</b><br>"
                    f"Rate: Rs. {row['base_rate_inr']}/hr"
                )
                folium.Marker(
                    location=[row["lat"], row["lon"]],
                    popup=folium.Popup(popup_html, max_width=250),
                    tooltip=f"{row['lot_name']} — {avail}/{cap} Free ({status_text})",
                    icon=folium.Icon(color=color, icon="car", prefix="fa"),
                ).add_to(pune_map)

            st_folium(pune_map, width=720, height=470, returned_objects=[])

    with u_tab2:
        book_col, lookup_col = st.columns([1.1, 1.2])

        with book_col:
            st.subheader("Reserve Your Spot in Advance")
            with st.form("user_booking_form", clear_on_submit=True):
                b_lot_name = st.selectbox("Choose Parking Hub", lots_df["lot_name"].tolist())
                b_lot = lots_df[lots_df["lot_name"] == b_lot_name].iloc[0]

                user_name = st.text_input("Driver Name", placeholder="e.g., Rahul Sharma")
                vehicle_no = st.text_input("Vehicle Number", placeholder="e.g., MH-12-AB-1234")
                b_hour = st.slider("Arrival Time Slot (Hour)", 0, 23, 18)
                advance_amt = st.selectbox(
                    "Advance Booking Amount (Rs.)",
                    [50, 100, 150, 200],
                    format_func=lambda x: f"Rs. {x} (Adjusted against final parking bill)",
                )
                pay_mode = st.selectbox("Payment Method", ["UPI (GPay / PhonePe)", "Debit / Credit Card", "NetBanking"])

                submitted = st.form_submit_button("✅ Pay Advance & Lock Slot", use_container_width=True)
                if submitted:
                    if not user_name.strip() or not vehicle_no.strip():
                        st.error("Please enter both Driver Name and Vehicle Number.")
                    else:
                        ok, msg, booking_id = create_booking(
                            b_lot["lot_id"], user_name, vehicle_no, b_hour, advance_amt
                        )
                        if ok:
                            st.session_state.last_banner = (
                                f"✅ Booking Confirmed! Save your Booking ID: **{booking_id}** ({pay_mode}, Rs. {advance_amt}). {msg}"
                            )
                            st.rerun()
                        else:
                            st.error(msg)

        with lookup_col:
            st.subheader("Manage Your Booking (By Booking ID)")
            st.caption("For privacy, drivers can only look up or cancel their own reservation using their Booking ID.")
            search_id = st.text_input("Enter Your Booking ID", placeholder="e.g., BK-A1B2C3").strip().upper()
            if search_id:
                all_b = get_bookings()
                match = all_b[all_b["booking_id"] == search_id]
                if match.empty:
                    st.warning("No reservation found with that Booking ID.")
                else:
                    rec = match.iloc[0]
                    st.info(
                        f"**Booking ID:** `{rec['booking_id']}` | **Status:** `{rec['status']}`\n\n"
                        f"**Location:** {rec['lot_name']} | **Vehicle:** {rec['vehicle_no']}\n\n"
                        f"**Arrival Hour:** {rec['arrival_hour']:02d}:00 | **Advance Paid:** Rs. {rec['advance_paid_inr']}"
                    )
                    if rec["status"] == "CONFIRMED":
                        if st.button("Cancel My Booking (Restore +1 Slot)"):
                            ok, msg = cancel_booking(search_id)
                            if ok:
                                st.session_state.last_banner = msg
                                st.rerun()
                            else:
                                st.error(msg)

    with u_tab3:
        render_analytics_section(hist_df, lots_df, key_prefix="user")

# ==========================================
# VIEW B: MANAGER / SERVER END (RESTRICTED)
# ==========================================
else:
    m_tab1, m_tab2, m_tab3 = st.tabs([
        "📁 1. Restricted ML Dataset Explorer",
        "🗄️ 2. Server Control & SQLite Database",
        "📊 3. Empty-Slot Analytics & Graphs",
    ])

    with m_tab1:
        st.subheader("🔒 Restricted Pune Historical Dataset (`pune_parking_data.csv`)")
        st.caption(
            f"Visible only to authenticated managers • {len(hist_df):,} hourly records • Random Forest R² = {metrics['r2']} (MAE = {metrics['mae']} slots)"
        )

        d_lot = st.selectbox("Filter Dataset by Hub", ["All"] + lots_df["lot_name"].tolist(), key="ds_filter")
        view_df = hist_df if d_lot == "All" else hist_df[hist_df["lot_name"] == d_lot]

        st.dataframe(view_df.head(500), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Download Full Pune Dataset (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="pune_parking_manager_export.csv",
            mime="text/csv",
        )

    with m_tab2:
        st.subheader("Server Gate Sensor Controls & Live SQLite Database")
        sim_col, reset_col = st.columns([2, 1])

        with sim_col:
            st.markdown("**Simulate Physical Gate Sensor Trigger**")
            target_lot_name = st.selectbox("Target Parking Hub", lots_df["lot_name"].tolist(), key="srv_lot")
            target_lot = lots_df[lots_df["lot_name"] == target_lot_name].iloc[0]
            sb1, sb2 = st.columns(2)
            if sb1.button("🚙 Walk-in Car Enters (-1)", use_container_width=True):
                ok, msg, _, _ = adjust_slot_count(target_lot["lot_id"], -1, "Manager Gate Entry Trigger")
                if ok:
                    st.session_state.last_banner = f"SERVER UPDATE — {msg}"
                    st.rerun()
                else:
                    st.error(msg)
            if sb2.button("🚗 Car Exits Lot (+1)", use_container_width=True):
                ok, msg, _, _ = adjust_slot_count(target_lot["lot_id"], +1, "Manager Gate Exit Trigger")
                if ok:
                    st.session_state.last_banner = f"SERVER UPDATE — {msg}"
                    st.rerun()
                else:
                    st.error(msg)

        with reset_col:
            st.markdown("**Database Maintenance**")
            if st.button("🔄 Reset All Demo Counts", use_container_width=True):
                reset_demo_database()
                st.session_state.last_banner = "Server database reset to default Pune capacities!"
                st.rerun()

        st.divider()
        st.markdown("**1. `parking_lots` Table (Live Server Counts)**")
        st.dataframe(get_all_lots(), use_container_width=True, hide_index=True)

        st.markdown("**2. All Customer `bookings` (Manager View)**")
        all_bookings = get_bookings()
        st.dataframe(all_bookings, use_container_width=True, hide_index=True)

        st.markdown("**3. `occupancy_events` Audit Log**")
        st.dataframe(get_events(30), use_container_width=True, hide_index=True)

    with m_tab3:
        render_analytics_section(hist_df, lots_df, key_prefix="mgr")