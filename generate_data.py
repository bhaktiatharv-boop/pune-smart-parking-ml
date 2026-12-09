import os
import numpy as np
import pandas as pd

# Seed for reproducibility
np.random.seed(42)

# 4 Distinct Pune Parking Hubs
PUNE_LOTS = [
    {
        "lot_id": "PUN_01",
        "lot_name": "Phoenix Marketcity",
        "area": "Viman Nagar",
        "lat": 18.5622,
        "lon": 73.9167,
        "total_capacity": 500,
        "base_rate_inr": 50,
        "weekend_boost": 0.25,
    },
    {
        "lot_id": "PUN_02",
        "lot_name": "The Pavillion Mall",
        "area": "Senapati Bapat Road",
        "lat": 18.5338,
        "lon": 73.8299,
        "total_capacity": 350,
        "base_rate_inr": 40,
        "weekend_boost": 0.18,
    },
    {
        "lot_id": "PUN_03",
        "lot_name": "Seasons Mall & Amanora",
        "area": "Hadapsar",
        "lat": 18.5196,
        "lon": 73.9314,
        "total_capacity": 450,
        "base_rate_inr": 40,
        "weekend_boost": 0.22,
    },
    {
        "lot_id": "PUN_04",
        "lot_name": "FC Road Multi-Level Parking",
        "area": "Deccan Gymkhana",
        "lat": 18.5225,
        "lon": 73.8414,
        "total_capacity": 200,
        "base_rate_inr": 30,
        "weekend_boost": 0.15,
    },
]

def generate_pune_parking_dataset():
    # Generate 180 days (6 months) of hourly timestamps
    date_range = pd.date_range(start="2026-06-01 00:00:00", periods=180 * 24, freq="h")
    records = []

    for lot in PUNE_LOTS:
        cap = lot["total_capacity"]

        for ts in date_range:
            hour = ts.hour
            dow = ts.dayofweek          # 0 = Mon, 6 = Sun
            dom = ts.day                # 1 to 31
            is_weekend = 1 if dow >= 5 else 0

            # 1. Base Hourly Occupancy Pattern (Emptiest: 01:00 - 09:00 & 23:00)
            if 0 <= hour <= 6:
                hourly_factor = 0.08
            elif 7 <= hour <= 9:
                hourly_factor = 0.18
            elif 10 <= hour <= 12:
                hourly_factor = 0.45
            elif 13 <= hour <= 16:
                hourly_factor = 0.62
            elif 17 <= hour <= 21:
                hourly_factor = 0.80  # Evening rush
            else:  # 22:00 - 23:00
                hourly_factor = 0.28

            # 2. Day-of-Week Factor (Tue/Wed are emptiest)
            if dow in [1, 2]:
                dow_factor = -0.08
            elif is_weekend:
                dow_factor = lot["weekend_boost"]
            else:
                dow_factor = 0.0

            # 3. Day-of-Month Factor (10th-18th mid-month is emptiest; 1st-5th & 25th-31st busiest)
            if 10 <= dom <= 18:
                dom_factor = -0.09
            elif dom <= 5 or dom >= 25:
                dom_factor = 0.08
            else:
                dom_factor = 0.0

            # Combine factors + Gaussian noise
            noise = np.random.normal(0, 0.04)
            occ_ratio = np.clip(hourly_factor + dow_factor + dom_factor + noise, 0.03, 0.98)

            occupied_slots = int(round(cap * occ_ratio))
            available_slots = cap - occupied_slots

            # Derive traffic level (1 = Low, 2 = Moderate, 3 = Heavy)
            if occ_ratio < 0.40:
                traffic_level = 1
            elif occ_ratio < 0.72:
                traffic_level = 2
            else:
                traffic_level = 3

            records.append({
                "timestamp": ts,
                "lot_id": lot["lot_id"],
                "lot_name": lot["lot_name"],
                "area": lot["area"],
                "lat": lot["lat"],
                "lon": lot["lon"],
                "total_capacity": cap,
                "occupied_slots": occupied_slots,
                "available_slots": available_slots,
                "occupancy_pct": round(occ_ratio * 100, 2),
                "hour": hour,
                "day_of_week": dow,
                "day_name": ts.strftime("%A"),
                "day_of_month": dom,
                "is_weekend": is_weekend,
                "traffic_level": traffic_level,
                "base_rate_inr": lot["base_rate_inr"],
            })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "pune_parking_data.csv")
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Generated {len(df):,} rows across {len(PUNE_LOTS)} Pune locations -> {output_path}")

if __name__ == "__main__":
    generate_pune_parking_dataset()