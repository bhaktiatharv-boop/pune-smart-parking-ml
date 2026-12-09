import os
import sqlite3
import uuid
from datetime import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database", "pune_parking.db")

DEFAULT_LOTS = [
    ("PUN_01", "Phoenix Marketcity", "Viman Nagar", 18.5622, 73.9167, 500, 340, 50),
    ("PUN_02", "The Pavillion Mall", "Senapati Bapat Road", 18.5338, 73.8299, 350, 225, 40),
    ("PUN_03", "Seasons Mall & Amanora", "Hadapsar", 18.5236, 73.9355, 450, 310, 40),
    ("PUN_04", "FC Road Multi-Level Parking", "Deccan Gymkhana", 18.5204, 73.8412, 200, 95, 30),
]

def get_connection():
    os.makedirs("database", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS parking_lots (
            lot_id TEXT PRIMARY KEY,
            lot_name TEXT NOT NULL,
            area TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            total_capacity INTEGER NOT NULL,
            current_available INTEGER NOT NULL,
            base_rate_inr INTEGER NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            booking_id TEXT PRIMARY KEY,
            lot_id TEXT NOT NULL,
            lot_name TEXT NOT NULL,
            user_name TEXT NOT NULL,
            vehicle_no TEXT NOT NULL,
            arrival_hour INTEGER NOT NULL,
            advance_paid_inr INTEGER NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS occupancy_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            lot_id TEXT NOT NULL,
            lot_name TEXT NOT NULL,
            event_type TEXT NOT NULL,
            change_delta INTEGER NOT NULL,
            before_count INTEGER NOT NULL,
            after_count INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    cur.execute("SELECT COUNT(*) FROM parking_lots")
    if cur.fetchone()[0] == 0:
        cur.executemany("""
            INSERT INTO parking_lots 
            (lot_id, lot_name, area, lat, lon, total_capacity, current_available, base_rate_inr)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, DEFAULT_LOTS)

    conn.commit()
    conn.close()

def get_all_lots():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM parking_lots", conn)
    conn.close()
    return df

def get_lot_by_id(lot_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM parking_lots WHERE lot_id = ?", (lot_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None

def adjust_slot_count(lot_id, delta, event_type):
    """
    Atomically increases (+1) or decreases (-1) available slots.
    Returns (success: bool, message: str, before: int, after: int)
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT lot_name, total_capacity, current_available FROM parking_lots WHERE lot_id = ?", (lot_id,))
    row = cur.fetchone()

    if not row:
        conn.close()
        return False, "Parking lot not found.", 0, 0

    lot_name, cap, before = row["lot_name"], row["total_capacity"], row["current_available"]
    after = before + delta

    if after < 0:
        conn.close()
        return False, f"No empty slots left at {lot_name}!", before, before
    if after > cap:
        conn.close()
        return False, f"{lot_name} is already at maximum empty capacity ({cap}).", before, before

    cur.execute("UPDATE parking_lots SET current_available = ? WHERE lot_id = ?", (after, lot_id))
    cur.execute("""
        INSERT INTO occupancy_events (lot_id, lot_name, event_type, change_delta, before_count, after_count, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (lot_id, lot_name, event_type, delta, before, after, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    conn.commit()
    conn.close()
    return True, f"{lot_name}: {before} → {after} available slots ({event_type})", before, after

def create_booking(lot_id, user_name, vehicle_no, arrival_hour, advance_paid_inr):
    lot = get_lot_by_id(lot_id)
    if not lot:
        return False, "Invalid parking lot.", None

    success, msg, before, after = adjust_slot_count(lot_id, -1, f"Advance Booking ({vehicle_no})")
    if not success:
        return False, msg, None

    booking_id = f"BK-{uuid.uuid4().hex[:6].upper()}"
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO bookings (booking_id, lot_id, lot_name, user_name, vehicle_no, arrival_hour, advance_paid_inr, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'CONFIRMED', ?)
    """, (
        booking_id,
        lot_id,
        lot["lot_name"],
        user_name.strip(),
        vehicle_no.strip().upper(),
        arrival_hour,
        advance_paid_inr,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    ))
    conn.commit()
    conn.close()
    return True, f"Booked! Slot count reduced from {before} → {after}.", booking_id

def cancel_booking(booking_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT lot_id, status, vehicle_no FROM bookings WHERE booking_id = ?", (booking_id,))
    row = cur.fetchone()
    if not row or row["status"] != "CONFIRMED":
        conn.close()
        return False, "Booking already cancelled or not found."

    cur.execute("UPDATE bookings SET status = 'CANCELLED' WHERE booking_id = ?", (booking_id,))
    conn.commit()
    conn.close()

    success, msg, before, after = adjust_slot_count(row["lot_id"], +1, f"Booking Cancelled ({row['vehicle_no']})")
    return success, f"Booking {booking_id} cancelled. Slots restored: {before} → {after}."

def get_bookings():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM bookings ORDER BY created_at DESC", conn)
    conn.close()
    return df

def get_events(limit=25):
    conn = get_connection()
    df = pd.read_sql_query(f"SELECT * FROM occupancy_events ORDER BY event_id DESC LIMIT {limit}", conn)
    conn.close()
    return df

def reset_demo_database():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM parking_lots")
    cur.execute("DELETE FROM bookings")
    cur.execute("DELETE FROM occupancy_events")
    cur.executemany("""
        INSERT INTO parking_lots 
        (lot_id, lot_name, area, lat, lon, total_capacity, current_available, base_rate_inr)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, DEFAULT_LOTS)
    conn.commit()
    conn.close()