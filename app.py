import streamlit as st
import psycopg2
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from yahooquery import search
from datetime import datetime

# ---------------------------- CUSTOM STYLING ----------------------------
st.set_page_config(page_title="Stock Prediction App", layout="wide")

st.markdown("""
    <style>
        html, body, [class*="css"] {
            background-color: white !important;
            color: black !important;
        }
        .main, .block-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }
        header, footer {
            visibility: hidden;
        }
        .custom-header h1 {
            font-size: 3em;
            margin-bottom: 0;
        }
        .custom-header h2 {
            font-size: 2em;
            margin: 0;
        }
        .custom-header h3 {
            font-size: 1.2em;
            margin-top: 0.3em;
            color: #333;
        }
    </style>
""", unsafe_allow_html=True)

# ---------------------------- HEADER ----------------------------
def app_header():
    st.markdown("""
        <div class="custom-header">
            <h1>ARC</h1>
            <h2>INVESTMENTS</h2>
            <h3>FINANCIAL INSIGHTS APP</h3>
        </div>
    """, unsafe_allow_html=True)

# ---------------------------- DATABASE CONNECTION ----------------------------
def get_connection():
    return psycopg2.connect(
        dbname="financialmarket",
        user="postgres",
        password="Ronil138",
        host="localhost",
        port="5432"
    )

# ---------------------------- AUTHENTICATION ----------------------------
def authenticate(email, password):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM Users WHERE Email=%s AND Password=%s", (email, password))
    user = cur.fetchone()
    cur.close()
    conn.close()
    return user

# ---------------------------- DATABASE UTILS ----------------------------
def sync_assetid_sequence():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT setval('assets_assetid_seq', (SELECT MAX(assetid) FROM Assets));")
    conn.commit()
    cur.close()
    conn.close()

def populate_default_assets():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM Assets")
    count = cur.fetchone()[0]
    if count == 0:
        default_assets = [
            ("Apple Inc.", "AAPL"),
            ("Microsoft Corp.", "MSFT"),
            ("Amazon.com Inc.", "AMZN"),
            ("Alphabet Inc.", "GOOGL"),
            ("Tesla Inc.", "TSLA")
        ]
        for name, symbol in default_assets:
            cur.execute("INSERT INTO Assets (name, symbol) VALUES (%s, %s) ON CONFLICT (symbol) DO NOTHING", (name, symbol))
        conn.commit()
        sync_assetid_sequence()
    cur.close()
    conn.close()

def fetch_assets():
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM Assets", conn)
    conn.close()
    return df

def insert_transaction(user_id, asset_id, date, amount, price, txn_type):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO Transactions (user_id, assetid, date, amount, price, type) VALUES (%s, %s, %s, %s, %s, %s)",
                (int(user_id), int(asset_id), date, int(amount), float(price), txn_type))
    conn.commit()
    cur.close()
    conn.close()

def user_portfolio(user_id):
    conn = get_connection()
    df = pd.read_sql("""
        SELECT T.assetid, A.name, A.symbol,
               SUM(CASE WHEN T.type='BUY' THEN T.amount ELSE -T.amount END) AS netamount
        FROM Transactions T
        JOIN Assets A ON T.assetid = A.assetid
        WHERE T.user_id = %s
        GROUP BY T.assetid, A.name, A.symbol
        HAVING SUM(CASE WHEN T.type='BUY' THEN T.amount ELSE -T.amount END) > 0
    """, conn, params=(user_id,))
    conn.close()
    return df

def insert_single_asset(name, symbol):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO Assets (name, symbol) VALUES (%s, %s) ON CONFLICT (symbol) DO NOTHING;", (name, symbol))
    conn.commit()
    cur.close()
    conn.close()
    sync_assetid_sequence()
    st.success(f"Asset {name} ({symbol}) added successfully!")

def predict_stock_movement(symbol):
    df = yf.download(symbol, period="6mo")
    if len(df) < 60:
        st.warning("Not enough data to predict.")
        return
    df['Return'] = df['Close'].pct_change()
    df['Target'] = (df['Return'].shift(-1) > 0).astype(int)
    df = df.dropna()

    features = ['Open', 'High', 'Low', 'Close', 'Volume']
    X = df[features]
    y = df['Target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    st.metric("Prediction Accuracy", f"{accuracy * 100:.2f}%")

    pred = model.predict([df[features].iloc[-1]])[0]
    movement = "UP" if pred == 1 else "DOWN"
    st.success(f"The model predicts the stock will go: **{movement}**")

def plot_market_trend(symbol):
    df = yf.download(symbol, period="6mo")
    if df.empty:
        st.warning("No data available for this stock.")
    else:
        st.line_chart(df["Close"])

def generate_market_data_all():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT generate_market_data(assetid) FROM Assets;")
    conn.commit()
    cur.close()
    conn.close()
    st.success("Historical market data generated for all assets.")

# ---------------------------- MAIN APP ----------------------------
app_header()

if "user" not in st.session_state:
    st.session_state.user = None

if not st.session_state.user:
    option = st.radio("Select", ["Login", "Register"])
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if option == "Login":
        if st.button("Login"):
            user = authenticate(email, password)
            if user:
                st.session_state.user = user
                st.success(f"Welcome, {user[1]}!")
                st.rerun()
            else:
                st.error("Invalid credentials")
    else:
        name = st.text_input("Name")
        if st.button("Register"):
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("INSERT INTO Users (Name, Email, Password) VALUES (%s, %s, %s)", (name, email, password))
            conn.commit()
            cur.close()
            conn.close()
            st.success("User registered! Please login.")
else:
    user = st.session_state.user
    st.sidebar.success(f"Logged in as {user[1]}")
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.rerun()

    populate_default_assets()
    assets = fetch_assets()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Stock Prediction & Analysis",
        "Available Stocks",
        "Portfolio",
        "Transactions",
        "Market Trends"
    ])

    with tab1:
        st.subheader("Stock Prediction & Trend Analysis")
        company_name = st.selectbox("Select company", assets["name"], key="selectbox_tab1")
        symbol = assets[assets["name"] == company_name]["symbol"].values[0]
        if st.button("Predict Movement"):
            predict_stock_movement(symbol)

    with tab2:
        st.subheader("Available Stocks")

        company_selected = st.selectbox("Search & Select Company", assets["name"], key="selectbox_tab2")
        selected_asset = assets[assets["name"] == company_selected]
        st.write("Selected Company Details:")
        st.dataframe(selected_asset)

        with st.expander("Add Stock Manually"):
            name = st.text_input("Stock Name")
            symbol = st.text_input("Symbol")
            if st.button("Add Stock"):
                insert_single_asset(name, symbol)

    with tab3:
        st.subheader("Your Portfolio")
        df = user_portfolio(user[0])

        if not df.empty:
            df["Current Price"] = df["symbol"].apply(lambda sym: yf.Ticker(sym).info.get("regularMarketPrice", 0))
            df["Value"] = df["netamount"] * df["Current Price"]
            total_value = df["Value"].sum()

            st.dataframe(df[["name", "symbol", "netamount", "Current Price", "Value"]], use_container_width=True)
            st.markdown(f"### Total Portfolio Value: ₹{total_value:,.2f}")
        else:
            st.info("No holdings yet.")

    with tab4:
        st.subheader("Buy/Sell Stocks")
        company_name_txn = st.selectbox("Select company", assets["name"], key="selectbox_tab4")
        symbol_txn = assets[assets["name"] == company_name_txn]["symbol"].values[0]
        txn_type = st.radio("Transaction Type", ["BUY", "SELL"])
        amount = st.number_input("Amount", min_value=1)
        price = st.number_input("Price", min_value=1.0)
        if st.button("Submit Transaction"):
            asset_id = int(assets[assets["symbol"] == symbol_txn]["assetid"].values[0])
            insert_transaction(user[0], asset_id, datetime.now().date(), amount, price, txn_type)
            st.success("Transaction recorded!")

    with tab5:
        st.subheader("Market Trends")
        company_name_mt = st.selectbox("Select company", assets["name"], key="selectbox_tab5")
        symbol_mt = assets[assets["name"] == company_name_mt]["symbol"].values[0]
        plot_market_trend(symbol_mt)

        if st.button("Generate Historical Market Data"):
            generate_market_data_all()
