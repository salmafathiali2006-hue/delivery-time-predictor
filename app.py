import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Delivery ETA", page_icon="🛵", layout="wide")

st.markdown("""
<style>
.stApp { background: #0f172a; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: #111c34; border-right: 1px solid #1e293b; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
h1, h2, h3, label, p, span { color: #e2e8f0; }
.title { font-size: 2.4rem; font-weight: 800;
         background: linear-gradient(90deg, #22d3ee, #a78bfa);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.subtitle { color: #94a3b8; margin-bottom: 18px; }
.card {
    background: #1e293b; border: 1px solid #334155; border-radius: 16px;
    padding: 22px; box-shadow: 0 8px 24px rgba(0,0,0,.35);
}
.eta { font-size: 4.2rem; font-weight: 800; line-height: 1;
       background: linear-gradient(90deg, #22d3ee, #a78bfa);
       -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.muted { color: #94a3b8; }
.bar-bg { background: #334155; border-radius: 999px; height: 12px; margin-top: 14px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 999px; background: linear-gradient(90deg, #22d3ee, #a78bfa); }
.chip { display: inline-block; background: #0f172a; border: 1px solid #334155;
        border-radius: 999px; padding: 6px 14px; margin: 4px 6px 0 0; font-size: .9rem; color: #cbd5e1; }
div.stButton > button {
    width: 100%; background: linear-gradient(90deg, #22d3ee, #a78bfa); color: #0f172a;
    border: none; border-radius: 12px; padding: 12px; font-weight: 800; font-size: 1.05rem;
}
div.stButton > button:hover { filter: brightness(1.1); color: #0f172a; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    return (joblib.load('delivery_model.pkl'),
            joblib.load('scaler.pkl'),
            joblib.load('model_columns.pkl'))

model, scaler, columns = load_artifacts()

# ---------------- Sidebar inputs ----------------
st.sidebar.markdown("## 🛵 Order details")
distance = st.sidebar.slider("Distance (km)", 0.5, 20.0, 8.0, 0.5)
prep_time = st.sidebar.slider("Preparation time (min)", 5, 30, 15)
experience = st.sidebar.slider("Courier experience (years)", 0.0, 10.0, 3.0, 0.5)
st.sidebar.markdown("---")
weather = st.sidebar.selectbox("Weather", ['Clear', 'Rainy', 'Foggy', 'Snowy', 'Windy'])
traffic = st.sidebar.selectbox("Traffic level", ['Low', 'Medium', 'High'])
time_of_day = st.sidebar.selectbox("Time of day", ['Morning', 'Afternoon', 'Evening', 'Night'])
vehicle = st.sidebar.selectbox("Vehicle type", ['Bike', 'Scooter', 'Car'])
go = st.sidebar.button("Predict ETA")

# ---------------- Main ----------------
st.markdown('<div class="title">Delivery Time Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Machine learning estimate of how long an order takes to arrive</div>',
            unsafe_allow_html=True)

left, right = st.columns([3, 2])

with left:
    if go:
        input_df = pd.DataFrame([{
            'Distance_km': distance,
            'Preparation_Time_min': prep_time,
            'Courier_Experience_yrs': experience,
            'Weather': weather,
            'Traffic_Level': traffic,
            'Time_of_Day': time_of_day,
            'Vehicle_Type': vehicle
        }])
        input_df = pd.get_dummies(input_df, dtype=int)
        input_df = input_df.reindex(columns=columns, fill_value=0)

        num_cols = ['Distance_km', 'Preparation_Time_min', 'Courier_Experience_yrs']
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        pred = max(float(model.predict(input_df)[0]), 0)
        pct = min(pred / 120 * 100, 100)
        low, high = max(pred - 6, 0), pred + 6

        st.markdown(f"""
        <div class="card">
          <div class="muted">ESTIMATED DELIVERY TIME</div>
          <div class="eta">{pred:.0f} <span style="font-size:1.6rem">min</span></div>
          <div class="muted" style="margin-top:6px">Likely between {low:.0f} and {high:.0f} minutes</div>
          <div class="bar-bg"><div class="bar-fill" style="width:{pct:.0f}%"></div></div>
          <div class="muted" style="font-size:.8rem;margin-top:4px">scale: 0 – 120 min</div>
          <div style="margin-top:14px">
            <span class="chip">📍 {distance} km</span>
            <span class="chip">🍳 {prep_time} min prep</span>
            <span class="chip">🚦 {traffic} traffic</span>
            <span class="chip">🌦️ {weather}</span>
            <span class="chip">🕒 {time_of_day}</span>
            <span class="chip">🛵 {vehicle}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card">
          <div class="muted">ESTIMATED DELIVERY TIME</div>
          <div class="eta">-- <span style="font-size:1.6rem">min</span></div>
          <div class="muted" style="margin-top:6px">Set the order details in the sidebar, then press <b>Predict ETA</b>.</div>
        </div>
        """, unsafe_allow_html=True)

with right:
    st.markdown("#### What affects delivery time most?")
    coefs = pd.Series(model.coef_, index=columns)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(7)
    st.bar_chart(top)
    st.markdown('<div class="muted" style="font-size:.85rem">Positive = increases the time, '
                'negative = decreases it.</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Multiple Linear Regression | Test R² ≈ 0.82 | Typical error ≈ 6 min")