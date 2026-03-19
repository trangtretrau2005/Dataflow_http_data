import streamlit as st
import pandas as pd
import requests
import plotly.graph_objects as go
import time
from datetime import datetime

# --- 1. CẤU HÌNH GIAO DIỆN & STYLE ---
st.set_page_config(page_title="Enterprise Predictive Autoscaling Center", layout="wide")

# Tùy chỉnh CSS để tạo giao diện Dark Mode chuyên nghiệp
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .metric-value { font-size: 32px; font-weight: bold; color: #00d4ff; }
    .metric-label { font-size: 14px; color: #8b949e; text-transform: uppercase; }
    .stAlert { background-color: #161b22; border: 1px solid #30363d; padding: 15px; border-radius: 8px; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SIDEBAR CONSOLE ---
st.sidebar.header("🛡️ Operation Console")
timeframe = st.sidebar.selectbox("Timeframe", ["1p", "5p", "15p"], index=1)
model_name = st.sidebar.selectbox("Model Strategy", ["prophet", "xgboost"])
start_time = st.sidebar.text_input("Start Window", "1995-08-23 00:00:00")
end_time = st.sidebar.text_input("End Window", "1995-08-23 05:00:00")
refresh_rate = st.sidebar.slider("Simulation Speed (Refresh Rate)", 0.01, 1.0, 0.05)

execute_btn = st.sidebar.button("🚀 Execute Live Stream")

# --- 3. HÀM XỬ LÝ API ---
def get_scaling_data():
    url = "http://127.0.0.1:8000/recommendation"
    payload = {
        "timeframe": timeframe,
        "model": model_name,
        "start_time": start_time,
        "end_time": end_time
    }
    try:
        resp = requests.post(url, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()["data"]
    except Exception as e:
        st.error(f"❌ Connection Error: {e}")
    return None

# --- 4. GIAO DIỆN CHÍNH ---
st.title("🛡️ Enterprise Predictive Autoscaling Center")

# Khởi tạo Placeholders để cập nhật Real-time
metric_placeholder = st.empty()
alert_placeholder = st.empty()
chart_requests_placeholder = st.empty()
chart_bytes_placeholder = st.empty()
log_placeholder = st.empty()

if execute_btn:
    raw_data = get_scaling_data()
    
    if raw_data:
        full_df = pd.DataFrame(raw_data)
        full_df['Time'] = pd.to_datetime(full_df['Time'])
        
        # VÒNG LẶP STREAMING MÔ PHỎNG LIVE
        for i in range(1, len(full_df) + 1):
            current_df = full_df.iloc[:i]
            latest = current_df.iloc[-1]
            
            # A. CẬP NHẬT METRIC CARDS (Custom HTML)
            with metric_placeholder.container():
                c1, c2, c3, c4 = st.columns(4)
                # Tính toán Utilization dựa trên năng lực tối đa (Giả định CAP=100)
                util = (latest['Act_Req'] / (latest['N_Recommended'] * 100)) * 100
                
                c1.metric("ACTIVE NODES", f"{latest['N_Recommended']} SV", delta=f"{int(latest['Action'])} Action")
                c2.metric("INCOMING LOAD", f"{int(latest['Act_Req'])} Req", delta=f"{int(latest['Act_Req'] - latest['Pred_Req'])} vs Pred")
                c3.metric("CPU UTIL", f"{util:.1f}%")
                c4.metric("LOAD STRATEGY", latest['Detected_Label'])

            # B. CẬP NHẬT ALERT BOX
            with alert_placeholder.container():
                action = int(latest["Action"])
                if action > 0:
                    st.markdown(f'<div class="stAlert" style="color:#2ecc71">🟢 [SCALE-OUT] Provisioning +{action} node(s) to cluster. Target CPU: {latest["CPU_Target"]*100}%</div>', unsafe_allow_html=True)
                elif action < 0:
                    st.markdown(f'<div class="stAlert" style="color:#e67e22">🟡 [SCALE-IN] Releasing {abs(action)} node(s). Cooldown active: {latest["Cooldown_Remaining"]}m</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="stAlert" style="color:#3498db">🔵 [STABLE] System running at optimal capacity. Strategy: STATIONARY</div>', unsafe_allow_html=True)

            # C. BIỂU ĐỒ REQUESTS (DỰ BÁO VS THỰC TẾ VS NODES)
            with chart_requests_placeholder.container():
                fig_req = go.Figure()
                # Thực tế
                fig_req.add_trace(go.Scatter(x=current_df['Time'], y=current_df['Act_Req'], name="Actual Traffic (Req)", line=dict(color='#00ff88', width=2)))
                # Dự báo (Dashed)
                fig_req.add_trace(go.Scatter(x=current_df['Time'], y=current_df['Pred_Req'], name="Predicted Load", line=dict(color='#00d4ff', dash='dot')))
                # Nodes (Step Chart - Trục Y bên phải)
                fig_req.add_trace(go.Scatter(x=current_df['Time'], y=current_df['N_Recommended'], name="Node Capacity", 
                                             line=dict(color='#ff9f00', shape='hv', width=3), yaxis="y2"))
                
                fig_req.update_layout(
                    title="Traffic Volume & Infrastructure Scaling",
                    template="plotly_dark", height=400,
                    yaxis=dict(title="Requests", color="#00d4ff", gridcolor="#232629"),
                    yaxis2=dict(title="Nodes", overlaying="y", side="right", color="#ff9f00", gridcolor="#232629"),
                    margin=dict(l=0, r=0, t=40, b=0),
                    legend=dict(orientation="h", y=1.1, x=1, xanchor="right")
                )
                st.plotly_chart(fig_req, use_container_width=True, config={'displayModeBar': False})

            # D. BIỂU ĐỒ BYTES (TRAFFIC VOLUME)
            with chart_bytes_placeholder.container():
                fig_bytes = go.Figure()
                fig_bytes.add_trace(go.Scatter(x=current_df['Time'], y=current_df['Act_Byte'], name="Actual Bytes", fill='tozeroy', line=dict(color='#a29bfe')))
                fig_bytes.update_layout(
                    title="Network Throughput (Bytes)",
                    template="plotly_dark", height=250,
                    yaxis=dict(title="Bytes Sum", gridcolor="#232629"),
                    margin=dict(l=0, r=0, t=40, b=0)
                )
                st.plotly_chart(fig_bytes, use_container_width=True, config={'displayModeBar': False})

            # E. OPERATION LOG TABLE (Chỉ hiện 5 bản ghi mới nhất)
            with log_placeholder.container():
                st.markdown("### 📋 Recent Scaling Actions")
                log_df = current_df.tail(5)[['Time', 'Detected_Label', 'N_Current', 'N_Recommended', 'Action', 'CPU_Target']]
                st.dataframe(log_df, use_container_width=True)

            time.sleep(refresh_rate)
        
        st.success("🏁 Stream complete. Final infrastructure state: Stable.")
else:
    st.info("👋 Welcome! Configure your window and click 'Execute Live Stream' to begin monitoring.")