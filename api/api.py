import os
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime, timedelta
from typing import List

app = FastAPI(title="Unified Predictive & Proactive Scaling API")

INPUT_1S_PATH = r"../data/clean_data/test/test_1s.csv"
RESULT_MODEL_DIR = r"../model/result_model"
ACTUAL_DATA_DIR = r"../data/clean_data/test"

CAP_MAX_REQ = 100 
CAP_MAX_BYTE = 1000000

STRATEGY_MAP = {
    "SPIKE":      {"m": 1.5, "cpu_target": 0.30, "cool": 20},
    "RAMP":       {"m": 1.2, "cpu_target": 0.60, "cool": 7},
    "PERIODIC":   {"m": 1.1, "cpu_target": 0.75, "cool": 3},
    "STATIONARY": {"m": 1.0, "cpu_target": 0.55, "cool": 12}
}

CONFIG_REQ = {
    "1p":  {"K_MIN": 7.5,  "S_MIN": 8.0,  "MAG_MIN": 6, "R2_MIN": 0.05, "RA_MIN": 0.12, "SE_MAX": 0.90},
    "5p":  {"K_MIN": 15.0, "S_MIN": 15.0, "MAG_MIN": 7, "R2_MIN": 0.03, "RA_MIN": 0.12, "SE_MAX": 0.90},
    "15p": {"K_MIN": 9.0,  "S_MIN": 12.0, "MAG_MIN": 7, "R2_MIN": 0.30, "RA_MIN": 0.25, "SE_MAX": 0.60}
}

CONFIG_BYTE = {
    "1p":  {"K_MIN": 35.0,  "S_MIN": 20.0,  "MAG_MIN": 150000, "R2_MIN": 0.05, "RA_MIN": 0.02, "SE_MAX": 0.85},
    "5p":  {"K_MIN": 450.0, "S_MIN": 50.0,  "MAG_MIN": 600000, "R2_MIN": 0.005, "RA_MIN": 0.005, "SE_MAX": 0.95},
    "15p": {"K_MIN": 500.0, "S_MIN": 250.0, "MAG_MIN": 850000, "R2_MIN": 0.005, "RA_MIN": 0.005, "SE_MAX": 0.98}
}
def get_metrics_nasa(R):
    EPS = 1e-9
    R = np.asarray(R, dtype=float)
    n = len(R)
    if n < 2: return [0]*7
    
    med = np.median(R)
    S = np.max(R) / (med if med > EPS else EPS)
    mu, sigma = R.mean(), R.std()
    K = np.mean(((R - mu) / (sigma if sigma > EPS else EPS))**4)
    
    x = np.arange(n)
    try:
        a, b = np.polyfit(x, R, 1)
        y_hat = a * x + b
        r2 = 1 - (np.sum((R - y_hat)**2) / (np.sum((R - mu)**2) + EPS))
    except: a, r2 = 0, 0
    
    r_auto = np.corrcoef(R[:-1], R[1:])[0, 1] if (sigma > EPS and n > 1) else 0.0
    fft_vals = np.abs(np.fft.rfft(R - mu))**2
    ps = np.sum(fft_vals)
    if ps > EPS:
        psd = fft_vals / ps
        psd = psd[psd > 0]
        s_ent = -np.sum(psd * np.log2(psd)) / np.log2(len(psd)) if len(psd) > 1 else 1.0
    else: s_ent = 1.0
    return S, K, r2, a, sigma/mu, r_auto, s_ent

def classify_traffic(metrics, val_max, config_dict, mode):
    S, K, R2, slope, CV, r_auto, s_ent = metrics
    th = config_dict[mode]
    # Thứ tự ưu tiên: SPIKE (0) > RAMP (2) > PERIODIC (1)
    if (K > th["K_MIN"] or S > th["S_MIN"]) and val_max > th["MAG_MIN"]: return 0
    if R2 > th["R2_MIN"] and abs(slope) > 1e-9: return 2
    if r_auto > th["RA_MIN"] and s_ent < th["SE_MAX"]: return 1
    return 3

def get_final_label(req_id, byte_id):
    # Chọn nhãn nguy hiểm nhất (ID nhỏ nhất, trừ STATIONARY=3)
    if req_id == 3 and byte_id == 3: return "STATIONARY", 3
    final_id = min(req_id, byte_id, key=lambda x: x if x != 3 else 99) 
    names = {0: "SPIKE", 1: "PERIODIC", 2: "RAMP", 3: "STATIONARY"}
    return names[final_id], final_id

class RecommendationRequest(BaseModel):
    timeframe: str   # "1p", "5p", "15p"
    model: str       # "prophet", "xgboost"
    start_time: str
    end_time: str
class ForecastRequest(BaseModel):
    timeframe: str   # "1p", "5p", "15p"
    model: str       # "prophet", "xgboost"
    start_time: str
    end_time: str
@app.post("/recommendation")
def get_recommendation(req: RecommendationRequest):
    try:
        # 1. ĐỌC DỮ LIỆU DỰ BÁO (Tương lai)
        tf_map = {"1p": "1m", "5p": "5m", "15p": "15m"}
        file_path = os.path.join(RESULT_MODEL_DIR, f"{req.model}_{tf_map[req.timeframe]}.pkl")
        with open(file_path, "rb") as f:
            df_pred = pickle.load(f)
        df_pred["ts"] = pd.to_datetime(df_pred["ts"])
        mask_pred = (df_pred['ts'] >= req.start_time) & (df_pred['ts'] <= req.end_time)
        df_target = df_pred.loc[mask_pred].copy()

        # 2. ĐỌC DỮ LIỆU THỰC TẾ (Để Dashboard hiển thị thực tế vs dự báo)
        actual_file = os.path.join(ACTUAL_DATA_DIR, f"test_ts_{tf_map[req.timeframe]}.csv")
        df_actual_raw = pd.read_csv(actual_file)
        df_actual_raw['ts'] = pd.to_datetime(df_actual_raw['ts'])
        df_actual_raw.set_index('ts', inplace=True)

        # 3. ĐỌC DỮ LIỆU 1S (Để gán nhãn chủ động từ quá khứ)
        df_1s = pd.read_csv(INPUT_1S_PATH)
        df_1s['Start_Time'] = pd.to_datetime(df_1s['Start_Time'])
        df_1s.set_index('Start_Time', inplace=True)
        df_1s.sort_index(inplace=True)

        delta_min = {"1p": 1, "5p": 5, "15p": 15}[req.timeframe]
        history = []
        current_n = 1
        cooldown_timer = 0

        for _, row in df_target.iterrows():
            ts_now = row["ts"]
            
            # --- LẤY THỰC TẾ ---
            actual_row = df_actual_raw.loc[ts_now] if ts_now in df_actual_raw.index else None
            act_req = int(actual_row['req_count']) if actual_row is not None else 0
            act_byte = int(actual_row['bytes_sum']) if actual_row is not None else 0

            # --- GÁN NHÃN QUÁ KHỨ (Lùi thời gian) ---
            ts_past_start = ts_now - timedelta(minutes=delta_min)
            ts_past_end = ts_now - timedelta(seconds=1)
            past_data = df_1s.loc[ts_past_start : ts_past_end]

            if not past_data.empty:
                R_past, B_past = past_data["Total_Requests"].values, past_data["Total_Bytes"].values
                id_req = classify_traffic(get_metrics_nasa(R_past), R_past.max(), CONFIG_REQ, req.timeframe)
                id_byte = classify_traffic(get_metrics_nasa(B_past), B_past.max(), CONFIG_BYTE, req.timeframe)
                label_text, _ = get_final_label(id_req, id_byte)
            else:
                label_text = "STATIONARY"

            # --- QUYẾT ĐỊNH SCALING ---
            policy = STRATEGY_MAP.get(label_text, STRATEGY_MAP["STATIONARY"])
            n_req = np.ceil(row["y_req_pred"] / (CAP_MAX_REQ * policy["cpu_target"]))
            n_byte = np.ceil(row["y_bytes_pred"] / (CAP_MAX_BYTE * policy["cpu_target"]))
            n_needed = int(np.ceil(max(n_req, n_byte) * policy["m"]))

            # --- COOLDOWN LOGIC ---
            cooldown_timer = max(0, cooldown_timer - delta_min)
            old_n = current_n
            
            if n_needed > current_n:
                current_n = n_needed
                cooldown_timer = policy["cool"]
            elif n_needed < current_n and cooldown_timer <= 0:
                current_n = n_needed
                cooldown_timer = policy["cool"]

            history.append({
                "Time": ts_now.isoformat(),
                "Detected_Label": label_text,
                "Pred_Req": round(row["y_req_pred"], 2),
                "Act_Req": act_req,
                "Act_Byte": act_byte,
                "N_Current": old_n,
                "N_Recommended": current_n,
                "Action": current_n - old_n,
                "Cooldown_Remaining": cooldown_timer,
                "CPU_Target": policy["cpu_target"]
            })

        return {"status": "ok", "data": history}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/forecast")
def get_forecast_data(req: ForecastRequest):
    """
    API này trả về dữ liệu dự báo thô từ file .pkl
    Dùng để Dashboard vẽ biểu đồ Requests/Bytes dự báo.
    """
    try:
        # 1. Ánh xạ timeframe sang hậu tố file
        tf_map = {"1p": "1m", "5p": "5m", "15p": "15m"}
        if req.timeframe not in tf_map:
            raise HTTPException(status_code=400, detail="Timeframe không hợp lệ")

        file_path = os.path.join(RESULT_MODEL_DIR, f"{req.model}_{tf_map[req.timeframe]}.pkl")
        
        # 2. Kiểm tra file tồn tại
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Không tìm thấy file dự báo: {file_path}")

        # 3. Đọc dữ liệu từ file pkl
        with open(file_path, "rb") as f:
            df_pkl = pickle.load(f)
        
        # 4. Tiền xử lý dữ liệu
        df_pkl["ts"] = pd.to_datetime(df_pkl["ts"])
        
        # 5. Lọc theo khoảng thời gian yêu cầu
        mask = (df_pkl['ts'] >= req.start_time) & (df_pkl['ts'] <= req.end_time)
        df_filtered = df_pkl.loc[mask].copy()

        if df_filtered.empty:
            return {
                "status": "warning", 
                "message": "Không tìm thấy dữ liệu trong khoảng thời gian này",
                "data": []
            }

        # 6. Chuẩn hóa format trả về cho Dashboard
        results = []
        for _, row in df_filtered.iterrows():
            results.append({
                "time": row["ts"].isoformat(),
                "y_req_pred": round(float(row["y_req_pred"]), 2),
                "y_bytes_pred": round(float(row["y_bytes_pred"]), 2)
            })

        return {
            "status": "ok",
            "metadata": {
                "model": req.model,
                "timeframe": req.timeframe,
                "count": len(results)
            },
            "data": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống: {str(e)}")
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)