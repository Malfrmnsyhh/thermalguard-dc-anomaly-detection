from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.features import FITUR_NODE, buat_fitur_node

DATA_DIR = Path("data/raw")
MODEL_PATH = Path("models/thermalguard_v1.joblib")


def muat_rack065():
    files = {
        "inlet": DATA_DIR / "Marconi_A2_Inlet_Air_Temp.csv.gz",
        "outlet": DATA_DIR / "Marconi_A2_Outlet_Air_Temp.csv.gz",
        "power": DATA_DIR / "Marconi_A2_Power_Consumption.csv.gz",
    }
    header = list(pd.read_csv(files["inlet"], nrows=0).columns)
    kolom_r65 = [c for c in header if c.startswith("r065")]
    dtype_r65 = {c: "float32" for c in kolom_r65}

    print("Memuat 72 node Rack 065 (Inlet, Outlet, Power)...")
    inlet = pd.read_csv(files["inlet"], usecols=["index"] + kolom_r65, parse_dates=["index"], dtype=dtype_r65)
    outlet = pd.read_csv(files["outlet"], usecols=["index"] + kolom_r65, parse_dates=["index"], dtype=dtype_r65)
    power = pd.read_csv(files["power"], usecols=["index"] + kolom_r65, parse_dates=["index"], dtype=dtype_r65)
    return kolom_r65, inlet, outlet, power


def main():
    kolom_r65, inlet, outlet, power = muat_rack065()
    rack_mean = inlet[kolom_r65].mean(axis=1)
    mask_train = inlet["index"] < "2019-11-01"

    # 1. Ambil 1 node perwakilan per chassis (c01s01 .. c18s01 = 18 node) agar model mengenal seluruh zona vertikal
    node_latih = [f"r065c{c:02d}s01" for c in range(1, 19)]
    kumpulan_train = []
    for node in node_latih:
        df_n = pd.DataFrame({
            "inlet": inlet.loc[mask_train, node].values,
            "outlet": outlet.loc[mask_train, node].values,
            "power": power.loc[mask_train, node].values,
            "rack_mean_inlet": rack_mean.loc[mask_train].values,
        })
        kumpulan_train.append(buat_fitur_node(df_n)[FITUR_NODE])

    train_gabung = pd.concat(kumpulan_train, ignore_index=True)
    # Ambil 100.000 sampel acak yang mewakili seluruh 18 chassis agar training cepat & file model ringan
    train_sample = train_gabung.sample(n=100_000, random_state=42)
    print(f"Total baris latih 18 chassis: {len(train_gabung):,} -> sampel latih: {len(train_sample):,}")

    # 2. Latih StandardScaler + Isolation Forest (Level Node)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_sample[FITUR_NODE])

    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42, n_jobs=-1)
    iso.fit(X_train)

    # 3. Kalibrasi Ambang Level Rack (p99.5) & Rule RoC ASHRAE (3.33°C / 10 menit)
    rack_dev_train = (rack_mean[mask_train] - rack_mean[mask_train].rolling(144, min_periods=36).mean()).dropna()
    batas_rack = float(np.percentile(rack_dev_train, 99.5))
    batas_roc = 3.33
    batas_delta_t_dev = float(np.percentile(train_sample["delta_t_dev_24h"], 99.5))

    # 4. Verifikasi cepat pada node ujian r065c01s01 (Nov–Des + 3 skenario identik Fase 3–4)
    mask_test = ~mask_train
    test_inj = pd.DataFrame({
        "inlet": inlet.loc[mask_test, "r065c01s01"].values,
        "outlet": outlet.loc[mask_test, "r065c01s01"].values,
        "power": power.loc[mask_test, "r065c01s01"].values,
        "rack_mean_inlet": rack_mean.loc[mask_test].values,
        "label": 0,
        "skenario": "normal",
    })
    ramp = np.linspace(1.0, 6.0, 36, dtype=np.float32)
    test_inj.loc[1000:1035, ["inlet", "outlet", "rack_mean_inlet"]] += ramp[:, None]
    test_inj.loc[1000:1035, ["label", "skenario"]] = [1, "crac_failure"]
    test_inj.loc[3000:3035, "outlet"] += np.float32(8.0)
    test_inj.loc[3000:3035, ["label", "skenario"]] = [1, "airflow_blockage"]
    test_inj.loc[5000:5005, "inlet"] += np.float32(7.0)
    test_inj.loc[5000:5005, ["label", "skenario"]] = [1, "sensor_spike"]

    test_df = buat_fitur_node(test_inj)
    X_test = scaler.transform(test_df[FITUR_NODE])
    pred_node = (iso.predict(X_test) == -1).astype(int)
    pred_rack = (test_df["rack_dev_24h"].values > batas_rack).astype(int)
    pred_hybrid = ((pred_node == 1) | (pred_rack == 1)).astype(int)

    y_true = test_df["label"].values
    tn, fp, fn, tp = confusion_matrix(y_true, pred_hybrid).ravel()
    print("\n=== Verifikasi Model Produksi (ThermalGuard Hybrid Multi-Chassis) ===")
    print(f"Ambang Rack (p99.5): {batas_rack:.2f}°C | Ambang Delta-T dev (p99.5): {batas_delta_t_dev:.2f}°C")
    print(f"TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}")
    print(f"Precision: {precision_score(y_true, pred_hybrid):.3f} | Recall: {recall_score(y_true, pred_hybrid):.3f} | "
          f"F1: {f1_score(y_true, pred_hybrid):.3f} | FAR: {fp/(fp+tn)*100:.2f}%")
    for sken in ["crac_failure", "airflow_blockage", "sensor_spike"]:
        m = test_df["skenario"] == sken
        print(f"  {sken:18s}: {pred_hybrid[m].sum():2d}/{m.sum()} ({pred_hybrid[m].mean()*100:.1f}%)")

    # 5. Simpan artefak model + profil baseline 72 node (untuk Simulator & API nanti)
    baseline_nodes = {
        c: {
            "chassis": int(c[5:7]),
            "slot": int(c[8:10]),
            "inlet_mean": float(inlet.loc[mask_train, c].mean()),
            "outlet_mean": float(outlet.loc[mask_train, c].mean()),
            "power_mean": float(power.loc[mask_train, c].mean()),
        }
        for c in kolom_r65
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    artefak = {
        "fitur_node": FITUR_NODE,
        "scaler": scaler,
        "iso_model": iso,
        "batas_rack": batas_rack,
        "batas_roc": batas_roc,
        "batas_delta_t_dev": batas_delta_t_dev,
        "baseline_nodes": baseline_nodes,
    }
    joblib.dump(artefak, MODEL_PATH, compress=3)
    print(f"\nModel tersimpan di: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()