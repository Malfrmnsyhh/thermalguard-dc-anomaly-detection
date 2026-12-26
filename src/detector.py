from pathlib import Path
import joblib
import numpy as np
import pandas as pd


class ThermalGuardDetector:
    """Mesin deteksi anomali 3 lapis (Rule + Isolation Forest + Rack CRAC Monitor)."""

    def __init__(self, model_path: str | Path = "models/thermalguard_v1.joblib"):
        artefak = joblib.load(model_path)
        self.fitur_node = artefak["fitur_node"]
        self.scaler = artefak["scaler"]
        self.iso_model = artefak["iso_model"]
        self.batas_rack = artefak["batas_rack"]
        self.batas_roc = artefak["batas_roc"]
        self.batas_delta_t_dev = artefak["batas_delta_t_dev"]
        self.baseline_nodes = artefak["baseline_nodes"]

    def score_rack(self, nodes_data: list[dict], rack_dev_24h: float) -> dict:
        """Menilai seluruh 72 node Rack 065 sekaligus dalam satu batch cepat."""
        df_feat = pd.DataFrame(nodes_data)[self.fitur_node]
        X_scaled = self.scaler.transform(df_feat)

        # Skor Isolation Forest: makin positif (> 0) = makin anomali
        iso_scores = -self.iso_model.decision_function(X_scaled)
        is_crac_rack = rack_dev_24h > self.batas_rack

        hasil_nodes = []
        n_critical, n_warning = 0, 0

        for item, iso_score in zip(nodes_data, iso_scores):
            iso_val = float(iso_score)
            is_spike = abs(item["roc_10m"]) > self.batas_roc
            is_airflow = item["delta_t_dev_24h"] > self.batas_delta_t_dev
            is_iso = iso_val > 0.0

            # Diagnosis akar masalah (Explainable Alert untuk operator DC Ops)
            if is_spike:
                root_cause = "sensor_spike"
            elif is_airflow:
                root_cause = "airflow_blockage"
            elif is_crac_rack:
                root_cause = "crac_failure"
            elif is_iso:
                root_cause = "multivariate_anomaly"
            else:
                root_cause = "normal"

            # Status & Health Score (0-100) untuk pewarnaan heatmap
            if is_spike or is_airflow or is_crac_rack:
                status = "CRITICAL"
                penalti = max(0.0, iso_val * 120.0) + (35.0 if is_crac_rack else 45.0)
                health_score = max(5.0, min(49.0, 75.0 - penalti))
                n_critical += 1
            elif is_iso:
                status = "WARNING"
                health_score = max(50.0, min(69.0, 68.0 - iso_val * 100.0))
                n_warning += 1
            else:
                status = "NORMAL"
                # iso_val normal sekitar -0.20..0.00 -> dipetakan ke 75..100
                health_score = max(70.0, min(100.0, 75.0 + (-iso_val) * 125.0))

            hasil_nodes.append({
                "node_id": item["node_id"],
                "chassis": item["chassis"],
                "slot": item["slot"],
                "inlet": round(item["inlet"], 2),
                "outlet": round(item["outlet"], 2),
                "delta_t": round(item["delta_t"], 2),
                "power": round(item["power"], 1),
                "iso_score": round(iso_val, 4),
                "health_score": round(health_score, 1),
                "status": status,
                "root_cause": root_cause,
            })

        avg_health = float(np.mean([n["health_score"] for n in hasil_nodes]))
        rack_status = "CRITICAL" if n_critical > 0 else ("WARNING" if n_warning > 0 else "NORMAL")

        return {
            "rack_id": "r065",
            "rack_status": rack_status,
            "rack_health_score": round(avg_health, 1),
            "rack_dev_24h": round(float(rack_dev_24h), 2),
            "crac_alert": bool(is_crac_rack),
            "summary": {
                "total_nodes": len(hasil_nodes),
                "critical": n_critical,
                "warning": n_warning,
                "normal": len(hasil_nodes) - n_critical - n_warning,
            },
            "nodes": hasil_nodes,
        }