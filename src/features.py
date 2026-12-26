import pandas as pd 

# 6 fitur node-invariant: berpusat di ~0 untuk semua chassis (dingin maupun panas)
FITUR_NODE = [
    "inlet_dev_24h",
    "outlet_dev_24h",
    "delta_t_dev_24h",
    "roc_10m",
    "roc_3h",
    "inlet_vs_rack_dev",
]

def buat_fitur_node(df: pd.DataFrame) -> pd.DataFrame:
    """Membentuk fitur adaptif 24 jam (tahan regime shift & berlaku lintas chassis).
    Kolom input wajib: ['inlet', 'outlet', 'power', 'rack_mean_inlet']
    """
    
    f = df.copy()
    f["delta_t"] = f["outlet"] - f["inlet"]
    f["roc_10m"] = f["inlet"].diff(1)
    f["roc_3h"] = f["inlet"].diff(10)

    f["inlet_dev_24h"] = f["inlet"] - f["inlet"].rolling(144, min_periods=36).mean()
    f["outlet_dev_24h"] = f["outlet"] - f["outlet"].rolling(144, min_periods=36).mean()
    f["delta_t_dev_24h"] = f["delta_t"] - f["delta_t"].rolling(144, min_periods=36).mean()

    selisih_rack = f["inlet"] - f["rack_mean_inlet"]
    f["inlet_vs_rack_dev"] = selisih_rack - selisih_rack.rolling(144, min_periods=36).mean()

    # Fitur level Rack untuk mendeteksi CRAC Failure
    f["rack_dev_24h"] = (
        f["rack_mean_inlet"] - f["rack_mean_inlet"].rolling(144, min_periods=36).mean()
    )
    return f.dropna().reset_index(drop=True)