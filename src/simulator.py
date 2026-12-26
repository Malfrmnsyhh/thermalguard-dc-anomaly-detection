from collections import deque
from datetime import datetime, timedelta
import numpy as np

from src.detector import ThermalGuardDetector


class RackTelemetrySimulator:
    """Simulator real-time 72 node Rack 065 berbasis profil Marconi A2 + injeksi skenario."""

    def __init__(self, baseline_nodes: dict, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.baseline = baseline_nodes
        self.node_ids = sorted(baseline_nodes.keys())
        self.current_time = datetime(2026, 12, 26, 8, 0, 0)

        # Riwayat 144 step (24 jam) per node & level rack untuk fitur rolling adaptif
        self.hist = {
            nid: {
                "inlet": deque(maxlen=144),
                "outlet": deque(maxlen=144),
                "delta_t": deque(maxlen=144),
                "selisih_rack": deque(maxlen=144),
            }
            for nid in self.node_ids
        }
        self.rack_hist = deque(maxlen=144)

        # Status skenario injeksi aktif
        self.active_scenario = "normal"
        self.target_node = "r065c12s04"
        self.scenario_step = 0
        self.scenario_duration = 0

        # Pemanasan 40 step normal agar rolling mean 24 jam & roc_3h langsung siap pakai
        for _ in range(40):
            self._generate_raw_tick()

    def inject_scenario(self, scenario: str, target_node: str = "r065c12s04", duration: int = 12):
        """Aktifkan skenario: 'normal', 'crac_failure', 'airflow_blockage', atau 'sensor_spike'."""
        self.active_scenario = scenario
        self.target_node = target_node
        self.scenario_step = 0
        self.scenario_duration = duration

    def _generate_raw_tick(self):
        self.current_time += timedelta(minutes=10)
        raw_in, raw_out, raw_pwr = {}, {}, {}

        # Hitung offset gangguan sesuai skenario aktif
        crac_offset = 0.0
        if self.active_scenario == "crac_failure":
            progres = min(1.0, (self.scenario_step + 1) / max(1, self.scenario_duration))
            crac_offset = 1.0 + 5.0 * progres  # naik bertahap +1..+6°C di seluruh rack

        for nid in self.node_ids:
            b = self.baseline[nid]
            t_in = b["inlet_mean"] + float(self.rng.normal(0.0, 0.35)) + crac_offset
            t_out = b["outlet_mean"] + float(self.rng.normal(0.0, 0.45)) + crac_offset
            pwr = max(0.0, b["power_mean"] + float(self.rng.normal(0.0, 6.0)))

            if nid == self.target_node:
                if self.active_scenario == "airflow_blockage":
                    t_out += 8.5  # panas terperangkap -> outlet & delta_t melonjak
                elif self.active_scenario == "sensor_spike":
                    t_in += 7.5   # lonjakan mendadak pada sensor inlet

            raw_in[nid], raw_out[nid], raw_pwr[nid] = t_in, t_out, pwr

        # Catat ke buffer history & hitung fitur tiap node
        rack_mean = float(np.mean(list(raw_in.values())))
        self.rack_hist.append(rack_mean)
        rack_dev_24h = rack_mean - float(np.mean(self.rack_hist))

        nodes_payload = []
        for nid in self.node_ids:
            h = self.hist[nid]
            t_in, t_out, pwr = raw_in[nid], raw_out[nid], raw_pwr[nid]
            dt = t_out - t_in
            selisih = t_in - rack_mean

            prev_in = h["inlet"][-1] if len(h["inlet"]) >= 1 else t_in
            in_3h_ago = h["inlet"][-18] if len(h["inlet"]) >= 18 else prev_in

            h["inlet"].append(t_in)
            h["outlet"].append(t_out)
            h["delta_t"].append(dt)
            h["selisih_rack"].append(selisih)

            nodes_payload.append({
                "node_id": nid,
                "chassis": self.baseline[nid]["chassis"],
                "slot": self.baseline[nid]["slot"],
                "inlet": t_in,
                "outlet": t_out,
                "power": pwr,
                "delta_t": dt,
                "inlet_dev_24h": t_in - float(np.mean(h["inlet"])),
                "outlet_dev_24h": t_out - float(np.mean(h["outlet"])),
                "delta_t_dev_24h": dt - float(np.mean(h["delta_t"])),
                "roc_10m": t_in - prev_in,
                "roc_3h": t_in - in_3h_ago,
                "inlet_vs_rack_dev": selisih - float(np.mean(h["selisih_rack"])),
            })

        # Majukan penghitung durasi skenario
        if self.active_scenario != "normal":
            self.scenario_step += 1
            if self.scenario_step >= self.scenario_duration:
                self.active_scenario = "normal"

        return nodes_payload, rack_dev_24h

    def step(self) -> dict:
        nodes_payload, rack_dev_24h = self._generate_raw_tick()
        return {
            "timestamp": self.current_time.isoformat(),
            "active_scenario": self.active_scenario,
            "rack_dev_24h": rack_dev_24h,
            "nodes_payload": nodes_payload,
        }


def demo_cli():
    detector = ThermalGuardDetector()
    sim = RackTelemetrySimulator(detector.baseline_nodes)

    jadwal = [
        (1, "normal", "r065c12s04", 2),
        (3, "airflow_blockage", "r065c12s04", 3),
        (7, "sensor_spike", "r065c01s01", 2),
        (10, "crac_failure", "r065c12s04", 8),
    ]
    jadwal_map = {t: (sken, target, dur) for t, sken, target, dur in jadwal}

    print("=== DEMO SIMULASI REAL-TIME THERMALGUARD (72 NODE RACK 065) ===\n")
    for tick in range(1, 20):
        if tick in jadwal_map:
            sken, target, dur = jadwal_map[tick]
            sim.inject_scenario(sken, target_node=target, duration=dur)
            print(f"\n>>> [INJEKSI SKENARIO] tick={tick} -> {sken.upper()} (target={target}, durasi={dur})")

        raw_tick = sim.step()
        hasil = detector.score_rack(raw_tick["nodes_payload"], raw_tick["rack_dev_24h"])
        s = hasil["summary"]
        kritis = [n for n in hasil["nodes"] if n["status"] == "CRITICAL"]
        contoh = f" | contoh: {kritis[0]['node_id']} ({kritis[0]['root_cause']})" if kritis else ""

        print(
            f"Tick {tick:2d} | {raw_tick['timestamp']} | Rack: {hasil['rack_status']:8s} "
            f"| Health: {hasil['rack_health_score']:5.1f} | CRAC_dev: {hasil['rack_dev_24h']:+5.2f}°C "
            f"| Crit:{s['critical']:2d} Warn:{s['warning']:2d} Norm:{s['normal']:2d}{contoh}"
        )


if __name__ == "__main__":
    demo_cli()