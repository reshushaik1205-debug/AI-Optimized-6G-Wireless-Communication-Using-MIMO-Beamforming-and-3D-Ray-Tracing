"""Repeatable Phase 1 baseline experiments across distance, frequency, power, bandwidth, and noise."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from backend.simulation.config import SimulationRunConfig, WirelessSystemConfig
from backend.wireless.system_6g import SixGWirelessEngine

DEFAULT_EXPERIMENTS_DIR = (
    Path(__file__).resolve().parents[2] / "results" / "reports" / "baseline_experiments"
)


@dataclass(frozen=True)
class BaselineExperimentSuite:
    """Structured results from all five repeatable Phase 1 baseline experiments."""

    distance_experiment: pd.DataFrame
    frequency_experiment: pd.DataFrame
    tx_power_experiment: pd.DataFrame
    bandwidth_experiment: pd.DataFrame
    noise_figure_experiment: pd.DataFrame
    combined_summary: pd.DataFrame


def _evaluate_parameter_list(
    engine: SixGWirelessEngine,
    experiment_name: str,
    varied_param_name: str,
    configs: list[tuple[float, WirelessSystemConfig]],
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for param_val, cfg in configs:
        m = engine.evaluate_point_link(cfg)
        row = asdict(m)
        row["experiment"] = experiment_name
        row["varied_parameter"] = varied_param_name
        row["varied_value"] = float(param_val)
        row["noise_figure_db"] = cfg.receiver.noise_figure_db
        row["random_seed"] = cfg.simulation.random_seed
        rows.append(row)
    return pd.DataFrame(rows)


def run_baseline_experiments(
    base_config: WirelessSystemConfig | None = None,
    output_dir: Path | str | None = DEFAULT_EXPERIMENTS_DIR,
    base_seed: int = 42,
) -> BaselineExperimentSuite:
    """Run five repeatable parametric wireless experiments using real calculations.

    Sweeps:
        1. Tx-Rx distance (m)
        2. Carrier frequency (GHz)
        3. Transmit power (dBm)
        4. Channel bandwidth (MHz)
        5. Receiver noise figure (dB)

    Saves organized CSVs and a JSON metadata summary when output_dir is provided.
    """
    cfg = base_config or WirelessSystemConfig.from_yaml()
    engine = SixGWirelessEngine()

    distances_m = [5.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0]
    frequencies_ghz = [3.5, 28.0, 60.0, 100.0, 140.0, 183.3, 220.0, 300.0]
    tx_powers_dbm = [0.0, 10.0, 17.0, 23.0, 30.0, 36.0, 40.0]
    bandwidths_mhz = [100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]
    noise_figures_db = [2.0, 5.0, 7.0, 10.0, 12.0, 15.0]

    def _with_seed(offset: int) -> SimulationRunConfig:
        return cfg.simulation.model_copy(update={"random_seed": int(base_seed + offset)})

    dist_df = _evaluate_parameter_list(
        engine,
        "distance_sweep",
        "distance_m",
        [
            (
                d,
                cfg.model_copy(
                    update={
                        "simulation": _with_seed(i),
                        "channel": cfg.channel.model_copy(update={"distance_m": d}),
                    }
                ),
            )
            for i, d in enumerate(distances_m)
        ],
    )

    freq_df = _evaluate_parameter_list(
        engine,
        "frequency_sweep",
        "carrier_frequency_ghz",
        [
            (
                f,
                cfg.model_copy(
                    update={
                        "simulation": _with_seed(100 + i),
                        "transmitter": cfg.transmitter.model_copy(
                            update={"carrier_frequency_ghz": f}
                        ),
                    }
                ),
            )
            for i, f in enumerate(frequencies_ghz)
        ],
    )

    power_df = _evaluate_parameter_list(
        engine,
        "tx_power_sweep",
        "tx_power_dbm",
        [
            (
                p,
                cfg.model_copy(
                    update={
                        "simulation": _with_seed(200 + i),
                        "transmitter": cfg.transmitter.model_copy(update={"tx_power_dbm": p}),
                    }
                ),
            )
            for i, p in enumerate(tx_powers_dbm)
        ],
    )

    bw_df = _evaluate_parameter_list(
        engine,
        "bandwidth_sweep",
        "bandwidth_mhz",
        [
            (
                b,
                cfg.model_copy(
                    update={
                        "simulation": _with_seed(300 + i),
                        "channel": cfg.channel.model_copy(update={"bandwidth_mhz": b}),
                    }
                ),
            )
            for i, b in enumerate(bandwidths_mhz)
        ],
    )

    nf_df = _evaluate_parameter_list(
        engine,
        "noise_figure_sweep",
        "noise_figure_db",
        [
            (
                nf,
                cfg.model_copy(
                    update={
                        "simulation": _with_seed(400 + i),
                        "receiver": cfg.receiver.model_copy(update={"noise_figure_db": nf}),
                    }
                ),
            )
            for i, nf in enumerate(noise_figures_db)
        ],
    )

    combined_df = pd.concat(
        [dist_df, freq_df, power_df, bw_df, nf_df],
        ignore_index=True,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dist_df.to_csv(out_path / "exp_distance.csv", index=False)
        freq_df.to_csv(out_path / "exp_frequency.csv", index=False)
        power_df.to_csv(out_path / "exp_tx_power.csv", index=False)
        bw_df.to_csv(out_path / "exp_bandwidth.csv", index=False)
        nf_df.to_csv(out_path / "exp_noise_figure.csv", index=False)
        combined_df.to_csv(out_path / "all_baseline_experiments.csv", index=False)

        summary_meta = {
            "base_seed": int(base_seed),
            "base_config": cfg.model_dump(),
            "experiment_counts": {
                "distance_sweep": len(dist_df),
                "frequency_sweep": len(freq_df),
                "tx_power_sweep": len(power_df),
                "bandwidth_sweep": len(bw_df),
                "noise_figure_sweep": len(nf_df),
                "total_runs": len(combined_df),
            },
        }
        (out_path / "baseline_experiments_summary.json").write_text(
            json.dumps(summary_meta, indent=2),
            encoding="utf-8",
        )

    return BaselineExperimentSuite(
        distance_experiment=dist_df,
        frequency_experiment=freq_df,
        tx_power_experiment=power_df,
        bandwidth_experiment=bw_df,
        noise_figure_experiment=nf_df,
        combined_summary=combined_df,
    )
