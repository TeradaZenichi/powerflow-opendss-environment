import json
import re
import pandas as pd
import numpy as np
from pathlib import Path
from .elements import BESS, BESSConfig, Grid, Load, PV, PVConfig, Results
from .evse import EVSE, EVSEConfig, load_ev_sessions, utc_timestamp
from .network import Network
from .tariffs import load_local_prices, publication_steps


_PHASE_DEMAND = re.compile(r"^P(.+)_([abcABC123])$")
_PHASE_NODE = {"a": 1, "b": 2, "c": 3, "1": 1, "2": 2, "3": 3}
_PHASE_NAME = {"1": "a", "2": "b", "3": "c"}


def _normalize_phase(value):
    text = str(value).lower()
    return _PHASE_NAME.get(text, text)


CASE_SCHEMA_VERSION = 1


def resolve_case_source(source: str | Path) -> tuple[Path, Path]:
    resolved = Path(source).expanduser().resolve()
    if resolved.is_dir():
        root = resolved
        config_path = root / "config.json"
    elif resolved.is_file():
        root = resolved.parent
        config_path = resolved
    else:
        raise FileNotFoundError(f"Case source not found: {resolved}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Case configuration not found: {config_path}")
    return root, config_path


def validate_case_config(config: dict) -> None:
    version = config.get("schema_version", CASE_SCHEMA_VERSION)
    if isinstance(version, bool) or version != CASE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported case schema_version {version!r}; "
            f"expected {CASE_SCHEMA_VERSION}"
        )


def load_data(path):
    """
    Loads the complete dataset from the specified path.
    """
    path, config_path = resolve_case_source(path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    validate_case_config(cfg)
    files = cfg.get("files", {})
    demand_path = path / files.get("demand", "demand.csv")
    price_path = path / files.get("prices", "price.csv")
    devices_path = path / files.get("devices", "devices.json")
    ev_sessions_path = path / files["ev_sessions"] if "ev_sessions" in files else None

    # prices.csv
    price_frame = pd.read_csv(price_path, parse_dates=["timestamp"])
    price_frame = price_frame.sort_values("timestamp").reset_index(drop=True)
    prices = price_frame["price_per_kwh"].to_numpy()
    ratio = float(cfg.get("grid", {}).get("feed_in_tariff_ratio", 1.0))
    sell_prices = price_frame["sell_price_per_kwh"].to_numpy() if "sell_price_per_kwh" in price_frame else prices * ratio
    if not np.isfinite(prices).all() or not np.isfinite(sell_prices).all():
        raise ValueError("Buy and sell prices must be finite")

    base_kv = cfg["base"]["v_base_kv"]
    base_kva = cfg["base"]["s_base_kva"]

    # circuit and line data
    topology = path / cfg["network"]["master"]
    load_bus_map = cfg["network"].get("load_bus_map", {})
    # Each demand bus maps to one bus, or to {bus: share} to split its demand over several buses.
    if not isinstance(load_bus_map, dict) or any(
            not isinstance(bus, str) or not bus or not (isinstance(target, str) and target or isinstance(target, dict) and target)
            for bus, target in load_bus_map.items()):
        raise ValueError("network.load_bus_map must map bus names to a bus name or to {bus: share}")

    representation = cfg["network"].get("representation")
    if representation is None:
        # Compatibility with existing cases; new cases declare their meaning.
        with open(topology, encoding="utf-8") as stream:
            match = re.search(r"phases\s*=\s*(\d+)", stream.read(), re.IGNORECASE)
        if match is None:
            raise ValueError("Declare network.representation when Master.dss does not declare phases")
        phases = int(match.group(1))
        representation = "single_phase_equivalent" if phases == 1 else "three_phase"
    else:
        phases = 3 if representation == "three_phase" else 1
    network = Network(representation, ("a", "b", "c")[:phases])

    # devices.json
    if devices_path.exists():
        with open(devices_path, "r", encoding="utf-8") as f:
            devices = json.load(f)
    else:
        devices = {}
    _validate_device_modes(devices)
    for group in (devices.get("bess", []), devices.get("pv", []), devices.get("evse", [])):
        for device in group:
            network.connected_phases(device.get("phases", network.phases))

    # PV profiles
    pv_profiles = {}
    pv_phase_profiles = {}
    profile_timestamps = []
    profile_frames = {}

    def profile_values(reference):
        filename, column = reference.split(":", 1)
        if filename not in profile_frames:
            frame = pd.read_csv(path / filename, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            profile_frames[filename] = frame
            profile_timestamps.append((f"PV profile {filename}", frame["timestamp"]))
        return profile_frames[filename][column].to_numpy(copy=True)

    for pv_data in devices.get("pv", []):
        pv_profiles[str(pv_data["id"])] = profile_values(pv_data["profile"])
        phase_profiles = {_normalize_phase(phase): profile_values(reference)
                          for phase, reference in pv_data.get("phase_profiles", {}).items()}
        if phase_profiles:
            phase_sum = sum(phase_profiles.values())
            if not np.allclose(
                phase_sum, pv_profiles[str(pv_data["id"])], rtol=0.0, atol=1e-9
            ):
                raise ValueError(
                    f"PV {pv_data['id']!r} phase profiles must sum to its total profile"
                )
        pv_phase_profiles[str(pv_data["id"])] = phase_profiles

    # demand.csv
    demand = pd.read_csv(demand_path, parse_dates=["timestamp"])
    demand = demand.sort_values("timestamp").reset_index(drop=True)

    timestamps = demand["timestamp"]
    _require_timestamps(price_frame["timestamp"], timestamps, "price.csv")
    timeline = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    feeder_release = np.zeros(len(timeline), dtype=int) if cfg.get("grid", {}).get("prices_known_in_advance") else None
    for label, profile_index in profile_timestamps:
        _require_timestamps(profile_index, timestamps, label)

    dt = get_dt_hours(demand)

    steps = len(demand)
    ev_sessions = load_ev_sessions(ev_sessions_path, devices.get("evse", []))
    session_information = cfg.get("ev", {}).get("session_information", "target_deadline")
    if session_information not in {"arrival_only", "target", "target_deadline"}:
        raise ValueError("ev.session_information must be arrival_only, target or target_deadline")

    return {
        "dt": dt,
        "case_path": path,
        "config_path": config_path,
        "name": cfg.get("name", path.name),
        "training_split": cfg.get("training_split", {}),
        "formulation": cfg.get("formulation"),
        "schema_version": cfg.get("schema_version", 1),
        "timestamps": timestamps,
        "steps": steps,
        "phases": phases,
        "network": network,
        "base_kv": base_kv,
        "base_kva": base_kva,
        "topology": topology,
        "load_bus_map": load_bus_map,
        "devices": devices,
        "pv_profiles": pv_profiles,
        "pv_phase_profiles": pv_phase_profiles,
        "ev_sessions": ev_sessions,
        "ev_session_information": session_information,
        "demand": demand,
        "prices": prices,
        "sell_prices": sell_prices,
        "feeder_publication_steps": publication_steps(price_frame, timeline, feeder_release),
        "local_prices": load_local_prices(path / files["local_prices"], timeline) if "local_prices" in files else {},
        "voltage_limits": cfg.get("voltage_limits", {}),
        "grid_limits": cfg.get("grid", {}),
        "feed_in_tariff_ratio": float(
            cfg.get("grid", {}).get("feed_in_tariff_ratio", 1.0)
        ),
    }

def episode_data(data, episode_idx, episode_steps, *, start_step=None):
    """Build devices and profiles for one episode."""

    episode_start = (data.get("start_step", 0) + episode_idx * episode_steps
                     if start_step is None else start_step)
    episode_end = episode_start + episode_steps

    if episode_end > data["steps"]:
        raise ValueError(
            f"Episode {episode_idx+1} with {episode_steps} steps exceeds total steps {data['steps']}"
        )
    
    window = slice(episode_start, episode_end)
    bess_list = [BESS(BESSConfig(**values)) for values in data["devices"].get("bess", [])]

    grid = Grid(data["prices"][window], data["sell_prices"][window])

    pv_list = []
    for pv_data in data["devices"].get("pv", []):
        device_id = str(pv_data["id"])
        profile = data["pv_profiles"][device_id][window]

        phase_profiles = {
            phase: values[window]
            for phase, values in data["pv_phase_profiles"].get(device_id, {}).items()
        }
        config = {**pv_data, "profile": profile, "phase_profiles": phase_profiles}
        pv_list.append(PV(PVConfig(**config)))

    load_list = []

    for col in data["demand"].columns:
        if not col.startswith("P"):
            continue
        phase_match = _PHASE_DEMAND.fullmatch(col)
        if phase_match:
            bus, phase = phase_match.groups()
            phase_node = _PHASE_NODE[phase.lower()]
            q_col = f"Q{bus}_{phase}"
        else:
            bus = col[1:]
            phase, phase_node = None, None
            q_col = f"Q{bus}"
        if q_col not in data["demand"]:
            raise ValueError(f"demand.csv is missing reactive column {q_col!r}")
        target = data.get("load_bus_map", {}).get(bus, bus)
        for node, share in (target.items() if isinstance(target, dict) else ((target, 1.0),)):
            load_list.append(
                Load(
                    id=f"Load_{bus}" + (f"_{node}" if isinstance(target, dict) else "") + (f"_{phase.lower()}" if phase else ""),
                    bus=node,
                    array_kw=data["demand"][col].to_numpy()[window] * share,
                    array_kvar=data["demand"][q_col].to_numpy()[window] * share,
                    phase_node=phase_node,
                )
            )

    episode_start_time = utc_timestamp(data["timestamps"].iloc[episode_start])
    episode_end_time = episode_start_time + pd.Timedelta(hours=data["dt"] * episode_steps)
    evse_list = []
    for values in data["devices"].get("evse", []):
        sessions = [
            session for session in data["ev_sessions"][str(values["id"])]
            if session.departure > episode_start_time and session.arrival < episode_end_time
        ]
        evse = EVSE(EVSEConfig(**values), sessions)
        evse.initialize(episode_start_time, data["dt"])
        evse_list.append(evse)

    return {
        "dt": data["dt"],
        "episode_start": episode_start,
        "timestamps": data["timestamps"].iloc[window].reset_index(drop=True),
        "steps": episode_steps,
        "phases": data["phases"],
        "base_kv": data["base_kv"],
        "topology": data["topology"],
        "grid": grid,
        "bess_list": bess_list,
        "pv_list": pv_list,
        "evse_list": evse_list,
        "load_list": load_list,
        "results": Results()
    }

def get_dt_hours(df):

    timestamps = pd.to_datetime(df["timestamp"])
    if len(timestamps) < 2:
        return 1.0
    differences = timestamps.diff().dropna().dt.total_seconds() / 3600.0
    if (differences <= 0.0).any() or not np.allclose(
        differences, differences.iloc[0], rtol=0.0, atol=1e-12
    ):
        raise ValueError("demand.csv timestamps must be increasing and equally spaced")
    return float(differences.iloc[0])


def _require_timestamps(actual, expected, label):
    if not pd.DatetimeIndex(actual).equals(pd.DatetimeIndex(expected)):
        raise ValueError(f"{label} timestamps must exactly match demand.csv")


def _validate_device_modes(devices):
    for kind in ("bess", "pv"):
        for device in devices.get(kind, []):
            connection = str(device.get("connection", "wye")).lower()
            if connection not in {"wye", "delta"}:
                raise ValueError("connection must be 'wye' or 'delta'")
            if connection == "delta" and {
                _normalize_phase(phase) for phase in device.get("phases", ())
            } != {"a", "b", "c"}:
                raise ValueError("delta devices must define phases a, b and c")
            if str(device.get("dispatch_mode", "aggregate")).lower() not in {
                "aggregate", "per_phase"
            }:
                raise ValueError("dispatch_mode must be 'aggregate' or 'per_phase'")
            if (
                kind == "pv"
                and str(device.get("dispatch_mode", "aggregate")).lower()
                == "per_phase"
            ):
                phases = {
                    _normalize_phase(phase)
                    for phase in device.get("phases", ("a", "b", "c"))
                }
                profiles = {
                    _normalize_phase(phase)
                    for phase in device.get("phase_profiles", {})
                }
                if profiles != phases:
                    raise ValueError(
                        "per_phase PV phase_profiles must define exactly its phases"
                    )
    evse_ids = set()
    for device in devices.get("evse", []):
        device_id = str(device.get("id", ""))
        if not device_id or device_id in evse_ids:
            raise ValueError("EVSE IDs must be nonempty and unique")
        evse_ids.add(device_id)
        if str(device.get("connection", "wye")).lower() != "wye":
            raise ValueError("EVSE connection must be 'wye'")
        if str(device.get("dispatch_mode", "aggregate")).lower() != "aggregate":
            raise ValueError("EVSE dispatch_mode must be 'aggregate'")
        control_mode = str(device.get("control_mode", ""))
        if control_mode not in {"controlled", "asap"}:
            raise ValueError("EVSE control_mode must be 'controlled' or 'asap'")
        power = device.get("p_max_kw")
        if (
            isinstance(power, bool) or power is None
            or not np.isfinite(float(power)) or float(power) <= 0.0
        ):
            raise ValueError("EVSE p_max_kw must be finite and positive")
        v2g = device.get("v2g", False)
        if not isinstance(v2g, bool):
            raise ValueError("EVSE v2g must be boolean")
        if v2g and control_mode != "controlled":
            raise ValueError("V2G requires a controlled EVSE")
        discharge_power = device.get("p_discharge_max_kw", power)
        if (
            isinstance(discharge_power, bool) or discharge_power is None
            or not np.isfinite(float(discharge_power))
            or float(discharge_power) <= 0.0
        ):
            raise ValueError("EVSE p_discharge_max_kw must be finite and positive")
        soc_min = device.get("soc_min_frac", 0.0)
        if (
            isinstance(soc_min, bool) or not np.isfinite(float(soc_min))
            or not 0.0 <= float(soc_min) <= 1.0
        ):
            raise ValueError("EVSE soc_min_frac must be between zero and one")
        power_factor = device.get("power_factor", 1.0)
        if (
            isinstance(power_factor, bool) or not np.isfinite(float(power_factor))
            or not 0.0 < float(power_factor) <= 1.0
        ):
            raise ValueError("EVSE power_factor must be in (0, 1]")
        apparent_power = device.get("s_max_kva", float(power) / float(power_factor))
        if (
            isinstance(apparent_power, bool) or apparent_power is None
            or not np.isfinite(float(apparent_power))
            or float(apparent_power) < max(float(power), float(discharge_power))
        ):
            raise ValueError("EVSE s_max_kva must cover charge and discharge power")
        for field in ("standby_loss_kw", "loss_linear_kw", "loss_quadratic_kw"):
            value = device.get(field, 0.0)
            if (
                isinstance(value, bool) or not np.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"EVSE {field} must be finite and nonnegative")
