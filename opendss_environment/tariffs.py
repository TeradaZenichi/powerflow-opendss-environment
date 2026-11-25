"""Optional meter tariffs, in case currency per kWh."""
import math

import pandas as pd


BUY, SELL = "buy_price_per_kwh", "sell_price_per_kwh"


def publication_steps(frame, timeline, default):
    if "published_at" not in frame:
        return default
    published = pd.to_datetime(frame["published_at"], utc=True, format="mixed")
    if published.isna().any() or (published > pd.to_datetime(frame["timestamp"], utc=True, format="mixed")).any():
        raise ValueError("published_at must be present and no later than the tariff interval")
    return timeline.searchsorted(published)


def load_local_prices(path, timeline):
    frame = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    steps = timeline.get_indexer(pd.to_datetime(frame["timestamp"], utc=True, format="mixed"))
    if (steps < 0).any():
        raise ValueError("local_prices timestamps must be intervals in the demand series")
    known = publication_steps(frame, timeline, [0] * len(frame))
    profiles = {}
    for row, step, published in zip(frame.itertuples(index=False), steps, known):
        profile = profiles.setdefault((row.kind, row.id), {})
        if step in profile:
            raise ValueError(f"Duplicate tariff for {row.kind}/{row.id} at {row.timestamp}")
        buy, sell = row.buy_price_per_kwh, row.sell_price_per_kwh
        profile[step] = published, price_pair(None if buy == "" else buy, None if sell == "" else sell)
    return profiles


def price_pair(buy, sell):
    pair = {key: float(value) for key, value in ((BUY, buy), (SELL, sell)) if value is not None}
    if not pair or not all(map(math.isfinite, pair.values())):
        raise ValueError("Supply at least one finite buy or sell price")
    return pair


def meter_prices(env, meter, ahead=0):
    now = env.episode_start + env.idx
    step = now + ahead
    if step >= env.data["steps"]:
        return {}
    if meter[0] == "feeder":
        published = env.data.get("feeder_publication_steps")
        if ahead and (published is None or published[step] > now):
            return {}
        return {BUY: float(env.data["prices"][step]), SELL: float(env.data["sell_prices"][step])}
    profile = env.data.get("local_prices", {}).get(meter, {})
    published, pair = profile.get(step, (0, {}))
    prices = pair.copy() if published <= now else {}
    if ahead == 0:
        prices.update(env.local_price_overrides.get(meter, {}))
    return prices


def price_observation(env, bus, devices, options):
    current, future = options.get("current", ()), options.get("future", ())
    requested = set(current) | set(future)
    if requested - {"feeder", "node", "device"}:
        raise ValueError("Price observations select feeder, node or device")
    offsets = ()
    if future:
        minutes = options.get("resolution_minutes", 60)
        horizon = options.get("horizon_hours", 24) * 60
        stride = minutes / (60 * env.dt)
        if minutes <= 0 or horizon <= 0 or horizon % minutes or not stride.is_integer():
            raise ValueError("Price horizon and resolution must align with simulation intervals")
        count = int(horizon / minutes)
        offsets = range(int(stride), (count + 1) * int(stride), int(stride))

    def readings(group, meter):
        def at(offset):
            return {BUY: None, SELL: None} | meter_prices(env, meter, offset)

        entry = {}
        if group in current:
            entry["current"] = at(0)
        if group in future:
            entry["future"] = [at(offset) for offset in offsets]
        return entry

    result = {group: readings(group, (group, bus)) for group in ("feeder", "node") if group in requested}
    if "device" in requested:
        result["device"] = {kind: {id_: readings("device", (kind, id_)) for id_ in ids}
                            for kind, ids in devices.items()}
    return result
