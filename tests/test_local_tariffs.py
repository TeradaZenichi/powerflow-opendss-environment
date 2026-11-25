import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from opendss_environment import Action, EnvironmentConfig, MicrogridEnv, Reward, TotalAction


CASE = Path(__file__).resolve().parents[1] / "examples/case5"
BUY, SELL = "buy_price_per_kwh", "sell_price_per_kwh"
OPTIONS = {"current": ["feeder", "node", "device"], "future": ["feeder", "node", "device"]}
SCOPE = {"bess": ["b1"]}
ACTION = Action(bess={"b1": TotalAction(0.01)}, pv={"pv1": TotalAction(0)})


class LocalTariffsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.case = Path(temp.name) / "case"
        shutil.copytree(CASE, self.case)
        config = self.case / "config.json"
        values = json.loads(config.read_text())
        values["files"]["local_prices"] = "local.csv"
        config.write_text(json.dumps(values))
        self.csv = self.case / "local.csv"
        self.csv.write_text(
            "timestamp,kind,id,buy_price_per_kwh,sell_price_per_kwh,published_at\n"
            "2026-01-01 01:00,node,bus_004,0.4,0.2,2026-01-01 00:00\n"
            "2026-01-01 01:00,bess,b1,0.5,0.1,2026-01-01 01:00\n"
            "2026-01-01 02:00,bess,b1,0.6,,2026-01-01 01:00\n")

    def env(self, scope=None):
        reward = Reward(controllers={"local": scope} if scope else None)
        env = MicrogridEnv(EnvironmentConfig(self.case, 2, reward_function=reward))
        self.addCleanup(env.close)
        return env

    def test_announcements_visibility_and_reset(self):
        env = self.env()
        first, _ = env.reset()
        def prices():
            return env.observe_controller("bus_004", SCOPE, price_observation=OPTIONS)["prices"]
        before = prices()
        self.assertEqual(len(before["feeder"]["future"]), 24)
        self.assertIsNone(before["feeder"]["future"][0][BUY])
        self.assertEqual(before["node"]["future"][0][BUY], 0.4)
        self.assertIsNone(before["device"]["bess"]["b1"]["future"][0][BUY])
        env.step(None)
        env.set_local_prices("bess", "b1", buy_price=0)
        env.set_local_prices("node", "bus_004", sell_price=-0.1)
        rates = prices()
        self.assertEqual(rates["device"]["bess"]["b1"]["current"], {BUY: 0, SELL: 0.1})
        self.assertEqual(rates["node"]["current"], {BUY: 0.4, SELL: -0.1})
        self.assertEqual(rates["device"]["bess"]["b1"]["future"][0], {BUY: 0.6, SELL: None})
        with self.assertRaisesRegex(ValueError, "current pre-action"):
            env.observe_controller("bus_004", SCOPE, observation=first, price_observation=OPTIONS)
        env.reset(options={"start_step": 1})
        self.assertEqual(prices()["device"]["bess"]["b1"]["current"][BUY], 0.5)

    def test_local_settlements_and_teacher_contract(self):
        scope = {"buses": ["bus_004"], "devices": SCOPE, "weights": {"node_cost": 1, "device_cost": 1},
                 "parameters": {"node_cost": {"price_source": "node"}, "device_cost": {"price_source": "device"}}}
        env = self.env(scope)
        def run(with_prices):
            obs, _ = env.reset(options={"start_step": 1})
            if with_prices:
                env.set_local_prices("bess", "b1", buy_price=0.9)
                env.set_local_prices("node", "bus_004", buy_price=0.7)
            else:
                env.reward_objectives = {"local": {"parameters": {term: {"price_source": "feeder"}
                                                                  for term in scope["weights"]}}}
            next_obs, reward, _, _, info = env.step(ACTION)
            self.assertEqual(obs, info["observation_before"])
            self.assertNotIn("prices", next_obs)
            self.assertNotIn("prices", env.observe_controller("bus_004", SCOPE))
            return next_obs, reward, info
        next_obs, reward, reference = run(False)
        other_obs, other_reward, local = run(True)
        self.assertEqual((next_obs, reward), (other_obs, other_reward))
        for key in ("grid_import_pu", "grid_export_pu", "cost", "executed_action", "bus_voltages_pu"):
            self.assertEqual(local[key], reference[key])
        self.assertEqual(local["rewards"]["teacher"], reference["rewards"]["teacher"])
        costs = local["costs"]["controllers"]["local"]
        self.assertAlmostEqual(costs["device"], 9)
        self.assertAlmostEqual(costs["node"], reference["costs"]["controllers"]["local"]["node"] * 0.7 / 0.28)
        env.set_local_prices("node", "bus_004", buy_price=0.7)
        _, _, _, _, compact = env.step(ACTION, full_info=False)
        self.assertAlmostEqual(compact["rewards"]["costs"]["controllers"]["local"]["device"], 6)

    def test_local_contract_requires_the_active_side_only(self):
        env = self.env({"devices": SCOPE, "weights": {"device_cost": 1},
                        "parameters": {"device_cost": {"price_source": "device"}}})
        env.reset()
        with self.assertRaisesRegex(ValueError, "Missing buy_price_per_kwh.*b1"):
            env.step(ACTION)
        self.assertEqual(env.idx, 0)
        env.reset()
        env.set_local_prices("bess", "b1", buy_price=-0.2)
        _, _, _, _, info = env.step(ACTION)
        self.assertAlmostEqual(info["costs"]["controllers"]["local"]["device"], -2)

    def test_feeder_publication_time(self):
        path = self.case / "price.csv"
        header, *rows = path.read_text().splitlines()
        path.write_text("\n".join([header + ",published_at"] +
                                  [row + ",2026-01-01 00:00" for row in rows]))
        env = self.env()
        env.reset()
        view = env.observe_controller("bus_004", SCOPE, price_observation={"future": ["feeder"]})
        self.assertEqual(view["prices"]["feeder"]["future"][0][BUY], 0.28)
