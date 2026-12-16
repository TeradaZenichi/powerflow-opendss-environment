import math
import unittest

from opendss_environment.elements import BESS, BESSConfig


def battery(soc):
    return BESS(BESSConfig(
        id="b1", bus="bus", e_cap_kwh=10.0,
        p_charge_max_kw=15.0, p_discharge_max_kw=15.0,
        s_max_kva=30.0, reactive_control=True, q_loss_rated_kw=0.5,
        eta_charge=0.95, eta_discharge=0.9, soc_init_frac=soc,
        soc_min_frac=0.1, soc_max_frac=0.9, cyclic_soc=False,
        phases=("a", "b", "c"), dispatch_mode="per_phase",
    ))


def converter(soc):
    """The 5bus_v3 battery b1: phase transfers pay two conversions through the DC link."""
    return BESS(BESSConfig(
        id="b1", bus="bus", e_cap_kwh=100.0,
        p_charge_max_kw=40.0, p_discharge_max_kw=40.0,
        s_max_kva=50.0, reactive_control=True, q_loss_rated_kw=0.5,
        eta_charge=0.95, eta_discharge=0.95, soc_init_frac=soc,
        soc_min_frac=0.1, soc_max_frac=1.0, cyclic_soc=False,
        phases=("a", "b", "c"), dispatch_mode="per_phase", inverter_efficiency=0.975,
    ))


def balance(bess, soc, p, dt):
    """Stored energy change minus the change implied by the executed powers and losses (kWh)."""
    net = sum(p.values())
    energy = (bess.eta_charge * max(net, 0.0) - max(-net, 0.0) / bess.eta_discharge - bess.array_inverter_loss_kw[-1]) * dt
    return (bess.soc - soc) * bess.e_cap_kwh - energy


class TransferEnergyTest(unittest.TestCase):
    def test_transfer_losses_are_paid_by_the_net_charge(self):
        bess = converter(0.1)
        p, _ = bess.operate_phases({"a": 10.2, "b": -10.0, "c": 0.0}, dict.fromkeys("abc", 0.0), 0.25)
        self.assertAlmostEqual(p["a"], 4.0, places=9)
        self.assertAlmostEqual(p["b"], -3.8, places=9)
        self.assertAlmostEqual(bess.array_inverter_loss_kw[-1], 0.19, places=9)
        self.assertAlmostEqual(bess.soc, 0.1, places=12)
        self.assertLess(abs(balance(bess, 0.1, p, 0.25)), 1e-8)

    def test_energy_balance_and_limits_with_transfers(self):
        requests = (
            ({"a": 10.0, "b": -5.0, "c": -5.0}, dict.fromkeys("abc", 0.0)),  # pure transfer
            ({"a": 10.2, "b": -10.0, "c": 0.0}, dict.fromkeys("abc", 0.0)),  # small net charge pays the transfer
            ({"a": 12.0, "b": -11.0, "c": 0.5}, {"a": 6.0, "b": 0.0, "c": -6.0}),
            (dict.fromkeys("abc", 0.0), {"a": 12.0, "b": -8.0, "c": 4.0}),  # Q only
            ({"a": 10.2, "b": -10.0, "c": 3.0}, {"a": 5.0, "b": -5.0, "c": 2.0}),  # P and Q
            ({"a": 30.0, "b": -30.0, "c": 20.0}, {"a": 10.0, "b": 0.0, "c": -10.0}),  # phase saturation
            ({"a": -15.0, "b": -15.0, "c": 10.0}, dict.fromkeys("abc", 3.0)),
        )
        for soc in (0.1, 0.1005, 0.5, 0.9995, 1.0):
            for p_request, q_request in requests:
                with self.subTest(soc=soc, p=p_request, q=q_request):
                    bess = converter(soc)
                    p, q = bess.operate_phases(p_request, q_request, 0.25)
                    self.assertLess(abs(balance(bess, soc, p, 0.25)), 1e-8)
                    self.assertTrue(bess.soc_min_frac <= bess.soc <= bess.soc_max_frac)
                    self.assertLessEqual(sum(max(v, 0.0) for v in p.values()), bess.p_charge_max_kw + 1e-9)
                    self.assertLessEqual(sum(max(-v, 0.0) for v in p.values()), bess.p_discharge_max_kw + 1e-9)
                    for phase in p:
                        self.assertLessEqual(math.hypot(p[phase], q[phase]), bess.s_max_kva / 3 + 1e-9)


class BessEnergyTest(unittest.TestCase):
    def test_phase_dispatch_conserves_energy_at_both_soc_limits(self):
        requests = (
            {"a": 0.0, "b": 0.0, "c": 0.0},
            {"a": -15.0, "b": -15.0, "c": -15.0},
            {"a": 15.0, "b": 15.0, "c": 15.0},
            {"a": 10.0, "b": -10.0, "c": 0.0},
        )
        for soc in (0.1, 0.5, 0.9):
            for dt in (0.25, 1.0):
                for request in requests:
                    with self.subTest(soc=soc, dt=dt, request=request):
                        bess = battery(soc)
                        before = dict(request)
                        q_request = {"a": 3.0, "b": -2.0, "c": 1.0}
                        p, q = bess.operate_phases(request, q_request, dt)
                        charge = sum(max(value, 0.0) for value in p.values())
                        discharge = sum(max(-value, 0.0) for value in p.values())
                        loss = bess.array_inverter_loss_kw[-1]
                        net = charge - discharge  # the cells see the net power (DC link)
                        energy = (bess.eta_charge * max(net, 0.0) - max(-net, 0.0) / bess.eta_discharge - loss) * dt
                        self.assertAlmostEqual((bess.soc - soc) * bess.e_cap_kwh, energy, places=10)
                        self.assertGreaterEqual(bess.soc, bess.soc_min_frac)
                        self.assertLessEqual(bess.soc, bess.soc_max_frac)
                        self.assertLessEqual(charge, bess.p_charge_max_kw + 1e-10)
                        self.assertLessEqual(discharge, bess.p_discharge_max_kw + 1e-10)
                        for phase in p:
                            self.assertLessEqual(math.hypot(p[phase], q[phase]), bess.s_max_kva / 3 + 1e-10)
                        self.assertEqual(request, before)
                        self.assertEqual(len(bess.array_soc), 1)

    def test_empty_battery_cannot_supply_unfunded_reactive_losses(self):
        bess = battery(0.1)
        p, q = bess.operate_phases(dict.fromkeys("abc", 0.0), dict.fromkeys("abc", 10.0), 1.0)
        self.assertEqual(sum(p.values()), 0.0)
        self.assertEqual(sum(q.values()), 0.0)
        self.assertEqual(bess.array_inverter_loss_kw[-1], 0.0)
        self.assertEqual(bess.soc, 0.1)

    def test_balanced_phase_dispatch_matches_total_dispatch(self):
        for soc in (0.1, 0.5, 0.9):
            for dt in (0.25, 1.0):
                for active in (-9.0, 0.0, 9.0):
                    with self.subTest(soc=soc, dt=dt, active=active):
                        total = battery(soc)
                        phased = battery(soc)
                        p_total, q_total = total.operate(active, 6.0, dt)
                        p, q = phased.operate_phases(dict.fromkeys("abc", active / 3), dict.fromkeys("abc", 2.0), dt)
                        self.assertAlmostEqual(sum(p.values()), p_total)
                        self.assertAlmostEqual(sum(q.values()), q_total)
                        self.assertAlmostEqual(phased.soc, total.soc)


if __name__ == "__main__":
    unittest.main()
