"""Planner tests: bounded expansion, explicit refusals, no execution path."""

from __future__ import annotations

import unittest

from tests.video_variants import plan

ESTIMATES = {
    "card_count": 8,
    "per_request_s": {"480p": {"5": 20.0, "10": 35.0}, "768p": {"5": 60.0, "10": 110.0}},
    "concurrency_efficiency": {"1": 1.0, "2": 1.7, "4": 2.8},
}
BUDGET = {"max_runs": 500, "max_card_hours": 100.0, "max_wall_hours": 50.0}


def build(**overrides):
    kwargs = dict(
        variants=["minimax-h3-original", "minimax-h3-turbo-fl2va-8-v12"],
        cards=["910A"],
        budget=dict(BUDGET),
        estimates=dict(ESTIMATES),
        samples_per_cell=5,
    )
    kwargs.update(overrides)
    return plan.build_plan(**kwargs)


class PlannerTests(unittest.TestCase):
    def test_plan_is_an_offline_bounded_expansion(self) -> None:
        built = build()
        self.assertFalse(built["executes"])
        self.assertTrue(built["operator_required"])
        self.assertFalse(built["safety"]["network_access"])
        self.assertTrue(built["safety"]["host_lease_required"])
        self.assertEqual(built["budget"]["estimated_runs"], len(built["runs"]))

    def test_cold_runs_are_capped_at_one_per_cell_and_concurrency_one(self) -> None:
        built = build()
        cold = [run for run in built["runs"] if run["warm_state"] == "cold"]
        warm = [run for run in built["runs"] if run["warm_state"] != "cold"]
        # 2 variants x 1 card x 2 resolutions x 2 durations, C=1 only, one sample.
        self.assertEqual(len(cold), 2 * 1 * 2 * 2)
        self.assertTrue(all(run["concurrency"] == 1 for run in cold))
        # Two explicit warm regimes x 2 x 1 x 2 x 2 x 3 concurrency x 5 samples.
        self.assertEqual(len(warm), 2 * 2 * 1 * 2 * 2 * 3 * 5)
        self.assertEqual(
            {run["warm_state"] for run in warm}, {"warm_uncached", "warm_ref_hit"}
        )

    def test_plan_rejects_oversized_matrix(self) -> None:
        with self.assertRaisesRegex(plan.PlanBudgetError, "budget.max_runs"):
            build(budget={"max_runs": 10, "max_card_hours": 100.0, "max_wall_hours": 50.0})

    def test_plan_rejects_excessive_card_hours(self) -> None:
        with self.assertRaisesRegex(plan.PlanBudgetError, "card-hours"):
            build(budget={"max_runs": 500, "max_card_hours": 0.01, "max_wall_hours": 50.0})

    def test_legacy_cached_state_is_rejected(self) -> None:
        with self.assertRaisesRegex(plan.PlanError, "ambiguous"):
            build(warm_states=["warm_ref_hit", "cached"])

    def test_receipt_requirements_name_provenance_and_attempts(self) -> None:
        requirements = " ".join(build()["receipt_requirements"])
        self.assertIn("provenance.source=live", requirements)
        self.assertIn("no_cpu_offload.verified=true", requirements)
        self.assertIn("attempt.index", requirements)

    def test_p95_sample_floor_defaults_to_40(self) -> None:
        built = build()
        self.assertEqual(built["sampling"]["min_samples_for_p95"], 40)

    def test_plan_requires_positive_budget(self) -> None:
        with self.assertRaises(plan.PlanBudgetError):
            build(budget={"max_runs": 0, "max_card_hours": 10.0, "max_wall_hours": 10.0})

    def test_unsupported_cells_are_rejected(self) -> None:
        with self.assertRaisesRegex(plan.PlanError, "unsupported resolution"):
            build(resolutions=["1080p"])
        with self.assertRaisesRegex(plan.PlanError, "unsupported requested_seconds"):
            build(seconds=[7.5])
        with self.assertRaisesRegex(plan.PlanError, "unsupported concurrency"):
            build(concurrency=[3])

    def test_missing_estimate_is_refused_rather_than_guessed(self) -> None:
        estimates = {"card_count": 8, "per_request_s": {"768p": {"5": 60.0}}, "concurrency_efficiency": {"1": 1.0}}
        with self.assertRaisesRegex(plan.PlanError, "missing per_request_s estimate"):
            build(estimates=estimates, resolutions=["480p"])

    def test_concurrency_latency_uses_declared_efficiency(self) -> None:
        base = plan.estimate_duration_s(
            resolution="768p", requested_seconds=5.0, concurrency=1, estimates=ESTIMATES
        )
        four = plan.estimate_duration_s(
            resolution="768p", requested_seconds=5.0, concurrency=4, estimates=ESTIMATES
        )
        self.assertAlmostEqual(base, 60.0)
        self.assertAlmostEqual(four, 60.0 * 4 / 2.8)

    def test_acceptance_template_has_null_bounds_to_fill_before_running(self) -> None:
        built = build()
        template = built["acceptance_template"]
        self.assertIsNone(template["throughput"]["min_qualified_per_card_hour"])
        self.assertIsNone(template["speedup"]["min_speedup"])
        self.assertIsNone(template["quality"]["tolerance"])

    def test_markdown_is_reviewable(self) -> None:
        text = plan.to_markdown(build(), max_rows=3)
        self.assertIn("Run plan", text)
        self.assertIn("executes: **False**", text)
        self.assertIn("more", text)


if __name__ == "__main__":
    unittest.main()