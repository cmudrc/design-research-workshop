"""Check the rule-selected actions against the actual truss solver and grammar."""

import json
from unittest import TestCase
from unittest.mock import patch

from design_research_workshop import WorkshopPyBot, workshop_client
from design_research_workshop.truss import (
    ADD,
    COMPARE,
    DEFLECTION,
    FEASIBILITY,
    INSPECT,
    MASS,
    SAFETY,
    TrussBrief,
    TrussDesign,
    truss_agent,
    truss_reply,
)
from design_research_workshop.truss_questions import (
    answer_truss_question,
    truss_question,
)


class TrussRuleTests(TestCase):
    def test_goals_select_distinct_solver_evaluated_layouts(self):
        snapshot = TrussDesign(center_joint=True).compare({})
        layouts = snapshot["feasible_layouts"]
        self.assertEqual((snapshot["evaluated"], len(layouts)), (7, 6))
        light = truss_reply("Which truss weighs as little as possible?")
        safe = truss_reply("Give me the largest overall safety factor.")
        stiff = truss_reply("Find the lowest peak displacement.")
        self.assertEqual(light["mass_kg"], min(c["mass_kg"] for c in layouts))
        self.assertEqual(
            safe["factor_of_safety"], max(c["factor_of_safety"] for c in layouts)
        )
        self.assertEqual(
            stiff["max_deflection_mm"], min(c["max_deflection_mm"] for c in layouts)
        )
        self.assertLess(light["mass_kg"], safe["mass_kg"])
        self.assertLess(light["factor_of_safety"], safe["factor_of_safety"])

    def test_followups_change_one_bound_and_preserve_the_other(self):
        initial = truss_reply(
            "Find the stiffest truss with a safety factor of at least 2."
        )
        bounded = truss_reply("Now cap it at 60 kg.", previous=initial)
        self.assertEqual(bounded["objective"], DEFLECTION)
        self.assertEqual(bounded["min_fos"], 2.0)
        self.assertLessEqual(bounded["mass_kg"], 60)
        self.assertNotEqual(initial["members"], bounded["members"])
        infeasible = truss_reply(
            "Require a safety factor of at least 2.2.", previous=bounded
        )
        self.assertEqual(infeasible["status"], "no feasible completion")
        self.assertEqual(infeasible["max_mass_kg"], 60)
        unrestricted = truss_reply("Drop the mass limit.", previous=infeasible)
        self.assertIsNone(unrestricted["max_mass_kg"])
        self.assertEqual(unrestricted["min_fos"], 2.2)
        self.assertGreater(unrestricted["mass_kg"], 60)

    def test_unsupported_objectives_units_and_directions_prompt_for_clarification(self):
        prior = truss_reply("The lightest truss with at most 60 kg.")
        for request in (
            "maximize weight",
            "Design the lightest truss to resist a lateral load.",
            "Minimize truss mass while also maximizing fatigue life.",
            "The safest truss using aluminum members.",
            "Maximize the safety factor with an additional support.",
            "Choose the lightest truss with thicker sections.",
            "Design a lightweight symmetric truss.",
            "Design the lightest truss without a bottom chord.",
            "Minimize mass while also maximizing the number of paint colors.",
            "lightest truss with a -60 kg budget",
            "minimize safety factor",
            "minimize cost",
            "I'd like the greatest deflection",
            "at least as stiff",
            "minimum mass while maximizing safety factor",
            "lightest truss under 60 lb",
            "the safest span under -15 kg",
            "now cap it at 60",
            "maximize mass under 65 kg",
        ):
            with self.subTest(request=request):
                answer = truss_reply(request, previous=prior)
                self.assertEqual(answer["status"], "clarification needed")
                self.assertEqual(answer["objective"], MASS)
                self.assertEqual(answer["max_mass_kg"], 60)
                self.assertNotIn("members", answer)
        self.assertEqual(truss_reply("under 60 kg")["status"], "clarification needed")

    def test_limits_exclude_equality_only_when_requested(self):
        old = TrussBrief(SAFETY)
        layout = [
            {
                "members": [],
                "mass_kg": 60.0,
                "factor_of_safety": 2.0,
                "max_deflection_mm": 1.0,
            }
        ]
        for request in ("under 60 kg", "a factor of safety above 2.0"):
            self.assertIsNone(
                TrussBrief.from_text(request, previous=old).select(layout, set())
            )
        for request in ("at most 60 kg", "a factor of safety of at least 2.0"):
            self.assertEqual(
                TrussBrief.from_text(request, previous=old).select(layout, set()),
                layout[0],
            )

    def test_rejected_member_and_revised_plan_use_actual_tool_feedback(self):
        design = TrussDesign(center_joint=True)
        task = {"brief": "Design the safest truss.", "try_first": [0, 99]}
        with workshop_client() as client, truss_agent(client, design) as agent:
            result = agent.run(json.dumps(task))
        self.assertTrue(result.success, result.error)
        inspected, compared, rejected, recovered, *_ = result.tool_results
        self.assertEqual((inspected.tool_name, compared.tool_name), (INSPECT, COMPARE))
        self.assertEqual(rejected.tool_name, ADD)
        self.assertIn("Rejected", rejected.result["status"])
        self.assertEqual(rejected.result["members"], inspected.result["members"])
        self.assertEqual(recovered.result["members"], [[0, 1]])
        checked = design.grammar.evaluate(design.state)
        self.assertTrue(checked.is_feasible)
        self.assertEqual(
            sorted(design.inspect({})["members"]), result.final_output["members"]
        )
        self.assertAlmostEqual(checked.fos, result.final_output["factor_of_safety"])

    def test_conflicting_bounds_stop_before_editing_and_report_best_attainable_values(
        self,
    ):
        design = TrussDesign(center_joint=True)
        task = {
            "brief": "Find the stiffest truss under 60 kg with a minimum safety factor of 2.2.",
            "try_first": [0, 1],
        }
        with workshop_client() as client, truss_agent(client, design) as agent:
            result = agent.run(json.dumps(task))
        self.assertTrue(result.success, result.error)
        self.assertEqual([t.tool_name for t in result.tool_results], [INSPECT, COMPARE])
        self.assertEqual(design.state.members, ())
        report = result.final_output
        self.assertEqual(report["status"], "no feasible completion")
        layouts = result.tool_results[1].result["feasible_layouts"]
        affordable = [c["factor_of_safety"] for c in layouts if c["mass_kg"] < 60]
        strong_enough = [c["mass_kg"] for c in layouts if c["factor_of_safety"] >= 2.2]
        self.assertEqual(report["best_fos_within_mass_limit"], max(affordable))
        self.assertEqual(report["least_mass_kg_meeting_fos_floor"], min(strong_enough))
        self.assertLess(max(affordable), 2.2)
        self.assertGreater(min(strong_enough), 60)
        impossible = truss_reply(
            "Find the lightest truss under 20 kg with a safety factor of at least 3."
        )
        self.assertIsNone(impossible["best_fos_within_mass_limit"])
        self.assertIsNone(impossible["least_mass_kg_meeting_fos_floor"])
        too_light = truss_reply("Find the safest truss under 20 kg.")
        self.assertIsNone(too_light["best_fos_within_mass_limit"])
        self.assertEqual(
            too_light["least_mass_kg_meeting_fos_floor"],
            min(c["mass_kg"] for c in layouts),
        )

    def test_feasibility_request_checks_both_bounds_without_a_ranking_goal(self):
        design = TrussDesign(center_joint=True)
        request = (
            "Keep the truss below 60 kilos and make sure the factor of safety "
            "never dips below 2.2."
        )
        with workshop_client() as client, truss_agent(client, design) as agent:
            result = agent.run(request)
        self.assertTrue(result.success, result.error)
        report = result.final_output
        self.assertEqual(report["objective"], FEASIBILITY)
        self.assertEqual(report["status"], "no feasible completion")
        self.assertTrue(report["strict_mass_cap"])
        self.assertFalse(report["strict_fos_floor"])
        self.assertEqual(report["min_fos"], 2.2)
        self.assertEqual([t.tool_name for t in result.tool_results], [INSPECT, COMPARE])
        self.assertFalse(design.state.members)
        relaxed = truss_reply("Use a 75 kilogram cap.", previous=report)
        self.assertLessEqual(relaxed["mass_kg"], 75)
        self.assertGreaterEqual(relaxed["factor_of_safety"], 2.2)
        self.assertEqual(relaxed["objective"], FEASIBILITY)

    def test_comparisons_distinguish_inclusive_strict_and_alternative_bounds(self):
        old = TrussBrief(DEFLECTION)
        for text, strict_mass, strict_fos in (
            ("mass < 60kg and FoS >= 2", True, False),
            ("60 kilos or less, with a safety factor above 2", False, True),
            ("mass ≤ 60 kg and FoS greater than or equal to 2", False, False),
            ("at least 2 safety factor and a 60 kg cap", False, False),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    TrussBrief.from_text(text, previous=old),
                    TrussBrief(DEFLECTION, 60, 2, strict_mass, strict_fos),
                )
        for text in (
            "Find the safest truss under 60 kg or with a factor of safety above 2.",
            "Minimize mass with a factor of safety of at least 2 psi.",
            "Find the lightest truss that must not weigh less than 60 kg.",
            "Do not keep the truss under 60 kg.",
            "Find the lightest truss that can't weigh less than 60 kg.",
            "Maximize safety factor with no less than 60 kg.",
            "Avoid a truss weighing under 60 kg and maximize its safety factor.",
            "Keep the truss from weighing less than 60 kg and use at least 2.2 safety factor.",
        ):
            with self.subTest(text=text):
                self.assertEqual(truss_reply(text)["status"], "clarification needed")

    def test_structured_agent_task_does_not_drop_an_unrepresented_constraint(self):
        tasks = [
            {"brief": "Find the lightest truss.", "max_mass_kg": 20},
            {"objective": MASS, "load_n": 2000},
            {"objective": MASS, "max_mass_kg": 60, "strict_mass_cap": "false"},
            {"target_members": [[0, 1]], "max_mass_kg": 20},
        ]
        with workshop_client() as client:
            for task in tasks:
                design = TrussDesign(center_joint=True)
                with self.subTest(task=task), truss_agent(client, design) as agent:
                    result = agent.run(json.dumps(task))
                    self.assertTrue(result.success, result.error)
                    self.assertEqual(
                        result.final_output["status"], "clarification needed"
                    )
                    self.assertEqual(
                        [t.tool_name for t in result.tool_results], [INSPECT]
                    )
                    self.assertFalse(design.state.members)

    def test_existing_edits_change_the_best_available_completion(self):
        design = TrussDesign(center_joint=True)
        lighter = truss_reply("Choose the lightest truss.")
        for start, end in [[0, 2], [1, 2]]:
            design.add({"start": start, "end": end})
        with workshop_client() as client, truss_agent(client, design) as agent:
            result = agent.run("Minimize the truss mass.")
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.final_output["mass_kg"], lighter["mass_kg"])
        self.assertGreaterEqual(result.final_output["factor_of_safety"], 1)
        self.assertIn([0, 2], result.final_output["members"])
        self.assertIn([1, 2], result.final_output["members"])

    def test_relaxation_advice_can_be_entered_back_into_the_solver(self):
        report = truss_reply(
            "Find the lightest truss under 60 kg with a safety factor of at least 2.2."
        )
        for prompt in (
            "How much heavier would it have to be?",
            "Which constraint should I relax?",
        ):
            self.assertTrue(truss_question(prompt))
            answer = answer_truss_question(prompt, report)
            self.assertIn("10.89 kg", answer["explanation"])
            self.assertAlmostEqual(
                answer["evidence"]["mass_increase_kg"],
                report["least_mass_kg_meeting_fos_floor"] - 60,
            )
        limits = answer_truss_question("Which limit should I change?", report)[
            "evidence"
        ]
        self.assertEqual(limits["suggested_max_mass_kg"], 70.89)
        # Rounding 2.011689... to the nearest thousandth would still fail.
        self.assertEqual(limits["suggested_min_fos"], 2.011)
        for edit in (
            f"Raise the mass cap to {limits['suggested_max_mass_kg']} kg.",
            f"Lower the safety floor to {limits['suggested_min_fos']}.",
        ):
            with self.subTest(edit=edit):
                revised = truss_reply(edit, previous=report)
                self.assertIn("members", revised)
                self.assertLess(revised["mass_kg"], revised["max_mass_kg"])
                self.assertGreaterEqual(revised["factor_of_safety"], revised["min_fos"])

    def test_strict_equality_and_impossible_requirements(self):
        record = {
            "status": "no feasible completion",
            "max_mass_kg": 60.0,
            "strict_mass_cap": True,
            "min_fos": 2.2,
            "strict_fos_floor": True,
            "least_mass_kg_meeting_fos_floor": 60.0,
            "best_fos_within_mass_limit": 2.2,
        }
        question = "Which constraint is binding?"
        self.assertTrue(truss_question(question))
        evidence = answer_truss_question(question, record)["evidence"]
        self.assertEqual(evidence["suggested_max_mass_kg"], 60.01)
        self.assertEqual(evidence["suggested_min_fos"], 2.199)
        impossible = truss_reply(
            "Find the lightest truss under 20 kg with a safety factor above 3."
        )
        advice = answer_truss_question(question, impossible)
        self.assertNotIn("suggested_max_mass_kg", advice["evidence"])
        self.assertNotIn("suggested_min_fos", advice["evidence"])
        self.assertIn("no layout", advice["explanation"])
        self.assertIn(
            "question",
            answer_truss_question(question, {"status": "clarification needed"}),
        )

    def test_conditional_edit_preserves_other_bounds_and_reports_slack(self):
        prior = truss_reply(
            "Choose the stiffest truss under 60 kg with a safety factor above 2.2."
        )
        for prompt in (
            "What if I raise it to 75 kg?",
            "What if the limit were 75 kilograms?",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(truss_question(prompt))
                revised = truss_reply(prompt, previous=prior)
                self.assertEqual(revised["max_mass_kg"], 75)
                for key in (
                    "min_fos",
                    "strict_mass_cap",
                    "strict_fos_floor",
                    "objective",
                ):
                    self.assertEqual(revised[key], prior[key])
                answer = answer_truss_question("Which constraint is binding?", revised)
                self.assertAlmostEqual(
                    answer["evidence"]["mass_slack_kg"], 75 - revised["mass_kg"]
                )
                self.assertAlmostEqual(
                    answer["evidence"]["safety_slack"],
                    revised["factor_of_safety"] - 2.2,
                )
        for prompt in (
            "Raise it to 55 kg.",
            "Lower the mass cap to 80 kg.",
            "Raise it to 80.",
            "Raise the safety floor to 75 kg.",
            "Drop the mass limit and require under 75 kg.",
        ):
            with self.subTest(prompt=prompt):
                response = truss_reply(prompt, previous=prior)
                self.assertEqual(response["status"], "clarification needed")
                self.assertEqual(response["max_mass_kg"], 60)
                self.assertEqual(response["min_fos"], 2.2)

    def test_weight_limit_revised_after_a_fixed_floor_question(self):
        chat = WorkshopPyBot().session()
        initial = chat.reply(
            "Does a truss with a 60 kg weight limit and a safety factor of 2.2 or higher work?"
        ).content
        self.assertEqual(initial["status"], "no feasible completion")
        self.assertEqual(initial["min_fos"], 2.2)
        for question in (
            "If that safety factor is a must, what's the lightest I can get it?",
            "How light can it be while keeping the safety floor fixed?",
        ):
            answer = chat.reply(question).content
            self.assertIn("70.89 kg", answer["explanation"])
            self.assertEqual(
                answer["evidence"]["lightest_meeting_safety_floor"]["mass_kg"],
                initial["least_mass_kg_meeting_fos_floor"],
            )
        revised = chat.reply(
            "The team raised our weight limit to 75 kg. Is this feasible?"
        ).content
        self.assertEqual(revised["min_fos"], 2.2)
        self.assertEqual(revised["max_mass_kg"], 75)
        self.assertGreaterEqual(revised["factor_of_safety"], 2.2)
        self.assertLessEqual(revised["mass_kg"], 75)

    def test_metric_and_tradeoff_questions_read_the_same_solver_pass(self):
        chat = WorkshopPyBot().session()
        light = chat.reply("Which truss design weighs the least?").content
        with patch.object(
            TrussDesign, "compare", side_effect=AssertionError("extra solve")
        ):
            for prompt in (
                "What's its safety factor?",
                "How far does that same one bend under the load?",
                "How much does it deflect?",
                "What is the peak displacement of the chosen truss?",
            ):
                answer = chat.reply(prompt).content
                self.assertIn("mm", answer["explanation"])
                for metric in ("factor_of_safety", "max_deflection_mm", "mass_kg"):
                    self.assertEqual(answer["evidence"][metric], light[metric])
        limited = chat.reply(
            "Find the lightest truss with a safety factor of at least 2.2."
        ).content
        with patch.object(
            TrussDesign, "compare", side_effect=AssertionError("extra solve")
        ):
            answer = chat.reply(
                "What would I be giving up if I picked the lightest truss overall instead?"
            ).content
            self.assertFalse(answer["evidence"]["meets_safety_floor"])
            self.assertAlmostEqual(
                answer["evidence"]["mass_saving_kg"],
                limited["mass_kg"] - light["mass_kg"],
            )
            self.assertAlmostEqual(
                answer["evidence"]["safety_factor_change"],
                light["factor_of_safety"] - limited["factor_of_safety"],
            )
            self.assertEqual(
                chat.reply("What's its safety factor?").content["evidence"][
                    "factor_of_safety"
                ],
                limited["factor_of_safety"],
            )
        for edit in (
            "Can we keep the safety floor and use a 75 kg mass limit?",
            "Find the lightest truss overall.",
            "How much would it deflect under double the load?",
        ):
            self.assertFalse(truss_question(edit))
