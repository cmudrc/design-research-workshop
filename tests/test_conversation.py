"""Check learner questions against recorded outcomes and preserve subsequent task state."""

import json
import subprocess
import sys
from unittest import TestCase

from design_research.agents import LLMMessage, LLMRequest
from design_research_workshop import Rule, WorkshopPyBot, workshop_client


class ConversationTests(TestCase):
    def test_evidence_uses_recorded_run_and_sessions_are_independent(self):
        calls = []

        def run(turn):
            calls.append(turn.prompt)
            return {"measurement": len(calls)}

        rule = Rule("gage", "Take a gage reading.", ("gage",), run)
        bot = WorkshopPyBot([rule])
        first, other = bot.session(), bot.session()
        self.assertEqual(first.reply("Read the gage.").content["measurement"], 1)
        self.assertEqual(first.reply("Why?").content["evidence"]["measurement"], 1)
        self.assertEqual(
            first.reply("Show me the evidence.").content["evidence"]["measurement"], 1
        )
        self.assertIsNone(other.reply("Why?").rule)
        self.assertEqual(calls, ["Read the gage."])
        first.reset()
        self.assertIsNone(first.reply("Explain that.").rule)

    def test_sheller_why_does_not_erase_the_pending_revision(self):
        session = WorkshopPyBot().session()
        initial = session.reply(
            "Propose a peanut sheller with rubbing plates and a sieve."
        ).content
        report = session.reply("Review it for cleanout only.").content
        explanation = session.reply("Why was it rejected?").content
        self.assertEqual(
            explanation["evidence"]["revision_goals"], report["revision_goals"]
        )
        revised = session.reply("Revise it.").content
        diff = session.reply("What changed?").content["changes"]
        self.assertEqual(
            diff,
            {
                "cleaning_access": {
                    "before": initial["cleaning_access"],
                    "after": revised["cleaning_access"],
                }
            },
        )
        self.assertEqual(revised["crack"], initial["crack"])
        self.assertTrue(session.reply("Review the cleanout only.").content["approved"])

    def test_jar_why_round_trip_through_real_client(self):
        messages = [
            LLMMessage(
                role="user",
                content="Give me three one-handed jar opener ideas, function by function.",
            )
        ]
        with workshop_client() as client:
            result = client.generate(LLMRequest(messages=messages)).text
            messages += [
                LLMMessage(role="assistant", content=result),
                LLMMessage(role="user", content="Why did you choose that?"),
            ]
            explanation = json.loads(
                client.generate(LLMRequest(messages=messages)).text
            )
        self.assertEqual(explanation["evidence"]["mechanisms_in_first_concepts"], 9)
        self.assertEqual(
            explanation["evidence"]["selection_trace"], json.loads(result)["trace"]
        )

    def test_truss_comparison_subtracts_recorded_values_and_preserves_constraint(self):
        chat = WorkshopPyBot().session()
        first = chat.reply("Find the stiffest truss.").content
        second = chat.reply("Now cap it at 60 kg.").content
        reason = chat.reply("Why?").content
        self.assertEqual(reason["evidence"]["members"], second["members"])
        diff = chat.reply("What changed?").content["changes"]
        self.assertAlmostEqual(
            diff["mass_kg"]["delta"], second["mass_kg"] - first["mass_kg"]
        )
        self.assertLessEqual(
            chat.reply("Maximize the safety factor.").content["mass_kg"], 60
        )

    def test_constraint_explanation_and_strict_bound_comparison(self):
        chat = WorkshopPyBot().session()
        chat.reply("Design the lightest truss with at most 60 kg.")
        chat.reply("Use under 60 kg.")
        diff = chat.reply("What changed?").content["changes"]
        self.assertEqual(diff["strict_mass_cap"], {"before": False, "after": True})
        self.assertEqual(
            chat.reply("Minimize peak displacement instead.").content["objective"],
            "minimum deflection",
        )
        chat.reply("Require a safety factor of at least 2.2.")
        why = chat.reply("Why?").content
        self.assertIn("2.012", why["explanation"])
        self.assertIn("70.89 kg", why["explanation"])
        self.assertEqual(
            why["evidence"]["structurally_feasible_before_requested_bounds"], 6
        )

    def test_brief_clarification_accepts_two_functions_in_prose(self):
        chat = WorkshopPyBot().session()
        self.assertIn(
            "question", chat.reply("Brainstorm a downspout attachment.").content
        )
        result = chat.reply("I want to collect rainwater and filter debris.")
        self.assertEqual(result.rule, "morphology")
        self.assertEqual(
            set(result.content["chart"]), {"Collect water", "Filter debris"}
        )

    def test_answering_a_task_choice_keeps_the_original_count(self):
        chat = WorkshopPyBot().session()
        prompt = "Show me two ideas for a jar opener or a peanut sheller."
        self.assertFalse(chat.reply(prompt).matched)
        chosen = chat.reply("The jar opener, please.")
        self.assertEqual(chosen.rule, "jar-opener")
        self.assertEqual(len(chosen.content["concepts"]), 2)
        extra = chat.reply("Show me two more ideas.")
        self.assertFalse(
            any(
                idea in chosen.content["concepts"] for idea in extra.content["concepts"]
            )
        )

    def test_new_ideas_retain_history_across_an_explanation(self):
        chat = WorkshopPyBot().session()
        first = chat.reply(
            "Suggest four jar opener ideas, function by function."
        ).content["concepts"]
        chat.reply("Why?")
        second = chat.reply("Give me two more ideas.").content["concepts"]
        third = chat.reply("Show me three additional ideas.").content["concepts"]
        records = [tuple(row.items()) for row in first + second + third]
        self.assertEqual(len(set(records)), 9)

    def test_numbered_questions_use_the_latest_batch_and_preserve_followups(self):
        session = WorkshopPyBot().session()
        first = session.reply(
            "Give me three jar opener ideas, function by function."
        ).content
        comparison = session.reply("Compare ideas 1 and 3.").content["evidence"]
        a, _, b = first["concepts"]
        self.assertEqual(
            comparison["shared_mechanisms"], {k: a[k] for k in a if a[k] == b[k]}
        )
        self.assertEqual(
            comparison["different_mechanisms"],
            {k: {"idea 1": a[k], "idea 3": b[k]} for k in a if a[k] != b[k]},
        )
        self.assertIn("1 to 3", session.reply("Explain idea 4.").content["question"])
        self.assertIn("question", session.reply("Compare ideas 1 and 1.").content)
        second = session.reply("Give me two more ideas.").content
        self.assertTrue(
            all(idea not in first["concepts"] for idea in second["concepts"])
        )
        detail = session.reply("Why did you pick concept #2?").content["evidence"]
        self.assertEqual(detail["mechanisms"], second["concepts"][1])
        self.assertEqual(detail["selection_trace"], second["trace"][1])
        self.assertIn("changes", session.reply("Please, what changed?").content)

    def test_numbered_questions_do_not_cross_tasks(self):
        session = WorkshopPyBot().session()
        session.reply("Give me two ideas for a jar opener.")
        session.reply("Find the lightest truss.")
        self.assertIn("question", session.reply("Explain idea 2.").content)
        self.assertIn("members", session.reply("Why?").content["evidence"])

    def test_terminal_json_is_readable_by_programs(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "design_research_workshop.chat",
                "--json",
                "Give me two jar opener ideas.",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        message = json.loads(result.stdout)
        self.assertEqual(message["rule"], "jar-opener")
        self.assertEqual(len(message["content"]["concepts"]), 2)

    def test_ordinal_comparison_and_jar_holder_use_actual_rows(self):
        chat = WorkshopPyBot().session()
        batch = chat.reply(
            "We need three ideas for opening a jar with one hand."
        ).content
        first, second, third = batch["concepts"]
        holder = chat.reply(
            "In the second one, what keeps the glass from spinning when I twist the top?"
        ).content
        self.assertEqual(holder["evidence"]["Hold the jar"], second["Hold the jar"])
        self.assertIn("friction", holder["explanation"].lower())
        comparison = chat.reply(
            "How does the first one stack up against the third for that?"
        ).content
        self.assertEqual(
            comparison["evidence"]["shared_mechanisms"],
            {k: v for k, v in first.items() if third[k] == v},
        )
        trial = chat.reply(
            "How could we test those two in class if we can only use one hand?"
        ).content
        self.assertEqual(
            trial["evidence"]["observations_to_collect"],
            ["placement", "opening", "removal"],
        )
        self.assertIn("question", chat.reply("In idea 6 what holds the jar?").content)
        self.assertEqual(
            chat.reply("Why idea 2?").content["evidence"]["mechanisms"], second
        )

    def test_undo_skips_questions_and_rejected_edits_over_http(self):
        messages = []
        with workshop_client() as client:

            def ask(prompt):
                messages.append(LLMMessage(role="user", content=prompt))
                response = client.generate(LLMRequest(messages=messages)).text
                messages.append(LLMMessage(role="assistant", content=response))
                return json.loads(response)

            first = ask(
                "Find the lightest truss under 75 kg with a safety factor of at least 2.2."
            )
            second = ask("Raise the cap to 80 kg.")
            self.assertEqual(second["max_mass_kg"], 80)
            self.assertEqual(
                ask("Could the truss use fewer joints?")["status"],
                "clarification needed",
            )
            self.assertIn("question", ask("When does class end?"))
            self.assertEqual(
                ask("What was the mass?")["evidence"]["mass_kg"], second["mass_kg"]
            )
            self.assertEqual(ask("Undo that."), first)
            self.assertIn("question", ask("Undo."))
            updated = ask("Now cap it at 60 kg.")
            self.assertEqual(updated["min_fos"], 2.2)
            self.assertEqual(updated["status"], "no feasible completion")
            self.assertEqual(ask("Undo the last change."), first)

    def test_return_to_a_named_task_keeps_undo_local_and_resets_on_request(self):
        chat = WorkshopPyBot().session()
        batch = chat.reply("Give me three ideas for a jar opener.").content
        chat.reply("Propose a peanut sheller with rollers and a sieve.")
        review = chat.reply("Review it only for cleaning access.").content
        revised = chat.reply("Revise it.").content
        chat.reply("Find the lightest truss under 75 kg.")
        reviewed = chat.reply(
            "Now review the peanut sheller only for cleaning access."
        ).content
        self.assertTrue(reviewed["approved"])
        self.assertEqual(reviewed["concept"], revised)
        self.assertEqual(chat.reply("Undo.").content, revised)
        self.assertEqual(chat.reply("Undo.").content, review)
        self.assertEqual(chat.reply("Revise it.").content, revised)
        extra = chat.reply("Give me two more jar opener ideas.").content
        self.assertEqual(len(extra["concepts"]), 2)
        self.assertFalse(any(row in batch["concepts"] for row in extra["concepts"]))
        self.assertEqual(chat.reply("Undo.").content, batch)
        chat.reset()
        self.assertIsNone(chat.reply("Undo that.").rule)
        self.assertEqual(
            chat.reply("Give me three ideas for a jar opener.").content, batch
        )

    def test_undo_does_not_reinvoke_the_responder(self):
        calls = []

        def record(turn):
            calls.append(turn.prompt)
            return {"reading": len(calls)}

        chat = WorkshopPyBot(
            [
                Rule(
                    "gage",
                    "Take a reading.",
                    ("gage",),
                    record,
                    follow_up=lambda text: text == "Again.",
                )
            ]
        ).session()
        one = chat.reply("Read the gage.").content
        chat.reply("Again.")
        chat.reply("Why?")
        self.assertEqual(chat.reply("Undo.").content, one)
        self.assertEqual(chat.reply("Why?").content["evidence"], one)
        self.assertEqual(calls, ["Read the gage.", "Again."])

    def test_participant_summaries_name_the_actual_change(self):
        chat = WorkshopPyBot().session()
        start = chat.reply("Give me three jar opener concepts.").content
        chat.reply("Vary the grip on the first one.")
        summary = chat.reply("What changed?").content["explanation"]
        self.assertIn("idea 1", summary)
        self.assertIn(start["concepts"][0]["Hold the jar"], summary)
        chat.reply("Propose a peanut sheller with a sieve.")
        chat.reply("Review only cleaning access.")
        reason = chat.reply("What did you think about the cleanup?").content
        self.assertIn("Cleaning access was missing", reason["explanation"])
        revised = chat.reply("Revise it.").content
        self.assertIn(
            revised["cleaning_access"],
            chat.reply("What changed?").content["explanation"],
        )
        chat.reply("Find the lightest truss with at most 75 kg.")
        chat.reply("Raise the cap to 80 kg.")
        self.assertIn("same layout", chat.reply("What changed?").content["explanation"])

    def test_terminal_shows_the_cap_edit_and_the_trial_once(self):
        result = subprocess.run(
            [sys.executable, "-m", "design_research_workshop.chat"],
            input=(
                "Can a truss weigh at most 60 kg and have a safety factor of at least 2.2?\n"
                "Which constraint should I relax?\nRaise the cap to 75 kg.\nWhat changed?\nUndo.\n"
                "Propose a peanut sheller with a sieve.\nCheck only cleaning access.\nWhat would you test next?\n"
            ),
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("Mass cap (kg) — 60.0 → 75.0", result.stdout)
        self.assertIn("restored previous step", result.stdout)
        self.assertEqual(result.stdout.count("weigh residue"), 1)
        self.assertNotIn("best_fos_within_mass_limit", result.stdout)
