"""Exercise the critique loop, natural requests, and the reusable provision rubric."""

import json
from dataclasses import asdict, replace
from unittest import TestCase

from design_research_workshop import WorkshopPyBot, workshop_client
from design_research_workshop.peanut import (
    CLEANING,
    DEFAULT_CONCEPT,
    FIXED_CLEANING,
    FIXED_FEED,
    FIXED_PROTECTION,
    METERING,
    PROTECTIONS,
    respond_sheller,
    sheller_pattern,
    sheller_task,
)
from design_research_workshop.rubric import (
    ProvisionCriterion,
    apply_revision_goals,
    review_provisions,
)


class ShellerRuleTests(TestCase):
    def test_debris_questions_use_the_current_separator_without_revising_it(self):
        for part, trap in (
            ("a tilted screen", "frame"),
            ("a sieve", "rim"),
            ("an air separator", "chute"),
        ):
            with self.subTest(part=part):
                chat = WorkshopPyBot().session()
                seed = chat.reply(f"Propose a peanut sheller with {part}.").content
                chat.reply("Review only cleaning access.")
                where = chat.reply("Where might the shell fragments collect?").content
                self.assertIn(trap, where["explanation"])
                change = chat.reply("How could I reach that area to brush it?").content
                self.assertIn(trap, change["explanation"])
                self.assertIn(CLEANING[seed["separate"]], change["explanation"])
                self.assertEqual(change["evidence"]["cleaning_access"], FIXED_CLEANING)
                self.assertEqual(
                    chat.reply("Revise it.").content,
                    {**seed, "cleaning_access": CLEANING[seed["separate"]]},
                )

    def test_trial_questions_distinguish_an_implicit_target_from_unsupported_metrics(
        self,
    ):
        chat = WorkshopPyBot().session()
        chat.reply("Review my peanut sheller for cleaning only.")
        for prompt in (
            "How do we test operating noise?",
            "For bearing life, what should we measure?",
            "How could we measure cleaning costs?",
            "How should I verify feed control and bearing life?",
        ):
            with self.subTest(prompt=prompt):
                response = chat.reply(prompt).content
                self.assertIn("question", response)
                self.assertNotIn("evidence", response)
        implicit = chat.reply("How could we verify it?").content
        self.assertEqual(
            list(implicit["evidence"]["proposed_tests"]), ["cleaning access"]
        )
        for prompt in (
            "How can we measure kernel breakage?",
            "With two roller gaps, what should I count?",
        ):
            with self.subTest(prompt=prompt):
                tests = chat.reply(prompt).content["evidence"]["proposed_tests"]
                self.assertEqual(list(tests), ["kernel protection"])
                self.assertIn("equal batches", tests["kernel protection"])
                self.assertIn("fraction broken", tests["kernel protection"])

    def test_overload_suggestion_and_rationale_use_the_selected_feeder(self):
        for feeder in METERING:
            with self.subTest(feeder=feeder):
                chat = WorkshopPyBot().session()
                proposal = chat.reply(
                    f"Our peanut sheller uses a {feeder}. The rollers bog down. What can we change?"
                ).content
                self.assertEqual(proposal["feed_control"], METERING[feeder])
                reason = chat.reply("How would this help?").content
                self.assertEqual(reason["evidence"]["feed"], feeder)
                self.assertIn(
                    "pods reach the hand-cranked rollers", reason["explanation"]
                )
        chat = WorkshopPyBot().session()
        chat.reply("Propose a peanut sheller with rollers.")
        self.assertIn("question", chat.reply("Why would that help?").content)

    def test_deferred_checks_do_not_leak_into_revisions(self):
        for prompt in (
            "Save cleanup for later. Revise it to keep peanuts whole.",
            "Cleaning access can wait. Improve kernel protection.",
            "Defer cleaning and apply the other changes.",
        ):
            with self.subTest(prompt=prompt):
                chat = WorkshopPyBot().session()
                review = chat.reply(
                    "Critique a peanut sheller with a lever press. Prioritize cleaning."
                ).content
                seed = review["concept"]
                self.assertEqual(
                    chat.reply(prompt).content,
                    {**seed, "kernel_protection": PROTECTIONS[seed["crack"]]},
                )
        chat = WorkshopPyBot().session()
        review = chat.reply("Check my peanut sheller for cleaning only.").content
        paused = chat.reply("Revise it but leave cleaning for later.").content
        self.assertEqual(paused["concept"], review["concept"])
        self.assertEqual(paused["revision_goals"], [])
        self.assertIn("question", paused)

    def test_budget_makes_priority_change_the_second_draft(self):
        with workshop_client() as client:
            for priority, changed_field, unchanged_field in [
                ("cleaning access", "cleaning_access", "kernel_protection"),
                ("kernel protection", "kernel_protection", "cleaning_access"),
            ]:
                with self.subTest(priority=priority):
                    run = sheller_pattern(client, max_iterations=2).run(
                        sheller_task(DEFAULT_CONCEPT, priority, changes_per_revision=1)
                    )
                    self.assertFalse(run.approved)
                    first, second = run.critique_iterations
                    self.assertEqual(
                        json.loads(first["proposal"]), asdict(DEFAULT_CONCEPT)
                    )
                    self.assertEqual(len(first["revision_goals"]), 1)
                    final = json.loads(second["proposal"])
                    self.assertNotEqual(
                        final[changed_field], getattr(DEFAULT_CONCEPT, changed_field)
                    )
                    self.assertEqual(
                        final[unchanged_field],
                        getattr(DEFAULT_CONCEPT, unchanged_field),
                    )

    def test_multiple_rounds_retain_earlier_changes_and_pass_existing_provisions(self):
        seed = replace(DEFAULT_CONCEPT, kernel_protection="adjustable gap")
        with workshop_client() as client:
            run = sheller_pattern(client, max_iterations=4).run(
                sheller_task(
                    seed,
                    "feed control",
                    criteria=("kernel protection", "cleaning access", "feed control"),
                    changes_per_revision=1,
                )
            )
            already_met = sheller_pattern(client).run(
                sheller_task(seed, criteria=("kernel protection",))
            )
        self.assertTrue(run.approved)
        self.assertTrue(already_met.approved)
        self.assertEqual(already_met.iterations, 1)
        self.assertEqual(run.iterations, 3)
        intermediate = json.loads(run.critique_iterations[1]["proposal"])
        final = json.loads(run.critique_iterations[2]["proposal"])
        self.assertEqual(final["kernel_protection"], "adjustable gap")
        self.assertEqual(intermediate["feed_control"], final["feed_control"])
        self.assertNotEqual(intermediate["feed_control"], FIXED_FEED)
        self.assertEqual(intermediate["cleaning_access"], FIXED_CLEANING)
        self.assertEqual(final["cleaning_access"], CLEANING[seed.separate])

    def test_conversational_review_reuses_proposal_and_revision_targets_requested_field(
        self,
    ):
        seed = respond_sheller(
            "Propose a sheller with rub plates and a tilted screen.", role="propose"
        )
        review = respond_sheller(
            "Review it for cleanout only.", role="critic", previous=seed
        )
        self.assertFalse(review["approved"])
        self.assertEqual(review["concept"], seed)
        revised = respond_sheller("Revise it.", role="propose", previous=review)
        self.assertEqual(revised["cleaning_access"], CLEANING["Tilted screen"])
        self.assertEqual(revised["kernel_protection"], FIXED_PROTECTION)
        self.assertEqual(revised["crack"], "Sliding rub plates")
        self.assertTrue(
            respond_sheller("Review cleaning only", role="critic", previous=revised)[
                "approved"
            ]
        )

    def test_cleaning_only_paraphrases_constrain_the_critic_and_next_revision(self):
        for prompt in (
            "Review only how easy it will be to rinse out after use.",
            "Check it only for cleanup.",
            "Focus only on cleanout.",
            "Assess only how easy the sheller is to wash, not kernel protection.",
            "Review only both kernel protection and cleaning access, but skip kernel protection.",
        ):
            with self.subTest(prompt=prompt):
                chat = WorkshopPyBot().session()
                seed = chat.reply(
                    "Propose a peanut sheller with rubbing plates and a tilted screen."
                ).content
                review = chat.reply(prompt).content
                self.assertEqual(review["criteria"], ["cleaning access"])
                self.assertEqual(
                    review["evidence_status"], {"Cleaning access": "missing"}
                )
                self.assertEqual(review["concept"], seed)
                revised = chat.reply("Revise it.").content
                self.assertEqual(
                    revised, {**seed, "cleaning_access": CLEANING["Tilted screen"]}
                )

    def test_unknown_review_scope_holds_revision_until_the_participant_chooses(self):
        for prompt, assessed in [
            ("Review only whether the rollers are too noisy.", []),
            ("Check it for cleaning cost only.", []),
            ("Review only cleaning access and bearing life.", ["cleaning access"]),
        ]:
            with self.subTest(prompt=prompt):
                chat = WorkshopPyBot().session()
                seed = chat.reply(
                    "Propose a peanut sheller with a hinged press and a tilted screen."
                ).content
                review = chat.reply(prompt).content
                self.assertEqual(review["criteria"], assessed)
                self.assertTrue(review["question"])
                self.assertTrue(review["unassessed"])
                self.assertFalse(review["approved"])
                self.assertEqual(review["revision_goals"], [])
                self.assertEqual(review["concept"], seed)
                self.assertEqual(chat.reply("Review it again.").content, review)
                self.assertEqual(
                    chat.reply("Go ahead and apply the changes.").content, review
                )
                chosen = chat.reply("Review cleaning access.").content
                self.assertEqual(chosen["criteria"], ["cleaning access"])
                self.assertEqual(chosen["concept"], seed)
                self.assertEqual(
                    chat.reply("Revise it.").content,
                    {**seed, "cleaning_access": CLEANING["Tilted screen"]},
                )

    def test_bare_criterion_answers_an_unresolved_scope_question(self):
        chat = WorkshopPyBot().session()
        seed = chat.reply(
            "Propose a peanut sheller with rub plates and a sieve."
        ).content
        chat.reply("Check its noise only.")
        selected = chat.reply("Feed control, please.").content
        self.assertEqual(selected["concept"], seed)
        self.assertEqual(selected["evidence_status"], {"Feed control": "missing"})
        revised = chat.reply("Apply the changes.").content
        self.assertEqual(revised["cleaning_access"], seed["cleaning_access"])
        self.assertNotEqual(revised["feed_control"], seed["feed_control"])

    def test_critic_distinguishes_an_existing_provision_from_a_request_or_absence(self):
        review = respond_sheller(
            "Review a roller sheller with an adjustable gap and removable sieve and tray.",
            role="critic",
        )
        self.assertTrue(review["approved"])
        for text in (
            "It lacks an adjustable gap and has a removable sieve and tray.",
            "An adjustable gap is missing but it has a removable sieve and tray.",
        ):
            with self.subTest(text=text):
                later = respond_sheller(text, role="critic", previous=review)
                self.assertFalse(later["approved"])
                self.assertEqual(
                    later["concept"]["cleaning_access"], "removable sieve and tray"
                )
                self.assertEqual(
                    later["concept"]["kernel_protection"], FIXED_PROTECTION
                )
        later = respond_sheller(
            "Evaluate a new sheller that needs an adjustable roller gap.", role="critic"
        )
        self.assertFalse(later["approved"])
        self.assertEqual(later["concept"]["kernel_protection"], FIXED_PROTECTION)

    def test_changing_a_mechanism_triggers_a_new_review_of_its_provision(self):
        proposal = respond_sheller(
            "Propose a roller sheller that keeps kernels intact.", role="propose"
        )
        self.assertEqual(
            proposal["kernel_protection"], PROTECTIONS["Hand-cranked rollers"]
        )
        review = respond_sheller(
            "Now use a hinged press; review kernel protection only.",
            role="critic",
            previous=proposal,
        )
        self.assertFalse(review["approved"])
        self.assertEqual(review["concept"]["kernel_protection"], FIXED_PROTECTION)
        revised = respond_sheller("Revise it.", role="propose", previous=review)
        self.assertEqual(
            revised["kernel_protection"], PROTECTIONS["Hinged lever press"]
        )

    def test_excluding_an_unused_mechanism_preserves_the_design(self):
        press = respond_sheller(
            "Propose a peanut sheller with a lever press and a sieve.", role="propose"
        )
        same = respond_sheller(
            "Revise it without rollers.", role="propose", previous=press
        )
        self.assertEqual(same, press)

    def test_chat_preserves_handwritten_evidence_in_reviews_and_unrelated_revisions(
        self,
    ):
        panel = "A hinged side panel exposes the separator and its collection tray."
        for note in [f"Cleaning access: {panel}", panel]:
            with self.subTest(note=note):
                chat = WorkshopPyBot().session()
                seed = chat.reply(
                    f"Propose a peanut sheller with rollers and a sieve. {note}"
                ).content
                self.assertEqual(seed["cleaning_access"], panel)
                first = chat.reply("Review it, especially cleanout.").content
                self.assertEqual(
                    first["evidence_status"]["Cleaning access"], "unrecognized"
                )
                self.assertIn("Cleaning access:", first["evidence_input"])
                second = chat.reply("Review it for kernel protection only.").content
                self.assertEqual(second["concept"]["cleaning_access"], panel)
                revised = chat.reply("Revise it.").content
                self.assertEqual(revised["cleaning_access"], panel)
                self.assertEqual(
                    revised["kernel_protection"], PROTECTIONS[revised["crack"]]
                )
                done = chat.reply(
                    "Review it. Cleaning access: removable sieve and tray"
                ).content
                self.assertTrue(done["approved"])
        seed = respond_sheller(
            "Propose a peanut sheller.\nKernel protection: a novel pod cradle\nFeed control: a pocket drum",
            role="propose",
        )
        self.assertEqual(
            (seed["kernel_protection"], seed["feed_control"]),
            ("a novel pod cradle", "a pocket drum"),
        )

    def test_an_exclusion_replaces_an_excluded_mechanism_and_resets_its_specific_provision(
        self,
    ):
        rollers = respond_sheller(
            "Propose a roller sheller that protects whole kernels.", role="propose"
        )
        revised = respond_sheller(
            "Revise it without rollers or a sieve.", role="propose", previous=rollers
        )
        self.assertNotEqual(revised["crack"], rollers["crack"])
        self.assertNotEqual(revised["separate"], rollers["separate"])
        self.assertEqual(revised["kernel_protection"], FIXED_PROTECTION)
        self.assertEqual(revised["feed"], rollers["feed"])
        with self.assertRaisesRegex(ValueError, "Which crack mechanism"):
            respond_sheller(
                "Review it without rollers.", role="critic", previous=rollers
            )

    def test_replacement_phrases_use_the_named_substitute(self):
        for request in [
            "Use a lever press instead of rollers.",
            "Instead of rollers, use a lever press.",
            "Replace the rollers with a lever press.",
            "Switch from rollers to a lever press.",
        ]:
            with self.subTest(request=request):
                revised = respond_sheller(request, role="propose")
                self.assertEqual(revised["crack"], "Hinged lever press")
        with self.assertRaisesRegex(ValueError, "Allow at least one crack mechanism"):
            respond_sheller(
                "Exclude rollers, the lever press and rub plates.", role="propose"
            )

    def test_unsupported_criterion_keeps_an_otherwise_qualified_design_unapproved(self):
        seed = respond_sheller(
            "Propose a peanut sheller with an adjustable roller gap and removable sieve and tray.",
            role="propose",
        )
        for prompt, missing in [
            ("Review it for running torque only.", "running torque"),
            ("Review throughput.", "throughput"),
            (
                "Please check my sheller for cleaning access and bearing life.",
                "bearing life",
            ),
        ]:
            with self.subTest(prompt=prompt):
                review = respond_sheller(prompt, role="critic", previous=seed)
                self.assertFalse(review["approved"])
                self.assertIn(missing, review["unassessed"])
                self.assertEqual(review["revision_goals"], [])

    def test_unrecognized_design_detail_does_not_count_as_kernel_protection(self):
        seed = replace(
            DEFAULT_CONCEPT, kernel_protection="Blue rollers with a glossy coating."
        )
        with workshop_client() as client:
            outcome = sheller_pattern(client, max_iterations=1).run(
                sheller_task(seed, criteria=("kernel protection",))
            )
        self.assertFalse(outcome.approved)
        self.assertIn("human reviewer", outcome.critique_iterations[0]["feedback"])
        self.assertIn("unrecognized", outcome.critique_iterations[0]["feedback"])

    def test_handwritten_evidence_reports_accepted_missing_and_unrecognized(self):
        seed = replace(
            DEFAULT_CONCEPT,
            kernel_protection="Our prototype has an adjustable roller gap!",
            cleaning_access="A hinged side panel exposes the separator and its collection tray.",
        )
        review = respond_sheller(
            "Review its feed control and cleaning access.",
            role="critic",
            previous=asdict(seed),
        )
        self.assertEqual(
            review["evidence_status"],
            {
                "Kernel protection": "accepted",
                "Cleaning access": "unrecognized",
                "Feed control": "missing",
            },
        )
        self.assertFalse(review["approved"])
        with workshop_client() as client:
            capped = sheller_pattern(client, max_iterations=1).run(
                sheller_task(
                    seed,
                    criteria=("kernel protection", "cleaning access", "feed control"),
                    changes_per_revision=1,
                )
            )
        last = capped.critique_iterations[-1]
        self.assertEqual(capped.terminated_reason, "max_iterations_reached")
        self.assertEqual(json.loads(last["proposal"]), asdict(seed))
        self.assertTrue(
            any(
                goal.startswith("Change cleaning access:")
                for goal in last["revision_goals"]
            )
        )
        self.assertIn("Feed control is missing.", last["feedback"])
        wish = replace(
            seed, kernel_protection="Our prototype needs an adjustable roller gap."
        )
        review = respond_sheller(
            "Review kernel protection only.", role="critic", previous=asdict(wish)
        )
        self.assertEqual(
            review["evidence_status"], {"Kernel protection": "unrecognized"}
        )

    def test_alternate_evidence_phrasing_and_a_contraction_in_a_correction(self):
        review = respond_sheller(
            "Assess my peanut sheller. The roller spacing can be adjusted; the sieve and tray lift out.",
            role="critic",
        )
        self.assertTrue(review["approved"])
        correction = respond_sheller(
            "Correction: it doesn't have an adjustable gap after all.",
            role="critic",
            previous=review,
        )
        self.assertFalse(correction["approved"])
        self.assertEqual(correction["concept"]["kernel_protection"], FIXED_PROTECTION)

    def test_fixed_features_and_dropped_review_criteria_override_previous_turn(self):
        seed = respond_sheller(
            "Propose a sheller with an adjustable gap and removable sieve and tray.",
            role="propose",
        )
        for request, field, default in [
            (
                "Review it. Actually the rollers have a fixed gap.",
                "kernel_protection",
                FIXED_PROTECTION,
            ),
            (
                "Review it. Cleaning access is missing.",
                "cleaning_access",
                FIXED_CLEANING,
            ),
        ]:
            with self.subTest(request=request):
                review = respond_sheller(request, role="critic", previous=seed)
                self.assertFalse(review["approved"])
                self.assertEqual(review["concept"][field], default)
        review = respond_sheller(
            "Review it. Skip kernel protection.", role="critic", previous=seed
        )
        self.assertEqual(review["criteria"], ["cleaning access"])
        review = respond_sheller(
            "Review it. Don't prioritize cleaning access.", role="critic", previous=seed
        )
        self.assertEqual(review["criteria"], ["kernel protection", "cleaning access"])

    def test_bad_controls_report_the_mistake_at_the_call_site(self):
        for options in [
            {"criteria": "feed control"},
            {"criteria": ()},
            {"criteria": ("feed control",), "priority": "cleaning access"},
            {"changes_per_revision": 0},
            {"changes_per_revision": True},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                sheller_task(DEFAULT_CONCEPT, **options)
        with self.assertRaisesRegex(ValueError, "Choose one crack mechanism"):
            respond_sheller("Compare a hinged press and rollers.", role="critic")

    def test_the_same_rubric_can_review_and_revise_another_engineering_task(self):
        restraint = ProvisionCriterion(
            "Cable retention",
            "retention",
            "mount",
            "Specify a feature to retain the cord.",
            {"wall rail": "snap-in clip"},
            {"wall rail": ("spring clip",)},
        )
        fit = ProvisionCriterion(
            "Cable fit",
            "fit",
            "mount",
            "Allow adjustment for different cable diameters.",
            {"wall rail": "indexed width adjuster"},
            {"wall rail": ()},
        )
        criteria = [fit, restraint]
        seed = {
            "mount": "wall rail",
            "retention": "open ledge",
            "fit": "fixed width",
            "color": "blue",
        }
        rejected = review_provisions(seed, criteria, changes_per_revision=1)
        self.assertFalse(rejected["approved"])
        first = apply_revision_goals(seed, criteria, rejected["revision_goals"])
        next_review = review_provisions(first, criteria, changes_per_revision=1)
        revised = apply_revision_goals(seed, criteria, next_review["revision_goals"])
        self.assertTrue(
            review_provisions(revised, criteria, changes_per_revision=1)["approved"]
        )
        self.assertEqual(first["fit"], revised["fit"])
        self.assertEqual(revised["color"], "blue")
        self.assertEqual(seed["retention"], "open ledge")
