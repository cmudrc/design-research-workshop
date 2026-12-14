"""Exercise chart search with the workshop example and a previously unseen brief."""

from unittest import TestCase

from design_research_workshop.brainstorm import (
    DesignBrief,
    JAR_OPENER,
    generate_concepts,
    respond,
)


class BrainstormTests(TestCase):
    def test_prompt_framing_and_independently_counted_coverage(self):
        direct = respond("I need five ideas for opening jars with one hand.")
        decomposed = respond(
            "Suggest five one-handed jar openers, function by function."
        )
        self.assertEqual(direct["strategy"], "direct")
        self.assertEqual(decomposed["strategy"], "function-first")
        self.assertEqual(len(direct["concepts"]), 5)
        self.assertEqual(len(decomposed["concepts"]), 5)
        for result in (direct, decomposed):
            self.assertEqual(result["available"], 27)
            self.assertEqual(len({tuple(c.items()) for c in result["concepts"]}), 5)
            observed = set()
            for concept, step in zip(result["concepts"], result["trace"], strict=True):
                novel = [
                    fn for fn, option in concept.items() if (fn, option) not in observed
                ]
                self.assertEqual(step["new_functions"], novel)
                observed.update(concept.items())

        def options_in_first_three(result):
            return {item for c in result["concepts"][:3] for item in c.items()}

        self.assertLess(
            len(options_in_first_three(direct)), len(options_in_first_three(decomposed))
        )
        self.assertEqual(len(options_in_first_three(decomposed)), 9)

    def test_frozen_mechanism_and_seeded_ties(self):
        prompt = (
            "Give me six function-first jar opener concepts. Keep the lever-lock strap."
        )
        ideas = respond(prompt)
        self.assertEqual(ideas["available"], 9)
        self.assertTrue(
            all(c["Grip the lid"] == "Lever-lock strap" for c in ideas["concepts"])
        )
        self.assertEqual(ideas, respond(prompt + " Seed: 7"))
        self.assertNotEqual(
            ideas["concepts"], respond(prompt + " Seed: 13")["concepts"]
        )
        with self.assertRaisesRegex(ValueError, "one fixed option"):
            respond(prompt + " Keep the spring-loaded jaws.")

    def test_unseen_design_brief_with_mixed_axis_sizes_and_shared_option_names(self):
        book_return = DesignBrief(
            title="After-hours book return",
            statement="Receive and store returned books while the library is closed.",
            functions={
                "Receive": ("Rollers", "Belt"),
                "Store": ("Bin", "Shelf", "Belt", "Cart"),
            },
        )
        result = generate_concepts(book_return, "List four combinations by function.")
        self.assertEqual(result["brief"], "After-hours book return")
        self.assertEqual(result["available"], 8)
        self.assertEqual(
            {idea["Store"] for idea in result["concepts"]},
            set(book_return.functions["Store"]),
        )
        self.assertEqual(
            {idea["Receive"] for idea in result["concepts"]},
            set(book_return.functions["Receive"]),
        )
        single = DesignBrief("One choice", "Place one object.", {"Place": ["Shelf"]})
        self.assertEqual(
            generate_concepts(single, "Offer ideas.")["concepts"], [{"Place": "Shelf"}]
        )

    def test_chart_and_counts_validated_before_expanding_candidates(self):
        bad_charts = ({}, {"Grip": []}, {"Grip": "Claws"}, {"Grip": ["Pin", "pin"]})
        for chart in bad_charts:
            with self.subTest(chart=chart), self.assertRaises(ValueError):
                DesignBrief("Example", "Open a jar.", chart)
        for prompt in ("Suggest zero ideas.", "Concept count: -2", "Give me 25 ideas."):
            with (
                self.subTest(prompt=prompt),
                self.assertRaisesRegex(ValueError, "1 to 24"),
            ):
                respond(prompt)
        oversized = DesignBrief(
            "Large", "Combine choices.", {str(i): ["A", "B"] for i in range(13)}
        )
        with self.assertRaisesRegex(ValueError, "4096"):
            generate_concepts(oversized, "Generate some ideas.")
        with self.assertRaisesRegex(ValueError, "integer seed"):
            generate_concepts(JAR_OPENER, "Suggest concepts.", seed=0.5)

    def test_natural_revisions_and_exclusions(self):
        initial = "Think of five ways to twist off a jar lid with one hand."
        self.assertEqual(len(respond(initial)["concepts"]), 5)
        follow_up = initial + "\nCan I see more variety? Try four instead. Seed 11."
        revised = respond(follow_up)
        self.assertEqual((revised["strategy"], revised["seed"]), ("function-first", 11))
        self.assertEqual(len(revised["concepts"]), 4)
        narrowed = (
            follow_up + "\nKeep the ratcheting arm.\nNow switch to a T handle instead."
        )
        result = respond(narrowed)
        self.assertEqual({c["Turn the lid"] for c in result["concepts"]}, {"T-handle"})
        excluded = respond(
            narrowed + "\nDo not use a T-handle. Could you narrow that to two?"
        )
        self.assertEqual(len(excluded["concepts"]), 2)
        self.assertEqual(excluded["available"], 18)
        self.assertTrue(
            all(c["Turn the lid"] != "T-handle" for c in excluded["concepts"])
        )
        with self.assertRaisesRegex(ValueError, "mechanism from the chart"):
            respond("Please keep the electric drive.")
        with self.assertRaisesRegex(ValueError, "Allow at least one"):
            respond(
                "Avoid the T-handle. Avoid the offset lever. Avoid the ratcheting arm."
            )

    def test_joined_options_and_typographic_apostrophe(self):
        only_offset = respond(
            "Give me three ideas. Don’t use the T-handle. "
            "Avoid the ratcheting arm and the T-handle."
        )
        self.assertEqual(only_offset["available"], 9)
        self.assertEqual(
            {c["Turn the lid"] for c in only_offset["concepts"]}, {"Offset lever"}
        )
        with self.assertRaisesRegex(ValueError, "one fixed option"):
            respond("Keep the T-handle and the ratcheting arm.")

    def test_framing_negation_and_unknown_standalone_option(self):
        prompt = "Give me five one-handed jar opener ideas."
        self.assertEqual(
            respond(prompt + " Do not prioritize coverage.")["strategy"], "direct"
        )
        self.assertEqual(
            respond(prompt + " Do not use a direct prompt.")["strategy"],
            "function-first",
        )
        with self.assertRaisesRegex(ValueError, "mechanism from the chart"):
            respond(prompt + " Use a hydraulic piston.")
        self.assertEqual(
            respond(prompt + " Use a function-first framing.")["strategy"],
            "function-first",
        )

    def test_numbered_edit_changes_only_the_requested_function(self):
        from design_research_workshop import WorkshopPyBot

        chat = WorkshopPyBot().session()
        first = chat.reply(
            "Give me three jar opener ideas, function by function."
        ).content
        source = first["concepts"][1]
        variants = chat.reply(
            "Take idea 2 and keep its lid grip, but try a different way to turn it."
        ).content
        self.assertEqual(variants["variant_of"], 2)
        self.assertEqual(variants["varied"], {"Turn the lid": source["Turn the lid"]})
        self.assertEqual(len(variants["concepts"]), 2)
        for row in variants["concepts"]:
            self.assertEqual(
                [key for key in source if source[key] != row[key]], ["Turn the lid"]
            )
        self.assertIn("question", chat.reply("Give me one more idea.").content)
        selected = chat.reply("Use the ratcheting arm.").content
        self.assertEqual(
            selected["concepts"], [{**source, "Turn the lid": "Ratcheting arm"}]
        )

    def test_keep_only_then_ask_for_new_ideas_with_an_exclusion(self):
        from design_research_workshop import WorkshopPyBot

        chat = WorkshopPyBot().session()
        first = chat.reply(
            "Give me three jar opener ideas, function by function."
        ).content
        kept = first["concepts"][1]["Grip the lid"]
        variant = chat.reply(
            "Keep the lid grip from idea 2. Give me one variant."
        ).content
        self.assertEqual(len(variant["concepts"]), 1)
        self.assertIn(
            "question", chat.reply("More ideas, but no diesel engine.").content
        )
        more = chat.reply("Give me two more ideas, but no ratcheting arm.").content
        self.assertEqual(len(more["concepts"]), 2)
        for row in more["concepts"]:
            self.assertEqual(row["Grip the lid"], kept)
            self.assertNotEqual(row["Turn the lid"], "Ratcheting arm")
            self.assertNotIn(row, first["concepts"] + variant["concepts"])

    def test_combine_across_numbered_concepts_of_a_participant_chart(self):
        from design_research_workshop import WorkshopPyBot

        chat = WorkshopPyBot().session()
        initial = chat.reply(
            "Brief: Book return\nReceive: rollers | conveyor\nStore: shelf | hamper\n"
            "Give me two ideas by function."
        ).content["concepts"]
        self.assertIn("question", chat.reply("Vary the cost of idea 1.").content)
        self.assertIn("question", chat.reply("Change Store in concept 3.").content)
        mixed = chat.reply(
            "Combine Receive from idea 1 with Store from idea 2."
        ).content
        self.assertEqual(mixed["combined_from"], {"Receive": 1, "Store": 2})
        self.assertEqual(
            mixed["concepts"],
            [{"Receive": initial[0]["Receive"], "Store": initial[1]["Store"]}],
        )
        changed = chat.reply("Change only Store in concept 1.").content
        self.assertEqual(changed["concepts"], [initial[0]])

    def test_reject_an_ambiguous_function_and_keep_the_batch_available(self):
        from design_research_workshop import WorkshopPyBot

        chat = WorkshopPyBot().session()
        original = chat.reply("Give me three jar opener ideas by function.").content
        self.assertIn("question", chat.reply("Change the lid in idea 2.").content)
        self.assertIn(
            "question",
            chat.reply("Combine grip from idea 2 with lid grip from idea 3.").content,
        )
        corrected = chat.reply(
            "Change the grip in idea 2 without spring-loaded jaws."
        ).content
        self.assertEqual(
            corrected["concepts"],
            [{**original["concepts"][1], "Grip the lid": "Tapered rubber socket"}],
        )

    def test_ordinal_references_and_descriptive_function_edits(self):
        from design_research_workshop import WorkshopPyBot
        from design_research_workshop.concept_edits import idea_numbers

        self.assertEqual(idea_numbers("The first one versus the third."), (1, 3))
        self.assertEqual(
            idea_numbers("The 2nd idea and the twenty-fourth one."), (2, 24)
        )
        self.assertEqual(idea_numbers("The first time I used it."), ())
        chat = WorkshopPyBot().session()
        ideas = chat.reply(
            "Could you sketch out three ways to open a stuck jar lid?"
        ).content
        variants = chat.reply(
            "I like the first one. Can you swap out just the part that grabs the lid?"
        ).content
        self.assertEqual(variants["variant_of"], 1)
        self.assertEqual(len(variants["concepts"]), 2)
        original = ideas["concepts"][0]
        for row in variants["concepts"]:
            self.assertEqual(
                [k for k in row if row[k] != original[k]], ["Grip the lid"]
            )

    def test_exhausted_turn_choices_suggest_a_new_row_outside_the_chart(self):
        from design_research_workshop import WorkshopPyBot

        for lead in ("We can't use", "We can’t use", "We cannot use", "Avoid"):
            with self.subTest(lead=lead):
                chat = WorkshopPyBot().session()
                original = chat.reply(
                    "Can you give me three jar opener designs?"
                ).content
                reply = chat.reply(
                    f"{lead} a T-handle, a ratcheting arm or an offset lever. "
                    "What else could we use to turn the lid?"
                ).content
                self.assertNotIn("concepts", reply)
                self.assertIn("outside the chart", reply["question"])
                self.assertIn("pull-cord spool", reply["question"])
                self.assertEqual(
                    chat.reply("Why idea 2?").content["evidence"]["mechanisms"],
                    original["concepts"][1],
                )
                new = chat.reply("Turn the lid: pull-cord spool | twist wheel").content
                self.assertEqual(
                    {row["Turn the lid"] for row in new["concepts"]},
                    {"pull-cord spool", "twist wheel"},
                )

    def test_catalog_ideation_brief_with_instructor_options(self):
        from design_research.problems import get_problem
        from design_research_workshop import WorkshopPyBot, brainstorm_rule

        problem_id = "ideation_hands_free_smartphone_viewing"
        options = {
            "Retain phone": ("Slot", "Edge clips"),
            "Set viewing angle": ("Fixed wedge", "Indexed strut"),
        }
        brief = DesignBrief.from_problem(problem_id, options)
        problem = get_problem(problem_id)
        self.assertEqual(brief.title, problem.metadata.title)
        self.assertEqual(brief.statement, problem.statement_markdown)
        rule = brainstorm_rule(brief, name="phone-viewer", topics=("phone viewer",))
        reply = (
            WorkshopPyBot()
            .with_rules(rule)
            .reply("Suggest three phone viewer ideas by function.")
        )
        self.assertEqual(reply.rule, "phone-viewer")
        self.assertEqual(reply.content["problem_id"], problem_id)
        self.assertEqual(len(reply.content["concepts"]), 3)
        self.assertEqual(set(reply.content["concepts"][0]), set(options))
        standalone = DesignBrief("Local", "Set a viewing angle.", options)
        self.assertNotIn(
            "problem_id", generate_concepts(standalone, "Give me one idea.")
        )
        for invalid in ("ideation_not_in_the_catalog", "planar_truss_span"):
            with self.subTest(problem_id=invalid), self.assertRaises(ValueError):
                DesignBrief.from_problem(invalid, options)

    def test_change_framing_and_count_in_one_natural_follow_up(self):
        text = "Brainstorm four concepts.\nCan I see three by function instead?"
        reply = generate_concepts(JAR_OPENER, text)
        self.assertEqual(reply["strategy"], "function-first")
        self.assertEqual(len(reply["concepts"]), 3)

    def test_additional_batches_cover_new_mechanisms_and_respect_remaining_budget(self):
        from design_research_workshop.brainstorm import wants_more

        brief = DesignBrief(
            "Panel support",
            "Support a panel.",
            {
                "Set angle": ["Wedge", "Pin", "Stay"],
                "Support edge": ["Clip", "Cradle"],
            },
        )
        prompt = "Give me one idea by function."
        first = generate_concepts(brief, prompt)["concepts"]
        next_two = generate_concepts(
            brief, prompt + "\nTwo more, please.", previous=first
        )
        self.assertEqual(len(next_two["concepts"]), 2)
        self.assertEqual(next_two["previously_shown"], 1)
        self.assertEqual(
            next_two["trace"][0]["new_functions"], ["Set angle", "Support edge"]
        )
        self.assertNotIn(first[0], next_two["concepts"])
        shown = first + next_two["concepts"]
        # Duplicate and out-of-chart records do not consume remaining capacity.
        old = shown + first + [{"Set angle": "Missing", "Support edge": "Clip"}]
        last = generate_concepts(brief, prompt + "\nMore ideas, please.", previous=old)
        self.assertEqual(last["previously_shown"], 3)
        self.assertEqual(len(last["concepts"]), 3)
        self.assertFalse(any(c in shown for c in last["concepts"]))
        with self.assertRaisesRegex(ValueError, "Only 3 additional"):
            generate_concepts(brief, "I want four additional concepts.", previous=shown)
        with self.assertRaisesRegex(ValueError, "All 6"):
            generate_concepts(brief, "Another idea?", previous=shown + last["concepts"])
        self.assertTrue(wants_more("What else?"))
        self.assertTrue(wants_more("Another one, please."))
        self.assertEqual(
            len(
                generate_concepts(brief, "Another one, please.", previous=first)[
                    "concepts"
                ]
            ),
            1,
        )
        self.assertFalse(wants_more("Try more variety."))

    def test_unfamiliar_briefs_use_the_requested_count_and_source_phrases(self):
        from design_research_workshop import WorkshopPyBot

        session = WorkshopPyBot().session()
        gutter = session.reply(
            "Give me three designs for a gutter attachment that catches rainfall and keeps leaves out."
        ).content
        self.assertEqual(len(gutter["concepts"]), 3)
        self.assertEqual(
            {name: row["matched_phrase"] for name, row in gutter["chart"].items()},
            {"Collect water": "catches rainfall", "Filter debris": "keeps leaves out"},
        )
        cables = session.reply(
            "Give me two options for a clip-on desk accessory that grips charging cables and routes them away from the edge."
        ).content
        self.assertEqual(len(cables["concepts"]), 2)
        self.assertEqual(set(cables["chart"]), {"Grip a cable", "Route a cable"})
        for idea in cables["concepts"]:
            for function, option in idea.items():
                row = cables["chart"][function]
                self.assertIn(option, row["options"])
                self.assertEqual(row["source"], "workshop catalog")

    def test_a_second_job_completes_a_partial_brief_and_preserves_its_controls(self):
        from design_research_workshop import WorkshopPyBot

        session = WorkshopPyBot().session()
        initial = "Suggest two ideas for a gutter that catches rainfall."
        ask = session.reply(initial).content
        self.assertIn("catches rainfall", ask["question"])
        self.assertNotIn("chart", ask)
        ready = session.reply("Keep leaves out.").content
        self.assertEqual(ready["brief"], initial)
        self.assertEqual(len(ready["concepts"]), 2)
        self.assertEqual(
            ready["chart"]["Filter debris"]["matched_phrase"], "Keep leaves out"
        )
        edited = session.reply("Filter debris: brush | scoop").content
        self.assertEqual(
            edited["chart"]["Collect water"], ready["chart"]["Collect water"]
        )
        self.assertEqual(edited["chart"]["Filter debris"]["source"], "participant")

    def test_instructor_chart_preference_survives_a_clarification(self):
        from design_research_workshop import WorkshopPyBot

        session = WorkshopPyBot().session()
        ask = session.reply(
            "Brainstorm a gutter attachment. I will provide my own chart."
        ).content
        self.assertIn("question", ask)
        ask = session.reply("It should catch rainfall and filter debris.").content
        self.assertIn("question", ask)
        ready = session.reply("Intercept runoff: cup | bowl").content
        self.assertEqual(set(ready["chart"]), {"Intercept runoff"})
        self.assertEqual(ready["chart"]["Intercept runoff"]["source"], "participant")

    def test_participant_can_replace_the_catalog_chart_after_seeing_its_suggestions(
        self,
    ):
        from design_research_workshop import WorkshopPyBot

        session = WorkshopPyBot().session()
        initial = session.reply(
            "Brainstorm a gutter attachment that collects rainwater and filters debris."
        ).content
        self.assertEqual(len(initial["chart"]), 2)
        owned = session.reply(
            "Use my own chart.\nCapture runoff: basin | barrel"
        ).content
        self.assertEqual(set(owned["chart"]), {"Capture runoff"})
        self.assertEqual(owned["chart"]["Capture runoff"]["source"], "participant")
        self.assertEqual(len(owned["concepts"]), 2)
