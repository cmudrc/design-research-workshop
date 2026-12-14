"""Rehearse interrupted design edits through the public session interface.

Each exercise has 12 different design cases. Run each case with six intervening
questions, including an unrecognized one. Score the resulting design, not wording.
"""

from itertools import product
from unittest import TestCase

from design_research_workshop import WorkshopPyBot


class WorkshopDialogueTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = WorkshopPyBot()

    common = ("Why?", "What changed?", "Could you repeat the instructor's name?")

    def test_jar_exclusions(self):
        prompts = self.common + (
            "What would you test next?",
            "Compare ideas 1 and 2.",
            "Why did you choose idea 3?",
        )
        for seed, excluded, prompt in product(
            (1, 7, 23, 42), ("ratcheting arm", "offset lever", "T-handle"), prompts
        ):
            with self.subTest(seed=seed, excluded=excluded, prompt=prompt):
                session = self.bot.session()
                start = session.reply(
                    f"Give me three jar opener ideas, function by function. Seed: {seed}"
                ).content
                session.reply(prompt)
                batch = session.reply(
                    f"Give me three more ideas, but no {excluded}."
                ).content
                self.assertEqual(batch.get("strategy"), "function-first")
                self.assertEqual(batch["seed"], seed)
                self.assertEqual(len(batch["concepts"]), 3)
                for idea in batch["concepts"]:
                    self.assertNotIn(idea, start["concepts"])
                    self.assertNotEqual(
                        idea["Turn the lid"].casefold(), excluded.casefold()
                    )

    def test_sheller_one_field_revisions(self):
        prompts = self.common + (
            "What would you test next?",
            "How could we verify it?",
            "Why did the critic reject it?",
        )
        mechanisms = ("a hinged press", "rollers", "rub plates", "a tilted screen")
        for part, criterion, prompt in product(
            mechanisms,
            ("kernel protection", "feed control", "cleaning access"),
            prompts,
        ):
            with self.subTest(part=part, criterion=criterion, prompt=prompt):
                session = self.bot.session()
                start = session.reply(f"Propose a peanut sheller with {part}.").content
                review = session.reply(f"Check only {criterion}.").content
                self.assertEqual(review.get("criteria"), [criterion])
                session.reply(prompt)
                revised = session.reply("Revise it.").content
                self.assertEqual(start.keys(), revised.keys())
                changes = {key for key in start if start[key] != revised[key]}
                self.assertEqual(changes, {criterion.replace(" ", "_")})

    def test_truss_relaxations(self):
        prompts = self.common + (
            "How much heavier would it have to be?",
            "Which constraint should I relax?",
            "Which constraint is binding?",
        )
        for cap, floor, prompt in product((58, 60, 62, 65), (2.1, 2.2, 2.3), prompts):
            with self.subTest(cap=cap, floor=floor, prompt=prompt):
                session = self.bot.session()
                start = session.reply(
                    f"Find the lightest truss with at most {cap} kg and a safety factor of at least {floor}."
                ).content
                self.assertEqual(start.get("status"), "no feasible completion")
                session.reply(prompt)
                result = session.reply("What if I raise it to 75 kg?").content
                self.assertEqual(result.get("max_mass_kg"), 75)
                self.assertEqual(result["min_fos"], floor)
                self.assertEqual(result["objective"], start["objective"])
                self.assertAlmostEqual(
                    result["mass_kg"], start["least_mass_kg_meeting_fos_floor"]
                )
                self.assertGreaterEqual(result["factor_of_safety"], floor)
