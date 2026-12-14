"""Explain the results already recorded in a workshop conversation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .concept_edits import idea_numbers

if TYPE_CHECKING:
    from .bot import Content


_CONCEPT_QUESTION = re.compile(
    r"(?:please )?(?:(?:why(?: did you (?:pick|choose))?|explain) (?:idea|concept) "
    r"#?(?P<one>[0-9]{1,6})|compare (?:ideas?|concepts?) #?(?P<left>[0-9]{1,6}) "
    r"(?:and|with|to|vs\.?) (?:(?:idea|concept) )?#?(?P<right>[0-9]{1,6}))[.?!]?",
    re.IGNORECASE,
)


def concept_numbers(prompt: str) -> tuple[int, ...]:
    """One-based references in a question about the latest brainstorm batch."""
    match = _CONCEPT_QUESTION.fullmatch(" ".join(prompt.split()))
    if match:
        return tuple(int(v) for v in match.groups() if v is not None)
    # Only questions can consume numbered references here. Keep edits such
    # as "combine the grip from the first with the turn from the third" intact.
    text = " ".join(prompt.casefold().split()).removeprefix("please ")
    if text.startswith(
        (
            "compare ",
            "how do ",
            "how does ",
            "what's the difference",
            "what is the difference",
        )
    ):
        numbers = idea_numbers(text)
        if len(numbers) == 2:
            return numbers
    if (
        text.startswith(("explain ", "why "))
        and len(numbers := idea_numbers(text)) == 1
    ):
        return numbers
    return ()


def explain_concepts(result: Content, numbers: tuple[int, ...]) -> Content:
    """Read the selected rows and selection trace from the recorded batch."""
    rows = result.get("concepts")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(row, dict) for row in rows)
    ):
        return {
            "question": "Generate a batch of concepts first, then choose an idea number."
        }
    if any(number < 1 or number > len(rows) for number in numbers):
        return {
            "question": f"Choose an idea number from 1 to {len(rows)} in the latest batch."
        }

    first = rows[numbers[0] - 1]
    if len(numbers) == 1:
        trace = result.get("trace") or []
        step = next(
            (s for s in trace if isinstance(s, dict) and s.get("idea") == numbers[0]),
            None,
        )
        explanation = (
            f"Idea {numbers[0]} combines the recorded mechanisms for each function."
        )
        evidence = {"mechanisms": first}
        if step is not None:
            evidence["selection_trace"] = step
            evidence["strategy"] = result.get("strategy")
            new = step.get("new_functions")
            if new:
                explanation += f" It introduced a new mechanism for {', '.join(new)}."
            elif new == []:
                explanation += " Every mechanism had appeared in an earlier idea."
        return {"explanation": explanation, "evidence": evidence}

    second = rows[numbers[1] - 1]
    if numbers[0] == numbers[1]:
        return {"question": "Choose two different idea numbers to compare."}
    if first.keys() != second.keys():
        return {
            "question": "Choose two concepts described by the same set of functions."
        }
    shared = {fn: option for fn, option in first.items() if option == second[fn]}
    changed = {
        fn: {f"idea {numbers[0]}": option, f"idea {numbers[1]}": second[fn]}
        for fn, option in first.items()
        if option != second[fn]
    }
    explanation = (
        f"Ideas {numbers[0]} and {numbers[1]} use different mechanisms for "
        f"{len(changed)} of {len(first)} functions."
    )
    if "Hold the jar" in first:
        explanation += " A one-handed trial is needed to tell which is easier to use."
    return {
        "explanation": explanation,
        "evidence": {"shared_mechanisms": shared, "different_mechanisms": changed},
    }


def _record(result: Content) -> Content:
    """The sheller critic wraps a copy of the design it reviewed."""
    concept = result.get("concept")
    return concept if isinstance(concept, dict) else result


def compare_results(current: Content, previous: Content | None) -> Content:
    if previous is None:
        return {
            "explanation": "There is one recorded result for this task. Change an input and run it again to compare."
        }
    before, after = _record(previous), _record(current)
    if "concepts" in before and "concepts" in after:
        keys = (
            "strategy",
            "seed",
            "available",
            "previously_shown",
            "chart",
            "concepts",
        )
    elif "members" in before and "members" in after:
        keys = (
            "status",
            "objective",
            "min_fos",
            "max_mass_kg",
            "strict_mass_cap",
            "strict_fos_floor",
            "best_fos_within_mass_limit",
            "least_mass_kg_meeting_fos_floor",
            "members",
            "mass_kg",
            "factor_of_safety",
            "max_deflection_mm",
        )
    else:
        if "approved" in current and "approved" in previous:
            review_fields = ("approved", "criteria", "unassessed", "revision_goals")
            before = {
                **before,
                **{k: previous[k] for k in review_fields if k in previous},
            }
            after = {**after, **{k: current[k] for k in review_fields if k in current}}
        keys = tuple(dict.fromkeys((*before, *after)))
    changes = {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in keys
        if (key in before) != (key in after) or before.get(key) != after.get(key)
    }
    for key in ("mass_kg", "factor_of_safety", "max_deflection_mm"):
        if key in changes and all(
            isinstance(x, (int, float)) for x in changes[key].values()
        ):
            changes[key]["delta"] = after[key] - before[key]
    if changes:
        summary = "These fields changed between the two recorded runs."
        if "concepts" in before and "concepts" in after and "concepts" in changes:
            original = before["concepts"]
            batch = after["concepts"]
            new = sum(idea not in original for idea in batch)
            summary = f"New combinations compared with the previous batch — {new} of {len(batch)}."
            if after.get("variant_of"):
                fixed = ", ".join(after["kept"].values())
                summary = (
                    f"Started with idea {after['variant_of']} from the previous batch. "
                    + summary
                )
                if fixed:
                    summary += f" Held fixed — {fixed}."
        elif "crack" in after and len(changes) == 1:
            key, detail = next(iter(changes.items()))
            if key in {
                "crack",
                "feed",
                "separate",
                "cleaning_access",
                "kernel_protection",
                "feed_control",
            }:
                label = key.replace("_", " ").capitalize()
                summary = (
                    f"{label} changed from “{detail['before']}” to “{detail['after']}”"
                )
        elif "members" in before and "members" in after:
            if "mass_kg" in after and "mass_kg" not in before:
                summary = f"The revised bounds admit a {after['mass_kg']:.2f} kg layout with a safety factor of {after['factor_of_safety']:.3f}."
            elif "mass_kg" in before and "mass_kg" not in after:
                summary = "The revised bounds exclude all evaluated layouts."
            elif "mass_kg" in before and "mass_kg" in after:
                summary = (
                    f"Mass changed by {after['mass_kg'] - before['mass_kg']:+.2f} kg and "
                    f"safety factor by {after['factor_of_safety'] - before['factor_of_safety']:+.3f}."
                )
                if before["members"] == after["members"]:
                    summary = "The same layout still qualifies. Its measured performance is unchanged."
            elif (
                before.get("status") == after.get("status") == "no feasible completion"
            ):
                summary = "The revised limits still exclude every evaluated layout."
        return {
            "explanation": summary,
            "changes": changes,
        }
    if "approved" in current:
        return {
            "explanation": "The critic reviewed the same design.",
            "approved": current["approved"],
            "feedback": current.get("feedback", ""),
        }
    return {"explanation": "The recorded design fields are identical.", "changes": {}}


_USABILITY = re.compile(
    r"(?:which (?:one|idea|concept|design|of (?:these|them))?\s*(?:is|would be|looks|seems|works)"
    r".*(?:easiest|easier|best|hardest|one.hand|arthritis|accessible|usable)"
    r"|(?:what|how) (?:can|could|should|would) (?:we|i|you) (?:test|measure|verify)"
    r"|(?:can|could) (?:i|someone|a person|you) (?:use|operate|open).*(?:one hand|arthritis))\b",
    re.I,
)


_HOLDER = re.compile(
    r"\b(?:what|how)\b.*\b(?:hold|holds|steady|stays? put|spinning|from turning|"
    r"from moving|slipping|rotating|keeps? the (?:jar|glass))\b",
    re.I,
)
_HOLDER_NOTES = {
    "High-friction cradle": "Friction at the cradle surface is intended to resist the twist.",
    "Counter-mounted V-block": "The two faces locate the jar. Friction at those contacts must resist the twist.",
    "Self-centering clamp": "The clamp presses against the sides so contact friction can resist the twist.",
}


def jar_question(prompt: str) -> bool:
    return bool(_USABILITY.match(prompt.strip()) or _HOLDER.search(prompt))


def answer_jar_question(prompt: str, result: Content) -> Content:
    if not result.get("concepts"):
        return {"question": "Which jar opener concepts should we compare?"}
    if _HOLDER.search(prompt):
        numbers = idea_numbers(prompt)
        if not numbers and len(result["concepts"]) == 1:
            numbers = (1,)
        if len(numbers) != 1:
            return {"question": "Which idea number should I explain?"}
        selected = explain_concepts(result, numbers)
        if "question" in selected:
            return selected
        holder = selected["evidence"]["mechanisms"].get("Hold the jar")
        if holder not in _HOLDER_NOTES:
            return {"question": "Which mechanism holds the jar in place?"}
        return {
            "explanation": (
                f"Idea {numbers[0]} uses a {holder[0].lower() + holder[1:]}. {_HOLDER_NOTES[holder]} "
                "Mark the jar and base, then check for relative motion as the lid turns."
            ),
            "evidence": {"idea": numbers[0], "Hold the jar": holder},
        }
    return {
        "explanation": (
            "These concepts have mechanism descriptions only. To compare one-handed use, "
            "try the same jar and lid tightness with each design. Record whether placement, "
            "opening or removal needs a second hand, and where the first difficulty occurs."
        ),
        "evidence": {
            "concept_count": len(result["concepts"]),
            "observations_to_collect": ["placement", "opening", "removal"],
        },
    }


def brainstorm_evidence(result: Content) -> Content:
    concepts = result.get("concepts")
    if not concepts or "strategy" not in result:
        return {
            "explanation": result.get(
                "question", "The response contains no ranked concepts."
            )
        }
    first = concepts[:3]
    used = {(function, option) for idea in first for function, option in idea.items()}
    policy = (
        "The function-first rule gave priority to unused mechanisms, then to less repeated options."
        if result["strategy"] == "function-first"
        else "The direct rule preferred combinations whose mechanisms appear earlier in the chart."
    )
    prefix = result["trace"][: len(first)]
    subject = (
        "This concept"
        if len(first) == 1
        else f"The first {len(first)} concepts in this batch"
    )
    sentence = f"{policy} {subject} used {len(used)} distinct function–mechanism pairs."
    if result.get("kept"):
        kept = ", ".join(result["kept"].values())
        sentence = f"I held these mechanisms fixed — {kept}. " + sentence
    if result.get("previously_shown"):
        introduced = sum(len(step["new_functions"]) for step in prefix)
        sentence += f" Previously unseen pairs in this group: {introduced}."
    return {
        "explanation": sentence,
        "evidence": {
            **{
                key: result[key]
                for key in ("variant_of", "combined_from", "kept", "varied")
                if key in result
            },
            "strategy": result["strategy"],
            "available_combinations": result["available"],
            "seed": result["seed"],
            "mechanisms_in_first_concepts": len(used),
            "selection_trace": prefix,
        },
    }


def sheller_evidence(result: Content) -> Content:
    if "approved" in result:
        feedback = result.get("feedback")
        return {
            "explanation": feedback
            or "The critic recognized a provision for each requested review criterion.",
            "evidence": {
                k: result[k]
                for k in (
                    "approved",
                    "criteria",
                    "revision_goals",
                    "evidence_status",
                    "unassessed",
                    "concept",
                )
                if k in result
            },
        }
    return {
        "explanation": "The proposer selected the following mechanisms and provisions. Ask for a review to check them against the design criteria.",
        "evidence": result,
    }


def truss_evidence(result: Content) -> Content:
    if "evaluated" not in result:
        return {
            "explanation": result.get(
                "message",
                result.get(
                    "reason", "The agent has not returned a structural comparison."
                ),
            )
        }
    objective = result["objective"]
    if result.get("status") == "no feasible completion":
        sentence = (
            "No evaluated layout on these joints satisfied all the requested bounds."
        )
        affordable = result.get("best_fos_within_mass_limit")
        qualifying = result.get("least_mass_kg_meeting_fos_floor")
        if affordable is not None:
            sentence += (
                f" Within the mass limit the best safety factor was {affordable:.3f}."
            )
        if qualifying is not None:
            sentence += f" The lightest layout satisfying the safety floor weighed {qualifying:.2f} kg."
    elif objective == "feasibility":
        sentence = "The solver found a layout that meets the requested bounds. The displayed example has the lowest mass among the qualifying layouts."
    else:
        sentence = f"The {objective} objective selected a layout with {len(result['members'])} members from the designs that met the bounds."
    evidence = {
        key: result[key]
        for key in (
            "objective",
            "joint_count",
            "span_m",
            "applied_vertical_load_n",
            "status",
            "strict_mass_cap",
            "strict_fos_floor",
            "best_fos_within_mass_limit",
            "least_mass_kg_meeting_fos_floor",
            "min_fos",
            "max_mass_kg",
            "evaluated",
            "members",
            "mass_kg",
            "factor_of_safety",
            "max_deflection_mm",
        )
        if key in result
    }
    evidence["structurally_feasible_before_requested_bounds"] = result[
        "feasible_layouts"
    ]
    return {"explanation": sentence, "evidence": evidence}
