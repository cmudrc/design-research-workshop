"""Answer tradeoff questions from the latest recorded truss comparison."""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

_QUESTION = re.compile(
    r"(?:(?:which|what) (?:of the |of these )?(?:constraints?|bounds?|limits?|requirements?) "
    r"(?:(?:should|could|can|must|would) (?:we|i) (?:relax|change|loosen|adjust|negotiate)|"
    r"(?:is|are) (?:active|binding|limiting|tight|the bottleneck)|"
    r"(?:needs?|has|have) to (?:change|move|be relaxed))|"
    r"how much (?:heavier|more mass|extra mass|additional mass|heavier than the cap) "
    r"(?:would|does|must|could|can|will) (?:it|the truss|the design|we|i) "
    r"(?:have to be|need to be|be|need|allow|add|weigh)|"
    r"how (?:much|far) (?:should|must|would|do|can|could) (?:we|i) (?:have to |need to )?"
    r"(?:relax|raise|increase|reduce|lower|change) (?:the |our |my )?"
    r"(?:mass cap|weight cap|mass limit|weight limit|safety floor|safety factor|factor of safety|limits?)|"
    r"how much (?:slack|margin|room|headroom) (?:is (?:there|left)|do (?:we|i) have)(?: left)?|"
    r"(?:what(?:'s| is)|where(?:'s| is)) (?:the )?(?:binding constraint|bottleneck|trade[ -]?off)|"
    r"why (?:can(?:not|'t) (?:we|it)|doesn't it) (?:meet|satisfy) both(?: limits| bounds| constraints)?)",
    re.I,
)


_LIGHTEST = re.compile(
    r"\b(?:lightest|minimum (?:mass|weight)|least (?:mass|weight)|how light)\b"
)
_SAFETY = re.compile(
    r"\b(?:safety (?:floor|factor|requirement)|factor of safety|fos)\b"
)
_FIXED = re.compile(
    r"\b(?:must|mandatory|fixed|non[ -]?negotiable|keep|keeping|maintain|preserve|still meet)\b"
)
_COMPARE = re.compile(
    r"\b(?:overall|unconstrained|without (?:the |a )?(?:safety|floor)|ignoring the safety)\b"
)
_LAYOUT = r"(?:it|this|that|(?:the|this|that) (?:(?:same|selected|chosen|current) )?(?:one|truss|layout|design))"
_METRIC = r"(?:(?:maximum |peak )?(?:deflection|displacement)|safety factor|factor of safety|fos|weight|mass)"
_RECORDED_METRIC = re.compile(
    rf"(?:(?:what(?:'s| is| was)|tell me|show me) (?:its |the )?{_METRIC}(?: (?:of|for|on) {_LAYOUT})?|"
    rf"what {_METRIC} (?:does|did) {_LAYOUT} (?:have|achieve)|"
    rf"how (?:much|far) (?:does|did|would) {_LAYOUT} (?:deflect|bend|weigh)(?: under (?:the |this |that )?load)?|"
    rf"how (?:heavy|safe) (?:is|was) {_LAYOUT})"
)


def _question_kind(prompt: str) -> str | None:
    text = (
        " ".join(prompt.lower().replace("’", "'").split())
        .strip(".?! ")
        .removeprefix("please ")
    )
    if _QUESTION.fullmatch(text):
        return "bounds"
    if _RECORDED_METRIC.fullmatch(text):
        return "metrics"
    if _LIGHTEST.search(text) and not re.search(
        r"\d|\b(?:span|support|material|load|geometry)\b", text
    ):
        if _SAFETY.search(text) and _FIXED.search(text):
            return "fixed floor"
        if _COMPARE.search(text) and re.search(
            r"\b(?:what|how|compare|versus|trade[ -]?off)\b", text
        ):
            return "compare"
    return None


def truss_question(prompt: str) -> bool:
    """Match requests for evidence, keeping edits such as new bounds out of this path."""
    return _question_kind(prompt) is not None


def _layout_summary(layout: dict) -> str:
    return (
        f"weighs {layout['mass_kg']:.2f} kg with a safety factor of {layout['factor_of_safety']:.3f} "
        f"and a peak deflection of {layout['max_deflection_mm']:.3f} mm"
    )


def _compare_lightest(result: dict, evidence: dict) -> dict:
    reference = result.get("lightest_overall")
    if not reference or "mass_kg" not in result:
        return {
            "question": "Run a feasible truss comparison first to record the chosen and lightest layouts."
        }
    saving = result["mass_kg"] - reference["mass_kg"]
    change = reference["factor_of_safety"] - result["factor_of_safety"]
    floor = result["min_fos"]
    qualifies = (
        reference["factor_of_safety"] > floor
        if result.get("strict_fos_floor")
        else reference["factor_of_safety"] >= floor
    )
    evidence.update(
        lightest_overall=reference,
        mass_saving_kg=saving,
        safety_factor_change=change,
        meets_safety_floor=qualifies,
    )
    outcome = "meets" if qualifies else "misses"
    explanation = (
        f"The selected layout {_layout_summary(result)}. "
        f"The lightest overall {_layout_summary(reference)}. "
        f"That saves {saving:.2f} kg and changes the safety factor by {change:+.3f}. "
        f"It {outcome} the requested safety floor of {floor:g}."
    )
    return {"explanation": explanation, "evidence": evidence}


def _threshold(value: float, places: int, *, above: bool, strict: bool) -> float:
    """Round toward feasibility, moving one more display step if equality fails."""
    actual = Decimal(str(value))
    step = Decimal(1).scaleb(-places)
    rounded = actual.quantize(step, rounding=ROUND_CEILING if above else ROUND_FLOOR)
    if strict and rounded == actual:
        rounded += step if above else -step
    return float(rounded)


def _relaxations(prompt: str, result: dict, evidence: dict) -> list[str]:
    """Show the effect of relaxing one bound while holding the other fixed."""
    cap = result.get("max_mass_kg")
    floor = result["min_fos"]
    mass = result.get("least_mass_kg_meeting_fos_floor")
    fos = result.get("best_fos_within_mass_limit")
    lines = ["No evaluated layout met all the limits on these joints."]
    mass_question = re.search(r"\b(?:heavier|mass|weight)\b", prompt, re.I)
    if cap is None and mass_question:
        return [
            "The brief has no mass cap to compare with. No evaluated layout met the safety floor."
        ]
    if cap is not None and mass is not None:
        suggested = _threshold(
            mass, 2, above=True, strict=result.get("strict_mass_cap", False)
        )
        evidence.update(mass_increase_kg=mass - cap, suggested_max_mass_kg=suggested)
        gap = (
            f"about {mass - cap:.2f} kg above the {cap:g} kg cap"
            if mass != cap
            else "exactly at the excluded mass limit"
        )
        lines.append(
            f"Keeping the safety floor, the lightest qualifying layout weighs {mass:.2f} kg, "
            f"{gap}. Try a mass limit of {suggested:.2f} kg."
        )
    elif mass is None:
        lines.append(
            "Even with the mass cap removed, no layout reached the safety requirement."
        )
    if mass_question:
        return lines
    if fos is not None:
        suggested = _threshold(
            fos, 3, above=False, strict=result.get("strict_fos_floor", False)
        )
        evidence.update(safety_floor_decrease=floor - fos)
        gap = (
            f"about {floor - fos:.3f} below the requested {floor:g}"
            if floor != fos
            else "exactly at the excluded safety floor"
        )
        lines.append(
            f"Keeping the mass cap, the highest safety factor is {fos:.6f}, {gap}."
        )
        if suggested >= 1:
            evidence["suggested_min_fos"] = suggested
            lines.append(
                f"At three decimal places, try a minimum safety factor of {suggested:.3f}."
            )
        else:
            lines.append(
                "The exercise requires a safety factor of at least 1. Allow equality at 1."
            )
    elif cap is not None:
        lines.append(
            "Even at the model's minimum safety factor of 1, no layout met the mass cap."
        )
    return lines


def answer_truss_question(prompt: str, result: dict) -> dict:
    """Describe a recorded infeasibility or the slack of a specific built design."""
    evidence = {
        key: result[key]
        for key in (
            "max_mass_kg",
            "strict_mass_cap",
            "min_fos",
            "strict_fos_floor",
            "mass_kg",
            "factor_of_safety",
            "max_deflection_mm",
            "least_mass_kg_meeting_fos_floor",
            "best_fos_within_mass_limit",
            "evaluated",
            "joint_count",
        )
        if key in result
    }
    kind = _question_kind(prompt)
    if kind == "metrics":
        if {"mass_kg", "factor_of_safety", "max_deflection_mm"} <= result.keys():
            return {
                "explanation": f"The selected layout {_layout_summary(result)}.",
                "evidence": evidence,
            }
        return {
            "explanation": "The last run selected no layout to measure.",
            "evidence": evidence,
        }
    if kind == "compare":
        return _compare_lightest(result, evidence)
    if kind == "fixed floor" and "lightest_meeting_safety_floor" in result:
        qualifying = result["lightest_meeting_safety_floor"]
        if qualifying is None:
            return {
                "explanation": "No evaluated layout met the safety floor, even with the mass cap removed.",
                "evidence": evidence,
            }
        evidence["lightest_meeting_safety_floor"] = qualifying
        explanation = f"Keeping the safety floor of {result['min_fos']:g}, the lightest qualifying layout {_layout_summary(qualifying)}."
        if result.get("status") == "no feasible completion":
            explanation += (
                f" It falls outside the original {result['max_mass_kg']:g} kg limit."
            )
        return {"explanation": explanation, "evidence": evidence}
    if (
        result.get("status") == "no feasible completion"
        and "least_mass_kg_meeting_fos_floor" in result
        and "min_fos" in result
    ):
        lines = _relaxations(prompt, result, evidence)
    elif {"min_fos", "mass_kg", "factor_of_safety"} <= result.keys():
        lines = ["The selected layout meets the requested bounds."]
        cap = result.get("max_mass_kg")
        if cap is None:
            lines.append("The brief has no mass cap.")
        else:
            gap = cap - result["mass_kg"]
            evidence["mass_slack_kg"] = gap
            lines.append(
                "The mass cap is binding."
                if gap == 0
                else f"Mass is {gap:.5g} kg below the cap."
            )
        gap = result["factor_of_safety"] - result["min_fos"]
        evidence["safety_slack"] = gap
        lines.append(
            "The safety floor is binding."
            if gap == 0
            else f"The safety factor is {gap:.5g} above the floor."
        )
    else:
        return {
            "question": "Run a truss comparison first so I can check the recorded limits."
        }
    return {"explanation": " ".join(lines), "evidence": evidence}
