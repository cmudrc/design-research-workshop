"""Interpret edits to a numbered concept in a recorded brainstorm batch."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "twenty-first twenty-second twenty-third twenty-fourth"
).split()
_ORDINAL = "|".join(_ORDINALS).replace("-", "[ -]")
REFERENCE = re.compile(
    rf"\b(?:(?:idea|concept)\s*#?([0-9]{{1,6}})|"
    rf"(?:the )?({_ORDINAL}|[0-9]{{1,6}}(?:st|nd|rd|th)) "
    rf"(?:one|idea|concept|design|option)|"
    rf"the ({_ORDINAL})(?=\s*(?:[.,?!]|$|\b(?:for|and|with|to|versus|vs|from|on|in)\b)))"
    rf"\b(?:['’]s)?",
    re.I,
)


def idea_numbers(prompt: str) -> tuple[int, ...]:
    """Read one-based idea numbers in order, including 'the second one' and 'the third'."""
    numbers = []
    for match in REFERENCE.finditer(prompt):
        token = match[match.lastindex].casefold().replace(" ", "-")
        digits = re.match(r"[0-9]+", token)
        numbers.append(int(digits[0]) if digits else _ORDINALS.index(token) + 1)
    return tuple(numbers)


_COMBINE = re.compile(
    rf"(?:please )?(?:combine|mix|pair|take) (?P<first>.+?) from {REFERENCE.pattern} "
    rf"(?:with|and) (?P<second>.+?) from {REFERENCE.pattern}[.!?]?",
    re.I,
)
_INSTRUCTION = re.compile(
    r"\b(?P<keep>keep(?:ing)?|retain(?:ing)?|preserve|lock|freeze)\b|"
    r"\b(?:chang(?:e|ing)|vary(?:ing)?|swap(?: out)?|replace|different)\b",
    re.I,
)
_FILLER = re.compile(
    r"\b(?:the|a|an|its|it|only|just|how|way|to|mechanism|for|of|in|on|from|"
    r"and|but|try|please|instead|same|this|that|part|piece|component|which)\b"
)


def _tokens(text: str) -> set[str]:
    text = _FILLER.sub("", text.casefold())
    text = re.sub(r"\b(?:grabs?|grips?|gripping|grasps?|clutches)\b", "grip", text)
    text = re.sub(r"\b(?:turns?|turning|twists?|rotates?)\b", "turn", text)
    text = re.sub(r"\b(?:holds?|holding|steadies)\b", "hold", text)
    return set(re.findall(r"\w+", text))


def _function(label: str, functions: Sequence[str]) -> str:
    # Permit "lid grip" for "Grip the lid" or a unique short name like "turn".
    words = _tokens(label)
    exact = [name for name in functions if words == _tokens(name)]
    matches = exact or [name for name in functions if words <= _tokens(name)]
    if not words or len(matches) != 1:
        raise ValueError(
            f"Which function should I edit? Choose from {', '.join(functions)}."
        )
    return matches[0]


@dataclass(frozen=True)
class ConceptEdit:
    kept: dict[str, str]
    varied: dict[str, str]
    variant_of: int | None = None
    combined_from: dict[str, int] | None = None

    @classmethod
    def recorded(cls, result: dict) -> ConceptEdit | None:
        """Carry an edit across later requests for more ideas or named options."""
        if not isinstance(result.get("kept"), dict) or not isinstance(
            result.get("varied"), dict
        ):
            return None
        return cls(
            result["kept"],
            result["varied"],
            result.get("variant_of"),
            result.get("combined_from"),
        )

    def restrict(self, chart: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
        """Intersect the requested edit with explicit mechanism constraints."""
        choices = {}
        for function, options in chart.items():
            choices[function] = [
                option
                for option in options
                if self.kept.get(function, option) == option
                and self.varied.get(function) != option
            ]
            if not choices[function]:
                raise ValueError(
                    f"The current options leave no matching choice for {function}. Change the constraint or pick another function."
                )
        return choices


def read_edit(
    prompt: str, rows: Sequence[Mapping[str, str]], functions: Sequence[str]
) -> ConceptEdit:
    """Resolve numbers in this batch only. A named change leaves other functions fixed."""
    references = idea_numbers(prompt)
    if not rows:
        raise ValueError("Generate a batch of concepts before editing a numbered idea.")
    for number in references:
        if not 1 <= number <= len(rows):
            raise ValueError(
                f"Choose an idea number from 1 to {len(rows)} in the latest batch."
            )
        row = rows[number - 1]
        if not isinstance(row, Mapping) or row.keys() != set(functions):
            raise ValueError("Choose an idea from the current chart.")
    if combined := _COMBINE.fullmatch(" ".join(prompt.split())):
        left = _function(combined["first"], functions)
        right = _function(combined["second"], functions)
        if left == right:
            raise ValueError("Choose two different functions to combine.")
        sources = {left: references[0], right: references[1]}
        return ConceptEdit(
            kept={k: rows[n - 1][k] for k, n in sources.items()},
            varied={},
            combined_from=sources,
        )
    if len(references) != 1:
        raise ValueError(
            "Choose one starting idea or combine two functions, each from a numbered idea."
        )
    number = references[0]
    row = rows[number - 1]
    text = REFERENCE.sub(" ", prompt)
    actions = list(_INSTRUCTION.finditer(text))
    keep, vary = set(), set()
    for i, action in enumerate(actions):
        end = actions[i + 1].start() if i + 1 < len(actions) else len(text)
        label = text[action.end() : end]
        label = re.split(
            r"[.!?;]|\b(?:(?:show|give|generate) me|without|no|avoid|exclude)\b",
            label,
            maxsplit=1,
            flags=re.I,
        )[0]
        field = _function(label, functions)
        (keep if action["keep"] else vary).add(field)
    if keep & vary or not (keep or vary) or len(keep) == len(functions):
        raise ValueError(
            f"Which function should change in idea {number}? Choose from {', '.join(functions)}."
        )
    if vary:
        keep = set(functions) - vary
    return ConceptEdit(
        kept={k: row[k] for k in functions if k in keep},
        varied={k: row[k] for k in functions if k in vary},
        variant_of=number,
    )
