"""Built-in task rules for the workshop and user-supplied design briefs."""

from __future__ import annotations

import json
import re

from . import brainstorm, peanut, truss
from .bot import Content, Rule, Turn
from .brainstorm import DesignBrief, generate_concepts
from .concept_edits import REFERENCE, ConceptEdit, read_edit
from .critique import (
    CRITIC,
    FEEDBACK_HEADER,
    PROPOSAL_HEADER,
    PROPOSER,
    critique,
    propose,
)
from .evidence import (
    answer_jar_question,
    brainstorm_evidence,
    jar_question,
    sheller_evidence,
    truss_evidence,
)
from .truss_questions import answer_truss_question, truss_question
from .functions_catalog import OWN_CHART_REQUEST, match_functions
from .laptop import CHOOSE, LAPTOP_TASK, LaptopPolicy


def _matches(expression: str):
    pattern = re.compile(expression, re.I)
    return lambda prompt: bool(pattern.search(prompt))


_chart_line = re.compile(r"^([^:\n|]{1,80}):[ \t]*(.*\|.*)$", re.M)
_ideation = _matches(
    r"\b(brainstorm(?:ing)?|ideate|ideation|(?:suggest|generate|give me|show me) (?:\w+ ){0,3}(?:concepts|ideas|designs|options|alternatives)|"
    r"(?:show|build|make|create|draw) (?:me )?(?:a |the )?(?:function |morphological )?chart)\b"
)
_sheller_action = re.compile(
    r"\b(review|critique|evaluate|assess|check|audit|focus|what.s missing|"
    r"revise|improve|amend|update|rework|apply|propose)\b",
    re.I,
)
_revision_verbs = {"revise", "improve", "amend", "update", "rework", "apply", "propose"}
_new_design = re.compile(
    r"\b(?:brainstorm|design|devise|invent|sketch) (?:an? |my |our |another |new )"
    r"(?!(?:few|couple|dozen|direct|function[ -]first)\b)",
    re.I,
)


def _sheller_role(prompt: str):
    for verb in _sheller_action.finditer(prompt):
        # A previous critique is evidence for a revision, not a second review request.
        if re.search(
            r"\b(?:the|your|prior|previous|last|that|this)\s+$",
            prompt[: verb.start()],
            re.I,
        ):
            continue
        return "propose" if verb.group().casefold() in _revision_verbs else "critic"
    return "critic" if re.search(r"\bcritic\b", prompt, re.I) else "propose"


def _brainstorm_edit(prompt: str) -> bool:
    if REFERENCE.search(prompt) and not re.search(r"^brief:", prompt, re.I | re.M):
        return True
    # A newly named design brief starts its own conversation scope.
    if _new_design.search(prompt) or (_ideation(prompt) and match_functions(prompt)):
        return False
    if re.search(
        r"^brief:|\b(?:ideas?|concepts?|designs?|solutions?|options?|alternatives?|ways) (?:for|to) "
        r"(?!(?:it|that|this|the same|those|these)\b)",
        prompt,
        re.I | re.M,
    ):
        return False
    return brainstorm.is_follow_up(prompt)


def _chart_edit(prompt: str) -> bool:
    if re.search(r"^brief:", prompt, re.I | re.M):
        return False
    if _chart_line.search(prompt):
        return not any(
            _ideation(line) for line in prompt.splitlines() if "|" not in line
        )
    if (
        (match_functions(prompt) or OWN_CHART_REQUEST.search(prompt))
        and not _ideation(prompt)
        and not _new_design.search(prompt)
    ):
        return True
    return _brainstorm_edit(prompt)


def _brainstorm_result(brief: DesignBrief, turn: Turn, prompt: str) -> Content:
    previous = []
    latest = {}
    additional = brainstorm.wants_more(turn.prompt)
    numbered = REFERENCE.search(turn.prompt)
    for message in turn.history:
        if message["role"] != "assistant":
            continue
        try:
            result = json.loads(message["content"])
        except ValueError:
            continue
        if isinstance(result, dict) and result.get("brief") == brief.title:
            rows = result.get("concepts")
            if isinstance(rows, list):
                latest = result
                if additional:
                    previous.extend(row for row in rows if isinstance(row, dict))
    edit = None
    try:
        if numbered:
            edit = read_edit(
                turn.prompt, latest.get("concepts", []), tuple(brief.functions)
            )
            if not additional and edit.variant_of is not None:
                previous = [latest["concepts"][edit.variant_of - 1]]
        elif not _chart_line.search(turn.prompt):
            edit = ConceptEdit.recorded(latest)
        return generate_concepts(brief, prompt, previous=previous, edit=edit)
    except ValueError as error:
        if not turn.history and not numbered:
            raise
        return {"status": "clarification needed", "question": str(error)}


def brainstorm_rule(brief: DesignBrief, *, name: str, topics: tuple[str, ...]) -> Rule:
    """Register another hand-authored function/option chart with the same engine."""
    return Rule(
        name,
        brief.statement,
        topics,
        lambda turn: _brainstorm_result(brief, turn, turn.user_text),
        follow_up=_brainstorm_edit,
        explain=brainstorm_evidence,
    )


def _open_brainstorm(turn: Turn) -> Content:
    """Build a chart from participant input. Later turns can update individual rows."""
    chart: dict[str, list[str]] = {}
    prompts = [m["content"] for m in turn.history if m["role"] == "user"] + [
        turn.prompt
    ]
    # A supplied chart defines its own functions. Prose from earlier turns can
    # establish catalog rows, which the participant can then override by name.
    first_chart = next(
        (i for i, prompt in enumerate(prompts) if _chart_line.search(prompt)),
        len(prompts),
    )
    matches = (
        ()
        if OWN_CHART_REQUEST.search("\n".join(prompts[first_chart:]))
        else match_functions("\n".join(prompts[:first_chart]))
    )
    if first_chart == len(prompts) and len(matches) < 2:
        question = "Which functions and mechanism options should the concepts combine?"
        if matches:
            question = f"I recognized “{matches[0].phrase}”. What other job should the device do?"
        return {
            "brief": prompts[0].strip(),
            "question": question,
            "format": "You can supply your own options with a row such as 'Collect water: tray | gutter'.",
        }

    sources: dict[str, dict[str, str]] = {}
    for match in matches:
        chart[match.name] = list(match.options)
        sources[match.name] = {
            "source": "workshop catalog",
            "matched_phrase": match.phrase,
        }
    title = ""
    controls: list[str] = []
    for prompt in prompts:
        supplied: set[str] = set()
        for line in prompt.splitlines():
            line = line.strip()
            row = _chart_line.fullmatch(line)
            if row:
                label, raw = row.groups()
                key = label.strip().casefold()
                if key in supplied:
                    raise ValueError("Give each function one row per message.")
                supplied.add(key)
                name = next((k for k in chart if k.casefold() == key), label.strip())
                chart[name] = [item.strip() for item in raw.split("|")]
                sources[name] = {"source": "participant"}
            elif line.casefold().startswith("brief:"):
                title = line.partition(":")[2].strip()
            elif line:
                # Function evidence such as "Keep leaves out" is part of the
                # brief. A separate "Keep the slotted grate" controls selection.
                control = OWN_CHART_REQUEST.sub(" ", line)
                for match in matches:
                    control = control.replace(match.phrase, " ")
                controls.append(control)
                if not title:
                    title = line
    brief = DesignBrief(
        title or "Your design brief", title or "Combine the supplied options.", chart
    )
    result = _brainstorm_result(
        brief, turn, "\n".join(controls).strip() or "Generate concepts."
    )
    if "question" in result:
        return result
    result["chart"] = {
        name: {"options": options, **sources[name]} for name, options in chart.items()
    }
    return result


def _previous_result(turn: Turn) -> Content | None:
    for message in reversed(turn.history):
        if message["role"] == "assistant":
            try:
                result = json.loads(message["content"])
            except ValueError:
                return None
            return result if isinstance(result, dict) else None
    return None


def _peanut(turn: Turn) -> Content:
    if peanut.BRAINSTORM_SYSTEM in turn.systems:
        return peanut.brainstorm(turn.prompt)
    if peanut.PEANUT_CRITIC in turn.systems or PROPOSAL_HEADER in turn.prompt:
        return peanut.critique_sheller(turn.prompt)
    if peanut.PEANUT_PROPOSER in turn.systems or FEEDBACK_HEADER in turn.prompt:
        return peanut.propose_sheller(turn.prompt)
    role = _sheller_role(turn.prompt)
    return peanut.respond_sheller(
        turn.prompt, role=role, previous=_previous_result(turn)
    )


def _truss_protocol(prompt: str) -> bool:
    return (
        prompt.startswith("Task JSON: ")
        and "\nMemory JSON: " in prompt
        and ("truss.inspect" in prompt or "target_members" in prompt)
    )


def _truss(turn: Turn) -> Content:
    if turn.prompt.startswith("Task JSON: "):
        return truss.truss_action(turn.prompt)
    return truss.truss_reply(turn.prompt, previous=_previous_result(turn))


def workshop_rules() -> tuple[Rule, ...]:
    """Construct the responders shared by the Python and loopback interfaces."""
    laptop = LaptopPolicy()

    def laptop_response(turn: Turn) -> Content:
        if CRITIC in turn.systems or PROPOSAL_HEADER in turn.prompt:
            return critique(laptop, turn.prompt)
        if PROPOSER in turn.systems or FEEDBACK_HEADER in turn.prompt:
            return dict(propose(laptop, turn.prompt))
        prompt = turn.user_text
        # The original packaged study explicitly asks for the JSON catalog schema.
        # Direct chat exposes that same output without making users name the format.
        if "json" not in prompt.casefold():
            prompt = "Choose a student laptop configuration as JSON. " + prompt
        return dict(laptop.complete(prompt))

    return (
        Rule(
            "jar-opener",
            brainstorm.JAR_OPENER.statement,
            (
                "jar opener",
                "jar openers",
                "jar lid",
                "jar lids",
                "open jars",
                "open a jar",
                "opening jars",
                "opening a jar",
                "open food jars",
                "open screw top jars",
                "open screw top containers",
                "screw top food jar",
                "opening glass jars",
                "unscrew jar lids",
                "jar opening",
                "lidded containers with one hand",
                "open the jar",
                "lidded container opening",
                "one handed container opener",
            ),
            lambda turn: _brainstorm_result(
                brainstorm.JAR_OPENER, turn, turn.user_text
            ),
            systems=(brainstorm.BRAINSTORM_SYSTEM,),
            follow_up=_brainstorm_edit,
            explain=brainstorm_evidence,
            is_question=jar_question,
            answer_question=answer_jar_question,
        ),
        Rule(
            "peanut-sheller",
            "Propose, revise, or review a tabletop peanut sheller.",
            (
                "peanut sheller",
                "peanut shellers",
                "shell peanuts",
                "shelling peanuts",
                "peanut shelling",
                "groundnut sheller",
                "groundnut shellers",
            ),
            _peanut,
            explain=sheller_evidence,
            is_question=peanut.review_question,
            answer_question=peanut.answer_review_question,
            systems=(
                peanut.PEANUT_PROPOSER,
                peanut.PEANUT_CRITIC,
                peanut.BRAINSTORM_SYSTEM,
            ),
            follow_up=_matches(
                r"\b(review|critique|assess|check|evaluate|audit|focus|revise|improve|amend|update|rework|apply|cleanout|cleaning access|rinse|wash|"
                r"kernel protection|whole kernels|feed control)\b"
            ),
        ),
        Rule(
            "planar-truss",
            "Choose a truss topology for a structural objective.",
            ("truss", "trusses"),
            _truss,
            explain=truss_evidence,
            is_question=truss_question,
            answer_question=answer_truss_question,
            systems=(truss.TRUSS_SYSTEM,),
            protocol=_truss_protocol,
            follow_up=_matches(
                r"\b(lightest|lighter|weight|safest|safer|stiffest|stiffer|stiffness|deflection|displacement|mass|safety margin|safety floor|factor of safety|safety factor|fos|cap it|limit it|\d+(?:\.\d+)?\s*(?:kg|kilos?|kilograms?))\b"
            ),
        ),
        Rule(
            "laptop",
            "Select a catalog laptop configuration subject to price, mass, and battery limits.",
            (
                "student laptop",
                "laptop configuration",
                "laptop configurations",
                "catalog laptop",
                "recommend a laptop",
                "choose a laptop",
                "select a laptop",
            ),
            laptop_response,
            systems=(PROPOSER, CRITIC),
            protocol=lambda prompt: bool(
                LAPTOP_TASK.search(prompt)
                and CHOOSE.search(prompt)
                and re.search(r"\bjson\b", prompt, re.I)
            ),
            follow_up=_matches(
                r"(?:\$\s*\d|\b(?:battery life|weighs? at most|maximum weight)\b)"
            ),
        ),
        Rule(
            "morphology",
            "Brainstorm on another design brief using your own function and option table.",
            (),
            _open_brainstorm,
            protocol=lambda prompt: bool(_chart_line.search(prompt)),
            intent=lambda prompt: (
                _ideation(prompt)
                or (
                    bool(
                        re.search(r"\b(?:design|devise|invent|sketch)\b", prompt, re.I)
                    )
                    and bool(match_functions(prompt))
                )
            ),
            follow_up=_chart_edit,
            explain=brainstorm_evidence,
        ),
    )
