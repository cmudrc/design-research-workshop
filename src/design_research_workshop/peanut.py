"""A catalog-based peanut-sheller design task with editable review priorities."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from random import Random
from typing import Literal

from design_research.agents import (
    LLMMessage,
    LLMRequest,
    OpenAICompatibleHTTPLLMClient,
    ProposeCriticPattern,
)

from .critique import FEEDBACK_HEADER, PROPOSAL_HEADER, TASK_HEADER, _split_prompt
from .rubric import ProvisionCriterion, apply_revision_goals, review_provisions

PROBLEM_ID = "ideation_peanut_shelling_fu_cagan_kotovsky_2010"
BRIEF = (
    "Design a non-electric tabletop peanut sheller for a small grower. "
    "Aim to keep kernels intact, use readily available materials, and make "
    "food-contact parts easy to clean."
)
DIRECT = "Generate distinct complete concepts from the brief."
FUNCTION_FIRST = (
    "Think through feeding, cracking, and separating as separate functions. "
    "Combine mechanism options across the functions to create distinct concepts."
)
BRAINSTORM_SYSTEM = (
    "Workshop peanut-sheller brainstorm. Return a JSON object with concepts."
)
PEANUT_PROPOSER = (
    "Workshop peanut-sheller proposer. Return the selected concept as JSON."
)
PEANUT_CRITIC = (
    "Workshop peanut-sheller critic. Apply the ordered criteria given in the task."
)

FEEDERS = ("Hand-fed tray", "Gravity hopper", "Indexed feed wheel")
CRACKERS = ("Hinged lever press", "Hand-cranked rollers", "Sliding rub plates")
SEPARATORS = ("Tilted screen", "Hand-shaken sieve", "Hand-cranked air separator")
PROTECTIONS = {
    "Hinged lever press": "Adjustable stop and a compliant pad to limit compression.",
    "Hand-cranked rollers": "Adjustable roller gap and a compliant roller surface.",
    "Sliding rub plates": "Adjustable plate spacing and a stop to limit travel.",
}
CLEANING = {
    "Tilted screen": "Slide the screen and collection tray out for cleaning.",
    "Hand-shaken sieve": "Unclip the sieve and empty the removable collection tray.",
    "Hand-cranked air separator": "Open the debris cover and remove the chute and tray.",
}
FIXED_PROTECTION = "Fixed clearance with no size adjustment during use."
FIXED_CLEANING = "Fixed separation assembly with access from the outlet."
FIXED_FEED = "The feeder has no specified setting or release interval."
METERING = {
    "Hand-fed tray": "Divide the tray into pockets that each hold one pod.",
    "Gravity hopper": "Fit a sliding gate at the hopper throat to meter pods.",
    "Indexed feed wheel": "Fit a detent so each turn releases one pocket of pods.",
}

# Each criterion names a visible design provision that the critic knows how to recognize.
KERNEL = ProvisionCriterion(
    "Kernel protection",
    "kernel_protection",
    "crack",
    "Specify how the operator can limit compression for different pod sizes.",
    PROTECTIONS,
    {
        "Hinged lever press": (
            "adjustable stop",
            "adjustable press stop",
            "adjustable end stop",
        ),
        "Hand-cranked rollers": (
            "adjustable roller gap",
            "adjustable gap",
            "variable roller gap",
            "roller spacing can be adjusted",
            "gap adjusts to pod size",
        ),
        "Sliding rub plates": ("adjustable plate spacing", "adjustable plate gap"),
    },
    (
        FIXED_PROTECTION,
        "fixed gap",
        "fixed roller gap",
        "fixed clearance",
        "fixed stop",
    ),
)
WASH = ProvisionCriterion(
    "Cleaning access",
    "cleaning_access",
    "separate",
    "Specify access to both the separator and its collection tray.",
    CLEANING,
    {
        "Tilted screen": (
            "removable screen and tray",
            "slide-out screen and tray",
            "screen and tray slide out",
        ),
        "Hand-shaken sieve": (
            "removable sieve and tray",
            "lift-out sieve and tray",
            "sieve and tray lift out",
        ),
        "Hand-cranked air separator": ("removable chute and tray",),
    },
    (
        FIXED_CLEANING,
        "fixed separation assembly",
        "fixed sieve and tray",
        "sealed debris cover",
    ),
)
FEED = ProvisionCriterion(
    "Feed control",
    "feed_control",
    "feed",
    "Specify how the operator can meter pods entering the cracking mechanism.",
    METERING,
    {
        "Hand-fed tray": ("one-pod pockets",),
        "Gravity hopper": (
            "sliding feed gate",
            "adjustable hopper gate",
            "metering gate",
        ),
        "Indexed feed wheel": ("indexed detent", "one-pod detent"),
    },
    (FIXED_FEED, "unmetered feed", "uncontrolled feed", "fixed feed rate"),
)
REVIEW_CRITERIA = {item.label.casefold(): item for item in (KERNEL, WASH, FEED)}
DEFAULT_CRITERIA = ("kernel protection", "cleaning access")
GOALS_HEADER = "\n\nRevision goals:\n"


@dataclass(frozen=True, slots=True)
class ShellerConcept:
    """Three chosen mechanisms and the design provisions currently specified for each."""

    feed: str
    crack: str
    separate: str
    kernel_protection: str = FIXED_PROTECTION
    cleaning_access: str = FIXED_CLEANING
    feed_control: str = FIXED_FEED

    def __post_init__(self) -> None:
        if (
            self.feed not in FEEDERS
            or self.crack not in CRACKERS
            or self.separate not in SEPARATORS
        ):
            raise ValueError(
                "Choose feeding, cracking, and separating mechanisms from the workshop catalog."
            )
        for value in (self.kernel_protection, self.cleaning_access, self.feed_control):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Describe each provision with a nonempty string.")


DEFAULT_CONCEPT = ShellerConcept(
    "Gravity hopper", "Hand-cranked rollers", "Hand-shaken sieve"
)


def run_brainstorm(
    client: OpenAICompatibleHTTPLLMClient,
    framing: str,
    *,
    count: int = 6,
    seed: int = 7,
) -> list[ShellerConcept]:
    """Submit the workshop brief and one framing through the Agents client."""
    prompt = f"{BRIEF}\n\n{framing}\n\nConcept count: {count}\nSeed: {seed}"
    response = client.generate(
        LLMRequest(
            messages=(
                LLMMessage(role="system", content=BRAINSTORM_SYSTEM),
                LLMMessage(role="user", content=prompt),
            )
        )
    )
    return [
        ShellerConcept(**concept) for concept in json.loads(response.text)["concepts"]
    ]


def brainstorm(prompt: str) -> dict[str, object]:
    """Rank the same catalog by simplicity or by coverage after a function-first cue."""
    count_match = re.search(r"^Concept count: (\d+)$", prompt, re.MULTILINE)
    seed_match = re.search(r"^Seed: (-?\d+)$", prompt, re.MULTILINE)
    if not count_match or not seed_match or not 1 <= int(count_match[1]) <= 12:
        raise ValueError("Choose a concept count from 1 to 12 and an integer seed.")
    count, seed = int(count_match[1]), int(seed_match[1])
    candidates = list(product(FEEDERS, CRACKERS, SEPARATORS))
    Random(seed).shuffle(candidates)
    # Catalog order moves from fewer to more moving parts or adjustments.
    candidates.sort(
        key=lambda combo: sum(
            axis.index(item)
            for axis, item in zip((FEEDERS, CRACKERS, SEPARATORS), combo, strict=True)
        )
    )
    chosen = []
    if re.search(r"\b(functions?|function-first)\b", prompt, re.IGNORECASE):
        seen: set[str] = set()
        for _ in range(count):
            next_combo = max(candidates, key=lambda combo: len(set(combo) - seen))
            candidates.remove(next_combo)
            chosen.append(next_combo)
            seen.update(next_combo)
    else:
        chosen = candidates[:count]
    return {"concepts": [asdict(ShellerConcept(*combo)) for combo in chosen]}


def sheller_pattern(
    client: OpenAICompatibleHTTPLLMClient, *, max_iterations: int = 2
) -> ProposeCriticPattern:
    """Use the public proposal and critique loop with workshop-specific rules."""
    return ProposeCriticPattern(
        llm_client=client,
        max_iterations=max_iterations,
        proposer_system_prompt=PEANUT_PROPOSER,
        critic_system_prompt=PEANUT_CRITIC,
        proposer_user_prompt_template=(
            f"{TASK_HEADER}$task_prompt{FEEDBACK_HEADER}$prior_feedback"
            f"{GOALS_HEADER}$revision_goals_json"
        ),
        critic_user_prompt_template=f"{TASK_HEADER}$task_prompt{PROPOSAL_HEADER}$proposal",
    )


def _review_order(
    names: Sequence[str], priority: str | None
) -> list[ProvisionCriterion]:
    if (
        isinstance(names, str)
        or not isinstance(names, Sequence)
        or not names
        or any(
            not isinstance(name, str) or name not in REVIEW_CRITERIA for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            f"Choose distinct review criteria from {', '.join(REVIEW_CRITERIA)}."
        )
    if priority is not None and priority not in names:
        raise ValueError(
            "The first review priority must be among the selected criteria."
        )
    order = (
        [priority, *(name for name in names if name != priority)] if priority else names
    )
    return [REVIEW_CRITERIA[name] for name in order]


def sheller_task(
    concept: ShellerConcept,
    priority: str | None = None,
    *,
    criteria: Sequence[str] = DEFAULT_CRITERIA,
    changes_per_revision: int | None = None,
) -> str:
    """Serialize a starting concept, an ordered rubric, and the change budget for each round."""
    ordered = _review_order(criteria, priority)
    budget = len(ordered) if changes_per_revision is None else changes_per_revision
    if type(budget) is not int or budget < 1:
        raise ValueError("Use a positive integer change budget.")
    return json.dumps(
        {
            "brief": BRIEF,
            "concept": asdict(concept),
            "priority": ordered[0].label.casefold(),
            "criteria": [item.label.casefold() for item in ordered],
            "changes_per_revision": budget,
        }
    )


def _task_settings(
    task_text: str,
) -> tuple[ShellerConcept, list[ProvisionCriterion], int]:
    task = json.loads(task_text)
    seed = ShellerConcept(**task["concept"])
    criteria = _review_order(
        task.get("criteria", DEFAULT_CRITERIA), task.get("priority")
    )
    return seed, criteria, task.get("changes_per_revision", len(criteria))


def propose_sheller(prompt: str) -> dict[str, object]:
    task, feedback = _split_prompt(prompt, FEEDBACK_HEADER)
    seed, criteria, _ = _task_settings(task)
    text, separator, serialized = feedback.partition(GOALS_HEADER)
    if separator:
        goals = json.loads(serialized)
        if not isinstance(goals, list) or any(
            not isinstance(goal, str) for goal in goals
        ):
            raise ValueError("Use a JSON list of revision goals.")
    else:
        # The original workshop template passed the critic's feedback text alone.
        base = asdict(seed)
        goals = [
            f"Change {item.label}: {item.repairs[base[item.mechanism_field]]}"
            for item in criteria
            if item.label.casefold() in text.casefold()
        ]
    return apply_revision_goals(asdict(seed), criteria, goals)


def critique_sheller(prompt: str) -> dict[str, object]:
    task, proposal = _split_prompt(prompt, PROPOSAL_HEADER)
    _, criteria, budget = _task_settings(task)
    concept = ShellerConcept(**json.loads(proposal))
    return review_provisions(asdict(concept), criteria, changes_per_revision=budget)


_MECHANISMS = {
    "feed": {
        FEEDERS[0]: ("hand fed tray", "feed tray"),
        FEEDERS[1]: ("hopper",),
        FEEDERS[2]: ("indexed wheel", "feed wheel"),
    },
    "crack": {
        CRACKERS[0]: ("lever press", "hinged press"),
        CRACKERS[1]: ("roller", "rollers"),
        CRACKERS[2]: ("rub plates", "rubbing plates"),
    },
    "separate": {
        SEPARATORS[0]: ("screen",),
        SEPARATORS[1]: ("sieve",),
        SEPARATORS[2]: ("air separator", "winnower"),
    },
}
_FOCUS_WORDS = {
    "kernel protection": (
        "kernel protection",
        "protect kernels",
        "protects kernels",
        "keeps kernels intact",
        "protect the kernels",
        "whole kernels",
        "intact kernels",
        "kernels intact",
        "kernel damage",
        "kernel breakage",
        "kernels whole",
        "peanuts whole",
        "nuts whole",
        "whole peanuts",
        "peanuts intact",
        "broken kernels",
        "broken peanuts",
        "come out in pieces",
        "reduce breakage",
    ),
    "cleaning access": (
        "cleaning",
        "cleaning access",
        "clean",
        "wash",
        "wash out",
        "rinse",
        "rinse out",
        "cleanout",
        "clean out",
        "cleanability",
        "easy to clean",
        "washdown",
        "washability",
        "cleanliness",
        "cleanup",
        "wash down",
    ),
    "feed control": (
        "feed control",
        "controlled feeding",
        "meter pods",
        "metering",
        "pod flow",
        "feed rate",
        "flow of pods",
        "too many pods",
        "lot of pods",
        "pods at once",
        "bog down",
        "bogs down",
        "rollers jam",
        "rollers stall",
        "overfeeding",
        "overloading",
        "overload",
    ),
}


def _words(text: str) -> str:
    expanded = (
        text.casefold()
        .replace("’", "'")
        .replace("n't", " not")
        .replace("cannot", "can not")
    )
    return " " + " ".join(re.findall(r"[a-z0-9]+", expanded)) + " "


def _first_mention(words: str, phrases: Sequence[str]) -> int:
    positions = [words.find(_words(phrase)) for phrase in phrases]
    return min((i for i in positions if i >= 0), default=-1)


_CRITERION_ALIASES = {
    phrase: name for name, phrases in _FOCUS_WORDS.items() for phrase in phrases
}
_FOCUS_PATTERNS = {
    name: re.compile(r"\b(?:" + "|".join(sorted(cues, key=len, reverse=True)) + r")\b")
    for name, cues in _FOCUS_WORDS.items()
}
_LIMIT = re.compile(r"(?<!not )\b(?:only|just|solely|exclusively)\b", re.I)
_SCOPE_ACTION = re.compile(
    r"\b(?:review|check|assess|evaluate|audit|critique|revise|improve|focus)\b",
    re.I,
)
_REVIEW_OBJECT = re.compile(
    r"^\s*(?:(?:my|the|this|our|that|a)\s+)?"
    r"(?:it|this|that|(?:peanut )?sheller|design|proposal|concept)[, ]+"
    r"(?:(?:but )?(?:only|just|solely|exclusively) )?(?:for|on)\s+",
    re.I,
)


def _limited_scope(
    prompt: str, *, reviewing: bool, requested_choice: bool = False
) -> tuple[str, str] | None:
    """Isolate a restricted review request from descriptions of the concept."""
    for sentence in re.finditer(r"[^.;!?\n]+", prompt):
        text = sentence[0]
        action = _SCOPE_ACTION.search(text)
        limit = _LIMIT.search(text)
        if not limit and not (action and requested_choice):
            continue
        if not action and (
            not reviewing
            or (text[: limit.start()].strip() and text[limit.end() :].strip())
        ):
            continue
        start = action.end() if action else 0
        obj = _REVIEW_OBJECT.match(text[start:])
        if obj:
            start += obj.end()
        scope = _LIMIT.sub("", text[start:]).strip(" ,")
        # A budget limits the number of changes, not the set of criteria.
        if scope.casefold() in {"it", "this", "the design"} or re.fullmatch(
            r"(?:it )?(?:with )?(?:one|1) change", scope, re.I
        ):
            continue
        context = prompt[: sentence.start() + start] + prompt[sentence.end() :]
        return scope, context
    return None


def _limited_criteria(scope: str) -> tuple[list[str], list[str]]:
    """Match complete requested checks. An unfamiliar qualifier requires a choice."""
    names, unknown = [], []
    excluded = set()
    for part in re.split(
        r"\s*(?:,|&|\b(?:and|plus|as well as|but)\b)\s*", scope, flags=re.I
    ):
        words = _words(part).strip()
        if re.fullmatch(
            r"(?:with )?(?:one|1) change(?: per (?:round|revision))?", words
        ):
            continue
        if not words:
            continue
        negative = re.match(
            r"(?:not|skip|omit|exclude|ignore|without|do not (?:review|check)) (?:the )?",
            words,
        )
        if negative:
            excluded.add(_CRITERION_ALIASES.get(words[negative.end() :]))
            continue
        descriptor = re.sub(
            r"^(?:for |its |the |on |both |also )*(?:how easy (?:it|the sheller) (?:will be|is) to |"
            r"how (?:well|easily) (?:it|the sheller) |whether (?:it|the sheller) |ease of )?"
            r"(?:the |its )?",
            "",
            words,
        )
        descriptor = re.sub(
            r" (?:after use|after each use|afterwards|please)$", "", descriptor
        )
        name = _CRITERION_ALIASES.get(descriptor)
        if name:
            if name not in names:
                names.append(name)
        else:
            unknown.append(words)
    return [name for name in names if name not in excluded], unknown


_REVIEW_QUESTION = re.compile(
    r"(?:why (?:did (?:you|the critic) (?:flag|reject|question|accept|approve|prioritize)"
    r"|(?:was|is) .+ (?:flagged|rejected|missing|unrecognized|accepted|approved))"
    r"|what (?:do|did) (?:you|the critic) think (?:of|about)"
    r"|(?:what|which) (?:evidence|provision|feature) (?:was|is|did))\b"
)
_TRIAL_QUESTION = re.compile(
    r"\b(?:how|what) (?:can|would|should|could|do) (?:we|i|you) "
    r"(?:test|measure|verify|count|record|compare)\b"
)
_ACCESS_QUESTION = re.compile(
    r"(?:where .*\b(?:shells?|bits|chips|debris|residue|fragments?|dust)\b"
    r"|how (?:can|could|would|should|do) (?:we|i|you) .*\b(?:reach|access|get to|clean out)\b"
    r".*\b(?:that|there|it|spot|area|seam|rim|edge|tray|sieve|screen|chute)\b)"
)
_EFFECT_QUESTION = re.compile(
    r"(?:why|how) (?:would|does|will|could) (?:that|this|it|the change) (?:help|work)\b"
)
_DEBRIS_TRAPS = {
    "Tilted screen": "the lower edge where the screen meets its frame",
    "Hand-shaken sieve": "the seam where the sieve mesh meets the rim",
    "Hand-cranked air separator": "the outlet edge of the discharge chute above the tray",
}
_EFFECTS = {
    "kernel protection": "Limiting compression for each pod size could reduce kernel breakage. Check for unshelled pods as well.",
    "cleaning access": "Removable parts expose the edges where shell fragments could collect.",
    "feed control": "Metering limits how many pods reach the {crack} at once. Smaller loads could reduce stalling. Compare jams per equal batch to check.",
}
_TRIALS = {
    "kernel protection": "Use equal batches grouped by pod size. Count whole kernels and unshelled pods per batch at each setting. For the fraction broken, divide the weight of broken kernels by the weight of all recovered kernels.",
    "cleaning access": "Run equal batches through both designs. Time access to the separator and tray, then weigh residue left after the same cleaning procedure.",
    "feed control": "Keep the input batch and operating time fixed. Count pods per interval and record jams to compare the consistency of delivery.",
}


def review_question(prompt: str) -> bool:
    words = _words(prompt).strip()
    return bool(
        _REVIEW_QUESTION.match(words)
        or _TRIAL_QUESTION.search(words)
        or _ACCESS_QUESTION.match(words)
        or _EFFECT_QUESTION.match(words)
    )


def _test_criteria(words: str, trial: re.Match, result: dict) -> list[str]:
    """Use the review only for an implicit subject. Don't substitute it for an unknown test."""
    target = words[trial.end() :].strip()
    target = re.sub(
        r"^(?:it|(?:this|that|the)(?: design| sheller| change)?)\b", "", target
    ).strip()
    if target not in {"", "next", "first"} and not re.match(
        r"to (?:see|tell|decide|find out) which\b", target
    ):
        names, unknown = _limited_criteria(target)
        return [] if unknown else names
    context = words[: trial.start()].strip()
    if re.search(r"\b(?:gaps?|roller spacing|plate spacing|press stops?)\b", context):
        return ["kernel protection"]
    if context not in {"", "please", "so"}:
        requested, _, _ = _review_directives(context)
        return requested
    if result.get("unassessed"):
        return []
    return result.get("criteria") or list(REVIEW_CRITERIA)


def _explain_access(design: dict, *, location: bool) -> dict:
    separator = design["separate"]
    trap = _DEBRIS_TRAPS[separator]
    if location:
        explanation = f"Shell fragments could collect at {trap}. Check for residue there after a batch."
    elif WASH.field in design and WASH.accepts(design):
        explanation = f"The proposal says “{design[WASH.field]}” Check that removal exposes {trap} for brushing."
    else:
        explanation = (
            f"Add a removable mount so a brush can reach {trap}. {CLEANING[separator]}"
        )
    return {
        "explanation": explanation,
        "evidence": {"separator": separator, "cleaning_access": design.get(WASH.field)},
    }


def answer_review_question(prompt: str, result: dict) -> dict:
    """Connect a question to the provisions in the most recent review or proposal."""
    design = result.get("concept", result)
    if not isinstance(design, dict) or any(
        design.get(field) not in choices for field, choices in _MECHANISMS.items()
    ):
        return {"question": "Which sheller design should we review first?"}
    words = _words(prompt)
    requested, _, _ = _review_directives(words)
    words = words.strip()
    reviewed = result.get("criteria", [])
    if trial := _TRIAL_QUESTION.search(words):
        criteria = _test_criteria(words, trial, result)
        trials = {name: _TRIALS[name] for name in criteria if name in _TRIALS}
        if not trials:
            return {
                "question": "I can suggest tests for kernel protection, cleaning access or feed control. Which would you like to test?",
                "available_criteria": list(REVIEW_CRITERIA),
            }
        return {
            "explanation": " ".join(trials.values()),
            "evidence": {
                "proposed_tests": trials,
                "provisions": {
                    name: design.get(REVIEW_CRITERIA[name].field) for name in trials
                },
            },
        }
    if _ACCESS_QUESTION.match(words):
        return _explain_access(design, location=words.startswith("where "))
    if _EFFECT_QUESTION.match(words):
        accepted = [
            name
            for name, item in REVIEW_CRITERIA.items()
            if item.field in design and item.accepts(design)
        ]
        focus = requested or reviewed or accepted
        if len(focus) != 1 or focus[0] not in accepted:
            return {"question": "Which change to the sheller do you mean?"}
        name = focus[0]
        item = REVIEW_CRITERIA[name]
        explanation = _EFFECTS[name].format(crack=design["crack"].lower())
        return {
            "explanation": f"{design[item.field]} {explanation}",
            "evidence": {
                key: design[key] for key in (item.mechanism_field, item.field)
            },
        }
    if not reviewed:
        return {
            "question": result.get("question")
            or "Which criterion should the critic review first?"
        }
    if " think " in words and not requested:
        return {"question": "Which review criterion should I explain?"}
    criteria = requested or reviewed
    records = {}
    reasons = []
    for name in criteria:
        if name not in REVIEW_CRITERIA:
            continue
        rule = REVIEW_CRITERIA[name]
        status = result.get("evidence_status", {}).get(rule.label)
        if name not in reviewed or status is None:
            reasons.append(
                f"The last review covered {', '.join(reviewed)}. Ask for a review of {name} to check it."
            )
            continue
        provision = design.get(rule.field)
        records[name] = {"status": status, "provision": provision}
        reasons.append(f"{rule.label} was {status}. The proposal says “{provision}”")
        if status == "missing":
            reasons.append(rule.request)
        elif status == "unrecognized":
            reasons.append(
                "A person needs to judge whether this provision meets the requirement."
            )
    return {
        "explanation": " ".join(reasons),
        "evidence": {"reviewed_provisions": records},
    }


def _unknown_focus(prompt: str) -> list[str]:
    """Identify requested checks outside the three available evidence vocabularies."""
    requested = re.findall(
        r"\b(?:especially|prioriti[sz]e|focus(?:ing)? on|(?:special )?attention to|(?:review|check|assess|evaluate)"
        r"(?:\s+[\w-]+){0,7}\s+for|(?:review|check|assess|evaluate) its)\s+([^.;?!\n]+)",
        prompt,
        re.IGNORECASE,
    )
    if not requested:
        direct = re.fullmatch(
            r"\s*(?:please )?(?:review|assess|check|evaluate)\s+([^.;?!]+)[.!?]?\s*",
            prompt,
            re.IGNORECASE,
        )
        if direct and not re.search(
            r"\b(it|this|that|sheller|concept|design|proposal|roller[s]?|press|sieve)\b",
            direct[1],
            re.IGNORECASE,
        ):
            requested = [direct[1]]
    known = [phrase for phrases in _FOCUS_WORDS.values() for phrase in phrases]
    known.extend(
        evidence
        for criterion in REVIEW_CRITERIA.values()
        for options in criterion.alternatives.values()
        for evidence in options
    )
    unknown = []
    for clause in requested:
        # Some approved provisions include a pair of parts, such as a sieve and tray.
        marked = _words(clause.replace(",", " and ").replace("&", " and "))
        for phrase in sorted(known, key=len, reverse=True):
            marked = marked.replace(_words(phrase), " supported ")
        for part in re.split(r"\b(?:and|plus|as well as)\b", marked):
            name = part.strip().removesuffix(" only").strip()
            if (
                name
                and "supported" not in name
                and not re.search(r"\b(growers?|farmers?|workshop)\b", name)
            ):
                unknown.append(name)
    return unknown


def _described_provision(
    prompt: str, item: ProvisionCriterion, mechanism: str
) -> str | None:
    """Extract a stated feature while distinguishing absence from a proposed improvement."""
    observed = None
    options = (item.repairs[mechanism], *item.alternatives.get(mechanism, ()))
    for clause in re.split(r"[.;!?\n]|\bbut\b", prompt, flags=re.IGNORECASE):
        normalized = _words(clause)
        label = re.escape(item.label.casefold())
        missing = re.search(
            rf"\b(?:no|without|lacks?|missing) (?:any )?{label}\b|\b{label} "
            rf"(?:is |was )?(?:missing|absent)\b",
            normalized,
        )
        if missing or _first_mention(normalized, item.missing_examples) >= 0:
            observed = getattr(DEFAULT_CONCEPT, item.field)
        for evidence in options:
            pos = _first_mention(normalized, (evidence,))
            if pos < 0:
                continue
            before = re.split(r"\band\b", normalized[:pos])[-1]
            after = normalized[pos + len(_words(evidence)) - 1 :]
            negative = re.search(
                r"\b(no|non|not|without|lacks?|lacking|missing)\b", before
            )
            if negative or re.match(r"\s*(?:is |was )?(?:missing|absent)\b", after):
                observed = getattr(DEFAULT_CONCEPT, item.field)
                break
            if re.search(
                r"\b(needs?|want|should|could|would|add|consider|require[sd]?)\b",
                before,
            ):
                continue
            if re.search(r"\b(?:whether|check if|see if|does it|is there)\b", before):
                continue
            if re.search(
                r"\b(?:for|especially|prioriti[sz]e)\s*(?:a|an|the)?\s*$", before
            ):
                continue
            if re.match(
                r"\s*(?:(?:is |was )?(?:needed|desired|requested)|would|should|could|might)\b",
                after,
            ):
                continue
            observed = evidence
            break
    return observed


_MECHANISM_NAMES = {
    _words(alias).strip(): name
    for choices in _MECHANISMS.values()
    for name, aliases in choices.items()
    for alias in (name, *aliases)
}
_NAMED_MECHANISM = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(alias) for alias in sorted(_MECHANISM_NAMES, key=len, reverse=True)
    )
    + r")\b"
)
_DETERMINER = r"\s*(?:(?:a|an|any|the|both)(?: pair of)?\s+)?$"
_EXCLUDE = re.compile(
    r"\b(?:without(?: using)?|instead of|rather than|(?:switch|change) from|avoid|skip|"
    r"omit|exclude|remove|drop|replace|no|not(?: use| using| include| want| have)?|never use)"
    + _DETERMINER
)
_KEEP = re.compile(r"\bnot (?:remove|exclude|drop|replace|avoid)" + _DETERMINER)


def _mechanism_requests(prompt: str) -> tuple[set[str], set[str]]:
    """Track named choices and exclusions, including coordinated and replacement phrases."""
    words = _words(re.sub(r"[.;!?]", " next ", prompt.replace(",", " and ")))
    included, excluded = set(), set()
    prior_end, excluding = 0, False
    for match in _NAMED_MECHANISM.finditer(words):
        prefix = words[: match.start()]
        join = words[prior_end : match.start()]
        if not (
            excluding and re.fullmatch(r"\s*(?:and|or)\s+(?:(?:a|an|the)\s+)?", join)
        ):
            excluding = bool(_EXCLUDE.search(prefix) and not _KEEP.search(prefix))
        name = _MECHANISM_NAMES[match[0]]
        (excluded if excluding else included).add(name)
        prior_end = match.end()
    if included & excluded:
        raise ValueError(
            f"Choose whether to keep or exclude {', '.join(sorted(included & excluded))}."
        )
    return included, excluded


def _concept_from_text(
    prompt: str, seed: ShellerConcept, *, propose: bool
) -> ShellerConcept:
    """Apply selected mechanisms, explicit exclusions, and described provisions."""
    included, excluded = _mechanism_requests(prompt)
    revised = asdict(seed)
    for field, choices in _MECHANISMS.items():
        selected = [name for name in choices if name in included]
        allowed = [name for name in choices if name not in excluded]
        if len(selected) > 1:
            raise ValueError(
                f"Choose one {field} mechanism per sheller concept: {', '.join(selected)}."
            )
        if not allowed:
            raise ValueError(
                f"Allow at least one {field} mechanism from {', '.join(choices)}."
            )
        if selected:
            chosen = selected[0]
        elif revised[field] in allowed:
            continue
        elif propose:
            chosen = allowed[0]
        else:
            raise ValueError(
                f"Which {field} mechanism should the critic review? Choose from {', '.join(allowed)}."
            )
        if revised[field] != chosen:
            revised[field] = chosen
            for item in REVIEW_CRITERIA.values():
                if item.mechanism_field == field:
                    revised[item.field] = getattr(DEFAULT_CONCEPT, item.field)
    for item in REVIEW_CRITERIA.values():
        provision = _described_provision(prompt, item, revised[item.mechanism_field])
        if provision is not None:
            revised[item.field] = provision
    return ShellerConcept(**revised)


def _review_directives(words: str) -> tuple[list[str], list[str], list[str]]:
    """Separate positive review cues, dropped checks, and lower-priority checks."""
    ranked = []
    excluded = []
    later = []
    for name, pattern in _FOCUS_PATTERNS.items():
        match = pattern.search(words)
        if not match:
            continue
        position = match.start()
        before = words[:position].rstrip()
        if re.search(
            r"\b(?:not|instead of|rather than|skip|ignore|omit|exclude|leave out|defer|postpone|put off|do not (?:review|check|assess))\s*(?:the)?$",
            before,
        ) or re.match(r" (?:can wait|for later|until later)\b", words[match.end() :]):
            excluded.append(name)
        elif re.search(
            r"\b(?:do not prioriti[sz]e|deprioriti[sz]e)\s*(?:the)?$", before
        ):
            later.append(name)
        else:
            explicit = re.search(
                r"\b(?:especially|prioriti[sz]e|focus on)\s*(?:the)?$", before
            )
            ranked.append((not explicit, position, name))
    return [name for _, _, name in sorted(ranked)], excluded, later


_EVIDENCE_LABEL = "|".join(re.escape(name) for name in REVIEW_CRITERIA)
_LABELLED_PROVISION = re.compile(
    rf"\b({_EVIDENCE_LABEL})[ \t]*:[ \t]*(.*?)(?=;[ \t]*(?:{_EVIDENCE_LABEL})[ \t]*:|$)",
    re.I | re.M,
)
_PANEL_DESCRIPTION = re.compile(
    r"(?:^|(?<=[.!?;\n]))\s*((?:a|our|the) hinged (?:side )?(?:panel|door|hatch) "
    r"(?:exposes|opens onto|gives access to) (?:the |both )?[^.!?;\n]*(?:separator|sieve|tray)[^.!?;\n]*[.!?]?)",
    re.I,
)
_EVIDENCE_INPUT = "To record a feature in your own words, put one provision on a line beginning with Kernel protection:, Cleaning access:, or Feed control:."


def _written_provisions(prompt: str) -> tuple[str, dict[str, str]]:
    """Preserve participant descriptions as evidence instead of interpreting them as commands."""
    notes = {}

    def capture(match: re.Match) -> str:
        criterion = REVIEW_CRITERIA[match[1].casefold()]
        value = match[2].strip()
        if not value:
            raise ValueError(f"Give a description after {criterion.label}:")
        notes[criterion.field] = value
        return " "

    control = _LABELLED_PROVISION.sub(capture, prompt)
    panel = _PANEL_DESCRIPTION.search(control)
    if panel:
        notes.setdefault(WASH.field, panel[1].strip())
        control = control[: panel.start()] + " " + control[panel.end() :]
    return control, notes


def respond_sheller(
    prompt: str,
    *,
    role: Literal["propose", "critic"],
    previous: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Respond to a short natural-language request using the same catalog and rubric as the loop.

    Pass the prior proposal or review payload to resolve references to the current design.
    """
    context = previous or {}
    record = context.get("concept", context)
    if isinstance(record, Mapping) and {"feed", "crack", "separate"} <= record.keys():
        seed = ShellerConcept(
            **{key: record[key] for key in asdict(DEFAULT_CONCEPT) if key in record}
        )
    else:
        seed = DEFAULT_CONCEPT
    prompt, written = _written_provisions(prompt)
    awaiting_scope = "question" in context and "available_criteria" in context
    limited = _limited_scope(prompt, reviewing=role == "critic" or awaiting_scope)
    if awaiting_scope and limited is None:
        # A bare criterion answers the critic's question. A request to apply an
        # unresolved review has no agreed revision goals.
        choice = _words(prompt).strip()
        chosen = _CRITERION_ALIASES.get(choice.removesuffix(" please"))
        if chosen:
            limited = (chosen, "")
            role = "critic"
        elif role == "propose" or re.fullmatch(
            r"(?:please )?(?:review|assess|check|evaluate|audit)(?: (?:it|that|this|again))*",
            choice,
        ):
            return dict(context)
        else:
            limited = _limited_scope(prompt, reviewing=True, requested_choice=True)
    design_text = limited[1] if limited else prompt
    concept = {
        **asdict(_concept_from_text(design_text, seed, propose=role == "propose")),
        **written,
    }
    words = _words(prompt)
    excluded = []
    if limited:
        mentioned, unknown = _limited_criteria(limited[0])
        names = mentioned
    else:
        mentioned, excluded, later = _review_directives(words)
        prior_criteria = context.get("criteria") or DEFAULT_CRITERIA
        unknown = _unknown_focus(prompt)
        names = list(
            dict.fromkeys(
                [
                    *mentioned,
                    *(
                        name
                        for name in prior_criteria
                        if name not in excluded and name not in later
                    ),
                    *later,
                ]
            )
        )
    budget = (
        1
        if " one change " in words
        else context.get("changes_per_revision", max(1, len(names)))
    )
    if unknown or not names:
        scoped = _review_order(mentioned, None) if mentioned else []
        feedback = (
            review_provisions(
                concept, scoped, changes_per_revision=budget, revise_unrecognized=False
            )["feedback"]
            if scoped
            else ""
        )
        remaining = (
            f"A separate check is needed for {', '.join(unknown)}." if unknown else ""
        )
        question = "Which sheller criterion should I review? Choose kernel protection, cleaning access, or feed control."
        return {
            "approved": False,
            "feedback": " ".join(filter(None, [feedback, remaining])),
            "question": " ".join(filter(None, [remaining, question])),
            "revision_goals": [],
            "unassessed": unknown,
            "available_criteria": list(REVIEW_CRITERIA),
            "concept": concept,
            "criteria": mentioned,
            "evidence_input": _EVIDENCE_INPUT,
            "evidence_status": {
                item.label: item.evidence_status(concept) for item in scoped
            },
            "changes_per_revision": budget,
        }
    criteria = _review_order(names, None)
    if role == "critic":
        review = review_provisions(
            concept, criteria, changes_per_revision=budget, revise_unrecognized=False
        )
        return {
            **review,
            **({"evidence_input": _EVIDENCE_INPUT} if not review["approved"] else {}),
            "concept": concept,
            "criteria": names,
            "evidence_status": {
                item.label: item.evidence_status(concept) for item in criteria
            },
            "changes_per_revision": budget,
        }
    if role != "propose":
        raise ValueError("Choose the proposer or critic role.")
    if mentioned:
        review = review_provisions(
            concept,
            _review_order(mentioned, None),
            changes_per_revision=budget,
        )
        goals = review["revision_goals"]
    else:
        goals = context.get("revision_goals", [])
        # Preserve a supplied repair only when it applies to the current mechanisms.
        if goals and (concept != asdict(seed) or excluded):
            goals = review_provisions(
                concept,
                criteria,
                changes_per_revision=budget,
                revise_unrecognized=False,
            )["revision_goals"]
    return {**apply_revision_goals(concept, criteria, goals), **written}
