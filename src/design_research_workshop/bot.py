"""Deterministic response selection for workshop conversations."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .evidence import compare_results, concept_numbers, explain_concepts

Content = dict[str, object]
Message = Mapping[str, str]


def _words(text: str) -> str:
    """Normalize spacing, punctuation, and case for whole-phrase topic matches."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


_EXPLAIN = re.compile(
    r"(?:please )?(?:why|why (?:this|that)(?: design| choice| result)?|"
    r"why (?:did (?:you|it|the bot|pybot) (?:choose|pick|select|recommend|reject|approve) "
    r"(?:that|this|it|those)(?: design| layout| concept| option)?|"
    r"was (?:that|this|it|the design|the proposal) (?:chosen|rejected|approved|selected))|"
    r"(?:can you |could you )?(?:explain (?:why|that|this|your choice|the result|the last result|the decision)|"
    r"show (?:me )?the evidence)|what changed(?: since (?:last time|the last (?:run|round)))?)"
)


_UNDO = re.compile(
    r"(?:please )?(?:undo(?: (?:that|it|(?:the |my )?(?:last )?(?:change|edit|revision|step)))?"
    r"|go back (?:one step|to the previous (?:design|version|batch)))"
)


def _recorded_result(message: Message | None) -> Content | None:
    if message is None:
        return None
    try:
        value = json.loads(message["content"])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class Turn:
    """The current prompt plus preceding turns from this task in this conversation."""

    prompt: str
    systems: tuple[str, ...] = ()
    history: tuple[Message, ...] = ()

    @property
    def user_text(self) -> str:
        """Related user instructions, oldest to newest, for cumulative controls."""
        prompts = [m["content"] for m in self.history if m["role"] == "user"]
        return "\n".join((*prompts, self.prompt))


@dataclass(frozen=True)
class Rule:
    """A task responder and the evidence that lets the bot select it.

    A protocol matcher recognizes a structured request. A follow-up matcher
    identifies edits the rule knows how to apply to the previous task. Optional
    question handlers inspect the last result without running the responder.
    """

    name: str
    description: str
    topics: tuple[str, ...]
    respond: Callable[[Turn], Content]
    systems: tuple[str, ...] = ()
    protocol: Callable[[str], bool] | None = None
    follow_up: Callable[[str], bool] | None = None
    intent: Callable[[str], bool] | None = None
    explain: Callable[[Content], Content] | None = None
    is_question: Callable[[str], bool] | None = None
    answer_question: Callable[[str, Content], Content] | None = None

    def __post_init__(self) -> None:
        if (self.is_question is None) != (self.answer_question is None):
            raise ValueError(
                "A task question needs both a matcher and an answer function."
            )
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", self.name):
            raise ValueError("Use a lowercase identifier for a rule name.")
        if not self.description.strip() or not callable(self.respond):
            raise ValueError("A rule needs a description and a callable responder.")
        if any(not _words(topic) for topic in self.topics):
            raise ValueError("Topic phrases must contain at least one word.")


@dataclass(frozen=True)
class Reply:
    """Task output is separate from the evidence for choosing its rule."""

    rule: str | None
    reason: str
    content: Content
    candidates: tuple[str, ...]

    @property
    def matched(self) -> bool:
        return self.rule is not None


@dataclass(frozen=True)
class _Exchange:
    """A design turn and the result actually returned by its responder."""

    prompt: str
    answer: Message | None
    result: Content | None

    def messages(self) -> tuple[Message, ...]:
        user = {"role": "user", "content": self.prompt}
        return (user, self.answer) if self.answer is not None else (user,)


# An explicit continuation can return to the most recent case for that task.
# Naming a task alone should never reinstate an old set of constraints.
_RESUME = re.compile(
    r"\b(?:more|additional|further|earlier|previous|back to|resume|continue|"
    r"review|critique|revise|rework|change|adjust|raise|lower)\b",
    re.I,
)


def _exchanges(messages: Sequence[Message]) -> list[tuple[_Exchange, tuple[str, ...]]]:
    """Pair prompts with recorded answers, respecting intervening system messages."""
    if (
        not isinstance(messages, Sequence)
        or isinstance(messages, (str, bytes))
        or not messages
    ):
        raise ValueError("Supply a sequence of chat messages ending in a user turn.")
    for m in messages:
        if (
            not isinstance(m, Mapping)
            or m.get("role") not in ("user", "assistant", "system", "developer")
            or not isinstance(m.get("content"), str)
        ):
            raise ValueError("Each message needs a supported role and text content.")
    # Some schema-constrained clients append a final system formatting directive.
    conversational = [
        i for i, m in enumerate(messages) if m["role"] in ("assistant", "user")
    ]
    if not conversational:
        raise ValueError("Include a nonempty user message.")
    last = conversational[-1]
    if messages[last]["role"] != "user" or not messages[last]["content"].strip():
        raise ValueError("End the conversation with a nonempty user message.")
    final_systems = tuple(
        m["content"] for m in messages if m["role"] in ("system", "developer")
    )

    exchanges = []
    systems = []
    next_turn = dict(zip(conversational, conversational[1:]))
    for index, message in enumerate(messages):
        if message["role"] in ("system", "developer"):
            systems.append(message["content"])
        elif message["role"] == "user":
            answer = messages[next_turn[index]] if index != last else None
            if answer is not None and answer["role"] != "assistant":
                answer = None
            exchange = _Exchange(message["content"], answer, _recorded_result(answer))
            exchanges.append(
                (exchange, final_systems if index == last else tuple(systems))
            )
    return exchanges


def _ask_about_design(rule: Rule | None, prompt: str) -> bool:
    return bool(
        _EXPLAIN.fullmatch(_words(prompt))
        or concept_numbers(prompt)
        or (rule and rule.is_question and rule.is_question(prompt))
    )


def _explain(rule: Rule, question: str, steps: list[_Exchange]) -> Content:
    """Read a recorded result without creating a new candidate or solver run."""
    result = steps[-1].result
    if result is None:
        return {"question": "Which design case should we run first?"}
    if numbers := concept_numbers(question):
        return explain_concepts(result, numbers)
    if _words(question).removeprefix("please ").startswith("what changed"):
        runs = [
            step.result
            for step in steps
            if step.result is not None and "question" not in step.result
        ]
        if not runs:
            return {
                "explanation": "Complete a design case first, then change one input."
            }
        return compare_results(runs[-1], runs[-2] if len(runs) >= 2 else None)
    if (
        rule.is_question
        and not _EXPLAIN.fullmatch(_words(question))
        and rule.is_question(question)
    ):
        return rule.answer_question(question, result)
    if "question" in result:
        return {"explanation": result["question"]}
    if rule.explain:
        return rule.explain(result)
    return {
        "explanation": "The task returned the following recorded result.",
        "evidence": result,
    }


class WorkshopPyBot:
    """A stateless, extensible collection of design-task responders."""

    def __init__(self, rules: Sequence[Rule] | None = None) -> None:
        if rules is None:
            from .responders import workshop_rules

            rules = workshop_rules()
        self.rules = tuple(rules)
        if len({rule.name for rule in self.rules}) != len(self.rules):
            raise ValueError("Each workshop rule needs a unique name.")
        self._topics = {
            rule.name: tuple((topic, f" {_words(topic)} ") for topic in rule.topics)
            for rule in self.rules
        }

    def with_rules(self, *rules: Rule) -> WorkshopPyBot:
        """Return a new bot with additional rules. The source bot is reusable."""
        return WorkshopPyBot((*self.rules, *rules))

    def session(self) -> WorkshopSession:
        """Start a fresh conversation using these rules."""
        return WorkshopSession(self)

    def _matches(self, prompt: str, systems: tuple[str, ...]) -> list[tuple[Rule, str]]:
        text = f" {_words(prompt)} "
        matches: list[tuple[int, Rule, str]] = []
        for rule in self.rules:
            if f"Workshop rule: {rule.name}" in systems:
                matches.append((4, rule, "explicit rule selection"))
            elif any(system in systems for system in rule.systems):
                matches.append((3, rule, "system instruction"))
            elif rule.protocol and rule.protocol(prompt):
                matches.append((2, rule, "structured task input"))
            else:
                for topic, phrase in self._topics[rule.name]:
                    if phrase in text:
                        matches.append((1, rule, f"topic '{topic}'"))
                        break
                else:
                    if rule.intent and rule.intent(prompt):
                        matches.append((0, rule, "general task request"))
        best = max((level for level, _, _ in matches), default=0)
        return [(rule, why) for level, rule, why in matches if level == best]

    def complete(self, messages: Sequence[Message]) -> Reply:
        """Answer the latest user turn, using only the supplied conversation."""
        exchanges = _exchanges(messages)
        # Only accepted design steps enter the history used by responders. Questions,
        # failed edits and undo are reconstructed identically for HTTP and local chat.
        active: Rule | None = None
        steps: list[_Exchange] = []
        cases: dict[str, list[_Exchange]] = {}
        pending: list[Rule] = []
        original = ""
        last = len(exchanges) - 1
        for index, (exchange, systems) in enumerate(exchanges):
            prompt = exchange.prompt
            if _UNDO.fullmatch(_words(prompt)):
                if active and len(steps) > 1 and steps[-2].result is not None:
                    steps.pop()
                    if index == last:
                        return Reply(
                            active.name,
                            "restored previous step",
                            steps[-1].result,
                            (active.name,),
                        )
                elif index == last:
                    return Reply(
                        active.name if active else None,
                        "no previous step",
                        {
                            "question": "There is no earlier step in this task. Which input would you like to change?"
                        },
                        (),
                    )
                continue

            if _ask_about_design(active, prompt):
                if index != last:
                    continue
                if active is None or not steps or steps[-1].result is None:
                    return Reply(
                        None,
                        "no recorded task result",
                        {"question": "Which design case should we run first?"},
                        (),
                    )
                return Reply(
                    active.name,
                    "recorded task evidence",
                    _explain(active, prompt, steps),
                    (active.name,),
                )

            matches = self._matches(prompt, systems)
            follow = bool(active and active.follow_up and active.follow_up(prompt))
            if pending:
                choice = (
                    _words(prompt)
                    .removeprefix("use ")
                    .removeprefix("the ")
                    .removesuffix(" please")
                )
                chosen = [
                    r
                    for r in pending
                    if choice in {_words(t) for t in (r.name, *r.topics)}
                ]
                if len(chosen) == 1:
                    prompt = original
                    matches = [(chosen[0], "participant resolved the task choice")]
                    follow = False
            if follow and all(why == "general task request" for _, why in matches):
                matches = [(active, "follow-up on the preceding task")]
            if len(matches) > 1:
                pending = [rule for rule, _ in matches]
                original = prompt
                if index == last:
                    names = tuple(r.name for r in pending)
                    question = "Which task should I run? " + ", ".join(names) + "."
                    return Reply(
                        None, "multiple tasks match", {"question": question}, names
                    )
                continue
            if not matches:
                if index == last:
                    choices = {rule.name: rule.description for rule in self.rules}
                    question = "Which design task should we work on?"
                    if active:
                        question = f"Could you rephrase that or name another task? Your {active.name} case is still available."
                    return Reply(
                        None,
                        "no task matched",
                        {"question": question, "tasks": choices},
                        (),
                    )
                continue

            pending = []
            selected, reason = matches[0]
            if (
                exchange.result
                and exchange.result.get("status") == "clarification needed"
            ):
                # A rejected edit must leave the last accepted result available,
                # even when the prompt named the task again.
                if active is None:
                    active = selected
                continue
            if selected is not active:
                follow = bool(
                    selected.follow_up
                    and selected.follow_up(prompt)
                    and _RESUME.search(prompt)
                )
            if not follow:
                cases[selected.name] = []
            steps = cases.setdefault(selected.name, [])
            active = selected
            if index == last:
                history = tuple(m for step in steps for m in step.messages())
                turn = Turn(prompt, systems, history)
                content = active.respond(turn)
                if not isinstance(content, dict):
                    raise ValueError(f"Rule {active.name!r} must return a JSON object.")
                return Reply(active.name, reason, content, (active.name,))

            steps.append(_Exchange(prompt, exchange.answer, exchange.result))
        raise ValueError("End the conversation with a nonempty user message.")

    def reply(
        self, prompt: str, *, history: Sequence[Message] = (), rule: str | None = None
    ) -> Reply:
        """Answer a text prompt. An instructor can select a rule by name for a case."""
        messages = [*history, {"role": "user", "content": prompt}]
        if rule is not None:
            if rule not in self._topics:
                raise ValueError(
                    f"Unknown workshop rule {rule!r}. Choose from {', '.join(self._topics)}."
                )
            messages.append({"role": "system", "content": f"Workshop rule: {rule}"})
        return self.complete(messages)


class WorkshopSession:
    """One participant's turns. The underlying bot can be shared across sessions."""

    def __init__(self, bot: WorkshopPyBot) -> None:
        self.bot = bot
        self._messages: list[Message] = []

    def reply(self, prompt: str) -> Reply:
        result = self.bot.reply(prompt, history=self._messages)
        encoded = json.dumps(result.content, allow_nan=False)
        self._messages.extend(
            (
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": encoded},
            )
        )
        return result

    def reset(self) -> None:
        self._messages.clear()
