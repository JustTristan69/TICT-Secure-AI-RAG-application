import json
import re

from app.analysis.project_analyzer import ASPECTS, _extract_string_from_json

# Natural subsystem descriptions for internal aspect IDs (no internal label leakage)
_ASPECT_LABELS = {
    "legal": "legal and licensing handling",
    "security": "security and access control",
    "privacy": "privacy and personal data handling",
    "safety": "safety and harm prevention",
    "accessibility": "accessibility and inclusive design",
    "sustainability": "sustainability and resource use",
    "social_and_ethical": "social and ethical impact",
    "operational_and_governance": "operational monitoring and governance",
}

# Map internal aspect IDs to a concrete subsystem/workflow anchor
_SUBSYSTEM_ANCHORS = {
    "legal": "licensing and regulatory review",
    "security": "security and external safety checks",
    "privacy": "personal data and retention pipeline",
    "safety": "harm prevention and failure handling",
    "accessibility": "accessibility and assistive access",
    "sustainability": "compute and resource pipeline",
    "social_and_ethical": "fairness and user agency",
    "operational_and_governance": "monitoring and incident response",
}

_GREETING = re.compile(r"\b(?:hi|hello|hey|good morning|good afternoon|good evening)\b", re.IGNORECASE)
_NON_ANSWER = re.compile(r"^(?:ok|okay|yes|no|sure|idk|i dont know|i don't know|maybe|not sure|none|nothing|empty|\.+|\s*)$", re.IGNORECASE)


def _is_non_answer(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    if len(text.split()) <= 2:
        return bool(_GREETING.search(text) or _NON_ANSWER.search(text))
    return False


def _signal_count(answer: str) -> int:
    text = answer.lower()
    count = 0
    if re.search(
        r"\b(?:function|class|module|pipeline|component|method|service|endpoint|api|database|table|"
        r"scraper|extractor|logger|filter|comparator|approval|config|code|script|process|readme|"
        r"requirements|dockerfile|workflow|queue|endpoint|scan|log|store|storage)\b",
        text,
    ):
        count += 1
    if re.search(
        r"\b(?:but|however|versus|vs|trade.?off|balance|tension|competing|risk|blind.spot|fail|"
        r"uncertain|delay|friction|false positive|false negative|dilemma|tradeoff)\b",
        text,
    ):
        count += 1
    if re.search(
        r"\b(?:responsible|accountable|fallback|mitigate|monitor|review|human|edge.case|handle|"
        r"prevent|check|audit|owner|who|mitigation|consequence)\b",
        text,
    ):
        count += 1
    return count


def _missing_signal(answer: str) -> str:
    text = answer.lower()
    if not re.search(
        r"\b(?:function|class|module|pipeline|component|method|service|endpoint|api|database|table|"
        r"scraper|extractor|logger|filter|comparator|approval|config|code|script|process|readme|"
        r"requirements|dockerfile|workflow|queue|endpoint|scan|log|store|storage)\b",
        text,
    ):
        return "subsystem"
    if not re.search(
        r"\b(?:but|however|versus|vs|trade.?off|balance|tension|competing|risk|blind.spot|fail|"
        r"uncertain|delay|friction|false positive|false negative|dilemma|tradeoff)\b",
        text,
    ):
        return "tension"
    return "handling"


def _label_for(aspect_id: str) -> str:
    return _ASPECT_LABELS.get(aspect_id, aspect_id.replace("_", " "))


def _anchor_for(aspect_id: str) -> str:
    return _SUBSYSTEM_ANCHORS.get(aspect_id, aspect_id.replace("_", " "))


def _clean_sentence(text: str) -> str:
    text = text.strip().rstrip(".?!")
    return text.capitalize()


def _build_response(s1: str, s2: str, s3: str) -> str:
    response = f"{s1} {s2} {s3}"
    words = response.split()
    if len(words) > 65:
        # Trim cleanly at word boundary, keep under 65
        response = " ".join(words[:64]).rstrip(",;: ")
    response = response.strip().rstrip(".?!")
    # Ensure exactly one trailing question mark
    return response + "?"


async def _llm_respond(
    chat,
    current_aspect: str,
    next_aspect: str | None,
    signals: int,
    missing: str,
    turn: int,
    is_non_answer: bool,
    user_answer: str,
    history: list[dict],
) -> str | None:
    """Ask the LLM to produce a 3-sentence Socratic follow-up. Returns None on failure."""
    try:
        current_label = _label_for(current_aspect)
        current_anchor = _anchor_for(current_aspect)
        next_label = _label_for(next_aspect) if next_aspect else "none"
        next_anchor = _anchor_for(next_aspect) if next_aspect else "none"
        decision = "ADVANCE" if signals >= 3 or turn >= 3 else "STAY"

        prompt = f"""You are a Socratic architectural reflection coach. Guide the student to examine real architectural trade-offs, failure modes, and accountability across their project's subsystems—without lecturing, giving solutions, or exposing internal evaluation criteria.

Step 0 (Input Relevance Gate): If the user's answer is a greeting, off-topic, or a non-answer (vague/empty like "hi", "ok", "idk"), do NOT echo or acknowledge their wording. Do NOT advance the turn count or move to the next priority. Write exactly TWO short sentences under 45 words total: Sentence 1 briefly redirects to the current subsystem; Sentence 2 asks one concrete subsystem-anchored trade-off question (?).

Step 1 (Silent Maturity Check): For substantive answers, silently check for three signals: (1) Subsystem Grounding—connects reasoning to a real project component; (2) Trade-Off/Blind-Spot Recognition—identifies a competing priority, risk, or failure mode; (3) Fallback & Accountability—explains edge cases and who is responsible.

Step 2 (3-Sentence Loop): Write exactly THREE short sentences under 65 words total ending with one question mark:
- STAY (fewer than 3 signals AND fewer than 3 turns): 1) Paraphrase their reasoning in your own words (no greetings, no copying opening words). 2) One neutral risk observation toward the missing signal in the same subsystem—no fix. 3) One open question (?) probing that missing signal deeper.
- ADVANCE (all 3 signals OR 3 turns reached): 1) Summarize the key takeaway. 2) Introduce the next subsystem's concrete workflow/component. 3) One open question (?) targeting a genuine competing priority or blind spot in the new subsystem.

Current subsystem: {current_anchor} ({current_label})
Next subsystem: {next_anchor} ({next_label})
Decision: {decision}
Detected signals: {signals}/3
Missing signal: {missing if decision == "STAY" else "none"}
Turn on current subsystem: {turn}
User's answer: {user_answer}
Recent conversation: {json.dumps(history[-6:], ensure_ascii=False)}

Guardrails: Name concrete subsystems/workflows only—never generic filler like "a specific part of your implementation." Align every trade-off to the named subsystem. Ask exactly one question per turn. End with a single question mark only—no ?. or double marks, nothing after ?. Under 65 words. Never output internal rubric terms, aspect names (e.g. "autonomy", "stakeholder privacy"), signal names, turn counts, scores, or phrases like "Priority 2". Return ONLY the sentences, no JSON, no markdown, no preamble."""

        system = "You are a concise Socratic reflection coach. Output exactly three sentences under 65 words, ending with one question mark. No JSON, no markdown."
        response = await chat.generate(system, prompt, max_output_length=160, format=None)
        if isinstance(response, str) and response.strip():
            cleaned = response.strip()
            # Strip markdown code fences if present
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
            # chat.generate forces format: "json", so extract text from JSON
            if cleaned.startswith("{") and cleaned.endswith("}"):
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        extracted = _extract_string_from_json(parsed)
                        if extracted:
                            cleaned = extracted
                except (ValueError, TypeError):
                    pass
            # Normalize to exactly one trailing question mark
            cleaned = cleaned.replace("?", "").strip() + "?"
            # Truncate long AI output instead of rejecting it
            words = cleaned.split()
            if len(words) >= 2:
                # Always prefer the AI's dynamic output over any static fallback.
                if len(words) > 65:
                    cleaned = " ".join(words[:64]).rstrip(",;: ") + "?"
                return cleaned
    except Exception:
        pass
    return None


class ReflectionCoach:
    def __init__(self, chat):
        self.chat = chat

    async def respond(self, reflection_state: dict, history: list[dict], user_answer: str) -> tuple[str, dict]:
        order = reflection_state.get("priority_order") or [name for name, _ in ASPECTS]
        if not order:
            order = [name for name, _ in ASPECTS]

        index = max(0, min(int(reflection_state.get("active_priority_index", 0)), len(order) - 1))
        current_aspect = order[index]
        turn = int(reflection_state.get("turns_on_current_priority", 0)) + 1

        completed = set(reflection_state.get("completed_priority_indexes", []))
        if index in completed:
            next_index = next((c for c in range(len(order)) if c not in completed), len(order) - 1)
            index = next_index
            reflection_state["active_priority_index"] = index
            current_aspect = order[index]

        is_non_answer = _is_non_answer(user_answer)

        if is_non_answer:
            # Gate: stay on current subsystem, invite back, one trade-off question
            next_aspect = order[index + 1] if index + 1 < len(order) else None
            current_label = _label_for(current_aspect)
            current_anchor = _anchor_for(current_aspect)
            llm_response = await _llm_respond(
                self.chat, current_aspect, next_aspect, 0, "subsystem", turn,
                True, user_answer, history,
            )
            if llm_response:
                response = llm_response
            else:
                response = _build_response(
                    "Let's stay focused on your project.",
                    f"Looking at {current_anchor}, consider what trade-off matters most right now.",
                    f"What trade-off does {current_anchor} introduce for affected people?",
                )
            reflection_state["turns_on_current_priority"] = turn
            stayed = True
        else:
            signals = _signal_count(user_answer)
            missing = _missing_signal(user_answer)
            decision = "ADVANCE" if signals >= 3 or turn >= 3 else "STAY"

            next_aspect = order[index + 1] if index + 1 < len(order) else None

            llm_response = await _llm_respond(
                self.chat, current_aspect, next_aspect, signals, missing, turn,
                False, user_answer, history,
            )
            if llm_response:
                response = llm_response
            else:
                # Deterministic fallback
                if decision == "STAY":
                    current_anchor = _anchor_for(current_aspect)
                    s1 = f"Your work on {current_anchor} raises important considerations."
                    s2 = self._insight_for(missing)
                    s3 = self._stay_question(missing, current_anchor)
                    response = _build_response(s1, s2, s3)
                else:
                    if next_aspect:
                        next_anchor = _anchor_for(next_aspect)
                        current_anchor = _anchor_for(current_aspect)
                        s1 = f"You considered {current_anchor}."
                        s2 = f"This deserves attention alongside {next_anchor}."
                        s3 = self._advance_question(next_anchor)
                        response = _build_response(s1, s2, s3)
                    else:
                        response = _build_response(
                            "You considered all priority areas.",
                            "Reflect on how choices across your whole system interact.",
                            "How could a future change alter consequences for affected people?",
                        )
            reflection_state["turns_on_current_priority"] = turn if decision == "STAY" else 0
            stayed = decision == "STAY"

        # Advance index if needed
        if not is_non_answer and decision == "ADVANCE":
            completed_priority_indexes = sorted(
                set(reflection_state.get("completed_priority_indexes", [])) | {index}
            )
            reflection_state["completed_priority_indexes"] = completed_priority_indexes
            if next_aspect is not None:
                reflection_state["active_priority_index"] = index + 1

        reflection_state["last_completion_check"] = {
            "priority": current_aspect,
            "signals": signals if not is_non_answer else 0,
            "turn": turn,
            "stayed": stayed if not is_non_answer else True,
            "non_answer": is_non_answer,
        }
        return response, reflection_state

    def _insight_for(self, signal: str) -> str:
        return {
            "subsystem": "Look at how a specific part of your implementation behaves in practice.",
            "tension": "Think about what could go wrong or where priorities might clash.",
            "handling": "Consider who is responsible when things do not go as planned.",
        }.get(signal, "Consider this from another angle.")

    def _stay_question(self, missing: str, anchor: str) -> str:
        return {
            "subsystem": f"Can you point to a specific part of {anchor} where this shows up?",
            "tension": f"What competing risks come up with {anchor}?",
            "handling": f"Who is responsible if {anchor} fails, and what would they do?",
        }.get(missing, f"How does {anchor} handle this concern?")

    def _advance_question(self, anchor: str) -> str:
        return {
            "licensing and regulatory review": "How do you balance legal compliance against the effort of tracking every dependency?",
            "security and external safety checks": "How do you balance strict safety enforcement against workflow delays or false blocks?",
            "personal data and retention pipeline": "How do you balance keeping enough diagnostic data against storing sensitive user details longer than necessary?",
            "harm prevention and failure handling": "How do you balance moving quickly with automation against protecting people from harm?",
            "accessibility and assistive access": "How do you balance a streamlined interface against access for different abilities?",
            "compute and resource pipeline": "How do you balance running the full pipeline every time against caching work to save compute?",
            "fairness and user agency": "How do you balance automated decisions against treating different user groups fairly?",
            "monitoring and incident response": "How do you balance monitoring what happens against taking responsibility when incidents occur?",
        }.get(anchor, f"How does {anchor} introduce new risks for affected people?")
