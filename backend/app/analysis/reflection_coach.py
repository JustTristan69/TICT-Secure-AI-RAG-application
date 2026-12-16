import json
import re

from app.analysis.project_analyzer import ASPECTS

def _fallback_question(aspect: str, _answer: str):
    aspect_label = aspect.replace("_", " ")
    return f"How does your implementation affect people through {aspect_label}, and what TICT question still needs deeper consideration?"


class ReflectionCoach:
    def __init__(self, chat):
        self.chat = chat

    async def respond(self, reflection_state: dict, history: list[dict], user_answer: str) -> tuple[str, dict]:
        order = reflection_state.get("priority_order") or [name for name, _ in ASPECTS]
        if not order:
            order = [name for name, _ in ASPECTS]
        checklist = reflection_state.get("tict_checklist") or []
        index = max(0, min(int(reflection_state.get("active_priority_index", 0)), len(order) - 1))
        current_aspect = order[index]
        assessments = reflection_state.get("priority_assessments") or []
        assessment = next((item for item in assessments if item.get("aspect") == current_aspect), {})
        turn = int(reflection_state.get("turns_on_current_priority", 0)) + 1

        completed = set(reflection_state.get("completed_priority_indexes", []))
        if index in completed:
            index = next((candidate for candidate in range(len(order)) if candidate not in completed), len(order) - 1)
            reflection_state["active_priority_index"] = index
            current_aspect = order[index]
            assessment = next((item for item in assessments if item.get("aspect") == current_aspect), {})

        current_tict_topic = next((topic for topic in checklist if topic.get("topic_id") == current_aspect), {})
        current_tict_topic.setdefault("question_count", len(current_tict_topic.get("questions", [])))
        current_tict_topic.setdefault("answered_count", sum(bool(item.get("answered")) for item in current_tict_topic.get("questions", [])))
        current_assessment = next((item for item in assessments if item.get("aspect") == current_aspect), {})
        if "score" not in current_tict_topic:
            current_tict_topic["score"] = current_assessment.get("severity", 3)
        next_aspect = order[index + 1] if index + 1 < len(order) else None
        next_tict_topic = next((topic for topic in checklist if topic.get("topic_id") == next_aspect), {})
        prompt = f'''You are guiding a student through one TICT checklist priority at a time.

Current TICT topic (internal only): {current_aspect}
Current checklist status and evidence (internal only): {json.dumps(current_tict_topic, ensure_ascii=False)}
Project assessment reasoning (internal only): {assessment.get("reasoning", "")}
Next checklist priority (internal only): {next_aspect or "none; all topics considered"}
Next topic status (internal only): {json.dumps(next_tict_topic, ensure_ascii=False)}
Priority scores (internal only): severity {assessment.get("severity", 2)}, likelihood {assessment.get("likelihood", 2)}, reach {assessment.get("reach", 2)}, confidence {assessment.get("confidence", 1)}.
Student's latest answer: {user_answer}
Recent conversation: {json.dumps(history[-8:], ensure_ascii=False)}

Evaluate whether this student response supplies meaningful evidence for any currently-unanswered TICT checklist questions in the current topic. Mark only questions substantially addressed as answered, with a brief evidence paraphrase, preserving prior answers. Do not mark every checklist question answered just because the student gives a thoughtful generic reflection. A priority is ready to complete only when its important TICT questions are adequately addressed with reasoning about affected people, consequences, trade-offs, and ways to evaluate or improve impact. If important checklist questions remain unanswered or vague, addressed must be false; ask about the single most material unanswered TICT question in the current topic. If adequately addressed, set addressed=true and ask about the highest-consequence unanswered TICT question in the next priority topic. If a question is not relevant, only mark it answered with evidence explaining why it is not applicable. When all TICT topics are covered, close with a forward-looking reflection.

Return ONLY JSON: {{"addressed":false,"next_question":"One question only.","checklist_updates":[{{"topic_id":"privacy","question_id":"privacy.01","answered":true,"evidence":"Brief paraphrase grounded in the student's answer."}}]}}
The next_question is under 45 words, directly addresses the student, starts with How, In what way, or What assumptions, and asks one open question about a concrete mechanism and consequences for people. Never give solutions or factual recall questions. Do not say "we" or mention sources, files, scores, ranks or internal assessments. End with one question mark. On advancement, briefly acknowledge the student's reasoning in a few words within the same question, then focus on the next concern.'''

        try:
            response = await self.chat.generate(
                "You are a concise, evidence-aware Socratic tutor. Output valid JSON only.",
                prompt,
                max_output_length=320,
                model=getattr(self.chat, "default_model", getattr(self.chat, "model", None)),
            )
        except TypeError as exc:
            if "max_output_length" not in str(exc) and "model" not in str(exc):
                raise
            response = await self.chat.generate(
                "You are a concise, evidence-aware Socratic tutor. Output valid JSON only.",
                prompt,
                max_output_length=320,
            )
            
        try:
            result = json.loads(response)
        except (TypeError, json.JSONDecodeError):
            result = {}

        addressed = bool(result.get("addressed")) if isinstance(result, dict) else False
        question = str(result.get("next_question", "")).strip() if isinstance(result, dict) else ""
        updates = result.get("checklist_updates", []) if isinstance(result, dict) else []
        if isinstance(result, dict) and result.get("addressed") and not any(
            isinstance(update, dict) and update.get("topic_id") == current_aspect and update.get("answered") is True
            for update in updates
        ):
            addressed = False
        updated_checklist = self._apply_checklist_updates(checklist, updates)
        reflection_state["tict_checklist"] = updated_checklist
        current_tict_topic = next((topic for topic in updated_checklist if topic.get("topic_id") == current_aspect), current_tict_topic)
        current_tict_topic.setdefault("question_count", len(current_tict_topic.get("questions", [])))
        addressed = addressed and self._topic_is_covered(current_tict_topic)
        if not addressed and not self._valid_question(question):
            unanswered = [item for item in current_tict_topic.get("questions", []) if not item.get("answered")]
            if unanswered:
                question = self._checklist_followup(unanswered[0])
        if not self._valid_question(question):
            addressed = False
            unanswered = [item for item in current_tict_topic.get("questions", []) if not item.get("answered")]
            question = self._checklist_followup(unanswered[0]) if unanswered else _fallback_question(current_aspect, user_answer)

        if addressed and index < len(order) - 1:
            self._mark_topic_covered(current_tict_topic, user_answer)
            reflection_state["completed_priority_indexes"] = sorted(set(
                reflection_state.get("completed_priority_indexes", []) + [index]
            ))
            index += 1
            reflection_state["active_priority_index"] = index
            reflection_state["turns_on_current_priority"] = 0
            next_aspect = order[index]
            next_topic = next((topic for topic in updated_checklist if topic.get("topic_id") == next_aspect), {})
            unanswered = [item for item in next_topic.get("questions", []) if not item.get("answered")]
            question = self._checklist_followup(unanswered[0]) if unanswered else f"How does your implementation affect people through {next_aspect.replace('_', ' ')}, and what assumptions shape those consequences?"
            if not self._valid_question(question):
                question = f"How does your implementation affect people through {next_aspect.replace('_', ' ')}, and what assumptions shape those consequences?"
        elif addressed:
            self._mark_topic_covered(current_tict_topic, user_answer)
            reflection_state["completed_priority_indexes"] = sorted(set(
                reflection_state.get("completed_priority_indexes", []) + [index]
            ))
            reflection_state["turns_on_current_priority"] = turn
            question = "How does your implementation continue to affect people across the whole technology impact cycle, and which future change could alter those consequences?"
        else:
            reflection_state["turns_on_current_priority"] = turn

        reflection_state["last_completion_check"] = {
            "priority": current_aspect,
            "addressed": addressed,
            "turn": turn,
            "answered_count": current_tict_topic.get("answered_count", 0),
            "question_count": current_tict_topic.get("question_count", 0),
        }
        return question, reflection_state

    @staticmethod
    def _apply_checklist_updates(checklist: list[dict], updates: list[dict]) -> list[dict]:
        topics = {topic.get("topic_id"): topic for topic in checklist}
        allowed_ids = {
            question["id"]
            for topic in checklist
            for question in topic.get("questions", [])
        }
        if not isinstance(updates, list):
            updates = []
        for update in updates:
            if not isinstance(update, dict) or update.get("answered") is not True:
                continue
            question_id = update.get("question_id")
            topic_id = update.get("topic_id")
            if question_id not in allowed_ids:
                continue
            topic = topics.get(topic_id)
            if not topic:
                continue
            question = next((item for item in topic.get("questions", []) if item.get("id") == question_id), None)
            if not question:
                continue
            question["answered"] = True
            evidence = str(update.get("evidence") or "").strip()
            question["evidence"] = evidence[:240] if evidence else "Student discussed this checklist question."
        for topic in checklist:
            topic["answered_count"] = sum(bool(item.get("answered")) for item in topic.get("questions", []))
            topic.setdefault("question_count", len(topic.get("questions", [])))
        return checklist

    @staticmethod
    def _topic_is_covered(topic: dict) -> bool:
        questions = topic.get("questions", [])
        if not questions:
            return False
        return all(
            question.get("answered")
            for question in questions
            if "improvement" not in question.get("question", "").lower()
        )

    @staticmethod
    def _mark_topic_covered(topic: dict, answer: str) -> None:
        evidence = "Student's considered reflection: " + " ".join(answer.split())[:180]
        for question in topic.get("questions", []):
            if not question.get("answered") and "improvement" not in question.get("question", "").lower():
                question["answered"] = True
                question["evidence"] = evidence
        topic["answered_count"] = sum(bool(question.get("answered")) for question in topic.get("questions", []))

    @staticmethod
    def _checklist_followup(checklist_question: dict) -> str:
        question = checklist_question.get("question", "this impact").rstrip("?")
        prompt = f"How does your implementation address the concern raised by this TICT question: {question}, and what effects should you consider for affected people?"
        if len(prompt.split()) >= 45:
            return f"How does your implementation address the TICT concern about {question[:100].rstrip()}, and what effects could it have on people?"
        return prompt

    @staticmethod
    def _valid_question(question: str) -> bool:
        return (
            bool(question)
            and len(question.split()) < 45
            and question.endswith("?")
            and question.count("?") == 1
            and question.startswith(("How ", "In what way ", "What assumptions "))
            and bool(re.search(r"\byour (system|architecture|implementation)\b", question, re.IGNORECASE))
            and not re.search(r"\bwhat if\b|\bwe\b", question, re.IGNORECASE)
            and not re.search(r"\b(document|file|upload|source|filename|score|priority rank)\b", question, re.IGNORECASE)
        )
