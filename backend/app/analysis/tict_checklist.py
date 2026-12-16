"""Structured TICT reflection checklist (14 topics, 69 questions).

The full question text is grouped under its canonical TICT topic. These prompts
are used to assess what the project material actually addresses; no question is
assumed answered just because the upload is silent.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChecklistQuestion:
    id: str
    text: str
    guidance: str


@dataclass(frozen=True)
class ChecklistTopic:
    id: str
    label: str
    questions: tuple[ChecklistQuestion, ...]


def _questions(topic: str, rows: tuple[tuple[str, str], ...]) -> tuple[ChecklistQuestion, ...]:
    return tuple(
        ChecklistQuestion(f"{topic}.{index:02d}", text, guidance)
        for index, (text, guidance) in enumerate(rows, start=1)
    )


TICT_CHECKLIST = (
    ChecklistTopic("humanity", "Humanity", _questions("humanity", (
        ("How will this technology affect Meaningful Contact in your institution?", "Does it clarify curriculum goals, change teacher-student interaction, discourage contact, or bring people closer?"),
        ("How will this technology affect Social Cohesion in your institution?", "Could it worsen social educational practices, increase screen time, or require new instructor competencies?"),
        ("How will this technology affect Well-Being in your institution?", "Does it support reflection, remove unnecessary features, have pedagogical grounding, alter competition, and explain monitored data?"),
        ("What improvements would you make after considering this technology's effects on humanity?", "Consider changes to the technology, context, or way it is used; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("autonomy", "Autonomy", _questions("autonomy", (
        ("How does the EdTech affect student self-determination?", "Can students decide for themselves, become dependent, be nudged into undesirable behavior, disconnect, and make better decisions?"),
        ("How does the EdTech affect teacher self-determination?", "Can teachers decide for themselves, become dependent, and balance restrictions against educational benefits?"),
        ("How does the EdTech affect the institution's educational independence and freedom?", "Does it determine teaching structure, campus dynamics, relationships, character, or institutional convictions?"),
        ("What improvements would you make after considering this technology's effects on autonomy?", "Consider changes to technology, context, or use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("justice", "Justice", _questions("justice", (
        ("How does this EdTech affect Equal Treatment in your institution?", "Does it change eye-to-eye treatment, teacher-student interactions, or existing inequalities?"),
        ("How does this EdTech affect equal opportunity in the institution?", "Consider digital divide, access to devices, disadvantaged learners, hardware requirements, and who benefits least."),
        ("How does this EdTech affect inclusivity in your institution?", "Who is included or excluded, what accessibility exists, and what stakeholders or systems connect?"),
        ("What improvements would you make after considering equal treatment, opportunity, and inclusivity?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("impact", "Impact", _questions("impact", (
        ("What challenge or pain is this EdTech intended to solve, and whose is it?", "Define the real problem and the people who experience it."),
        ("Why are you sure this EdTech solves the right problem?", "Distinguish root causes from symptoms; consider deeper issues and five whys."),
        ("How will this EdTech solve the problem, and how will you know it works?", "Explain the causal mechanism, testing, evidence, theory, and evaluation of outcomes."),
        ("What negative effects do you expect from this EdTech?", "Consider unpredictable use, possible side effects, and which effects are accepted and why."),
        ("What improvements would you make after considering the EdTech's impact?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("impact_on_society", "Impact on society", _questions("impact_on_society", (
        ("What exactly is the problem, and is it worth solving?", "Define whose pain it is and whether solving it makes the world better."),
        ("Why are you sure this technology solves the right problem?", "Consider symptoms versus root causes and use of the five whys."),
        ("How will this technology solve the problem, and how will you evaluate it?", "Explain the mechanism, evidence, testing, research, and future evaluation."),
        ("What negative effects do you expect from this technology?", "Consider unpredictable behavior and which negative effects might be accepted."),
        ("How does this technology contribute to a world you want to live in?", "Consider daily life, short- and long-term societal impacts, values, and professional codes."),
        ("What improvements would you make after considering this technology's impact on society?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("hateful_and_criminal_actors", "Hateful and criminal actors", _questions("hateful_and_criminal_actors", (
        ("How could this technology be used to break the law or evade consequences?", "Consider privacy invasion, spying, harm, harassment, theft, fraud, and evasion."),
        ("How could fakers, thieves, or scammers abuse this technology?", "Consider bullying, harassment, insults, fraud, unrest, and boundary crossing."),
        ("How could this technology be used against ethnic or social groups?", "Consider discrimination, exclusion, and unequal performance across groups."),
        ("How could bad actors use this technology to pit groups against each other?", "Consider polarization across ethnic, social, political, or religious groups."),
        ("How could bad actors use this technology to subvert or attack the truth?", "Consider misinformation, bots, deepfakes, and other ways to mislead."),
        ("What improvements would mitigate harmful or criminal abuse of this technology?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("privacy", "Privacy", _questions("privacy", (
        ("Does the technology register personal data, and what data?", "Personal data has a broad meaning; special-category data needs extra care."),
        ("How could the technology invade stakeholder privacy?", "Consider privacy principles, proportionality, subsidiarity, and how people perceive it."),
        ("How do you know the technology complies with prevailing privacy and data-protection law?", "Identify appropriate measures and evidence; do not assume compliance."),
        ("How does the technology mitigate privacy risks through privacy by design?", "Consider data minimization, necessity, and continual improvement of privacy protections."),
        ("What future effects could result from collecting personal data?", "Consider data that follows people, affects reputation, opportunities, and freedoms."),
        ("What improvements would you make for privacy and data protection?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("human_values", "Human values", _questions("human_values", (
        ("How could the technology affect the identity of intended users?", "Consider relationships, new interactions, replacing human roles, stigma, dignity, beliefs, and empowerment."),
        ("How does the technology influence users' autonomy?", "Consider decision-making, dependency, addiction, disconnecting, empowerment, and inappropriate use."),
        ("What effects could the technology have on users' health or well-being?", "Consider confusion, stress, manipulation, distraction, fear, injury, extreme use, or benefits."),
        ("What improvements would you make for the technology's impact on human values?", "Consider technology, context, and use; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("stakeholders", "Stakeholders", _questions("stakeholders", (
        ("Who are the main users, target groups, and directly affected stakeholders?", "Consider intended context, affected groups, actual consultation, assumptions, and conflicting interests."),
        ("Which stakeholders matter even if they are not users or target groups?", "Consider people nearby, practitioners, IT, finance, policy makers, and who to consult."),
        ("What improvements would you make after considering all stakeholders?", "Consider less obvious stakeholders and how they are affected; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("data", "Data", _questions("data", (
        ("How does the technology account for fundamental shortcomings and pitfalls of data?", "Data is subjective and incomplete; correlation, causation, bias, and complexity matter."),
        ("How does the technology organize continuous improvement in its use of data?", "Consider changing insights, measurement effects, feedback loops, and self-fulfilling prophecies."),
        ("How will data-derived insights remain sustainable over time?", "Consider permissions, maintaining algorithms and data, and availability if sources change."),
        ("How do you account for data being collected from users?", "Consider profit from user data and whether users are treated fairly or share benefits."),
        ("What improvements would you make to the technology's use of data?", "Consider data limitations, insights, sustainability, and user data; this is reflection, not go/no-go."),
    ))),
    ChecklistTopic("inclusivity", "Inclusivity", _questions("inclusivity", (
        ("Will everyone have access to the technology?", "Consider who lacks access, who suffers setbacks, and the resulting have/have-not divide."),
        ("Could this technology have built-in bias?", "Consider data, historical/personal/political bias, team diversity, and testing opposite assumptions."),
        ("Does this technology make automated decisions, and how are they accounted for?", "Consider verification, explainability, bias, and alternative procedures."),
        ("Does everyone benefit, or only a small group?", "Consider social/economic disruption, replacement opportunities, and cultural habits."),
        ("Does the team creating this technology represent society's diversity?", "Consider whether the team reflects the target group and can create inclusive technology."),
        ("What improvements would you make for the technology's inclusivity?", "Consider access, bias, automated decisions, benefits, and team diversity."),
    ))),
    ChecklistTopic("transparency", "Transparency", _questions("transparency", (
        ("Can users and stakeholders understand how the technology and its business model work?", "Consider discoverability, explanations for behavior, goals, purpose, and business model."),
        ("If the technology makes algorithmic decisions, can users understand how they were reached?", "Consider decision process, data, conclusions, black boxes, and communicating limits."),
        ("Can people file complaints, ask questions, and get answers about this technology?", "Consider reachable operators, complaint procedures, and people able to answer."),
        ("Is the technology clear about negative consequences or shortcomings?", "Consider real-world consequences even when the system appears fair in isolation."),
        ("What improvements would you make to the technology's transparency?", "Consider explanations, automated decisions, complaints, and negative effects."),
    ))),
    ChecklistTopic("sustainability", "Sustainability", _questions("sustainability", (
        ("How are direct and indirect energy use considered?", "Consider service needs, energy efficiency, and possible improvements."),
        ("Could alternative materials be considered?", "Consider material impacts on resource availability and end-of-life recycling."),
        ("Is the technology's lifespan realistic?", "Consider durability, modularity, repairability, and products that last."),
        ("What is the hidden impact across the technology's whole chain?", "Consider upstream suppliers and downstream effects across the lifecycle."),
        ("What improvements would you make to environmental sustainability?", "Consider energy, materials, lifespan, repair, and hidden impact."),
    ))),
    ChecklistTopic("future", "Future", _questions("future", (
        ("What could happen with this technology in the future?", "Consider what happens at large scale and how communities, habits, and norms change."),
        ("What is a utopian future scenario for this technology in 20–50 years?", "Use a story to explore a positive future and rethink the technology now."),
        ("What is a dystopian future scenario for this technology in 20–50 years?", "Use a story to explore a negative future and rethink the technology now."),
        ("Would you want to live in one of these scenarios, and why?", "Discuss different viewpoints and what they reveal."),
        ("What if another party buys or takes over the technology?", "Consider changed handling, buyout scenarios, and preserving original intentions."),
        ("What improvements would you make after considering future impact?", "Consider scenarios, societal change, ownership, technology, context, and use."),
    ))),
)

assert len(TICT_CHECKLIST) == 14
assert sum(len(topic.questions) for topic in TICT_CHECKLIST) == 69

QUESTION_LOOKUP = {
    question.id: (topic, question)
    for topic in TICT_CHECKLIST
    for question in topic.questions
}

def as_prompt_data() -> list[dict]:
    return [
        {
            "id": topic.id,
            "topic": topic.label,
            "questions": [
                {"id": question.id, "question": question.text, "guidance": question.guidance}
                for question in topic.questions
            ],
        }
        for topic in TICT_CHECKLIST
    ]

def checked_template() -> list[dict]:
    return [
        {
            "topic_id": topic.id,
            "topic": topic.label,
            "answered_count": 0,
            "question_count": len(topic.questions),
            "questions": [
                {"id": question.id, "question": question.text, "answered": False, "evidence": ""}
                for question in topic.questions
            ],
        }
        for topic in TICT_CHECKLIST
    ]
