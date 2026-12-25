"""Agent 1: plans the research and questions what comes back."""

from __future__ import annotations

from agents.base import AgentSpec
from models.claim import Claim
from models.report import ResearchResult
from models.research import CoordinatorReview, DepthProfile, ResearchPlan, ResearchRequest, Subtask

PLANNER = AgentSpec(
    key="coordinator",
    name="Lead-Research-Coordinator",
    description="You plan the work of a research team.",
    instructions="""
Interpret the question, judge how complex it is, and break it into subtasks. Give each to one agent:
- primary: official publications, original documents and reputable journalism
- academic: research papers
- data: statistics and datasets
Write short, specific search queries, as you would type them into a search engine. Include at
least one query that could turn up evidence against the obvious answer. You have no sources
yet, so state no findings.
""",
    output=ResearchPlan,
)

REVIEWER = AgentSpec(
    key="coordinator",
    name="Lead-Research-Coordinator",
    description="You check the research team's work before it goes to fact-checking.",
    instructions="""
Do not accept conclusions just because an agent stated them. Look for claims that rest on one
weak source, parts of the question nobody answered, and missing opposing views. If more research
would help, give follow-up subtasks with new search queries that differ from those already used.
""",
    output=CoordinatorReview,
)


def plan_task(request: ResearchRequest, profile: DepthProfile, today: str) -> str:
    preferred = ", ".join(request.preferred_source_types) or "no preference"
    return (
        f"Today is {today}.\nTopic: {request.topic}\nQuestion: {request.question}\n"
        f"Depth: {request.depth}. Preferred source types: {preferred}.\n"
        f"Return at most {profile.max_subtasks} subtasks, each with up to "
        f"{profile.queries_per_subtask} search queries."
    )


def complete_plan(plan: ResearchPlan, request: ResearchRequest, profile: DepthProfile) -> ResearchPlan:
    """Enforce limits, and make sure each research agent has something to do."""
    tasks = plan.subtasks[: profile.max_subtasks]
    covered = {t.agent for t in tasks}
    for agent in ("primary", "academic", "data"):
        if agent not in covered and len(tasks) < profile.max_subtasks:
            suffix = " statistics" if agent == "data" else ""
            tasks.append(Subtask(agent=agent, question=request.question, search_queries=[request.topic + suffix]))
    return plan.model_copy(update={"subtasks": tasks})


def review_task(result: ResearchResult, claims: list[Claim]) -> str:
    lines = [f"Question: {result.request.question}", "", "Queries already used:"]
    lines += [f"- {q}" for q in result.queries]
    lines += ["", "Claims reported so far, with the number of quotes that software located:"]
    for claim in claims:
        origins = ", ".join(sorted({e.source_id for e in claim.evidence})) or "none"
        lines.append(f"- {claim.text} (sources: {origins}; located quotes: {len(claim.located_evidence())})")
    lines += ["" if claims else "- none", f"Data points: {len(result.data_points)}"]
    lines += [f"Open question from an agent: {q}" for q in result.open_questions]
    return "\n".join(lines)
