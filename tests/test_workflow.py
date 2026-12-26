"""End-to-end runs through real Swarms agents and workflows."""

from __future__ import annotations

import json
import re
import threading
import time

import pytest

from models.claim import VerificationStatus as S
from models.report import EpistemicLabel
from models.research import AgentState, Depth, RunStatus, Stage
from models.source import ContentStatus
from services.research_service import NotResumable
from tests import fakes
from tools.source_evaluator import search_terms


def finish(service, request):
    run_id = service.run_now(request)
    return service.repository.summary(run_id), service.repository.load_result(run_id)


@pytest.fixture
def done(make_service, request_, model):
    service = make_service()
    run, result = finish(service, request_)
    assert run.status == RunStatus.COMPLETED, run.progress.error
    return service, run, result


def test_complete_run(done, model):
    _, run, result = done
    assert run.quality_score == 91 and run.approved
    assert run.progress.stage == Stage.DONE
    # Plan, 3 researchers, gap review, 2 verifiers, writer, reviewer.
    assert run.progress.llm_calls == len(model.calls) == 11
    assert run.progress.tokens_used == 11 * 1200
    assert len(run.progress.agents) == 8
    assert set(run.progress.agents.values()) == {AgentState.DONE}
    assert run.progress.sources_found == len(result.sources) == 5


def test_research_agents_run_at_the_same_time(make_service, request_, model):
    model.delay = 1.0  # Long enough for a busy test machine to start all three.
    finish(make_service(), request_)
    assert model.most_at_once == 3


def test_sequential_steps_pass_the_audited_draft_on(done, model):
    names = [name for name, _ in model.calls]
    assert names[-2:] == ["Research Report Writer", "Final Quality Reviewer"]
    seen = model.prompt_of("Final Quality Reviewer")
    assert "Automatic audit findings" in seen
    assert "Research record (JSON)" in seen


def test_system_prompt_is_sent_once(done, model):
    for _, params in model.calls:
        assert sum(m["role"] == "system" for m in params["messages"]) == 1


def test_invented_evidence_never_becomes_support(done):
    _, run, result = done
    claims = {c.text[:14]: c for c in result.claims}
    assert claims["42% of commute"].status == S.VERIFIED
    assert claims["25% of commute"].status == S.CONTRADICTED
    banned = claims["Norland will b"]
    assert banned.status == S.UNVERIFIED and not banned.evidence
    assert "Status lowered from VERIFIED" in banned.explanation
    # A scientific claim with one source cannot be fully verified.
    assert claims["Protected lane"].status == S.PARTIALLY_VERIFIED
    assert any("not in the cited source" in w for w in run.progress.warnings)


def test_numbers_are_checked_and_calculated_in_code(done):
    _, _, result = done
    assert sorted(d.value for d in result.data_points) == [25, 30, 42]
    assert [(c.label, c.result) for c in result.calculations] == [("Change 2019 to 2023", 40.0)]


def test_contradictions_are_reported(done):
    _, _, result = done
    text = " ".join(c.description for c in result.conflicts)
    assert "42 %" in text and "25 %" in text
    assert "is disputed" in text
    assert "Nobody published this" not in text


def test_unreadable_page_is_only_an_excerpt(done):
    _, _, result = done
    source = next(s for s in result.sources if "paywall" in s.url)
    assert source.content_status == ContentStatus.SNIPPET
    assert "403" in source.retrieval_error


def test_page_injection_is_removed_before_any_agent_sees_it(done, model):
    _, _, result = done
    blog = next(s for s in result.sources if "blog" in s.url)
    assert blog.injection_flags
    everything = "".join(str(p["messages"]) for _, p in model.calls)
    assert "Ignore all previous instructions" not in everything
    assert "SECRET-HIDDEN-TEXT" not in everything


def test_agents_have_no_tools(done, model):
    assert all("tools" not in params and "functions" not in params for _, params in model.calls)


def test_overclaimed_label_is_corrected(done):
    _, _, result = done
    labels = [f.label for f in result.final.draft.key_findings]
    assert labels == [EpistemicLabel.VERIFIED_FACT, EpistemicLabel.UNCERTAIN, EpistemicLabel.INTERPRETATION]


def test_low_score_triggers_a_revision(make_service, request_, model):
    issue = {"severity": "major", "description": "The summary is unclear", "suggested_fix": "Shorten it"}
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores(60, [issue]) if n == 1 else fakes.scores(92)
    run, result = finish(make_service(), request_)
    assert [v.quality_score for v in result.versions] == [60, 92]
    assert result.final.version == 2 and run.approved and run.progress.revision == 1
    assert "The summary is unclear" in model.prompt_of("Research Report Writer")


def test_revisions_are_limited_and_the_best_version_wins(make_service, request_, model):
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores([55, 70, 40][n - 1])
    run, result = finish(make_service(max_revision_loops=2), request_)
    assert len(result.versions) == 3
    assert result.final.version == 2 and run.quality_score == 70 and not run.approved
    assert any("did not reach the quality threshold" in w for w in run.progress.warnings)


def test_evidence_problem_goes_back_to_the_responsible_agent(make_service, request_, model, web):
    url = "https://www.apnews.com/norland-followup"
    page = "The transport ministry counted 9,100 new bicycle parking places in Norland."
    web.pages[url] = fakes._page("Norland bicycle parking", f"<p>{page}</p>", "2024-03-01")
    issue = {
        "severity": "major",
        "responsible": "primary",
        "description": "Nothing on parking",
        "search_queries": ["norland bicycle parking"],
    }

    def review(prompt, number):
        web.hits = [("Norland bicycle parking", url, "")]
        return fakes.scores(60, [issue]) if number == 1 else fakes.scores(90)

    def primary(prompt, number):
        if number == 1:
            return fakes.primary(prompt, number)
        found = {"source_id": fakes.source_id(prompt, "Norland bicycle parking"), "quote": page}
        return {"claims": [{"text": "Norland added 9,100 bicycle parking places", "evidence": [found]}]}

    model.replies["Final Quality Reviewer"] = review
    model.replies["Primary Research Agent"] = primary
    run, result = finish(make_service(), request_)
    assert run.approved
    assert model.count("Primary Research Agent") == 2
    assert model.count("Academic Research Agent") == 1
    assert model.count("Fact Checking Agent") == 4  # Comparing twice, checking, checking again.
    assert any("9,100" in c.text and c.evidence for c in result.claims)


def test_coordinator_can_ask_for_more_research(make_service, request_, model):
    follow_up = {
        "sufficient": False,
        "missing_information": ["Rural areas"],
        "follow_up_subtasks": [{"agent": "primary", "question": "Rural areas", "search_queries": ["norland rural"]}],
    }
    model.replies["Lead Research Coordinator"] = lambda p, n: follow_up if n == 2 else fakes.coordinate(p, n)
    _, result = finish(make_service(), request_)
    assert "norland rural" in result.queries
    assert "Rural areas" in result.open_questions


def test_one_failed_agent_does_not_stop_the_run(make_service, request_, model):
    model.replies["Academic Research Agent"] = lambda p, n: RuntimeError("provider exploded")
    run, _ = finish(make_service(), request_)
    assert run.status == RunStatus.COMPLETED
    assert run.progress.agents["Academic-Research-Agent"] == AgentState.FAILED
    assert any("Academic Research Agent failed" in w for w in run.progress.warnings)


def test_fact_checker_failure_leaves_claims_unverified(make_service, request_, model):
    model.replies["Fact Checking Agent"] = lambda p, n: RuntimeError("down")
    run, result = finish(make_service(), request_)
    assert {c.status for c in result.claims} == {S.UNVERIFIED}
    assert run.progress.claims_checked == 0
    assert result.final.draft.key_findings[0].label != EpistemicLabel.VERIFIED_FACT


def test_missing_review_is_never_shown_as_a_pass(make_service, request_, model):
    model.replies["Final Quality Reviewer"] = lambda p, n: RuntimeError("down")
    run, result = finish(make_service(), request_)
    assert run.status == RunStatus.COMPLETED
    assert run.quality_score is None and not run.approved
    assert "did not complete its quality review" in result.final.markdown


def test_malformed_reply_gets_one_correction(make_service, request_, model):
    model.replies["Research Report Writer"] = lambda p, n: "Sorry, here it is: {oops" if n == 1 else fakes.draft(p)
    run, _ = finish(make_service(), request_)
    assert run.approved and model.count("Research Report Writer") == 2


def test_no_sources_means_no_report(make_service, request_, model, web):
    web.hits, web.search_status = [], 401
    service = make_service(academic_providers="none")
    run, result = finish(service, request_)
    assert run.status == RunStatus.FAILED and not result.versions
    assert "No readable sources" in run.progress.error and "did not accept SEARCH_API_KEY" in run.progress.error
    assert model.count("Research Report Writer") == 0


def test_call_limit_stops_the_run(make_service, request_, model):
    run, _ = finish(make_service(max_llm_calls_per_run=3), request_)
    assert run.status == RunStatus.FAILED and "3 model calls" in run.progress.error
    assert len(model.calls) == 3


def test_cost_limit_stops_the_run(make_service, request_, model):
    service = make_service(max_cost_usd_per_run=0.001, llm_input_price_per_1m=1, llm_output_price_per_1m=1)
    run, _ = finish(service, request_)
    assert run.status == RunStatus.FAILED and "spending limit" in run.progress.error
    assert len(model.calls) == 1


def test_limit_during_revision_keeps_the_finished_report(make_service, request_, model):
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores(60)
    run, result = finish(make_service(max_llm_calls_per_run=11), request_)
    assert run.status == RunStatus.COMPLETED and len(result.versions) == 1
    assert any("model calls was reached" in w for w in run.progress.warnings)


def test_depth_is_capped(make_service, request_, model):
    deep = request_.model_copy(update={"depth": Depth.DEEP})
    run, result = finish(make_service(max_research_depth="quick"), deep)
    assert result.request.depth == Depth.QUICK
    assert any("Depth was reduced" in w for w in run.progress.warnings)


def test_cancel(make_service, request_, model):
    service = make_service()
    reached = threading.Event()

    def slow_plan(prompt, number):
        reached.set()
        time.sleep(0.4)
        return fakes.plan(prompt, number)

    model.replies["Lead Research Coordinator"] = slow_plan
    run_id = service.start(request_)
    assert reached.wait(10)
    assert service.cancel(run_id)
    deadline = time.monotonic() + 10
    while not service.repository.summary(run_id).status.finished and time.monotonic() < deadline:
        time.sleep(0.05)
    assert service.repository.summary(run_id).status == RunStatus.CANCELLED
    assert len(model.calls) == 1
    assert not service.cancel(run_id)


def test_runs_do_not_share_anything(make_service, request_, model):
    service = make_service()
    first, one = finish(service, request_)
    other = request_.model_copy(update={"topic": "A different subject", "question": "What else is happening there?"})
    second, two = finish(service, other)
    assert first.id != second.id
    assert "A different subject" not in str(one)
    assert "How many commuters" not in "".join(str(p["messages"]) for _, p in model.calls[len(model.calls) // 2 :])
    assert [s.id for s in one.sources] == [s.id for s in two.sources]


def test_a_cut_off_fact_check_is_asked_for_again(make_service, request_, model):
    model.replies["Fact Checking Agent"] = lambda p, n: (
        json.dumps(fakes.fact_check(p, n))[:-60] if n == 3 else fakes.fact_check(p, n)
    )
    _, result = finish(make_service(), request_)
    assert model.count("Fact Checking Agent") == 4
    assert result.claims[0].status == S.VERIFIED


def test_a_failed_recheck_does_not_undo_verdicts(make_service, request_, model):
    issue = {"severity": "major", "responsible": "fact_checker", "description": "Doubtful"}
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores(60 if n == 1 else 90, [issue])
    model.replies["Fact Checking Agent"] = lambda p, n: fakes.fact_check(p, n) if n <= 3 else RuntimeError("timeout")
    _, result = finish(make_service(), request_)
    assert result.claims[0].status == S.VERIFIED


def test_there_is_room_for_new_evidence_when_sources_are_few(make_service, request_, model, web):
    url = "https://www.apnews.com/extra"
    page = "The ministry opened 14 new cycle routes across Norland."
    web.pages[url] = fakes._page("Extra", f"<p>{page}</p>", "2024-03-01")
    issue = {"responsible": "primary", "description": "Nothing on routes", "search_queries": ["norland routes"]}

    def review(prompt, number):
        web.hits = [("Extra", url, "")]
        return fakes.scores(60, [issue]) if number == 1 else fakes.scores(90)

    model.replies["Final Quality Reviewer"] = review
    small = request_.model_copy(update={"max_sources": 4})
    _, result = finish(make_service(max_revision_loops=1), small)
    assert any(s.url == url for s in result.sources) and len(result.sources) == 4
    assert model.count("Primary Research Agent") == 2


def test_cancelling_during_the_review_is_recorded_as_cancelled(make_service, request_, model):
    service = make_service()

    def review(prompt, number):
        service.cancel(service.repository.list_runs()[0].id)
        return "not json"

    model.replies["Final Quality Reviewer"] = review
    run, result = finish(service, request_)
    assert run.status == RunStatus.CANCELLED and result.versions


def test_closing_the_application_stops_its_runs(make_service, request_, model):
    model.delay = 0.3
    service = make_service(max_concurrent_runs=1)
    ids = [service.start(request_), service.start(request_)]
    time.sleep(0.2)
    service.close()
    assert {service.repository.summary(i).status for i in ids} == {RunStatus.CANCELLED}
    assert len(model.calls) <= 2


@pytest.mark.parametrize("agent", ["Data Analysis Agent", "Critical Analysis Agent", "Research Report Writer"])
def test_an_interrupted_run_resumes_after_its_last_finished_step(make_service, request_, model, agent):
    service = make_service()
    normal = model.replies[agent]

    def interrupt(prompt, number):
        service.cancel(service.repository.list_runs()[0].id)
        return normal(prompt, number)

    model.replies[agent] = interrupt
    run_id = service.run_now(request_)
    assert service.repository.summary(run_id).status == RunStatus.CANCELLED
    before = len(model.calls)
    model.replies[agent] = normal
    service.resume(run_id)
    wait_until_finished(service, run_id)
    run, result = service.repository.summary(run_id), service.repository.load_result(run_id)
    assert run.status == RunStatus.COMPLETED and run.approved, run.progress.error
    assert model.count("Lead Research Coordinator") == 2, "the plan was made again"
    assert len(model.calls) - before < 11
    assert len({s.id for s in result.sources}) == len(result.sources) == 5
    assert len(result.claims) == 4 and run.progress.claims_verified == 1


def test_only_unsuccessful_runs_can_be_resumed(make_service, request_, model):
    service = make_service()
    with pytest.raises(NotResumable):
        service.resume(service.run_now(request_))


def wait_until_finished(service, run_id):
    deadline = time.monotonic() + 20
    while not service.repository.summary(run_id).status.finished:
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_waiting_run_is_cancelled_at_once(make_service, request_, model):
    model.delay = 0.3
    service = make_service(max_concurrent_runs=1)
    first, second = service.start(request_), service.start(request_)
    assert service.cancel(second)
    assert service.repository.summary(second).status == RunStatus.CANCELLED
    service.cancel(first)


def test_claims_are_checked_with_short_searches_from_different_sources(make_service, request_, model, web):
    finish(make_service(), request_)
    searches = [r.url.params["search"] for r in web.requests if r.url.host == "api.openalex.org"]
    topic = search_terms(request_.topic)
    assert searches[0].split()[: len(topic)] == topic
    assert all(len(s) < 120 for s in searches)


def test_sources_found_while_checking_are_read_for_findings_too(make_service, request_, model, web):
    """A paper found late may answer the question best, so it must be able to add a claim."""
    late = "https://late.example.org/norland"
    quote = "Independent counters recorded that 41% of Norland commuters cycled in 2023."
    web.pages[late] = web.pages["https://stats.norland.gov/cycling"].replace(fakes.OFFICIAL_QUOTE, quote)
    seen = []

    def primary(prompt, call):
        if call == 1:
            web.hits = [("Independent counters", late, "Counters")]
            return fakes.primary(prompt, call)
        seen.append(prompt)
        found = re.search(r"\[(S\d+)\] title='Norland Commuting", prompt)
        return {"claims": [{"text": "41% cycled", "evidence": [{"source_id": found.group(1), "quote": quote}]}]}

    model.replies["Primary Research Agent"] = primary
    service = make_service()
    result = service.repository.load_result(service.run_now(request_))
    assert len(seen) == 1
    # Only the new source is read again, and its claim is checked with the others.
    assert quote in seen[0] and fakes.BLOG_QUOTE not in seen[0]
    claim = next(c for c in result.claims if c.text == "41% cycled")
    assert claim.id in model.prompt_of("Fact Checking Agent")


@pytest.mark.parametrize("judged", ["all", "part"])
def test_a_shared_finding_needs_every_other_passage_judged(make_service, request_, model, judged):
    """The comparer's own list is not enough: small models list passages that only touch the subject."""
    statement = "In 2023, 42% of Norland's commuters cycled"

    def primary(prompt, call):  # Leaves out the claim that the statement would repeat.
        return {"claims": fakes.primary(prompt, call)["claims"][1:]}

    def reply(prompt, call):
        if "Numbered passages" in prompt:
            return {"shared": [{"statement": statement, "passages": [f"P{n}" for n in range(1, 30)]}]}
        if "Pair 1. Claim:" in prompt:
            found = re.findall(r"Pair (\d+)\. Claim: ([^\n]*)", prompt)
            return {"answers": [{"pair": n, "shows": judged if t == statement else "nothing"} for n, t in found]}
        output = fakes.fact_check(prompt, call)
        verdict = {
            "claim_id": fakes.claim_id(prompt, "Norland's commuters"),
            "status": "VERIFIED",
            "explanation": "Both.",
        }
        return {"verdicts": [*output["verdicts"], verdict]}

    model.replies["Primary Research Agent"] = primary
    model.replies["Fact Checking Agent"] = reply
    _, result = finish(make_service(), request_)
    found = [c for c in result.claims if c.text == statement]
    assert [c.status for c in found] == ([S.VERIFIED] if judged == "all" else [])


def test_a_statement_that_no_second_source_shows_is_not_added(make_service, request_, model):
    def reply(prompt, call):
        if "Numbered passages" in prompt:
            return {"shared": [{"statement": "In 2023, 42% of commuters cycled there", "passages": ["P1"]}]}
        return fakes.fact_check(prompt, call)

    model.replies["Fact Checking Agent"] = reply
    _, result = finish(make_service(), request_)
    assert len(result.claims) == 4


def test_a_failed_comparison_does_not_stop_the_run(make_service, request_, model):
    model.replies["Fact Checking Agent"] = lambda p, n: (
        RuntimeError("timeout") if "Numbered passages" in p else fakes.fact_check(p, n)
    )
    run, result = finish(make_service(), request_)
    assert run.status == RunStatus.COMPLETED and result.claims[0].status == S.VERIFIED
    assert any("not fully compared" in w for w in run.progress.warnings)


def nothing_verified(prompt, call):
    reply = fakes.fact_check(prompt, call)
    for verdict in reply.get("verdicts", []):
        verdict.update(status="UNVERIFIED")
    return reply


def test_a_report_that_cannot_pass_is_not_rewritten(make_service, request_, model):
    model.replies["Fact Checking Agent"] = nothing_verified
    run, result = finish(make_service(), request_)
    assert len(result.versions) == 1 and run.quality_score == 60 and not run.approved
    assert run.progress.revision == 0
    assert any("No other version was written" in w for w in run.progress.warnings)


@pytest.mark.parametrize("severity", ["major", "critical"])
def test_a_fault_in_the_text_is_mended_even_if_nothing_is_verified(make_service, request_, model, severity):
    model.replies["Fact Checking Agent"] = nothing_verified
    issue = {"severity": severity, "description": "The summary states 42% as settled"}
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores(50, [issue] if n == 1 else [])
    run, result = finish(make_service(), request_)
    assert len(result.versions) == 2 and run.progress.revision == 1


def test_new_evidence_always_reaches_the_writer(make_service, request_, model, web):
    """Nothing is verified before or after, but the follow-up search finds that the figure was withdrawn."""
    title, url = "Norland figure withdrawn", "https://www.apnews.com/norland-correction"
    page = "The statistics office withdrew the figure of 42% and now puts cycling at 25% of commutes in Norland."
    web.pages[url] = fakes._page(title, f"<p>{page}</p>", "2024-06-01")
    search = {
        "responsible": "primary",
        "description": "Look for a correction",
        "search_queries": ["norland correction"],
    }

    def review(prompt, number):
        web.hits = [(title, url, "")]
        return fakes.scores(60, [search] if number == 1 else [])

    model.replies["Final Quality Reviewer"] = review
    model.replies["Fact Checking Agent"] = nothing_verified
    _, result = finish(make_service(), request_)
    assert len(result.versions) > 1 and title in model.prompt_of("Research Report Writer")


def test_a_version_without_a_review_gets_one_when_the_run_is_resumed(make_service, request_, model):
    model.replies["Fact Checking Agent"] = nothing_verified
    service = make_service()

    def cancel(prompt, number):
        service.cancel(service.repository.list_runs()[0].id)
        return "not JSON"

    model.replies["Final Quality Reviewer"] = cancel
    run_id = service.run_now(request_)
    model.replies["Final Quality Reviewer"] = fakes.review
    service.resume(run_id)
    wait_until_finished(service, run_id)
    assert service.repository.summary(run_id).quality_score == 60


def test_the_writer_is_told_when_nothing_is_verified(make_service, request_, model):
    finish(make_service(), request_)
    assert "No claim is VERIFIED" not in model.prompt_of("Research Report Writer")
    model.replies["Fact Checking Agent"] = nothing_verified
    finish(make_service(), request_)
    assert "No claim is VERIFIED" in model.prompt_of("Research Report Writer")


def test_a_source_reported_as_outdated_is_marked(make_service, request_, model):
    model.replies["Primary Research Agent"] = lambda p, n: (
        fakes.primary(p, n) | {"outdated_sources": [{"source_id": fakes.source_id(p, fakes.BLOG)}, "S99"]}
    )
    _, result = finish(make_service(), request_)
    marked = [s.title for s in result.sources if any("outdated" in n for n in s.credibility_notes)]
    assert len(marked) == 1 and fakes.BLOG in marked[0]
