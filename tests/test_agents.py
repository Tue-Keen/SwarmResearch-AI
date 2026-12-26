"""Agent configuration, planning, claim extraction, data analysis, writing and review rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from swarms import Agent

from agents import (
    academic_researcher,
    coordinator,
    critical_analyst,
    data_analyst,
    fact_checker,
    quality_reviewer,
    report_writer,
    researcher,
)
from agents.base import AgentReplyError, parse_reply, reply_schema
from models.claim import Claim, ClaimCategory, Evidence, VerificationStatus
from models.report import AuditResult, EpistemicLabel, QualityReview, ReportDraft, ResearchResult
from models.research import (
    DEPTH_PROFILES,
    Calculation,
    ClaimDraft,
    Conflict,
    CoordinatorReview,
    DataPoint,
    Depth,
    PrimaryFindings,
    ResearchPlan,
    ResearchRequest,
)
from orchestration.agent_manager import AgentManager, GuardedLLM
from orchestration.state_manager import RunGuard, StateManager
from tests import fakes
from tests.conftest import make_source
from tools.citation_manager import cited_ids

SPECS = [
    coordinator.PLANNER,
    coordinator.REVIEWER,
    researcher.SPEC,
    academic_researcher.SPEC,
    data_analyst.SPEC,
    fact_checker.SPEC,
    critical_analyst.SPEC,
    report_writer.SPEC,
    quality_reviewer.SPEC,
]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: f"{s.name}-{s.output.__name__}")
def test_each_agent_is_a_configured_swarms_agent(spec, make_settings):
    settings = make_settings(max_agent_loops=1, llm_max_output_tokens=1234, openai_base_url="http://localhost:1/v1")
    state = StateManager()
    agent = AgentManager(settings, RunGuard(settings, state), state).create(spec)
    assert isinstance(agent, Agent) and isinstance(agent.llm, GuardedLLM)
    assert agent.agent_name == spec.name and agent.max_loops == 1
    assert "Never add facts" in agent.system_prompt and next(iter(spec.output.model_fields)) in agent.system_prompt
    assert not agent.tools
    # Swarms leaves certificate checks off unless told otherwise.
    assert agent.llm.ssl_verify is True
    assert agent.llm.max_tokens == 1234
    assert agent.llm.model_name == "openai/test-model"
    assert agent.llm.base_url == "http://localhost:1/v1"


def test_there_are_eight_agents():
    assert len({s.name for s in SPECS}) == 8


# --- Replies ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"sufficient": true}',
        '```json\n{"sufficient": true}\n```',
        '<think>{"sufficient": false}</think>Here you go: {"sufficient": true} Hope it helps.',
        '{"sufficient": true, "concerns": null, "surprise": 1}',
    ],
)
def test_reply_parsing(raw):
    review = parse_reply(raw, CoordinatorReview)
    assert review.sufficient and review.concerns == []


@pytest.mark.parametrize("raw", ["no json", '{"sufficient": tru', "{}", '{"outer": {"sufficient": true}}'])
def test_unusable_replies_are_rejected(raw):
    with pytest.raises(AgentReplyError):
        parse_reply(raw, CoordinatorReview)


# --- Task generation --------------------------------------------------------------------------


def test_plan_is_limited_and_covers_every_research_agent(request_):
    plan = ResearchPlan(interpretation="x", subtasks=[{"agent": "primary", "question": "only one"}])
    done = coordinator.complete_plan(plan, request_, DEPTH_PROFILES[Depth.STANDARD])
    assert {t.agent for t in done.subtasks} == {"primary", "academic", "data"}
    many = ResearchPlan(interpretation="x", subtasks=[{"question": str(i)} for i in range(20)])
    assert len(coordinator.complete_plan(many, request_, DEPTH_PROFILES[Depth.QUICK]).subtasks) == 3


# --- Claim extraction -------------------------------------------------------------------------


def draft(text, source_id="S1", quote="The bridge carried 900 trams a day.", **fields):
    return ClaimDraft(text=text, evidence=[Evidence(source_id=source_id, quote=quote)], **fields)


def test_claims_keep_only_real_quotes(registry):
    registry.add(make_source(content="The bridge carried 900 trams a day."))
    claims: list[Claim] = []
    added, rejected, _ = researcher.merge_claims(
        claims,
        [
            draft("The bridge carried 900 trams daily"),
            draft("It was painted blue", quote="It was painted blue in 1950."),
        ],
        "agent",
        registry,
        10,
    )
    assert [c.id for c in added] == ["C1", "C2"] and rejected == 1
    assert claims[0].evidence[0].located and claims[1].evidence == []


def test_repeated_claims_merge_but_different_ones_do_not(registry):
    registry.add(make_source(content="The bridge carried 900 trams a day."))
    claims: list[Claim] = []
    drafts = [
        draft("The bridge carried 900 trams a day"),
        draft("The bridge carried 900 trams a day."),
        draft("The bridge carried 800 trams a day"),
        draft("The bridge never carried 900 trams a day"),
    ]
    researcher.merge_claims(claims, drafts, "agent", registry, 10)
    assert len(claims) == 3
    assert len(claims[0].evidence) == 1


def test_claim_limit(registry):
    claims: list[Claim] = []
    researcher.merge_claims(claims, [draft(f"Claim number {i}") for i in range(9)], "agent", registry, 4)
    assert len(claims) == 4


def test_sensitive_claims_are_recognised_even_if_labelled_general():
    assert researcher.classify_claim("The drug halves mortality", ClaimCategory.GENERAL) == ClaimCategory.HEALTH
    assert researcher.classify_claim("The tower is tall", ClaimCategory.GENERAL) == ClaimCategory.GENERAL


# --- Data analysis ----------------------------------------------------------------------------


def point(id_="D1", value=5.0, quote="Output was 5 tonnes in 2020.", source="S1", period="2020", unit="tonnes"):
    return DataPoint(id=id_, metric="Output", period=period, value=value, unit=unit, source_id=source, quote=quote)


def test_numbers_must_be_in_the_quote_and_the_source(registry):
    registry.add(make_source(content="Output was 5 tonnes in 2020. Exports reached 2.5 million crates."))
    kept, _, rejected = data_analyst.check_data_points(
        [
            point("D1"),
            point("D2", value=6, period="2021"),
            point("D3", quote="Output was 9 tonnes in 2021.", value=9, period="2021"),
            point("D4", value=2_500_000, quote="Exports reached 2.5 million crates.", period="x"),
            point("D5", source="S9"),
        ],
        [],
        registry,
    )
    assert [p.value for p in kept] == [5, 2_500_000] and rejected == 3


@pytest.mark.parametrize(
    ("operation", "values", "expected"),
    [
        ("difference", (30, 42), 12),
        ("percent_change", (30, 42), 40),
        ("ratio", (42, 21), 2),
        ("sum", (1, 2, 3), 6),
        ("mean", (1, 2, 3), 2),
    ],
)
def test_calculations(operation, values, expected):
    points = [point(f"D{i}", value=v) for i, v in enumerate(values)]
    ids = {p.id: p.id for p in points}
    [result] = data_analyst.calculate([Calculation(label="x", operation=operation, inputs=list(ids))], points, ids)
    assert result.result == expected


def test_invalid_calculations_are_skipped():
    points = [point("D1", value=0), point("D2", value=4), point("D3", value=4, unit="litres")]
    ids = {p.id: p.id for p in points}
    asked = [
        Calculation(label="divide by zero", operation="percent_change", inputs=["D1", "D2"]),
        Calculation(label="mixed units", operation="sum", inputs=["D2", "D3"]),
        Calculation(label="unknown input", operation="sum", inputs=["D2", "D8"]),
    ]
    assert data_analyst.calculate(asked, points, ids) == []


def test_numeric_contradictions():
    a, b = point("D1", value=100), point("D2", value=150, source="S2")
    close, other_year = point("D3", value=102, source="S3"), point("D4", value=900, source="S4", period="1990")
    found = data_analyst.numeric_conflicts([a, b, close, other_year])
    assert [c.source_ids for c in found] == [["S1", "S2"], ["S2", "S3"]]


# --- Writing and review -----------------------------------------------------------------------


@pytest.fixture
def result(request_, registry):
    registry.add(make_source(content="The share was 42.4% in 2023."))
    verified = Claim(id="C1", text="42.4%", status=VerificationStatus.VERIFIED)
    verified.evidence = [Evidence(source_id="S1", quote="The share was 42.4% in 2023.", located=True)]
    unverified = Claim(id="C2", text="nobody knows")
    return ResearchResult(request=request_, sources=registry.all(), claims=[verified, unverified])


def make_draft(**changes) -> ReportDraft:
    return ReportDraft(
        **(
            fakes.draft("")
            | {"key_findings": [{"statement": "Fine [S1]", "claim_ids": ["C1"]}]}
            | {
                name: "Nothing to add."
                for name in (
                    "executive_summary",
                    "supporting_evidence",
                    "statistical_analysis",
                    "conflicting_evidence",
                    "conclusions",
                )
            }
            | changes
        )
    )


def test_audit_accepts_a_faithful_draft(result):
    clean, audit = report_writer.audit_draft(make_draft(executive_summary="It was 42% in 2023 [S1]."), result)
    assert audit.clean and audit.score_cap == 100
    assert clean.executive_summary == "It was 42% in 2023 [S1]."


def test_audit_catches_invented_material(result):
    text = "It was 97% [S1, S42]. See [the study](https://fake.example/x) or https://made.up/y."
    clean, audit = report_writer.audit_draft(make_draft(executive_summary=text), result)
    assert "S42" not in clean.executive_summary and "http" not in clean.executive_summary
    assert "[S1]" in clean.executive_summary
    assert "S42" in audit.unknown_citations and audit.unsupported_numbers == ["97"]
    assert audit.score_cap == 70
    assert {i.severity for i in quality_reviewer.audit_issues(audit)} == {"critical"}


def test_audit_labels(result):
    findings = [
        {"statement": "A [S1]", "label": "verified_fact", "claim_ids": ["C1"]},
        {"statement": "B", "label": "verified_fact", "claim_ids": ["C2"]},
        {"statement": "C", "label": "verified_fact", "claim_ids": ["C404"]},
        {"statement": "D", "label": "verified_fact", "claim_ids": ["C1"]},
    ]
    clean, audit = report_writer.audit_draft(make_draft(key_findings=findings), result)
    L = EpistemicLabel
    assert [f.label for f in clean.key_findings] == [L.VERIFIED_FACT, L.UNSUPPORTED, L.UNCERTAIN, L.VERIFIED_FACT]
    assert clean.key_findings[3].statement == "D [S1]"
    assert audit.uncited_findings == ["C"]


def test_quality_score_cannot_outrun_the_evidence():
    review = QualityReview(**fakes.scores(95))
    assert quality_reviewer.final_score(review, AuditResult()) == 95
    assert quality_reviewer.final_score(review, AuditResult(score_cap=70)) == 70
    review.scores.factual_accuracy = 40
    assert quality_reviewer.final_score(review, AuditResult()) == 50


def test_a_critical_issue_blocks_approval():
    review = QualityReview(**fakes.scores(95, [{"severity": "critical", "description": "Wrong"}]))
    assert not quality_reviewer.is_approved(95, review, 85)
    assert quality_reviewer.is_approved(85, QualityReview(**fakes.scores(85)), 85)


# --- Regressions --------------------------------------------------------------------------------


def test_a_cut_off_reply_is_an_error_not_an_empty_answer():
    whole = json.dumps(fakes.primary("", 1))
    assert len(parse_reply(whole, PrimaryFindings).claims) == 3
    for raw in (whole[:-60], whole[:200], json.dumps([{"claims": []}]), '{"results": [1]}'):
        with pytest.raises(AgentReplyError):
            parse_reply(raw, PrimaryFindings)


def test_one_bad_item_does_not_cost_the_rest():
    claims = [
        {"text": "good", "category": "economic", "evidence": [{"source_id": "S1", "quote": "q", "stance": None}]},
        {"evidence": []},
    ]
    findings = parse_reply(json.dumps({"claims": claims}), PrimaryFindings)
    assert [c.text for c in findings.claims] == ["good"]
    assert findings.claims[0].category == ClaimCategory.GENERAL
    with pytest.raises(AgentReplyError):
        parse_reply(json.dumps({"claims": claims[1:]}), PrimaryFindings)


def test_schema_asks_for_every_field_except_the_ones_code_sets():
    schema = reply_schema(PrimaryFindings)
    assert set(schema["required"]) == set(PrimaryFindings.model_fields)
    assert '"located"' not in json.dumps(schema)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (
            "Commuting by bicycle increased between the two surveys",
            "Commuting by bicycle decreased between the two surveys",
        ),
        ("Vitamin D lowers the risk of early death", "Vitamin C lowers the risk of early death"),
        ("The US has higher rates than the UK", "The UK has higher rates than the US"),
    ],
)
def test_opposite_claims_are_never_merged(a, b):
    assert not researcher.same_claim(a, b)


def test_important_claims_replace_unimportant_ones_when_the_list_is_full(registry):
    claims: list[Claim] = []
    researcher.merge_claims(claims, [draft(f"Minor {i}", importance="low") for i in range(3)], "a", registry, 3)
    claims[2].checked = True
    added, _, left_out = researcher.merge_claims(claims, [draft("Major", importance="high")], "a", registry, 3)
    assert [c.text for c in added] == ["Major"] and left_out == 1
    assert len(claims) == 3 and len({c.id for c in claims}) == 3 and claims[1].text == "Minor 2"


def test_two_values_without_a_period_stay_separate(registry):
    registry.add(make_source(content="The share was 30% in 2019 and 42% in 2023."))
    quote = "The share was 30% in 2019 and 42% in 2023"
    points = [point("D1", 30, quote, period="", unit="%"), point("D2", 42, quote, period="", unit="%")]
    kept, ids, _ = data_analyst.check_data_points(points, [], registry)
    [result] = data_analyst.calculate(
        [Calculation(label="x", operation="percent_change", inputs=["D1", "D2"])], kept, ids
    )
    assert result.result == 40


def test_currencies_and_undated_figures_are_not_conflicts():
    dollars, euros = point("D1", 100, unit="$"), point("D2", 80, source="S2", unit="\u20ac")
    undated = [point("D3", 100, period=""), point("D4", 50, source="S2", period="")]
    assert data_analyst.numeric_conflicts([dollars, euros, *undated]) == []


@pytest.mark.parametrize(
    ("value", "unit", "quote", "accepted"),
    [
        (5_000_000, "tonnes", "Output was 5 tonnes in 2020", False),
        (5, "million tonnes", "Output was 5 million tonnes in 2020", True),
        (2.5, "million crates", "Exports reached 2,500,000 crates", True),
        (3, "%", "Unemployment rose to 3", False),
    ],
)
def test_scale_must_be_stated(registry, value, unit, quote, accepted):
    text = "Output was 5 tonnes in 2020. Output was 5 million tonnes in 2020. Exports reached 2,500,000 crates. Unemployment rose to 35%."
    registry.add(make_source(content=text))
    kept, _, _ = data_analyst.check_data_points([point("D1", value, quote, unit=unit)], [], registry)
    assert bool(kept) is accepted


@pytest.mark.parametrize(
    ("source", "written"),
    [
        ("2,500,000 people", "2.5 million"),
        ("2.5 million people", "2,500,000"),
        ("2,487,312 people", "2.5 million"),
        ("a rate of 42.5%", "43%"),
        ("a rate of 0.456", "0.46"),
        ("Forty-two percent agreed", "42%"),
        ("nothing", "10,000 steps"),
    ],
)
def test_faithful_numbers_are_not_flagged(result, source, written):
    result.sources[0].content = source
    result.request = result.request.model_copy(update={"question": "Is walking 10,000 steps useful?"})
    _, audit = report_writer.audit_draft(make_draft(executive_summary=f"It was {written} [S1]."), result)
    assert audit.unsupported_numbers == []


def test_wrong_numbers_are_still_flagged(result):
    result.sources[0].content = "2.5 million people, a rate of 42.5%"
    text = "It was 3.5 million, 44% and 250,000 [S1]."
    _, audit = report_writer.audit_draft(make_draft(executive_summary=text, title="Up 999%"), result)
    assert audit.unsupported_numbers == ["999", "3.5 million", "44", "250,000"]


def test_finding_labels_with_odd_claim_ids(result):
    findings = [
        {"statement": "A [S1]", "label": "verified_fact", "claim_ids": ["[C1]"]},
        {"statement": "B [S1]", "label": "verified_fact", "claim_ids": ["C1", "C404"]},
    ]
    clean, _ = report_writer.audit_draft(make_draft(key_findings=findings), result)
    assert [f.label for f in clean.key_findings] == [EpistemicLabel.VERIFIED_FACT, EpistemicLabel.UNCERTAIN]


def test_invented_conflicts_are_dropped(result, registry):
    conflicts = [
        Conflict(description="A WHO study of 48,211 people disagrees", source_ids=["S1"]),
        Conflict(description="The sources define the share differently (S9)", source_ids=["S1"]),
    ]
    [kept] = critical_analyst.check_conflicts(conflicts, registry, report_writer.known_numbers(result))
    assert kept.description.startswith("The sources define") and "S9" not in kept.description


def test_sources_without_text_are_not_offered_to_the_writer(result):
    result.sources.append(make_source("https://x.org/none", title="Bare metadata", id="S2"))
    assert "Bare metadata" not in report_writer.research_record(result)


def test_a_real_reply_from_a_small_local_model(request_, registry):
    """Written by Gemma 4 E4B in LM Studio, from two invented abstracts. It overstated both labels."""
    registry.add(
        make_source(
            "https://doi.org/10.1/a",
            "We studied 120 students. After 30 days, the spaced group recalled 64% of the words and the massed group recalled 41%.",
        )
    )
    registry.add(
        make_source(
            "https://doi.org/10.1/b", "In 86 adults, spaced practice gave no advantage on a test taken the same day."
        )
    )
    partial = VerificationStatus.PARTIALLY_VERIFIED
    claims = [
        Claim(id="C1", text="a", status=partial),
        Claim(id="C2", text="b", status=partial),
        Claim(id="C3", text="c"),
    ]
    result = ResearchResult(request=request_, sources=registry.all(), claims=claims)
    raw = (Path(__file__).parent / "data" / "gemma_4_e4b_report.txt").read_text(encoding="utf-8")
    clean, audit = report_writer.audit_draft(parse_reply(raw, ReportDraft), result)
    assert audit.clean and audit.nothing_verified and audit.score_cap == 60
    assert [f.label for f in clean.key_findings] == [EpistemicLabel.UNCERTAIN] * 2
    assert len(audit.relabelled_findings) == 2


def test_a_claim_repeated_with_a_citation_mark_is_merged(registry):
    """Gemma returned the same finding twice, once "described as" and once with [S1] at the end."""
    claims = []
    drafts = [
        draft("Spacing is described as a key component of the model."),
        draft("Spacing is a key component of the model [S1]."),
        draft("Spacing is not a key component of the model [S1, S2]."),
    ]
    researcher.merge_claims(claims, drafts, "agent", registry, 10)
    assert len(claims) == 2 and "[S" not in "".join(c.text for c in claims)


def test_pointing_words_do_not_make_a_new_claim():
    assert researcher.same_claim("Accuracy degrades below that level", "Accuracy degrades below this level.")


@pytest.fixture
def supported():
    """C1 rests on one source, C2 on two, C3 is not verified."""
    quote = "Accuracy drops noticeably at 3 bits."
    sources = [make_source(f"https://site{n}.example/x", quote, id=f"S{n}", title=f"Post {n}") for n in (1, 2)]

    def claim(number, status, *ids):
        evidence = [Evidence(source_id=i, quote=quote, located=True) for i in ids]
        return Claim(id=f"C{number}", text=f"Statement {'abc'[number - 1]}", status=status, evidence=evidence)

    S = VerificationStatus
    claims = [claim(1, S.VERIFIED, "S1"), claim(2, S.VERIFIED, "S1", "S2"), claim(3, S.UNVERIFIED, "S1", "S2")]
    request = ResearchRequest(topic="Quantization", question="How low can the bits go?")
    return ResearchResult(request=request, sources=sources, claims=claims)


def test_the_writer_gets_the_best_supported_claims_first(supported):
    assert [(c.id, n) for c, n in report_writer.by_support(supported)] == [("C2", 2), ("C1", 1), ("C3", 2)]
    record = report_writer.research_record(supported)
    assert record.index('"C2"') < record.index('"C1"') < record.index('"C3"')


@pytest.mark.parametrize(("named", "expected"), [("C1", ["C2", "C1"]), ("[C2]", ["C2"])])
def test_the_best_supported_claim_is_always_a_key_finding(supported, named, expected):
    finding = {"statement": "Something [S1]", "label": "verified_fact", "claim_ids": [named]}
    clean, audit = report_writer.audit_draft(make_draft(key_findings=[finding]), supported)
    assert [f.claim_ids[0] for f in clean.key_findings] == expected
    assert all(cited_ids(f.statement) for f in clean.key_findings) and not audit.uncited_findings


@pytest.mark.parametrize(
    ("statement", "label"),
    [
        ("Quantization to 4 bits keeps good accuracy in some settings [S1]", "verified_fact"),
        ("In some settings, 4-bit models stay about as accurate, as the sources agree [S1]", "verified_fact"),
        ("4 bits keeps good accuracy, such as within 0.5 points for an OPT-175B model [S1]", "uncertain"),
        ("GPTQ-X at 4 bits keeps good accuracy [S1]", "uncertain"),
    ],
)
def test_a_detail_added_to_a_verified_claim_is_not_a_verified_fact(request_, registry, statement, label):
    """Gemma put figures from a partly verified claim into a finding that named only the verified one."""
    text = "Quantization to 4 bits keeps good accuracy. GPTQ-X on OPT-175B was within 0.5 points."
    registry.add(make_source("https://one.example/a", text))
    claim = Claim(
        id="C1",
        text="Quantization to 4 bits keeps good accuracy in some settings",
        status=VerificationStatus.VERIFIED,
        evidence=[Evidence(source_id="S1", quote="Quantization to 4 bits keeps good accuracy.", located=True)],
    )
    result = ResearchResult(request=request_, sources=registry.all(), claims=[claim])
    finding = {"statement": statement, "label": "verified_fact", "claim_ids": ["C1"]}
    clean, _ = report_writer.audit_draft(
        ReportDraft.model_validate(fakes.draft("") | {"key_findings": [finding]}), result
    )
    assert [f.label for f in clean.key_findings][-1] == label
    # The verified claim itself is still reported as one.
    assert clean.key_findings[0].label == "verified_fact" and "0.5" not in clean.key_findings[0].statement


def test_the_record_leaves_out_nothing_but_empty_fields(supported):
    ending = "but only in adults under 40."
    supported.claims[1].evidence[0].quote = "It lowered the relapse rate. " * 15 + ending
    supported.academic.papers = []
    record = report_writer.research_record(supported)
    data = json.loads(record.partition("\n")[2])
    assert ending in record and "papers" not in data and "flags" not in data["claims"][0]
    assert data["sources"][0]["primary"] is False
    unsupported = next(c for c in data["claims"] if c["id"] == "C3")
    assert unsupported["status"] == "UNVERIFIED" and "independent_sources" in unsupported


def test_a_claim_added_by_the_audit_has_its_numbers_checked(request_, registry):
    registry.add(make_source("https://one.example/a", "42% of commuters cycled to work."))
    evidence = [Evidence(source_id="S1", quote="42% of commuters cycled to work.", located=True)]
    for year, unknown in ((2031, ["2031"]), (None, [])):
        text = "42% of commuters cycled to work" + (f" in {year}" if year else "")
        claim = Claim(id="C1", text=text, status=VerificationStatus.VERIFIED, evidence=evidence)
        result = ResearchResult(request=request_, sources=registry.all(), claims=[claim])
        clean, audit = report_writer.audit_draft(make_draft(), result)
        assert clean.key_findings[0].statement.startswith(text)
        assert audit.unsupported_numbers == unknown and audit.score_cap == (70 if unknown else 100)


def test_a_finding_that_only_has_evidence_against_it_cites_that(request_, registry):
    registry.add(make_source("https://one.example/a", "Rents fell."))
    against = Evidence(source_id="S1", quote="Rents fell.", stance="contradicts", located=True)
    claim = Claim(id="C1", text="Rents rose", status=VerificationStatus.CONTRADICTED, evidence=[against])
    result = ResearchResult(request=request_, sources=registry.all(), claims=[claim])
    finding = {"statement": "Whether rents rose is disputed", "label": "uncertain", "claim_ids": ["C1"]}
    clean, audit = report_writer.audit_draft(make_draft(key_findings=[finding]), result)
    assert not audit.uncited_findings and clean.key_findings[0].statement.endswith("[S1]")
