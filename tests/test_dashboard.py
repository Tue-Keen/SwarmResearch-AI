"""The Streamlit pages, run headlessly."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import services.research_service as module

MAIN = str(Path(__file__).parent.parent / "app" / "main.py")


@pytest.fixture
def open_page(monkeypatch):
    def build(service, **params) -> AppTest:
        monkeypatch.setattr("app.dashboard.get_service", lambda: service)
        page = AppTest.from_file(MAIN, default_timeout=30)
        for name, value in params.items():
            page.query_params[name] = value
        page.run()
        assert not page.exception, page.exception
        return page

    return build


def text(page: AppTest) -> str:
    kinds = (page.title, page.subheader, page.markdown, page.caption, page.info, page.warning, page.error)
    return "\n".join(str(e.value) for kind in kinds for e in kind)


def test_empty_home_and_setup_problems(make_service, open_page):
    page = open_page(make_service(openai_model=""))
    assert "No research yet" in text(page) and "OPENAI_MODEL is not set" in text(page)


def test_results_page(make_service, open_page, request_):
    service = make_service()
    run_id = service.run_now(request_)
    assert "Norland cycling" in text(open_page(service))
    page = open_page(service, view="run", run=run_id)
    shown = text(page)
    assert {m.label: m.value for m in page.metric}["Quality score"] == "91/100"
    for expected in ("Executive summary", "Main findings", "Verified (1)", "Contradicted (1)", "Unverified (1)"):
        assert expected in shown


def test_live_page_shows_recorded_state(make_service, open_page, request_):
    service = make_service()
    run_id = service.repository.create(request_)
    page = open_page(service, view="run", run=run_id)
    assert "Waiting to start" in text(page)
    assert {m.label: m.value for m in page.metric}["Sources found"] == "0"
    page.main.button[-1].click().run()
    assert service.repository.cancel_requested(run_id)


def test_form_starts_a_run(make_service, open_page):
    service = make_service()
    page = open_page(service, view="new")
    page.text_input[0].input("Norland cycling")
    page.text_area[0].input("too short")
    page.main.button[-1].click().run()
    assert "Research question" in text(page) and not service.repository.list_runs()
    page.text_area[0].input("How many commuters in Norland cycle to work?")
    page.main.button[-1].click().run()
    [run] = service.repository.list_runs()
    assert run.topic == "Norland cycling"


def test_compare_page(make_service, open_page, request_):
    service = make_service()
    assert "at least two runs" in text(open_page(service, view="compare"))
    service.run_now(request_)
    service.run_now(request_)
    assert "Claims in both (4)" in text(open_page(service, view="compare"))


def test_deleted_run(make_service, open_page):
    assert "no longer exists" in text(open_page(make_service(), view="run", run="gone"))


def test_dashboard_and_api_share_one_service_factory():
    from app import dashboard

    assert dashboard.get_service is module.get_service
