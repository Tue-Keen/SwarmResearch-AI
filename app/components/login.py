"""An optional password for the dashboard, on when DASHBOARD_PASSWORD is set."""

from __future__ import annotations

import secrets

import streamlit as st

from api.protection import RateLimiter
from config.settings import Settings

ATTEMPTS_PER_MINUTE = 5


@st.cache_resource
def _attempts() -> RateLimiter:
    # Shared by all visitors: a guesser could open a new session for every try.
    return RateLimiter(ATTEMPTS_PER_MINUTE)


def allowed(settings: Settings) -> bool:
    """True if this visitor may see the dashboard. Otherwise shows the password form."""
    expected = settings.dashboard_password.get_secret_value()
    if not expected or st.session_state.get("signed_in"):
        return True
    st.title("tueswarm")
    with st.form("sign_in"):
        given = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if seconds := _attempts().wait("sign-in"):
            st.error(f"Too many attempts. Try again in {seconds} seconds.")
        elif secrets.compare_digest(given.encode(), expected.encode()):
            st.session_state["signed_in"] = True
            st.rerun()
        else:
            st.error("That password is not right.")
    return False
