"""Tests for the contribution policy rules."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from _policy import (  # noqa: E402
    HIDDEN_REPLY_MARKER,
    INACTIVE_WARNING_MARKER,
    claim_release_action,
    gate_decision,
    has_ai_disclosure,
    hidden_comment_reply,
    inactive_draft_action,
    inactive_draft_warning,
    referenced_numbers,
    unreviewed_ai_sweep,
    unreviewed_ai_update,
)

NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)
PR_DISCLOSURE = (
    "> This pull request includes code written with the assistance of AI.\n"
    "> The code has **not yet been reviewed** by a human."
)
COMMENT_DISCLOSURE = (
    "> This comment was written with the assistance of AI.\n"
    "> It has **not yet been reviewed** by a human."
)


@pytest.mark.parametrize(
    "text",
    [
        PR_DISCLOSURE,
        COMMENT_DISCLOSURE,
        "Fix.\n\nThe code has not yet been reviewed by a human.",
        "The code has __not yet been reviewed__ by a human.",
        "> The code has not yet been\n> reviewed by a human.",
        "the code has NOT YET BEEN REVIEWED BY A HUMAN",
    ],
)
def test_has_ai_disclosure(text):
    """Test the automated disclosure is found in its written variants."""
    assert has_ai_disclosure(text)


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "I used Claude Code to write the tests and reviewed every change.",
        "This has been reviewed by a human.",
        "<!-- The code has not yet been reviewed by a human. -->",
    ],
)
def test_has_ai_disclosure_absent(text):
    """Test text without the disclosure, or with it in a comment, is not matched."""
    assert not has_ai_disclosure(text)


def test_referenced_numbers():
    """Test issue references are found and template comments ignored."""
    text = (
        "<!--\nExample: Fixes #1234. See also #3456.\n-->\n"
        "Fixes #12, see aeon-toolkit/aeon#34 and "
        "https://github.com/aeon-toolkit/aeon/issues/56.\n"
        "#### Heading, other/repo#78, abc#90 and https://github.com/other/repo/issues/91"
    )
    assert referenced_numbers(text) == {12, 34, 56}
    assert referenced_numbers(None) == set()


def test_gate_decision():
    """Test the assigned issue check outcomes."""
    assert gate_decision("alice", [(1, ["Alice"])]) == ("pass", None, None)
    assert gate_decision("alice", [(1, ["bob"]), (2, ["alice"])]) == (
        "pass",
        None,
        None,
    )
    assert gate_decision("alice", []) == ("no_issue", None, None)
    assert gate_decision("alice", [(1, ["bob"]), (2, [])]) == ("unassigned", 2, None)
    assert gate_decision("alice", [(1, ["bob", "carol"])]) == (
        "assigned_other",
        1,
        "bob",
    )


@pytest.mark.parametrize(
    "has_disclosure, label_present, removed_by_maintainer, expected",
    [
        (True, False, False, "add"),
        (True, False, True, "none"),
        (True, True, False, "none"),
        (False, True, False, "remove"),
        (False, False, False, "none"),
    ],
)
def test_unreviewed_ai_update(
    has_disclosure, label_present, removed_by_maintainer, expected
):
    """Test labelling when a pull request or issue is opened, edited or reopened."""
    assert (
        unreviewed_ai_update(has_disclosure, label_present, removed_by_maintainer)
        == expected
    )


def test_unreviewed_ai_sweep():
    """Test the unreviewed AI timer."""
    assert unreviewed_ai_sweep(NOW, False, NOW - timedelta(days=30)) == "remove"
    assert unreviewed_ai_sweep(NOW, True, NOW - timedelta(days=6)) == "none"
    assert unreviewed_ai_sweep(NOW, True, NOW - timedelta(days=7)) == "close"
    assert unreviewed_ai_sweep(NOW, True, None) == "none"


def test_inactive_draft_action():
    """Test warning and closing inactive drafts."""
    week = timedelta(days=7)
    # active recently, or idle for under a week
    assert inactive_draft_action(NOW, NOW - timedelta(days=6), None) == "none"
    assert inactive_draft_action(NOW, NOW - week, None) == "warn"
    # warned, author still inactive
    assert inactive_draft_action(NOW, NOW - 3 * week, NOW - week) == "close"
    assert inactive_draft_action(NOW, NOW - 2 * week, NOW - timedelta(days=3)) == (
        "none"
    )
    # author active after the warning restarts the count
    assert inactive_draft_action(NOW, NOW - timedelta(days=2), NOW - week) == "none"
    assert inactive_draft_action(NOW, NOW - week, NOW - 2 * week) == "warn"


def test_inactive_draft_warning_marker():
    """Test the warning comment can be found again by the sweep."""
    assert inactive_draft_warning().startswith(INACTIVE_WARNING_MARKER)


def test_claim_release_action():
    """Test releasing claims without a pull request."""
    week = timedelta(days=7)
    assert claim_release_action(NOW, NOW - week, False) == "release"
    assert claim_release_action(NOW, NOW - timedelta(days=6), False) == "none"
    assert claim_release_action(NOW, NOW - week, True) == "none"
    # assigned by a maintainer
    assert claim_release_action(NOW, None, False) == "none"


def test_hidden_comment_reply_marker():
    """Test the reply to a hidden comment can be found again for the same user."""
    reply = hidden_comment_reply("alice")
    assert HIDDEN_REPLY_MARKER.format(login="alice") in reply
    assert HIDDEN_REPLY_MARKER.format(login="bob") not in reply
