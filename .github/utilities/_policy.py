"""Rules and messages for the contribution policy automation.

Nothing here calls the GitHub API, so the rules can be unit tested. The rules are
explained to contributors in the contributing guide:
https://www.aeon-toolkit.org/en/latest/contributing.html#why-was-my-pull-request-closed
"""

import re
from datetime import datetime, timedelta, timezone

# days between a warning and closing a pull request or issue
TIMER_DAYS = 7
# pull requests and issues created before this are never acted on
AUTOMATION_START = datetime(2026, 10, 1, tzinfo=timezone.utc)

BOT_LOGIN = "aeon-actions-bot[bot]"
UNREVIEWED_AI_LABEL = "unreviewed AI"
GOOD_FIRST_ISSUE_LABEL = "good first issue"
NEEDS_DISCUSSION_LABEL = "needs discussion"

# whether users with write access to the repository are exempt from each check
WRITE_ACCESS_EXEMPT = {
    "issue_gate": True,
    "good_first_issue_ai": True,
    "unreviewed_ai": True,
    "inactive_draft": True,
    "comment_hiding": True,
    "claim_release": True,
}

DOCS_URL = "https://www.aeon-toolkit.org/en/latest/contributing.html"
AI_POLICY_URL = "https://www.aeon-toolkit.org/en/latest/contributing/ai_policy.html"
DISCORD_URL = "https://discord.gg/D6rzqHGKRJ"
# identifies the bot comment warning that an inactive draft will be closed
INACTIVE_WARNING_MARKER = "<!-- aeon-inactive-draft-warning -->"
# identifies the bot reply to a user's hidden comments in a thread
HIDDEN_REPLY_MARKER = "<!-- aeon-hidden-comment-reply: {login} -->"
# pull request timeline events which count as activity by the user who caused them.
# events such as "mentioned" name the user they happened to instead
AUTHOR_ACTIVITY_EVENTS = {
    "commented",
    "committed",
    "convert_to_draft",
    "head_ref_force_pushed",
    "line-commented",
    "ready_for_review",
    "renamed",
    "reopened",
    "review_requested",
    "reviewed",
}

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_AI_DISCLOSURE = re.compile(
    r"not\s+yet\s+been\s+reviewed\s+by\s+a\s+human", re.IGNORECASE
)
_ISSUE_REFERENCE = re.compile(
    r"(?:(?<![\w/#])|(?<=aeon-toolkit/aeon))#(\d+)\b"
    r"|github\.com/aeon-toolkit/aeon/issues/(\d+)\b",
    re.IGNORECASE,
)


def has_ai_disclosure(text):
    """Whether text carries the automated AI disclosure from AGENTS.md.

    Text in HTML comments, such as the pull request template, is ignored, as are
    markdown emphasis and quote markers.
    """
    text = _HTML_COMMENT.sub("", text or "")
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"[*_`]", "", text)
    return bool(_AI_DISCLOSURE.search(text))


def referenced_numbers(text):
    """Issue and pull request numbers referenced in text, such as #1234."""
    text = _HTML_COMMENT.sub("", text or "")
    return {
        int(match.group(1) or match.group(2))
        for match in _ISSUE_REFERENCE.finditer(text)
    }


def gate_decision(author, linked_issues):
    """Check whether a pull request links an issue assigned to its author.

    Parameters
    ----------
    author : str
        Login of the pull request author.
    linked_issues : list of (int, list of str)
        The number and assignee logins of each issue the pull request links.

    Returns
    -------
    outcome : str
        "pass", "no_issue", "unassigned" or "assigned_other".
    issue : int or None
        The issue to mention when the check fails.
    assignee : str or None
        The login the issue is assigned to for "assigned_other".
    """
    author = author.lower()
    for _, assignees in linked_issues:
        if author in (a.lower() for a in assignees):
            return "pass", None, None
    if not linked_issues:
        return "no_issue", None, None
    for number, assignees in linked_issues:
        if not assignees:
            return "unassigned", number, None
    number, assignees = linked_issues[0]
    return "assigned_other", number, assignees[0]


def unreviewed_ai_update(has_disclosure, label_present, removed_by_maintainer):
    """Decide the label change when a pull request or issue is opened or edited.

    A maintainer removing the label cancels the closure, so it is not added back.

    Returns
    -------
    str
        "add", "remove" or "none".
    """
    if has_disclosure and not label_present and not removed_by_maintainer:
        return "add"
    if not has_disclosure and label_present:
        return "remove"
    return "none"


def unreviewed_ai_sweep(now, has_disclosure, timer_start, days=TIMER_DAYS):
    """Decide the action for an open item with the unreviewed AI label.

    Parameters
    ----------
    now : datetime
    has_disclosure : bool
        Whether the description still carries the automated AI disclosure.
    timer_start : datetime or None
        The later of when the label was added and when the item was last reopened.
    days : int

    Returns
    -------
    str
        "remove", "close" or "none".
    """
    if not has_disclosure:
        return "remove"
    if timer_start is not None and now - timer_start >= timedelta(days=days):
        return "close"
    return "none"


def inactive_draft_action(now, last_activity, warned_at, days=TIMER_DAYS):
    """Decide the action for an open draft pull request.

    Parameters
    ----------
    now : datetime
    last_activity : datetime
        The newest activity by the author, counting the creation of the pull request.
    warned_at : datetime or None
        When the latest inactivity warning was posted.
    days : int

    Returns
    -------
    str
        "warn", "close" or "none".
    """
    limit = timedelta(days=days)
    if warned_at is not None and warned_at >= last_activity:
        return "close" if now - warned_at >= limit else "none"
    return "warn" if now - last_activity >= limit else "none"


def claim_release_action(now, claimed_at, has_open_pr, days=TIMER_DAYS):
    """Decide whether to release an issue claimed by a contributor.

    Parameters
    ----------
    now : datetime
    claimed_at : datetime or None
        When the contributor claimed the issue, or None if a maintainer assigned them.
    has_open_pr : bool
        Whether the contributor has an open pull request linked to the issue.
    days : int

    Returns
    -------
    str
        "release" or "none".
    """
    if claimed_at is None or has_open_pr:
        return "none"
    return "release" if now - claimed_at >= timedelta(days=days) else "none"


def _closed_link(anchor):
    return f"See [why was my pull request closed?]({DOCS_URL}#{anchor})."


def gate_message(outcome, issue, assignee):
    """Comment for a pull request closed by the assigned issue check."""
    claim = "comment `@aeon-actions-bot assign me` on"
    if outcome == "no_issue":
        return (
            "Thanks for the pull request. Pull requests from contributors without "
            "write access must link an issue assigned to their author, and this one "
            "does not link an issue, so it has been closed.\n\n"
            f"Open an issue for this change if there is none, {claim} it to claim "
            "it, then link it in the description (e.g. `Fixes #1234`) and reopen "
            f"this pull request. {_closed_link('no-issue-assigned-to-you')}"
        )
    if outcome == "unassigned":
        return (
            f"Thanks for the pull request. It links #{issue}, which is not assigned "
            "to you. Pull requests from contributors without write access must link "
            "an issue assigned to their author, so it has been closed.\n\n"
            f"To claim the issue, {claim} #{issue}, then reopen this pull request. "
            f"{_closed_link('no-issue-assigned-to-you')}"
        )
    return (
        f"Thanks for the pull request. It links #{issue}, which is assigned to "
        f"{assignee}. Only one contributor works on an issue at a time, so this pull "
        "request has been closed.\n\n"
        f"You can ask on the issue or on [Discord]({DISCORD_URL}) whether it is still "
        f"being worked on. Claims without a pull request are released after "
        f"{TIMER_DAYS} days, after which you can claim the issue and reopen this pull "
        f"request. {_closed_link('issue-already-claimed')}"
    )


def good_first_issue_message(issue):
    """Comment for a good first issue pull request with the AI disclosure."""
    return (
        f"This pull request links #{issue}, a good first issue, and carries the "
        "automated AI disclosure from our AGENTS.md, so it has been closed. Good "
        "first issues are for people learning the `aeon` codebase. "
        f"{_closed_link('good-first-issue-with-unreviewed-ai-output')}"
    )


def unreviewed_ai_warning(kind):
    """Comment when the unreviewed AI label is added to a pull request or issue."""
    return (
        f"This {kind} carries the automated AI disclosure from our AGENTS.md, so it "
        f"has not been reviewed by a person. It will be closed in {TIMER_DAYS} days "
        "unless you review it yourself and replace the automated disclosure with your "
        f"own. See the [AI usage policy]({AI_POLICY_URL}). "
        f"{_closed_link('unreviewed-ai-output')}"
    )


def unreviewed_ai_closed(kind):
    """Comment when a pull request or issue is closed for the AI disclosure."""
    if kind == "pull request":
        follow_up = (
            "You can reopen it once you have reviewed it and replaced the disclosure."
        )
    else:
        follow_up = (
            "If you have since reviewed it, comment here or talk to us on "
            f"[Discord]({DISCORD_URL})."
        )
    return (
        f"Closing this {kind} as it still carries the automated AI disclosure "
        f"{TIMER_DAYS} days after the warning. {follow_up}"
    )


def inactive_draft_warning():
    """Comment warning that an inactive draft pull request will be closed."""
    return (
        f"{INACTIVE_WARNING_MARKER}\n"
        "This draft pull request has had no activity from its author for "
        f"{TIMER_DAYS} days. It will be closed in {TIMER_DAYS} days unless you push a "
        f"commit or comment. {_closed_link('inactive-pull-request')}"
    )


def inactive_draft_closed():
    """Comment when an inactive draft pull request is closed."""
    return (
        "Closing this draft pull request as it has had no activity from its author "
        f"since the warning {TIMER_DAYS} days ago. You can reopen it when you resume "
        "work."
    )


def hidden_comment_reply(login):
    """Reply to a user whose comment carrying the AI disclosure was hidden."""
    return (
        f"{HIDDEN_REPLY_MARKER.format(login=login)}\n"
        f"@{login}, comments carrying the automated AI disclosure from our AGENTS.md "
        "are hidden, and `@aeon-actions-bot` requests in them are ignored. Please "
        "write comments and claim issues yourself. See "
        f"[hidden comments]({DOCS_URL}#hidden-comments)."
    )


def claim_released_message(login):
    """Comment when a contributor's claim on an issue is released."""
    return (
        f"@{login}, you have been unassigned from this issue as no pull request "
        f"linked to it was opened within {TIMER_DAYS} days of claiming it. If you are "
        "still working on it and need longer, ask a maintainer to assign you."
    )
