"""Applies the timed parts of the contribution policy.

Closes pull requests and issues which still carry the automated AI disclosure 7 days
after the unreviewed AI label was added, warns then closes inactive draft pull
requests, and releases issues claimed 7 days ago without a pull request. The rules
are in _policy.py.

Set DRY_RUN=true to print the actions without making changes. In a dry run,
DRY_RUN_START can be set to an ISO date to act on items created before
AUTOMATION_START.
"""

import os
from datetime import datetime, timezone

from _policy import (
    AUTHOR_ACTIVITY_EVENTS,
    AUTOMATION_START,
    BOT_LOGIN,
    INACTIVE_WARNING_MARKER,
    UNREVIEWED_AI_LABEL,
    WRITE_ACCESS_EXEMPT,
    claim_release_action,
    claim_released_message,
    has_ai_disclosure,
    inactive_draft_action,
    inactive_draft_closed,
    inactive_draft_warning,
    unreviewed_ai_closed,
    unreviewed_ai_sweep,
)
from github import Github, GithubException

g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(os.getenv("GITHUB_REPOSITORY"))
now = datetime.now(timezone.utc)
dry_run = os.getenv("DRY_RUN", "false").lower() == "true"
start = AUTOMATION_START
if dry_run and os.getenv("DRY_RUN_START"):
    start = datetime.fromisoformat(os.getenv("DRY_RUN_START"))
    start = start.replace(tzinfo=timezone.utc)
write_access = {}


def has_write_access(login):
    """Whether a user has write access to the repository."""
    if login not in write_access:
        try:
            permission = repo.get_collaborator_permission(login)
        except GithubException:
            permission = "none"
        write_access[login] = permission in ["admin", "write"]
    return write_access[login]


def in_scope(item, check):
    """Whether a pull request or issue is subject to a check."""
    return (
        item.created_at >= start
        and item.user.type != "Bot"
        and not (WRITE_ACCESS_EXEMPT[check] and has_write_access(item.user.login))
    )


def apply(item, description):
    """Print an action, returning whether to make its changes."""
    print(f"#{item.number}: {description}")  # noqa: T201
    return not dry_run


def parse_time(value):
    """Parse a timestamp from the GitHub API."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def draft_activity(pr):
    """Find the newest activity by a pull request's author and the latest warning."""
    author = pr.user.login
    last_activity = pr.created_at
    warned_at = None
    for event in pr.as_issue().get_timeline():
        data = event.raw_data
        kind = data.get("event")
        if kind not in AUTHOR_ACTIVITY_EVENTS:
            continue
        if kind == "committed":
            # commits on the branch count as activity, including from maintainers
            entries = [(author, (data.get("committer") or {}).get("date"))]
        elif kind == "line-commented":
            entries = [
                ((c.get("user") or {}).get("login"), c.get("created_at"))
                for c in data.get("comments", [])
            ]
        else:
            user = (data.get("actor") or data.get("user") or {}).get("login")
            entries = [(user, data.get("created_at") or data.get("submitted_at"))]

        for login, time in entries:
            if not time:
                continue
            time = parse_time(time)
            if (
                kind == "commented"
                and login == BOT_LOGIN
                and INACTIVE_WARNING_MARKER in (data.get("body") or "")
            ):
                warned_at = time if warned_at is None else max(warned_at, time)
            elif login == author:
                last_activity = max(last_activity, time)
    return last_activity, warned_at


def self_claimed_at(login, events, comments):
    """Find when a user claimed an issue, or None if a maintainer assigned them."""
    assigned = [
        e
        for e in events
        if e.event == "assigned" and e.assignee and e.assignee.login == login
    ]
    if not assigned:
        return None
    assignment = max(assigned, key=lambda e: e.created_at)
    # for assignments, the events API puts the assignee in actor and the user who
    # made the assignment in assigner
    actor = assignment.assigner.login if assignment.assigner else None
    if actor == BOT_LOGIN:
        # the bot assigns on request, so check who asked
        requests = [
            c
            for c in comments
            if c.created_at <= assignment.created_at
            and "@aeon-actions-bot" in (c.body or "").lower()
            and "assign" in (c.body or "").lower()
        ]
        if not requests:
            return None
        actor = max(requests, key=lambda c: c.created_at).user.login
    return assignment.created_at if actor == login else None


def has_open_pull_request(issue, login):
    """Whether a user has an open pull request which references an issue."""
    for event in issue.get_timeline():
        data = event.raw_data
        if data.get("event") != "cross-referenced":
            continue
        source = (data.get("source") or {}).get("issue") or {}
        if (
            source.get("pull_request")
            and source.get("state") == "open"
            and (source.get("user") or {}).get("login") == login
        ):
            return True
    return False


# pull requests and issues carrying the automated AI disclosure
try:
    label = repo.get_label(UNREVIEWED_AI_LABEL)
except GithubException:
    label = None

if label is not None:
    for item in repo.get_issues(state="open", labels=[label]):
        if not in_scope(item, "unreviewed_ai"):
            continue
        kind = "issue" if item.pull_request is None else "pull request"
        events = list(item.get_events())
        labelled = [
            e.created_at
            for e in events
            if e.event == "labeled" and e.label and e.label.name == UNREVIEWED_AI_LABEL
        ]
        reopened = [e.created_at for e in events if e.event == "reopened"]
        timer_start = max(labelled + reopened) if labelled else None

        action = unreviewed_ai_sweep(now, has_ai_disclosure(item.body), timer_start)
        if action == "remove":
            if apply(item, "remove the unreviewed AI label"):
                item.remove_from_labels(UNREVIEWED_AI_LABEL)
        elif action == "close":
            if apply(item, f"close {kind} carrying the automated AI disclosure"):
                item.create_comment(unreviewed_ai_closed(kind))
                if kind == "issue":
                    item.edit(state="closed", state_reason="not_planned")
                else:
                    item.edit(state="closed")

# inactive draft pull requests
for pr in repo.get_pulls(state="open"):
    if not pr.draft or not in_scope(pr, "inactive_draft"):
        continue
    last_activity, warned_at = draft_activity(pr)
    action = inactive_draft_action(now, last_activity, warned_at)
    if action == "warn":
        if apply(pr, "warn inactive draft"):
            pr.create_issue_comment(inactive_draft_warning())
    elif action == "close":
        if apply(pr, "close inactive draft"):
            pr.create_issue_comment(inactive_draft_closed())
            pr.edit(state="closed")

# issues claimed without a pull request
for issue in repo.get_issues(state="open", assignee="*"):
    if issue.pull_request is not None:
        continue
    claimants = [
        a.login
        for a in issue.assignees
        if not (WRITE_ACCESS_EXEMPT["claim_release"] and has_write_access(a.login))
    ]
    if not claimants:
        continue
    events = list(issue.get_events())
    comments = list(issue.get_comments())
    for login in claimants:
        claimed_at = self_claimed_at(login, events, comments)
        if claimed_at is None or claimed_at < start:
            continue
        action = claim_release_action(
            now, claimed_at, has_open_pull_request(issue, login)
        )
        if action == "release" and apply(issue, f"release the claim of {login}"):
            issue.remove_from_assignees(login)
            issue.create_comment(claim_released_message(login))
