"""Applies the contribution policy when an issue is opened, reopened or edited.

Adds or removes the unreviewed AI label depending on whether the issue carries the
automated AI disclosure. The rules are in _policy.py.

Must be run in a GitHub action with the issues event.
"""

import json
import os
import sys

from _policy import (
    AUTOMATION_START,
    BOT_LOGIN,
    UNREVIEWED_AI_LABEL,
    WRITE_ACCESS_EXEMPT,
    has_ai_disclosure,
    unreviewed_ai_update,
    unreviewed_ai_warning,
)
from github import Github, GithubException

context_dict = json.loads(os.getenv("CONTEXT_GITHUB"))
event = context_dict["event"]

g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(context_dict["repository"])
issue = repo.get_issue(event["issue"]["number"])


def has_write_access(login):
    """Whether a user has write access to the repository."""
    try:
        return repo.get_collaborator_permission(login) in ["admin", "write"]
    except GithubException:
        return False


if (
    issue.pull_request is not None
    or issue.user.type == "Bot"
    or issue.state != "open"
    or issue.created_at < AUTOMATION_START
    or (event["action"] == "edited" and "body" not in event.get("changes", {}))
    or (WRITE_ACCESS_EXEMPT["unreviewed_ai"] and has_write_access(issue.user.login))
):
    sys.exit(0)

disclosure = has_ai_disclosure(issue.body)
label_present = UNREVIEWED_AI_LABEL in [label.name for label in issue.labels]
removed = (
    disclosure
    and not label_present
    and any(
        e.event == "unlabeled"
        and e.label
        and e.label.name == UNREVIEWED_AI_LABEL
        and e.actor
        and e.actor.login != BOT_LOGIN
        and has_write_access(e.actor.login)
        for e in issue.get_events()
    )
)

update = unreviewed_ai_update(disclosure, label_present, removed)
if update == "add":
    issue.add_to_labels(UNREVIEWED_AI_LABEL)
    issue.create_comment(unreviewed_ai_warning("issue"))
elif update == "remove":
    issue.remove_from_labels(UNREVIEWED_AI_LABEL)
