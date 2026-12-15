"""Applies the contribution policy when a pull request is opened, reopened or edited.

Closes pull requests which do not link an issue assigned to their author, closes pull
requests for good first issues which carry the automated AI disclosure, and adds or
removes the unreviewed AI label. The rules are in _policy.py.

Sets the "closed" output so that later workflow steps can be skipped.

Must be run in a GitHub action with the pull_request_target event.
"""

import json
import os
import sys

from _policy import (
    AUTOMATION_START,
    BOT_LOGIN,
    GOOD_FIRST_ISSUE_LABEL,
    UNREVIEWED_AI_LABEL,
    WRITE_ACCESS_EXEMPT,
    gate_decision,
    gate_message,
    good_first_issue_message,
    has_ai_disclosure,
    referenced_numbers,
    unreviewed_ai_update,
    unreviewed_ai_warning,
)
from github import Github, GithubException

context_dict = json.loads(os.getenv("CONTEXT_GITHUB"))
event = context_dict["event"]
action = event["action"]

g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(context_dict["repository"])
pr = repo.get_pull(event["number"])
author = pr.user.login


def finish(closed):
    """Write the step output and stop."""
    with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
        print(f"closed={'true' if closed else 'false'}", file=fh)  # noqa: T201
    sys.exit(0)


def has_write_access(login):
    """Whether a user has write access to the repository."""
    try:
        return repo.get_collaborator_permission(login) in ["admin", "write"]
    except GithubException:
        return False


def closing_issue_numbers():
    """Issues linked to the pull request with closing keywords or by hand."""
    owner, name = repo.full_name.split("/")
    _, data = g.requester.graphql_query(
        """
        query($owner: String!, $name: String!, $number: Int!) {
          repository(owner: $owner, name: $name) {
            pullRequest(number: $number) {
              closingIssuesReferences(first: 20) { nodes { number } }
            }
          }
        }
        """,
        {"owner": owner, "name": name, "number": pr.number},
    )
    nodes = data["data"]["repository"]["pullRequest"]["closingIssuesReferences"]
    return {node["number"] for node in nodes["nodes"]}


def linked_issues():
    """Issues the pull request links, excluding pull requests."""
    issues = []
    for number in sorted(referenced_numbers(pr.body) | closing_issue_numbers()):
        try:
            issue = repo.get_issue(number)
        except GithubException:
            continue
        if issue.pull_request is None:
            issues.append(issue)
    return issues


def was_good_first_issue(issue):
    """Whether an issue has ever had the good first issue label.

    The label is removed when an issue is assigned, so its history is checked too.
    """
    if GOOD_FIRST_ISSUE_LABEL in [label.name for label in issue.labels]:
        return True
    return any(
        e.event == "labeled" and e.label and e.label.name == GOOD_FIRST_ISSUE_LABEL
        for e in issue.get_events()
    )


def label_removed_by_maintainer():
    """Whether someone with write access has removed the unreviewed AI label."""
    for e in pr.as_issue().get_events():
        if (
            e.event == "unlabeled"
            and e.label
            and e.label.name == UNREVIEWED_AI_LABEL
            and e.actor
            and e.actor.login != BOT_LOGIN
            and has_write_access(e.actor.login)
        ):
            return True
    return False


if (
    pr.user.type == "Bot"
    or pr.state != "open"
    or pr.created_at < AUTOMATION_START
    or (action == "edited" and "body" not in event.get("changes", {}))
):
    finish(False)

author_has_write_access = has_write_access(author)


def exempt(check):
    """Whether the author is exempt from a check."""
    return WRITE_ACCESS_EXEMPT[check] and author_has_write_access


if all(exempt(check) for check in WRITE_ACCESS_EXEMPT):
    finish(False)

# a maintainer reopening a pull request overrides the checks which close it
maintainer_reopened = action != "opened" and any(
    e.event == "reopened"
    and e.actor
    and e.actor.login != author
    and has_write_access(e.actor.login)
    for e in pr.as_issue().get_events()
)
issues = linked_issues()

if (
    action in ["opened", "reopened"]
    and not maintainer_reopened
    and not exempt("issue_gate")
):
    outcome, number, assignee = gate_decision(
        author, [(i.number, [a.login for a in i.assignees]) for i in issues]
    )
    if outcome != "pass":
        pr.create_issue_comment(gate_message(outcome, number, assignee))
        pr.edit(state="closed")
        finish(True)

disclosure = has_ai_disclosure(pr.body)

if disclosure and not maintainer_reopened and not exempt("good_first_issue_ai"):
    for issue in issues:
        if was_good_first_issue(issue):
            pr.create_issue_comment(good_first_issue_message(issue.number))
            pr.edit(state="closed")
            finish(True)

if not exempt("unreviewed_ai"):
    label_present = UNREVIEWED_AI_LABEL in [label.name for label in pr.get_labels()]
    removed = disclosure and not label_present and label_removed_by_maintainer()
    update = unreviewed_ai_update(disclosure, label_present, removed)
    if update == "add":
        pr.add_to_labels(UNREVIEWED_AI_LABEL)
        pr.create_issue_comment(unreviewed_ai_warning("pull request"))
    elif update == "remove":
        pr.remove_from_labels(UNREVIEWED_AI_LABEL)

finish(False)
