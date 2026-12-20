"""Hides comments carrying the automated AI disclosure.

Comments from users without write access which carry the disclosure are hidden as
off-topic, with one reply to each user in a thread. Sets the "hidden" output so that
bot commands in the comment can be skipped.

Must be run in a GitHub action with the issue_comment event.
"""

import json
import os
import sys

from _policy import (
    BOT_LOGIN,
    HIDDEN_REPLY_MARKER,
    WRITE_ACCESS_EXEMPT,
    has_ai_disclosure,
    hidden_comment_reply,
)
from github import Github, GithubException

context_dict = json.loads(os.getenv("CONTEXT_GITHUB"))
event = context_dict["event"]
comment = event["comment"]
login = comment["user"]["login"]


def finish(hidden):
    """Write the step output and stop."""
    with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
        print(f"hidden={'true' if hidden else 'false'}", file=fh)  # noqa: T201
    sys.exit(0)


if comment["user"]["type"] == "Bot" or not has_ai_disclosure(comment["body"]):
    finish(False)

g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(context_dict["repository"])

try:
    has_write_access = repo.get_collaborator_permission(login) in ["admin", "write"]
except GithubException:
    has_write_access = False
if WRITE_ACCESS_EXEMPT["comment_hiding"] and has_write_access:
    finish(False)

g.requester.graphql_query(
    """
    mutation($id: ID!) {
      minimizeComment(input: {subjectId: $id, classifier: OFF_TOPIC}) {
        minimizedComment { isMinimized }
      }
    }
    """,
    {"id": comment["node_id"]},
)

issue = repo.get_issue(event["issue"]["number"])
marker = HIDDEN_REPLY_MARKER.format(login=login)
if not any(
    c.user.login == BOT_LOGIN and marker in (c.body or "") for c in issue.get_comments()
):
    issue.create_comment(hidden_comment_reply(login))

finish(True)
