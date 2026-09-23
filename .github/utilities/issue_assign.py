"""Script for the GitHub issue self-assign bot.

Checks if a comment on an issue or PR includes the trigger phrase and a mentioned user.
If it does, it assigns or unassigns the issue to the mentioned user if they have
permissions.
"""

import json
import os
import re

from _policy import NEEDS_DISCUSSION_LABEL
from github import Github

context_dict = json.loads(os.getenv("CONTEXT_GITHUB"))

repo = context_dict["repository"]
g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(repo)
issue_number = context_dict["event"]["issue"]["number"]
issue = repo.get_issue(number=issue_number)
issue_labels = {label.name.lower() for label in issue.labels}
pr = context_dict["event"]["issue"].get("pull_request")
comment_body = context_dict["event"]["comment"]["body"]
commenter = context_dict["event"]["comment"]["user"]["login"]
commenter_permission = repo.get_collaborator_permission(commenter)
has_write_permission = commenter_permission in ["admin", "write"]

# Assign tagged used to the issue if the comment includes the trigger phrase
body = comment_body.lower()
if "@aeon-actions-bot" in body and "assign" in body and not pr:
    # Issues still being discussed can only be assigned by maintainers
    if NEEDS_DISCUSSION_LABEL in issue_labels and not has_write_permission:
        issue.create_comment(
            f"This issue is labelled `{NEEDS_DISCUSSION_LABEL}` and cannot be claimed "
            "until a maintainer removes the label."
        )
    else:
        # collect any mentioned (@username) users
        mentioned_users = re.findall(r"@[a-zA-Z0-9_-]+", comment_body)
        mentioned_users = [
            user[1:]
            for user in mentioned_users
            if user[1:].lower() != "aeon-actions-bot"
        ]
        # Assign commenter if comment includes "assign me"
        if "assign me" in body:
            mentioned_users.append(commenter)
        mentioned_users = set(mentioned_users)

        access_error = False
        for user in mentioned_users:
            # Can only assign others if the commenter has write access
            if user != commenter and not has_write_permission:
                if not access_error:
                    issue.create_comment(
                        "Cannot assign other users to issues without write access."
                    )
                    access_error = True
                continue

            # If the user is already assigned to this issue, remove them
            if user in [assignee.login for assignee in issue.assignees]:
                issue.remove_from_assignees(user)
                continue

            # If the commenter has write access, just assign
            if has_write_permission:
                issue.add_to_assignees(user)
            else:
                # only one contributor claims an issue at a time
                assignees = [a.login for a in issue.assignees if a.login != user]
                if assignees:
                    issue.create_comment(
                        f"This issue is already assigned to {', '.join(assignees)}. "
                        "Only one contributor works on an issue at a time. Ask on the "
                        "issue whether it is still being worked on, or ask a "
                        "maintainer to assign you if you are working on a separate "
                        "part of it."
                    )
                    continue

                # search for open issues only
                query = f"repo:{repo.full_name} is:issue is:open assignee:{user}"
                issues_assigned_to_user = g.search_issues(query)
                assigned_count = issues_assigned_to_user.totalCount

                if assigned_count >= 3:
                    # link to issue
                    assigned_issues_list = [
                        f"[#{assigned_issue.number}]({assigned_issue.html_url})"
                        for assigned_issue in issues_assigned_to_user
                    ]

                    issue.create_comment(
                        f"@{user} already has {assigned_count} open issues assigned. "
                        "Users without write access are limited to self-assigning "
                        "three issues.\n\n"
                        "Here are the open issues assigned:\n"
                        + "\n".join(
                            f"- {issue_link}" for issue_link in assigned_issues_list
                        )
                    )
                else:
                    issue.add_to_assignees(user)
