# AI usage policy

`aeon` accepts the use of AI tools (e.g. Copilot, Claude, Codex) as part of the
development process. What we do not accept are unsupervised contributions: issues,
pull requests and comments produced by AI tools or agents without a person who has
reviewed them, understands them and takes responsibility for them.

## Guidelines

- You are the responsible author of every line of code and every claim you submit,
however it was produced.
- Only submit AI-assisted code and text you understand, and test code before
submitting it.
- Familiarise yourself with the surrounding codebase and our contributor guidelines
before using AI tools to contribute.
- Disclose AI usage in the pull request template or issue form, stating which tools
you used and what for.
- AI agents must not act on the repository on their own initiative. An agent may
open an issue or pull request or post a comment only when you have asked it to, and
you decide what it is about and remain responsible for it. Claim issues and reply to
reviewers yourself.
- AI tools can reproduce code from other projects. Code taken from another project
must have a licence compatible with `aeon`'s BSD 3-Clause licence and be credited.
- Keep pull request descriptions, issues and comments clear and concise, so that
maintainers can follow them. If AI tools help you write, remove filler and anything
that is obvious from the changes themselves.

## Automated AI disclosure

Our [AGENTS.md](https://github.com/aeon-toolkit/aeon/blob/main/AGENTS.md) asks AI
agents to end anything they write for GitHub with a disclosure stating that it has
not been reviewed by a person, such as:

> This pull request includes code written with the assistance of AI.
> The code has **not yet been reviewed** by a human.

This automated disclosure is different from disclosing that you used AI tools, which
is expected. For contributors without write access to the repository, content that
carries the automated disclosure is handled as follows:

- Pull requests and issues are labelled `unreviewed AI` and closed after 7 days.
- Pull requests linked to a `good first issue` are closed immediately.
- Comments are hidden as off-topic.
- Requests to the `@aeon-actions-bot` assignment bot are refused.

To keep a pull request or issue open, review it yourself and edit it where necessary,
then replace the automated disclosure with your own. Removing the automated disclosure states that you have
reviewed the content and take responsibility for it. Removing it without doing so
breaks this policy.
