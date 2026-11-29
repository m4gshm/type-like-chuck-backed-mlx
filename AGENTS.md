# AGENTS.md

Guidance for AI coding agents working in this repository.

## Git workflow

Development happens in feature branches cut from `main` (name: `feature/<topic>`). Code lands in `main` only via a squash-merge PR, done manually or when the user explicitly asks for it. Agents MUST NOT merge to `main` on their own.

## Releases

A release is a `vX.Y.Z` tag on a `main` commit (CI refuses tags that are not reachable from `main`). Before tagging, add readable release notes: a short "What changed" per fix in plain language, **no commit lists and no "Full Changelog" links**.
