# Copilot Instructions

## Project overview

This repository contains a Python pipeline that extracts text from PDFs with
PyMuPDF and uses a local Ollama Gemma model to answer prompts or summarize
documents.

## Implementation requirements

- Preserve complete document coverage. Never send only the first page or a
  truncated in-memory document to the model.
- Use bounded chunks when processing PDFs so the Ollama context window is not
  exceeded.
- Keep document chunks, prompts, and intermediate model responses on disk under
  `intermediate/`. Do not accumulate the complete document or all responses in
  memory.
- Save each completed answer as `final_summary.txt` in its run-specific
  `intermediate/` directory, while still returning the answer to the caller.
- Process one chunk or response file at a time.
- Keep generated intermediate data out of version control; `intermediate/*` is
  already ignored.
- Use PyMuPDF (`fitz`) for PDF text extraction and Ollama for local inference.
- Return the existing scanned-PDF message when no text layer is available.
- Surface invalid input and processing errors instead of silently ignoring them.

## Python conventions

- Keep functions small and typed.
- Use context managers for opened PDF documents and files where appropriate.
- Preserve compatibility with the project’s supported Python versions; avoid
  unnecessary newer language syntax.
- Make focused changes and avoid unrelated refactors.
- When a user asks for new project behavior or conventions, update this
  `copilot-instructions.md` file so future Copilot sessions follow them.

## Validation

- Run a Python syntax check after modifying Python files.
- Run `git diff --check` before committing.
- Update `readme.md` whenever a new feature is added or the project architecture
  changes; also update it when user-visible processing behavior changes.

## Commits

- Use concise, imperative commit messages that describe the behavior change.
- Include the repository’s configured Copilot co-author trailer when creating
  commits.
