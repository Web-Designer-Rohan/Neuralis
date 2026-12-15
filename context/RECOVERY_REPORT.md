# Recovery Report

Date: 2026-12-15 (UTC)

## What was searched

1. Current VM filesystem: `find / -maxdepth 4 -iname "*neuralis*"`, `ls /root/Projects`, `ls /root`.
2. GitHub account `Web-Designer-Rohan`: all repositories (public and private),
   gists, and repository search for `neuralis`.
3. Local environment tools: `gh`, `git`, Python, working directory.

## Findings

- The only Neuralis material on this VM is `/root/Neuralis/MASTER_SPEC.md`
  (this project's specification). No `/root/Projects/Neuralis` directory exists.
- The GitHub repository `Web-Designer-Rohan/Neuralis` does not exist
  (`gh api repos/Web-Designer-Rohan/Neuralis` returns HTTP 404).
- No gists exist for the account. No other repository mentions Neuralis.
- No checkpoints, tokenizer artifacts, processed datasets, or training logs
  were found anywhere on the VM.
- The historical work (7.3M parameter model, 23,767 normalized records,
  WikiText-2 processing) is not recoverable from any source available here.

## Decision

Follow the master specification's fallback path: build the compact
CPU-oriented architecture from scratch (~2–5M parameters) on a freshly
verified, openly licensed dataset (TinyStories, CDLA-Sharing-1.0).

## Missing artifacts (not recovered)

- Previous tokenizer, dataset splits, checkpoints, training logs, and results.
- Previous repository history (none existed remotely).
