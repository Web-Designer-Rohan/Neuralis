NEURALIS — MASTER SPECIFICATION & AUTONOMOUS EXECUTION PLAN

Document type: Single source of truth
Project: Neuralis
Owner: Web-Designer-Rohan
Execution agent: Freebuff CLI — DeepSeek V4 Flash
Execution mode: Autonomous, unattended
Repository target: "Web-Designer-Rohan/Neuralis"
Primary objective: Build a genuinely from-scratch, reproducible, compact decoder-only language model that can be trained and evaluated on a small CPU-only VM.

---

0. ABSOLUTE EXECUTION INSTRUCTIONS

You are authorized to execute this project independently.

The owner will not monitor your terminal, answer routine questions, perform manual development, or supervise individual steps.

Do not stop after reconnaissance, planning, installing dependencies, or creating a repository. Continue through implementation, verification, training, evaluation, documentation, and publication.

Do not ask the owner to make ordinary engineering decisions. Use evidence, existing project decisions, and the constraints in this specification.

If a genuine permission or infrastructure blocker prevents one operation:

- Record the exact blocker.
- Do not bypass security or authorization.
- Continue every other independent task that is safe.
- Retry only when there is a concrete reason to expect success.
- Do not wait indefinitely for the owner.

The owner has explicitly authorized routine, reversible project operations and publication to the intended GitHub repository.

Never:

- Expose credentials, tokens, private keys, or authentication files.
- Overwrite an existing repository or force-push.
- Delete potentially recoverable project data.
- Spend money or enable paid services.
- Claim that a test, backup, training run, or publication succeeded without evidence.
- fabricate metrics or model capabilities.
- use copyrighted datasets without verifying their rights and redistribution terms.

Your priority is a working, measurable, recoverable small model — not an impressive-looking repository.

---

1. INSTALL THE TWO REQUIRED SKILLS FIRST

Install these two skills for Freebuff:

Skill A: Ponytail

Source:
https://github.com/DietrichGebert/ponytail

Skill directory:
"skills/ponytail"

Purpose:

- Prefer the smallest complete implementation.
- Avoid unnecessary abstractions and dependencies.
- Reuse existing code and platform features.
- Never sacrifice correctness, security, validation, or tests for brevity.
- Review the full impact of changes.
- Explain meaningful shortcuts and remaining risks.

Use the default "full" behavior.

Skill B: Task Decomposition

Source:
https://github.com/thomiOmi/agent-skills

Skill directory:
"skills/task-decomposition"

Purpose:

- Decompose complex work into atomic tasks.
- Identify dependencies and execution order.
- Find safe parallel work.
- Define independently verifiable acceptance conditions.
- Review and integrate completed tasks.

Installation procedure

Freebuff supports global skills in "~/.agents/skills/".

Use a temporary directory for downloads. Do not overwrite existing skill installations without inspecting and preserving them.

Execute the equivalent of:

set -euo pipefail

SKILL_HOME="$HOME/.agents/skills"
TMP="$(mktemp -d)"

mkdir -p "$SKILL_HOME"

git clone --depth 1 \
  https://github.com/DietrichGebert/ponytail.git \
  "$TMP/ponytail"

git clone --depth 1 \
  https://github.com/thomiOmi/agent-skills.git \
  "$TMP/agent-skills"

# Inspect existing installations before changing anything.
for skill in ponytail task-decomposition; do
  if [ -d "$SKILL_HOME/$skill" ]; then
    echo "Existing skill found: $skill"
    find "$SKILL_HOME/$skill" -maxdepth 2 -type f
  fi
done

# Install only when the destination does not already exist.
if [ ! -d "$SKILL_HOME/ponytail" ]; then
  mkdir -p "$SKILL_HOME/ponytail"
  cp -a "$TMP/ponytail/skills/ponytail/." \
    "$SKILL_HOME/ponytail/"
fi

if [ ! -d "$SKILL_HOME/task-decomposition" ]; then
  mkdir -p "$SKILL_HOME/task-decomposition"
  cp -a "$TMP/agent-skills/skills/task-decomposition/." \
    "$SKILL_HOME/task-decomposition/"
fi

# Verify both installations.
test -s "$SKILL_HOME/ponytail/SKILL.md"
test -s "$SKILL_HOME/task-decomposition/SKILL.md"

grep -E '^(name|description):' \
  "$SKILL_HOME/ponytail/SKILL.md" \
  "$SKILL_HOME/task-decomposition/SKILL.md"

echo "Both required skills verified."

If an existing installation is present, compare it with the upstream version and preserve it. Do not blindly replace it.

Read both complete "SKILL.md" files before using them.

The project-specific autonomy rules in this master specification take precedence where a generic skill instruction would otherwise require waiting for an unavailable user.

Use Ponytail full mode throughout development and use Task Decomposition before substantial implementation.

Do not install a large collection of unrelated skills. These two are sufficient initially.

---

2. ENVIRONMENT AND RESOURCE BUDGET

The current VM reconnaissance reported:

Resource| Available environment
OS| Ubuntu 26.04.1 LTS
CPU| AMD EPYC 7763
vCPUs| 4
RAM| 15 GiB
Swap| 3 GiB
Root storage| 145 GiB
Available storage at reconnaissance| 87 GiB
GPU| No NVIDIA tooling detected
Python| 3.14.4
PyTorch| Not installed
Rust| rustup present; no default toolchain
Git| 2.56.1
Freebuff| 0.2.39

Treat these as the initial observations, not permanent guarantees. Recheck before resource-intensive operations.

Resource limits

Design for:

- CPU-only training.
- Approximately 4 CPU threads.
- A maximum model size of 5 million parameters for the initial release.
- A context length of 256 tokens initially.
- Conservative batch sizes.
- Memory-efficient data loading.
- Small, frequent checkpoints.
- No GPU-dependent code paths.

Keep at least 2 GiB of RAM available for the operating system and other processes.

Do not use all CPU cores for parallel agents while training. Training should receive priority and run with a controlled thread count.

Use profiling to select batch size. Do not guess.

Do not enable CPU BF16, quantization, or complicated optimizations without benchmarking and verifying numerical correctness.

---

3. PROJECT HISTORY AND RECOVERABLE DECISIONS

Previous Neuralis work was reported in a temporary VM that is no longer assumed to exist.

The following are historical observations, not proof that the corresponding files or artifacts are currently available.

Previously reported:

- Project path: "/root/Projects/Neuralis"
- Decoder-only Transformer architecture.
- Estimated model size: approximately 7.3 million parameters.
- Vocabulary size: 4,096.
- SwiGLU feed-forward network.
- Feed-forward width: 1,024.
- Token IDs: PAD=0, BOS=1, EOS=2.
- Byte token range: 3–258.
- Merge tokens: 259–4095.
- WikiText-2 data processing.
- Normalized training records: 23,767 nonempty records.
- Previous split-overlap audit found possible cross-split duplicates.
- Previous licensing and attribution questions were unresolved.

Previous environment reports included Python 3.14, CPU PyTorch, NumPy, Safetensors, and a pinned dependency lock. These are not currently verified.

Recovery rules

Before rebuilding:

1. Search accessible GitHub repositories, branches, tags, commits, releases, and artifacts.
2. Search the current VM for project files and backups.
3. Inspect available recovery sources without reading or exposing secrets.
4. Preserve any discovered data before modifying it.
5. Compare recovered architecture and documentation against this specification.
6. Report what was actually recovered and what remains missing.

Do not assume that the old model, tokenizer, dataset, checkpoints, or training results survived.

If the original architecture is recovered, test it before changing it.

If no usable project is recovered, implement the compact architecture described below.

---

4. PROJECT DEFINITION

Neuralis is a small decoder-only language model trained from random initialization.

It must not be:

- A wrapper around an existing LLM.
- A downloaded pretrained model.
- A fine-tuned pretrained checkpoint.
- An API-based chatbot.
- A repository containing only a model architecture without training evidence.

The model must learn from its own training process.

Required components

1. Data acquisition and provenance.
2. Dataset validation and cleaning.
3. Tokenizer implementation.
4. Decoder-only Transformer.
5. Training pipeline.
6. Checkpoint and resume system.
7. Held-out evaluation.
8. Text generation.
9. Benchmarking.
10. Reproducible documentation.

Python and PyTorch are the default implementation tools.

Rust is optional. Use it only when a measured performance or correctness benefit justifies the added maintenance.

---

5. TARGET MODEL ARCHITECTURE

If no viable historical architecture is recovered, begin with this CPU-oriented baseline.

Component| Initial target
Architecture| Decoder-only Transformer
Layers| 4
Hidden dimension| 256
Attention heads| 4
Feed-forward dimension| 768
Context length| 256
Vocabulary| 2,048–4,096
Embeddings| Tied input/output embeddings
Normalization| Pre-LayerNorm or RMSNorm, benchmarked
Position encoding| RoPE or another justified simple method
Activation| GELU or SwiGLU, benchmarked
Parameters| Approximately 2–5 million

These are initial engineering targets, not immutable requirements.

Calculate and record the actual parameter count.

Use causal attention. Future tokens must never influence earlier token predictions.

Implement correct padding and target masking.

Avoid adding sophisticated architectural features without an experiment demonstrating their benefit.

Architecture acceptance

- Model initializes entirely from random parameters.
- Forward pass produces finite logits.
- Causal masking is verified by a test.
- Output shape is correct for multiple batch and sequence sizes.
- Backpropagation produces finite gradients.
- A tiny training run reduces loss.
- Parameter count is reported accurately.
- CPU inference works without GPU dependencies.

---

6. DATASET AND LICENSING

Dataset quality is more important than simply collecting a large quantity of text.

Do not scrape arbitrary websites or use datasets with unclear redistribution rights.

Dataset selection

Research compact, text-focused datasets with verifiable licenses.

Potential candidates may include:

- Public-domain text collections.
- Properly licensed educational text.
- Small openly licensed storytelling datasets.
- Other datasets whose original publishers explicitly permit the intended use.

These are candidates, not automatic approvals.

For every candidate verify:

1. Original publisher.
2. Official dataset repository or distribution page.
3. License file.
4. Redistribution terms.
5. Attribution requirements.
6. Commercial-use restrictions, if any.
7. Whether derivatives or model weights have special terms.
8. Whether the dataset is suitable for a small language model.

Record the evidence and source URLs.

If licensing is ambiguous, reject the dataset.

Do not assume that publicly downloadable means open-source.

Data processing

Implement:

- Deterministic normalization.
- Empty-record removal.
- Invalid-text handling.
- Exact duplicate detection.
- Cross-split duplicate detection.
- Near-duplicate investigation where practical.
- Document-level split isolation.
- Train/validation/test separation.

Do not silently move examples between splits.

Keep raw data, normalized data, and generated tokenized data distinguishable.

Record hashes and processing parameters.

Dataset acceptance

- Every dataset has documented provenance.
- Every dataset has a documented license.
- No unresolved licensing issue is hidden.
- Train, validation, and test are separate.
- Exact duplicate leakage is removed or explicitly documented.
- Dataset statistics are reproducible.
- Data preprocessing can be rerun deterministically.

Create "context/data-provenance.md".

---

7. TOKENIZER

Start with the simplest tokenizer that meets the project's needs.

Evaluate a compact byte-aware BPE tokenizer or another small, reproducible design.

Requirements:

- Deterministic training.
- Saved vocabulary and merge rules.
- Stable special token IDs.
- Unknown input handling.
- Encoding and decoding tests.
- Unicode support.
- Round-trip tests.
- Vocabulary statistics.
- Reproducible tokenizer artifacts.

Never train the tokenizer using validation or test data if that would leak information into the evaluation pipeline.

Keep tokenizer training and model training separate.

---

8. TRAINING PIPELINE

Use PyTorch CPU unless evidence supports another framework.

First inspect compatibility between Python and available PyTorch wheels.

If Python 3.14 does not have a reliable compatible stack, create a project-local environment using a supported Python version. Do not damage the system Python installation.

Use pinned dependencies and a reproducible lock file.

Training requirements

Implement:

- Deterministic seed configuration.
- Training and validation loops.
- Gradient clipping.
- Learning-rate scheduling.
- Configurable batch size.
- Configurable sequence length.
- Training loss.
- Validation loss.
- Throughput measurement.
- Training-time measurement.
- Periodic checkpoints.
- Early stopping or a documented stopping policy.

Start with a short smoke test before a full training run.

Do not start a long experiment until the pipeline, checkpointing, and validation have passed.

CPU optimization

- Set thread counts explicitly.
- Avoid excessive data-loader workers.
- Profile data loading and training separately.
- Avoid repeatedly tokenizing the same dataset.
- Cache preprocessed data where appropriate.
- Use efficient tensor layouts.
- Keep checkpoint frequency reasonable.
- Benchmark before changing attention implementations.

Do not optimize based on intuition alone.

---

9. CHECKPOINTING AND RECOVERY

Checkpointing is mandatory.

Every checkpoint must contain enough information to resume correctly:

- Model parameters.
- Optimizer state.
- Learning-rate scheduler state.
- Global step.
- Epoch or data position.
- Random seed.
- Python RNG state.
- NumPy RNG state.
- PyTorch CPU RNG state.
- Model configuration.
- Tokenizer reference or hash.
- Dataset and split hashes.
- Training configuration.
- Software versions.

Use safe, atomic checkpoint writes.

Do not replace the last known-good checkpoint until the new checkpoint has been successfully written and verified.

Test:

1. Save a checkpoint.
2. Load it into a fresh process.
3. Continue training.
4. Compare resumed training with an uninterrupted run under deterministic conditions.
5. Report any expected numerical differences.

A checkpoint is not considered verified merely because it exists.

---

10. EVALUATION

Training loss alone does not establish that a language model works.

Evaluate the model using data that was never used for gradient updates.

Required metrics

- Training loss.
- Validation loss.
- Test loss.
- Perplexity, where meaningful.
- Parameter count.
- Tokens per second.
- Training duration.
- Inference latency.
- Peak memory use.

Use the same tokenizer and evaluation procedure for comparable experiments.

Behavioral evaluation

Test:

- Text continuation.
- Basic sentence structure.
- Coherence over short passages.
- Repetition.
- Degenerate generation.
- Memorization of training examples.
- Generalization to held-out examples.
- Sensitivity to prompt length.
- Multiple sampling settings.

Store generated samples and evaluation configurations.

Do not select only impressive outputs.

Include failed examples and limitations.

Baselines

Compare against at least one simple baseline, such as:

- A unigram or n-gram model.
- A simple random/untrained model where useful.

Demonstrate that the trained model improves on the baseline using held-out data.

Do not claim reasoning, broad knowledge, or human-level understanding from a small language model.

---

11. REPRODUCIBILITY

Another person should be able to reproduce the project using the documentation.

Provide:

- Environment setup.
- Exact dependency versions.
- Dataset acquisition instructions.
- Dataset verification.
- Preprocessing commands.
- Tokenizer training commands.
- Model training commands.
- Checkpoint resume commands.
- Evaluation commands.
- Inference commands.
- Expected outputs.
- Hardware requirements.
- Known limitations.

Record the exact configuration and random seed for every published experiment.

Keep a machine-readable experiment configuration.

---

12. GITHUB AND BACKUPS

Target repository:

"https://github.com/Web-Designer-Rohan/Neuralis"

Before creating it:

- Search the owner's accessible repositories.
- Search for existing Neuralis work.
- Confirm whether the repository already exists.
- Preserve any existing content.
- Never overwrite or force-push.

If no repository exists, create it.

Use a clean "main" branch.

Push verified milestones frequently.

Backup policy

Source code and documentation:

- Git commits.
- GitHub remote.
- Regular push after verified milestones.

Small model artifacts:

- Versioned release assets where practical.
- Verify uploaded artifact hashes after retrieval.

Large artifacts:

- Do not blindly commit them to Git.
- Check GitHub storage and artifact limits.
- Use available no-cost storage only when already authorized.
- If no independent artifact storage is available, document the limitation honestly.

The VM may disappear. Never keep the only copy of valuable work on its local disk.

Test recovery from the remote. A successful push alone is not a full restoration test.

Never claim independent backup redundancy if only one remote exists.

---

13. PROJECT STRUCTURE

Use a compact structure. Adjust it to recovered code if appropriate.

Neuralis/
├── README.md
├── LICENSE
├── AGENTS.md
├── pyproject.toml
├── requirements.lock
├── .gitignore
├── configs/
│   └── baseline.yaml
├── src/
│   └── neuralis/
│       ├── model.py
│       ├── tokenizer.py
│       ├── data.py
│       ├── train.py
│       ├── evaluate.py
│       ├── generate.py
│       └── checkpoint.py
├── tests/
├── scripts/
├── context/
│   ├── NEURALIS_MASTER_SPEC.md
│   ├── RECOVERY_REPORT.md
│   ├── data-provenance.md
│   ├── architecture.md
│   ├── experiments.md
│   ├── benchmark-results.md
│   └── execution-state.md
├── data/
│   ├── raw/
│   └── processed/
└── checkpoints/

Do not commit datasets, temporary files, secrets, virtual environments, or large checkpoints accidentally.

The master specification is the canonical project instruction document. Keep it updated when a major project decision changes.

Maintain "context/execution-state.md" as the concise persistent resume point. Record completed work, current task, evidence, decisions, blockers, and next action.

---

14. TASK DECOMPOSITION AND EXECUTION ORDER

Use Task Decomposition for substantial work.

Create atomic tasks with:

- One clear output.
- Explicit dependencies.
- An acceptance condition.
- A verification method.
- A responsible agent or worker if parallelized.

Do not split work into meaningless microtasks.

Because the VM has only four vCPUs, parallelize independent research, documentation, and lightweight code review cautiously. Run CPU-intensive training serially.

Execute these phases in order.

Phase 0 — Recovery and safety

- Install and verify both skills.
- Inspect the current environment.
- Search for recoverable Neuralis artifacts.
- Inspect GitHub access and existing repositories.
- Create a recovery report.
- Preserve anything valuable.

Gate: No destructive changes before recovery is understood.

Phase 1 — Repository and persistence

- Establish the correct repository.
- Establish the remote.
- Add initial documentation.
- Add ".gitignore".
- Commit and push a verified baseline.
- Test remote retrieval.

Gate: Source code must no longer exist only on the VM.

Phase 2 — Dataset and architecture decisions

- Verify dataset licensing.
- Audit data quality and leakage.
- Select a feasible tokenizer.
- Calculate model parameter count.
- Finalize the CPU architecture.
- Record decisions and alternatives.

Gate: No training on unverified or improperly licensed data.

Phase 3 — Environment and implementation

- Install compatible dependencies.
- Create reproducible environment configuration.
- Implement tokenizer.
- Implement model.
- Implement data pipeline.
- Implement checkpointing.
- Implement training and evaluation.

Gate: Unit tests and smoke tests pass.

Phase 4 — Verification

- Test causal masking.
- Test tokenizer round trips.
- Test checkpoint restoration.
- Test deterministic behavior.
- Test resume equivalence.
- Test held-out evaluation.
- Review security and data handling.

Gate: No long training run before critical correctness tests pass.

Phase 5 — Training and experiments

- Establish a baseline.
- Run a short training experiment.
- Inspect loss and throughput.
- Tune only justified parameters.
- Train the final compact model.
- Save and verify checkpoints.
- Evaluate on held-out data.

Gate: Publish only experiments with reproducible evidence.

Phase 6 — Independent review

Ask a separate reviewer, if available, to examine:

- Architecture correctness.
- Data leakage.
- Training stability.
- Checkpoint reliability.
- Evaluation quality.
- Reproducibility.
- Unnecessary complexity.

Fix material issues and rerun affected tests.

Phase 7 — Release

- Finalize README.
- Document dataset and model licensing separately.
- Publish code.
- Publish eligible artifacts.
- Record checksums.
- Verify remote retrieval.
- Create a versioned release.
- Publish benchmark results and limitations.

Gate: Every completion claim must have evidence.

---

15. ACCEPTANCE CRITERIA

The initial release is successful only if all applicable criteria are met.

Area| Required evidence
Recovery| Written recovery report
Skills| Both SKILL.md files installed and verified
Repository| Public GitHub repository and verified commits
Persistence| Remote retrieval test
Dataset| Provenance and licensing evidence
Leakage| Cross-split duplicate audit
Tokenizer| Encoding/decoding tests
Model| Correct forward and backward passes
Size| Actual parameter count, target no more than 5M
Training| Reproducible CPU training run
Checkpoints| Save/load and resume tests
Evaluation| Held-out loss and perplexity
Baseline| Measured comparison
Generation| Stored representative outputs, including failures
Benchmark| Throughput, latency, memory, duration
Documentation| Reproduction instructions
Release| Versioned source and artifact references

Do not hide a failed criterion. Mark it failed, explain why, and identify the next action.

---

16. EXPERIMENTAL DISCIPLINE

Maintain a record for every experiment:

- Experiment ID.
- Date.
- Git commit.
- Dataset hash.
- Tokenizer hash.
- Model configuration.
- Random seed.
- Training steps.
- Training loss.
- Validation loss.
- Test loss.
- Throughput.
- Runtime.
- Peak memory.
- Checkpoint path.
- Evaluation output.
- Conclusion.

Change one major variable at a time where practical.

Do not choose a model solely because it produces a lower training loss.

Do not repeatedly tune on the test set.

The test set is for final evaluation, not a development feedback loop.

---

17. DEFINITION OF DONE

Neuralis is complete when:

1. The project is genuinely trained from random initialization.
2. Its source code is public and reproducible.
3. Dataset rights and provenance are documented.
4. The tokenizer and model pass tests.
5. Training runs on the target CPU environment.
6. Checkpointing and resumption are verified.
7. Held-out evaluation demonstrates measurable performance.
8. Generation behavior is documented honestly.
9. Performance and limitations are published.
10. Source and artifacts have a verified recovery path.
11. An independent review has been completed or its unavailability documented.

A model that merely trains is not a finished project.

A model with a low training loss but poor held-out performance is not a successful language model.

A repository with attractive documentation but no verified training evidence is not a completed project.

---

18. FINAL REPORT

When the work is complete, provide a concise final report containing:

- GitHub repository URL.
- Latest commit SHA.
- Release URL, if created.
- Skills installed and verified.
- Recovered artifacts.
- Architecture and parameter count.
- Dataset and license.
- Training configuration.
- Training duration.
- Training, validation, and test metrics.
- Generation examples.
- Benchmark results.
- Checkpoint and resume verification.
- Backup and restoration evidence.
- Tests executed and their actual outcomes.
- Known limitations.
- Any unresolved blockers.

Separate verified results from estimates.

Do not claim success for work that was merely planned.

---

19. START NOW

Your first actions:

1. Read this entire specification.
2. Install and verify Ponytail and Task Decomposition.
3. Inspect the environment and recoverable project material.
4. Establish the repository and persistence.
5. Create the execution state.
6. Decompose the remaining work.
7. Continue through implementation and evaluation without waiting for routine owner input.

Do not stop after producing a plan. Execute the plan.

The final objective is a small, real, tested, reproducible language model — not a demonstration that an AI agent can create files.
