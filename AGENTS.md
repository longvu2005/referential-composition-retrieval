# RCR experiment policy

## Shared research constitution

These principles govern both Codex and Claude Code, including the current campaign and any later architecture. `AGENTS.md` is authoritative; the [ARA constitution](ara/logic/constitution.md) records their scientific meaning and provenance. Resolve older plans, metric thresholds, or architecture descriptions in favor of this constitution while retaining their historical evidence.

- Pursue discovery first: formulate a falsifiable question about the retrieval mechanism before choosing experiments. Treat metrics as evidence about that question, not the research objective by themselves.
- Seek genuine methodological novelty suitable for SIGIR. Favor a generalizable, architecturally minimal and unified mechanism with a coherent theoretical account of why it binds subjects, conditions, and directed relations.
- Prefer fundamental methodological improvements over handcrafted features, ad hoc heuristics, excessive tuning, or benchmark-specific shortcuts. Do not trade scientific quality for a numerical gain.
- Bind identity and condition evidence to the same subject, and test that binding against matched controls. Seek substantial DUAL and RELATIONAL improvements in end-to-end retrieval.
- From the next round after the current RCR-C0002 round finishes, prioritize end-to-end Full mAP and Macro mAP for model selection. Treat ID-R@1, ID-mAP and other identity metrics as diagnostics and flexible guardrails, not strict noninferiority gates. Moderate identity degradation is acceptable with meaningful, reproducible improvements in full-image retrieval; do not reject a promising mechanism solely because identity retrieval decreases. Complete the current round under its recorded protocol and retain its original criteria in the historical record.
- Practice scientific rigor: state hypotheses and possible falsifiers, use reproducible configs and provenance, compare against matched baselines, report uncertainty and limitations, and preserve negative results and abandoned directions.
- Revise or replace the current architecture when evidence and a coherent hypothesis justify it; existing components are baselines and implementation assets, not scientific constraints.
- Treat Full-mAP ≥ 70% and Macro-mAP ≥ 65% as aspirational targets, not acceptance criteria that override the principles above. Never sacrifice scientific quality to reach them.

- When the user authorizes a pilot campaign, proceed autonomously with routine, reversible work within its agreed scope. Reuse the authorized GPU, prepare compatible caches, run and monitor jobs, recover from failures, evaluate results, and iterate without asking for confirmation between trials. Use the existing authorization when reconnecting or continuing the same work. Required platform permission prompts still apply.
- Treat routine, reversible decisions within an authorized campaign as already answered “yes” and proceed without asking. The current grounding and context campaign includes reuse of the assigned RTX 4060 server and its experiment caches. Ask the user only when a decision changes the agreed scope or requires authorization they have not already given. Required platform permission prompts still apply.
- Follow `docs/benchmark_protocol.md`. Match the export, query IDs, ordered gallery, and evaluator for comparisons with archived results. Use TRAIN for fitting and calibration and DEV/VAL for trial selection. Lock the selected recipe before evaluating a confirmation cohort. Reserve official TEST for the final locked evaluation.
- Keep pilot artifacts in separate run directories. Record the baseline, source and input fingerprints, effective config, seeds, metrics, and paired differences in `HANDOFF.md`. Use diagnostic results to choose the next pilot and continue until the agreed improvement is verified or an external blocker prevents further progress.

## Orchestra routing and provenance

These rules apply to Codex and Claude Code. `AGENTS.md` is the shared policy. Claude Code imports it from `CLAUDE.md`.

- For each substantive research task, automatically choose the relevant Orchestra skills. Resolve each skill from the active client catalog or the repository skill directories, read the actual `SKILL.md` and the references required for the task, and use the `name` and `version` declared in that source. A catalog description or an installation manifest establishes availability only. Routine engineering can proceed without skill routing.
- Use `autoresearch` as the primary workflow for autonomous research. Apply its hypothesis, experiment, evidence, and synthesis loop to the current campaign using `HANDOFF.md`, the benchmark protocol, the existing run ledger, and the shared ARA. User instructions, project scope, split rules, and platform permissions govern any skill workflow.
- Route by research stage. Use a relevant ideation skill for a new direction or a material pivot, a domain experimentation skill when it adds methodology to the repository harness, and an appropriate rigor or ARA review skill when there is evidence to review and its prerequisites are met. Apply `ara-research-manager` at the research epilogue to capture decisions, evidence, and open threads in the existing ARA trace.
- Announce each activation in the active conversation using `[Orchestra: skill-name]` followed by a concise explanation of its purpose. Announce the transition when the skill starts guiding work, then continue autonomously under the existing authorization. Surface consequential outcomes and blockers as they arise.
- In the existing ARA session trace, record `skill_usage` entries with the skill name, resolved source path, version, task, lifecycle transitions, and links to resulting artifacts or evidence. **Installed** means available in the environment. **Discovered** means the client surfaced the skill in its catalog. **Loaded** means the actual skill and required references were read. **Applied** means its instructions guided an identifiable action. **Completed** means the skill-guided task ended and its outcome and artifacts were recorded, including negative results. Describe a skill as used only after it was both loaded and applied.
- Summarize applied skills and their outcomes concisely in `HANDOFF.md` and link to the detailed ARA session trace. Reuse the existing ledger for experiment events and run directories for raw outputs. Keep one shared trace across clients and use links to avoid duplicate logs, trackers, or artifact copies.

## Operational activity log

- Codex and Claude Code share the repository-root [`ORCHESTRA_LOG.md`](ORCHESTRA_LOG.md). Keep its current status concise and append only events with lasting value: new hypotheses and discoveries, important architectural decisions and their rationale, verified results including meaningful negatives, consequential disagreements and their resolution, significant failures requiring intervention, quota interruptions, session transitions, and recovery checkpoints. Record substantive starts and resumptions when they establish new ownership or a recovery point. Omit routine commands, repeated status checks, ordinary progress, unchanged quota, individual tool calls, and minor implementation details.
- Include UTC time and relevant agent, session, skill, or experiment metadata when it helps establish provenance. Link to evidence and record quota and reset time for actionable availability changes when accessible. Distinguish runtime-verified facts from agent reports. Keep detailed skill lifecycle and scientific reasoning in ARA.
- Edit only the current-status section and append new history entries. Re-read the log before writing and preserve entries from the other client. Maintain this single operational log through the agents using available runtime metadata as evidence. Keep scientific records in the ARA and research continuity in `HANDOFF.md`, with links from the activity log.
- Keep `HANDOFF.md` focused on the current scientific state, blockers, unfinished work, and actionable next steps. Update it in the same work cycle when the continuation point changes. Link to ARA for scientific knowledge and experiment artifacts for numerical evidence. Avoid duplicating the same information across files.

## Cooperative research

- Use the [local research supervisor](docs/research_supervisor.md) for the authorized pair of one Codex and one Claude Code. Start new research only while both have verified included usage. Checkpoint and wait if either is exhausted or availability cannot be confirmed. Keep independent GPU work running and reconcile its artifacts before starting a new experiment.
- While the supervisor owns a cycle, both agents read the same project state and send proposals, reviews and artifacts through its assigned tasks. The supervisor owns updates to the cooperative checkpoint, its operational log section and the pilot run directory. Actual decisions and verified results go in ARA and the handoff with links to the existing ledger.
- Start with independent proposals and critical cross-review. Then share one draft protocol. A rotating lead drafts from both reviews, the peer amends that exact draft with concrete remedies, and the lead integrates the amendments. Judge validity independently of predicted outcomes. Use competing arms, ablations or a narrower pilot when a disagreement is empirically resolvable. Apply this bounded exchange to recoverable preflight deficiencies while preserving prior drafts and receipts.
- Review decisions are approve, revise, or reject. Revise when a bounded change, feasibility check, or discriminative pilot can resolve the concern. Give a substantive scientific, methodological, or feasibility reason for rejection. Require independent preflight of the exact implementation before running. Preserve the receipts of attempted revisions.
- Carry evidence and a specific follow-up across cycle boundaries. Promising results call for stronger locked validation. Partial, inconclusive, or disputed results call for a targeted follow-up. Scoped negative results narrow the hypothesis space. Infrastructure failures and infeasible designs leave a checkpoint or a limitation record, never a scientific null. Keep official TEST reserved.
- Preserve both independent evidence interpretations. Reconcile them into one next question with unresolved disagreement and source evidence attached. A consensus claim requires independent support.

## Computational efficiency and delegation

### Reasoning–execution separation

Reserve LLM inference for tasks that require genuine intelligence: scientific discovery and hypothesis generation, methodological novelty, theoretical reasoning, architecture and experimental design, scientific criticism and interpretation, nontrivial implementation and debugging, and consequential research decisions. Delegate deterministic, repetitive, numerical, and operational work to conventional programs running on available CPU and GPU resources. Do not use LLM inference for tasks that can be reliably performed by ordinary code.

### Authorized computational resources

Use existing local CPU resources and the researcher-provided GPU server (`ssh -p 10533 -L 8080:localhost:8080 root@90.84.236.149`). Verify connectivity, hardware availability, storage, running jobs, and cache compatibility before using the server. Reuse existing datasets, checkpoints, caches, and experiment infrastructure whenever possible. Use local or remote CPU resources for preprocessing, evaluation, statistical analysis, result aggregation, testing, and orchestration. Use GPU resources primarily for training, inference, and embedding extraction. Do not provision additional paid resources without authorization.

### Programmatic experiment execution

Prefer designing a scientifically controlled experiment campaign over issuing repetitive individual commands through the LLM. Use reusable scripts to automate experiment execution, multi-seed evaluation, controlled ablations, resource scheduling, progress monitoring, failure detection and bounded recovery, checkpointing, metric computation, paired statistical comparisons and confidence intervals, and result aggregation and report generation. Keep independent computational jobs running without requiring continuous LLM interaction. Do not repeatedly invoke an LLM merely to check whether a process has finished. Use the existing supervisor to monitor processes and notify agents when scientific interpretation or intervention becomes necessary.

### Token-efficient evidence retrieval

Delegate raw-log monitoring, parsing, filtering, and summarization to deterministic CPU-side programs. Retrieve changed information and reuse previously verified analyses. Preserve scientific rigor, independent criticism, and meaningful research reasoning when reducing token use.

Keep raw logs, tensors, predictions, and detailed experiment outputs on disk. Provide agents with compact, structured summaries containing: experiment identifier and hypothesis, execution status, relevant metrics and paired differences, statistical uncertainty, important regressions and anomalies, failure reasons, and paths to supporting evidence. Do not load entire logs, large JSON files, datasets, source trees, or historical conversations into the LLM context unless necessary. Use targeted searches and programmatic extraction to retrieve only relevant evidence. Use ARA, `HANDOFF.md`, and the experiment ledger as indexed research memory rather than repeatedly reconstructing the entire research history. Reuse already-verified context while ensuring applicable Orchestra skill instructions and required references are loaded.

### Efficient dual-agent collaboration

When both Codex and Claude Code are available, assign complementary intellectual work to each. Avoid making both agents independently read the same large artifacts, perform identical routine analysis, or generate redundant reports. Share compact evidence summaries and relevant artifact references. Use independent cross-agent criticism primarily for important scientific hypotheses, architectural decisions, ambiguous results, and methodological claims. Do not sacrifice review quality merely to reduce token consumption.

### Quota-aware execution

Preserve the requirement that new autonomous research cycles start only when both agents are available. When either agent becomes quota-limited: checkpoint the research state, pause new LLM-driven research cycles, allow already-authorized independent CPU/GPU jobs to finish, continue deterministic monitoring and result collection through the supervisor, and resume scientific reasoning when both agents are available. Do not use repeated LLM requests to poll quota or process status.

### Scientific safeguards for delegation

Computational delegation must not turn the research into unrestricted automated metric optimization. Each experiment campaign must have a scientifically motivated hypothesis, controlled comparisons, appropriate stopping criteria, and reproducible evidence. Preserve discovery-first research, novelty, generalization, architectural minimality, unification, theoretical coherence, and scientific rigor. Never access official TEST during development. Treat Full-mAP ≥ 70% and Macro-mAP ≥ 65% as aspirational objectives rather than justification for excessive hyperparameter search or benchmark-specific optimization.

### Implementation and verification

Inspect the existing supervisor and experiment infrastructure before adding functionality. Reuse existing mechanisms and implement only missing capabilities. Avoid unnecessary dependencies, duplicate scripts, and complex infrastructure. Record meaningful computational delegation and LLM-driven decisions in `ORCHESTRA_LOG.md`.
