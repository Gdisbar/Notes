# AI SDLC (SEZG534) — 100 Scenario Q&A · Condensed Recall Version

Compressed study sheet: every Q&A below is a **recall skeleton** from which you can re-create the full model answer. Q numbers match the full document (`AI_SDLC_SEZG534_100_Scenario_QA.md`) — open the matching question there whenever you want to check or polish your re-created answer.

**How to re-create an answer from a skeleton**

- The bold line still reads as the mini-scenario: persona (who asks) + situation (what's wrong/needed) + the exact ask.
- Each bullet is one point of the model answer, in the original order. Re-create by expanding every bullet into 1–3 full sentences, then add linking sentences between points.
- Notation: `→` = sequence/flow · `;` = parallel points · `=` = definition · `e.g.` = example · a numbered `1.…N.` block means the answer enumerates exactly N items, in that order.
- All numbers, percentages, framework/tool/standard names and named examples are verbatim — reuse them exactly as written.
- If you can reproduce every bullet and the order, you can rebuild the full answer.

**Coverage map**

| Sessions | Topic | Questions |
|---|---|---|
| CS1 | Introduction: SDLC phases, AI adoption, capability vs value | Q1–Q5 |
| CS2 | SDLC models & paradigm shift, AI impact by phase | Q6–Q12 |
| CS3 | Five engineering shifts, competencies, economics, risks | Q13–Q20 |
| CS4 | AI fundamentals: capabilities, ML, reasoning, System 1/2 | Q21–Q28 |
| CS5 | Tokens, tokenization, context window, tokenomics | Q29–Q35 |
| CS6 | Agents, harness, context engineering, RAG, AI layers | Q36–Q46 |
| CS7 | PE vs fine-tuning, AI vs ML engineering, MCP, AI stack | Q47–Q51 |
| CS8 | AI-Native SDLC, SDD, Spec Kit, Kiro, playbook | Q52–Q58 |
| CS9 | Requirements lifecycle, specification spectrum, ADRs | Q59–Q64 |
| CS10 | Design & architecture: deep modules, sinks, cost-of-change | Q65–Q71 |
| CS11 | Coding: collaboration patterns, guardrails, Lattice, library replacement | Q72–Q78 |
| CS12 | Testing non-determinism, sources of AI code, code review | Q79–Q81 |
| CS13 | AI in testing: self-healing, defect prediction, testing AI software | Q82–Q87 |
| CS14 | Delivery metrics: DORA, AI Impact Framework, AWS, DX Core 4, ROI | Q88–Q95 |
| CS15 | Deployment vs release, governance (EU AI Act, NIST, ISO), HITL gates | Q96–Q100 |

---

## Contact Session 1 — Introduction

**Q1. Team lead of new product team: HR manager wants a one-page note on which roles own each SDLC phase and what artifacts they produce**
- SDLC = planning, developing, testing, deploying, maintaining software; goal: high quality within cost and time estimates
- 1. Planning & Feasibility: PM, Engineering Lead, Business Stakeholders → scope, budget, resources, high-level timelines
- 2. Requirements Analysis: Business Analyst + Product Owner → user stories, Software Requirement Specification (SRS), acceptance criteria
- 3. Design & Architecture: Solutions/System Architect + UI/UX Designer → architecture diagrams, database schemas, API specs, wireframes
- 4. Implementation: frontend/backend/mobile Software Engineers → production code, unit tests, peer reviews vs design specs
- 5. Testing & QA: QA Engineers, Automation Testers → functional, integration, regression, performance tests; bug tracking
- 6. Deployment: DevOps Engineers, Site Reliability Engineers (SREs) → CI/CD pipelines, production infrastructure, releases, cutover
- 7. Maintenance & Support: SREs, Support Engineers, Operations → uptime/performance monitoring, security patches, incident management, feature requests
- Pattern: accountability flows business (PM/BA/PO) → technical (architects/devs) → operational (QA/DevOps/SRE)

**Q2. Director in mgmt review: "AI is replacing developers." Correct with 2025 adoption data**
- Core: augmentative, not replacement
- Anthropic Economic Index 2025: 36% roles use AI ≥¼ tasks; 4% extensive; 57% usage = augmentation
- Dominant pattern: human+AI collaboration (delegate + review output), not headcount cut
- Implication: invest in AI workflows, review capacity, verification skills
- Caveat: only 4% extensively automated today

**Q3. Your CTO asks: "If AI writes code so fast, why aren't our delivery times collapsing?" Answer using the 40/60 split of developer time**
- Writing code is not the majority of developer work
- ~40% of time = core feature work; ~60% = "The Everything Else"
- "The Everything Else": meetings, reviews, coordination, debugging, environments, documentation, communication, context-switching
- AI accelerates the 40%; the 60% runs at human speed → delivery improves only partially
- Capability vs productivity: value depends on whole lifecycle, not just code production
- Implication: measure/optimize full pipeline — review waits, approvals, handoffs, deployment — not just code-gen speed
- Otherwise apparent speed gains absorbed by unchanged surrounding processes

**Q4. Colleague: "the model demoed brilliantly, so we should see the gains immediately in production." Explain the capability vs productivity (actual deployed value) distinction for adopting AI in the SDLC**
- Capability = what model does in a demo; productivity = value actually deployed into production
- Gap closed by surrounding system: context engineering, guardrails, review/verification capacity, pipeline integration, governance
- AI-driven SDLC: new constraints at technical, organizational, cultural levels; change velocity amplifies engineering risk
- Speedups: intent-to-spec conversion, agentic coding, self-healing tests, AIOps
- Redesign: validation strategies, quality gates, human-in-the-loop decision points, ownership/accountability, ops feedback loops
- Measure lifecycle health: balanced productivity, quality, reliability indicators — never speed alone
- Bottom line: without redesigned controls + measurement, demo capability never becomes safe deployed productivity

**Q5. Your project sponsor asks what specifically changes in an AI-augmented SDLC compared to what the team already does. Summarize the re-framing of the SDLC under AI acceleration**
- 1. SDLC models evolve under acceleration; AI-driven change velocity amplifies engineering risk → control points adapt
- 2. AI-assisted requirements, design, coding, refactoring, testing, review compress phases → bottlenecks move
- 3. Developer–AI interaction changes flow; limits/risks/validation/gates rethought; verification replaces authoring as scarce resource
- 4. Explicit human-in-the-loop decision points across lifecycle: quality, safety, release control
- 5. Redefine ownership and accountability for continuously changing, AI-authored artifacts
- 6. Ops and incident feedback loops feed development continuously
- 7. Measure lifecycle health: balanced productivity, quality, reliability — never speed alone
- CO1–CO4: model evolution; AI fundamentals/prompting/agentic workflows; all-phase application; governance (validation, HITL, health metrics)

---

## Contact Session 2 — Foundations and Paradigm Shift

**Q6. You are advising three projects: a safety-critical medical device, a startup MVP needing weekly customer feedback, and an e-commerce platform needing frequent zero-downtime updates. Which SDLC models fit and why?**
- 1. Waterfall (1970): sequential, docs-heavy, zero early feedback → safety-critical device: planning, traceability, docs before code
- 2. V-model (1980): waterfall evolution, test phase per development stage → best fit: medical device
- 3. Agile: iterative, customer feedback in sprints; ancestors Iterative (1975), Incremental (1978) → fits startup MVP
- 4. DevOps: CI/CD, dev-ops bridging, collaboration + automation → quick safe deployments; fits e-commerce zero-downtime
- Key: goal of any SDLC = high-quality software within cost and time estimates
- Model choice follows dominant constraint: predictability/verification vs feedback vs operational continuity

**Q7. Compare the four SDLC eras (Waterfall, Agile/Scrum, DevOps/CI-CD, AI-Native/Agentic) on iteration cycle, primary bottleneck, primary output, and AI transformation**
- 1. Waterfall (1970s–1990s): months–years; rigid handoffs, zero early feedback; docs before code; AI: specs → code/tests
- 2. Agile/Scrum (2000s–2010s): weeks (sprints 2–4); communication overhead; working software; AI: stories, velocity, initial PRs
- 3. DevOps/CI-CD (2010s–2020s): days–hours; operational handoffs; continuous integration, infrastructure-as-code; AI: diagnostics, auto-remediation, deploy-risk prediction
- 4. AI-Native/Agentic (2020s+): real-time, intent-driven; verification, architectural governance, hallucination; autonomous feature synthesis + HITL; author → orchestrator/reviewer
- Pattern: each era removed previous bottleneck; AI moved constraint: writing code → verifying/governing it

**Q8. Your organization asks why it should move from its current model at all. List the key factors driving SDLC model evolution**
- 1. Accelerate delivery, reduce time to market
- 2. Continuously incorporate customer feedback
- 3. Reduce project risk and cost
- 4. Increase productivity, collaboration, business alignment
- 5. Enhance software quality and security
- 6. Frequent updates to complex infrastructure without disruptions (no-downtime)
- 7. Increase automation
- 8. Personnel/developer/skill shortage
- 9. Rapid technology evolution: hybrid clouds, containers, low-code platforms, 5G, IoT, AI, Big Data
- Business pressure for speed, feedback, quality + technology shifts + talent scarcity forced each model change
- AI = current forcing function → AI-native/agentic SDLC: humans orchestrate and verify, not author every artifact

**Q9. Phase 1 (Requirements & Architecture): PM still plans to hand-write a PRD; architect designs schemas and APIs manually over weeks. Describe the AI-accelerated alternative**
- Intent-to-Spec: meeting transcripts / high-level prompts → structured artifacts, e.g. OpenAPI specifications, database schemas
- Architectural Simulation: agents evaluate system topology for concurrency bottlenecks pre-implementation, while change is cheap
- Value: weeks of effort → specs stress-tested in hours; humans review/correct intent rather than draft
- Caution: validate AI specs against real stakeholder intent (SDD/specification discipline, covered later)
- Architect judgment remains control point for architecturally significant decisions

**Q10. Your dev team uses AI copilots for code completion. Explain how the coding phase is transforming beyond autocomplete, using the "Copilots to Autonomous Agents" trajectory**
- Traditional: manual boilerplate, syntax lookup on docs sites, handcrafted unit tests
- Trajectory: context-aware completion → autonomous agents
- Endpoint: modify dozens of files in parallel from single prompt; plan → edit → run checks
- Boilerplate + test scaffolding largely delegated
- Developer shifts from authoring diffs → specifying tasks, supplying context, reviewing agent output
- New bottleneck: review/verification — agents outpace human inspection ("verification tax")
- AI-native era bottleneck: human verification, architectural governance, AI hallucination
- Invest: review tooling, guardrails, tests — not just copilot licenses

**Q11. Your QA team maintains brittle Selenium/Cypress scripts that break whenever the UI changes. Describe the AI-accelerated approach to Phase 3 (Testing & QA)**
- Self-Healing Test Suites: AI agents auto-update element locators during CI when UI structures change
- Flow: monitor DOM → detect change → identify updated locator (multiple fallback strategies) → repair → confirm fix
- Maintenance effort collapses
- Autonomous Edge-Case Generation: LLMs read code branches → suites for edge cases manual design misses
- Testing shifts: reactive, maintenance-heavy → self-maintaining, generative; QA = risk evaluation + AI agent orchestration
- Caveat: circular validation — agent generates code and tests from same assumptions
- Guard: ground tests in specifications + independent verification — mutation testing, verification gates

**Q12. Your release process still relies on 24–72-hour human peer reviews and 2 AM log-tracing during incidents. Show how Phase 4 (Code Review & Governance) and Phase 5 (Operations/AIOps) change under AI**
- Phase 4 old: 24–72-hour peer reviews miss subtle security flaws, edge cases (fatigue)
- Static & Semantic AI Reviewers: real-time semantic analysis before human notification
- Flags: OWASP Top 10 vulnerabilities, performance regressions, architectural pattern violations
- Humans review pre-filtered diff with machine-flagged risks, not everything cold
- Phase 5 old: 2 AM Splunk log search, manual stack-trace tracing
- Autonomous Remediation: agents analyze runtime logs, correlate with recent pull requests
- Then: auto-generate fix or rollback → root-cause summary to on-call SRE
- Control principle: AI detects, diagnoses, drafts; humans keep approval gate on merges/production execution
- Prefigures HITL/HOTL autonomy gates (governance session)

---

## Contact Session 3 — Foundations and Paradigm Shift (Shifts, Economics, Risks)

**Q13. An executive asks you: "What actually changes in software engineering when AI writes most of the code?" Present the five major shifts**
- 1. Dev effort no longer bottleneck — MVP scope-cutting, UX-first design, prioritization obsolete; implementation cost → 0
- 2. Roles less siloed: PM→dev→QA→SRE handoffs blur into combined roles (PM/developer; developer/QA/SRE)
- 3. Decisions reversible: one-way doors = months-long refactoring; free regeneration → disposable microservices, abundant commodity code
- 4. Accountability foggier: "you built it, you run it" breaks; AI authors ~80% of code/tests/PRDs
- 5. Outcomes probabilistic: deterministic input→output replaced by GenAI non-determinism → mission-critical needs continuous evaluation
- Net: engineering value inverts from writing code → specifying, verifying, orchestrating, governing intelligent systems

**Q14. PM: "if implementation effort drops near zero, why still need scope-cutting & prioritization?" — Shift 1 re-framing, both examples**
- Before: scarce dev effort drove MVP scope-cutting, UX-first design, rigorous prioritization — building was expensive
- Constraint moves: "can we build it" → what's worth building + how to verify it
- Example 1: parallel exploratory prototypes vs trimmed MVP; evidence (user response, telemetry) picks winner
- Exploration substitutes upfront prediction
- Example 2: design docs from human coordination → machine-readable specs AI agents execute
- Effort shifts: explaining to humans → constraining machines
- Enduring value: deciding what to build — intent, judgment, outcome prioritization
- Shift: writing software → designing, orchestrating, verifying, governing intelligent systems

**Q15. Architect: "get architecture right first time — refactoring takes months" — challenge via Shift 3; what stays hard to change?**
- Shift 3: decisions less "hard to change" — code regeneration virtually free
- Old: architectural decisions = one-way doors; refactoring took months of scarce dev effort
- Example: disposable microservices — generate, try, throw away; code = abundant, disposable commodity
- Prototype three topologies, keep the one that works — no first-design commitment
- Architect's framing outdated for anything that is pure code
- Still expensive: system invariants & state consistency, data topology/storage model migrations, new non-deterministic boundaries
- AI can't bypass distributed locking, ACID guarantees, multi-terabyte data migrations
- Reframe: blast radius, auditability, latency budgets, invariant protection — not "how long to code"

**Q16. Board after AI-code supply-chain vulnerability incident: "who is accountable?" — answer via Shift 4**
- Shift 4: accountability foggier when AI authors artifacts
- Old rule "you built it, you run it" = clear human accountability
- AI generates 80% of code, tests, PRDs → chain breaks unless governance redesigns it
- Example 1 — supply-chain attack: agent hallucinates package dependency / insecure library
- Accountability: humans who configured agent permissions, guardrails, review gates
- Must show traceable records — audit trails, decision records — else liability unassignable
- Example 2 — compliance & algorithmic auditability: regulated outputs need evidence of production, validation
- AI-authored artifacts carry provenance metadata: who/what generated it, who reviewed it
- Accountability never delegated to model — stays with named human owners
- Enforced: human-in-the-loop gates, guardrails, signed approvals, audit trails linking AI actions to human approvers
- Design accountability chain before the incident, not after

**Q17. "How do we test mission-critical systems when tools are inherently uncertain?" — Shift 5 with evals example**
- Shift 5: outcomes probabilistic, not guaranteed
- Before deterministic: same input → same output; passed test suite = repeatable certificate
- GenAI non-deterministic: identical prompts yield different outputs; one test run can't certify behavior
- Example: static unit tests → continuous LLM evaluation suites (Evals)
- Evals repeatedly grade outputs against rubrics: quality, safety, relevance, factual correctness
- Track statistical behavior distributions; catch regressions across model versions, prompts, contexts
- Response: (1) verification becomes statistical — thresholds like 95% semantic alignment, not exact matches
- (2) evaluation continuous — releases, prompt changes, production traffic (shadow testing, drift monitoring)
- (3) deterministic boundaries around probabilistic components — validated inputs/outputs, guardrails, human gates for high-consequence actions
- Mission-critical = wrap uncertain components in certain, verified envelopes

**Q18. Defining "future software engineer" job profile — via inverted engineering value, list + explain new core competencies**
- Source code cheap and scalable → enduring engineer value inverts
- From writing software → designing, orchestrating, verifying, governing intelligent systems
- 1. Intent articulation & architectural control: business intent → machine-actionable specs; keep architectural authority
- 2. Systematic verification & QA: evals, tests, guardrails, validation gates make probabilistic output trustworthy
- Verification replaces authoring as the scarce skill
- 3. Multi-agent orchestration: coordinate agent fleets, harnesses, tools, workflows — safe, goal-converging
- 4. Human judgment & accountability: own decisions, trade-offs, ethics, sign-off — accountable human in loop
- Transition needs 4 dimensions: Education (syntax mastery → systems curation), Tooling (orchestration + verification infrastructure)
- Processes (verification-first, human-in-the-loop lifecycles), Professional Practice (roles, metrics, governance)

**Q19. CFO: how does AI change software economics? Explain all three shifts + engineering implications**
- 1. End of "zero marginal cost" software
- Old: fractions of a cent per user (hosting, bandwidth) → 80–90% gross margins
- Now: variable compute cost per transaction (inference tokens, API calls, vector DB searches)
- Unoptimized 50-step LLM loop per click destroys margins — design for cost efficiency per query
- 2. "Build vs Buy" → "Token Cost vs Human Labor"
- Old trade-off: developer salary (build) vs vendor subscription (buy)
- New baseline: Inference Cost + Human Verification Cost vs Full Human Execution Cost
- 3. Pricing: per-seat subscriptions → outcome/value-based pricing
- Seats collapse when AI agents do human work
- e.g. $2 per resolved support ticket, $10 per automated deployment
- Track system-level outcomes (resolutions, completed tasks) as core telemetry — not just login activity

**Q20. Before org-wide AI coding assistant rollout, risk committee wants the risk landscape — SDLC risks grouped by category**
- 1. Code quality & security vulnerabilities
- Plausible but insecure code; hallucinated package dependencies (supply-chain attacks)
- Missing edge cases in generated tests; architectural drift, unchecked tech debt ("code slop")
- High-volume code bloat; context blindness (model misses project-wide constraints)
- 2. Human factor & cognitive risks
- Reviewer fatigue: approving PRs faster than genuine inspection; fundamental-skill atrophy
- 3. Legal, IP & compliance exposure
- Unclear provenance/licensing of AI code; overlap with training data; compliance obligations
- 4. Economic & operational risks
- Unmanaged token/compute costs erode margins; rework costs from discarded AI code
- Operational fragility if probabilistic components unbounded
- Message: pair acceleration with guardrails, verification gates, provenance tracking, cost telemetry, balanced metrics

---

## Contact Session 4 — Fundamentals of AI

**Q21. Stakeholder: what makes a system "AI"? Define AI + four core capabilities, software-engineering example each**
- AI = computer science + mathematics + data → systems doing tasks typically requiring human intelligence
- Four core capabilities mimic human thought processes:
- 1. Learning: improve task performance from data patterns, not explicitly programmed rules
- e.g. defect-prediction model improving as it sees commit/defect history
- 2. Reasoning: connect facts, apply logic, derive new conclusions from existing information
- e.g. LLM chain-of-thought analysis localizes a bug from a stack trace
- 3. Perception: translate raw physical/visual sensor data into structured, meaningful representations
- e.g. computer vision models detect objects in autonomous-driving camera feeds
- 4. Problem-solving/action: identify goal state, search/generate sequence of actions to reach it
- e.g. coding agent decomposes feature request into sub-tasks, executes tools, re-plans on failure

**Q22. Build: (a) spam classifier w/ labeled emails (b) customer segmentation, no labels (c) game-playing agent (d) face recognition — which ML techniques, why?**
- ML = statistical AI training autonomously on sample data, optimizing over time, no explicit programming
- (a) Supervised learning: needs human-labeled data (e.g. tagging images "dog"/"cat"); fits labeled spam/not-spam
- (b) Unsupervised learning: no labels; detects clusters/patterns (e-commerce recommendation engines); fits unlabeled segmentation
- (c) Reinforcement learning: learns trial-and-error via systematic rewards/penalties (self-driving cars, stock trading)
- Fits game-playing agent: learns moves from reward signals
- (d) Deep learning: multilayered brain-inspired neural networks; forward propagation, backpropagation correct errors
- Powers modern perception like face recognition
- Hierarchy: deep learning = evolved neural-network subset; all are ML approaches inside broader AI field

**Q23. Compliance team: does our rules-engine chatbot count as "AI with machine learning"? Clarify AI-ML relationship**
- Rule-based AI = rules engines, expert systems, symbolic AI, knowledge graphs
- Explicit human-programmed if-then-else statements; is AI but does not learn
- Only ML-capable models autonomously optimize performance over time
- Key relationship: all ML models are AI; not all AI involves ML
- Chatbot = legitimate AI (automates decisions via symbolic logic), not ML
- Nothing improves from data; rules change only when humans change them
- Need adaptation (e.g. new fraud patterns from data) → add ML component
- Need guaranteed, auditable, deterministic behavior → symbolic rules engine safer; regulators appreciate trade-off

**Q24. How do AI systems perform reasoning, and why does LLM chain-of-thought matter for engineering tasks like bug analysis?**
- Reasoning = connect facts, apply logic, derive new conclusions from existing information/premises
- 1. Symbolic & knowledge-graph AI: strict mathematical logic, predefined if-then rules → explicit guaranteed deductions
- 2. Probabilistic & statistical inference: outcome likelihoods from incomplete data (Bayesian networks, statistical distributions)
- 3. Chain-of-thought (neural reasoning): LLMs break complex prompts into intermediate logical steps before answering
- Mimics human step-by-step thinking
- Engineering: root-cause analysis needs intermediate deductions (trace stack, hypothesize, eliminate), not one-shot pattern matching
- Trade-off: symbolic = guaranteed correctness, narrow domain; probabilistic generalizes but uncertain
- CoT improves LLM reliability on multi-step problems but remains probabilistic → verification gates

**Q25. Describe how AI handles problem-solving and perception, with the approaches named in the notes**
- Problem-solving = identify desired goal state, search/generate action sequence from current state
- 1. Search & optimization algorithms: state-tree searches (A*, Monte Carlo Tree Search)
- Navigate massive decision spaces: chess, logistics routing
- 2. Agentic planning: break high-level task into sub-tasks, execute tools/API calls
- Check intermediate outputs; re-plan if a step fails
- 3. Constraint satisfaction: analyze mathematical parameters → valid configurations meeting strict criteria (airline flight scheduling)
- Perception = translate raw physical/visual sensor data into structured, meaningful representations
- 1. Computer vision: CNNs, Vision Transformers process raw pixel matrices
- Real-time object detection, scene segmentation, depth measurement (autonomous driving)
- 2. Speech & audio processing: convert continuous sound frequencies into text tokens (acoustic spectral models)
- 3. Multimodal fusion: frontier models fuse text, image, audio, sensor inputs into unified mathematical spaces
- AI "sees" and "hears" context as one integrated stream

**Q26. Trace AI evolution through its four phases and locate today's frontier**
- 1. Symbolic logic systems: earliest phase — rules + logical principles represent knowledge, draw conclusions
- Expert systems, if-then reasoning; deterministic but brittle, hand-built
- 2. Traditional ML (1990s–2010s): statistical models trained on data; classification/regression, mostly supervised, labeled data
- 3. Deep learning & foundation LLMs (2017–2023): multilayered neural networks
- 2017 transformer architecture → massive general-purpose foundation models; self-supervised, vast multimodal data
- Produced the ChatGPT moment
- 4. Test-time compute & reasoning models (2024–present) — current frontier
- Extra compute at inference time: internal reasoning traces, verify logic before answering
- System 2-style deliberate thinking
- Trajectory: rules → learned statistics → learned representations at scale → deliberate reasoning at inference time
- Each phase: more capability + more need for verification/governance disciplines (course focus)

**Q27. Define language model, foundation model, transformer; why self-supervision unlocked the ChatGPT moment**
- Language model = encodes statistical language info (word likelihood in context); basic unit = token
- Self-supervision = generates own training signal from unlabeled text (predict next token)
- Avoids massive human labeling cost/labor; crucial: large neural nets need enormous training data
- Foundation model = massive general-purpose AI on vast multimodal data (text, images, code, audio)
- Contrast: traditional deep learning = supervised learning on labeled data (regression, classification)
- "Large" = number of parameters
- LLMs built on transformer (2017): handles word sequences, captures patterns in text
- Self-attention = key innovation: attend differently at different moments → context-dependent understanding across long sequences

**Q28. Team must fix critical bug in complex microservices codebase: contrast traditional ML vs standard LLM vs reasoning model; explain System 1/System 2 thinking**
1. Traditional ML: flags likely buggy line/file via historical commit-log classification; can't write/evaluate fix
2. Standard LLM: one-pass plausible patch (System 1); risks missed edge-case races, breaking API changes
3. Reasoning model = fine-tuned LLM for multi-step problem-solving; reasoning traces; extra inference compute verifies logic
- Example: traces call stack across services → 3 root-cause hypotheses
- Hypotheses: memory leak, null pointer, race condition — edge-case simulations disprove two
- Then drafts fix → double-checks breaking dependencies → only then outputs final code
- Maps to System 1/System 2 thinking (Daniel Kahneman, Thinking, Fast and Slow)
- System 1 = fast, automatic, intuitive, pattern-based, low-effort; System 2 = slow, deliberate, conscious, effortful, analytical
- Pattern: System 1 = routine generation; System 2 (reasoning models, test-time compute) = high-consequence debugging/design
- S2A (System 2 Attention) = early inference-scaling example; rewrites prompt between input and response

---

## Contact Session 5 — Fundamentals of AI (Tokens, Context, Tokenomics)

**Q29. Developer asks: why LLMs process tokens not whole words or characters; how to estimate token counts**
- Token = character, word, or part-word ("-tion"); model-dependent; tokenization = breaking text into tokens
- Vs characters: tokens break words into meaningful components → far shorter sequences
- Vs whole words: fewer unique tokens → reduced vocabulary size, more efficiency
- Unknown words still processable: decompose into familiar subword chunks
- Rule of thumb (GPT-family): 1 token ≈ 4 characters ≈ 0.75 words; 100 tokens ≈ 75 words
- Practice: short common words ("is", "the", "and") = single tokens
- Longer/rarer words split: "tokenization" → "token" + "ization"; punctuation, spaces, line breaks also consume tokens
- Not text-exclusive: vision models = pixels as unit; audio = spectrograms then tokenized

**Q30. Compare the tokenization techniques and state which one most modern LLMs use**
1. Word: whitespace/punctuation split, whole words = tokens; simple but huge vocab, fails on unknown words
2. Character: every character = own token; tiny vocabulary, very long sequences, loses semantic chunks
3. Subword: balances vocabulary size vs sequence length; frequent words whole, rare → subword chunks
- Most modern LLMs use subword — typically Byte-Pair Encoding (BPE) or SentencePiece
4. Morphological: splits on linguistic morphemes (meaningful units)
- Code example: def calculate_sum(a, b): → ["def", " calculate", "_", "sum", "(a", ",", " b", ")"]
- Token IDs e.g. [1314, 17950, 29859, 6271, 11, 287, 3127, 220]
- Point: simple code line = many tokens; code carries token overhead (identifiers, punctuation, whitespace)

**Q31. AI-generated code mishandles custom identifiers like getUserPaymentHistory: how the model "sees" code; why tokenization creates failure modes**
- Humans read code semantically; tokenizer splits by statistical patterns from training vocabulary
- Common words = single tokens; custom identifiers (getUserPaymentHistory) split into many → fragmented semantic unit
- Cryptic identifiers: high token cost, unclear meaning
- Models operate on subword IDs, not raw text → subtle code-generation/analysis failure modes
- Model "understanding" of a name depends on how tokenizer happened to split it
- Older tokenizers treated code like regular English → fragmented whitespace, symbols awkwardly
- Mitigations: prefer conventional, common naming matching training vocabulary
- Unusual names + heavy formatting inflate token counts, degrade attention
- Character-level precision (string manipulation): delegate to tools, not model's token arithmetic

**Q32. How have modern models re-engineered tokenization for code; which system-level interventions exist instead of forcing the model to guess?**
- Older tokenizers (GPT-2/3) treated code like regular English → fragmented whitespace, symbols
- Modern models (GPT-4, Llama 3, Claude 3): purpose-built tokenizers accommodate code structure
- Early attention saw only token positions; modern adds positional metadata (token index + character offsets)
- Syntax-guided pre-training: Abstract Syntax Trees (ASTs) + linter feedback → syntax blocks = cohesive structural units
- Example: process_data with if-block ≈ 19 tokens (old) vs ≈ 10 (new)
- Intervention 1 — Code Interpreters & Latching Tools (delegate): model writes code, runs isolated, reads answer
- Intervention 2 — Structured Output Enforcers & Constrained Decoding (guard syntax)
- LLM generation = per-token probabilities (logits); invalid token blocking masks syntax-violating tokens (probability = 0)
- → guaranteed syntactically valid output; e.g. unindented if-block line, missing JSON quote

**Q33. Define the context window; enumerate exactly what counts toward it; why is it an engineering constraint, not just a product spec?**
- Context window = amount of text, in tokens, the model can consider/"remember" at once
- Limit = input prompt tokens + generated output tokens combined per inference call
- Counts toward it: everything in request + everything in response
1. System prompt + custom instructions
2. Conversation history (past messages + model's past answers)
3. Current user prompt (+ attached files/images)
4. Response currently being generated
- Engineering constraint: finite working memory; every addition consumes budget, affects attention quality
- Careless accumulation (logs, histories, full files) silently degrades output, inflates cost
- Context engineering = first-class discipline: decide what enters window each step
- Track token consumption like memory usage in any web service

**Q34. Agent degrades as conversations grow: inconsistent outputs, ignored mid-prompt instructions, compounding errors → name the four context-limit failures + monitoring principle**
1. Silent Degradation: quality quietly drops as window fills, no error message; answers, just worse
2. Attention Dilution ("Lost in the Middle"): attends best to start/end; buried middle effectively ignored
3. Inconsistent Behavior: same prompt, different behavior as context changes → breaks reproducibility
4. Cascading Failures: one degraded step (hallucinated intermediate result) feeds forward, compounding errors across trajectory
- Monitoring principle: track token consumption like web-service memory usage — degradation observable, not silent
- Responses: budget context (select/structure/compress); critical instructions at edges; reset/summarize sessions; instrument tokens/step

**Q35. After first quarter of LLM usage finance can't explain the bill: tokenomics problem set + industry response**
1. Black Box billing: token-metered pricing opaque; teams can't predict/explain costs from feature usage
2. Hidden costs beyond token: vector DB searches, retries, orchestration, integration, human verification time
3. Can't calculate AI ROI: no cost attribution per feature/query → value vs spend unknown
4. Inefficient model routing/waste: frontier models for trivial tasks, unbounded agent loops burn tokens
- Industry response: Linux Foundation launched Tokenomics Foundation — standardize AI cost measurement, attribution, outcome linkage
- Takeaway: model routing = cost-design decision (match model tier to task); instrument per-query cost
- One unoptimized 50-step agent loop per user click can destroy gross margins

---

## Contact Session 6 — Fundamentals of AI (Agents, Harness, Context, RAG, Layers)

**Q36. Define an AI agent precisely; contrast with plain LLM using the SWE-agent example**
- AI agent = autonomous entity: perceives (sensors/data), decides (reasoning), acts (tools) toward goals
- Contrast: static-rule software, prompt-responding LLMs vs agent in Perceive → Reason → Act → Evaluate loop
- Autonomy inside defined design boundaries
- SWE-agent (Yang et al., 2024): GPT-4 coding agent; environment = computer (terminal, file system)
- Actions: navigate repo, search files, view files, edit lines
- Plain LLM = prompt → text; SWE-agent senses repo, reasons, acts, evaluates loop until goal
- All bounded by its harness

**Q37. Match five real systems to the five types of AI agents; justify each classification**
1. Simple Reflex: IF/THEN rules, ignores history, reacts to current perception → smart thermostat (temp > 75°F)
2. Model-Based Reflex: internal state + world model → automated braking system adapting to wet roads
3. Goal-Based: pathfinding/planning toward defined target state → GPS navigation (route to destination)
4. Utility-Based: multi-objective trade-off scoring via utility function → ride-sharing dispatcher (wait time vs driver distance)
5. Learning: self-improving feedback loop; learning element adapts from environmental feedback → recommendation engines (Netflix/Spotify)
- Classification logic: history/state → model-based; explicit target → goal-based; trade-off optimization → utility-based; improves from feedback → learning

**Q38. Model is smart — why does it keep failing in production? Answer with Agent = Model + Harness and harness engineering**
- Agent = Model + Harness; model = raw intelligence; harness makes it useful, actionable
- Model: general intelligence (reads input, generates output); harness: tools, state execution, context, permissions, validation
- Harness engineering = building environment around models → reliable autonomous agents; harness = cybernetic governor
- Production failures blamed on "the model" usually = harness failures
- Missing context (wrong slice of reality); missing tools; missing validation; missing permissions control
- Response: stop tuning prompts alone — build the harness
- Build: convention files, tool integrations, linters, tests, eval loops, approval gates

**Q39. Platform team decides what to build at three levels to support coding agents org-wide: the three harness layers and who controls each**
1. Coding Harness — runtime inside the coding agent; controlled by agent/SDK maker
- Components: tool use, system prompt, sub-agents, orchestration, code search, context management
2. User Harness — feedforward/feedback controls assembled on top; controlled by deploying team
- Components: convention files, MCP servers, eval loops, custom skills, CLAUDE.md-style instructions
3. Team/Org/SDLC Harness — shared platform layer governing agents across teams; controlled by platform team
- Components: context lake, integrations, agent registry, permissions, orchestration, governance, human-in-the-loop controls, measurement
- Decision: buy/extend coding harness; deliberately engineer user harness; centralize org harness
- Centralize for consistent permissions, governance, measurement; else teams reinvent controls, governance drifts

**Q40. Harness structure: feedforward vs feedback; classify controls as computational vs inferential, with examples**
- Harness = cybernetic governor; two control directions
- Guides = feedforward: steer before agent acts; e.g. system prompts, design specs, CLAUDE.md, AGENTS.md
- Sensors = feedback: observe + self-correct after agent acts; e.g. custom linters, testing frameworks
- Computational = fast, deterministic, CPU; e.g. type checkers, linters, pre-commit structural tests
- Inferential = semantic, probabilistic, GPU/NPU; e.g. LLM as judge, autonomous code review
- Matrix: coding conventions feedforward = inferential (AGENTS.md, Skills)
- Project bootstrap instructions = both (skill with instructions + bootstrap script)
- Code mods feedforward = computational (tool with OpenRewrite recipes)
- Structural tests feedback = computational (pre-commit hook, ArchUnit module-boundary tests)
- Review instructions feedback = inferential (skills)
- Rule: prefer computational where determinism suffices; inferential for semantic judgments; verify the verifiers

**Q41. Map where the harness matters across the four SDLC stages (Plan, Build, Review, Deploy)**
1. Plan: scoping + context assembly; harness = context management; wrong pre-start context poisons later steps
2. Build: agent generates code/actions; harness = tools, orchestration, guardrails — permissions, allowed commands, structural rules
3. Review: human/agent checks work; harness = sensors — tests, linters catch problems pre-ship; computational + inferential layers
4. Deploy: change reaches production; harness = approval gates — auto-run vs human wait (HITL/HOTL boundary)
- Pattern: harness = chain of context, action, verification, release control; any stage gap = production risk

**Q42. Junior engineer thinks "context engineering = writing better prompts." Give proper definition, Karpathy analogy, why context quality dominates output**
- Definition: deliberately designing, structuring, optimizing context to LLM for accurate, relevant, reliable outputs
- Art/science: fill window with just-right information each trajectory step; broader than prompt engineering
- Karpathy: LLM = new OS; LLM = CPU, context window = RAM (working memory), limited capacity
- No long-term memory: LLMs respond solely from context window available at inference time
- Well-managed context → better reasoning, tool calls, answers; poor context → hallucinations, confusion, irrelevant outputs
- Context = model's only reality; engineering it = system design problem, not a phrasing trick

**Q43. List the core steps of the context engineering process; relate prompt engineering and RAG to it**
1. Context selection — choose which information enters the window
2. Context structuring — format/order so model uses it correctly
3. Prompt design and engineering — craft the instruction itself
4. Context compression — summarize/condense long histories to fit budgets
5. Context sequencing — order information across trajectory steps
6. Tool and memory integration — wire external tools + persistent memory
- Plus ongoing: retrieval (on-demand data pull), generation (dynamic), processing (transformation), management (lifecycle governance)
- Context engineering encompasses two related techniques: prompt engineering and RAG
- Prompt engineering = creating LLM prompt for better output; subset, narrower scope
- Ignores system prompts + other inference-time information; = human-to-AI communication
- RAG = adding information from documents/databases into LLM context window
- History: early LLM engineering, prompting was biggest component; discipline widened to whole context

**Q44. Your chatbot hallucinates policy details. Explain RAG: what it is, its four steps, why it fixes this hallucination**
- RAG = optimizing LLM output to reference authoritative knowledge base outside training data before responding
1. Ingestion — documents cut into small pieces, saved as vectors in database
2. Retrieval — search for pieces matching question meaning (semantic similarity, not keywords)
3. Augmentation — retrieved pieces added to question → new, detailed prompt
4. Generation — LLM reads custom prompt, writes correct fact-based reply
- Fix: answers from retrieved, current, authoritative docs in context, not compressed training memory — grounding
- Caveat: quality depends on ingestion chunking + retrieval precision; bad retrieval = confidently wrong
- Complements, not replaces, context structuring + guardrails (grounding checks, output validation)

**Q45. Trace the three phases of AI engineering maturity; then define loop engineering and graph engineering**
- Center of gravity in AI drifts away from the model; each shift named
1. Prompt Engineering (2022–2023) — how we talk to model: syntax, phrasing; output: snippets, autocomplete, boilerplate
2. Context Engineering (2024–2025) — what model knows: relevance, memory, curated data/rules; feature logic, context-aware updates
3. Harness Engineering (2026) — how model acts/self-corrects: autonomy, loops, safety rails; output: autonomous end-to-end execution+verification
- Loop Engineering = agent cycles action → test → adjust until goal met; no human step-by-step prompting
- Graph Engineering = designing the graph an agentic system executes in
- Nodes = the workers: LLM call, deterministic function, router, verifier, human approval step
- Edges = route work between nodes: fixed transitions or runtime decisions
- Shared state = every node reads/writes as work moves through system
- Summary: prompt = words you send; context = everything the model sees
- Harness = code around model: runs tools, tracks state, handles errors
- Loop = one agent's cycle; graph = coordination across loops — what runs when, who checks whom

**Q46. Define the Three-Layer Operating Model (Spec → Harness → Loop) and the Three Gates of Agent Autonomy; which gate fits which workload**
1. Spec Layer — precise human-authored intent + architectural constraints (what to build, what not to)
2. Harness Layer — mechanized validation: test suites, security gates objectively check agent output
3. Loop Layer — agent-driven continuous execution until convergence (act → test → adjust → repeat)
- Responsibility: humans own intent+constraints; deterministic machinery owns validation; agents own iterative execution
1. HITL — active manual review of every agent PR/action; ideal for high-risk domains
2. HOTL — agent operates continuously; humans monitor dashboards + aggregate telemetry; bounded, reversible work
3. Autonomous — fully independent execution within bounded constraints; routine, well-harnessed tasks
- Principle: less oversight → stronger harness; autonomy earned by spec+harness quality, not policy

---

## Contact Session 7 — Fundamentals of AI (Fine-tuning, MCP, AI Stack)

**Q47. Team wants model to consistently follow company coding style — prompt engineering or fine-tuning? Explain the fundamental difference first**
- Difference: prompt techniques adapt model without weight updates; fine-tuning updates weights (retraining on examples)
- For coding style: start prompt-based — style rules in system prompts + convention files (user harness)
- Style = knowledge/constraints supplyable at inference: cheap, instant to change, version-controlled
- Fine-tune only for at-scale behavioral defaults prompting can't enforce (format, vocabulary, task patterns)
- Fine-tuning needs quality training data; costs money, time, maintenance on base-model changes
- Heuristic: prompt/context engineering first (fast, reversible); fine-tune when inference-time context can't deliver + cost justifies

**Q48. Distinguish the Prompt, the Context, and the Harness: what each is, targets, where it lives, its goal**
1. Prompt = task/question; targets LLM; user input or app logic; goal: right answer right now
2. Context = reference material; targets LLM; system instructions or vector database; goal: prevent hallucinations
3. Harness = testing machinery; AI engineer (not model); CI/CD, local tests; goal: prove at scale
- Conflating = under-investment: polished prompts, persistent hallucinations (no context), nothing verified (no harness)
- Mature system needs all three: designed prompt, curated context, mechanized continuous verification

**Q49. Contrast traditional ML engineering vs AI engineering on workflow order; why is the product-first approach now viable**
- Traditional ML: data gathering + model training first; product last
- Model and product development disjointed: data scientists train models, engineers integrate later
- AI engineering: foundation models/APIs available → product first; data+model investment once product shows promise
- Risk flip: validate experience with existing models, then invest where product shows value
- Implications: evaluation/harness work > training work; integration layer (context, tools, guardrails) = differentiator
- AI stack emphasis shifts to application development layer; model development + infrastructure engaged selectively

**Q50. Explain MCP (Model Context Protocol): what it is, its architecture, its transports; include the USB-C analogy**
- MCP = open-source standard for connecting AI applications to external systems
- AI apps (Claude, ChatGPT) reach data sources (files, databases), tools (search, calculators), workflows (prompts)
- Analogy: USB-C port for AI — universal connector replacing bespoke point-to-point integrations
- Client-server architecture, three participants:
1. Host = AI application coordinating one or multiple MCP clients
2. Client = maintains connection to MCP server, obtains context for host
3. Server = program providing context to MCP clients
- Transport: JSON-RPC 2.0 messages between client and server
- stdio (standard input/output): local resources, fast synchronous message transmission
- SSE (Server-Sent Events): remote resources, efficient real-time streaming
- Governance: MCP servers = "excessive agency" risk surface — scope, allowlist, monitor

**Q51. Walk through MCP handling "find the latest sales report in our database, email it to my manager"; then place MCP in the AI stack layers + engineering AI-enabled systems**
1. Request + tool discovery: LLM can't access DB/email; via MCP client finds database_query + email_sender servers
2. Tool invocation: LLM generates structured database_query request (report name); client sends to server
3. Action + return: server translates request → secure SQL query, retrieves report, formats, sends back
4. Second action + response: LLM calls email_sender with manager's address + report content; server confirms completion
5. Final confirmation: latest sales report found + emailed to your manager
- AI stack: three layers — application development, model development, infrastructure
- MCP lives in application/integration layer, connecting app to external systems
- Engineering AI-enabled systems: ML components change software lifecycle significantly, driven by data centricity
- AI systems = intense probabilistic uncertainty; existing design techniques remain essential starting points
- True difference = quality attributes: explainability, data centricity, verifiability, change propagation
- Guiding principle: invest in systems, not just models — wrap/constrain/safeguard probabilistic components, don't chase hype

---

## Contact Session 8 — AI-Native SDLC & Spec-Driven Development

**Q52. Team adopted AI agents; SDLC feels broken — reviews pile up, governance meetings crawl while agents ship diffs in minutes. Diagnose via "when code is no longer the bottleneck"**
- Traditional SDLC: deliberately process-heavy for accountability/control — controls assumed humans write code
- Bottleneck moves to stages around build — plan, review/test, deploy — still human speed
- Controls stop matching reality, become intractable — line-by-line review can't match agent-written diffs
- Governance costs increase — exceptions route through weekly/monthly meetings/committees while build collapses to agent speed
- Fix: AI-native SDLC — automated handover + triggering of subsequent plays, replacing manual phase handoffs
- Machine-speed handoffs + mechanized validation (specs, tests, gates); humans focus on judgment decisions, not rubber-stamping

**Q53. Define Spec-Driven Development (SDD), explain why prompt-first workflows break down as scope grows, and list its four benefits**
- SDD = spec-first AI-native engineering: guardrails, requirements, constraints, acceptance criteria, edge cases up front
- AI generates code, tests, artifacts from that shared context; spec = connective tissue across lifecycle
- Prompt-first breaks down: working software misses intent; chat prompt too unstructured as scope/complexity grow

1. Less ambiguity and rework — requirements clarified earlier
2. Better alignment across product, engineering, test — shared source of truth
3. Faster implementation — AI generates against structured context
4. More predictable delivery — validation tied back to original intent

- Pattern: spec = contract; AI fills in implementation; validation compares output to contract, not vibes

**Q54. Describe GitHub Spec Kit's two key components and what problem the Specify CLI solves**
- GitHub Spec Kit = open-source Microsoft toolkit at github.com/github/spec-kit

1. Specify CLI: bootstraps projects for SDD; downloads official templates for chosen agent/platform, sets scaffolding
2. Templates + helper scripts: define spec shape, technical plan, task breakdown agents pick up, execute

- CLI solves: SDD ideas need consistent day-to-day application; removes manual setup friction, standardizes scaffolding
- Result: every project and agent starts from same spec/plan/tasks structure, not ad-hoc prompting

**Q55. Explain Kiro's workflow (Requirements → Design → Tasks), the three files every spec generates, and the wave-based execution model**
- Kiro = AWS agentic AI: desktop IDE, CLI, web, mobile, personal agent (Crew)
- Workflow: Requirements → Design → Tasks; every spec generates three key files

1. requirements.md (or bugfix.md): user stories, acceptance criteria, or bug analysis in structured notation
2. design.md: technical architecture, sequence diagrams, implementation considerations
3. tasks.md: detailed implementation plan with discrete, trackable tasks

- Execution: builds dependency graph of tasks; groups independent tasks into waves
- Wave 1: all tasks with no dependencies, run concurrently
- Wave 2: tasks whose dependencies Wave 1 satisfied; continue through Wave N
- Rule: waves execute sequentially; tasks within a wave concurrently
- Deterministic parallelism: max concurrency without violating dependencies; machine-actionable artifacts, agents implement from spec chain

**Q56. What are Kiro's steering files and spec types, and how does the AI-Native SDLC playbook structure delivery (stages, artifacts, audit trail)?**
- Steering: Kiro scans repo → persistent context files product.md, tech.md, structure.md
- AI permanently understands project conventions; no repetitive chat explanations; feedforward guides (harness terms)
- Spec types: Feature Specs (new features/capabilities); Bugfix Specs (systematic diagnosis, surgical fixes, regression prevention)
- AI-Native SDLC playbook (Anthropic): six non-linear stages — Plan, Design, Build, Test, Deploy, Maintain
- Each play: what changes, getting started, implementation steps, governance, measuring success
- Handoff: each stage ends writing to version control; next stage begins reading it
- Early stages: .md files predominate — product owner and agent both read, act on same file
- Build onward: artifact = code and its records
- Chain of commits = audit trail: who asked, what agent produced, who approved

**Q57. Define the three SDD approaches (spec-first, spec-anchored, spec-as-source); which fits a mature brownfield enterprise system?**
1. Spec-first: spec written first for the task; primary value = initial clarity; maintenance optional
2. Spec-anchored: spec maintained alongside code through lifecycle; changes update both; durable evolution/maintenance reference
3. Spec-as-source: spec = only artifact humans edit; code fully generated, never hand-modified; change spec → regenerate

- Brownfield: start spec-first — specs for touched features, immediate clarity without boiling the ocean
- Evolve to spec-anchored for actively maintained modules — spec and code stay synchronized
- Spec-as-source: reserve for greenfield or tightly bounded modules where generation is reliable
- Wholesale legacy conversion to spec-as-source = high-risk; brownfield flagged as hard case for SDD tooling

**Q58. Before adopting SDD tooling, what challenges and concrete risks — with mitigation table — do you present to your engineering director?**
1. Harder to evaluate usefulness on brownfield codebases — tooling shines on greenfield
2. False sense of control — tidy spec feels like governance, proves nothing about generated code
3. Reviewing markdown instead of code — verification burden shifts to artifacts that don't execute

- Risk frame: shifting architecture and design into Markdown artifacts — spec.md, plan.md, constitution.md
- Risks: architectural & technical; dependency & API hallucinations; shallow edge-case & non-functional coverage
- Plus spec-to-code drift; cascading error propagation
- Mitigations (root cause → strategy):
- Architectural bloat (LLM maximal complexity) → constitution.md simplicity rules: prefer single relational tables over microservices
- Cascading errors (unchecked /plan → /tasks) → plan.md = PR gate; mandatory senior human review before /tasks
- Spec-to-code drift (unlinked /implement changes) → /speckit validation; CI fails architecture commits without specs
- Legacy context loss (LLM limits) → .specify/ reference files during /plan: schema dumps, OpenAPI contracts

## Contact Session 9 — Spec-Driven Development (Requirements, Spectrum, ADRs)

**Q59. Outline the three requirements activities (elicitation, synthesis, management) — traditional and agile techniques for each**
1. Elicitation: discover stakeholder needs, system constraints, business goals; validate assumptions with tangible software

- Traditional: stakeholder interviews, workshops, observation, document analysis, surveys, process mapping, prototyping
- Agile: User Story Mapping (journeys → workflows, MVPs, release slices); Sprint Reviews & Demos; Spikes & Prototyping

2. Synthesis: raw elicitation data → structured, actionable artifacts

- Traditional: BRD & SRS — comprehensive, often hundreds of pages; define the what and how
- Agile: user stories — As a [role], I want [action], so that [benefit]
- Acceptance criteria, often BDD: Given [context], When [action], Then [outcome]
- Themes & epics: high-level work progressively decomposed into stories

3. Management: track, prioritize, control changes throughout the lifecycle

- Prioritization by customer value, dependencies, risk
- Agile: MoSCoW (Must/Should/Could/Won't-haves); Product Backlog — single ordered list, continuously re-prioritized by Product Owner
- Time/resources fixed; scope adjusted by moving items in or out

**Q60. Show how AI transforms each of the three requirements activities, and state what still requires humans**
- Elicitation → continuous, data-driven engine surfacing explicit + implicit needs
- AI ingests unstructured data (tickets, logs, transcripts, app reviews); simulates user personas
- Mechanisms: Implicit Need & Telemetry Analysis; Synthetic User Personas & Autonomous Interviewing; Instant Functional Prototyping
- Synthesis → intelligent authoring partner: automated drafting, ambiguity detection, standards compliance
- Automated Artifact Conversion; Real-Time Ambiguity & Quality Scoring — pre-trained on INCOSE guidelines, EARS syntax
- Management: Live Bidirectional AI Traceability — requirements/code/tests links maintained automatically; Proactive Drift & Scope Creep Monitoring
- Stays human: strategic trade-offs, legal accountability, stakeholder relationships
- Human BAs, Product Owners review and approve AI-generated artifacts before sign-off
- AI accelerates drafting and detection; humans own judgment and accountability

**Q61. Explain how SDD transforms the requirements lifecycle — the "spec declares intent; the code realizes it" idea and bounded-guardrails principle**
- Spec declares intent; the code realizes it
- Specs live in version control alongside/above the codebase — first-class, versioned artifacts
- Change flow: update spec file → AI refactors codebase, regenerates tests to new spec baseline
- Developers never edit raw source directly; behavior traceable to declared intent
- Elicitation feeds bounded guardrails: spec defines what the feature must not do
- Prevents unnecessary dependencies, over-building; requirements = constraints bounding agent behavior, not just descriptions
- Net effect: requirements, spec, implementation merge into one version-controlled loop; spec = connective tissue
- AI performs mechanical translation; humans review intent and constraints, not hand-edit code

**Q62. Map the GitHub Spec Kit commands to a project's timeline — which command at which moment, and why the order matters**
1. /speckit.constitution: project-wide principles — beginning of project (rules everything else must obey)
2. /speckit.specify: feature specification — before technical design (intent first)
3. /speckit.clarify: identify and resolve ambiguities — after initial specification, before design locks in
4. /speckit.plan: technical plan — after requirements sufficiently clear
5. /speckit.checklist: quality checklists — before implementation
6. /speckit.tasks: actionable implementation tasks — after planning
7. /speckit.analyze: artifact consistency — before implementation or after significant changes
8. /speckit.implement: execute implementation tasks — during development
9. /speckit.converge: identify remaining gaps against artifacts — during and after implementation

- Order matters: each stage consumes previous artifact (constitution → spec → clarified spec → plan → tasks → implementation)
- Skipping steps (e.g. clarify) pushes ambiguity downstream, where it becomes rework
- Gates (analyze, checklist, plan review) = control points aligning agent execution with declared intent
- Echoes cascading-errors mitigation: plan.md = human-reviewed gate before /tasks

**Q63. Your SDD project shows generated code drifting from its spec, plus ballooning architecture — diagnose with SDD risk categories and give mitigations**
- Diagnosis frame: shifting architecture/design into Markdown artifacts (spec.md, plan.md, constitution.md); spans execution, architecture, governance

1. Architectural & technical risks — architectural bloat: LLM tendency toward maximal complexity

- → mandate simplicity rules in constitution.md, e.g. prefer single relational tables over new microservices

2. Dependency & API hallucinations — invented packages/endpoints → validation, dependency policies, supply-chain review gates

3. Shallow edge-case & non-functional coverage — happy-path tests → explicit edge-case/non-functional requirements in specs, checklists

4. Spec-to-code drift — root cause: unlinked code changes during /implement

- → /speckit validation or CI: fail architecture-file changes without updated specs

5. Cascading error propagation — unchecked transition from /plan to /tasks

- → plan.md = explicit PR gate; mandatory senior human review before running /tasks
- Add: legacy context loss — LLM context limitations
- → explicit reference files (schema dumps, OpenAPI contracts) in .specify/ context during /plan

- Pattern: every risk = unguarded transition between artifacts; every mitigation = gate on that transition

**Q64. Define AD, ASR, and ADR; explain the five ways ADRs help; connect them to SDD lifecycle risk-control activities (adrkit)**
- AD = justified design choice addressing an architecturally significant functional or non-functional requirement
- ASR = requirement with measurable effect on architecture and quality of a software/hardware system
- ADR = captures one AD and its rationale — trade-offs, consequences
- Five ways ADRs help:

1. Preserving decision history — why a technology or design was selected
2. Improving team communication — developers, architects, stakeholders aligned
3. Supporting maintenance — future developers understand existing architectural choices
4. Avoiding repeated discussions — previous decisions and rationale accessible
5. Managing change — reference when an existing decision needs revisiting

- adrkit extension: drafts ADRs from plans, retrieves existing decisions, checks plans against them
- ADRs anchor four risk-control activities:

1. Requirements validation
2. Architecture risk analysis
3. Security and threat modelling
4. Task decomposition and dependency validation

- Agents draft ADRs, enumerate alternatives; named human decision owner signs via architecture review forum

## Contact Session 10 — Design and Architecture

**Q65. Why does the notes' "new intern" analogy describe AI agents in design work, and what is the "gap" agents live in?**
- New intern: zero institutional memory day one, but builds shared mental model over weeks/months
- Reads code, attends meetings, absorbs decisions; eventually holds conceptual design in head
- AI agent resets every hour/day, never accumulates understanding; each session starts from zero
- Permanently new intern who never becomes a senior
- Gap: mental model (conceptual design in engineers' heads) vs dependency structure buried in code
- Agents live in that gap: reconstruct design intent from raw code every session
- Missing: human context that never got written down
- Implication: externalize the mental model — specs, convention files, steering files, ADRs, architecture documentation
- Intern starts each session with institutional memory it cannot accumulate alone

**Q66. Primary problem of software design? How do deep vs shallow modules address it? Include 'Design It Twice'**

- Primary problem = managing complexity; treat design as decomposition problem
- Address complexity two ways: eliminate entirely (remove unnecessary special cases); hide via modular design
- Deep module = simple, narrow interface hiding major functionality/complexity; max leverage, minimal caller cognitive load
- Shallow module = interface large vs functionality hidden; little leverage, increases system-wide interface complexity
- 'Design It Twice' (Ousterhout, Philosophy of Software Design): consider ≥2 designs; first rarely best
- AI era: humans + agents pay cognitive/context cost per interface; deep shrinks, shallow multiplies it

**Q67. Explain 'Sinks, Not Pipes' — why is a sink inherently a deep module, a pipe almost always shallow?**

- Pipe: leaks across boundaries — DB triggers, background queues, downstream side effects; unbounded chain reaction
- Sink: receives input, performs work, terminates within boundary; caller responsibility ends at interface
- Sink = inherently deep; pipe = almost always shallow (behavior extends beyond interface downstream)
- Payoff = contained blast radius: sink failure stops at boundary; pipe failures propagate through cascade
- AI-augmented SDLC: agents modifying pipes can't know/bound downstream effects; sinks = safely modifiable black boxes

**Q68. Connect cognitive load to agent context limits: why do deep modules matter more when agents write code?**

- Deep modules' classic benefit = reducing human cognitive load; callers work from interface documentation only
- AI era: human cognitive load → agent's finite context window + attention budget
- Pipe: agent must load/trace entire downstream dependency chain (files/services) → exhausted context, attention dilution, hallucinations
- Sink/deep = true black box: hold contract + local logic, test against interface; contained blast radius
- Architecture now encodes agent feasibility: deep modules = agent-modifiable; pipes/tangles risky regardless of model quality

**Q69. 'The Architecture is the Prompt' — explain the claim, authored constraints, and the three-layer governance framework**

- Codebase outweighs prompt: architecture is the prompt
- No prompt technique/framework/model rescues tangled modules + cascading side effects; codebase structure = agent's strongest instruction
- Answer isn't new: well-defined boundaries, clear interfaces, minimal side effects, high cohesion, low coupling
- AI reaches potential when architectures tell the structural truth, not when models grow smarter
- Context engineering = system design problem, first-class discipline not prompting — right information for next step
- Architect authors constraints agents can't infer + developers can't reconstruct; lost unless encoded pre-sprint
- Constraint categories: versioning policy, behavioral constraints, dependency rationale, exception logic
- Authoring doesn't eliminate review; purpose shifts: catching violations → confirming declared behavior
1. Constraints Layer: formal boundaries via cursorrules, Architecture Description Languages (ADLs)
2. Conformance Layer: fitness functions + dependency rules (plan-build approval gates, automated linting) before propagation
3. Knowledge Layer: repository maps feed architectural context; agent reasoning traces → extracted ADRs

**Q70. Team must automate an unattended batch workflow + run an exploratory refactoring session: Orchestrator or Agent Harness for each; guiding rule?**

- Trade-off: prompt logic = flexibility at reliability's expense; code = deterministic reliability at rigidity's expense
- Agent Harness (LLM owns control flow): loop, model decides (read files, execute commands, terminate)
- Harness fits exploratory refactoring: open-ended exploration, human in the loop steers wandering
- Orchestrator (code owns control flow): code dictates execution path across structured, repeatable stages
- Orchestrator fits unattended batch (automated PR reviewers, batch pipelines): errors isolated, fail predictably
- Nobody steers there; predictable failure = the safety property you want
- Guiding rule: less human oversight → more control flow in deterministic code
- Autonomy without determinism = unattended systems go catastrophically wrong; flexibility without oversight wasted (human babysitting)

**Q71. Perform the cost-of-change mapping for the four architectural dimensions; explain the resulting shift in what architects do**

- Architecture = decisions difficult to change (get them right); AI changes which are hard
1. Business Logic & CRUD APIs: high (manual coding/testing) → low; LLMs generate boilerplate, tests, transformations instantly
2. System Invariants & State Consistency: high → high/critical; AI can't bypass distributed locking, ACID, race conditions
3. Data Topology & Storage Model: high → very high; multi-terabyte migrations high-risk regardless of code speed
4. Non-Deterministic Boundaries: previously non-existent → high (new); fallback policies, latency budgets, guardrails add complexity
- Shift: less interface signatures; more invariants (balance never below zero, PII never crosses regions)
- Also: manage non-deterministic surface area; spec = the new codebase
- Architecture not dead; its coordinates have moved
- Frame around blast radius, auditability, latency budgets, invariant protection — not 'how long to code'

---

## Contact Session 11 — Coding (Collaboration Patterns, Guardrails, Lattice)

**Q72. Developers report endless generate→regenerate cycle with AI; leadership tracks only 'time to first output' — explain loop, fix measurement**

- Frustration loop: Generate → Review → Not aligned → Regenerate → heavy edit/abandon
- Causes: model defaults to generic patterns without project context; syntactically correct yet architecturally misaligned
- Correction effort can consume the apparent speed gain (saved writing time spent reviewing/rewriting)
- Speed trap: goal = usable, aligned code — not merely fast output
- Time to first output → first-pass acceptance rate; lines of code → iteration cycles per task
- Tasks completed → post-merge rework; generation speed → review burden vs manual writing
- Fix root cause — supply project context (five patterns): first-pass alignment rises, loop breaks

**Q73. Teammate treats AI assistant as a search tool: present five collaboration patterns, failure mode each addresses, and the trade-off**

- Shift: tool → teammate; AI powerful/fast but project context must be supplied deliberately
- Five patterns form shared mental model: unified vocabulary, architectural vision, quality baseline
1. Knowledge Priming: curated context pre-request (stack versions/structure/naming/architecture/examples); context = reusable infrastructure; blocks generic internet-average defaults
2. Design-First: capabilities → components → interactions → contracts → implementation; resolve misunderstandings pre-code; compare options/trade-offs; prevents wrong-problem code
3. Context Anchoring: living feature doc (decisions/constraints/open-issues/state) across sessions; prevents expectation-violating rework
4. Encoding Team Standards: senior judgment → versioned guidance (clean-code/architecture/security/testing/error-handling/dependency-rules); same bar generation+review; prevents forgotten/contradicted decisions
5. Feedback Flywheel: review findings/prompts/failure patterns → learning into context/standards/workflows = institutional memory; prevents repeated mistakes
- Mapping: onboarding → priming; whiteboarding → design-first; review norms → standards; shared decisions → anchoring; retrospectives → flywheel
- Trade-off: upfront time + discipline for priming docs, design discussions; not warranted for trivial one-offs
- Pays off: non-trivial features, long sessions, team coordination; effort shifts vigilance/correction → intent + refinement

**Q74. Configure an AI agent to modify a payment application: define guardrails, specify the four types to install**

- Guardrail = rule/constraint/control preventing unsafe, incorrect, unauthorized, undesirable actions
- Payment agent: prevent deleting production data, introducing insecure code, merging untested changes
1. Action guardrails: block dangerous actions — deleting databases, modifying production infrastructure, arbitrary shell commands
2. Code quality guardrails: linting, type checking, test coverage requirements, dependency policies, architectural constraints
3. Security guardrails: detect hard-coded secrets, unsafe dependencies, SQL injection, insecure authorization, sensitive-data exposure
4. Workflow guardrails: human approval before merging, production deployment, irreversible operations
- Payment mapping: block shell/DB-destructive actions; enforce lint/types/coverage/architecture; scan diffs for secrets/injection/unsafe dependencies; human-gate merges/deploys
- Principle: guardrails enforced by software outside the model — not only instructions to behave responsibly

**Q75. Design the guardrail architecture for an LLM-powered customer support pipeline: layers, mechanisms, implementation approaches**

1. Input Guardrails (Pre-LLM): prompt injection detection, PII redaction/tokenization, topic/policy filtering — inspect before model sees
2. Context/Retrieval Guardrails (RAG): govern retrieved content entering prompt — source allowlisting, relevance/sensitivity checks → trustworthy grounding
3. Output Guardrails (Post-LLM): hallucination/grounding checks (answer follows from sources); format/schema validation before JSON/SQL/code executes
- Deterministic rules: fast, zero-cost keyword matching + regexes for explicit blocklists
- Model-based evaluation: secondary smaller LLM/specialized classifier scores semantic safety, tone, toxicity
- Middleware & hooks: interceptor hooks (LangChain, n8n) wrapping core agent execution pipeline
- Human-in-the-loop: auto-pause on high-risk triggers — large financial transactions, database writes
- LangChain: built-in guardrails (PII detection, human-in-the-loop) + flexible middleware for custom guardrails
- Design rule: deterministic first (cheap, certain), model-based second (semantic), human gates last (high-consequence only)

**Q76. Team's AI conventions live in one engineer's private prompts: explain Lattice — what it is, three design principles, building blocks**

- Lattice = installable, repository-based framework operationalizing/sustaining AI-assisted collaboration patterns across teams/projects
- Installable implementation of the five patterns: personal prompts → shared repository infrastructure
1. Skills over Prompts: prompts personal/ephemeral; skills shared, version-controlled in repo, evolved via pull requests
2. Composability over Monoliths: small single-purpose atoms combine into lifecycle molecules; no unwieldy monolithic prompt
3. Living Context over Static Config: .lattice/ = accumulating institutional memory (architecture/standards/learnings), refined each feature cycle
- Atoms: modular reusable skills encoding principles — knowledge-priming, design-first, context-anchoring, clean-code, domain-driven-design, secure-coding, test-quality
- Molecules: multi-step feature-pipeline workflows — design-blueprint (progressive design), code-forge (domain-bounded implementation), review (independent evaluations)
- Refiners: guided interviews tailoring defaults — Overlay mode (add rules atop) or Override mode (replace)
- Collaborative Judgment: AI recognizes genuine architectural ambiguity; presents structured options/trade-offs instead of silent guessing
- Net effect: institutional knowledge versioned, composable, self-accumulating — not locked in heads/chats

**Q77. Replace an outdated library across dozens of projects: present SEI's decomposed AI-augmented workflow — problem, division of labor, stakeholder roles**

- Problem: FY22 NDAA Section 835 Technical Debt Study — DoD libraries dozens of versions behind
- Outdated libraries = security vulnerabilities + operational risks; manual upgrades error-prone, labor-intensive, too slow
- Solution: decompose replacement into sub-tasks; generative AI + deterministic tools → 'write once, roll out everywhere'
- Breaking changes → static analysis: more complete/consistent than LLMs; RevAPI = Java API analysis/change-tracking tool
- Transformation strategies → LLMs: generate code transformation strategies + recipes for identified breaking changes
- Application: recipes packaged with upgrade guidelines → transformation engines apply to client codebases → build + test
- Library Providers & Developers: determine + formalize API breaking changes via static analysis
- Library Sustainers & Tooling: LLMs generate structured transformation strategies when automated recipes don't exist
- Application Developers: locate + apply transformation strategies; automated building/testing with updated library

**Q78. Map the RevAPI+LLM library-replacement workflow (SEI paper) onto harness engineering's computational/inferential architecture; explain the cybernetic loop keeping quality left**
- Mapping solves prompt creep + hallucination dilemma: probabilistic component never does deterministic component's job
1. Computational Sensor (deterministic, rule-based) = RevAPI: breaking-change detection (removals, signature, visibility), exhaustive, no hallucination
2. Inferential Synthesizer (probabilistic, semantic) = generative AI/LLM: formal diffs + release notes → contextual migration recipes
3. Computational Actuator & Verifier (deterministic gate) = transformation tools + test runners: apply recipe, compiler + tests verify
- Cybernetic loop (keeping quality left) = Spec → Harness → Loop:
1. Feedforward: RevAPI computes + formalizes exact version deltas
2. Execution: LLM generates migration pattern; automated tooling applies it
3. Feedback sensor: build + unit tests; failures injected into LLM context until clean build converges
- Write once, roll out everywhere: verified recipe = reusable deterministic asset across dozens of dependents
- Executable without re-running the LLM; hallucination risk paid once, eliminated by determinism

---

## Contact Session 12 — Testing in a Non-Deterministic World

**Q79. Test suite passes one run, fails the next, no code change — explain non-determinism, actual vs apparent distinction, why "run each test once" stopped working**
- Classic assumption: deterministic — identical inputs/preconditions → identical outputs/postconditions
- Modern reality: different results across runs → bugs rare, intermittent, hard to reproduce/isolate/diagnose
- Hence running a single test once per requirement = insufficient
- Actual non-determinism = no theoretical way to predetermine exact behavior (e.g., quantum RNG)
- Apparent = no practical way for testers/oracles to predict (overwhelming complexity, inadequate controllability/observability)
- AI-generated code + agentic development = apparent: determined in principle, too complex/variable to predict
- Pre-AI drivers: Agile/DevOps regression; multicore races; cyber-physical sensors; ML adaptive logic; systems-of-systems/cloud/VM concurrency
- Engineering response: repeat tests across runs/environments; statistical pass thresholds for flaky detection
- Treat "passed once" as weak evidence, not proof

**Q80. Map AI-generated code onto the four categorical sources of non-determinism — which three apply, and how?**
- Four sources: physical (environmental), emergent (subsystem integration), concurrent (multithreading/distribution), exceptional (fault/failure handling)
- AI code spans three; physical is the one NOT primarily AI-driven
1. Emergent (primary): agent selects libraries/glue/integrations; prompt or sampling variation → differing architectural assumptions, hidden couplings
2. Concurrent: async tool calls, parallel worktrees, multi-step reasoning loops → races, timing, output-ordering defects
3. Exceptional: happy-path passes, rare/stress fails; error paths, boundary validations, cleanup inconsistent (hallucinated edge cases)
- Implication: test integration/emergence, stress + fault-injection, concurrency — where AI code silently breaks

**Q81. You receive a large AI-generated PR — give the disciplined review sequence (the eight practices) for AI-generated code**
1. Functional checks first: run automated tests + static analysis before human attention
2. Verify context/intent: fits project purpose + architecture (syntactically correct but architecturally misaligned = classic failure)
3. Assess code quality: readability, structure, standards — not just "does it run"
4. Scrutinize dependencies: hallucinated/unsafe/outdated packages; verify every import against policy (supply-chain risk)
5. Spot AI-specific pitfalls: plausible-but-wrong logic, over-engineering, missing edge cases, insecure defaults, subtle races
6. Collaborative reviews: humans judge intent/trade-offs; AI reviewers catch patterns
7. Automate repeatable checks (lint, tests, scans, coverage gates) in CI; humans review the rest
8. Keep improving workflow: feed findings into prompts, standards, guardrails (feedback flywheel)
- Sequence rationale: mechanical first → intent/architecture → dependency/security → process learning

---

## Contact Session 13 — AI in Software Testing

**Q82. Enumerate the six ways AI is used in software testing; summarize how AI augmentation changed testing across five comparison areas**
- Six uses of AI in testing:
1. Automated test generation
2. Risk-based test prioritization
3. Self-healing test scripts
4. Defect prediction
5. Visual AI + anomaly detection
6. Log parsing + root-cause diagnostics
- Five comparison areas (traditional → AI-augmented):
1. Test maintenance: broken locators/obsolete scripts → self-healing frameworks repair during execution
2. Shift-left: testing started post-code at staging → scenario creation + requirement-ambiguity checks at PR/design phase
3. QA role: manual scripting + log scanning → Quality Engineering: exploratory, risk evaluation, prompting, agent orchestration
4. Regression: bloated full suites every release → smart optimization, impact-based selection (impacted tests only)
5. Barrier to entry: Selenium/Cypress/Playwright scripting → NLP plain-language test creation by non-technical members
- Net: QA shifts from script maintenance to quality-engineering orchestration

**Q83. Two-week release cadence: 20–30% of Selenium suite fails every release, two engineer-days per sprint lost to locator repairs — solve with self-healing test automation**
- Scripts hard-code element locators; UI updates break them continuously
- AI monitors application DOM, detects element changes
- Identifies updated locator via multiple fallback strategies (multiple attributes/relationships, not one brittle locator)
- Repairs affected test, confirms fix before next run
- Runs as background process between every deployment → healing continuous, no repair sprint
- Result: overhead collapses, suite green across UI changes; QA shifts to exploratory/risk-based work
- Guardrail: audit trail of automated locator changes — heal test, never mask real UI regression

**Q84. Explain predictive defect analysis: what it predicts, data inputs, ML models, and how churn + complexity feed it (formulas and thresholds)**
- Predicts "hotspots": files/functions/modules with statistical bug probability, before tests run or production
- Data inputs:
1. Code churn + commit metadata
2. Code complexity metrics
3. Defect history
- Models: JIT (Just-In-Time) prediction; supervised classifiers — Random Forests, XGBoost, AST-mapped GNNs — score every PR
- Absolute churn = LOC Added + LOC Deleted + LOC Modified (100 + 30 + 20 = 150 LOC)
- Relative churn % = (added + deleted + modified) / total base LOC × 100, normalizes sizes; 15–20% acceptable
- Cyclomatic (McCabe) = 1 + decision points (if, else if, while, for, case, catch, &&, ||)
- Thresholds: below 10 low risk; 11–20 moderate; above 20 high risk, needs refactoring
- Why: high churn = instability hotspots; high complexity exceeds human cognitive limits
- Ingests churn, complexity, author overlap, defect tags → automated actions: mandatory review, targeted test selection

**Q85. Compare full-suite regression, static rule-based selection, AI-driven predictive TIA; explain circular validation and the three ways to break it**
- Full-suite regression: 100% tests, feedback in hours, blind retries (no flaky handling)
- Full-suite: very high CI compute; cross-service tracking rare/complex
- Static rule-based: explicit file-path mappings; fast but misses indirect edge cases
- Static: manual path exclusions, hardcoded links, medium compute cost
- AI-driven predictive TIA: dynamic ML-selected subset; feedback in minutes, high accuracy
- AI: statistical failure patterns isolate flakiness from true regressions; low CI compute
- Reduces run times 70–90%; maps dynamic API dependencies + message contracts across services
- Circular validation: AI generates production code + its test suite from same model/prompt/assumptions
- Tests pass by sharing code's misunderstandings — self-referencing loop proving nothing
- Three ways to break it:
1. Ground test generation in specifications, not implementation (independent source of truth)
2. TDD: tests exist and fail before implementation is generated
3. Computational verification gates + mutation testing: mutants must be killed, exposing weak assumption-sharing tests

**Q86. Why can't traditional assertion testing validate an LLM feature, and what replaces it? Cover evals, metrics, LLM-as-a-judge, thresholds, continuous monitoring**
- Traditional: Input → Logic → deterministic output; exact string/numerical assertions
- AI: Input + Context + Model Parameters → probabilistic output; same input, different valid outputs → exact-match meaningless
- Replacement = Model Evaluations (Evals):
1. Distance/similarity metrics: Cosine Similarity, ROUGE, BLEU between expected and actual outputs
2. LLM-as-a-Judge: stronger deterministic evaluator LLM grades quality, safety, relevance, factuality vs structured rubrics
3. Assertion thresholds: statistical confidence band (e.g., 95%+ semantic alignment), not 100% literal agreement
- Models degrade as inputs change → shift from one-time pre-release gate to continuous production observability
- Data & Model Drift monitoring: watch production inputs/predictions vs training distribution
- Shadow Testing / A/B trajectory analysis: route real traffic to newer prompts/models in shadow mode
- Compare trajectory success rates without impacting end users

**Q87. Your team ships an autonomous booking agent — what to test beyond the final answer, the three core agent-testing strategies, Uber's Software Factory pillars as reference**
- Evaluate step-by-step reasoning chain (ReAct loop) + tool usage, not just final text:
1. Tool-Calling Validation: correct API tool chosen, valid JSON parameters, graceful API-failure handling
2. Goal & Plan Execution: multi-step objective (book flight, calendar invite), bounded trajectory, no infinite loops
3. Context & Memory Drift: long-horizon retrieval; context across multi-turn sessions, no hallucinated state changes
- Three core strategies:
1. LLM-as-a-judge for semantic grading
2. Three tiers: component → trajectory → end-to-end (tool behavior → reasoning path → user journey)
3. Simulated environments: mock APIs/tools for safe, repeatable tests; plus human-in-the-loop for real-world escapes
- Uber Software Factory: Ideation & Alignment (inner loop) → Autonomous Execution & Validation → Outer Loop & Maintenance
- Six pillars: Model Gateway; MCP Gateway & Tool Optimization; Agentified DevPods
- Pillars 4–6: Managed Skills Marketplace; AI Context Graph; AI Assistant
- Takeaway: agent testing = one node in industrialized AI delivery pipeline

---

## Contact Session 14 — Software Delivery Metrics

**Q88. Leadership steers delivery by the four classic DORA metrics — what each measures, its embedded assumption, plus the throughput/stability principle**
- DORA = shared language of software delivery performance for nearly a decade
- Spans throughput + stability — never trade one for the other; availability = third concern
1. Deployment Frequency: how often code ships; assumption more deploys = healthier, more capable team
2. Lead Time for Changes: commit → production; assumption shorter = better pipeline flow
3. Mean Time to Recovery: incident resolution speed; assumption faster recovery = more resilient systems
4. Change Failure Rate: % deploys causing failures; assumption lower = higher code quality
- Throughput (deployment frequency, lead time) + stability (MTTR, CFR) read together — faster-but-more-failures ≠ performance
- AI acceleration inflates throughput signals → balanced DORA pair reading more important, yet insufficient alone

**Q89. After AI adoption deployment frequency jumped but rework rose — why AI breaks DORA: which metrics hold up, which mislead, the churn evidence**
- DORA designed for a world where humans wrote all code
- Blind to how AI shapes the code; needs added context: code quality + rework rates
- Root cause: AI collapses cost of producing code, not of verifying it
1. MTTR holds up: measures team's response to failure — honest regardless of code author
2. Change Failure Rate partial value: tracks production failures only; misses hidden pre-deployment churn
3. Deployment Frequency + Lead Time mislead without additional context
- DF rise = AI, better processes, or micro-commits; lead time hides exploding PR review queues
- Not meaningless — substantially less informative; pair with new metrics
- Churn evidence: code churn roughly doubled
- Invisible to DORA/CFR: rewrites were quiet refactors causing no production failures
- Dashboard: CFR rose 20% last quarter, but can't tell whether AI-generated code caused it

**Q90. List what DORA doesn't measure (and needs to), the 2025 DORA Report's fifth metric, and the AI-era evolution of each classic metric**

1. AI Code Share = percentage of committed code that is AI-generated vs human-written
2. Code Durability = does code stick or churn; CFR misses code quietly rewritten/refactored/replaced within weeks
3. Complexity-Adjusted Output: DORA treats all deployments as equal (new authentication system = README update)
4. Innovation Rate: shipping new features vs maintaining (new product capability vs dependency patch)
- Fifth metric: 2025 DORA Report adds rework rate = unplanned fixes pushed to production
- Rework = blind spot in original four; critical when AI generates significant codebase portion
- Deployment Frequency inflated by AI boilerplate/scaffolding/duplicated tests → TrueThroughput = complexity-adjusted, prevents vanity inflation
- Lead Time hides PR review bottleneck → PR Cycle Time = verification tax in capacity planning
- CFR production-only, misses pre-deploy churn → Code Durability & PR Revert Rate track AI code discarded/rewritten/reverted
- MTTR holds up regardless of authorship → remains valid, increasingly paired with AI adoption metrics
- Supporting practices: cycle time (start to finish), PR pickup time, review turnaround time
- Quality indicators: defect rates, test coverage, churn, new-code-vs-maintenance ratio → spot AI accelerating technical debt

**Q91. Present the WAY framework, the Developer AI Impact Framework's five-level hierarchy, and the first two measurement pillars**

- WAY Framework (Work-first, Agnostic, Yours) = meta-framework measuring three layers
- Layers: AI Adoption; Delivery Impact (where DORA lives); Business Value (reclaimed hours)
- Work-first = measure what happened, not what people say happened
- Agnostic = measure across every tool, or the picture lies
- Yours = the data has to survive an audit
- Developer AI Impact Framework: keep MTTR; evolve CFR → Code Turnover; add AI Code Share
- AI Impact Hierarchy (five levels):
1. Adoption — are developers using AI tools? (most orgs measure, then stop)
2. Engagement — how deeply are they using AI? (rarely measured)
3. Productivity — is AI accelerating real output? (measured with inflated metrics)
4. Quality — is AI code maintainable? (almost never measured)
5. Business Value — is the investment paying off? (guessed, not measured)
- Pillar 1 AI Adoption: actual usage, frequency, distribution — AI Active User Rate (DAU/WAU/MAU)
- Tool Adoption by Type: inline completions (Copilot tab, Cursor autocomplete); chat (Copilot Chat, Claude)
- Agentic workflows (Claude Code, Cursor Composer) — deeper modes = deeper integration
- Adoption Distribution: power users (daily, multi-mode); casual (weekly, single-mode); non-users
- Pillar 2 AI Code Share = % committed code AI-generated/substantially assisted; line, commit, PR level
- Answers what adoption can't: e.g. 70% WAU but only 10% AI-assisted code = shallow usage
- Key metrics: AI-Assisted PRs %, AI-Assisted Lines %, AI-Assisted Commits % (tool telemetry + attribution)

**Q92. Explain Velocity (Pillar 3), Quality (Pillar 4), Cost & ROI (Pillar 5) of the Developer AI Impact Framework — including CAT and the Net ROI formula**

- Pillar 3 Velocity = Complexity-Adjusted Throughput: output weighted by work complexity, segmented AI-assisted vs human-only
- Raw velocity metrics (PRs merged, commits, lines of code) now unreliable proxies
- CAT = weights each unit of work by its complexity
- CAT per engineer per week = primary velocity metric — value of work delivered, not volume
- Key metrics: CAT per Engineer weekly (all merged PRs); Delivery Volume (AI vs Human)
- Delivery Volume reveals whether AI is applied to complex work or only easy tasks
- Cycle Time (commit→deploy) tracked separately for AI-assisted vs human-only PRs
- Pillar 4 Quality = durability of AI-generated code — does it stick? (pillar most organizations miss)
- Primary metric: Code Turnover Rate = % code substantially rewritten/deleted within 30 or 90 days
- Tracked AI vs human separately: 30-day rate = early-warning metric; 90-day = deeper quality issues
- 90-day = passed initial review but creates problems during subsequent development
- Innovation Rate = % PRs/commits shipping new features vs bug fixes vs infrastructure/configuration
- Pillar 5 Cost & ROI = financial return incl. hidden rework costs; leaders must justify spend
- Total AI Tool Cost per Engineer (monthly) = seat licenses + token/usage + training/admin/integration overhead
- Time Saved Value = hours saved/engineer/week × loaded engineering cost (salary + benefits + overhead)
- Net ROI = (Productive Value of Time Saved - Rework Cost from Code Turnover) / Total AI Tool Cost
- Qualitative layer: Developer Experience surveys → AI Value Realization Score (telemetry + survey composite)

**Q93. Summarize AWS's five metric categories with examples, and the three-phase rollout AWS recommends**

- AWS's five categories span the SDLC: immediate efficiency/productivity gains + long-term quality, team, business value
1. Deployment Velocity: time-to-market (idea→production), story-point sprint velocity, commit frequency, PR resolution, release velocity (quarter/year)
2. Code Quality: defect density (bug reduction), code coverage %, technical debt decrease, static-analysis scores
3. Operational Efficiency: infrastructure and pipeline efficiency measures
4. Team Productivity & Satisfaction: human signals alongside machine signals
5. Business Impact: link engineering changes to business outcomes
- Three-phase rollout:
1. Baseline & A/B Testing: AI-enabled teams vs control groups, multiple release cycles → gains attributable
2. Granular Cost Tracking: attribute inference/tool expenses via project workspaces + IAM principals → true cost-per-outcome
3. Guardrail Validation: automated CI/CD security/quality checks → gains don't spike tech debt/failure rates
- Pattern: measure honestly against baseline, attribute costs precisely, gate speed with quality

**Q94. Explain DX Core 4 and the DX AI measurement framework's three dimensions (utilization, impact, cost) — including direct vs indirect impact metrics**

- DX Core 4 = unified framework for developer productivity, encapsulating DORA, SPACE, DevEx
- Four dimensions: speed, effectiveness, quality, business impact
- DX AI measurement framework = structured tracking/interpreting/acting on AI signals
- 3 dimensions connected to developer conditions, engineering performance, business outcomes
1. Utilization = how much developers adopt and use AI tools
- Metrics: tool usage (DAUs/WAUs), % PRs AI-assisted, % committed code AI-generated, agent tasks
2. Impact = how AI affects engineering productivity — direct + indirect metrics
- Direct = immediate tool-effectiveness signals: AI time savings (hours/week), developer satisfaction, agent Human-Equivalent Hours (HEH)
- Indirect = longer-term benefits + hidden risks via regression/longitudinal analysis of Core 4 measures
- Indirect metrics: PR throughput, perceived delivery rate, DXI, maintainability, change confidence, change fail %
3. Cost = is AI spend and ROI optimal?
- Principle: AI metrics measure what's happening; Core 4 metrics confirm whether it's working
- Utilization = adoption occurred; Core 4 confirms conversion into real engineering performance, not illusory activity

**Q95. Leadership expects instant productivity from AI adoption — use the J-curve and ROI model to set expectations; list the four AI-augmented lifecycle-health dimensions**

- J-curve (DORA): temporary productivity dip + instability early, then recovery outpacing pre-adoption baseline
1. Learning curve: teams need time to develop tool/workflow fluency; ramp has real measurable cost
2. Verification tax: reviewing AI-generated output volume takes longer than teams initially provision
3. Pipeline adaptation: retune pipelines — smaller batches, stronger automated testing, tighter version control
- Management guidance: treat the dip as forecastable transition cost, not failure signal
- ROI (%) = (Value - Investment) / Investment
- Investment = direct hard costs (licenses, AI infrastructure/compute, training per employee) + J-curve dip cost
- Dip cost = staff size × fully loaded salary × productivity drop × dip duration
- Value = new revenues + cost savings
- Four dimensions for measuring AI-augmented lifecycle health:
1. Delivery Speed & Stability (DORA): deployment frequency, lead time, CFR, MTTR — safe delivery, no destabilizing
2. Developer Experience & Flow (SPACE): satisfaction, PR review wait, flow state, collaboration — reveals review overload
3. AI-Specific Quality & Durability: churn/turnover (30-90-day rewrites), defect escape rate, complexity-adjusted throughput — detects illusory velocity
- Illusory velocity = AI code passes initial tests but needs rapid rewriting (architectural fragility)
4. AI Adoption & Economic ROI: acceptance rate, catch rate (human edits post-suggestion), cost/task, token ROI
- Point: net cycle time + cost reduction, not effort shifted from writing to debugging

---

## Contact Session 15 — Deployment, Release, and Governance

**Q96. Distinguish deployment from release, present the modern release-management strategies, and clarify automation vs AI-assisted release management**

- Deployment = place software into a specific environment, functional + operational: infrastructure provisioning, configuration, runtime setup
- Release = make software available to end-users/customers/stakeholders: testing, QA, bug fixing, finalizing for general availability
- Decoupling deploy ≠ release enables safe, incremental exposure
1. GitOps & continuous change tracking: version control = single source of truth for code + declarative infrastructure
2. Automated semantic versioning (Semantic Release, Changesets) + provenance tracking (SLSA) + drift detection eliminate manual work
3. AI-assisted deployment verification (Continuous Verification) — ML during rollout
- Compares real-time production telemetry (logs/metrics/traces) vs historical baselines → automated rollbacks on anomalies/latency spikes
4. Predictive CI/CD optimization: intelligent test selection (diff-impacted), predictive build failure analysis → avoids PR-volume bottlenecks
- Automation: works when required action known in advance
- E.g. approval arrives→trigger next workflow; test fails→stop deployment; booking changes→notify teams
- AI helps when task requires interpretation: summarizing, pattern recognition, risk estimation, suggesting investigation areas
- Mature process: automation for repeatable execution; AI for insight around that execution

**Q97. Define AI governance, explain why traditional governance has a gap, list the seven core components, and describe governance specifically for AI coding assistants**

- AI governance = policies + oversight directing how AI systems are developed and used
- Connects risk management, compliance, security, operational oversight; controls how AI is built, approved, used, monitored
- Governance = operating system for responsible decisions, not policy binder; goes beyond compliance
- Risk level determines oversight depth (classify AI by impact); phased rollout (inventory→monitoring)
- Global regulation mandates accountability: EU AI Act, NIST AI RMF, ISO/IEC 42001
- Gap: traditional governance assumes human actors at every decision point — breaks with autonomous agents
- Audit trails end at human boundary; approvals assume human logic; security = human threat models
- Seven core components:
1. Data governance integration: lineage, ownership, controlled access → prevent bias, leakage, regulatory violations
2. Model governance: lifecycle visibility (purpose, training sources, performance thresholds, update cycles) → reduce drift/sprawl
3. Policies and ethical guidelines: acceptable use, prohibited activities, escalation paths, fairness guardrails
4. Operational governance: embedded in workflows — intake processes, approval checkpoints before deployment, structured review cycles
5. Security & privacy controls: continuous monitoring, access restrictions, vulnerability testing, privacy impact assessments (leakage, adversarial)
6. Ownership responsibilities: named roles — oversight, risk assessments, compliance alignment, incident response; unnamed = fragments
7. Transparency and explainability: documentation, audit trails → decisions traceable to data, models, human oversight
- Coding assistants: without governance, outputs bypass security, compliance, regulatory frameworks
- Governance provides visibility and control: track usage, define policies, enforce standards across teams/repos
- Monitoring and logging: link AI-generated code to developers, inputs, decisions → audit/traceability
- Guardrails: red-teaming, model whitelisting, input filtering (prompt injection, data leakage, unsafe behavior)
- Shift-left governance: security + policy checks earlier in the SDLC

**Q98. Present the four-tier AI risk classification and the three regulatory instruments (EU AI Act, NIST AI RMF, ISO/IEC standards) — then explain how they fit together**

- Risk-based classification = proportional controls
1. Prohibited AI applications: unacceptable legal/ethical/reputational exposure — never deploy (rights violations, harmful manipulation, regulatory conflicts)
2. High-risk (safety, financial, employment, essential services): formal risk assessments, enhanced documentation, human oversight, pre/post-deploy monitoring
3. Medium-risk (operational efficiency, limited individual impact): documented controls, periodic review, lower oversight intensity
4. Low-risk (routine automation, minimal impact): basic visibility, usage policies, monitoring — prevent shadow AI
- EU AI Act = one of first comprehensive legal AI frameworks; risk-based, obligations by classification
- Provisions: risk-based classification, documentation + transparency, human oversight + risk management, conformity assessments + enforcement
- NIST AI RMF (US, voluntary): four functions; lifecycle management design→deployment→monitoring
- Govern: organizational structures, accountability, policies
- Map: identify AI systems, context, impacts
- Measure: evaluate risks — bias, performance limits, security vulnerabilities
- Manage: controls, mitigation, continuous monitoring
- Seven characteristics of trustworthy AI:
- Valid & Reliable: accurate, consistent, as intended in real-world conditions (foundational)
- Safe: no danger to life, health, property, environment
- Secure & Resilient: withstands adversarial attacks (prompt injection, data poisoning), degrades gracefully
- Accountable & Transparent: clear human ownership + traceable documentation; cuts across all other traits
- Explainable & Interpretable: operators/users understand how outputs arose
- Privacy-Enhanced: safeguards personal data and human agency
- Fair — with Harmful Bias Managed: mitigates systemic, computational, human-cognitive biases
- ISO/IEC 23053: framework for AI systems using ML — concepts/terminology for consistent development
- ISO/IEC 23894: AI risk management across the lifecycle
- ISO/IEC 42001: management system standard — AI Management System (AIMS) requirements; auditable/certifiable
- Fit: complementary layers, not competing choices
- NIST AI RMF = risk thinking (GOVERN/MAP/MEASURE/MANAGE; flexible practices and profiles)
- ISO/IEC 42001 = management system (policies, objectives, processes, continual improvement — auditable AIMS)
- EU AI Act = legal obligations (scope, classification, actor duties, conformity — enforceable in EU scope)
- Practical: NIST = risk decisions; ISO/IEC 42001 = operating model; EU AI Act = binding obligations

**Q99. Org embedding LLMs/agents into engineering workflows: list new failure modes, standards alignment, use-case control matrix, reversibility decision rule**

- New failure modes traditional AppSec pipelines do not catch:
- 1. Insecure code & hidden defaults
- 2. Hallucinated dependencies
- 3. Data & secret leakage
- 4. Excessive agency & untrusted tools (MCP)
- 5. Governance drift & rubber-stamp fatigue
- Governance: embed guardrails into shared infrastructure, not written policies or individual laptops
- Standards alignment:
- 1. NIST SSDF (SP 800-218/218A): anchors secure development practices for AI-assisted workflows
- → spans planning, coding, verification, supply-chain integrity
- 2. NIST AI RMF 1.0 + GenAI Profile (AI 600-1): Govern/Map/Measure/Manage
- → inventory internal AI tools, assess risks, track output quality
- 3. OWASP Top 10 for LLM & Agentic Applications: threat categories CI/CD guardrails mitigate
- → Supply Chain LLM03/ASI04; Improper Output Handling; Excessive Agency LLM06
- 4. EU AI Act (Article 4): sufficient AI literacy when deploying AI tools internally
- → among engineering and operational staff
- Use-case control matrix: control both the AI tool and the product it creates
- 1. Coding assistant — risks: IP leakage, insecure code, hallucinated APIs, dependency risk
- → approved tool/model, repository boundaries, secure coding policy, human review
- → SAST/SCA, provenance; hooks: NIST MAP/MEASURE, ISO 42001, EU Act (depends on intended use)
- 2. AI-generated tests — risks: false confidence, weak coverage, sensitive test data, biased oracles
- → coverage thresholds, mutation testing, privacy-safe data, independent test approval, reproducibility
- → hooks: NIST MEASURE, ISO 23894, ISO 5338
- 3. Autonomous agent — risks: excess privilege, uncontrolled actions, prompt injection, cascading changes
- → scoped credentials, sandbox, allowlists, transaction limits, dual approval, immutable logs, kill switch
- → hooks: NIST GOVERN/MANAGE, ISO 42001, EU classification by deployed purpose
- Architecture Decision Matrix reversibility rule:
- Reversible actions (local code diffs, dev docs) → delegate with standard human PR review
- Irreversible actions: production deployments, data schema migrations, external library adoption
- → agent never holds write capability; human explicitly inside approval gate

**Q100. Walk through agentic decision classes and gates, HITL vs HOTL split, rubber-stamp fatigue countermeasures, code provenance, and DevOps-to-Dev feedback loop**

- Decision classes and gates — pattern: agent role → human role → gate
- 1. Code change, low-risk module (internal tooling, dev docs, non-production scripts)
- → agent authors diff, runs tests, opens PR; human reviews and merges
- → gate = PR review by one human reviewer
- → evidence = diff, test output, agent stack trace; reversible by reverting commit
- 2. Code change, regulated path (auth, payments, data access, PII handlers)
- → agent drafts diff, cites the constraint; human reviews with security-aware reviewer, signs off
- → gate = two human approvers, one holding the relevant security/compliance label
- 3. Architecture decision affecting 2+ teams (API contract, shared module boundary, cross-cutting convention)
- → agent drafts ADR, enumerates alternatives; human decides and signs
- → gate = architecture review forum; named decision owner signs
- → reversible only by another ADR; cost = migration
- 4. Production deploy
- → agent builds artefact, produces deployment manifest, runs pre-deploy checks
- → human approves rollout, monitors canary
- → gate = CI gate (deterministic) + human deployment approval
- → reversible by rollback within deployment window; not after data migrations land
- 5. External dependency adoption (new library/agentic bundle)
- → agent identifies candidate, produces lockfile diff and supply-chain summary
- → human reviews supply chain; gate = security review, named library owner signs
- → reversible only by removing the dependency, refactoring consumers
- 6. Cost-bearing agentic workflow (frontier-model loops, high-volume automation)
- → agent declares model tier, expected per-run cost, stop condition; emits cost telemetry
- → human approves install and run against expected ROI, assigns the budget pocket
- → gate = cost-vs-value approval at install and at run
- 7. Production incident response (active outage, data exposure, security event)
- → agent surfaces diagnostic context, drafts remediation candidates — never executes
- → on-call engineer decides and executes
- → gate = human-only execution; agent advisory mode, no write capability
- HITL = blocking approval: high-consequence, irreversible actions
- → production database migrations, security perimeter changes, external financial transactions
- HOTL = monitor & intervene: bounded, reversible tasks
- → unit test generation, dependency bumps in dev branches; supervise via dashboards, circuit breakers
- Rubber-stamp fatigue: AI generates PRs faster than humans meaningfully inspect → approval symbolic
- Countermeasures: mandatory escalation triggers
- → low confidence scores, unfamiliar legacy dependencies, architectural boundary violations
- → cryptographic audit trails linking agent actions to human approvers
- Code provenance = traceability of code origins in a project
- Matters for: IP & licensing, supply-chain security, governance & auditing, quality & maintainability
- Challenges: opacity of training data, risk of code overlap, license conflicts
- Version control & sign-offs: signed commits, review/test tags
- → Developer Certificate of Origin "Signed-off-by" lines
- SLSA = Supply-chain Levels for Software Artifacts: tamper-prevention integrity framework
- → becoming a compliance standard, especially US-government work
- IDE/agent metadata: log whether typed, pasted, refactored, or AI-generated
- DevOps-to-Dev loop: route incidents, performance bottlenecks, error budgets (SLOs), security telemetry
- → into developer workflows and backlog prioritization; automate RCA, self-healing
- Standardized AI instrumentation: OpenTelemetry gen_ai.* attributes unify logs, metrics, traces
- → across LLM calls, tool executions, token consumption, latency
- Telemetry-to-context pipelines: MCP & RAG expose live telemetry, schemas, incident postmortems
- → generated code accounts for real-world constraints
- Semantic observability + tail-based sampling: operational metrics with behavioral evaluations
- → metrics: latency, cost per task, retry loops; behavioral: groundedness, escalation rate
- → preserve high-risk/failed traces to fine-tune prompts, guardrails, test suites
- Net: governance, provenance, feedback close Session 3 Shift 4 accountability loop

---

## Appendix — Rapid Recall Sheet (numbers, names, formulas)

| Item | Value to recall |
|---|---|
| AI adoption 2025 (Anthropic Economic Index) | 36% use AI ≥¼ of tasks; 4% extensively; 57% of usage augments vs replaces |
| Developer time split | 40% core feature work / 60% "everything else" |
| SDLC model dates | Waterfall 1970; Iterative 1975; Incremental 1978; V-model 1980; Transformer 2017 |
| AI evolution eras | Symbolic → Traditional ML (1990s–2010s) → Deep Learning & Foundation LLMs (2017–2023) → Test-Time Compute & Reasoning (2024–present) |
| Token rule of thumb | 1 token ≈ 4 chars ≈ 0.75 words; 100 tokens ≈ 75 words |
| Context window | input tokens + output tokens; includes system prompt + history + current prompt + response |
| 4 context failures | Silent degradation; Attention dilution ("lost in the middle"); Inconsistent behavior; Cascading failures |
| Agent loop | Perceive → Reason → Act → Evaluate |
| Harness equation | Agent = Model + Harness (tools, state execution, context, permissions, validation) |
| Karpathy analogy | LLM = CPU; context window = RAM |
| RAG steps | Ingestion → Retrieval → Augmentation → Generation |
| Maturity phases | Prompt (2022–23) → Context (2024–25) → Harness (2026); plus Loop & Graph engineering |
| Operating model & gates | Spec → Harness → Loop; HITL / HOTL / Autonomous |
| MCP | USB-C for AI apps; Host/Client/Server; JSON-RPC 2.0; stdio (local) vs SSE (remote) |
| AI stack layers | Application development / Model development / Infrastructure |
| Spec Kit commands | constitution → specify → clarify → plan → checklist → tasks → analyze → implement → converge |
| Kiro files & waves | requirements.md, design.md, tasks.md; waves run sequentially, tasks within a wave concurrently; steering files product.md/tech.md/structure.md |
| Playbook stages | Plan, Design, Build, Test, Deploy, Maintain; commits = audit trail |
| SDD risks → fixes | Bloat→constitution simplicity rules; Cascading errors→plan.md PR gate; Drift→CI spec checks; Legacy context→reference files in .specify/ |
| Deep vs shallow / sink vs pipe | Deep = narrow interface, hidden complexity; sink terminates in boundary (deep); pipe leaks execution (shallow) |
| Cost-of-change | Business logic: high→low; Invariants: high→high/critical; Data topology: high→very high; Non-deterministic boundaries: none→high |
| 5 collaboration patterns | Knowledge priming, Design-first collaboration, Context anchoring, Encoding team standards, Feedback flywheel |
| Guardrails | Types: action, code quality, security, workflow; Layers: input (pre-LLM), context/RAG, output (post-LLM) |
| Lattice | Skills over prompts; Composability over monoliths; Living context over static config; atoms/molecules/refiners/collaborative judgment |
| Library replacement | Static analysis (RevAPI) finds breaking changes; LLM synthesizes recipes; tools apply + tests verify; write once, roll out everywhere |
| Non-determinism | Actual (quantum RNG) vs Apparent (AI code); sources: physical, emergent (primary), concurrent, exceptional |
| Self-healing stats | 20–30% of suite fails per release; two engineer-days per sprint on locator repairs |
| Churn formulas | Absolute = added+deleted+modified (100+30+20=150); Rate = absolute/base ×100; 15–20% acceptable |
| Cyclomatic complexity | 1 + decision points; <10 low; 11–20 moderate; >20 high/refactor |
| TIA gains | AI-driven predictive TIA cuts CI compute 70–90%; feedback in minutes |
| Evals | Cosine similarity, ROUGE, BLEU; LLM-as-a-judge; 95%+ semantic-alignment thresholds |
| Agent testing | Tool-calling validation; goal & plan execution; context/memory drift; tiers: component → trajectory → E2E |
| DORA | Deployment frequency, Lead time, MTTR, CFR; 2025 adds rework rate; MTTR holds up; DF & lead time mislead; churn ≈ doubled |
| AI Impact hierarchy | Adoption → Engagement → Productivity → Quality → Business value |
| AI Code Share paradox | 70% WAU possible with only 10% AI-assisted code |
| Net ROI formula | (Productive value of time saved − Rework cost from code turnover) / Total AI tool cost |
| DX Core 4 | Encapsulates DORA + SPACE + DevEx; dimensions: speed, effectiveness, quality, business impact |
| DX AI dimensions | Utilization / Impact (direct: time saved, HEH; indirect: PR throughput, DXI, maintainability) / Cost |
| J-curve forces | Learning curve; Verification tax; Pipeline adaptation |
| J-curve cost formula | staff × fully loaded salary × productivity drop × dip duration |
| AWS 5 categories | Deployment velocity, Code quality, Operational efficiency, Team productivity & satisfaction, Business impact |
| AWS rollout | Baseline & A/B testing → granular cost tracking (workspaces, IAM) → guardrail validation |
| Deployment vs release | Deployment = into environment; Release = available to users |
| Governance components | Data, Model, Policies/ethics, Operational, Security/privacy, Ownership, Transparency/explainability |
| Risk tiers | Prohibited / High / Medium / Low |
| NIST AI RMF | Govern, Map, Measure, Manage; 7 trustworthy traits (valid & reliable foundational; accountable & transparent cross-cutting) |
| ISO/IEC | 23053 ML framework; 23894 AI risk; 42001 AIMS |
| EU AI Act | Risk-based classification, documentation/transparency, human oversight, conformity assessments; Article 4 = AI literacy |
| OWASP LLM | LLM03/ASI04 supply chain; LLM06 excessive agency; NIST SSDF SP 800-218 |
| Decision rule | Reversible → delegate with PR review; Irreversible (prod deploys, schema migrations, new libraries) → human inside the gate, agent never holds write capability |
| Incident rule | Agent drafts candidates in advisory mode; on-call human decides and executes |
| Provenance | Signed commits, DCO, SLSA, IDE/agent metadata |
| Feedback loop | OpenTelemetry gen_ai.* attributes; telemetry-to-context via MCP & RAG; tail-based sampling |
