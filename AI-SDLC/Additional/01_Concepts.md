# PART 1 — CONCEPTS (lean version)
*What it is · Why it matters · How it works · Where it fits (and what it costs) · A minimal example*

**You carry every slide, so this file is not a copy of the slides.** It gives the *idea* behind each topic, how topics connect, the trade-offs and the vocabulary. Use the page references `[M:…]` to look up definitions, tables, step lists and formulas. Page numbers are for your compressed PDF (see `00_READ_FIRST.md`).

**Contents:** A SDLC & AI impact · B Shifts, economics, risks · C AI fundamentals · D Agents, harness, context, prompts, RAG, MCP · E AI-native SDLC & spec-driven development · F Requirements · G Design & architecture · H Coding & collaboration · I Testing · J Delivery metrics · K Deployment & governance · L Likely questions

> **The one idea behind the whole course:** AI collapses the cost of *producing* code but not of *verifying* it, deciding on it, or being accountable for it. So the bottleneck — and the engineering value — moves to **intent, verification, architecture and governance.**

---

# A. SDLC AND THE IMPACT OF AI

## A1. SDLC phases and roles [M:2]
Planning → requirements → design → implementation → testing → deployment → maintenance, each with roles and artefacts. This is the baseline against which every "AI changes X" statement is made.

## A2. Evolution of SDLC models [M:4-6]
Waterfall (sequential, document-heavy) → Agile (iterative) → DevOps (automated pipelines) → **AI-native/agentic** (autonomous agents; human as orchestrator/reviewer). The comparison table (era, paradigm, iteration cycle, bottleneck, AI transformation) is the lookup: [M:6]. **Reasoning to use:** each era removed the previous era's bottleneck; AI-native removes *typing* and exposes *verification and governance*.

## A3. Traditional vs AI-driven SDLC [M:3]
Traditional: progress is **paced by human review** between stages. AI-driven: progress happens **continuously across stages** with autonomous iteration; humans steer and govern.

## A4. AI impact by phase [M:6-7]
Requirements/architecture (intent-to-spec, architectural simulation) · development (copilots → autonomous agents editing many files) · testing (self-healing, edge-case generation) · review/governance (AI reviewers before humans) · operations (AIOps: log analysis, correlation with PRs, drafted fixes). **Common pattern:** AI drafts; humans verify and decide.

---

# B. SHIFTS, ECONOMICS, RISKS

## B1. Five shifts [M:8-9]
1) dev effort is no longer the bottleneck (think *what is worth building and verifying*) · 2) roles blur · 3) decisions are less "hard to change" (code is cheap to regenerate) · 4) **accountability gets foggier** · 5) **outcomes are probabilistic** (evals replace static assertions). Learn the *reasoning* behind each, not just the titles.

## B2. Value inversion and competencies [M:9-11]
Value moves from *writing* software to **designing, orchestrating, verifying and governing**. The old-vs-new criteria table (scarcity → abundance, authorship → orchestration, syntax → semantics, throughput → decision velocity and reliability) is at [M:10]. Four competencies: intent articulation, systematic verification, multi-agent orchestration, human judgement and accountability.

## B3. Economics [M:11]
- **End of zero-marginal-cost software:** AI features carry per-query compute cost → design for cost per query.
- **Build vs buy** becomes *token cost + human verification cost* vs *human execution cost*.
- **Pricing** moves from per-seat to per-outcome/usage.

## B4. Risks [M:12]
Plausible-but-insecure code, **hallucinated dependencies** (supply chain), missing edge cases in generated tests, architectural drift ("code slop"), reviewer fatigue, skill atrophy, IP/licence exposure.

---

# C. AI FUNDAMENTALS (skim; understand the consequences)

- **AI vs ML vs LLM:** ML learns from data (supervised, unsupervised, reinforcement); LLMs are transformer-based models trained by self-supervision on tokens; foundation models are the general-purpose base. [M:12-15]
- **Reasoning models** spend extra inference compute on hidden reasoning traces (≈ "System 2"); standard LLMs behave more like fast "System 1". **Consequence:** route simple tasks to cheap models and hard reasoning to stronger ones. [M:15-16]
- **Tokens:** subword units (~4 characters; 100 tokens ≈ 75 words). Identifier choice affects token cost; **models see token IDs, not characters**, which causes subtle failure modes. Remedies: let the model run code (interpreter) and use constrained decoding for valid structure. [M:16-18]
- **Context window:** input + output must fit; failures are **silent degradation, attention dilution ("lost in the middle"), inconsistency, cascading errors** → track token use. [M:19]
- **Tokenomics:** AI billing is a black box — hidden costs, no ROI calculation, inefficient routing. [M:19]

---

# D. AGENTS, HARNESS, CONTEXT, PROMPTS, RAG, MCP

## D1. Agents [M:20]
An agent perceives, reasons, acts through tools and evaluates in a **loop**, inside defined boundaries. Types (simple reflex → model-based → goal-based → utility-based → learning) differ in how much internal state and planning they use; coding agents are goal/learning-style.

## D2. Harness engineering — the central concept [M:21-22]
**Agent = Model + Harness.** The model supplies intelligence; the harness supplies tools, state, context, permissions and validation. Think of it as a **governor**: **guides (feedforward)** steer before the agent acts; **sensors (feedback)** observe after it acts so it can self-correct. Sensors are **computational** (deterministic, cheap: linters, type checks, structural tests) or **inferential** (LLM-as-judge, probabilistic). Three layers — coding harness, user harness, team/org harness — differ in *who controls them*.

## D3. Context, prompt, RAG [M:22-25]
- **Context engineering** = designing what the model sees at each step ("LLM = CPU, context window = RAM"); needed because LLMs have **no long-term memory**. It *includes* prompt engineering and RAG.
- **Prompt engineering** is narrower (instruction phrasing; zero-shot, few-shot, chain-of-thought).
- **RAG** = retrieve from an authoritative store → augment → generate; reduces hallucination without retraining.

## D4. Maturity [M:26-27]
Prompt (2022-23) → context (2024-25) → **harness (2026)** → loop → graph engineering. **Three-layer operating model:** Spec → Harness → Loop. **Gates of autonomy:** human-in-the-loop, human-on-the-loop, autonomous (bounded, harnessed).

## D5. Comparisons [M:27-28]
Prompting adapts a model **without changing weights**; fine-tuning **changes weights**. Prompt = the question; context = reference material; harness = the machinery that proves it works. AI engineering builds the *product first*; classical ML builds the model first.

## D6. MCP [M:28]
Open standard connecting AI apps to tools and data (host – client – server, JSON-RPC) — "USB-C for AI". **Risk:** untrusted servers and excessive agency, so treat tools as untrusted.

## D7. AI stack [M:29]
Application development / model development / infrastructure. For AI-enabled systems, add **explainability, data centricity, verifiability** to the usual quality attributes.

---

# E. AI-NATIVE SDLC & SPEC-DRIVEN DEVELOPMENT

## E1. Why the SDLC must change [M:30]
Build collapses to agent speed; **plan, review/test and deploy stay at human speed**; line-by-line review and weekly committees stop matching reality. AI-native replaces *the line* with *the loop* — automated hand-over between stages.

## E2. SDD — idea and levels [M:30-31, M:33]
Teams ship software that works but misses intent. **SDD** defines intent, constraints and acceptance criteria *first*, then AI generates code and tests. Levels: **spec-first** (spec may be discarded) → **spec-anchored** (kept in sync) → **spec-as-source** (humans edit only the spec). **Challenges:** brownfield code, false sense of control, reviewing markdown instead of code.

## E3. Tools [M:31-33]
Spec Kit (constitution → specify → clarify → plan → tasks), Kiro (requirements → design → tasks, steering files), the AI-Native SDLC playbook (plays per stage; artefacts in version control as the audit trail). Learn the *workflow idea*; the commands are on the slides.

---

# F. REQUIREMENTS IN THE AI ERA

- **Elicitation → synthesis → management**, each with a traditional and an AI-driven form (unstructured-data analysis, ambiguity scoring, live traceability and drift monitoring). Humans still own trade-offs and sign-off. [M:34-35]
- **SDD changes the lifecycle:** the spec declares intent and code realises it; elicitation produces *guardrails* — what the feature must **not** do. [M:36]
- **SDD risks and mitigations (examiner favourite):** architectural bloat → simplicity rules in the constitution; cascading errors → plan as a PR gate; spec-to-code drift → CI check; legacy context loss → reference files. [M:37-38]
- **ADR:** one decision, its rationale and trade-offs; agents draft, humans decide and sign. [M:37]

---

# G. DESIGN & ARCHITECTURE IN THE AI ERA

- **Agent vs intern:** a human builds a shared mental model; an agent **resets** and has no institutional memory. [M:38]
- **Deep vs shallow modules; sinks vs pipes:** deep modules (narrow interface, lots hidden) and sinks (contain execution) keep **blast radius and cognitive load** low — which for an agent means a manageable **context window**. [M:38-40]
- **The architecture is the prompt:** no model can rescue tangled modules; context engineering is a first-class architecture discipline. [M:40]
- **Governance through authored constraints:** architects write the constraints agents cannot infer; review shifts from catching violations to confirming intent. [M:40]
- **Orchestrator vs agent harness:** code owns the flow (reliable, rigid) vs the LLM owns the flow (flexible, less reliable). [M:41]
- **Three-layer governance:** constraints → conformance (fitness functions, gates) → knowledge (repository maps, ADRs). [M:41]
- **Cost-of-change mapping (activity — practise it):** business logic/CRUD became *cheap*; **system invariants stay high; data topology is very high; non-deterministic AI boundaries are a new high-cost area.** Decide with *blast radius, auditability, latency budget*, not "how long to code". [M:41-42]

---

# H. CODING & COLLABORATION

- **Friction:** the *frustration loop* (generate → review → misaligned → regenerate). Measure **first-pass acceptance, iteration cycles, rework, review burden** — not lines generated. [M:42-43]
- **Five collaboration patterns:** knowledge priming · design-first · context anchoring · encoded team standards · feedback flywheel — each fixes a named failure mode. [M:43-44]
- **Guardrails:** rules that stop unsafe, incorrect or unauthorised actions; **enforce outside the model**; layers: input → context/retrieval → output; implement with deterministic rules, model-based checks, middleware/hooks and human pauses. [M:44-45]
- **Lattice:** installable framework — atoms (skills), molecules (workflows), refiners; **skills over prompts** because skills are shared and reviewed. [M:45-46]
- **Library replacement (SEI) case:** decompose the task — static analysis finds breaking changes, an LLM drafts transformations, tooling applies them, build/tests give feedback. [M:46-47]

---

# I. TESTING

- **Non-determinism:** the old assumption "same input → same output" fails; AI-generated code produces **apparent** non-determinism (emergent, concurrent, exceptional sources), so one test run per requirement is not enough. [M:48-49]
- **Reviewing AI code:** tests and static analysis first, then intent, quality, dependencies and AI-specific pitfalls. [M:49]
- **AI in testing:** generation, risk-based prioritisation, self-healing, defect prediction, impact-based test selection. **Self-healing** removes locator-maintenance cost (a suite failing 20–30% per release ≈ two engineer-days per sprint) but can mask regressions. [M:50-51]
- **Defect prediction** uses **churn** and **cyclomatic complexity** (formulas on [M:51-52]) — high churn = instability; high complexity exceeds human limits.
- **Circular validation:** the same AI writes code and tests from the same assumptions → tests prove nothing. **Fix:** spec-grounded tests, TDD, mutation testing, independent oracles. [M:52]
- **Testing AI-enabled software:** evals (similarity metrics, LLM-as-judge, thresholds), continuous monitoring (drift, shadow tests), and for agents a **three-tier approach** (component → trajectory → end-to-end). [M:52-53] **Uber's software factory** [M:53] is the platform-scale example.

---

# J. DELIVERY METRICS

- **DORA** (deployment frequency, lead time, MTTR, change failure rate) was built for human code. With AI, throughput and stability **pull apart**: frequency and lead time can mislead; CFR is only partly informative; code churn can double without DORA noticing. [M:54-55]
- **Evolved/added metrics:** **rework rate** (fifth DORA metric), complexity-adjusted throughput, PR cycle time (the "verification tax"), code durability / revert rate. [M:55-56]
- **AI-impact hierarchy:** adoption → engagement → productivity → quality → business value; most organisations stop too early. The **Developer AI Impact Framework** (adoption, AI code share, complexity-adjusted throughput, **code turnover**, cost/ROI), WAY, the AWS five categories, DX Core 4 and the DX AI framework are the named frameworks — know when each fits. [M:56-60]
- **J-curve:** a temporary dip (learning, verification tax, pipeline adaptation) before gains. **ROI** = (value − investment) ÷ investment, with the J-curve cost inside the investment; **Net ROI** subtracts rework. [M:60]

---

# K. DEPLOYMENT & GOVERNANCE

- **Deployment vs release:** placing software in an environment vs making it available to users; AI-assisted verification can compare telemetry with baselines and roll back. [M:61]
- **AI governance:** policies and oversight for how AI is built, approved, used and monitored. The **governance gap**: traditional governance assumes human actors at every decision. Components: data, model, policy/ethics, operations, security/privacy. [M:62-63]
- **Risk classification:** prohibited / high / medium / low with proportional controls; avoid shadow AI. [M:63]
- **Frameworks as layers:** **EU AI Act** (law), **NIST AI RMF** (Govern-Map-Measure-Manage), **ISO/IEC 42001** (auditable management system; plus 23053, 23894). Use NIST to structure risk, ISO 42001 to institutionalise, the EU Act for compliance. [M:63-64]
- **Governance inside the SDLC:** coding-assistant governance, failure modes (insecure defaults, hallucinated dependencies, leakage, excessive agency, rubber-stamp fatigue), use-case controls. [M:65]
- **Decision matrix and gates:** **reversible** actions → delegate with normal review; **irreversible** actions → the agent never holds write capability and a human sits inside the gate. Decision classes and gates table: [M:66]. **HITL vs HOTL** and rubber-stamp prevention (escalation triggers, audit trails): [M:66].
- **Ownership and liability:** code provenance (signed commits, DCO, SLSA, agent metadata); IP risks (opaque training data, code overlap, licence conflicts). [M:67] **Feedback loop and lifecycle health:** [M:67].

---

# L. LIKELY CONCEPT QUESTIONS (inferred — no PYQ archive)
| Likely question | Where |
|---|---|
| Compare SDLC models; AI impact on each phase | A |
| Five shifts; new competencies; economics | B |
| Risks of AI in the SDLC | B4 |
| LLM, reasoning model, tokens, context window, tokenomics | C |
| Agent types; harness engineering; guides and sensors | D1-D2 |
| Context vs prompt vs harness engineering; RAG; MCP | D3-D6 |
| Spec-driven development; levels; tools; risks and mitigations; ADR | E, F |
| Deep modules; architecture is the prompt; cost-of-change mapping | G |
| Collaboration patterns; guardrails; Lattice | H |
| Non-determinism; circular validation; AI in testing; testing AI/agents | I |
| DORA in the AI era; frameworks; J-curve; ROI | J |
| AI governance; EU/NIST/ISO; decision gates; HITL vs HOTL; provenance | K |
