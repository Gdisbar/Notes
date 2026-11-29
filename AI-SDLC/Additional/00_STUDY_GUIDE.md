# STUDY GUIDE — what to study now that you carry every slide

*The reframe:* you can look **anything** up. Marks go to what cannot be looked up — **deciding where AI helps and where a human must stay, designing the controls, doing the calculations correctly, and structuring the answer.** Study *judgement and calculation*, not content.

---

## 1. The three tiers

### Tier 1 — Understand deeply (cannot be copied from a slide)
| # | Skill | What you must be able to do | Practise with |
|---|---|---|---|
| 1 | **Explain where the bottleneck moves** | for any SDLC phase: what AI speeds up, what stays human-paced, and the new risk | `01` A, E1; `02` S6.1 |
| 2 | **Set autonomy and gates** | classify an action as reversible/irreversible, choose HITL / HOTL / autonomous, assign approvers | `03` §2, §12.3; `02` S2.3, S5.5 |
| 3 | **Design a harness** | guides + sensors; computational before inferential; context vs prompt vs RAG | `01` D2-D3; `03` §3-5 |
| 4 | **Use spec-driven development safely** | pick a spec level, name the four risks and their mitigations | `03` §6; `02` S1.4-1.5 |
| 5 | **Design verification for AI code** | handle non-determinism, avoid circular validation, evaluate LLM features, test agents | `02` §3; `03` §9 |
| 6 | **Measure and justify AI** | critique DORA, choose AI-era metrics, compute churn, complexity, ROI, Net ROI | `02` §4, §10; `03` §10 |
| 7 | **Govern** | risk-classify a use case; combine NIST + ISO + EU; define provenance and accountability | `03` §12; `02` §5 |
| 8 | **Apply cost-of-change thinking** | say which design decisions deserve human focus and why (invariants, data topology, AI boundaries) | `01` G; `03` §7 |
| 9 | **Reason about AI economics** | token cost + verification cost vs human cost; per-seat vs outcome pricing; routing | `03` §11; `02` §10.6 |
| 10 | **Structure a case answer** | business goal → risk tier → operating model → phase plan → harness → governance → metrics → rollout | `04` §1 |

### Tier 2 — Know exactly where it is (look up, don't memorise)
Definitions (LLM, agent types, RAG, MCP) · the five shifts · the five collaboration patterns · Spec Kit commands and Kiro workflow · every framework list (DORA, AWS five categories, DX Core 4, WAY) · NIST functions and trustworthy-AI characteristics · ISO standards · decision-class table rows · all formulas (churn, complexity, ROI, Net ROI).

### Tier 3 — Skim only
AI/ML basics and history · adoption statistics · tokenization examples · course objectives and recaps · "thank you" slides.

---

## 2. Where your time should go

| Question type | Share of study time | What to do |
|---|---|---|
| **Concept** | **15%** | read `01` once; explain each Tier-1 skill in your own words |
| **Scenario** | **30%** | learn the 8-step algorithm in `02` §0; do the numeric drills |
| **Design decision** | **30%** | learn the comparison tables in `03` by *reasoning*; practise the five-line decision answer |
| **Case study** | **25%** | do two timed cases from `04` using the blueprint |

> If time is short, **do Tier-1 skills 1, 2, 3, 5 and 10 first** — they appear in almost every analysis question — then the numeric skill in 6.

---

## 3. Drills (on paper, timed)

| # | Drill | Time | Success check |
|---|---|---|---|
| D1 | **Churn**: 1,000-LOC module, 100 added, 30 deleted, 20 modified → absolute churn and rate | 5 min | 150 LOC; 15% |
| D2 | **Cyclomatic complexity**: function with 1 `for`, 2 `if`, 1 `&&` | 5 min | V = 5; say what ranges mean |
| D3 | **ROI**: 50 engineers, loaded salary, productivity dip and duration, tool costs, value | 10 min | J-curve cost inside the investment |
| D4 | **Net ROI**: time-saved value, rework cost, tool cost | 5 min | formula used correctly |
| D5 | **Token cost**: input and output tokens at two prices | 5 min | cost per query and per 1M queries |
| D6 | **Cost-of-change table**: fill the four dimensions without looking | 10 min | invariants and data topology marked high |
| D7 | **Decision classes**: write approvers and gates for five actions | 15 min | irreversible actions have a human gate |
| D8 | **SDD risk table**: name four risks, root causes, mitigations | 10 min | each mitigation is a concrete control |
| D9 | **Harness design** for a coding agent on a payments app (guides, sensors, guardrails, gates) | 20 min | computational sensors first; kill switch |
| D10 | Full case: AI-augmented SDLC for a bank/e-commerce team — blueprint headings | 40 min | all 12 headings, with a metric and a control each |

---

## 4. Self-test questions (inferred; answer on paper, then check against the notes)
1. Why does the SDLC bottleneck move when AI writes code? Where does it go?
2. Explain agent = model + harness; what are guides and sensors?
3. Compare context engineering, prompt engineering and RAG.
4. A reasoning model or a standard LLM for bug fixing — and why?
5. SDD: what are the risks and how do you mitigate each?
6. Why can AI-generated tests give false confidence, and how do you fix it?
7. DORA metrics look healthy but quality is falling — what do you measure instead?
8. Compute ROI including the J-curve cost for a 100-engineer rollout.
9. Which actions may an agent perform on its own, and which need a human gate?
10. How do the EU AI Act, NIST AI RMF and ISO/IEC 42001 fit together?
11. Design guardrails for a coding assistant in a regulated company.
12. Decide which architectural decisions still need senior human attention.

---

## 5. Tab list — flag these pages in your PDF
| Session | Pages |
|---|---|
| Session 1 — SDLC, roles, AI adoption, intro | 1-4 |
| Session 2 — SDLC models and AI impact across phases | 4-7 |
| Session 3 — Five shifts, value inversion, economics, risks | 8-12 |
| Session 4 — AI fundamentals (ML, LLM, reasoning models) | 12-16 |
| Session 5 — Tokens, context window, tokenomics | 16-19 |
| Session 6 — Agents, harness, context & prompt engineering, RAG, maturity | 20-27 |
| Session 7 — Prompt vs context vs harness, MCP, AI stack | 27-29 |
| Session 8 — AI-native SDLC, spec-driven development, tools | 29-34 |
| Session 9 — Requirements in the AI era, SDD risks, ADR | 34-38 |
| Session 10 — Design & architecture in the AI era, cost-of-change | 38-42 |
| Session 11 — Coding patterns, guardrails, Lattice, library replacement | 42-47 |
| Session 12 — Non-determinism, reviewing AI code | 48-49 |
| Session 13 — AI in testing, testing AI-enabled software, Uber | 49-53 |
| Session 14 — Delivery metrics: DORA, AI-impact frameworks, J-curve, ROI | 54-60 |
| Session 15 — Deployment, AI governance, decision gates, provenance | 61-68 |

**High-value single items:**

| Item | Pages |
|---|---|
| SDLC era comparison table | 6 |
| AI impact across phases | 6-7 |
| Five shifts | 8-9 |
| Old-vs-new criteria table | 10 |
| Agent types | 20 |
| Harness layers, guides & sensors | 21-22 |
| Maturity phases; three-layer model; gates of autonomy | 26-27 |
| Spec Kit / Kiro / playbook | 31-32 |
| SDD risks and mitigation table | 37 |
| Cost-of-change mapping activity | 41 |
| Five collaboration patterns | 43-44 |
| Guardrail layers | 45 |
| Non-determinism sources | 48-49 |
| Self-healing / defect prediction / test selection | 50-51 |
| **Churn and cyclomatic-complexity formulas** | 51 |
| Circular validation | 52 |
| Agent testing strategies | 53 |
| DORA table and AI impact | 54-55 |
| **Net ROI formula** (five pillars) | 57-58 |
| **J-curve and ROI formula** | 60 |
| EU AI Act, NIST AI RMF, ISO/IEC | 63-64 |
| **Decision matrix and decision-class gates** | 66 |
| HITL vs HOTL | 66 |
| Provenance | 67 |

*(Slide *n* is on page ⌈n ÷ 4⌉.)*

---

## 6. Exam-day workflow
1. **Tag** each question (Concept / Scenario / Decision / Case) — 2 min.
2. **Plan** with the skeleton: frame → mechanism → how → cost/risk → comparison → control + metric.
3. **Look up only definitions, tables and formulas** (use the tab list).
4. **Write** short structured points; include a benefit, a risk, a control, a measure and the accountable human.
5. **Numbers:** show formula, substitution and units; sanity-check.
