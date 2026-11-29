# AI-Augmented SDLC — EC3 Open-Book Notes (v3: you carry every slide)
*How to use these notes in the exam hall*

---

## 1. What you have

| File | Purpose | Use it when… |
|---|---|---|
| `00_STUDY_GUIDE.md` | **What to study and what to just look up**, drills, time split, tab list | planning your preparation |
| `01_Concepts.md` | Lean understanding of each topic: the idea, how topics connect, trade-offs, vocabulary | "Explain / define / compare…" |
| `02_Scenario_Based.md` | Situation → diagnose → mitigate → recover, edge cases, **worked calculations** | "An AI agent/pipeline/metric behaves badly… what do you do?" |
| `03_Design_Decisions.md` | Choosing between options: criteria, trade-offs, boundaries | "Which approach, tool, control or metric would you choose and why?" |
| `04_Case_Studies.md` | End-to-end AI-augmented delivery or governance strategy | "Propose / design / evaluate the approach for…" |

## 2. REF key — finding a slide in your compressed PDF

You carry **`CS1_CS15_Watermarkpdf_AISDLC.pdf`** (68 pages, **four slides per page**, every slide present). A reference looks like **`[M:40]`** or **`[M:21-22]`**:

> **`[M:page]`** = page of that PDF. Each page shows four slides in a 2×2 grid, read left to right, top to bottom.

- **Slide *n* is on page ⌈n ÷ 4⌉** — for example slide 160 is on page 40, in the bottom-right position.
- Page 1 holds the course's own session index.
- Each reference points to where a topic **starts**; a long topic may continue on the next page.

*Do not use these notes with the earlier 129-page or 109-page condensed PDFs; their page numbers differ.*

## 3. Honest limits

- **No previous-year paper archive was available to me.** "Likely questions" are inferred from the slides' tables, formulas and activities (the cost-of-change mapping, the ROI and churn/complexity formulas, the decision-class gates, the SDD risk table) and your description of the exam.
- Because you carry every slide, these notes **do not re-list** what is on the slides (framework lists, tool commands, table rows). They give the *reasoning* and where to look the details up.
- This is a fast-moving subject: figures, tool names (Spec Kit, Kiro, Lattice) and framework versions are as printed in the slides.

## 4. Universal answer skeleton

1. **Frame it** — AI makes code cheap but verification, judgement and accountability expensive.
2. **Name the mechanism** — agent, harness, context, RAG, SDD, guardrail, evals, HITL/HOTL, decision gate…
3. **Explain how it works** — three to five steps or a loop (Spec → Harness → Loop; Perceive → Reason → Act → Evaluate).
4. **State the cost, limit or risk** — hallucination, drift, verification tax, token cost, rubber-stamp fatigue.
5. **Compare** with the traditional approach.
6. **Close with a control and a metric** — "we gate it with … and measure it with …".

> **Marks-winning habit:** every answer should contain **a benefit, a risk, a control, and a measure** — and say that **humans remain accountable**.

## 5. Power vocabulary

*AI-augmented vs AI-native SDLC · intent-to-spec · agentic workflow · perceive-reason-act-evaluate · harness (guides/feedforward, sensors/feedback; computational vs inferential) · context engineering · prompt engineering · RAG · context window / attention dilution · tokenization · tokenomics · MCP · spec-driven development (spec-first / anchored / as-source) · constitution / plan / tasks · ADR · deep vs shallow modules · sinks vs pipes · invariants · blast radius · cost-of-change · knowledge priming · design-first · context anchoring · feedback flywheel · guardrail (input / context / output; action) · non-determinism (emergent / concurrent / exceptional) · circular validation · mutation testing · self-healing tests · defect prediction (churn, complexity) · LLM-as-judge · evals · drift · DORA (+ rework rate) · code turnover · complexity-adjusted throughput · J-curve · verification tax · HITL / HOTL / autonomous · reversible vs irreversible · decision gate · provenance · EU AI Act · NIST AI RMF · ISO/IEC 42001.*

## 6. In the exam hall
- First 5 minutes: tag each question **Concept / Scenario / Decision / Case** and jump to the matching file.
- For a numeric question (churn, complexity, ROI, tokens), open `02_Scenario_Based.md` §10 — formulas with worked numbers — and the formula pages in the tab list.
- For a case, write the blueprint headings first (`04_Case_Studies.md` §1).
- Use the PDF for *definitions, tables and formulas*; write sentences from understanding.
