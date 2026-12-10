# SPM EC3 Notes · Part 3 of 4 — DESIGN DECISIONS (templates for unseen scenario questions)

> **Closed-book prep.** The pattern library for questions you have never seen: a universal answer skeleton (S-C-O-C-D-R), a framework-selection matrix, comparison and essay templates, the trade-off phrase bank and the number bank. Companion parts: **1 · Concepts** · **2 · Scenario QnA** · **4 · Case Studies**.

> You cannot memorise every scenario. You CAN memorise the **patterns** that generate answers. This section is the pattern library: a universal answer skeleton, a framework-selection matrix, a comparison template, and the phrase bank that makes answers sound like a product manager wrote them.

## 3.1 The universal 6-step scenario answer (use when you don't know the "right" framework)

**S-C-O-C-D-R** — Situation → Constraint → Options → Criteria → Decision → Reversal.

1. **Situation (1–2 lines):** restate the problem in your own words and **classify it** — "this is a prioritisation problem with no money data" / "an AI feature decision with high cost-of-error." Naming the problem type is worth marks; it shows you know which part of the course applies.
2. **Constraint (1 line):** name what binds the decision — fixed date, one team, no surveyable users, 200 visitors/week, probabilistic output, regulated data, few customers (B2B), immovable launch.
3. **Options (2–3):** always list more than one. A one-option answer is an assertion, not a decision. Even an obvious answer gains credibility against a rejected alternative.
4. **Criteria (2–3, from the course):** pick criteria the course has named — value vs effort, cost of delay, reversibility, blast radius, predictability, fairness (share of value), risk of being wrong, learning rate.
5. **Decision (the answer):** commit. Then **justify with a number or rule**: the 60% MoSCoW line, LTV:CAC ≥ 3, payback ≤ 18 months, 5 users ≈ 85%, 16p(1−p)/d², ±15 on 100 answers, canary 1%→5%→25%, ₹3L vs ₹16L break-even 18.75%, Rule of 40, NRR 100–110%+.
6. **Reversal test (1–2 lines — the marks-winner):** "I would change my answer if …" — if the deadline were week 5, if free-user costs were ₹100, if the guardrail breaks at 1%, if churn were already fixed. Also name the **metric + guardrail + kill criterion** for whatever you decide to do. *A confident answer with no "what would prove me wrong" is not a good answer.*

**Worked micro-example (unseen scenario: "Marketing wants a festive discount; finance refuses"):** Situation — a price-change decision on a predictable-revenue product. Constraint — one billing cycle before the festival; churn data exists. Options — blanket discount / usage-credit / new-customer-only discount. Criteria — predictability (rule 2), protect existing deals (rule 1), value visibility (rule 3). Decision — new-customer-only, time-boxed, capped (predictable), with existing customers getting an upgrade-not-a-refund; metrics: conversion of festival cohort + churn guardrail on existing cohort; kill: if existing-cohort churn rises 1 pt, pause. Reversal — if festival cohort retention at 30 days matches normal cohort, extend; if it collapses, the discount bought bad customers.

## 3.2 Framework-selection matrix (which tool when — combined from all modules)

| If the question says… | Reach for… | The one-line justification |
|---|---|---|
| "plan a release / what goes in R1" | **Story map** first | one card from every column = thin but complete |
| "which problems to solve" + can survey 60+ users | **Opportunity scoring** | Important + (Important − Happy), floor 0 |
| "in what order" + money figures exist | **CD3** | loss ÷ duration; finish-week totals; deadlines booked first |
| "in what order" + no money, need speed | **WSJF** | (value + urgency + risk) ÷ size, relative scoring |
| fixed deadline, scope arguments | **MoSCoW** | Musts ≤ 60% of effort; write the Won't-haves |
| stakeholders can't rank / deadlock | **Product Tree / Buy a Feature** | make them trade; watch who teams up |
| "is it worth building at all?" (one question) | **Design sprint** | ₹3L vs ₹16L; break-even 18.75% kill rate |
| "which price wins / demand at scale" | **A/B test / quantitative experiment** | 5 users give depth, never numbers |
| "why do users leave / get stuck" | **5-user qualitative test** | numbers say what; people say why |
| "which metric for this question" | **2×2 matrix** (say/do × words/numbers) | start with the question, then the method |
| "prove the change caused it" | **A/B test with pre-written plan** | randomisation = causation; no peeking |
| "should we ship weekly / how risky is change" | **batch size + deploy/release split** | rarity is not safety; canary exposure |
| "measure our delivery" | **DORA five, together** | no trade-off; quote both families or neither |
| "pick a route to market" | **the price picks the route** | ₹36L rep quota ÷ deal size |
| "what should the bill count?" | **value metric two tests** | grows with value + predictable |
| "free plan: yes/no?" | **freemium break-even** | cost of free ÷ (price + cost of free) |
| "should we spend on growth?" | **unit economics first** | LTV:CAC ≥ 3, payback ≤ 18 months |
| "is the growth/margin balance right?" | **Rule of 40** | growth % + margin % ≥ 40 |
| "change the price/model?" | **5 safe-change rules** | predictable, forward-only, explained |
| "should AI decide / suggest / inform?" | **autonomy–risk ladder** | cost of being wrong sets autonomy |
| "define success for an AI feature" | **evals + 4 metric layers** | golden dataset gate; volume is vanity |
| "client wants guaranteed AI accuracy" | **counter-propose a pilot** | fixed price + probabilistic system = margin trap |
| "chatbot said something wrong" | **grounding + ownership** | you own every word it says |

## 3.3 Comparison answer template (any "compare X and Y" question)

Answer in **five fixed rows** — this works for CD3 vs WSJF, CD vs continuous deployment, qualitative vs quantitative, per-seat vs usage, fine-tuning vs RAG, sales-led vs PLG, blue-green vs canary:

1. **What it optimises** (the single thing it is best at).
2. **Inputs required** (what must exist before you can run it).
3. **Output** (what you get, and in what form).
4. **Failure mode** (how it breaks / when it lies to you).
5. **Verdict sentence** ("Use X when …; use Y when …; they are complements, not rivals" — most course comparisons are complements).

**Filled example — CD3 vs WSJF:** optimises → the cheapest queue order / a fast relative order · inputs → real money figures + durations / a room and an hour · output → the order that minimises total loss / a ranked list · failure mode → precise-looking guessed numbers / scores don't compare across sessions · verdict → **rank roughly with WSJF, compute real money only for the top five.**

**Filled example — Continuous Delivery vs Continuous Deployment:** optimises → release-on-decision capability / release-on-merge automation · inputs → pipeline + a fast human gate / pipeline + tests + flags + canary + monitoring · output → a release candidate any time / production on every green build · failure mode → an expensive gate turns it into a release train / a weak test suite ships defects automatically · verdict → **"Ask for Continuous Delivery, design for Continuous Deployment."**

## 3.4 The trade-off phrase bank (justification sentences that earn marks)

- "Everything on the list is valuable; prioritisation is choosing what is valuable **for the time we actually have**, and showing the working."
- "Frequency is a **consequence** of batch size, not a target." (Goodhart-proof.)
- "Deployment is a technical act, release is a business act."
- "Rarity is not safety — a release done six times a year is a release nobody is good at."
- "Throughput and stability are one capability from two ends; quote both families or neither."
- "The gate is not the problem; an expensive gate is."
- "Branches defer integration; flags defer exposure."
- "A guardrail metric that is not the metric you hope will improve."
- "Numbers say WHAT; people say WHY; experiments say whether the fix worked."
- "A pattern found by exploring is a hypothesis, not a finding."
- "Retention before conversion before acquisition: mend the hole, widen the funnel, open the tap."
- "Five users find ~85% of problems — depth, never demand."
- "Cost is the floor, the competitor is the reference, value is the ceiling."
- "The thing we count shapes how the customer behaves."
- "Twice the leavers means half the worth — fix the leak before buying water."
- "A price change is a launch: predictable, forward-only, explained."
- "A fixed-price, fixed-accuracy promise on a probabilistic system is the margin trap."
- "Autonomy is earned with evidence, one notch to the left."
- "You own every word your chatbot says."
- "Shipping is not the same as learning."
- "A prototype is an argument you plan to lose cheaply."
- "Watch people → get many ideas → build a rough fake → show it to five people → then decide."
- "A published rule survives a change of boss; an unwritten one is this quarter's politics."
- "Work not in the queue is never deprioritised — it is just never reached."

## 3.5 Number bank (rules of thumb worth memorising)

| Number | Concept |
|---|---|
| Musts ≤ **60%** of release effort | MoSCoW safety margin |
| CoD score = **Important + (Important − Happy)**, floor 0, range 1–20 | Opportunity scoring |
| **CD3 = ₹/week ÷ weeks**; total lost = Σ(₹/wk × **finish week**) | Cost of Delay |
| **5 CoD curves**: slow fade, cliff edge, short window, first mover | deadline items booked first |
| **CI build < 10 minutes**; broken build fixed before anything else | CI practice |
| Canary ramp **1% → 5% → 25% → 100%** with written numeric abort rule | progressive delivery |
| Flags: release flags deleted **the sprint after launch**; Knight Capital **$460M/45 min** | flag hygiene |
| DORA 2024 Elite: **on-demand deploys, lead <1 day, fail ~5%, recover <1 hour** | bands (orders of magnitude) |
| Flow time ≈ **3–10×** lead time | the PM-owned gap |
| Rep must return **~3× salary (₹36L)**; ₹24k deals → 150/yr → self-serve | price picks the route |
| Charge **~⅒ to ⅓ of value**; customer keeps 3–5× | value-based pricing |
| Freemium break-even = **cost of free ÷ (price + cost of free)** ≈ 2% in CampusDesk | freemium |
| **LTV:CAC ≥ 3:1; payback ≤ 18 months**; LTV = ARPA × margin × (1 ÷ churn) | unit economics |
| **NRR** benchmarks: <100 leaking · 100–110 healthy · **>120 self-growing** | revenue |
| **Rule of 40** = growth % + margin % | SaaS balance |
| Raise with **12–18 months runway** left; raising takes **6–9 months**; bear case survives **12 months** | runway |
| NPS = %prom − %detr; **±15 on 100 answers** (±8 on 400); passives count 0 | NPS |
| Sample size ≈ **16·p(1−p)/d²**; halve d → **4× users**; peeking 5 looks ≈ **14%** false wins | A/B |
| **⅓ of test ideas win** (Kohavi/Microsoft) | why we test |
| **5 users ≈ 85%** of problems (L≈31%); 3 rounds of 5 beats 15 once | qualitative |
| Retention first: 10%→5% churn doubles LTV; same ₹1L ads → **2× → 4× → 6×** | optimisation order |
| Sprint ≈ **₹3L vs ₹16L build; break-even kill rate 18.75%**; ~1-in-3 ideas work | sprint economics |
| 5 users 1 day, 3 sprint questions, 10–15 storyboard boxes, **Crazy 8s** | design sprint |
| Tap targets **44pt/48dp**; contrast **4.5:1 / 3:1**; text fits at **320 px** | screen checklist |
| Golden-dataset gate **≥0.95** (illustrative); cost/resolved = cost/task ÷ resolution rate | AI evals |
| Autonomy ladder: suggest → review → act&monitor → human-decides | AI risk |
| EU AI Act: prohibitions Feb 2025; **high-risk duties 2 Dec 2027** (credit, hiring) | regulation |

## 3.6 Five essay templates for the most likely long questions

**T1 — "Put these five items in order and defend it" (prioritisation essay):**
① Book anything with a hard deadline into its slot (cliff-edge curve). ② CD3 = ₹/wk ÷ weeks for the rest. ③ Show the order and the finish-week totals: Σ(₹/wk × finish week). ④ Compare against the requested order and **quote the saving** (₹ same team, same weeks — order alone). ⑤ State conditions and re-run cadence: monthly, override log, "CD3 orders a queue, it does not obey a calendar."

**T2 — "Which measurement would you choose and why":**
① State the question precisely (from the scenario). ② Locate it in the 2×2 (say/do × words/numbers). ③ Name the method + why the other three boxes fail the question. ④ If behavioural-quant: hypothesis, main metric, guardrail, size = 16p(1−p)/d², length = full weeks, decide once. ⑤ Reversal: what the method cannot tell you (five users ≠ demand; NPS ≠ diagnosis; correlation ≠ causation).

**T3 — "Design the experiment/launch for X":**
① Hypothesis one sentence ("If we change X, Y goes up, because Z"). ② Main number chosen NOW. ③ Guardrail that is NOT the hoped-for metric. ④ Size (16p(1−p)/d²) and length (full weekly cycles), randomisation unit (account in B2B). ⑤ Ramp plan if it is a launch: dark → internal → 1% → 25% → 100%, dwell times, numeric abort rule, flag owner + removal date. ⑥ Kill criterion written before launch.

**T4 — "Advise this client" (consulting essay):**
① Classify the problem (which module). ② Two options minimum, with the criteria named. ③ Decide and justify with a rule-of-thumb or worked number. ④ Name what you would NOT do and why (the trap: e.g. fixed-price 90% AI guarantee; per-install billing; blanket ads on a leaking funnel). ⑤ Reversal + the first measurement you'd set up on Monday.

**T5 — "Compare and choose" (X vs Y essays):**
① Five comparison rows (§3.3). ② The scenario's binding constraint (which row decides here). ③ Verdict with the course's complement sentence. ④ The switch condition: what would flip the choice. ⑤ One number from the number bank to anchor it.
