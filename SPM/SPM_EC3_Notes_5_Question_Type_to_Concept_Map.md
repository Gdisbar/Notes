# SPM EC3 Notes · Part 5 — QUESTION TYPE → CONCEPT MAP (what to recall when you read the question)

> **How to use in the exam (3 steps):** ① read the question and spot the **question type** (the trigger phrases below) → ② open the named **Part 1 block** and recall its rule/number → ③ answer with the Part 3 skeleton (S-C-O-C-D-R), justifying with the rule and closing with the reversal test. Block IDs (A1, B3, …) are unique across Part 1, so "A3" always means Part 1 §1A, concept 3.
>
> Rule of thumb: **most marks are lost by answering the type you practised, not the type the question actually is.** Classify first — a wrong tool applied confidently scores less than a right tool applied roughly.

---

## Q1 · Prioritisation & Roadmap questions → Part 1 §1A

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "What goes into the first release?" / "cut this scope list" | **A1 Story Mapping** | ONE card from every column — thin but complete ("walking skeleton"); releases cut by technology (R1 DB → R2 APIs) are the classic mistake; test: can one real person finish the journey with only this release? |
| "Which problems are worth solving?" (and 60+ users can be surveyed) | **A2 Opportunity Scoring** | `Score = Important + (Important − Happy)`, floor the bracket at 0; ask about the goal, never your feature; >15 build · 10–15 look · <10 leave; can't tell cost, urgency, or what leavers would say |
| "In what order do we build?" + money figures given | **A3 CD3** | `Cost of Delay per week ÷ Duration`; one at a time, highest first; count loss by **finish week**, not own duration; deadline/dependency → book it first, CD3 the rest |
| "Order these" + one item has a legal/festival deadline | **A4 CoD curve shapes** | pick the shape before the number: cliff-edge (regulator) puts today's score last → **book backwards from the deadline**; short-window = miss it and value is gone |
| "Rank the backlog" + no money figures | **A5 WSJF** | `(Value + Urgency + Risk removed) ÷ Size`, relative to the smallest item; same shape as CD3 without finance; practice: WSJF roughly, CD3 the top five |
| "The backlog is chaos / everyone's wishlist" | **A6 Backlog** | one queue, **no ties**, position IS priority; detail only what is near (sprint = full AC; quarter = problem statement); archive old items — recurrence is evidence |
| "The board quotes our dated roadmap" / "make a roadmap" | **A7 Roadmap** | commit to **problems, not dates** (Now/Next/Later); real dates only when an outsider imposes one; three documents: roadmap → backlog → sprint plan |
| "Write the requirement" / "'it should be fast'" | **A8 Requirements** | three kinds (functional / non-functional / constraints); "fast" is not a requirement until it is a number; give NFRs a Cost of Delay; attach as acceptance criteria |
| "Write a user story for X" | **A9 User stories** | INVEST; card ≠ requirement — the conversation is the step teams skip; acceptance criteria in Given/When/Then |
| "Fixed 10-week deadline, CEO marks 90% Must" | **A10 MoSCoW** | **Musts ≤ 60% of effort** (weeks of effort, not item count); Coulds = the safety margin you plan to drop; **Won't-haves written down** — the only word that ends an argument |
| "Get customers to shape the product's direction" | **A11 Product Tree** | trunk = core, leaves = where customers want growth, **roots = support/infra and must reach as wide as the branches**; the branch nobody defended = switch-off candidate; gives direction, no cost sense |
| "Stakeholders can't rank / room is deadlocked" | **A12 Buy a Feature** | price by build cost, give each person **too little to buy their favourite alone** (shortage is the mechanism); who clubs together is the finding; one group ≠ a market — run 3–4 |
| "A flood of stakeholder requests — what's your process?" | **A13 Monday recipe** | **Filter → Shape → Score → Agree**; filtering against roadmap problems throws out more than any score; the four traps are all people (loudest voice, backwards numbers, everything-is-Must, features ranked as problems) |
| "Compare prioritisation methods / which technique here" | **A14 Tool fit** | RICE = same shape as CD3; Kano = must-be vs delight; **use-when limits**: opportunity scoring needs 60+ users · CD3 needs money figures · MoSCoW needs a fixed deadline · Buy a Feature needs ≥4 people |

## Q2 · DevOps / CI-CD questions → Part 1 §1B

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "Dev and ops blame each other / releases take months" | **B1 The Wall** | dev paid to change, ops paid to keep still — both rational ("nobody is stupid, they are paid differently"); a **measurement problem before a culture problem**; symptom: "next release window is in six weeks" |
| "Why release more often?" / "releases are risky" | **B2 Batch size** | halve the change → risk, diagnosis, recovery, learning all improve **with no trade-off**; "release less often" is exactly backwards — **rarity is not safety**; ten stepping stones, not one leap |
| "Engineers deployed it but customers don't see it" | **B3 Deploy vs Release** | deploy = technical act (pipeline green, flag off); release = business act (who sees it — needs hypothesis, metric, kill switch); CI/CD exists to separate them |
| "How do we fix delivery culture?" | **B4 CALMS** | Culture · Automation · Lean · Measurement · Sharing; blameless postmortems; not a job title or a team |
| "Design the pipeline / branching / tests" | **B5 CI** | four rules (trunk; daily; build+test on every commit in minutes; **red build fixed first**); test pyramid unit→integration→E2E; flaky tests worse than none; branches defer integration — **flags defer exposure** |
| "When is a feature 'done'?" | **B6 Definition of Done** | merged (flagged if incomplete) + tests green + **deployed** + **instrumented** + **rollback tested** + flag owner & expiry — instrumentation and rollback are the two always-missing, both product responsibilities |
| "Continuous delivery or continuous deployment?" | **B7 CD vs CDeploy** | CD = every green build is a release candidate, a human gates it (fast, cheap); CDeploy = no button, the flag decides exposure; **ask for CD, design for CDeploy**; a fast pipeline + weekly change board = release train with a shorter interval (the trap) |
| "'Works in test, fails in prod'" | **B8 Build once, promote everywhere** | build the artefact **once**; environments differ only in configuration; every staging-vs-prod difference is a bug you agreed to learn about from a customer |
| "How should we release this risky change?" | **B9 Release strategies** | rolling (cheap default) · blue–green (instant rollback, all-or-nothing) · **canary (the PM default — measured, reversible)** · dark launch (migrations); the hard part is the database: expand → migrate → contract |
| "Toggles / kill switch everywhere" | **B10 Feature flags** | four kinds — release (delete after launch) · experiment · **operational (kill switch, lives forever)** · permission (that's a product feature, not a flag); owner + expiry at creation; **Knight Capital: reused flag → $460M in 45 min** |
| "Write the rollout plan" / "how do we ramp exposure?" | **B11 Progressive delivery** | Dark → internal → canary 1% → 5%→25% → 50% → 100%; guardrail **not the metric you hope improves**; **numeric abort rule written before launch**; dwell a full daily cycle; the most important column is "Abort if" |
| "How do we measure delivery performance?" | **B12 DORA** | 5 metrics (deploy frequency, change lead time, fail rate, recovery time, rework); **no trade-off — speed and stability are one capability**; rate on the **worst** of the five, aim one band up; elite: on-demand / <1 day / ~5% / <1 hour |
| "Does AI improve delivery?" | **B13 DORA 2025** | AI amplifies throughput but instability stays elevated — **AI is a mirror, not a fix**; CI/CD is the binding constraint |
| "The metric became the target" | **B14 Goodhart** | target frequency → empty deployments; metrics in reviews → gamed and hidden; **point at process, never at a person** |
| "What's on a PM's delivery dashboard?" | **B15 PM dashboard** | delivery 4 (lead time, frequency, fail rate, recovery) + product 4 (**flow time — usually 3–10× lead time, the gap is the PM's**; WIP; experiment rate; flag count/age) |
| "What should the PM do differently?" | **B16 PM behaviours** | slice vertically; ask for flags, never branches; metric + guardrail + abort rule **before** launch; **"a PM cannot buy CI — only stop preventing it"**; the four PM-caused failures (branch-until-demo, no time for tests, skip the pipeline, batch for the big release) |

## Q3 · GTM & pricing questions → Part 1 §1C

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "It's a great product — why is it failing?" | **C1 Why good products fail** | three reasons: nobody knows it exists · wrong people try it · price doesn't fit value; building is half the job, GTM the other half |
| "Write/assess a go-to-market plan" | **C2 GTM = 5 questions** | who is it for · what problem (their words) · how do we reach them · how do we charge · how do we launch; engineers skip **Q1 and Q4** most |
| "Size the market / is this opportunity big?" | **C3 TAM/SAM/SOM** | bottom-up: customers × price (₹60cr → ₹15cr → ₹3cr); **your year-1 plan lives in SOM**; quoting TAM as the plan is the trap |
| "Which segment should we target first?" | **C4 Beachhead** | one beach before the island; good beachhead = same problem, same season, they **talk to each other so one win sells the next**; feels like giving up revenue, it is the opposite |
| "Write the positioning" | **C5 Positioning** | Moore template: For… who… product is a… that… **Unlike**… we…; test: **could a competitor sign the same sentence?** |
| "Self-serve or sales team?" | **C6 Routes to market** | rep costs ₹12L, must return ~3× = ₹36L; ₹24k deals → 150/yr = impossible → **self-serve**; ₹6L deals → 6/yr → sales-led; the price picks the route |
| "What do we count — seats, usage, tickets?" | **C7 Value metric** | gym membership / electricity meter / paid-on-fit / hybrid; **two tests: bill grows only when customer value grows, and the customer can predict it**; the thing you count shapes behaviour (per-seat → shared logins) |
| "How should we set the price?" | **C8 Value ladder** | cost-plus ✗, competitor ✗, **value ✓**; cost = FLOOR, competitor = REFERENCE, value = CEILING; charge ⅒–⅓ of value, customer keeps 3–5× (CampusDesk ₹400 floor → ₹25,000 value → ₹2,000–2,500 price) |
| "Design the pricing tiers" | **C9 Tiers & fences** | tiers = different customers, not different wallets; big-customer-only needs (SSO, audit) go on top; good fence = big one truly needs it, small one doesn't miss it; the metric sets how the bill grows, tiers set who gets what |
| "Should we add a free plan?" | **C10 Freemium** | break-even conversion = cost of free ÷ (price + cost of free) ≈ **2%** (₹50/₹2,550); cap placed **where value starts** (Zoom 40 min); usage caps beat feature caps |
| "How do we find the right price point?" | **C11 Van Westendorp** | 4 questions (too cheap / bargain / expensive / too expensive); workable range = between answers 2 and 3; **ten real buyers, not a hundred friends**; then A/B the page — say ≠ do |
| "Are the unit economics viable?" | **C12 Unit economics** | LTV = bill × margin ÷ churn; CAC = spend ÷ customers; **LTV:CAC ≥ 3, payback ≤ 18 months**; churn doubles → LTV halves (2% → "grow", 4% → "fix first"); pricing and churn are linked |
| "How should we launch?" | **C13 Launch strategy** | 10 friendly → 100 → everyone (gates: 8/10 weekly · 20 paying · payback <13 mo); **a change in how you charge is always a BIG launch**; most launches fail in box 2 (people ready); pick metrics BEFORE launch |
| "We need to raise prices" | **C14 + G15 Price changes** | a price change is a launch too: 60–90 days' notice in writing · protect existing deals · show the added value · keep bills predictable · never charge for the past (Freshdesk +12–27% calm; Unity retroactive disaster) |

## Q4 · Measurement & experimentation questions → Part 1 §1D

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "4.6★, NPS +45, but only 10/100 still active — explain" | **D1 2×2 matrix** | attitudinal/behavioural × qualitative/quantitative; stars & NPS = what **stayers say**; activity = what **everyone does**; people **say** polite, **do** exact — measure both cells |
| "Interpret this NPS / should we target NPS?" | **D2 NPS** | %promoters − %detractors, −100…+100, passives count in denominator only; 100 answers → **±15 points** (+30 on n=100 is chance); six limits (attitudinal, no reason, leavers missing…); growth claim disputed (Keiningham 2007); **split it** — free +10 vs paid +50; thermometer, not a target |
| "Design / critique an A/B test" | **D3 A/B testing** | plan BEFORE: hypothesis → one main metric → guardrails → size & end date fixed; `n/group ≈ 16×p(1−p)÷d²` (halve the effect → 4× users); traps: **peeking** (5 looks ≈ 14% false-win), **SRM**, novelty, **wrong winner** (main up, guardrail down → don't ship); experts can't pick winners (Bing +12% ≈ $100M/yr) |
| "Where should we invest to grow?" / "fix what first?" | **D4 Order of optimisation** | **RETENTION → CONVERSION → ACQUISITION** — mend the hole → widen the funnel → open the tap; same ₹1L spend: 2× → 4× → 6× return; **first question: does the retention curve go flat?** |
| "We can only test 5 users — is that useless?" | **D5 5-user rule** | `1 − (1−0.31)ⁿ` → 5 users ≈ **85% of problems**; numbers say WHAT, people say WHY; **three rounds of five** beats one of fifteen; never gives percentages; PrepPal: two button A/Bs failed, watching 5 found UPI in one afternoon |
| "Find where/when users drop off" | **D6 Exploratory analytics** | funnel = WHERE, cohort = WHEN (read rows across, columns down), segment = WHO, path = WHAT NEXT; **a pattern found by exploring is a hypothesis, not a finding**; correlation (3 quizzes → 4× stay) needs an A/B'd nudge; if the event wasn't recorded, no analysis recovers it |

## Q5 · Design Thinking / Sprint / UX questions → Part 1 §1E

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "How would you approach this new/ill-defined problem?" | **E1 Three lenses** | Desirable · Feasible · Viable — every idea passes all three; **most failed products pass 2 and 3 and fail 1** (the lens everyone skips); Cagan's four risks split desirability into value + usability |
| "Describe the design-thinking process" | **E2 Five stages** | Watch → Define → Ideate → Prototype → Test; honest version loops backwards; diverge/converge — **most teams do half a diamond** (converge on a solution without diverging on the problem) |
| "How do you find out what users need?" | **E3 Watch (Empathise)** | what people DO is exact; the invented workaround IS the answer; "tell me about the last time" — **the past is evidence, the future is politeness**; rating questions turn guesses into fake data |
| "Frame the problem / write the POV" | **E4 POV + HMW** | POV = [Who] needs [what] **because [the surprising thing you saw]** — no surprise → go back to watching; HMW just right, not "improve the experience" (too big) or "add a timer" (an answer hiding behind a question mark) |
| "Generate/choose ideas" | **E5 Ideate** | ask for 20 (good ideas live near #15); **work alone first** — meetings are good for choosing, bad for producing |
| "How polished should the prototype be?" | **E6 Prototype fidelity** | sketch → paper → clickable → Wizard-of-Oz → live-for-1%; **Goldilocks: real enough that people react normally — no better**; pick the cheapest row that answers your question; a prototype is an argument you plan to lose cheaply |
| "How do we test it?" | **E7 Test** | 5 users ≈ 85% of problems; enough for usability, **never for demand/price/market size**; **watch, don't help** — "what would you expect?" |
| "Should we run a design sprint?" / "answer one question before building" | **E8–E10 Design Sprint** | 5 days: Map → Sketch → Decide → Prototype → Test; ≤7 + **Decider decides** (consensus is what makes decisions take 3 weeks); prototype = a façade that survives one user for 15 minutes; 5 users Friday, whole team watches; **economics: build ₹16L vs sprint ₹3L — sprint pays if it kills a loser just 18.75% of the time vs a 2-in-3 failure rate**; wrong tool for price/demand questions (5 people give why, never how many) |
| "'Users say the app looks bad / make it look better'" | **E11 UX iceberg** | 4 layers: conceptual → IA → interaction → visual; **you cannot fix a layer-1 problem with layer-4 work**; the conceptual layer is the PM's; most "make it pretty" requests are layer 1–2 in disguise; UX can't rescue a weak layer below (PMF pyramid) |
| "Is it good UX?" | **E12 Honeycomb** | Useful · Usable · Desirable · Findable · Accessible · Credible · Valuable; **useless-but-easy fails quietly; useful-but-hard fails loudly** — research fixes the first, design fixes the second |
| "Critique this screen" | **E13–E15 Heuristics, Gestalt, composition** | Nielsen's 10 (3–4 reviewers separately, one afternoon, before spending 5 real users); Gestalt: **proximity is the strongest misleader** (label nearer the wrong box); connectedness strongest of all; 2-second test; hierarchy = squint test; contrast WCAG 4.5:1 |
| "What does the PM check before approving a screen?" | **E16 PM checklist** | conceptual question first (what IS this?); accessibility as core requirement (older users, sunlight, one hand); precise critique beats "cluttered" |

## Q6 · AI-driven PM questions → Part 1 §1F

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "Which kind of AI / how does AI change PM?" | **F1 Three kinds** | predictive ML (train a function) · generative (probabilistic API — **"passed the test once" is no longer proof**) · agentic (write access — every tool it can call is an action you govern) |
| "What can go wrong with this AI feature?" | **F2 Where AI breaks** | hallucination → grounding; non-determinism → evals; stale knowledge → retrieval; cost/latency scale with usage → unit economics; temperature reduces variation, never removes it |
| "Should we fine-tune / build a custom model?" | **F3 Adoption ladder** | prompting (hours) → retrieval/RAG (days–weeks) → fine-tuning (weeks) → custom model (months); **most enterprise cases are solved at step 1 or 2**; if the capability is a commodity, buy |
| "How should analysts use AI day-to-day?" | **F4 Prompt anatomy** | role + task + constraints + **required evidence (verbatim quotes + counts — makes output auditable)** + permission to say "unclear"; **AI drafts, the PM decides** |
| "Use AI across discovery→launch" | **F5 Lifecycle** | each stage has a check: cluster tickets → trace themes to quotes (**frequency ≠ severity**); vibe-code → learning only, not production; AI's metric explanation is a hypothesis — verify the query |
| "Should this be an AI feature at all?" | **F6 90% test** | good fit = high-volume, repetitive, language-heavy, errors cheap to catch; **"if 90% accurate, is the customer still better off — and what happens to the other 10%?"** (Zillow = the 10% with no safety net) |
| "How much autonomy should the AI have?" | **F7 Autonomy ladder** | suggest → review → act & monitor → human decides; **the cost of being wrong sets the autonomy level**; treat like a feature flag (canary 5%, kill switch); **launch one notch to the left** — autonomy is earned |
| "How do we guarantee quality before launch?" | **F8 Evals** | golden dataset = real inputs + expert-approved answers + refusal cases; offline evals every release; **release gate: score on golden set ≥ 0.95 — the PM sets the bar**; outputs are scored, not byte-compared |
| "What do we measure for the AI feature?" | **F9 Four metric layers** | model quality → user outcome → **trust (80% of drafts rewritten = no time saved)** → business; **"2M chats handled" is the lines-of-code vanity metric**; pair every efficiency metric with a quality guardrail (Klarna) |
| "What does each use cost?" | **F10 Cost per use** | calls × tokens × price + retrieval + monitoring + human review; ₹6.00/chat at 60% resolution = **₹10.00 per RESOLVED chat** vs human ₹50 — **always divide by the resolution rate** |
| "Client demands fixed price, 12 weeks, 90% accuracy" | **F11 AI RFP** | counter-propose: 8-week pilot on top-20 query types, human handoff, phase 2 priced on measured results; acceptance = score on an agreed golden dataset the client co-owns; **fixed-price + fixed-accuracy on a probabilistic system = the Klarna trap with your margin**; decline in writing if they won't move |
| "Bias / privacy / regulation / responsible AI" | **F12 Responsible AI** | six risks you own (accuracy, bias, privacy, security, explainability, accountability); EU AI Act: Feb 2025 prohibitions, **2 Dec 2027 high-risk (credit scoring, hiring)** — a delay is not an exemption; India: DPDP Act 2023 covers data in prompts/logs; pre-launch checklist goes into the DoD |
| "Plan this AI feature end-to-end" | **F13 Canvas + F14 Ship/Pilot/Stop** | 8 boxes; box 5 = ONE outcome metric + ONE guardrail; box 8 = **specific kill criterion** (accuracy <95% on golden set, or escalations +10% → stop); STOP for the Air Canada pattern (refunds without checking the system) and Amazon pattern (biased history auto-rejects) — **even when the client pays and asks** |

## Q7 · Pricing, revenue & financial-model questions → Part 1 §1G

| If the question says… | Concept | The rule/hook to recall |
|---|---|---|
| "Should we cut price to win users?" / price-churn trade-off | **G1 Price leverage** | cheaper-but-sticky beats dearer-but-leaky (B: ₹1,500 @ 1.5% churn = LTV ₹80k vs A: ₹2,000 @ 4% = ₹40k); **charge 10% more → +50% profit** (no new cost) vs sell 10% more → +30%; a small price mistake is a big profit mistake |
| "How do we justify the price?" | **G2 Value ladder** | same as C8 — floor/reference/ceiling; charge ~20–30% of value; CampusDesk: ₹6,000 floor · ₹30,000 rival · ₹1,00,000 value → ₹24,000/yr |
| "Compare pricing models for this SaaS" | **G3 + G6 Revenue models** | eight models (subscription, usage, transaction fee, freemium, ads, licence+AMC, marketplace, outcome); one-time = bucket of water, recurring = tap left running — **the tap leaks: churn + contraction**; know which one pays the bills |
| "Presentation tricks — should we charm-price?" | **G5 Presentation** | anchor · annual discount · charm · per-day reframing — **none rescues a price far from value** |
| "Decode the board pack / revenue questions" | **G7 + G8 MRR/ARR/NRR** | bookings = signed ≠ revenue = earned; ARR excludes setup/consulting; bridge: opening + new + expansion − contraction − churn; **NRR excludes new customers, GRR can never exceed 100%**; <100 leaking · 100–110 healthy · >120 self-growing (Freshworks NDR 108% → ⅔ of growth from the base) |
| "Build the financial model" | **G9 Drivers, not plugs** | leads × conversion × price — if it misses you know which step failed; "revenue grows 50%" is a plug; sources: conversion ← funnel, churn ← cohorts, cost to serve ← cloud bill ÷ customers |
| "Are the unit economics sane?" | **G10 Unit economics** | margin 80% · CAC ₹20,000 · lifetime 1÷churn = 50 mo · **LTV ₹80,000 → 4:1, payback 12.5 mo**; traps: price instead of margin in LTV; forgetting 1 ÷ churn |
| "When do we break even / how long is the runway?" | **G11 Break-even & runway** | break-even = fixed ÷ contribution (₹12L ÷ ₹1,600 = **750 customers** — if SOM is 1,000, you need 3 of 4 of your reachable market: fixed costs too high); burn ₹8.3L/mo → runway 36 months; **raise with 12–18 months left**; the bear case must survive 12 months |
| "What if CAC rises 20%?" | **G12 Sensitivity** | CAC −20% → +20L; customers +20% → +16L; price +10% → +10L — **early-stage: sales efficiency beats price** (opposite of G1's mature leverage); scenarios with the "what we do" row agreed in advance |
| "Is growth vs profit balance right?" | **G13 Rule of 40** | growth % + margin % **≥ 40**, binds past ~$50M revenue (Freshworks 16+27 = 43 ✓); cricket run-rate analogy; early start-ups judged on growth instead |
| "Price our AI agent" | **G14 AI pricing** | same 10,000 chats = $4,900–$20,000 depending on what you count (conversation / resolved / action / session); per-resolution passes value test, **fails predictability** (30%→70% resolution = 2.3× swing) → buyers demand cap + alert |
| "How do we raise prices without drama?" | **G15 Safe changes** | protect existing customers · predictable bills · **never charge for the past** · explain added value · test on new customers first, 60–90 days' notice (Netflix grandfather-move-up; Unity = the case study in what not to do) |

---

## Q8 · Multi-concept questions (the long answers — combine blocks)

| If the question says… | Combine | The connecting logic |
|---|---|---|
| "Decide whether to build this new idea" | **A13 → E8–E10 → C3/C12** | filter against roadmap problems (A13) → is the open question about usability/design? sprint it, ₹3L vs ₹16L, 18.75% break-even kill rate (E9) → is the open question demand or price? no sprint, run market sizing / Van Westendorp (C3, C11) |
| "Plan the launch of feature X" | **B9–B11 → C13 → B6 → D3** | release strategy + ramp plan with numeric abort (B9–B11) → launch sizing and staged audience (C13) → DoD includes instrumentation + rollback (B6) → metrics chosen BEFORE launch, with guardrail (D3) |
| "Add an AI support agent" | **F6 → F7 → F8/F10 → G14 → F12** | 90% test first (F6) → autonomy = cost of being wrong, launch one notch left (F7) → golden-dataset gate + cost per RESOLVED chat (F8, F10) → pick the bill and add cap + alert (G14) → responsible-AI checklist in the DoD (F12) |
| "Great ratings, flat revenue — diagnose" | **D1/D2 → D4 → G8** | attitudinal vs behavioural gap (D1) → split NPS by segment before believing it (D2) → fix retention before acquisition (D4) → then read NRR/GRR: is the base leaking? (G8) |
| "Churn is rising — what do you do?" | **D6 → C12/G10 → G8 → A7** | cohorts say WHEN it started (D6) → recompute LTV at the new churn and check LTV:CAC (C12/G10) → GRR/NRR quantify the leak (G8) → write it as a problem roadmap item ("cut failed payments 6%→2%") (A7) |
| "Choose a pricing model for the product" | **C7 → C8 → C9 → C10/G4** | value metric (2 tests) → value ladder sets the number → tiers/fences set who gets what → freemium only after break-even maths; if it's an AI product add G14 |
| "The team is slow / releases take forever" | **B1 → B2/B5 → B12 → A3** | name the Wall (B1) → the fix is smaller batches through a real CI (B2, B5) → measure with all five DORA metrics, worst of five, vs own last quarter (B12) → smaller batches also win on CoD arithmetic (A3: halve duration → double score) |
| "Regulator deadline + a feature backlog" | **A4 → A3 → A10** | the regulator is a cliff-edge curve — book it first (A4) → CD3 the remaining time (A3) → MoSCoW the deadline release, Musts ≤ 60%, Won'ts written (A10) |
| "Should we A/B test this?" | **D3 → D5 → D1** | can you get the sample size, is the effect fast, is it fair/safe (D3's when-NOT list) → if the question is WHY, watch 5 users instead (D5) → is the claim attitudinal or behavioural (D1)? |
| "The board wants a dated 12-month roadmap" | **A7 → A6 → C13** | problems roadmap + Now/Next/Later (A7) → real dates only where imposed; rolling delivery plan for the team (A6) → any change in how customers are charged is a big launch, planned in advance (C13/C14) |
| "Should we go freemium?" | **C10/G4 → C13 → D3** | break-even ≈ 2% and the cap placed where value starts (C10/G4) → launch it as a big change with metrics pre-chosen (C13) → measure conversion vs the 2% line with a test, not a hope (D3) |

---

## Q9 · Trigger-word index (keyword → block)

| Trigger word in the question | Block(s) | Trigger word | Block(s) |
|---|---|---|---|
| abort rule / ramp | B11 | lead time (commit→prod) | B12, B15 |
| A/B test, sample size | D3 | LTV, CAC, payback | C12, G10 |
| adoption (AI build path) | F3 | MRR / ARR / bookings | G7 |
| anchoring (pricing page) | G5 | MoSCoW / Musts | A10 |
| ARR bridge, expansion | G8 | NPS / promoters / detractors | D2 |
| autonomy (AI) | F7 | novelty effect | D3 |
| back to the user / journey | A1 | NRR / GRR / churn leak | G8, G10 |
| beachhead / which segment | C4 | opportunity score | A2 |
| bias (AI) | F12 | peeking / early look | D3 |
| blue-green vs canary | B9 | pipeline stages | B5 |
| break-even | C10/G4, G11 | positioning / Unlike | C5 |
| burn / runway / raise | G11 | POV / How-Might-We | E4 |
| Business case / viability | E1, C12, G10–G11 | price change / grandfather | C14, G15 |
| CALMS | B4 | price the AI agent | G14 |
| canary 1%→5%→25% | B9, B11 | prioritisation (no money) | A5, A12 |
| CD vs continuous deployment | B7 | prioritisation (money) | A3, A4 |
| churn doubles | C12, G10 | product fails despite quality | C1 |
| cohort | D6 | prototype fidelity | E6 |
| Cost of Delay / CD3 | A3, A4 | RAG / fine-tuning | F3 |
| crazy 8s / storyboard | E8 | regulator deadline | A4, A8, F12 |
| deadlocked stakeholders | A12 | release vs deploy | B3 |
| decider / facilitator | E8 | retention curve flat | D4 |
| Definition of Done | B6 | reversal test | Part 3 §3.1 |
| deploy frequency | B12 | Roadmap vs backlog | A6, A7 |
| DORA metrics | B12 | Rule of 40 | G13 |
| EU AI Act / DPDP | F12 | runaway cost per use | F10 |
| evals / golden dataset | F8 | sample ratio mismatch | D3 |
| feature flag | B10 | sensitivity / what-if | G12 |
| five users | D5, E7 | sprint economics ₹3L/₹16L | E9 |
| fixed-price AI project | F11 | story map | A1 |
| flow time vs lead time | B15 | TAM / SAM / SOM | C3 |
| freemium | C10, G4 | tiers / fences | C9, G3 |
| funnel | D6 | trunk-based / merge hell | B5 |
| Gestalt / proximity | E14 | 2×2 say-vs-do | D1 |
| Goodhart / gamed metric | B14 | usability heuristics | E13 |
| guardrail | B11, D3, F9 | value metric (what to count) | C7, G3 |
| Hallucination | F2, F12 | Van Westendorp | C11 |
| health check of a SaaS | G13, G8, G10 | Wall (dev vs ops) | B1 |
| iceberg / "looks bad" | E11 | Won't-haves | A10 |
| INVEST | A9 | WSJF | A5 |
| Knight Capital | B10 | Zillow / Air Canada / Klarna | F6, F7, F9, F11, F14 |

> **Pair this with Part 3 §3.2** (framework-selection matrix): this map says *what to recall*, §3.2 says *which tool to name*; the S-C-O-C-D-R skeleton (§3.1) says *how to structure the answer*.
