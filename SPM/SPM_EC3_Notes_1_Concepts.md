# SPM EC3 Notes · Part 1 of 4 — CONCEPTS (memorise these)

> **Closed-book prep.** This part is the memorisation bank — one concept per block: *what it is → formula/rule → use when / avoid when → the trap*. Companion parts: **2 · Scenario QnA** · **3 · Design-Decision Templates** · **4 · Case Studies**.

> Format of each block: **what it is → formula/rule → use when / avoid when → the trap.** The traps are what examiners test.

## 1A · Product Roadmap & Prioritisation

### A1. Story Mapping (Jeff Patton)
- **What:** A wall-sized map of the user's journey. Top row = the steps the user goes through **in the order they live them** (not build order). Under each step, cards stacked most-important at top, nice-to-have at bottom. A horizontal line cut across = a release.
- **The exam rule:** a good first release takes **ONE card from EVERY column** — thin but complete, end-to-end usable ("walking skeleton"). A small full meal beats one enormous bowl of soup.
- **The classic mistake:** cutting releases **by technology** (R1 database → R2 APIs → R3 screens). Nothing is usable until the end; all risk lands at the end; it matches the org chart (Conway's law), not the user.
- **Quick test for any release plan:** can one real person finish the whole journey with only what is in this release? If not, it is a *part*, not a release.
- **Use when:** planning any release — it always comes first, before scoring. Manual workarounds are allowed in R1 (a person with a spreadsheet can complete the journey).

### A2. Opportunity Scoring (Ulwick)
- **What:** Find problems worth solving by asking about the **goal, never your feature** ("How annoying is it to settle a shared bill?" — not "How useful would bill-splitting be?"). People are good at describing their own trouble, bad at judging ideas they haven't tried.
- **Formula:** `Score = Important + (Important − Happy)`, each on 1–10. If Happy > Important, the bracket floors at **0** (lowest possible score = the Important number itself). Range 1–20.
- **Bands:** >15 = build · 10–15 = worth a look · <10 = leave alone.
- **Why Important counts twice:** the gap only matters in proportion to how much people care.
- **Cannot tell you:** cost (a 16 that takes a year ties an 11 that takes two weeks), urgency (a photo of today), or what **leavers** would say (survivorship bias — you only surveyed people who stayed).

### A3. Cost of Delay & CD3 (Reinertsen)
- **What:** CoD = money lost **per week** the thing is not built. The unit (₹/week) is what makes it useful — it is a taxi meter, not a fare.
- **CD3 formula:** `Score = Cost of Delay per week ÷ Duration in weeks`. Highest score first, one at a time.
- **Two wrong instincts:** biggest-loss-first is wrong (a long job at the front makes everything behind it pay); quickest-first is wrong too (the costly item sits waiting). **Divide, and both are handled.**
- **Halve the duration → double the score.** That is the arithmetic reason small batches always win.
- **Total-cost counting rule (exam favourite):** a feature loses money until the week it **finishes** — multiply ₹/week × the week it finishes, then add across features. NOT its own duration. Use it to compare two orders and quote the saving.
- **Conditions:** one team, one queue, independent jobs. With a hard deadline or dependency: **book the deadline item first, then CD3 the leftover time.** CD3 chooses a good order; it does not obey a calendar.

### A4. CoD curve shapes (pick the shape before the number)
1. **Slow fade** — value drops steadily (most features).
2. **Cliff edge** — legal/compliance deadline: costs nothing until the date, then everything. Today's score puts it LAST — that is how legal work ends up late. Book backwards from the deadline.
3. **Short window** — festival sale, exam week; miss it and value is gone.
4. **First mover** — being early compounds; lateness costs today and every later month.

### A5. WSJF (SAFe's no-money version)
- **Formula:** `(Value + Urgency + Risk removed) ÷ Job size`, scored relative to the smallest item, Fibonacci-ish (1,2,3,5,8,13). Same shape as CD3, no finance meeting.
- **Good for:** ranking a whole backlog quickly. **Watch out:** scores compare only within one session; give the smallest item a 1 in each column and score relative to it, column by column.
- **In practice:** rank roughly with WSJF, compute real money (CD3) only for the top five.

### A6. Backlog — a queue, not a pile
- One list, top to bottom, **no ties**; position IS the priority (no separate "priority" column where everything is High); old items archived, not carried forever (deleting is safe — it stays in history; if it matters, someone asks again, and recurrence is evidence).
- **Detail only what is coming:** this sprint = fully written w/ acceptance criteria; next month = clear story, rough size; this quarter = problem statement only; someday = one line, no estimate. Detail written early on items never built is waste.

### A7. Roadmap — problems, not dates
- ✗ Features on quarters = every date a promise; learning makes it an argument. ✓ Commit to **problems worth solving** ("Now: cut failed payments 6%→2%"), so new evidence changes the plan without losing face.
- Real dates are allowed where an outside party imposes one (regulator, exam week) — what ruins a roadmap is inventing dates for unvalidated things.
- **Three documents:** Roadmap (problems, ~quarterly, for outsiders) → Backlog (ordered queue, weekly, for the team) → Sprint plan (committed two weeks, fixed once agreed). Every roadmap item must become real backlog items or it is decoration.
- **Now / Next / Later** — define the horizons in weeks or stakeholders will quietly convert them to quarters. If the org demands dates: publish the problems roadmap widely + keep a rolling six-week delivery plan for the team. Two documents, two audiences.

### A8. Requirements — three kinds
1. **What it does** (functional) — "split a bill with up to 8 friends."
2. **How well** (non-functional) — "payment confirms <1.5 s with 500 concurrent users on 4G." Speed, uptime, security, privacy, accessibility. *The kind everyone forgets.*
3. **Constraints** — "data stays in India," "must work with existing banking system." Decisions already made for you.
- **"It should be fast" is not a requirement** — nobody can say if it is done, so it never gets built, just discussed. Make it a number; put it in the queue like anything else (work not in the queue is never explicitly deprioritised — nobody is responsible).
- Give NFRs and security fixes a **Cost of Delay** — a regulator's security date is a cliff-edge curve.
- Sizing tip: attach the NFR as an **acceptance criterion** on a story people already want.

### A9. User stories — INVEST + Given/When/Then
- **INVEST:** Independent · Negotiable · Valuable · Estimable · Small · Testable.
- **Card ≠ requirement.** The card is a reminder to have a **conversation**; the acceptance criteria (Given/When/Then) are what you agreed. The step teams skip is the conversation — it leaves no trace.
- Example: *As a student I want to split a canteen bill so I am not chasing friends for cash.* Given I paid ₹800 / when I split between 4 / then each gets a ₹200 request. Given a request is 7 days unpaid / when nobody acts / then it expires and I am told once.

### A10. MoSCoW (DSDM)
- **Must** — without it there is no point releasing / illegal / unsafe. Test: "if we ship without this, do we cancel the release?" **Should** — hurts to drop, but survivable with a workaround. **Could** — nice, do if room; this is the safety margin. **Won't** — agreed out for THIS release, **written down** so it does not creep back. Won't is the only word that ends an argument.
- **The 60% rule (exam number):** Musts ≤ **60% of the work** (count weeks of effort, not item count). Musts running 25% over → drop all Coulds and still deliver everything promised. If Musts were 80%, one slip breaks a promise.
- M also = **Minimum Usable SubseT**. Most MoSCoW fails not from wrong Musts but because nothing is explicitly excluded.

### A11. Prune the Product Tree (Hohmann, with customers)
- Trunk = core product today; branches = last release; leaves = new ideas customers pin where they want growth; **roots = support/infrastructure/care, and roots must reach as wide as the branches.**
- Run: 6–12 people, real customers; explain 2 min then get out of the way; **the talking while placing cards is the real data** (scribe captures it); read the shape — lopsided growth, neglected roots, and **the branch nobody defended** (a candidate to switch off).
- Gives direction and emphasis, **no sense of cost** — an input to a decision, not the decision.

### A12. Buy a Feature (Hohmann, with stakeholders)
- Price features by rough build cost; give each person **too little to buy their favourite alone** (shortage is the mechanism); total budget ≈ ⅓ of the board's total price; price 2 items above any single budget so people must **team up** — who clubs together is the finding.
- "What would you like?" gets everything; **"what will you spend on?" gets the truth** (analytics: loudly asked for, first given up; dark mode: cheapest on the board, nobody spent ₹50).
- One group = a signal, not a market. Run 3–4 times with different groups.

### A13. The Monday recipe + four traps
- **Filter → Shape → Score → Agree.** (1) Does it serve a roadmap problem? If not, decline politely with a reason — this throws out more than any score. (2) Story-map it before numbers. (3) Opportunity score for which problems; CD3/WSJF for order; top 20 only. (4) MoSCoW against the deadline; play a game if deadlocked; **write the Won't-haves**.
- **Traps (all people, not arithmetic):** loudest voice overrules the score → **public override log**; numbers written backwards to justify a taken decision → score before discussion, never let a person score their own item alone; everything is a Must → show the 60% line, let arithmetic argue; ranking features instead of problems → every item names a problem and a number.
- **Re-run monthly** (top of backlog) / quarterly (roadmap) — an order goes stale in weeks.

### A14. Named extras (one-liners)
- **RICE** = Reach × Impact × Confidence ÷ Effort — same shape as CD3, common in industry.
- **Kano** — which features must simply be present vs which delight.
- Tool fit (when NOT to use): Opportunity scoring needs 60+ real users · CD3 needs money figures · WSJF needs a room and an hour · MoSCoW needs a fixed deadline · Buy a Feature needs ≥4 people · Product Tree gives no cost.

## 1B · DevOps, CI & Continuous Delivery

### B1. The Wall
- Dev is paid to **change** things (velocity); Ops is paid to keep things **still** (uptime). Both rational — "nobody is stupid, they are paid differently." A **measurement problem before a culture problem**.
- Produces: change-approval committee, Friday-11pm windows, staging nobody trusts, PM negotiating dates. "Next release window is in six weeks" = you have met the wall.

### B2. Batch size — the law under everything
- Halve the change size and you improve **four things at once, no trade-off**: risk (blast radius), diagnosis (suspect list of 2 not 16), recovery (withdraw one thing), learning (market answers sooner).
- The instinct "releasing is risky → release less often" is **exactly backwards** — rarity makes releases big, unrehearsed and risky. **Rarity is not safety.** (Airline that lands monthly is not safer.)
- Fix: more releases, each smaller. Crossing a river: ten stepping stones, not one leap.

### B3. Deploy vs Release — the most useful distinction
- **DEPLOY = engineering event:** code installed and running in production, nobody can see it (flag off). Whenever the pipeline is green. Team-owned.
- **RELEASE = product decision:** a real customer can reach the behaviour (1% → 5% → everybody). PM-owned; needs **a hypothesis, a metric, and a kill switch**.
- One sentence: *"Deployment is a technical act, release is a business act, and the whole point of CI/CD is to stop them being the same act."* Two separate dials.

### B4. DevOps in one line + CALMS
- DevOps = make the distance between "we changed something" and "customers have it, safely" as short as you can bear — one team owns the change idea→live→back; the boring parts are executed by a machine identically every time.
- **CALMS = Culture · Automation · Lean · Measurement · Sharing.** Culture: one team, shared on-call, **blameless postmortems**. Automation: humans decide, machines execute. Lean: small batches, flow. Measurement: throughput AND stability together. Sharing: make learning somebody else's property.
- NOT a job title, not "the DevOps team," not a tool. A **platform team** others use is fine (76% of orgs per DORA 2025); a team that deploys *for* others is ops rebranded.

### B5. Continuous Integration
- **Definition:** everybody's work merged and proven to build and pass tests many times a day — **ends at a proven artefact**; says nothing about production.
- **Four rules (non-negotiable):** one shared line of code (trunk); at least once a day per person; every commit triggers automated build+test (minutes, not hours); **a broken build is fixed before anything else**.
- CI ≠ installing Jenkins. Tool + 3-week branches + build red since Tuesday = owns a tool, doesn't practise CI. **The practice is the rules; the tool only makes them cheap.**
- **Merge hell:** long-lived branches drift; conflicts ∝ age × people; integration at the end is unplanned, invisible schedule. Fix: merge daily; unfinished work hides behind a **flag, not a branch**.
- **Build stages (~10 min total):** compile → unit tests → static analysis → dependency/licence scan → secret scan (most common real breach) → integration/contract tests → package **one immutable versioned artefact**. Beyond ~10 minutes developers stop waiting and CI quietly dies.
- **Test pyramid:** unit (thousands, ms) → integration (hundreds, s) → end-to-end (tens, minutes, brittle). Upside-down pyramid = schedule risk. **Flaky tests are worse than no tests.** Exploratory/usability/accessibility judgement stays human. Refuse coverage targets; ask instead: "if this suite passes, would you deploy on a Friday?"

### B6. Definition of Done (the PM artefact CI changes first)
- With CI/CD, "done" = merged to main (behind a flag if incomplete) + automated tests passing in pipeline + **deployed to production (not necessarily released)** + **instrumented** (the metric that tells us it works is live) + **rollback path known and tested** + flag has an owner and a removal date.
- Instrumentation and rollback are the two lines almost always missing — both are product responsibilities disguised as engineering ones. If "done" stops at the demo, the team is rewarded for demos.

### B7. Continuous Delivery vs Continuous Deployment
- **CD:** every green build is a release candidate ready to go live **on somebody's decision rather than a date** — a human presses the button (gate exists but is fast and cheap). Daily–weekly. **The realistic ask in a regulated business.**
- **Continuous Deployment:** no button — every green build goes live; the **flag**, not the pipeline, decides who sees it. Many times a day.
- Rule: **"Ask for Continuous Delivery, design for Continuous Deployment."** A fast pipeline + a Friday change board = **a release train with a shorter interval** (the trap question). The gate is not the problem; an *expensive* gate is. Pipeline rules: artefact built exactly once, every stage fails forwards only, the pipeline is the audit trail (an argument FOR CD in regulated firms), the gate is a decision not a queue.

### B8. Build once, promote everywhere
- Environments ladder: local → CI (ephemeral) → test/integration → staging (masked copy of production) → production (the only environment that earns money; the only place some bugs exist).
- **THE RULE:** build the artefact once; environments differ **only in configuration** (addresses, credentials, scale) — never rebuild per environment ("works in test, fails in prod"). Every staging-vs-prod difference is a bug you agreed to discover *from a customer*.
- PM question: not "do we have staging?" but "name one way staging differs from production — now name one you only suspect."

### B9. Release strategies (four)
| Strategy | Mechanism | Verdict |
|---|---|---|
| Rolling | replace instances a few at a time | cheap default; both versions live |
| Blue–green | two environments, switch all traffic | instant rollback but **all-or-nothing** |
| **Canary** | 1% → watch → 5% → 25% → 100% | **the PM default for anything risky** — measured, reversible exposure |
| Dark launch | new code runs, results discarded/internal | for migrations/rewrites |
- **Ask for canary by name.** The hard part of all four is the database: schema changes must be backwards-compatible (expand, migrate, contract).

### B10. Feature flags + hygiene
- Flags let you: merge unfinished work safely; choose who sees a feature; **turn a bad feature off in seconds** (no deployment, meeting, rollback); run A/B tests; separate launch date from deployment date.
- **Four kinds:** release flag (hides WIP — **delete after launch**) · experiment flag (lives as long as the test) · operational flag (kill switch — **lives forever**, the only expiry exemption) · permission flag (entitlements — a product feature, not a flag).
- **Hygiene rules:** every flag has a named owner + expiry date at creation; release flags deleted in the sprint after launch; a dashboard of live flags and ages; first symptom of neglect = an incident that can't be reproduced. Mixing entitlements with release flags is how flag systems rot.
- **Knight Capital 2012:** a reused flag meant something new while eight-year-old dead code read it the old way → **USD 460M lost in 45 minutes**.
- Planning-meeting sentence: *"Don't keep it on a branch — put it behind a release flag, deploy it dark, and let me decide who sees it."* Branches defer integration; flags defer exposure.

### B11. Progressive delivery (the ramp plan — a PM artefact)
- Stages: 0 Dark (0%, flag off, watch error rate/latency, 24 h) → 1 Internal (staff) → 2 Canary (1%, one region, 2 h) → 3 Ramp (5%→25%, 24 h/step) → 4 Majority (50%, 48 h) → 5 Full (100%, flag set for deletion).
- **Three things that make it real:** (1) a **guardrail metric that is NOT the metric you hope will improve** (refunds, crashes, latency, support volume); (2) a **numeric abort rule written BEFORE launch** (so nobody negotiates at 10 pm); (3) **dwell time long enough for a full daily cycle** (2 am ≠ 2 pm traffic). The most important column is **"Abort if."**

### B12. DORA metrics + bands
- **Five metrics:** Deployment frequency (throughput) · Change lead time — commit→production (throughput) · Change fail rate — share of deployments needing immediate remediation (stability) · Failed deployment recovery time, formerly MTTR (stability) · Deployment rework rate — unplanned deployments from incidents (stability).
- **Central finding — NO trade-off:** teams deploying most often also fail least and recover fastest. Speed and stability are one capability. **Quote both families or neither**; either alone is a warning, not an achievement. This kills "speed costs quality" in a budget meeting.
- **DORA 2024 bands (approximate):** Elite — on demand/multiple per day, lead <1 day, fail ~5%, recover <1 hour. High — daily–weekly, 1 day–1 week, ~10%, <1 day. Medium — weekly–monthly, 1 week–1 month, ~15%, 1 day–1 week. Low — monthly–6-monthly, 1–6 months, ~40%, 1 week–1 month.
- **How to use:** rate yourself on the **worst** of the five; aim **one band up** (Low→Medium is where the value is); lead time measured **from commit**; compare a team against **its own last quarter**. Band boundaries shift year to year — orders of magnitude, not laws.

### B13. DORA 2025 (currency check)
- 90% use AI at work (~2 h/day median); 76% have a platform team; 30% report little/no trust in AI-generated code. **AI adoption now correlates positively with throughput (a reversal of 2024), but instability stays elevated** — AI raises the rate code is *produced*, not the rate it can be *safely released*; CI/CD is the binding constraint. **"AI amplifies whatever capability you already had — a mirror, not a fix."**

### B14. Goodhart's law
- "When a measure becomes a target it ceases to be a good measure." Four ruin-modes: target deployment frequency → daily empty deployments (target **batch size** instead); report throughput alone → unread warning; compare unlike teams → judge vs own last quarter; metrics in performance reviews → gamed, unreported failures, green dashboard / red product. Metrics are a **system diagnostic — point at process, never at a person**.

### B15. The PM dashboard (4 + 4)
- **Delivery health (ask engineering):** lead time (median & p90), deployment frequency, change fail rate (+what failures shared), recovery time (measured, not estimated).
- **Product health (yours):** **Flow time** ("we decided" → "customer has it" — usually **3–10× lead time**, and the gap is yours: prioritisation, sign-off, design queues); **WIP**; **experiment rate** (hypotheses per quarter *and how many were wrong* — a team always right isn't experimenting); **live flag count + median flag age**.
- The two embarrassing numbers: flow time vs lead time — if engineering ships in 2 days and customers wait 11 weeks, no pipeline investment closes the gap.

### B16. PM behaviours (CI/CD)
- Slice vertically (thin and complete through the stack, never "API this sprint, screen next"); ask for flags, never branches; separate deploy from release in every conversation; metric + guardrail + numeric abort rule on every feature **before launch**; write the ramp plan yourself; fund plumbing openly on the roadmap; ask for all four delivery numbers together; protect the red build. **A PM cannot buy CI — only stop preventing it.**
- Four PM-caused failures: "keep it on a branch until the demo" · "no time to automate tests" (then no time to release weekly — same request) · "skip the pipeline, it's urgent" (the bypassed change causes the incident; urgency argues for a *smaller* change) · "batch these for the big release."
- History in one line: Allspaw & Hammond, Flickr, "10+ Deploys Per Day," Velocity June 2009 → Patrick Debois coins #devops (Ghent, Oct 2009) → Etsy Deployinator (1 person, <2 min) → Amazon 2011: a production deployment every **11.6 s**, up to 1,079/hour → Forsgren/Humble/Kim, *Accelerate*, DORA. Closing line: **"Make the change small. Make it often. Make it boring. Then decide, separately, who gets to see it."**

## 1C · GTM Strategy & SaaS Pricing

### C1. Why a good product still fails (3 reasons)
1. **Nobody knows it exists** (great food, no signboard, lane nobody walks down). 2. **The wrong people try it** (fine-dining menu at a bus stand). 3. **The price does not fit the value** (too high — nobody enters; too low — you can't pay the cook). Building is half the job; GTM is the other half. The restaurant analogy (neighbourhood = segment, menu = positioning, signboard = marketing, prices = pricing, opening day = launch) runs through the whole module.

### C2. The GTM plan = 5 questions
1. **Who is it for?** (the ONE kind of customer first) 2. **What problem do we solve?** (their words) 3. **How do we reach them?** (self-serve / sales / partners) 4. **How do we charge?** (what we count, how much) 5. **How do we launch?** (order of steps + how we know it worked). Not a marketing plan — marketing is one part of Q3. Engineers most often skip **Q1 and Q4**.

### C3. Market sizing — TAM / SAM / SOM
- Count **bottom-up: customers × price**. CampusDesk: TAM ₹60 cr (20,000 colleges × ₹30,000/yr) → SAM ₹15 cr (5,000 with online admissions — reachable) → SOM ₹3 cr (1,000 colleges in 3 years — winnable).
- Investors ask about the top bar; **your first-year plan lives in the bottom bar**. Trap: quoting TAM as the plan.

### C4. Beachhead market (ICP — Moore, *Crossing the Chasm*)
- "Pick one beach before the island." "All colleges in India" = message grips no one. Good beachhead (CampusDesk): **private engineering colleges, 2,000–5,000 students** — same problem, same season (June admissions), one region to travel, **they talk to each other so one win sells the next**.
- **Test:** do the customers know each other, and share the same problem at the same time of year? Feels like giving up revenue; it is the opposite.

### C5. Positioning statement (Geoffrey Moore template)
- "**For** [admissions offices in private engineering colleges] **who** [lose student queries across email/phone/WhatsApp], **[product] is a** [helpdesk built for colleges] **that** [answers every query from one screen]. **Unlike** [a shared inbox], **we** [come with fee/hostel/exam workflows ready to use]."
- **Test:** could a competitor sign the same sentence? If yes, sharpen the **"for"** and the **"unlike."** It is for the team, not an advert.

### C6. Three routes to market — the price picks the route
| Route | Like | Buyer | Example |
|---|---|---|---|
| Product-led (PLG) | self-service counter | user tries then pays | Slack, Zoom, Figma |
| Sales-led | waiter at your table | committee after demos + contract | Salesforce |
| Partner-led | food-delivery app | reseller the buyer trusts | Microsoft resellers |
- **The exam sum:** a salesperson costs ₹12L/yr and must bring ~**3× cost = ₹36 lakh**. ₹24,000/yr deals → 150 deals/yr = 3/week → **impossible → self-serve**. ₹6 lakh/yr deals → 6 deals/yr → **sales-led makes sense**. (Rule of thumb, not law.)

### C7. What to charge for — the value metric
| Model | Analogy | Examples |
|---|---|---|
| Per seat | **gym membership** (pay whether you turn up or not) | Slack, Figma |
| Per use | **electricity meter** (pay what you consume) | AWS, Twilio |
| Per outcome | **tailor paid on fit** (pay when the job is done) | Intercom Fin $0.99/resolved chat |
| Hybrid | mobile plan (floor + usage) | base + per-ticket; most common in 2026 surveys |
- **Two tests of a good value metric:** (1) the bill grows only when the customer's value grows; (2) the customer can **predict** it. **The thing you count shapes customer behaviour** (per-seat → shared logins).

### C8. Three ways to set a price + the value ladder
- ✗ **Cost-plus** (cost + margin — blind to value; software marginal cost ≈ 0) · ✗ **Competitor-based** (copy their mistakes, start price wars) · ✓ **Value-based** (a fair share of the customer's gain — the one to aim for).
- **Ladder: cost = FLOOR, competitor = REFERENCE, value = CEILING.** Charge ~a tenth to a third of value; customers should keep 3–5× what they pay. CampusDesk: cost to serve ₹400/mo; small college's value ₹25,000/mo (500 tickets × ₹50 saved); price ≈ one tenth → ₹2,500 → avg ₹2,000/mo.

### C9. Tiers and fences
- Starter ₹1,000 (email+chat, one inbox) / Growth ₹3,000 (WhatsApp, reports, SLA alerts) / Campus ₹8,000 (SSO, audit log, named CSM) + ₹4/ticket on all tiers.
- Each tier = a **different customer, not a different wallet**; big-customer-only needs (SSO, audit, admin) go on top; keep 3–4 tiers. **Good fence** = the bigger customer truly needs it and the smaller doesn't miss it; **bad fence** = removing something everyone needs. The metric sets how the bill grows; **tiers set who gets which features**.

### C10. Does a free plan pay? (freemium break-even)
- **Formula: break-even conversion = cost of free user ÷ (paid price + cost of free user).** CampusDesk: ₹50 ÷ (₹2,500 + ₹50) ≈ **2 in 100**. At 4% convert → +₹52,000; 2% → +₹1,000 (barely); 1% → −₹24,500 (in 1,000 sign-ups).
- Analogy: **free samples at a sweet shop** — works only if enough tasters buy a box. Place the limit where value starts (**Zoom: 40 minutes** — the cap arrives exactly when the meeting is proving useful); for SaaS, **usage caps (tickets/month) beat feature caps**.

### C11. Finding the price — Van Westendorp PSM (4 questions)
1. At what price would you doubt the quality (**too cheap**)? 2. At what price is it a good deal (**bargain**)? 3. At what price would you think hard (**expensive**)? 4. At what price would you not consider it (**too expensive**)? → **Workable range = between answers 2 and 3.** Ask **ten real buyers, not a hundred friends**; then A/B test two prices on the pricing page — what people SAY ≠ what they DO.

### C12. Unit economics — three numbers
- **LTV = monthly bill × margin ÷ monthly churn** (₹2,000 × 80% ÷ 2% = ₹1,600/mo over 50 months = **₹80,000**; average stay = 1 ÷ churn). **CAC** = spend ÷ new customers (₹20,000). **LTV:CAC ≥ 3:1** (CampusDesk 4:1). **Payback = CAC ÷ monthly margin = 12.5 months; aim inside 12–18.**
- **Churn doubles → LTV halves** (2%/mo → ₹80,000 @ 4:1 "grow"; 4%/mo → ₹40,000 @ 2:1 "**fix first**"). Same product, same price, same CAC — a bucket with a bigger hole. Surprise bills are a common cause of leaving → **pricing and churn are linked**.

### C13. Launch strategy
- **Three stages:** 10 friendly colleges (*does it work?* — move at 8/10 weekly) → 100 colleges (*will they pay this price?* — move at 20 paying) → everyone (*can we repeat it?* — keep payback <13 months). Skipping to full opening = learning all three answers in public.
- **Launch sizing:** Big = new product or **new way of charging** (full campaign, sales & support trained first) · Medium = major feature (email/blog/in-app tour) · Small = release notes. Shout everything → customers stop listening. **A change in how you charge is always a big launch, even with no code change.**
- **One-page launch plan (4 boxes, owners):** 6 weeks before — lock message (Product); 2 weeks before — people ready (Sales/Support; **most launches fail in box 2** — support hears last and support is who customers call); launch day — page live, email, demo (Marketing); 4 weeks after — read numbers vs targets, fix top 3 objections (Product).
- **Pick metrics BEFORE launch** ("targets set afterwards always look met"): W1 activation (50 sign-ups, 30 answered a ticket); M1 conversion (4/100 upgrade vs 2 break-even); Q1 churn <2%/mo, payback <13 months. Sign-ups alone flatter.

### C14. Price changes — "a price change is a launch too"
- 1. **Give notice** (60–90 days, in writing, dated). 2. **Protect existing deals** (grandfather old price for a set time). 3. **Show what is new** (tie the rise to value added). 4. **Keep the bill predictable** (count something the customer can see and control).
- Well-behaved: Freshdesk 2026 — first rise in 5 years, +12–27% on the same per-agent model, little drama. Disastrous: Unity (see Case 7) — unpredictable and retroactive.

## 1D · Measuring & Optimising a Product

### D1. The 2×2 measurement matrix (Rohrer/NNg) — say vs do, words vs numbers
| | **Quantitative** (numbers, many people) | **Qualitative** (words, few people) |
|---|---|---|
| **Attitudinal (SAY)** | How many *feel* this way — surveys, **NPS**, CSAT, star ratings | Why do they *feel* this way — interviews, focus groups, review comments |
| **Behavioural (DO)** | How many *do* this — analytics, funnels, cohorts, **A/B tests** | Why do they *do* it — **usability tests**, field visits, session recordings |
- **Say vs do:** people are polite, guess their future badly, and **the leavers are silent** (surveys only reach stayers). When they disagree, **trust what people do — then ask why.** (Gym: January promises vs entry-gate log.)
- Numbers answer *how many/how much*; words answer *why*. **No single box is enough.** PrepPal's missing box was qualitative-behavioural: nobody ever watched anyone leave.
- **Golden rule: start with the QUESTION, then pick the measurement** — never the reverse.
- Other named measures: **CSAT** (share rating 4–5/5) · **CES** — "how easy was it?" 1–7 (Dixon et al., HBR 2010; best for friction/support) · task success rate · time on task · **DAU÷MAU stickiness** · themes from comments. Match survey to decision: relationship NPS (quarterly, overall) vs transactional NPS (after a touchpoint) vs CSAT (one interaction) vs CES (effort).

### D2. NPS (Reichheld, HBR Dec 2003)
- **Question:** "How likely are you to recommend us?" 0–10. **Bands:** promoters 9–10 · **passives 7–8 (count for nothing in the numerator, stay in the denominator)** · detractors 0–6 (6 *feels* above average but counts against you).
- **Formula: NPS = % promoters − % detractors.** Range **−100 to +100**, a whole number, never a percentage. Example: 50/30/20 → +30. Two classic mistakes: averaging the 0–10 scores; excluding passives from the total.
- **Margin of error: 100 answers → ±≈15 points (95% confidence); 400 → ±8; 1,600 → ±4; 50 → ±≈19.** +30 to +36 on 100 answers is chance. Always show n, watch the trend, don't compare across countries/industries.
- **Six limits:** attitudinal (intention, not behaviour) · gives no reason (need the follow-up) · **leavers missing** (flatters you) · same score, different mix (50P+20D = 30P+70P+0D = +30) · hard to compare · the growth claim is **disputed (Keiningham et al., Journal of Marketing 2007 — no better than other satisfaction measures)**.
- **Use it well:** always ask "what is the main reason for your score?" (comments > number); **split it** (PrepPal: free +10 vs paying +50 — the +18 total hides a 40-point gap and 4× the answers come from free users); trend not one reading; **close the loop — call detractors within 2 days**; verify promoters actually stay longer; **never tie bonuses to it**. Verdict: **a thermometer, not a diagnosis, not a target.**

### D3. A/B testing
- **Definition:** A = control, B = treatment, random coin toss **at the same time**, compare **one number decided in advance**. Randomisation is what lets you claim **causation** — "before/after" confounds season, campaigns, price changes.
- Vocabulary: randomisation unit (user; **account in B2B** so colleagues see the same thing) · primary metric / OEC · guardrail · MDE (minimum detectable effect) · power (standard **80% at 5% significance**).
- **The plan, written BEFORE starting:** 1. hypothesis "If we change X, then Y goes up, because Z" · 2. one main number · 3. guardrails (what must NOT get worse) · 4. size and length fixed in advance.
- **Sample size rule: users per group ≈ 16 × p(1−p) ÷ d²** (p = today's rate, d = the lift you care about; 80% power, 5% significance). p=10%: detect 10→12% ≈ **3,600/group**; 10→11% ≈ **14,400**; 10→10.5% ≈ **57,600**. **Halve the effect → 4× the users.** Small traffic → test bold changes.
- **p-value intuition:** same 1-pt lift, 15,000/group → p=0.005 (real); 1,500/group → p=0.37 (**"cannot tell" ≠ "no effect"**). Need **statistical AND practical** significance: decide the smallest lift worth having before starting.
- **Four traps:** **Peeking** — every early look gives luck another chance: false-win rate 5% → **≈14% at 5 looks, ≈19% at 10, ≈25% at 20** (Armitage et al. 1969). Fix: fixed size and end date, decide ONCE. **SRM** (sample ratio mismatch: planned 50/50, got 10,300/9,700, chi-square ≈18) → assignment is broken, fix the bug, don't read the result. **Novelty effect** → run full weeks, check new users separately. **Wrong winner** — main number up, guardrail down (sign-ups ↑, 7-day retention 40%→37%) → don't ship; find out why.
- **When NOT to A/B test:** too few users · big one-way decisions (pricing model, rebrand — can't show half the market) · slow effects (6-month effect missed by a 2-week test) · unfair/unsafe to split. A/B picks the better of two options you already have; it never tells you WHY and never invents the option.
- Other experiment types: A/A (sanity check) · multivariate (needs far more traffic) · **staged rollout/canary** · **holdout** (keep 5% on old for months) · feature flag · account-level (B2B).
- **Microsoft (Kohavi): ~⅓ of tested ideas improve the metric, ⅓ no difference, ⅓ make it worse — and experts can't pick the winners** (Bing headline idea ranked near the bottom → **+12% revenue ≈ $100M+/yr**). Ship untested and ~2 of 3 changes aren't helping, and you don't know which.

### D4. Order of optimisation: RETENTION → CONVERSION → ACQUISITION
- Buckets: acquisition = the **tap**, conversion = the **funnel**, retention = the **hole**. **Mend the hole → widen the funnel → open the tap.**
- **Why:** (1) a leaky product wastes every rupee — you re-pay for each user; (2) **retention tells you who to convert** — until users stay you don't know who your real customer is; (3) gains multiply downstream; (4) acquisition is the dearest lever — ads cost money every month, a retention fix is paid for once.
- **Worked numbers (₹1 lakh ads → 1,000 sign-ups, ₹200/mo plan):** today 10% convert, 10% churn → ₹2 lakh return (2×). Fix retention to 5% churn → ₹4 lakh (4×). Then conversion to 15% → ₹6 lakh (6×). **Same spend, 3× the return — only now spend more on ads.**
- **AARRR** (McClure 2007): Acquisition, Activation, Retention, Referral, Revenue. CAC = ₹1L ÷ 100 = ₹1,000; LTV = ₹200 ÷ 10% = ₹2,000 (strictly margin, simplified here).
- **First question of any product: does the retention curve go FLAT?** Flat = a core found lasting value → work conversion/acquisition. Falling to zero = fix the product before spending on anything else. Two products can both lose 60/100 in week 1 — only the later weeks tell them apart.
- "Retention" differs by business: consumer = monthly churn / active-30d · B2B SaaS = logo churn & **NRR** · e-commerce = repeat purchase in 90 days · internal tool = weekly active ÷ eligible staff.

### D5. Why qualitative testing matters — the 5-user rule
- **PrepPal story:** 60/100 leave at payment → two A/B tests on button colour/wording → **no difference** → watched 5 students buy: **4 stopped at "It wants a card. I only use UPI"** → added UPI → A/B-tested the fix. The tests failed because they answered the **wrong question**; one afternoon of watching found the right one. **Numbers say WHAT; people say WHY.**
- **Nielsen's rule:** with n users you find **1 − (1 − L)ⁿ** of problems, L ≈ 31% per user → 5 users ≈ **85%** (10 → 98%). Each extra user mostly repeats the last. Real advice: **three rounds of five — test, fix, test again** — not one round of fifteen. Limits: applies to similar users on similar tasks; five users find problems, **never give percentages or demand numbers**.
- **The recipe:** one task ("buy the monthly plan", not "tell me what you think") · 5 real users (not colleagues) · **watch, don't help** ("what would you expect?" when they ask) · note where they stop · **a problem seen in 3 of 5 sessions is worth fixing** · fix, re-test, then measure with an A/B test.
- Methods menu: usability test · depth interview (**ask about the last time, never the future — the past is evidence, the future is politeness**) · contextual inquiry (finds the invented workaround — a feature request in disguise) · diary study · session replay.

### D6. Exploratory analytics — funnels, cohorts, segments, paths
- Two jobs: **exploratory** finds the question (open mind; output = hunches; risk: look long enough and you'll always find something); **confirmatory** tests the answer (one hunch, plan written first). **A pattern found by exploring is a hypothesis, not a finding.** Detective: clues at the scene, one theory in court.
- **Funnel = WHERE** (PrepPal: 1,000 installs → 800 sign-up → 320 first quiz → 240 trial → 120 pay; biggest leak sign-up→quiz = 480 lost → an **onboarding** problem, not pricing). **Cohort = WHEN** (group by join month; read across a row — most loss in week 1, row goes flat; read down a column — Sept week-1 jumps 40→55 after the onboarding launch; a single average would have hidden it; season may confound — a strong hint, not proof). **Segment = WHO** ("the average user" does not exist). **Path = WHAT NEXT** (real routes, not designed ones). Every lens works by breaking the average apart.
- **Correlation trap:** users who finish 3 quizzes in week 1 are 4× as likely to stay (60/100 vs 15/100) — but keen students do both (correlation ≠ causation). Honest next step: **A/B test a nudge toward the third quiz**. (The famous "aha moment" tale: Facebook's 7 friends in 10 days.)
- Vocabulary: event (one recorded action) · property (plan=free) · stickiness DAU÷MAU · RFM. **If the event was never recorded, no analysis can recover it — instrumentation is a product decision.**
- The loop: **spot it (analytics) → understand it (qualitative) → prove the fix (A/B) → check the mood (survey)** — repeat.

## 1E · Design Thinking, Design Sprint & UX

### E1. Design thinking + the three lenses
- **Plain English:** start with a person's problem, not a plan; learn by making something rough and watching, not by arguing. The difference from the usual way is **not effort — it is ORDER**: the expensive commitment moves to the end, after the evidence. (Tailor A: measurements, disappears a month, finished shirt — cloth already cut. Tailor B: rough cloth pinned in 10 minutes, chalk marks, fixed while you stand there — careful **early, when change is free**.)
- **Three lenses (IDEO) — every idea must pass all three:** **Desirable** (do people want it? — found by watching/testing; the test everyone skips) · **Feasible** (can we build it? — engineering) · **Viable** (does the business work? — maths). **Most failed products pass 2 and 3 and fail 1.**
- **Cagan's four risks** (*Inspired*): value · **usability** · feasibility · viability — desirability split in two because they fail and get fixed differently.
- Team A (built 8 weeks, launched, nobody uses it, nobody knows which part was wrong) vs Team B (5 days, built nothing, showed a fake to 5 people, dropped it Friday — ahead six months later): **Team B bought the same answer for one-fifth of the money.** Shipping is not the same as learning.

### E2. Five stages + honest version + double diamond
- Watch (Empathise) → Define → Ideas (Ideate) → Fake it (Prototype) → Test.
- **Honest version:** you keep going *backwards* — testing usually sends you to step 1; steps 1 & 3 **diverge**, steps 2 & 5 **converge** (never mix both in one meeting); the output is usually a **better question**, not an answer; **3 loops beat 1 perfect pass**.
- **Double Diamond** (Design Council 2005): diverge→converge on the problem, then on the solution. Most teams do half a diamond — converge on a solution without ever diverging on the problem. A sprint = two diamonds squeezed into one week.

### E3. Stage 1 — Watch (Empathise)
- What people SAY is polite and shaped by your question; what people DO is exact. **"People can't tell you what they want; they can't hide what they do."**
- Canteen: ask "is the queue a problem?" → "it's okay." Stand there at 1 pm → a friend holds a place, people eat at 2:30, skip lunch. **The invented workaround IS the answer** — a feature request in disguise.
- Methods: contextual inquiry (sit beside, think aloud) · shadowing · depth interview (**"Tell me about the last time you did this" — then keep quiet. The past is evidence; the future is politeness**) · diary study · session replay/analytics (where, never why).
- Trap: rating questions ("how useful, 1–5?") turn a guess into a number that looks like data.

### E4. Stage 2 — Define (POV + HMW)
- **POV: [Who] needs [what] because [the surprising thing you saw].** Weak: "Students need a better canteen app." Good: "A hostel student needs to know the real queue length, because he skips lunch on days he has a 1:30 class." **The "because" is the whole value** — no surprise in the sentence → go back to watching.
- **How Might We:** too big ("improve the student experience" — 500 answers = useless) · just right ("show a queue length a student will believe") · too small ("add a countdown timer" — **an answer hiding behind a question mark**). A badly framed problem cannot be rescued by good ideas.

### E5. Stage 3 — Ideate
- Ask for **20, not 1** (good ideas live near #15); never judge while making; **work alone first** (group brainstorming underperforms: production blocking, anchoring on the first idea, evaluation apprehension — **meetings are good for choosing, bad for producing**); steal/remix from elsewhere; draw, don't write.

### E6. Stage 4 — Prototype (fidelity ladder) + Goldilocks rule
| Fidelity | Time | Answers / can't answer |
|---|---|---|
| Sketch | 10 min | understandable? / anything about use |
| Paper prototype | 1 hour | flow makes sense? / feel, speed |
| Clickable mock-up | 1 day | can they finish a task, where lost? / real data |
| Wizard of Oz | 1–2 days | would they value the outcome? / buildability |
| Live for 1% | weeks | behaviour at scale / — (costs most) |
- **Goldilocks rule: real enough that people react normally — no better.** A pretty prototype makes the team fall in love and the user too polite to criticise. Pick the **cheapest row that answers your question**; most teams pick two rows too high. *"A prototype is an argument you plan to lose cheaply."*

### E7. Stage 5 — Test
- **Five users ≈ 85% of usability problems** (Nielsen & Landauer). Enough to find problems; **never enough for demand, price or market size** — those need numbers. Different user types → five of each.
- **Golden rule: watch, do not help.** When they ask "what do I click?" reply **"what would you expect?"** The second you explain, you destroyed the thing you came to measure.
- Teams that test late test to prove they were right; teams that test early test to find out.

### E8. The Design Sprint (Jake Knapp, *Sprint*, 2016)
- **"Five days. One room. One big question answered — before you build anything."** NOT an agile sprint (2 weeks for *building*) — a 1-week event for **deciding**. Not a brainstorm, not a hackathon. It makes you faster at **finding out whether to build**, not at building.
- **Cast (≤7):** the **Decider** (the one who can say yes/no — must be present Mon + Wed minimum; without them it's a recommendation nobody follows) · the **Facilitator** (runs clock and method, neutral, **cannot be the Decider**; usually the PM) · five others: designer, engineer, customer-facing, numbers, and **a "troublemaker" invited on purpose**.
- **Three rules:** no phones/laptops (one shared screen); a visible timer; **the Decider decides** — the group never needs consensus (rule 3 fails most; consensus is what makes decisions take 3 weeks).
- **Day by day (each day ends with something real):**
  - **Mon — Map:** long-term goal (deliberately optimistic), 3 sprint questions (deliberately pessimistic — the scariest one wins), a 5–15-step word-and-arrow map, expert interviews → How-Might-We notes, then **pick ONE target: the riskiest moment you can actually change — not the easiest to draw. The Decider picks.** (MediQueue target: the attendant during the wait — not booking, which works, and not the consultation, which the app can't control.)
  - **Tue — Sketch:** morning lightning demos (3 good solutions each from any industry — **remix, don't copy**); afternoon **alone in silence**: notes 20 min → ideas 20 min → **Crazy 8s** (8 boxes, 1 min each) → 3-panel **solution sketch, anonymous, self-explanatory** (so the idea is judged, not the person, and the best speaker doesn't win).
  - **Wed — Decide:** art museum (silence) → heat-map dots → 3-min speed critique → straw poll (**advice, not a decision**) → **supervote: the Decider votes — that is the decision**. Two strong ideas → a "rumble": fake both, test head-to-head Friday. Afternoon: a **10–15-box comic-strip storyboard** (box 1 = how the user arrives; real words, not "text here"; if a box is missing it doesn't get built). Test: could a stranger build the fake from it without asking a question?
  - **Thu — Prototype:** **a film set, not a building; a façade, not a product.** It only has to survive one user for 15 minutes; it is disposable; only what the storyboard shows exists. Roles: makers (2+), **stitcher** (appointed in the morning), writer (**real words — lorem ipsum ruins the test**), collector, interviewer (builds nothing — writes Friday's script so they don't defend the prototype). **3 pm trial run, never skip — it always breaks** (an hour Thursday vs the whole week Friday).
  - **Fri — Test:** 5 users, one at a time, **the whole team watches together** (nobody argues with a room that just watched the same user fail three times; a report takes two weeks to be believed). Five-act interview: welcome (say you did not build it, even if you did) → context → introduce ("some parts won't work; think aloud") → tasks, then silence → debrief. Everyone fills a grid (user × screen, green/red); **patterns = anything 3+ users did**.
- **Three outcomes, all good news:** failed completely = efficient failure, saved 6 months; mostly worked = the common result, you know exactly what to redo; worked beautifully = the rare one everyone plans for.

### E9. Sprint economics (MediQueue numbers — memorise the shape)
- **Build one idea: 8 wks × 5 people = 200 person-days × ₹8,000 = ₹16 lakh** — paid whether or not anyone wants it. **Sprint: 5 days × 7 people = 35 person-days × ₹8,000 + ₹20,000 incentives ≈ ₹3 lakh** — under one-fifth of a build.
- Hit rate: only ~**1 idea in 3** works. Three ideas: blind build ₹48L (₹32L wasted) vs sprint-first ₹41L → **₹7L saved**. **Break-even: the sprint only needs to kill a loser ~18.75% of the time (₹3L ÷ ₹16L) — under 1 in 5 — against a 2-in-3 failure rate.** The non-money saving: **200 person-days back on the roadmap**, and the answer in 1 week instead of 8.

### E10. When a sprint is the WRONG tool
- Questions about **populations, demand at scale or price** — "will more people subscribe at ₹99 than ₹149?" — need experiments with real numbers. **Five people give depth (why), never numbers (how many).** No direction at all → Foundation Sprint (Knapp & Zeratsky, *Click*, 2025 — 2 days, settles who/what/why-us); specific solution to test before building → Design Sprint; price/demand → neither. A sprint can also kill a GOOD idea — honest limit. (Design Sprint 2.0 often runs 4 days; remote sprints work with a stricter facilitator.)

### E11. Olsen's two models (where UX sits)
- **Product-Market Fit pyramid (bottom-up):** target customer → underserved needs → value proposition → feature set → **UX**. Layers 1–2 are the market (you discover them); 3–5 are your product (you choose). **UX is the only layer the user ever meets** — nobody sees your strategy, they see a screen. But UX **cannot rescue a weak layer below**: a beautiful app for a feature nobody needs is a well-painted signpost to the wrong place.
- **UX iceberg (4 layers, fix top-down):** 1 **Conceptual design** (what is this? can a new user say in 5 seconds? — **the PM owns this layer**) → 2 Information architecture (where things live, what they're called) → 3 Interaction design (what happens when I tap; errors and waiting) → 4 Visual design (the look). **You cannot fix a layer-1 problem with layer-4 work.** Most "make it look better" requests are layer 1 or 2 wearing a layer-4 costume.

### E12. What makes UX good — honeycomb + the classic confusion
- Morville's 7: **Useful · Usable · Desirable · Findable · Accessible · Credible · Valuable.**
- **Useful vs usable:** useless-but-easy **fails quietly** (task done, never return); useful-but-hard **fails loudly** (complaints, abandonment). **Research fixes the first; design fixes the second** — mixing them up wastes months. Accessibility is robustness, not a minority concern (weak-eyesight design works in sunlight).

### E13. Nielsen's 10 usability heuristics (1994 — still the standard)
1 Visibility of system status · 2 Match between system and the real world · 3 User control and freedom · 4 Consistency and standards · 5 Error prevention · 6 Recognition rather than recall · 7 Flexibility and efficiency of use · 8 Aesthetic and minimalist design · 9 Help users recognise, diagnose and recover from errors · 10 Help and documentation.
- **Use (heuristic evaluation):** 3–4 people walk the same screens against the list **separately**, then compare — one afternoon, zero users, clears the obvious problems **before spending 5 real users**.

### E14. Gestalt principles ("your layout makes promises whether you meant it to or not")
- **Proximity** — close things look grouped; **strongest rule, beats colour, size, even labels** (the label closer to the box below = people fill the wrong field). **Similarity** — same look implies same behaviour (a styled notice that looks like a button gets tapped). **Common region** — one box = one group, overrides proximity. **Connectedness** — joined by a line = related; **the strongest grouping of all** (progress bars, steppers). **Closure** (eye completes shapes) · **Continuity** (eye follows lines — broken edges read as errors) · **Figure & ground** (dim the backdrop behind a modal) · **Common fate** (things that move together group — basis of animation) · **Prägnanz** — the eye picks the simplest reading; **make the easiest meaning the correct one**.
- **2-second test:** look 2 seconds, look away, say what it's for. Wrong answer → no feature list will save it.

### E15. Composition + responsive
- Five composition rules: **hierarchy** (squint test — whatever survives the blur IS the hierarchy), **alignment** (count left edges; fewer is better), **contrast** (WCAG **4.5:1** normal text, **3:1** large), **consistency** (count button styles), **white space** (delete 20% — did you lose anything?). Precise critique beats "cluttered": *"no clear hierarchy, and these four items are grouped by proximity although only two are related."*
- Responsive (Marcotte 2010): fluid grid + flexible media + media queries; ~60% of traffic is mobile → **mobile-first** (design small first — it forces the hierarchy decision); container queries move responsiveness from page to component; breakpoints come from **where your content breaks**, not a device list.

### E16. PM checklist before approving a screen
1. Can I tap it? (targets **≥44×44 pt / 48×48 dp**) 2. Does text fit at **320 px**? 3. One hand? 4. Readable outdoors? 5. Useful before images load (3G)? 6. **All the states: empty, loading, error, offline — and the longest real name in your database.** Point 6 is the one everyone forgets: reviews approve the happy path; the other states get improvised by a developer at 11 pm.

## 1F · AI-Driven Product Management

### F1. The mindset shift + three kinds of AI
- Same engineering skills, five new questions: should we build it (and for whom)? is it right *often enough*? same input → different output, now what? **shipped = start of measuring**; what does each use cost and what's the risk? **"It passed the test once" is no longer proof** — output is probabilistic.
- **Predictive ML** (a function you train — routing, churn, fraud) · **Generative/LLM** (an API you can't unit-test with one assert — predicts next token, knows only training data + context, probabilistic) · **Agentic** (that API **with write access to your systems** — every tool it can call is an action you must govern). Autonomy raises value AND risk.

### F2. Where AI shines / breaks (each weakness → a requirement)
- Shines: summarising/clustering unstructured text, first drafts, format/audience translation, pattern-finding at volume.
- Breaks: **hallucination** (fluent, confident, wrong — "a function that returns a plausible value instead of throwing an exception; it sails through code review") → **grounding/verification**; **non-determinism** → **eval suites**; **stale knowledge** → **retrieval**; **cost/latency scale with usage** → **unit economics**. Temperature reduces variation, does not remove it; model updates change behaviour.

### F3. The adoption ladder (climb only as far as needed)
1. **Prompting** (hours — always start here) → 2. **Retrieval / RAG** (days–weeks; grounds answers in your own documents — "a database lookup") → 3. **Fine-tuning** (weeks; consistent tone/format) → 4. **Custom model** (months + budget; rarely right). Most enterprise cases are solved at step 1 or 2. If the capability is a commodity, **buy** a vendor product. Trap: jumping to fine-tuning when retrieval would keep answers current and traceable without retraining.

### F4. Prompt anatomy + the rule
- Role ("you are a product analyst") + task + constraints ("at most 8 themes") + required evidence (**verbatim quotes + counts** — makes output auditable, like logging makes code debuggable) + permission to say "unclear".
- **AI drafts, the PM decides**; human check proportional to risk; never put client data into non-approved tools. AI output = hypotheses to test, not conclusions.

### F5. AI across the lifecycle (with the check at each stage)
- **Discover** (cluster tickets/reviews — check: trace each theme to real quotes; **frequency ≠ severity** — 200 password resets can bury 1 privacy breach) · **Define** (stories, GWT, red-team — check: the why and trade-offs stay yours) · **Prototype** (vibe-code in hours — check: for learning, not production code) · **Launch** (release notes/FAQ from one brief — check: same approvals as human copy) · **Learn** (plain-language analytics — check: AI's metric explanation is a hypothesis; verify the query).

### F6. Fit + the 90% test
- **Good fit:** high-volume, repetitive, language-heavy; "good enough" still creates value; errors cheap to catch/reverse; data exists to ground it. **Poor fit:** every answer must be exactly right; errors costly/hidden/irreversible; a rule or form would do; no way to tell if output is correct.
- **The 90% test: "if this were 90% accurate, would customers still be better off — and what happens to the other 10%?"** The 10% landing on customers with no safety net is the failure mode (Zillow).

### F7. The autonomy–risk ladder (the core design decision)
1. **LOW — Suggest:** AI proposes, human chooses. 2. **MEDIUM — Review:** AI acts, human approves before it lands. 3. **HIGHER — Act & monitor:** AI acts within limits, humans audit samples. 4. **HIGHEST — Human decides:** AI informs only; decision and accountability human (credit, hiring, vulnerable customers).
- **The cost of being wrong sets the autonomy level.** Treat autonomy like a feature flag: canary to 5%, watch metrics, widen; keep the kill switch; **launch one notch to the left of where you want to end up** — earn autonomy with evidence. Trap: starting at max autonomy because it promises the biggest efficiency win.

### F8. Evals = unit tests for AI
- **Golden dataset** = test fixtures: real inputs with **expert-approved answers**, edge cases included (written by client domain experts — an SOW/contract question). Includes refusal cases ("reset my manager's password" → REFUSE).
- **Offline evals** = regression suite run on every release/prompt/model change. **Online tests** = canary on a small slice. **Monitor** = production sampling feeding failures back.
- **Release gate:** `assert score(bot, golden) ≥ 0.95` — the PM sets the bar. Outputs are **scored** (exact match / rubric / model-as-judge), not byte-compared. Trap: single happy-path tests.

### F9. Four metric layers (not just usage)
- **Model quality** ("is it right?" — golden-set accuracy, grounding, refusals) · **User outcome** ("did it help?" — resolution rate, task time, repeats) · **Trust** ("do people rely on it?" — CSAT, escalations, **draft edits: if 80% of drafts get rewritten, no time was saved**) · **Business** ("is it worth it?" — cost per resolved task, complaints).
- **"2 million chats handled" is the AI version of lines of code — a vanity metric. Pair every efficiency metric with a quality guardrail** (Klarna: volume and speed were not quality).

### F10. Cost per use
- **Cost per task = model calls × tokens × price + retrieval + monitoring + human review.** Worked example: ₹1.50 model + ₹0.50 retrieval/logging + ₹4.00 human review (10% × ₹40) = **₹6.00 per chat; at 60% resolution = ₹10.00 per RESOLVED chat** vs human agent ₹50. **Always divide by the resolution rate** — quoting ₹6 vs ₹50 is the trap. Model for volume spikes; use the smallest model that passes evals; cache/batch.

### F11. The fixed-price AI RFP (the exam scenario)
- Client: "fixed price, 12 weeks, 90% of queries resolved by AI. It's just ChatGPT, right?" **Correct response: counter-propose** — an 8-week pilot on the top-20 query types, human handoff, phase 2 priced on measured results; SOW essentials: **acceptance = score on an agreed golden dataset; client owns/co-owns it; a change clause for model-provider updates; human handoff always available**. Decline (with reasons in writing) if the client won't move off the 90% guarantee. **A fixed-price, fixed-accuracy promise on a probabilistic system = the Klarna trap with your margin on the line.**

### F12. Responsible AI — six risks + regulation + checklist
- **Six risks you own:** accuracy · bias/fairness · privacy · security (prompt injection, leakage) · explainability · accountability ("who owns the outcome when AI is wrong?").
- **EU AI Act timeline:** Feb 2025 prohibitions apply · Aug 2025 general-purpose model duties · Jul 2026 Omnibus in force, high-risk rules **delayed** · **2 Dec 2027 high-risk duties apply — including credit scoring and hiring** (a delay is not an exemption). **India:** DPDP Act 2023 covers personal data in prompts/logs/training; RBI/SEBI/IRDAI add sector rules.
- **Pre-launch checklist (add to DoD):** risk tier agreed with legal ✓ answers grounded in approved sources ✓ golden dataset passes thresholds ✓ outcomes tested across customer groups ✓ clear route to a human, always ✓ customers told they're talking to AI ✓ prompt-injection and data-leak tests done ✓ monitoring, owner, kill switch in place.

### F13. AI Feature Canvas (8 boxes)
1 Problem (whose pain, how often) · 2 Why AI (why not a rule/form) · 3 Autonomy (suggest/review/act/inform) · 4 Data (what grounds it, is it allowed) · 5 Success (**ONE outcome metric + ONE guardrail**) · 6 Top risk (worst thing it could say/do) · 7 Guardrail (how you prevent/catch it) · 8 **Kill criterion — specific** ("accuracy <95% on golden set, or escalations +10% during pilot → stop"). Trap: vague kill criteria.

### F14. Ship / Pilot / Stop (rapid-fire)
- **Ship** when human review is in the loop and risk is low (AI unit tests reviewed before merge — track how many get rewritten).
- **Pilot-then-ship** with consent + human review + clear time saving (call recordings → CRM notes; check the client data policy first).
- **STOP** for the Air Canada pattern (deciding refunds without checking the order system) and the Amazon pattern (auto-rejecting applicants on biased history) — **even when the client pays and asks**; push back in writing, propose the human-decides design, escalate.
- Five takeaways: AI drafts, you decide · problem first, run the 90% test · evals are your unit tests · **autonomy is earned** · **you own every output, legally and reputationally**.

## 1G · Pricing, Revenue & Financial Models

### G1. The opening puzzle + price leverage
- Product A ₹2,000/mo, 80% margin, 4% churn → 25 months → **LTV ₹40,000**. Product B ₹1,500/mo, 80% margin, 1.5% churn → ~67 months → **LTV ≈ ₹80,000**. **B is worth twice as much: a lower price that keeps customers beats a higher price that loses them. Price and churn are decided together.**
- **Price leverage:** ₹100 revenue, ₹40 variable, ₹40 fixed → ₹20 profit. Sell 10% more → +30% profit (variable cost comes with volume). **Charge 10% more → +50% profit (no new cost — every extra rupee is profit).** A small price mistake is a big profit mistake. (Flips for an early-stage company where CAC dominates — re-run the sensitivity.)

### G2. Value-based pricing (the ladder)
- Cost-plus ✗ · competitor-copy ✗ · **value-based ✓**. **Cost = FLOOR, competitor = REFERENCE, value = CEILING.** Charge ~20–30% of value; the customer should keep 3–5× what they pay. CampusDesk: floor ₹6,000 (cost to serve) · rival ₹30,000 · value ₹1,00,000 (2 staff freed ≈ 400 hrs/yr) → zone ₹20–30k → **₹24,000/yr** (under the rival, 4× the floor).

### G3. What to charge for + tiers
- Seat (gym) / usage (meter) / outcome (taxi-on-arrival) / hybrid (floor + usage — most common now). **Good-metric test: the bill rises only when the customer gets more value — and they can predict it.** Per-seat undercharges your best customers (Medium college pays 4% of value) and overcharges small ones (16% — they leave or share logins). Hybrid: 8.5–12% of value for everyone **and 21% more revenue than per-seat**.
- Tiers (Starter/Growth/"MOST POPULAR"/Enterprise) = different customers, not different wallets; the expensive tier **anchors** the middle one; fences = things only big customers truly need (SSO, audit log, named CSM).

### G4. Freemium break-even (formula)
- **Break-even conversion = cost of free user ÷ (paid price + cost of free user)** = ₹50 ÷ ₹2,550 ≈ **2%.** 4% converts → +₹52,000; 1% → −₹24,500 (per 1,000 sign-ups). Never go free before knowing your number. Place the cap where value starts (Zoom's 40 minutes).

### G5. Price presentation (polish, not rescue)
- Anchor (₹60k tier beside ₹24k) · annual discount (2 months free — improves cash flow too) · charm pricing (₹999) · price-per-day (₹66/day vs ₹24,000/yr — shrink the unit). **None of these rescues a price far from value.**

### G6. Revenue models (eight) + recurring vs one-time
- Subscription (Netflix, Zoho) · usage (AWS, Twilio) · **transaction fee (Razorpay, Zerodha)** · freemium (Spotify) · advertising (YouTube) · licence+AMC (Tally) · marketplace (Swiggy) · **outcome** (AI per resolution). The model follows how the customer gets value; most products mix two or three — know which one pays the bills.
- One-time = **a bucket of water** (every month starts at zero). Recurring = **a tap left running** — but the tap leaks: **churn** (customers leaving) and **contraction** (spending less). A recurring business lives or dies by its leak rate.

### G7. MRR / ARR / ARPA / bookings vs revenue
- **MRR** = recurring revenue billed this month (300 colleges × ₹2,000 = ₹6L). **ARR = MRR × 12** (₹72L). **ARPA** = MRR ÷ accounts (₹2,000). **Bookings** = contracts **signed**, not yet earned (a 3-yr deal = 3 yrs booked). **Revenue** = what's **earned** (months served). ARR counts subscriptions and committed usage minimums; **excludes** setup fees, training, consulting. Mixing bookings/ARR/revenue is how decks mislead.

### G8. Revenue bridge + NRR/GRR (the board-pack chart)
- **Opening ARR + New + Expansion − Contraction − Churn = Closing ARR.** CampusDesk: 100 + 30 + 15 − 5 − 10 = **130 (+30%)**.
- **NRR = (Opening + Expansion − Contraction − Churn) ÷ Opening = (100+15−5−10)/100 = 100%.** **GRR = (Opening − Contraction − Churn) ÷ Opening = 85%.** New customers **never** enter either. **GRR can never exceed 100%**; NRR shows whether upsell covers the leak.
- Benchmarks: <100% = leaking (selling just to stand still) · 100–110% healthy SMB · **>120% customers grow on their own** (best enterprise). Freshworks FY2025: **NDR 108%** — of the $118.4M revenue increase, ~$80M came from existing customers: **two-thirds of growth from the base, which is the cheap revenue**.

### G9. The financial model + drivers, not plugs
- Three questions on one page: how much comes in (customers × price, month by month)? how much goes out? when do we run out (**cash ÷ monthly loss**)? Chain: drivers → revenue → costs → profit → cash.
- ✗ Plug: "revenue grows 50%." ✓ Driver: **leads × conversion × price** = 200 demos × 25% × ₹24,000 = ₹12L — if it misses you know which step failed. Sources: conversion ← funnel data; churn ← cohort tables; cost to serve ← cloud bill ÷ customers.

### G10. Unit economics (CampusDesk numbers — memorise)
- Gross margin = (revenue − cost to serve) ÷ revenue = **80%**. CAC = S&M spend ÷ new customers = **₹20,000**. Lifetime = 1 ÷ churn = 1 ÷ 2% = **50 months**. **LTV = ARPA × margin × lifetime = ₹2,000 × 80% × 50 = ₹80,000.** **LTV:CAC = 4:1 (aim ≥ 3). Payback = CAC ÷ monthly margin = ₹20,000 ÷ ₹1,600 = 12.5 months (aim ≤ 18).**
- Churn 2% → "grow"; churn 4% → LTV ₹40,000, 2:1 → "**fix the leak before spending on sales.**" Traps: using price instead of margin in LTV; forgetting churn enters as 1 ÷ churn.

### G11. Break-even + the P&L + burn/runway
- **Break-even = fixed costs ÷ contribution per customer = ₹12,00,000 ÷ ₹1,600 = 750 customers.** Warning: if SOM is 1,000, winning 750 = 3 in 4 of your reachable market → fixed costs too high for this market.
- **One-page Year-1 P&L:** revenue 400 avg colleges × ₹25,000 = 100L; COGS −20L; gross profit 80L; S&M (500 × ₹20k) −100L; product & eng −60L; G&A −20L; **operating loss −₹100L**. Why 400 average when 500 added? Customers arrive through the year. A −₹1cr year is fine **IF** LTV:CAC holds — the real question is cash.
- **Burn = ₹8.3L/month. Runway = cash ÷ monthly burn = ₹3cr ÷ ₹1cr/yr = 36 months. Rules: raise with 12–18 months left (fund-raising takes 6–9); the bear case must still survive 12 months.** Stretch runway: annual-upfront billing (the cheapest cash a SaaS gets) and cutting CAC before cutting product.

### G12. Sensitivity + scenarios
- On the −₹100L base: **CAC −20% → +20L; customers +20% → +16L; price +10% → +10L** (COGS unchanged). Today sales efficiency beats price — the opposite of the mature-business leverage result. **Re-run every quarter; context decides.**
- Scenarios bear/base/bull with the "what we do" row **agreed in advance** (bear → cut S&M, protect runway; bull → hire sales earlier).

### G13. Rule of 40
- **Revenue growth % + profit margin % ≥ 40** (for SaaS past ~$50M revenue; early start-ups judged on growth). Freshworks 2025: **16% growth + 27% FCF margin = 43 → passes.** Analogy: cricket run rate — score fast and lose wickets, or bat slowly and keep them; 40 is the required rate.

### G14. Pricing AI agents (four bills for the same 10,000 chats)
- $2/conversation → $20,000 (Agentforce launch, Sep 2024) · $0.99/resolved chat at 60% → $5,940 (Intercom Fin) · $0.10/action × 5 actions → $5,000 (Agentforce Flex Credits, May 2025) · $0.49/session → $4,900 (Freshdesk Freddy). **The same work costs ~4× depending on what you count.**
- **Per-resolution passes test 1 (grows with value) but fails test 2 (unpredictable):** at 30% resolution $2,970; at 70% $6,930 — **2.3× swing on flat traffic** → buyers demand **a cap and an alert**. Better bot = bigger bill: the issue is forecasting, not fairness.

### G15. Changing price safely (5 rules)
1. **Protect existing customers** (grandfather, or move them up a tier at the same price — Netflix). 2. **Keep bills predictable** (caps, credits, commitments beat surprise meters). 3. **Never charge for the past** (Unity hit games already shipped). 4. **Explain the added value** (rise + feature beats rise alone). 5. **Test on new customers first, roll forward with 60–90 days' notice.**
- Six takeaways: value sets the price (cost is only the floor) · charge for the value unit · recurring revenue leaks (watch NRR/GRR, not just new sales) · unit economics first (LTV:CAC ≥ 3, payback ≤ 18) · model with drivers · change price with care (predictable, forward-only, explained).
