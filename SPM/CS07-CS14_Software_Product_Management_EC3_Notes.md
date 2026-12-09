# Software Product Management (CS07–CS14 / SE ZG685) — EC3 Final Exam Notes

> **Prepared for closed-book conditions.** Even though EC3 is officially open-book, these notes assume you will NOT be able to look things up: Section 1 is a memorisation bank, Section 2 is scenario practice, Section 3 gives you answer templates for unseen questions, and Section 4 is your case-study evidence bank.
>
> **Source:** consolidated course deck — Product Roadmap & Prioritisation · DevOps/CI/CD · GTM & SaaS Pricing · Measuring & Optimising · Design Thinking/Sprint/UX · AI-Driven PM · Pricing, Revenue & Financial Models.

---

# SECTION 1 — CONCEPTS (memorise these)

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

---

# SECTION 2 — SCENARIO-BASED QnA

> **How to answer any scenario question (4 moves):** ① **Name the framework** — say which concept the scenario is testing. ② **Apply it to the facts given** — use their numbers, not generic claims. ③ **Justify the decision** — one formula, rule-of-thumb or band. ④ **Reversal test** — say what evidence would change your answer (this is what separates a good answer from a great one).

## 2A · Prioritisation scenarios

**Q1. Your CEO marks 9 of 10 features "Must" for a 10-week release. What do you do?**
- **Framework:** MoSCoW 60% rule. **Apply:** Musts ≤ 60% of effort (6 of 10 weeks). At 90% Musts, a 25% overrun = 11.25 weeks — every slip breaks a promise; there is nothing left to drop. **Justify:** Coulds are not a wish list; they are the contingency you plan to sacrifice — "you have just said you accept no schedule risk at all." **Reversal:** if the CEO can show each Must fails the test ("would we cancel the release without it?"), re-score rather than argue rank. Write the Won't-haves down — that is what stops creep.

**Q2. Feature A loses ₹10L/week and takes 2 weeks; Feature B loses ₹12L/week and takes 4 weeks; B is a regulator deadline in week 10. One team. Order them.**
- **Framework:** CD3 + cliff-edge curve. **Scores:** A = 10÷2 = 5; B = 12÷4 = 3 → **A first, B second**. **Verify the deadline:** B finishes week 6, four weeks before the deadline — the cheapest order happens to be legal, but **always check, don't assume**. If the deadline were week 5, B would jump the queue regardless of score. **Counting check:** total lost = Σ(₹/week × finish week) — A finishes wk 2 (20), B wk 6 (72). **Reversal:** a week-5 deadline or a dependency between A and B breaks the queue rule; then book constraints first and CD3 the leftover time.

**Q3. Stakeholders cannot rank a feature list; every item "matters." No money figures exist. What now?**
- **Frameworks:** no numbers → WSJF first, then a game. **Apply:** run WSJF (value + urgency + risk removed ÷ size, scored relative to the smallest item) for a quick relative order; if the room stays deadlocked on a fixed-deadline release, play **Buy a Feature** — price by build cost, give everyone too little to buy their favourite alone, total budget ≈ ⅓ of the board, price two items above any single budget. **Justify:** "what will you spend on?" gets the truth; who clubs together is the finding (the loudly-requested analytics that is first given up). **Reversal:** one group is a signal, not a market — run 3–4 sessions; and the game gives no cost sense either, so pair it with the WSJF order.

**Q4. Sales wants a dashboard; support wants refund automation; both quote "important" customers. You can survey users. What sequence do you run?**
- **Framework:** the Monday recipe — Filter → Shape → Score → Agree. **Apply:** (1) filter both against roadmap problems — decline whatever serves none, politely with a reason; (2) story-map the surviving work; (3) opportunity-score with real users: `Important + (Important − Happy)`, floor the bracket at 0 — a feature people are already happy with scores low no matter how important; (4) CD3/WSJF the order, MoSCoW the deadline. **Justify:** scoring ranks problems, not features — "how annoying is settling this today?", never "how useful would my feature be?" **Reversal:** with <60 surveyable users, opportunity scoring is unusable — go straight to story map + WSJF + a game.

**Q5. Your roadmap lists features against Q1–Q4 dates. The board keeps quoting it. What is wrong and what do you propose?**
- **Framework:** problems-roadmap vs dates-roadmap. **Apply:** dates for unvalidated solutions turn learning into an argument — "every date becomes a promise." Propose a **Now/Next/Later problems roadmap** (commit to problems: "cut failed payments 6%→2%") published widely, plus a **rolling six-week delivery plan** for the team. **Justify:** two documents, two audiences — real dates only where an outside party (regulator) imposes one. **Reversal:** if the board insists on dates, keep them but mark confidence honestly and re-baseline monthly; an order goes stale in weeks.

**Q6. A story map workshop produced releases cut as: R1 database, R2 APIs, R3 screens. What do you say?**
- **Framework:** cutting by technology vs cutting by user capability. **Apply:** nothing is usable until R3; all risk lands at the end; the plan mirrors the org chart (Conway), not the user. Re-cut so **every release takes one card from every column** — R1 "buy lunch at one shop" end-to-end, thin but complete, with manual workarounds allowed (a person with a spreadsheet can complete a journey). **Justify:** the test — "can one real person finish the journey with only this release?" **Reversal:** if a hard technical dependency genuinely forces a foundation first, shrink it to the minimum that lets release 1 ship the whole thin journey anyway.

## 2B · DevOps / CI-CD scenarios

**Q7. A team ships to production every morning behind flags; customers see features days later when marketing says go. Is this continuous deployment?**
- **Framework:** deploy vs release. **Apply:** those are **deployments** (engineering events); the **release** (a product decision: who sees it) happens days later. Continuous deployment would mean every green build reaching customers automatically — here exposure is deliberately a separate dial. **Justify:** "deployment is a technical act, release is a business act; CI/CD exists to separate them." **Reversal:** if the flag never gets turned on (no decision owner, no date), flags become dead code — every flag needs an owner and a removal date.

**Q8. Pipeline finishes in 20 minutes, but changes still take a week to reach production because a change board meets Fridays. Diagnose.**
- **Framework:** the gate is a decision, not a queue. **Apply:** a fast pipeline + a weekly board = **a release train with a shorter interval** — you pay for continuous capability and deliver weekly. The bottleneck is the slowest human gate, and it is political, not technical. **Justify:** CD requires the gate to be fast and cheap; the pipeline is the audit trail, which in regulated firms is an argument FOR removing the queue. **Reversal:** some gates are legally required (UAT sign-off) — the fix then is making the gate cheap (pre-approved patterns, canary exposure), not removing it.

**Q9. An engineer wants to keep a half-finished feature on a three-week branch "until it's ready." Your response as PM?**
- **Framework:** branches defer integration; flags defer exposure. **Apply:** ask for a **release flag**: merge incomplete work to trunk, deployed dark; integration stays cheap, exposure stays yours. Three-week branches create merge debt that is paid from the end-of-quarter feature budget. **Justify:** "don't keep it on a branch — put it behind a release flag, deploy it dark, and let me decide who sees it." **Reversal:** short-lived branches (hours, same-day review) are compatible with trunk-based development; the enemy is age × people, not branching per se.

**Q10. Leadership sets "deploy daily" as a company objective. Six months later dashboards are green but lead time is unchanged. What happened?**
- **Framework:** Goodhart's law. **Apply:** frequency is a **consequence** of small batches — targeted directly, it is satisfied with empty deployments. **Justify:** DORA's five metrics must be read together (throughput AND stability; the no-trade-off finding), and a team judged on its own last quarter, not on other teams. **Reversal:** if batch size had been the target and lead time had moved too, the objective was fine — the failure is in what was measured, not the ambition.

**Q11. You are launching a risky checkout rewrite. Design the exposure plan.**
- **Framework:** progressive delivery ramp plan. **Apply:** Dark 24 h (error rate, p99 latency) → internal staff 1 day → canary 1% one region 2 h → ramp 5%→25% (24 h/step) → 50% → 100% with the flag scheduled for deletion. **Guardrail must NOT be the metric you hope to improve** — watch checkout success, refund rate, crash-free sessions. **Justify:** a numeric abort rule written BEFORE launch ("abort if checkout success falls >0.5 pt") means nobody negotiates a rollback at 10 pm; dwell time must cover a full daily cycle. **Reversal:** the hard part is the database — schema changes must be expand/migrate/contract compatible before any canary.

**Q12. "It worked in staging, it fails in production" — twice this quarter. What do you ask?**
- **Framework:** build once, promote everywhere. **Apply:** the artefact must be built exactly once and promoted; environments differ only in configuration (addresses, credentials, scale). Ask: "is this the same build that passed staging, or was it rebuilt?" and "name one way staging differs from production — now name one you only suspect." **Justify:** every staging-vs-prod difference is a bug you agreed to discover from a customer; staging should be a masked copy of production. **Reversal:** perfect parity is impossible (real load exists only in prod) — that is what canary exposure is for.

**Q13. ShopLane-type case: a team finishes 2 features/week on an 8-week release train; each live feature is worth ₹2L/week; automating regression costs ₹15L one-off. Justify weekly releases to the CFO.**
- **Framework:** count the waiting first, price it second. **Apply:** 8-week train → average wait 4 weeks → 96 × 4 × ₹2L = **₹768L/yr**; weekly → 0.5 weeks → **₹96L**; **₹672L/year removed for zero new features**. Manual regression at 12 person-days × 48 releases is arithmetically impossible → automation is the unlock: **₹15L one-off vs ₹14L/week saved ≈ 1.1-week payback**. **Justify:** DORA says aim one band up (Low→High deployment frequency carries the value); blast radius falls from 16-feature suspect lists to 2. **Reversal:** if estimates are 10× optimistic the payback is ~11 weeks — still overwhelming; if features sat unsold (no value/week), the delay cost vanishes and the case collapses.

## 2C · GTM & pricing scenarios

**Q14. Your product bills ₹24,000/year. The founder wants to hire two salespeople. What do you say?**
- **Framework:** the price picks the route. **Apply:** a rep must bring ~3× cost = ₹36L/yr → 150 deals/year = 3 per week — impossible in person. **Justify:** small deals → **product-led**: free trial, clear pricing page, card checkout (Slack model: the user is the sales channel). **Reversal:** at ₹6L/deals a year (6 deals/yr) sales-led is right; most companies start with one route and add the second later — the mistake is hiring sales for deal sizes that cannot feed them.

**Q15. Per-seat pricing: a 2-agent college pays ₹4,000 (16% of value) while an 8-agent college pays ₹16,000 (8% of value) — and the big one gets 4× the value. What is wrong and what do you change to?**
- **Framework:** the value metric + two tests. **Apply:** per-seat fails test 1 (bill doesn't grow with value). Per-ticket follows value exactly; **hybrid (₹1,000 base + ₹4/ticket) follows value AND keeps a floor the buyer can budget** — and earns ~21% more than per-seat across the book. **Justify:** also predicts behaviour — per-seat drives shared logins; the thing you count shapes how the customer behaves. **Reversal:** if value truly scaled with heads (a collaboration tool), seat pricing is correct — run the two tests, don't follow fashion.

**Q16. The CEO wants a free plan "to grow the funnel." Free users cost ₹50/yr to serve; the paid plan is ₹2,500/yr. What do you need before saying yes?**
- **Framework:** freemium break-even. **Apply:** break-even conversion = 50 ÷ (2,500 + 50) ≈ **2 in 100**. Below that, free is a charity: at 1% conversion you lose ₹24,500 per 1,000 sign-ups; at 4% you make ₹52,000. **Justify:** one payer at ₹2,500 covers ~50 free users — know your number first, then set the cap where value starts (Zoom's 40 minutes) and prefer usage caps over feature caps. **Reversal:** if free users cost ₹100 (heavy support), break-even doubles to ~4 in 100 — recalculate with real service costs before launch.

**Q17. You must raise prices 20% next quarter. Walk me through doing it without a revolt.**
- **Framework:** the 5 safe-change rules. **Apply:** grandfather existing customers (or upgrade them a tier at the same price); raise the **number, not the model**; announce 60–90 days ahead in writing; tie the rise to something new (rise + feature beats rise alone); test on new customers first. **Justify:** Unity charged for the past on an unpredictable metric and lost the CEO; Freshdesk's same-model +12–27% rise with notice landed quietly. **Reversal:** if the metric itself must change (usage-based), treat it as a **big launch** — full campaign, support trained first, caps and alerts for predictability.

**Q18. A client wants an AI support agent priced. Draft the pricing logic.**
- **Framework:** what to count (chat/action/session/resolution) + the two tests. **Apply:** same 10,000 chats span $4,900–$20,000 depending on the unit. Per-resolution is closest to value but **fails predictability** (a 30%→70% resolution swing is 2.3× on flat traffic) → offer **a cap and an alert**. Hybrid (base + per-resolution) keeps bills forecastable. **Justify:** the bill must rise only when customer value rises, and the customer must be able to predict it — Salesforce repriced four times in ~18 months; treat your first price as a guess and tell customers how you will revise. **Reversal:** if volumes are tiny or spiky, per-seat simplicity may beat metering — predictability can outrank fairness for small buyers.

**Q19. Pick the beachhead: (a) all colleges in India, (b) private engineering colleges 2,000–5,000 students in two states, (c) any customer with a helpdesk problem.**
- **Framework:** beachhead/ICP. **Apply:** (b) — same problem, same season (June admissions), one region to travel, **they talk to each other so one win sells the next**. (a) and (c) fail the two-part test: do the customers know each other, and do they share the problem at the same time of year? **Justify:** narrowing feels like giving up revenue and is the opposite — the SAM/SOM math and the positioning statement both depend on it. **Reversal:** a beachhead too small to reach ₹-meaningful SOM means expand to a second beach after winning the first, not instead of it.

## 2D · Measurement scenarios

**Q20. Your app shows 4.6★, NPS +45, and 10/100 users active after 30 days. The CEO wants to celebrate the rating. What do you tell them?**
- **Framework:** say vs do + the 2×2. **Apply:** the rating and NPS are **attitudinal** and come almost entirely from **stayers** — the leavers never answer surveys; the 30-day figure is **behavioural** and counts everyone. All three can be true at once. **Justify:** "when say and do disagree, trust what people do — then ask why." The missing box is qualitative-behavioural: watch users, interview leavers. **Reversal:** if the behavioural numbers were healthy and the rating low, you would have a UX-polish problem, not a value problem — same data, opposite conclusion.

**Q21. NPS moved from +30 to +36 this quarter (100 responses each). Marketing wants to put it on a slide. What do you say?**
- **Framework:** margin of error. **Apply:** 100 answers → **±≈15 points**; +30 really means "+15 to +45"; a 6-point move is chance. **Justify:** show the answer count next to the score, watch the trend across quarters, split by segment (PrepPal: free +10 vs paying +50 — the +18 total hides a 40-point gap). **Reversal:** 400 answers (±8) showing a sustained rise, with the "why" comments coded and verified, would be worth reporting — with the count shown.

**Q22. An A/B test was "winning on day 3 of 14" so the team shipped it. What is wrong with that?**
- **Framework:** peeking. **Apply:** every early look gives luck another chance to cross the 5% line — false-win rates reach **≈14% at 5 looks, ≈25% at 20**. Also novelty: users click on anything new for a few days. **Justify:** fix size and end date first, decide ONCE at the end; glance to check the test isn't broken, never to decide. (Microsoft: ~⅓ of ideas improve the metric — a day-3 winner is often noise.) **Reversal:** sequential-testing methods exist for teams that must look early; and if the guardrail broke on day 3, stopping early is correct — guardrails abort, winners wait.

**Q23. You have 200 visitors/week and want to test a new pricing page. Design the study.**
- **Framework:** sample size vs alternatives. **Apply:** 16 × p(1−p) ÷ d² — with p=10%, even a 1-pt lift needs ~14,400/group; 200/week cannot detect small changes in any reasonable time. **Justify:** this is a "when NOT to A/B test" case — too few users. Options: test **bolder** changes only; use qualitative tests (5 users) to find what to fix; or a longer observational read with cohorts. **Reversal:** with millions of visitors, tiny lifts become "significant" — then the binding constraint flips to **practical** significance: decide the smallest lift worth having before starting.

**Q24. Retention is 10/100 after 30 days. The growth team wants ₹1L more ads. Advise.**
- **Framework:** order of optimisation (retention → conversion → acquisition). **Apply:** mend the hole first — the worked table: churn 10%→5% doubles value per user ₹2,000→₹4,000 and return 2×→4×; then conversion 10%→15% → 6×. Doubling ads on day one doubles cost and stays 2×. **Justify:** a leaky product wastes every rupee; retention tells you who to convert; acquisition is the dearest lever (paid monthly) while a retention fix is paid once. **Reversal:** a brand-new product must acquire a few users before there is anyone to retain; and once the retention curve goes flat, move on — don't polish forever.

**Q25. Two A/B tests on the payment button found no difference; 60/100 still abandon. What now?**
- **Framework:** 5-user qualitative testing. **Apply:** watch five users attempt to buy: in PrepPal, four stopped at "It wants a card. I only use UPI." Fix the real blocker (add UPI), then A/B test the fix to size the gain. **Justify:** the button tests failed because they answered the wrong question — **numbers say what; people say why**; 5 users ≈ 85% of problems (1 − (1−0.31)⁵). **Reversal:** five users find problems, never percentages or demand — measuring how much the fix helps still needs the experiment.

**Q26. "Users who finish 3 quizzes in week 1 are 4× more likely to stay. Let's force three quizzes." Your answer?**
- **Framework:** correlation ≠ causation (exploratory → confirmatory). **Apply:** keen students do both; forcing the behaviour may not move retention. **Justify:** a pattern found by exploring is a hypothesis — the honest next step is an A/B test of a nudge toward the third quiz with week-4 retention as the main metric and sign-up rate as guardrail. **Reversal:** if the randomised nudge moves retention, you have causation and a feature; if not, the correlation was selection.

**Q27. A test planned 50/50 delivered 10,300 vs 9,700 users. The result looks great. Ship it?**
- **Framework:** sample ratio mismatch (SRM). **Apply:** a 6% deviation on n≈20,000 is chi-square ≈18 — under 1 in 10,000 by chance → **assignment is broken** (bot filtering, redirect bug, event loss). **Justify:** don't read the result at all; fix the instrumentation and re-run. **Reversal:** if a legitimate pre-registered rule (e.g. planned 60/40) explains the split, it is not SRM — check the plan before crying bug.

## 2E · Design scenarios

**Q28. Kids cry at your product; parents complain; the machine passes every technical test. What is the diagnosis and the fix?**
- **Framework:** design thinking — the Desirable lens / watch don't ask. **Apply:** the test "does a seven-year-old want to get inside this?" was never written down because nobody watched (GE MRI). Reframe the problem ("change what those nine minutes feel like"), watch users, redesign the *experience* — in GE's case stickers, scripts and a story: pirate ship, jungle, the banging becomes the boat's engine. **Justify:** most failed products pass Feasible and Viable and fail Desirable; the fix cost a fraction of the machine. **Reversal:** "reported, not measured" — quote GE numbers as reported; and if the machine itself were the problem, no reframing helps.

**Q29. The team wants 8 weeks to build a new feature. Make the case for a sprint.**
- **Framework:** sprint economics. **Apply:** build = 200 person-days ≈ ₹16L paid regardless of demand; sprint = ~₹3L, one week, 5 users. With ~1-in-3 hit rates, sprinting three ideas costs ₹41L vs ₹48L blind — and the sprint only needs to kill one loser **18.75% of the time (under 1 in 5)** to break even. **Justify:** the bigger saving is non-money: 200 person-days return to the roadmap and the answer arrives in week 1, not week 8. **Reversal:** if the question is price or demand-at-scale, a sprint is the wrong tool — that needs a quantitative experiment; and a sprint can kill a good idea (5 people can't judge demand).

**Q30. In Wednesday's decision session, the straw poll favours idea A but the Decider picks B. The team is unhappy. What happens?**
- **Framework:** sprint rule 3 — the Decider decides. **Apply:** the straw poll is advice; the supervote is the decision. Storyboard B and continue; if two ideas are both strong, run a "rumble" — fake both, test head-to-head Friday. **Justify:** consensus-seeking is what makes normal design decisions take three weeks; if B is wrong, five users on Friday will say so cheaply. **Reversal:** if the Decider is absent all week, the output is a recommendation nobody follows — reschedule rather than run a Decider-less sprint.

**Q31. "Redesign the app — it looks dated." But new users can't tell what the app is for in five seconds. What do you fix first?**
- **Framework:** Olsen's iceberg, top-down. **Apply:** this is a **layer-1 conceptual design** failure wearing a layer-4 costume; visual work cannot fix "I don't know what this is." Fix the concept (one sentence a new user recognises), then IA, then interaction, then look. **Justify:** "you cannot fix a layer-1 problem with layer-4 work" — and the PM owns layer 1. **Reversal:** if a 2-second test passes but taps fail (targets, states), the problem is layer 3; diagnose before redesigning.

**Q32. Form errors are rampant. Investigation photo: the label sits closer to the input box *below* it than the one it belongs to. What principle, what fix?**
- **Framework:** Gestalt — proximity (the strongest rule: beats colour, size, even labels). **Apply:** users pair each label with the nearer box; regroup (label directly above its own field; more spacing between field groups) — no new copy needed. **Justify:** proximity explains a huge share of form errors; people glance, they don't read. **Reversal:** if the same error persists after regrouping, check similarity (does a read-only field look editable?) and the error states (empty/loading/error/offline).

**Q33. The Decider asks: should the Wednesday HMW be "How might we improve the student experience"?**
- **Framework:** HMW sizing. **Apply:** too big — 500 answers, no focus. Too small — "add a countdown timer" is an answer wearing a question mark. Just right: "How might we show a queue length a student will believe?" **Justify:** a badly framed problem cannot be rescued by good ideas; if the problem contains the solution, every "idea" is a variation of an unevidenced decision. **Reversal:** a HMW that fits one wall's ideas but feels safe (no risk) is also wrong — pick the question that makes the team nervous.

## 2F · AI-PM scenarios

**Q34. Client RFP: "Fixed price, live in 12 weeks, 90% of queries resolved by AI. It's just ChatGPT, right?" Your move?**
- **Framework:** probabilistic systems cannot carry fixed-accuracy promises. **Apply:** counter-propose an 8-week pilot on the top-20 query types with human handoff, phase 2 priced on measured results. SOW essentials: acceptance = score on a **golden dataset the client owns/co-owns**; a change clause for model-provider updates; human handoff always available. **Justify:** hallucination is a function returning a plausible value instead of an exception — a fixed-price 90% guarantee is the Klarna trap with your margin on the line. **Reversal:** if the client's queries are few, structured and stable (option C-style), a near-fixed guarantee can be defensible — judge with the 90% test, in writing.

**Q35. Your support chatbot told a customer a refund policy that doesn't exist; the customer booked travel on it. What went wrong, and what do you change?**
- **Framework:** hallucination + grounding + accountability (Air Canada pattern). **Apply:** the bot was ungrounded — policy answers must come from the source of truth; "separate legal entity" defences fail: **the company owns every word its chatbot says** (tribunal: responsible for all information on its website). **Justify:** fixes — retrieval over approved documents, citations, refusal when unsure, human route always visible, test the exact scenario in the golden dataset. **Reversal:** grounding reduces but does not eliminate hallucination — keep the human escalation path and monitor live answers.

**Q36. An NBFC wants AI to explain loan declines automatically. Design the autonomy and the pilot.**
- **Framework:** autonomy–risk ladder + regulation. **Apply:** credit assessment is high-stakes → **launch at "Review"**: AI drafts from the recorded decision reasons (never invents them), a credit officer approves every explanation. Check compliance: EU AI Act treats credit scoring as **high-risk (duties from Dec 2027)**; DPDP applies to applicant data; test outcomes across groups. **Justify:** "the cost of being wrong sets the autonomy level" — launch one notch left, earn autonomy with evidence (golden-set accuracy ≥ agreed bar, complaints tracked). **Reversal:** if decline reasons are few and fully structured, a rule-based generator (no LLM) may be the safer, cheaper design.

**Q37. The AI assistant handles 2 million chats/month and the board wants to expand it. What numbers do you bring instead?**
- **Framework:** four metric layers. **Apply:** volume is the AI version of lines of code (Klarna: cost-too-dominant quality loss, then rehiring). Bring: model quality (golden-set accuracy, grounding, refusals), user outcome (resolution rate, repeats), **trust** (CSAT, escalations, draft-edit rate — 80% rewritten = no time saved), business (cost per RESOLVED task = total cost ÷ resolution rate). **Justify:** pair every efficiency metric with a quality guardrail; always keep a human route. **Reversal:** if trust metrics are strong and cost/resolved-chat beats the human baseline at target quality, expansion is justified — with the same monitoring in place.

**Q38. A client wants AI to auto-reject job applicants using 10 years of hiring data. Respond.**
- **Framework:** the Amazon pattern + STOP. **Apply:** historical data encodes historical decisions — the model penalised "women's" and unremovable proxies; auto-reject = **human-decides territory** (hiring is highest-risk). **Justify:** say no **in writing even though the client pays**; propose the human-decides design (AI screens and explains, humans decide), fairness testing in the golden dataset, EU AI Act high-risk duties from Dec 2027. **Reversal:** AI may *assist* ranking with mandatory human review and group-level outcome monitoring — autonomy is earned, not granted.

**Q39. Bot answers 2,000 pages of HR policy. Fine-tune or retrieve?**
- **Framework:** the adoption ladder. **Apply:** start at **prompting**, then **RAG**: policy changes monthly — retrieval keeps answers current and traceable **without retraining**; fine-tuning fixes tone/format, not knowledge. **Justify:** most enterprise cases are solved at steps 1–2; climb only when a measured failure says so. **Reversal:** fine-tune when the task is narrow, stable and style-critical — and still evaluate with the same golden dataset either way.

## 2G · Revenue & financial-model scenarios

**Q40. LTV:CAC is 2:1 and the CEO wants to spend more on ads. What do you say?**
- **Framework:** unit economics before growth spend. **Apply:** churn 4%/mo vs 2% halves LTV (₹40,000 vs ₹80,000) and breaks the 3:1 guide with the same price and CAC — a bucket with a bigger hole. **Justify:** fix churn first (payback also doubles: 25→50 months); twice the leavers = half the worth. Growth spend on a leaky base buys water for a bucket with a hole. **Reversal:** if churn is genuinely fixed and payback is ≤18 months, spending into a 3:1+ ratio is the right "grow" verdict.

**Q41. Should we raise price 10% or sell 10% more?**
- **Framework:** price leverage vs context. **Apply:** mature business: price +10% → +50% profit (no new cost); volume +10% → +30% (variable costs follow). Early-stage: the sensitivity may favour CAC/volume — CampusDesk's model: CAC −20% → +20L beats price +10% → +10L **today**. **Justify:** re-run the sensitivity every quarter; context decides — the general rule (price is the cheapest lever) bends when CAC dominates the P&L. **Reversal:** a price rise that pushes churn past the LTV threshold reverses the maths — pair any price move with the churn watch (G1's puzzle: the cheaper product with lower churn was worth twice as much).

**Q42. Break-even is 750 customers; your reachable market (SOM) is 1,000. What does that tell you?**
- **Framework:** break-even vs market size. **Apply:** 750 = winning 3 in 4 of the reachable market — fixed costs are too high for this market. **Justify:** levers, in order: cut fixed costs (the ₹12L/mo), raise contribution (price/metric), or expand the market definition — and say which in the plan. **Reversal:** if SOM is 5,000, 750 is comfortable and the fixed base is fine — the ratio is the diagnosis, not the absolute number.

**Q43. You have ₹3cr in the bank, burning ₹1cr/year. The board asks: raise now or later?**
- **Framework:** burn/runway rules. **Apply:** runway 36 months is healthy, but fund-raising takes **6–9 months** and you raise with **12–18 months left** — the trigger point is ~12 months out, not now. Bear case must still survive 12 months. **Justify:** stretch cash with annual-upfront billing (the cheapest SaaS cash) and CAC cuts before product cuts. **Reversal:** if the bear case breaches 12-month runway, raise earlier — runway is a fuel gauge, and profit says the engine works, runway says you reach the next town.

**Q44. Assess Unity's Runtime Fee (per-install charge, including games already shipped).**
- **Framework:** the two value-metric tests + safe-change rules. **Apply:** installs are outside the customer's control → **fails predictability (test 2)**; charging already-shipped games = **charging for the past (rule 3 broken)**; no notice/grandfathering (rules 1, 4–5 broken). **Justify:** the outcome: cancelled within a year, replaced by plain seat-price rises (Pro +8%) that keep the model and raise the number — trust survives that. **Reversal:** a revenue-share above a threshold would have passed both tests — the failure was the metric and the retroactivity, not the amount.

**Q45. Netflix cut India Basic ₹499 → ₹199 (−60%). Was the maths sane?**
- **Framework:** price elasticity + volume multiplier. **Apply:** to hold revenue you need **old ÷ new ≈ 2.5×** subscribers on that tier; the cut pays only in a big, price-sensitive market you're clearly above — India 2021 fit all three. Note the existing-member detail: everyone moved **up a tier at the same price** (protect existing deals). **Justify:** engagement and sign-ups rose (per Netflix's April 2022 statement); plan-level counts were never published — say so when citing. **Reversal:** in a small or saturated market the same cut is a donation — elasticity first, cut second.

**Q46. Freshworks: 16% growth, 27% FCF margin. Board asks if the balance is right.**
- **Framework:** Rule of 40. **Apply:** 16 + 27 = **43 → passes**. **Justify:** the rule binds for SaaS past ~$50M revenue; below that, growth dominates the judgement. Also note NDR 108%: two-thirds of the year's revenue increase came from existing customers — expansion is the cheap revenue that makes the margin possible. **Reversal:** a 60%-growth, −25%-margin start-up scores 35 and fails the rule — but is judged on growth, not the rule; check which regime applies before scoring.

---

# SECTION 3 — DESIGN DECISIONS (templates for unseen scenario questions)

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

---

# SECTION 4 — CASE STUDIES (facts, numbers, lessons)

> Use these as **evidence** in scenario answers: one named case + one number + one lesson line turns a generic answer into a specific one. Real cases first, then the course's constructed teaching cases. Where numbers are "reported" rather than audited, say so.

## 4A · Quick reference table

| Case | Module | Key number | One-line lesson |
|---|---|---|---|
| HealthCare.gov 2013 | DevOps | $2.1 bn, 6 enrolments day 1 | Immovable date → scope is the only lever; observability first, then small batches |
| Amazon 2011 | DevOps | deploy every 11.6 s; 1,079/hr | Cadence is capped by coordination cost — remove coordination, not features |
| Etsy 2009–15 | DevOps | 1 person, <2 min, 20+/day | Blameless culture + honest pre-prod enable everything else |
| Knight Capital 2012 | DevOps | $460M lost in 45 min | A reused flag + dead code = flag hygiene is not optional |
| ShopLane (constructed) | DevOps | ₹672L/yr waiting cost; ₹15L automation, ~1.1-wk payback | Count the waiting first, price it second |
| GE MRI Adventure Series | Design | sedation ~80% → <27% (reported) | The failing lens was Desirable; watching reframed the problem |
| Savioke Relay | Design | 1 week, iPad + PS controller | A sprint answers ONE question; personality settled by 5 guests in a morning |
| Bing ad headline | Measuring | +12% revenue ≈ $100M+/yr | Experts can't pick winners; only the test knew |
| Netflix India Dec 2021 | Pricing | Basic ₹499→₹199 (−60%) | Price to the market; a cut needs ~2.5× volume to stand still |
| Freshworks FY2025 | Revenue | NDR 108%; ⅔ of growth from base | NRR >100 = the base grows itself — the cheap revenue |
| Zerodha FY25 | Revenue | revenue −11.5% after SEBI rules | One paid product + regulator = concentration risk |
| Agentforce / Fin / Freddy | AI pricing | same 10k chats: $4,900–$20,000 | The unit you count is a product decision; expect to reprice |
| Coca-Cola on Lambda | Finance | ~66% cheaper at 30M calls; crossover ~89M | COGS moves with volume and architecture — model at future volume |
| Unity Runtime Fee | Pricing | announced Sep 2023, cancelled Sep 2024 | Never bill on what customers can't predict or control; never bill the past |
| Klarna | AI | 2.3M chats month 1 → quality walk-back, rehiring | Volume is not quality; keep the human route |
| Zillow Offers | AI | $304M write-down Q3 2021, ~25% cut | Small model errors × big irreversible bets = big losses |
| Air Canada (Moffatt v. AC, 2024) | AI | C$812 awarded | Your chatbot speaks for you — ground it in the source of truth |
| Amazon recruiting AI | AI | 10 yrs of skewed history | Historical data encodes historical bias; humans decide hiring |
| Morgan Stanley | AI | 98% advisor teams use it; doc access 20%→80% | Ground + evaluate + build with users = adoption |
| Slack / Figma / Zoom | Pricing | Fair Billing; role-priced seats; 40-min cap | The free-plan limit belongs where value starts |
| Freshdesk 2026 rise | Pricing | +12–27%, same model, 60–90 days notice | Keep the model, raise the number, follow the rules — trust survives |
| CampusDesk / PrepPal / MediQueue / CampusPay | teaching | see below | The running examples; know their arithmetic |

## 4B · The real cases in detail

### 1. HealthCare.gov, 1 October 2013 (DevOps — the big-bang launch)
**Facts:** US insurance marketplace; launch date fixed in statute; real-time integration with IRS/Homeland Security/SSA; **55 contractors** with the agency as its own integrator; no pilot state, no beta, end-to-end testing compressed from months to weeks; no manual fallback. **Numbers:** cost grew from a **$292M** estimate to a reported **$2.1 bn**; **6** people enrolled on day one; 26,794 in month one (~10% of plan). **The rescue:** same people, same code — the "tech surge" installed monitoring, built honest staging, then shipped small fixes frequently. **Lessons:** (1) when the date can't move and quality can't drop, **scope is your only lever** — refusing to cut it is deciding to fail on all three; (2) "agile" without a working end-to-end system is waterfall in two-week instalments; (3) big-bang launches have no brakes (no ramp, no kill switch); (4) **observability is a launch requirement** — if you cannot name the dashboard you'll watch, you're not ready.
**Cite as:** "HealthCare.gov launched big-bang: $2.1bn for six enrolments on day one; the rescue was monitoring, honest staging, then small frequent batches."

### 2. Amazon, Velocity 2011 (DevOps — coordination)
**Facts:** ~30,000 engineers in thousands of small teams; Jon Jenkins, "Velocity Culture." **Numbers:** a production deployment every **11.6 seconds** at peak; up to **1,079/hour**; ~0.001% of deployments implicated in outages (company-reported; "deployment" counts every host/environment — a lesson in reading headline metrics). **Lesson:** the enabling decision was **organisational** — services owned end-to-end; the pipeline made it cheap, the org chart made it possible. **Cite as:** "Amazon removed coordination, not features: 11.6 s between deployments."

### 3. Etsy, 2009–2015 (DevOps — culture)
**Facts:** then: a deploy needed 3 devs + ops + production engineer; now: **one person, under 2 minutes** (Deployinator); "Try" (CI before commit), "Princess" (production-like pre-prod), experiment API (% ramps), "Morgue" (blameless postmortems). **Numbers:** 20+ deploys/day by 2011, 50+ later; ~six years, mostly cultural. **Lesson:** the exposure dial (experiment API) is where deployment frequency becomes product capability; blameless postmortems are the precondition that keeps the rest honest. **Cite as:** "Etsy went from a deploy-by-quorum to one person in two minutes — and the first Monday move is the honest pre-production environment."

### 4. Knight Capital, 2012 (DevOps — flag hygiene)
**Facts:** a feature flag was **reused** to mean something new while eight-year-old dead code still read it the old way; old code reactivated in production. **Numbers:** **USD 460 million lost in 45 minutes.** **Lesson:** flags are options with carrying costs — owner + expiry + deletion discipline; the first symptom of neglect is an incident nobody can reproduce. **Cite as:** "Knight Capital: $460M in 45 minutes from a stale flag — the PM's flag register is a risk control."

### 5. ShopLane (constructed — release-train economics)
**Facts:** 2 features finished/week; 48-week year = 96 features; each worth ₹2L/week once live; 8-week train (16 features, manual regression 12 person-days, 2-day freeze). **Numbers:** delay cost 8-week = **₹768L/yr**; weekly = ₹96L; **₹672L/yr (≈₹14L/week) removed for zero new features**; automation ₹15L one-off → **payback ≈ 1.1 weeks**; suspect list 16 → 2 (eightfold smaller diagnosis); signal delay 4 weeks → 8 features built on a wrong assumption vs 1. **Method:** count the waiting first, price it second — features/week, cycle length, value/feature/week. **Cite as:** "The eight-week train gave away ₹6.72 crore of already-built value; the fix cost ₹15 lakh."

### 6. GE Healthcare MRI — the Adventure Series (Design thinking)
**Facts:** designer Doug Dietz watched a child cry at his award-winning scanner; up to **80% of paediatric MRI patients were sedated** (reported); the machine passed every test it was given — the failed test ("does a seven-year-old want to get inside?") was never written down. **Fix:** nothing in the machine — pirate-ship/jungle/canoe décor, a staff script, the banging became the boat's engine. **Numbers (reported, not published by GE):** sedation <27% at one site; satisfaction +~90%; fewer sedations = shorter slots, more scans/day. **Lessons:** (1) the need was invisible in the spec, obvious in ten minutes of watching; (2) observation reframes problems into **cheaper** ones; (3) Desirable was the failing lens. **Cite as:** "GE's scanner passed every technical test and failed Desirable — stickers beat engineering."

### 7. Savioke Relay robot (Design sprint)
**Facts:** hotel-delivery robot; pilot weeks away; the scary question was behavioural (charming or creepy?), not technical. **Sprint:** Mon — target the **10 seconds at the door**; Wed — 23 competing ideas; Thu — 8 hours: laptop + PlayStation controller driving it, an iPad face; Fri — five real guests from 9:14 a.m. at a Cupertino hotel. **Findings:** guests loved it, asked to call it back, took selfies, **nobody tried to talk to it** — "conversation" quietly left the roadmap. Full service ~3 weeks later; 1 bn+ media impressions reported in month one. **Lesson:** a sprint answers **one** question very cheaply (it did not test whether hotels would buy, or unit economics); the CEO's "too much personality" fear was settled by five guests in one morning. **Cite as:** "Savioke spent one week, an iPad and five conversations to settle a question a committee would have debated for six weeks."

### 8. Bing ad headline experiment (A/B testing)
**Facts:** an engineer suggested joining the ad title with the first line of text; idea sat 6+ months in the backlog, ranked near the bottom; a few days of work to test. **Numbers:** within hours a "revenue too high" alert — **+12% revenue ≈ $100M+/year in the US alone**, no user-experience harm. **Context:** ~⅓ of Microsoft's well-designed experiments improve the metric, ⅓ no difference, ⅓ worse. **Lesson:** experts cannot pick the winners; ship untested and two of three changes aren't helping, and you never learn which. **Cite as:** "The best revenue idea in Bing's history was ranked near the bottom by experts — the test, not the meeting, knew."

### 9. Netflix India, December 2021 (pricing)
**Facts:** Mobile ₹199→₹149 (−25%); **Basic ₹499→₹199 (−60%)**; Standard ₹649→₹499; Premium ₹799→₹649. Rationale: overpriced for the market vs Prime from ₹129/mo; biggest cut on Basic to move viewers phone→TV. **The smart detail:** existing members moved **up one tier at the same price** — nobody punished for joining early. **Maths:** at ₹199 you need **≈2.5×** the subscribers to stand still (old ÷ new). April 2022: Netflix said engagement and sign-ups rose (plan-level counts never published). **Lesson:** price to the market you're in; a cut pays only where the market is big, price-sensitive and you're clearly above it. **Cite as:** "Netflix's −60% needed ~2.5× volume — the elasticity argument, with existing members protected."

### 10. Freshworks FY2025 (revenue bridge + Rule of 40 + path to profit)
**Numbers:** revenue **$838.8M (+16%)**; ARR $907M (+18%); **NDR 108%** (104% cc); Freddy AI **$25M+ ARR**; of the $118.4M increase, **~$80M from existing customers** vs $38.4M new. First profitable year: GAAP operating profit **$13.2M** vs −$138.6M in 2024; operating cash flow $242.4M (28.9%); FCF ~$223M (~27%); **Rule of 40 = 16+27 = 43 → passes**. (A one-off tax benefit boosted Q4 net income — quote operating profit, not net income.) **Lesson:** expansion-led growth is the cheap revenue that converts to profitability — grow revenue while costs grow slower. **Cite as:** "Freshworks' 108% NDR means two-thirds of growth came from the base it already had."

### 11. Zerodha (transaction-fee model + concentration)
**Facts:** ₹0 delivery (the hook) + flat **₹20/order** intraday & F&O (the money). **Numbers:** FY25 revenue **₹8,847 cr vs ₹9,993 cr (−11.5%)**; profit ₹4,237 cr vs ₹5,496 cr (−22.9%) — SEBI F&O rule changes, higher taxes, lower activity. Still among India's most profitable brokers. **Lesson:** a free hook + one paid product is efficient until a regulator or market shift hits that one product — **map revenue concentration**. **Cite as:** "Zerodha: one product, one regulator — concentration risk is a revenue-model risk."

### 12. Salesforce Agentforce / Intercom Fin / Freshdesk Freddy (AI-agent pricing)
**Numbers (same 10,000 chats):** Agentforce per conversation **$2 → $20,000** (Sep 2024); Flex Credits **$0.10/action → $5,000** (May 2025); later per-user and per-resolution options; Fin **$0.99/resolved → $5,940** at 60% resolution ($2,970 at 30%, $6,930 at 70% — a 2.3× swing on flat traffic); Freddy **$0.49/session → $4,900**. **Lesson:** the same work costs ~4× depending on what is counted; per-result passes the fairness test and fails the predictability test → buyers demand **caps and alerts**; even the largest vendor treated its first price as a guess (four repricings in ~18 months). **Cite as:** "Agentforce repriced four times in 18 months — when the value unit is new, pricing is a product decision you revisit."

### 13. Coca-Cola Freestyle on AWS Lambda (cost to serve)
**Numbers:** **30 million calls/month**; modelled Lambda ≈ $361/mo ($4,332/yr) vs $12,864 EC2 baseline — ~**66% less** (Coca-Cola reported ~$4,490/yr). **Watch the crossover:** above ~**89 million calls/month**, always-on servers become cheaper again. **Lesson:** COGS is not fixed — it moves with volume and architecture; **model cost at your FUTURE volume**, and remember gross margin can rise without touching price. **Cite as:** "Coca-Cola's Lambda bill: 66% cheaper at 30M calls — and costlier again at 90M; architecture is a pricing decision."

### 14. Unity Runtime Fee (the price-change disaster)
**Timeline:** Sep 2023 — per-install fee announced, **including games already shipped**; days of revolt; CEO leaves (Oct 2023). **12 Sep 2024 — fee cancelled before it was ever charged.** Jan 2025 — back to seats: Pro +8% ($2,200/yr), Enterprise +25%; free-tier revenue limit doubled to $200k. **Why it failed:** installs are unpredictable and outside studios' control (fails value-metric test 2); retroactive (breaks "never charge for the past"); no grandfathering or notice. **Lesson:** a model customers cannot accept is fiction — keep the model, raise the number, follow the five rules. **Cite as:** "Unity billed the past on an unpredictable metric; the fix that worked was the boring one — seats, +8%, notice."

### 15. Klarna (AI — mixed result)
**Numbers:** Feb 2024 — AI assistant handled **two-thirds of service chats in month one (2.3M chats)**, <2 min resolution, "work of 700 agents." May 2025 — CEO: cost had been too dominant a factor, quality suffered; **began rehiring humans** so customers can always reach a person; response times +82% since launch; repeat issues −25%. AI still handles ~two-thirds. **Lesson:** volume and speed are not quality — track outcome + trust metrics (CSAT, escalations, repeat contacts) from day one, keep the human route. **Cite as:** "Klarna optimised cost, heard it in the quality, and rehired — a vanity-metric case study in real time."

### 16. Zillow Offers (AI — failure)
**Facts:** algorithmic price forecasts used to **buy, renovate and resell** homes. **Numbers:** shut down Nov 2021; **$304M inventory write-down and ~$381M loss in Q3 2021**; ~25% staff cut. **Guardrails that could have helped:** exposure caps per market, slower scaling, human review of outliers, stress-testing market turns. **Lesson:** the 90% test in its sharpest form — **small model errors × big irreversible decisions = big losses; size the downside and cap exposure before scaling.** **Cite as:** "Zillow's average accuracy didn't matter; the cost of being wrong on an irreversible bet did."

### 17. Air Canada chatbot (AI — liability)
**Facts (Moffatt v. Air Canada, BC tribunal, reported Feb 2024):** bereavement-fare question; chatbot said the discount could be claimed after travel; real policy said no. Air Canada argued the chatbot was "a separate legal entity"; tribunal rejected it — the airline is responsible for all information on its website and hadn't taken reasonable care of the chatbot's accuracy. **Number: C$812** awarded — small sum, global precedent value. **Lesson:** **your chatbot speaks for you** — ground policy answers in the source of truth, never let a bot invent commitments; add the exact scenario to the golden dataset. **Cite as:** "Air Canada's 'separate legal entity' defence failed over C$812 — you own every word your bot says."

### 18. Amazon recruiting AI (AI — bias)
**Facts (Reuters, Oct 2018):** experimental CV-rating model trained on **~10 years of past applications** (mostly men) learned to penalise CVs containing "women's"; fixes couldn't guarantee no other proxies (postcodes, hobbies, career gaps); project scrapped. Amazon caught it internally — the system worked as designed. **Lesson:** historical data encodes historical decisions; **test outcomes by group before launch and keep humans deciding** hiring. **Cite as:** "Amazon's screener learned the past's bias perfectly — fairness testing belongs in the golden dataset and the go/no-go gate."

### 19. Morgan Stanley (AI — success)
**Facts:** internal GPT-4 assistant over the firm's own research/procedure library + "Debrief" turning consented recorded meetings into CRM notes and draft follow-ups, **advisors review everything**. **Numbers:** **98% of advisor teams actively use it**; document access **20% → 80%**. **Discipline:** every use case passed an evaluation framework (advisors + prompt engineers graded accuracy/coherence; daily regression tests; human review for anything client-facing). **Lesson:** ground it in trusted content, evaluate before launch, build with the users — the positive counterweight to Klarna. **Cite as:** "Morgan Stanley: 98% adoption came from grounding, evals and human review — not from the model choice."

### 20. Slack / Figma / Zoom / Freshdesk (pricing mini-cases)
- **Slack Fair Billing:** pay only for **active** members — a member quiet for **28 days earns a credit**; supports PLG because nobody polices seats. Lesson: the bill follows real use.
- **Figma (2025):** seats priced by **role** — Full $16, Dev $12, Collab $3 (Pro tier, per seat/mo annual) + monthly AI credits. Lesson: people who get less value pay less, so more of the company joins; AI cost is metered because it varies.
- **Zoom:** free group meetings capped at **40 minutes** — the limit arrives exactly when the meeting proves useful. Lesson: place the free-plan limit where value starts.
- **Freshdesk 2026:** first rise in five years — Growth $15→$19, Pro $49→$55, Enterprise $79→$89, same per-agent model, 60–90 days notice, little drama. Lesson: **keep the model, raise the number, follow the four rules — trust survives.**

## 4C · The constructed teaching cases (know their arithmetic)

### CampusPay — payment app (Prioritisation module)
- Opportunity scores (80 students): refund a failed payment **9 + (9−2) = 16 → build**; split a bill 9+5=14; spend history 7+4=11; add money 9+(9−8)=10 → already fine; offers 5+(5−7→0)=5 → leave. Rows 1 and 4 both score Important=9 — the second question separates them by 6.
- CD3 exercise: A QR-pay ₹10/wk 2 wks = **5 → 1st**; B regulator ₹12/wk 4 wks = 3 → 2nd; C refunds ₹8/wk 4 wks = 2 → 3rd; D dark mode ₹2/wk 2 wks = 1 → 4th. Total lost in that order **₹196L** vs gut order B-first **₹212L** → **₹16L saved by order alone**; ₹88L vs the requested order. B (deadline wk 10) finishes wk 6 — legal anyway, but **always check**.
- Buy a Feature round: ₹100 each ×5; refund ₹250 (four clubbed), split ₹150, offers ₹100; analytics ₹200 given up twice; dark mode ₹50 — nobody bought it.

### CampusDesk — college helpdesk (GTM + Finance module)
- TAM ₹60cr → SAM ₹15cr → SOM ₹3cr; bill ₹2,000/mo; ₹50 saved/ticket.
- Value ladder: floor ₹400/mo cost, value ₹25,000/mo (small college), price ₹2,000–2,500. Deal ₹24,000/yr → self-serve (rep quota maths: 150 deals/yr).
- Three-bill table: per-seat Small 16%/Medium 4% of value; per-ticket 10% everywhere; hybrid 8.5–12% and 21% more revenue than seats. Tiers ₹1,000/₹3,000/₹8,000 + ₹4/ticket.
- Freemium: ₹50 free cost, ₹2,500 paid → **break-even ≈ 2%**; target 4%.
- Unit economics: **LTV ₹80,000 · CAC ₹20,000 · 4:1 · payback 12.5 months** (churn 2% → 50-month stay; 4% → ₹40,000, 2:1 → fix first).
- Launch: 10 → 100 → everyone (gates 8/10 weekly · 20/100 paying · payback <13 months). Year-1 P&L: revenue 100L, GP 80L, S&M 100L, op loss **−100L**; burn ₹8.3L/mo; runway 36 months on ₹3cr; break-even 750 colleges vs SOM 1,000. Sensitivity: CAC −20% → +20L; customers +20% → +16L; price +10% → +10L.
- Revenue bridge (Yr-2 group work): 200 +50 +36 −6 −14 = 266 (+33%); **NRR 108%, GRR 90%**; best lever = churn.

### PrepPal — exam-prep app (Measuring module)
- The puzzle: 4.6★, NPS +45, **10/100 active after 30 days** — stars/NPS = what stayers say; 10/100 = what everyone does.
- NPS segments: free 200 answers → +10; paying 50 answers → +50 (±≈19); all 250 → **+18 hides a 40-point gap**.
- A/B plan: sample quiz before sign-up; main = sign-up rate; guardrail = active-7-days; **14,400/group, two full weeks**.
- Payment screen: 60/100 leak → two button tests null → 5 users watched, 4 stopped at "It wants a card. I only use UPI" → add UPI → test the fix.
- Funnel: 1,000 installs → 800 sign-up → **320 first quiz** (biggest leak = onboarding) → 240 trial → 120 pay. Cohorts: Sept onboarding lift 40→55 week-1 retention. Correlation: 3 quizzes/wk-1 → 4× stay rate (hypothesis, then A/B).
- Economics: ₹1L ads → 1,000 sign-ups; churn 10→5% and conversion 10→15% take the return **2× → 4× → 6×** on the same spend.

### MediQueue — clinic queue app (Design module)
- 12 clinics; patients wait hours past the slot; attendants take leave from work; reception updates by hand.
- Goal: "in two years, no attendant takes a day off work to wait." Three sprint questions; **target = the attendant during the wait** (the riskiest moment you can actually change — booking works, the consultation is out of the app's control).
- Economics: build ₹16L (200 person-days) vs sprint ₹3L (35 person-days + incentives); 1-in-3 hit rate; three ideas ₹41L vs ₹48L; **break-even kill rate 18.75%**; the killed idea returns 200 person-days to the roadmap.
- UX: conceptual question first — booking app or waiting app? Accessibility is the core requirement (older users, sunlight, cracked screens, one hand).

---

# EXAM-DAY CHECKLIST (last look before you walk in)

1. **Formulas:** CD3 · opportunity score · freemium break-even · LTV/CAC/payback · NRR/GRR · Rule of 40 · sample size 16p(1−p)/d² · Nielsen 1−(1−0.31)ⁿ · break-even = fixed ÷ contribution · runway = cash ÷ burn.
2. **Rules:** MoSCoW 60% · build once promote everywhere · canary 1→5→25 with numeric abort · Musts/Shoulds/Coulds/Won'ts · 5 safe price-change rules · autonomy ladder · golden-dataset gate.
3. **Bands:** LTV:CAC ≥3 · payback ≤18 months · NRR 100–110 healthy, >120 self-growing · Rule of 40 ≥40 · DORA elite <1 day/<1 hour/~5%.
4. **Sentence bank:** §3.4 — drop two or three into every long answer.
5. **Case bank:** one DevOps case (HealthCare.gov or ShopLane), one design case (GE or Savioke), one measurement case (Bing), one pricing case (Netflix or Unity), one AI case (Air Canada or Zillow), one finance case (Freshworks). Six cases cover every module.
6. **Answer discipline:** S-C-O-C-D-R — classify, constraint, options, criteria, decision, **reversal test**.
