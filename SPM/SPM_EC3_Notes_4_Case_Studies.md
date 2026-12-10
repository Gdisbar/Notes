# SPM EC3 Notes · Part 4 of 4 — CASE STUDIES (facts, numbers, lessons)

> **Closed-book prep.** The evidence bank: real cases with numbers and lessons, plus the course's constructed teaching cases with their arithmetic. Ends with the exam-day checklist. Companion parts: **1 · Concepts** · **2 · Scenario QnA** · **3 · Design-Decision Templates**.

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

## APPENDIX — Exam-day checklist (last look before you walk in)

1. **Formulas:** CD3 · opportunity score · freemium break-even · LTV/CAC/payback · NRR/GRR · Rule of 40 · sample size 16p(1−p)/d² · Nielsen 1−(1−0.31)ⁿ · break-even = fixed ÷ contribution · runway = cash ÷ burn.
2. **Rules:** MoSCoW 60% · build once promote everywhere · canary 1→5→25 with numeric abort · Musts/Shoulds/Coulds/Won'ts · 5 safe price-change rules · autonomy ladder · golden-dataset gate.
3. **Bands:** LTV:CAC ≥3 · payback ≤18 months · NRR 100–110 healthy, >120 self-growing · Rule of 40 ≥40 · DORA elite <1 day/<1 hour/~5%.
4. **Sentence bank:** Part 3 §3.4 — drop two or three into every long answer.
5. **Case bank:** one DevOps case (HealthCare.gov or ShopLane), one design case (GE or Savioke), one measurement case (Bing), one pricing case (Netflix or Unity), one AI case (Air Canada or Zillow), one finance case (Freshworks). Six cases cover every module.
6. **Answer discipline:** S-C-O-C-D-R — classify, constraint, options, criteria, decision, **reversal test**.
