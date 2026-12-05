# EC3 Numerical Question Bank — every calculation that can be asked, with formula, worked answer and traps

**Companion to** `SA_EC3_Notes.md` (Part M formula sheet) and `SA_EC3_QA.md`. The EC3 paper is scenario-driven, but numbers hide inside the scenarios: the 2025 paper's Q4 explicitly demanded "the role of utility-response curves **with numeric example**", and availability, performance, cloud-SLA, MapReduce and CBAM arithmetic can appear inside any question. This file is the complete numerical surface of the course — every formula the study guide lists (its own "All Formulas and Calculations" appendix, Sections 3.1.2, 3.2.5, 5.4, 5.10, 14.2.1, 15.8, 16.3.4, 17.1, 17.6.3, 18.3–18.5.6), each turned into exam-style questions with full solutions.

**The 5-line answer pattern for any numerical question (each line earns marks):**
1. **State the formula** by name/number (even if obvious — the formula is the concept being tested).
2. **Substitute with units** (h, ms, requests/s, utility points).
3. **Compute** (keep 6 decimal places inside availability chains; round only at the end).
4. **Answer with units** and sensible rounding (2 significant places for hours).
5. **One-line interpretation** — which tier dominates, what tactic follows, what the number means for the stakeholder. This line converts a maths answer into an architecture answer.

---

## PART 1 — Master formula sheet (N1–N21)

| # | Formula | Variables & units | Where it comes from |
|---|---|---|---|
| N1 | `A = MTTF / (MTTF + MTTR)` ; `MTBF = MTTF + MTTR` ; so `A = MTTF / MTBF` | Times in hours; A a fraction 0–1 | §3.1.2 Availability |
| N2 | `U = 1 − A = MTTR / (MTTF + MTTR)` | Unavailability; the number that adds up | §3.1.2 |
| N3 | `Downtime/year = U × 8,760 h` ; `Downtime/month(30d) = U × 720 h` | Hours | §3.1.2, §15.8 |
| N4 | `A_series = A₁ × A₂ × … × Aₙ` | All elements must work; result is **below the weakest** | §3.1.2 |
| N5 | `A_parallel = 1 − (1 − A₁)ⁿ` (identical); general `1 − Π(1−Aᵢ)` | Any one suffices; **assumes independent failures** | §3.1.2 |
| N6 | `W = 1 / (μ − λ)` | Mean delay seconds; μ service rate, λ arrival rate, per second, **valid only λ < μ** | §3.2.5 Performance |
| N7 | `ρ = λ / μ` | Utilisation (fraction) | §3.2.5 |
| N8 | `T = h·t_cache + (1−h)·t_db` | Mean access time ms; h = hit ratio | §3.2.5 |
| N9 | `S = 1 / ((1−p) + p/n)` ; ceiling `S_max = 1/(1−p)` | Amdahl speed-up; p = parallel fraction, n = workers | §3.2.5 |
| N10 | `SLA downtime = (1 − SLA) × period` | Period = 8,760 h year / 720 h month | §15.8 Cloud |
| N11 | `Admins = servers / servers-per-administrator` | ≈150 traditional, ≈1,000 large-scale | §14.2.1 Data centre |
| N12 | `Weighted avg = Σ(avgᵢ × countᵢ) / Σ countᵢ` | Reduce-step average; simple mean is **wrong** | §16.3.4 MapReduce |
| N13 | `Blocks = files × ceil(fileSize/blockSize) × replication` | HDFS 128 MB blocks, ×3 default | §16.3 HDFS |
| N14 | `Rank weight: 1, (N−1)/N, (N−2)/N, …` | CBAM step-3 vote weighting | §18.3 CBAM |
| N15 | `y = yₐ + (y_b − yₐ)·(x − xₐ)/(x_b − xₐ)` ; **clamp at desired** | Utility interpolation, response→utility only | §18.5.6 |
| N16 | `b = U_expected − U_current` ; `B = Σ(bⱼ × Wⱼ)` | Benefit in utility points; **negative gains included** | §18.3 |
| N17 | `VFC = B / C` | Value for cost; rank by this, **not** by B | §18.4 |
| N18 | `Votes = 0.30 × consolidated scenarios` | Per stakeholder in the QAW | §5.4 QAW |
| N19 | `Total effort = paper-design hours / 0.40` | Paper design ≈ 40% of schedule | §17.1 Estimation |
| N20 | `RE = loss × probability` ; `RE_reduction = RE_before − RE_after` | Risk exposure; reduction is a testability response measure | §17.6.3 |
| N21 | `Sweet spot = min(up-front + rework)` | ≈40% of schedule (large), ≈20% (medium), ≈0 (small) | §5.10 How much architecture |

**The "nines" conversion table (memorise the year column):**

| Availability | Unavailability | Downtime/year | Downtime/30-day month |
|---|---|---|---|
| 99% | 0.01 | 87.6 h (3.65 days) | 7.2 h |
| 99.9% | 0.001 | 8.76 h | 43.2 min |
| 99.99% | 0.0001 | 52.56 min | 4.32 min |
| 99.999% | 0.00001 | 5.26 min | 25.9 s |
| 99.9999% | 0.000001 | 31.5 s | 2.59 s |

Rule: each added nine divides allowed downtime by ten — at 99.999% one six-minute outage in a year breaks the target, so detection and recovery must be automatic.

---

## PART 2 — Topic A: Availability arithmetic (10 questions)

### A1. Availability of a single element from MTTF/MTTR
**Question.** A payment service runs on one server with MTTF = 1,200 h and MTTR = 3 h. Compute availability, unavailability, and expected downtime per year and per 30-day month.
**Formula.** N1, N2, N3.
**Solution.**
- A = 1,200/(1,200+3) = 1,200/1,203 = **0.997506** (99.7506%)
- U = 1 − A = 3/1,203 = 0.002494 (0.2494%)
- Downtime/year = 0.002494 × 8,760 ≈ **21.8 h**; per month = 0.002494 × 720 ≈ **1.80 h**
**Answer.** A ≈ 99.75%; about 21.8 h down per year, 1.8 h per month.
**Trap.** Don't round A to 99.75% *before* multiplying — 0.0075 vs 0.002494 is a 3× error. Interpretation line: "roughly one working day of outage per year; a heartbeat + failover tactic attacks the 3 h MTTR."

### A2. Three tiers in series (the study-guide worked example)
**Question.** A booking service has three tiers in series: web 99.95%, application 99.9%, database 99.9%. Find system availability and yearly downtime.
**Formula.** N4 then N3.
**Solution.**
- A_series = 0.9995 × 0.999 × 0.999 = 0.9985005 × 0.999 = **0.997502** (99.7502%)
- Downtime = (1 − 0.997502) × 8,760 = 0.002498 × 8,760 ≈ **21.9 h/year**
**Answer.** 99.75%; ≈ 21.9 h/year.
**Key line for marks:** the system is *less* available than its weakest single tier (99.75 < 99.9) — series multiplication always punishes.

### A3. Duplicate the weakest tier (active redundant pair)
**Question.** Repeat A2 but with the database duplicated as an independent active pair (either copy can serve).
**Formula.** N5 for the pair, then N4, N3.
**Solution.**
- DB pair: A = 1 − (1 − 0.999)² = 1 − 0.000001 = 0.999999
- System = 0.9995 × 0.999 × 0.999999 = 0.9985005 × 0.999999 = **0.9984995** (99.85%)
- Downtime = 0.0015005 × 8,760 ≈ **13.1 h/year** (down from 21.9 h)
**Answer.** ≈ 99.85%; ≈ 13.1 h/year.
**Interpretation (the marks):** redundancy is worth most where it removes the **largest unavailability term**; the remaining ~13 h now comes mainly from the web and application tiers. Caveat line: assumes independent failures and a reliable fault detector/failover.

### A4. Improving MTTR with detection tactics (heartbeat + failover)
**Question.** A service has MTTF = 1,000 h, MTTR = 2 h. (a) Availability and downtime? (b) A heartbeat monitor with automatic failover cuts MTTR to 3 min (0.05 h). New availability and downtime? (c) The failure rate did not change — why did availability improve?
**Formula.** N1, N3.
**Solution.**
- (a) A = 1,000/1,002 = 0.998004; downtime = 0.001996 × 8,760 ≈ **17.5 h/year**
- (b) A = 1,000/1,000.05 = 0.999950 (99.995%); downtime = 0.00005 × 8,760 ≈ **0.44 h ≈ 26 min/year**
- (c) Availability = uptime ÷ (uptime + repair). Detection/recovery tactics shorten the *repair* half of the cycle, so they raise availability exactly as prevention tactics that lengthen MTTF do.
**Answer.** (a) 99.80%, 17.5 h; (b) 99.995%, ~26 min; (c) because A depends on both MTTF and MTTR (formula N1 has both).
**Trap.** Saying "failover prevents failures" — it does not; it shortens outages (masking, not prevention).

### A5. Converting "nines" to real time
**Question.** A vendor quotes 99.99% availability. Express the allowed downtime per year and per 30-day month, and state what one more nine would give.
**Formula.** N3 (or the nines table).
**Solution.**
- U = 0.0001 → year: 0.0001 × 8,760 = 0.876 h = **52.56 min**; month: 0.0001 × 720 = 0.072 h = **4.32 min**
- One more nine (99.999%): 5.26 min/year, 25.9 s/month — **ten times tighter**.
**Exam line:** at 99.999% a single 6-minute outage consumes more than the whole year's budget → recovery must be automatic, not manual.

### A6. Parallel pair of weak elements
**Question.** Two independent cache nodes, each 99% available, work as an active pair (either suffices). Pair availability and yearly downtime? What assumption makes this result valid, and what breaks it?
**Formula.** N5.
**Solution.**
- A = 1 − (1 − 0.99)² = 1 − 0.0001 = **0.9999** (99.99%); downtime ≈ 0.876 h ≈ **53 min/year**
- Assumption: **independent failures**. Broken by: both VMs on one host/rack/zone, shared network, common configuration error, correlated load spike — the pair fails together and availability collapses toward 99% again. Mitigation: separate fault domains (availability zones).
**Trap.** The formula is not a free lunch: examiners reward naming independence and the switch-over mechanism.

### A7. Four identical tiers in series (and the addition shortcut)
**Question.** Four tiers, each 99.9%, in series. Exact availability? Compare with the shortcut of summing unavailabilities.
**Formula.** N4, N2.
**Solution.**
- Exact: A = 0.999⁴ = 0.996006 (99.6006%); downtime = 0.003994 × 8,760 ≈ **35.0 h/year**
- Shortcut: U ≈ 4 × 0.001 = 0.004 → 35.04 h. For small U values, unavailabilities of series elements **add** (multiplying availabilities ≈ adding unavailabilities) — use it to sanity-check, present the product as the answer.
**Answer.** ≈ 99.60%, ≈ 35 h/year.
**Why it matters:** shows how fast series chains decay — every extra 99.9% tier costs ≈ 8.76 h/year.

### A8. Mixed series + parallel (pair behind a web tier)
**Question.** A web tier with 99.9% availability fronts an application pair, each instance 99%. Find system availability and downtime.
**Formula.** N5 then N4.
**Solution.**
- App pair: 1 − (1 − 0.99)² = 0.9999
- System = 0.999 × 0.9999 = **0.9989001** (99.890%)
- Downtime = 0.0010999 × 8,760 ≈ **9.6 h/year**
**Answer.** ≈ 99.89%, ≈ 9.6 h/year. The single web tier now dominates the unavailability budget (8.76 of the 9.6 h) — the next improvement must target the web tier, not the pair.

### A9. MTBF, and reading unavailability from it
**Question.** A component fails on average every 2,000 h of service and takes 2 h to repair. Give MTBF, availability, unavailability and yearly downtime.
**Formula.** N1 (MTBF relation), N2, N3.
**Solution.**
- MTBF = MTTF + MTTR = 2,000 + 2 = **2,002 h**
- A = MTTF/MTBF = 2,000/2,002 = **0.999001**; U = MTTR/MTBF = 2/2,002 = 0.000999
- Downtime = 0.000999 × 8,760 ≈ **8.75 h/year** (≈ the 99.9% row)
**Trap.** MTBF = MTTF + MTTR for a repairable system; texts that use MTBF for the uptime part differ negligibly only when MTTR is small — apply one reading consistently, and say so.

### A10. The strategic insight: halve MTTR vs double MTTF
**Question.** A service has MTTF = 2,000 h, MTTR = 2 h (U = 2/2,002 ≈ 0.000999). The team can either double MTTF to 4,000 h or halve MTTR to 1 h. Compare unavailability and yearly downtime, and state the general lesson.
**Formula.** N1, N2, N3.
**Solution.**
- Double MTTF: U = MTTR/(MTTF+MTTR) = 2/4,002 = 0.0004998 → 4.38 h/year
- Halve MTTR: U = 1/2,001 = 0.0004998 → 4.38 h/year — **identical** (2/4002 = 1/2001 exactly).
- General lesson: when MTTR ≪ MTTF, U ≈ MTTR/MTTF, so **halving MTTR halves downtime exactly as doubling MTTF does** — detection/recovery tactics are worth as much as prevention tactics, and usually cost far less.
**Exam gold.** This is the justification for spending on heartbeat/monitoring/rollback rather than on more reliable hardware.

---

## PART 3 — Topic B: Performance arithmetic (7 questions)

### B1. Queueing delay at moderate load
**Question.** A server processes 100 requests/s (μ = 100). Requests arrive at λ = 50/s. Find utilisation and mean response time.
**Formula.** N6, N7.
**Solution.**
- ρ = λ/μ = 50/100 = **50%**
- W = 1/(μ − λ) = 1/(100 − 50) = 1/50 = 0.02 s = **20 ms**
**Answer.** 50% utilised, ~20 ms mean delay.
**Validity line:** W = 1/(μ−λ) holds only while λ < μ; as λ → μ the delay explodes (see B3).

### B2. Near saturation
**Question.** The same server (μ = 100) now receives λ = 95/s. New utilisation and delay? Compare with B1.
**Formula.** N6, N7.
**Solution.**
- ρ = 95/100 = **95%** — load rose less than 2× (50→95)
- W = 1/(100 − 95) = 1/5 = 0.2 s = **200 ms** — delay rose **tenfold**.
**Answer.** 95%, 200 ms.
**Interpretation (marks):** response time is non-linear in load; near saturation, small demand growth destroys latency. This is the numeric case for the tactics *limit event response* and *bound queue sizes*, or *increase resources* (raise μ / add replicas).

### B3. The cliff
**Question.** For the same server, compute W at λ = 99/s, and state what happens as λ → 100 and beyond.
**Formula.** N6.
**Solution.**
- W = 1/(100 − 99) = 1 s = 1,000 ms — **fifty-fold** vs B1's 20 ms, for 2× the load.
- At λ = μ the formula divides by zero: the queue grows without bound; beyond μ the server is unstable. Overload must be handled architecturally — refuse/shed politely (bound queue sizes), degrade, or add capacity — not by hoping.
**Answer.** 1 s; the system saturates at λ = μ.

### B4. Mean access time with a cache (and the reverse question)
**Question.** A cache answers in 1 ms; the database in 20 ms. (a) With hit ratio h = 0.9, find the mean access time. (b) What hit ratio is needed to keep mean access time ≤ 5 ms?
**Formula.** N8.
**Solution.**
- (a) T = 0.9×1 + 0.1×20 = 0.9 + 2 = **2.9 ms**
- (b) Solve h·1 + (1−h)·20 ≤ 5 → 20 − 19h ≤ 5 → h ≥ 15/19 ≈ **0.789 (78.9%)**
**Answer.** (a) 2.9 ms; (b) h ≥ ~78.9%.
**Why the reverse version is asked:** it shows you can reason *from a requirement to a design parameter* (the hit ratio the cache must achieve), not just plug numbers — that is architecture, not arithmetic.

### B5. Cache variant with asymmetric costs
**Question.** An edge cache answers in 0.5 ms; the origin database in 40 ms. With h = 0.95, mean access time?
**Formula.** N8.
**Solution.** T = 0.95×0.5 + 0.05×40 = 0.475 + 2 = **2.475 ms**.
**Interpretation:** even a 5% miss rate dominates the mean because the miss path is 80× slower — improving the miss path (or h) matters more than shaving the hit path.

### B6. Amdahl's speed-up, ceiling, and workers needed
**Question.** A pipeline has a parallel fraction p = 0.8 (the rest is inherently serial). (a) Speed-up with n = 4 workers? (b) The theoretical ceiling? (c) How many workers are needed to reach speed-up 4?
**Formula.** N9.
**Solution.**
- (a) S = 1/(0.2 + 0.8/4) = 1/(0.2 + 0.2) = **2.5**
- (b) S_max = 1/0.2 = **5** (as n → ∞)
- (c) 1/(0.2 + 0.8/n) = 4 → 0.2 + 0.8/n = 0.25 → 0.8/n = 0.05 → n = **16**
**Answer.** 2.5×; ceiling 5×; 16 workers.
**Architecture line:** the serial 20% caps all scaling — buy parallelism only up to the point where p/n is no longer the dominant term; beyond n = 16 extra workers waste money (this is the economics of scaling out).

### B7. Demand control by sampling rate
**Question.** An IoT gateway ingests 20 sensors × 100 samples/s × 200 bytes. The manage-sampling-rate tactic cuts sampling to 25/s (fidelity loss accepted). Compute the data rate before and after and the percentage reduction.
**Formula.** Direct arithmetic (demand-control tactic).
**Solution.**
- Before: 20 × 100 × 200 = **400,000 B/s** (400 KB/s)
- After: 20 × 25 × 200 = **100,000 B/s** (100 KB/s) — a **75% reduction**.
**Exam line:** manage-sampling-rate is the cheapest performance tactic because it removes work before it arrives; acceptable only while lost fidelity does not matter (state the trade-off).

---

## PART 4 — Topic C: Cloud arithmetic (4 questions)

### C1. SLA promise to real minutes
**Question.** A cloud vendor's SLA promises 99.95% monthly uptime. Convert to downtime per 30-day month and per year.
**Formula.** N10.
**Solution.**
- Month: 0.0005 × 720 = 0.36 h = **21.6 min/month**
- Year: 0.0005 × 8,760 = **4.38 h/year**
**Exam line:** this is the arithmetic behind "the cloud is reliable but not perfectly reliable" — and the SLA covers the *platform*, not your application.

### C2. Chained cloud services in series
**Question.** Your application depends on two independent managed services, each with 99.95% availability (e.g., a queue and a storage service). What availability does the dependency chain have, and what does it teach about service composition?
**Formula.** N4, N3.
**Solution.**
- A = 0.9995 × 0.9995 = **0.99900025** (99.900025%)
- Downtime = 0.00099975 × 8,760 ≈ **8.76 h/year**
**Answer.** ≈ 99.9% — each added 99.95% dependency costs another ≈ 4.4 h/year of compound risk.
**Interpretation:** dependencies compose by series multiplication; minimise critical dependencies, or cache/degrade around them (graceful degradation keeps core service when a dependency is down).

### C3. Administrators per server (economies of scale)
**Question.** A traditional data centre manages ≈150 servers per administrator; a hyperscale cloud operator ≈1,000. Compute the administrator count for a 10,000-server fleet under each model and the saving.
**Formula.** N11.
**Solution.**
- Traditional: 10,000/150 = 66.7 → **≈67 administrators**
- Hyperscale: 10,000/1,000 = **10 administrators**
- Saving: **≈57 administrators** (85%).
**Exam line:** automation is *why* the cloud is cheaper (one of the three economic reasons) — the same workload needs one-sixth the operations staff, and the residual staff cost is the provider's, amortised across tenants.

### C4. Platform SLA ≠ application availability
**Question.** A platform promises 99.99% uptime; your application deployed on it as a single instance has its own software availability of 99.9% (bugs, bad deploys, memory leaks requiring restart). What does the *user* experience, and what arithmetic proves it?
**Formula.** N4, N3.
**Solution.**
- User-visible A = 0.9999 × 0.999 = **0.9989001** (99.89%) → ≈ **9.6 h/year**
- The vendor's SLA compensates only platform downtime; your 8.76 h of application-caused downtime is yours.
**Answer.** ≈ 99.89%, ≈ 9.6 h/year.
**Fixes (name the tactics):** active redundancy (2+ instances across zones), rolling deployment (rollback), health monitoring — availability is architected, not bought.

---

## PART 5 — Topic D: MapReduce & HDFS arithmetic (4 questions)

### D1. The reduce-step weighted average (the classic)
**Question.** Server 1 reports an average page load of 10 s over 100 visits; server 2 reports 20 s over 300 visits. The reduce step combines the two (avg, count) pairs. Compute the correct global average and show why the simple mean fails.
**Formula.** N12.
**Solution.**
- Weighted: (10×100 + 20×300)/(100+300) = (1,000 + 6,000)/400 = 7,000/400 = **17.5 s**
- Simple mean: (10+20)/2 = 15 s — **wrong**, because it treats a 100-visit sample as equal to a 300-visit sample.
**Answer.** 17.5 s.
**Exam framing:** this is *the* 2-mark MapReduce calculation — map emits (average, count); reduce computes Σ(avg×count)/Σ(count). Say "weighted by visit count" in words too.

### D2. Three-mapper variant
**Question.** Three mappers emit (avg, visits): (12 s, 200), (18 s, 300), (9 s, 100). Compute the reduced average.
**Formula.** N12.
**Solution.**
- (12×200 + 18×300 + 9×100)/(200+300+100) = (2,400 + 5,400 + 900)/600 = 8,700/600 = **14.5 s**
**Trap.** Check the denominator: 600, not 3.

### D3. Combiner arithmetic (shuffle-traffic saving)
**Question.** Three mappers each emit four (hashtag, 1) pairs — 12 pairs total: A: (#Tech,1)(#AI,1)(#Tech,1)(#Sports,1); B: (#AI,1)(#Tech,1)(#AI,1)(#Music,1); C: (#Sports,1)(#Tech,1)(#Music,1)(#Tech,1). (a) What does a combiner on each mapper emit, and how many pairs cross the network? (b) What percentage of shuffle traffic is saved? (c) Verify the reducer totals still balance.
**Formula.** Local reduce (combiner) semantics.
**Solution.**
- (a) Combiner = local reduce before shuffle: A → (#Tech,2)(#AI,1)(#Sports,1) = 3 pairs; B → (#AI,2)(#Tech,1)(#Music,1) = 3; C → (#Sports,1)(#Tech,2)(#Music,1) = 3. **9 pairs** cross the network instead of 12.
- (b) Saving = 3/12 = **25%**.
- (c) Final counts: #Tech 5, #AI 3, #Sports 2, #Music 2 → 5+3+2+2 = 12 ✓ — every emitted occurrence is still counted.
**Exam line:** the combiner is an optimisation only; it must be commutative/associative-safe, and it cannot replace the reducer because keys still span mappers.

### D4. HDFS block and capacity arithmetic
**Question.** A cluster stores 10 files of 300 MB each. HDFS block size is 128 MB with default replication 3. Compute blocks per file, total block replicas, and approximate raw storage consumed (ignore rack-level nuance).
**Formula.** N13.
**Solution.**
- Blocks/file = ceil(300/128) = **3**
- Total blocks = 10 × 3 = **30**; with ×3 replication = **90 block replicas**
- Raw storage ≈ 90 × 128 MB = **11,520 MB ≈ 11.5 GB** (vs 3 GB logical × 3 = 9 GB; the ≈2.5 GB gap is last-block padding inside fixed-size blocks).
**Answer.** 3, 30, 90, ≈ 11.5 GB raw.
**Exam line:** name 128 MB / ×3 as the defaults, and note why big blocks: fewer metadata entries in the NameNode and less seek overhead per unit data.

---

## PART 6 — Topic E: CBAM economics (7 questions)

*EC3's Q4 is CBAM economics with an explicit numeric example — this topic is the highest-probability numerical surface in the paper.*

### E1. Rank weights from votes
**Question.** Four architectural scenarios receive stakeholder votes 40, 30, 20, 10. Assign CBAM rank weights using the book's convention.
**Formula.** N14.
**Solution.** Order by votes → ranks 1–4 get weights **1, 3/4, 1/2, 1/4** (highest = 1; next (N−1)/N; and so on).
**Note for marks:** some treatments weight by votes/top-votes (40/40=1, 30/40=0.75, …) — same numbers here because votes are evenly spaced; state whichever convention you use and stay consistent within the analysis.

### E2. Benefit with a negative utility gain, then VFC
**Question.** Three prioritised scenarios have weights (1, 2/3, 1/3). Strategy X changes expected utilities with gains (+30, +10, −10) utility points; cost = 100. Compute total benefit B and value for cost VFC.
**Formula.** N16, N17.
**Solution.**
- B = 30×1 + 10×(2/3) + (−10)×(1/3) = 30 + 6.67 − 3.33 = **33.33 points**
- VFC = 33.33/100 = **0.33 points per cost unit**
**Trap:** forgetting the negative gain (a scenario that gets *worse* — e.g., latency sacrificed for throughput — must subtract, not be ignored).

### E3. Utility interpolation (response → utility)
**Question.** Current latency 0.5 s has utility 80; the desired 1.5 s has utility 50 (stakeholders tolerate slower responses to buy other qualities). An architectural strategy is expected to deliver 0.7 s. What utility does it earn?
**Formula.** N15.
**Solution.**
- y = 80 + (50 − 80) × (0.7 − 0.5)/(1.5 − 0.5) = 80 − 30 × 0.2 = **74**
**Traps:** (i) interpolation runs *response → utility*, never the reverse; (ii) the curve can descend — the formula handles the reversed axis automatically because both differences go negative; (iii) interpolate only *between* the bracketing points (see E4 for the clamp).

### E4. Interpolation with the clamp rule
**Question.** Current availability 99.5% has utility 40; desired 99.9% has utility 85. A strategy is expected to deliver 99.92%. What utility do you record?
**Formula.** N15 + clamp rule.
**Solution.**
- 99.92 > 99.9 (the desired level) — the expected response **exceeds the curve**. Do **not** extrapolate: utility = **85**.
- (For contrast: 99.8% would give 40 + (85−40)×(99.8−99.5)/(99.9−99.5) = 40 + 45×0.75 = **73.75**.)
**Why:** the utility curve is elicited only between current and desired responses; beyond the desired point the stakeholder gains nothing they asked for, so extra quality earns zero extra utility — but still costs money (and that asymmetry is exactly what VFC exposes).

### E5. Budget allocation by VFC (the NASA-ECS pattern)
**Question.** Three strategies, all independent: X (cost 1,200, benefit 950), Y (cost 800, benefit 500), Z (cost 400, benefit 275). Budget = 1,600. Rank by VFC, allocate the budget, and show why ranking by benefit alone gives a worse (or infeasible) outcome.
**Formula.** N17, then greedy allocation.
**Solution.**
- VFC: X = 950/1,200 = **0.792**; Z = 275/400 = **0.688**; Y = 500/800 = **0.625**
- Rank: X > Z > Y. Take X (remaining 400) → take Z (remaining 0). Chosen: **X + Z**, total benefit **1,225**.
- By benefit alone: Y (500) would rank ahead of Z; X+Y costs 2,000 > budget — infeasible — and the feasible benefit-greedy set (X alone, or Y+Z = 775) is worse than 1,225.
**Answer.** X then Z; 1,225 benefit points within 1,600.
**Exam line:** VFC exposes exactly the case "more total benefit is not worth proportionally more cost"; the final choice still belongs to the stakeholders (with their risk aversion) — the ratio informs, it does not decide.

### E6. A complete mini-CBAM: two strategies, interpolation inside
**Question.** Scenario S-latency: current response 2.0 s (utility 30), desired 0.5 s (utility 90), weight 1. Scenario S-avail: current 99.5% (utility 40), desired 99.9% (utility 85), weight 1. Strategy S₁ improves latency to an expected 1.0 s (cost 200) but does not touch availability; Strategy S₂ improves availability to 99.8% (cost 150) but not latency. Compute each strategy's interpolated utility, benefit and VFC; which do you fund first?
**Formula.** N15 → N16 → N17.
**Solution.**
- S₁: U = 30 + (90−30)×(2.0−1.0)/(2.0−0.5) = 30 + 60×(1/1.5) = **70**; b = 70−30 = 40; B = 40×1 = 40; VFC = 40/200 = **0.20**
- S₂: U = 40 + (85−40)×(99.8−99.5)/(99.9−99.5) = 40 + 45×0.75 = **73.75**; b = 33.75; B = 33.75; VFC = 33.75/150 = **0.225**
- Fund **S₂ first** (0.225 > 0.20); with the remaining budget, S₁.
**Marks:** you must show the interpolation *per scenario affected*, the benefit sum, and the ratio — three steps, each scored. State the assumption that strategies are independent (S₁ does not change S-avail's curve, and vice versa).

### E7. Why VFC and not "more benefit" or "net benefit"
**Question.** Strategy X: benefit 33.3 points, cost 100. Strategy Y: benefit 36 points, cost 200. Rank the two by (a) benefit alone, (b) net benefit (B − C), (c) VFC — and state which ranking is defensible and why.
**Formula.** N17.
**Solution.**
- (a) By benefit: Y (36) > X (33.3) → Y first — **misleading**: a 10%-larger benefit costs twice as much.
- (b) By net benefit: X = 33.3 − 100 = −66.7; Y = 36 − 200 = −164 → X first, but the subtraction mixes incommensurable units (utility points minus cost units) and yields numbers with no decision meaning.
- (c) VFC: X = 33.3/100 = **0.333**; Y = 36/200 = **0.180** → **X first**, and the ratio *explains* the ranking: X buys 0.333 points per cost unit, Y only 0.180.
**Answer.** VFC is benefit ÷ cost — **not** net benefit and not a financial return with cancellable units; it has meaning only *within one analysis* (the NASA case calls the same ratio "ROI"). The ratio informs the ranking; stakeholders still make the decision (step 9).

---

## PART 7 — Topic F: Process & estimation numbers (4 questions)

### F1. QAW voting arithmetic
**Question.** After consolidation, a Quality Attribute Workshop has produced 20 scenarios. How many votes does each stakeholder receive? What if the count is 24?
**Formula.** N18.
**Solution.**
- 0.30 × 20 = **6 votes** per stakeholder
- 0.30 × 24 = 7.2 → **≈7 votes** (round to whole votes and say so).
**Exam line:** voting concentrates stakeholder attention on the scenarios that become the ASRs — the 30% rule keeps the priority set small enough to design for.

### F2. Top-down effort estimation (the 40% rule)
**Question.** A top-down estimate assumes paper design consumes 150 components × 4 hours each, and that this paper design is 40% of the total schedule. (a) Total estimated effort? (b) Inverse: if the total budget is 2,000 h, how many hours may paper design consume?
**Formula.** N19.
**Solution.**
- (a) Paper design = 150 × 4 = 600 h; total = 600/0.40 = **1,500 h**
- (b) 0.40 × 2,000 = **800 h** for paper design.
**Trap:** the 40% is the *share*, not a multiplier on the total — divide when going design→total, multiply when going total→design.

### F3. Risk exposure (and its reduction as a response measure)
**Question.** A latent defect in a payment module would cost ₹4,00,000 if it reaches production, with probability 0.05. A testability investment (assertions, contract testing) cuts the probability to 0.01 and costs ₹5,000 (in the same units). Compute exposure before and after, the reduction, and the net gain.
**Formula.** N20.
**Solution.**
- RE_before = 4,00,000 × 0.05 = **20,000**
- RE_after = 4,00,000 × 0.01 = **4,000**
- Reduction = 20,000 − 4,000 = **16,000**; net gain = 16,000 − 5,000 = **11,000** → fund it.
**Exam gold:** "reduction in risk exposure" is a legitimate *response measure* for testability scenarios — it lets you argue an internal quality in money, which is exactly the bridge to CBAM-style economics.

### F4. The sweet spot (how much up-front architecture)
**Question.** State the sweet spot for (a) a large system, (b) a medium system, (c) a 10-KSLOC prototype, and compute the up-front allowance for a large project with a 100-working-day schedule.
**Formula.** N21.
**Solution.**
- (a) ≈ **40%** of schedule; (b) ≈ **20%**; (c) ≈ **0** (essentially none — prototyping *is* the architecture exploration).
- (a) applied: 0.40 × 100 = **40 working days** of up-front architecture and risk resolution.
**Reasoning line:** total cost = up-front work + later rework; up-front investment reduces rework, and the sweet spot is the minimum of the sum. The larger the project, the more rework it risks, so the optimum moves right. (COCOMO II models this as the RESL factor.)

---

## PART 8 — Timed practice set (10 questions, target 45 minutes)

*Do these closed-book, formula sheet hidden, then mark with the solutions. Exam-style: each is worth 5 marks unless split.*

**P1.** A service has MTTF = 3,000 h and MTTR = 4 h. Compute availability and downtime per year. State the tactic that would attack your number.

**P2.** Three tiers in series: 99.9%, 99.7%, 99.9%. System availability and yearly downtime?

**P3.** In P2's system, the 99.7% tier is duplicated as an independent active pair. New availability, downtime, and hours saved per year? What assumption does your answer rest on?

**P4.** A server handles μ = 200 requests/s; arrivals are λ = 180/s. Mean delay and utilisation? What happens at λ = 190?

**P5.** A cache answers in 0.5 ms, the database in 25 ms. What hit ratio keeps mean access time ≤ 4 ms?

**P6.** A job has parallel fraction p = 0.75. Speed-up with 5 workers? The ceiling? Is buying 10 workers sensible?

**P7.** Two mappers emit (avg, visits): (14 s, 250) and (6 s, 150). Compute the reduced average and explain why the simple mean is wrong.

**P8.** Two strategies, one scenario weighted 1.0 and one weighted 0.5. Strategy P gains (+25, −6), cost 50. Strategy Q gains (+15, +8), cost 40. Compute B and VFC for both; which do you fund first?

**P9.** Current response 3 s has utility 60; desired 1 s has utility 95. A strategy is expected to deliver 2 s. Interpolated utility? Benefit if weight = 1? VFC if cost = 40?

**P10.** A QAW consolidates 30 scenarios; a top-down estimate covers 120 components at 5 h each with paper design at 40% of schedule. Compute (a) votes per stakeholder, (b) total estimated effort.

---

### Solutions to the practice set

**P1.** A = 3,000/3,004 = 0.998668 (99.8668%); U = 4/3,004 = 0.001332; downtime = 0.001332 × 8,760 ≈ **11.7 h/year**. Tactic line: heartbeat + automatic failover to cut the 4 h MTTR (or active redundancy to mask the outage entirely). *(Formula N1, N3.)*

**P2.** A = 0.999 × 0.997 × 0.999 = 0.996003 × 0.999 = 0.995007 (99.5007%); downtime = 0.004993 × 8,760 ≈ **43.7 h/year**. The system is below the weakest tier (99.7). *(N4, N3.)*

**P3.** Pair = 1 − 0.003² = 0.999991. System = 0.999 × 0.999991 × 0.999 = **0.997992** (99.7992%); downtime ≈ **17.6 h/year**; saving ≈ 43.7 − 17.6 ≈ **26.1 h/year**. Rests on **independent failures** and a working failover switch (separate fault domains). *(N5, N4, N3.)*

**P4.** ρ = 180/200 = **90%**; W = 1/(200−180) = 1/20 = 0.05 s = **50 ms**. At λ = 190: W = 1/10 = **100 ms** — doubling again for a 5% load rise; at λ = 200 the queue is unbounded. Name *bound queue sizes / limit event response / increase resources*. *(N6, N7.)*

**P5.** Solve 0.5h + 25(1−h) ≤ 4 → 25 − 24.5h ≤ 4 → h ≥ 21/24.5 ≈ **85.7%**. *(N8.)*

**P6.** S = 1/(0.25 + 0.75/5) = 1/(0.25+0.15) = **2.5**; ceiling = 1/0.25 = **4**. With 10 workers: 1/(0.25+0.075) ≈ 3.08 — still under the 4× ceiling, so extra workers buy progressively less; 10 workers is only sensible if cheap (the serial 25% caps everything). *(N9.)*

**P7.** (14×250 + 6×150)/(250+150) = (3,500+900)/400 = 4,400/400 = **11 s**. Simple mean = 10 s — wrong because it ignores that the 14 s server carries 250 of the 400 visits (weighting by counts is what the reduce step does). *(N12.)*

**P8.** B_P = 25×1 + (−6)×0.5 = 25 − 3 = **22**; VFC_P = 22/50 = **0.44**. B_Q = 15×1 + 8×0.5 = **19**; VFC_Q = 19/40 = **0.475**. Fund **Q first** (0.475 > 0.44) even though P's gross gain (25) is bigger — Q is cheaper per utility point and has no negative side effect. *(N16, N17.)*

**P9.** U = 60 + (95−60)×(3−2)/(3−1) = 60 + 35×0.5 = **77.5**; b = 77.5 − 60 = 17.5; B = 17.5; VFC = 17.5/40 = **0.4375**. *(N15, N16, N17.)*

**P10.** (a) 0.30 × 30 = **9 votes**; (b) paper design = 120 × 5 = 600 h → total = 600/0.40 = **1,500 h**. *(N18, N19.)*

---

## PART 9 — The trap list (each of these has cost real candidates real marks)

1. **Adding percentages in series.** Series elements *multiply* availabilities (or ≈ *add* small unavailabilities). 0.99 + 0.99 ≠ anything; 0.99 × 0.99 = 0.9801.
2. **Averaging averages.** The reduce step weights by counts: Σ(avg×count)/Σ(count). The simple mean of (10, 20) is 15 but the true answer (D1) is 17.5.
3. **Extrapolating utility.** Interpolate only between current and desired responses; beyond desired, clamp at the desired utility (E4). State the clamp out loud.
4. **Ranking by benefit instead of VFC.** B ranks *what* stakeholders value; VFC ranks *what to buy first*. The NASA case's whole point is the VFC order (E5).
5. **MTBF vs MTTF.** MTBF = MTTF + MTTR for repairable systems; A = MTTF/MTBF. Mixing the loose reading into a strict calculation shifts your answer.
6. **Silent independence.** Every parallel-redundancy answer must state: independent failures + working detection/switch-over. Correlated failure (same rack, same bug, same config) voids the formula.
7. **Wrong period.** 8,760 h/year; 720 h/30-day month. "Per year" answers built on 365×24 vs "per month" on 720 — mixing them is a classic 2-mark leak.
8. **CAP availability ≠ uptime availability.** CAP's A is "surviving nodes keep serving during a partition"; the quality attribute's A is a uptime percentage. Say which one a number refers to.
9. **Premature rounding.** Keep 6 decimals through availability chains; round only the final downtime. (0.997502 vs a rounded 0.9975 changes hours.)
10. **Units in queueing.** μ and λ must be in the *same* time unit; W comes out in seconds — convert to ms before comparing with a latency target.
11. **λ ≥ μ.** W = 1/(μ−λ) is undefined/negative — the right answer is "the system saturates; queues grow without bound; demand must be controlled or capacity added."
12. **Forgetting negative gains.** CBAM benefit sums include scenarios that get *worse* (−10 × its weight) — dropping them inflates B.
13. **Amdahl's ceiling.** No number of workers beats 1/(1−p); a plan promising more is wrong on sight.
14. **VFC unit confusion.** VFC = B/C has units "utility points per cost unit" and is comparable *only within one analysis* — never across projects.

---

## PART 10 — 60-second memory sheet (read before entering the hall)

- **Availability:** A = MTTF/(MTTF+MTTR); series ×, pair 1−(1−A)²; down/y = U×8,760; down/mo = U×720. Nines: 99→87.6 h, 99.9→8.76 h, 99.99→52.6 min, 99.999→5.26 min/y.
- **Halving MTTR = doubling MTTF** on downtime (U ≈ MTTR/MTTF) — detection/recovery tactics pay like prevention.
- **Queueing:** ρ = λ/μ; W = 1/(μ−λ); 50→95% load = 10× delay; λ→μ = collapse. Cache T = h·t_c + (1−h)·t_db (h from requirement: solve for h).
- **Amdahl:** S = 1/((1−p)+p/n); ceiling 1/(1−p); workers for target S: solve for n.
- **Cloud:** SLA→minutes: U×720; chained services multiply; admins = servers/150 (or /1,000); platform SLA ≠ app availability.
- **MapReduce:** reduce average = Σ(avg×count)/Σ(count); combiner cuts shuffle pairs locally (verify totals still balance); HDFS blocks = files×ceil(size/128 MB)×3.
- **CBAM:** weight ranks 1, (N−1)/N…; b = U_exp − U_cur (negatives included); B = Σ b×W; VFC = B/C; interpolate y = yₐ+(y_b−yₐ)(x−xₐ)/(x_b−xₐ), clamp at desired; spend budget in VFC order.
- **Process:** QAW votes = 0.30×scenarios; total effort = paper design/0.40; RE = loss×prob (reduction = before−after); sweet spot ≈ 40% large / 20% medium / ~0 small.
- **Answer pattern:** formula → substitute with units → compute unrounded → answer with units → one architecture line (dominant term + next tactic).
