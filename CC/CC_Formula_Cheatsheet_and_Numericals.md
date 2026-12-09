# Cloud Computing (CSI ZG527) — Formula Cheat-Sheet + Numerical Problems

> **How to use:** Part A is a lookup sheet — find the question type, grab the formula, substitute. Part B has 18 fully worked numericals with answers. Part C has 2 exam-style 10-mark composites (EC2 pattern: 3 sub-parts, roughly 3 + 4 + 3 marks). Part D has 10 one-minute drills. In the exam, always answer numericals in three lines: **formula → substitution → answer with units**, and state your assumptions — that is where the method marks live.

> **Conventions used throughout:** decimal units (1 TB = 1,000 GB, 1 GB = 10^9 B) · billing month = 730 h (30-day month = 43,200 min) · year = 365 d = 525,600 min · capacity answers are always **rounded UP (ceiling)** — you cannot deploy 0.7 of a server · $ figures are representative practice prices for arithmetic practice, not real quotes.

---

## Part A — Formula Cheat-Sheet

### A0 · Constants and conversions

| Item | Value |
|---|---|
| Billing month | 730 h (average); 720 h for an exact 30-day month — say which you use |
| 30-day month | 43,200 min |
| Year | 365 d = 8,760 h = 525,600 min |
| Bytes to bits | × 8 |
| TB to GB | × 1,000 (decimal); × 1,024 (binary) — state the convention you pick |
| Mbps to MB/s | ÷ 8 |
| kW to kWh | × hours used |
| Kubernetes CPU | 1 vCPU = 1,000 m (millicores); 500 m = 0.5 vCPU |

### A1 · Availability and SLA [M7]

- Availability = (Window − Downtime) ÷ Window × 100%
- Allowed downtime = (1 − Availability) × Window
- **Series** (every tier must be up): A = A1 × A2 × … × An — end-to-end is always *worse than the weakest tier*
- **Parallel redundancy** (any one of n suffices): A = 1 − (1 − A1)(1 − A2)…(1 − An)
- Error budget = (1 − SLO) × window (the downtime you are allowed to "spend")

**Nines table (memorise the 30-day column):**

| Availability | Downtime / 30-day month | Downtime / year |
|---|---|---|
| 99% | 7.2 h (432 min) | 3.65 days (5,256 min) |
| 99.9% | 43.2 min | 8.76 h |
| 99.95% | 21.6 min | 4.38 h |
| 99.99% | 4.32 min | 52.6 min |
| 99.999% | 25.9 s | 5.26 min |

### A2 · Autoscaling and capacity planning [M6]

- Effective per-instance capacity = rated capacity × target utilization (e.g. 200 RPS × 70% = 140 RPS)
- Instances needed = **ceil**(Peak demand ÷ effective per-instance capacity)
- Target-tracking policy (AWS-style): **Desired = Current × (current metric ÷ target metric)**, rounded up when scaling out, then clamped to min/max bounds
- Surviving the loss of 1 of N availability zones: total capacity ≥ Peak × N ÷ (N − 1), distributed evenly across zones
- Cost = instances × $/h × hours used; with a reserved-instance discount d: cost × (1 − d)
- Rightsize: required size = used ÷ target utilization, then ceil to the nearest instance size

### A3 · Kubernetes scheduling [M2 / M6]

- **Allocatable** = Capacity − kube-reserved − system-reserved − eviction-threshold
- A pod fits on a node iff, for **every** resource: Σ(pod requests) ≤ allocatable. The scheduler uses **requests, not limits**
- Max pods per node = min over resources of **floor**((Allocatable_r − DaemonSet_r) ÷ pod request_r)
- Nodes needed = **ceil**(replicas ÷ max pods per node) — per-node packing beats the aggregate sum
- Pending pods = replicas − (nodes × pods per node)

### A4 · Cloud economics: CapEx, OpEx, break-even [M1 / M5]

- Cloud monthly cost = $/h × 730 (running 24/7) or $/h × hours actually used
- On-prem total = CapEx + OpEx × months
- **Break-even months = ΔCapEx ÷ Δ monthly OpEx** (the horizon beyond which the other option becomes cheaper)
- Consolidation: servers' = **ceil**(N × old utilization ÷ new utilization)
- Serverless/FaaS: cost = (invocations ÷ 10^6) × $ per 1M requests + GB-s × $ per GB-s, where **GB-s = memory(GB) × duration(s)** per invocation

### A5 · Migration [M5]

- Transfer time (s) = Data size (Bytes) × 8 ÷ effective bandwidth (bits/s); effective bandwidth = line rate × efficiency
- Days = seconds ÷ 86,400
- **Cold migration:** downtime = the entire copy time. **Live migration:** initial copy + delta syncs + cutover — downtime ≈ cutover only
- Offline appliance ("sneakernet"): total days = ship + load + return + ingest; flat fee, no egress charge
- Choose offline for a one-time bulk move over a slow/expensive link; online for ongoing synchronisation

### A6 · Storage [M3]

- Monthly cost = GB × $/GB-month; retrieval cost = GB × $/GB × number of retrievals
- Tier break-even: choose the cheaper tier when retrievals/month ≤ monthly saving ÷ cost per retrieval
- Replication k×: raw = k × logical. Erasure coding (k+m): raw = logical × (k + m) ÷ k
- Backup window = data size ÷ backup throughput

### A7 · Performance [supports M8 / M9]

- Little's Law: **L = λ × W** (concurrency = arrival rate × time spent in system)
- Amdahl's Law: **S(n) = 1 ÷ ((1 − p) + p/n)**; maximum speedup S_max = 1 ÷ (1 − p); time T(n) = T1 × ((1 − p) + p/n)

### A8 · Green cloud [M9]

- **PUE = Facility energy ÷ IT energy** (always ≥ 1); Facility = IT × PUE; overhead = IT × (PUE − 1)
- Energy (kWh) = kW × hours; Cost = kWh × tariff; CO2 = kWh × emission factor

### A9 · Rounding and exam technique

- Capacity (instances, nodes, storage, bandwidth): always **ceil** — never round down
- Time and money: 2 decimal places + units
- Availability: compute on the window the SLA states (30-day month vs year)
- State assumptions explicitly: decimal vs binary units, 730 h, target utilization, "free tier ignored"

### A10 · Lookup: "if the question says … → use"

| The question says | Reach for |
|---|---|
| "How much downtime does the SLA allow?" | (1 − A) × window [A1] |
| "Will this design meet 99.9%?" | series/parallel composite + compare downtime [A1] |
| "How many instances / nodes are needed?" | ceil(demand ÷ effective per-unit capacity) [A2 / A3] |
| "CPU is 75% against a 60% target" | Desired = Current × metric ÷ target [A2] |
| "What if one AZ goes down?" | capacity ≥ Peak × N ÷ (N − 1) [A2] |
| "Pods are stuck Pending" | allocatable + per-node packing [A3] |
| "When does cloud beat on-prem?" | break-even = ΔCapEx ÷ ΔOpEx [A4] |
| "How long to move X TB?" | Bytes × 8 ÷ bandwidth [A5] |
| "Which storage tier should we pick?" | break-even retrievals [A6] |
| "Speedup with N cores / GPUs" | Amdahl [A7] |
| "Energy / carbon savings" | PUE, kWh, tariff, emission factor [A8] |

---
## Part B — Worked Numerical Problems (with Answers)

### Group 1 · Availability and SLA

#### B1 · SLA downtime budget [M7]

**Q.** A provider commits to 99.95% availability in a 30-day month. (a) How much downtime does that allow? (b) Actual downtime was 12 minutes — was the SLA met, and what was the actual availability?

**Solution.**
1. Window = 30 × 24 × 60 = 43,200 min.
2. Allowed = (1 − 0.9995) × 43,200 = 0.0005 × 43,200 = **21.6 min**.
3. 12 min < 21.6 min → **SLA met**. Actual availability = (43,200 − 12) ÷ 43,200 = **99.972%**.

**Trap.** Availability divides by the window, not the uptime. Yearly budget: 525,600 × 0.0005 = 262.8 min ≈ 4.38 h/yr.

#### B2 · Composite availability [M7]

**Q.** Three tiers in series: web 99.9%, app 99.95%, DB 99.99%. (a) End-to-end availability? (b) Yearly downtime? (c) The DB is made redundant (two independent 99.99% nodes, either suffices) — new availability and improvement?

**Solution.**
1. Series: 0.999 × 0.9995 × 0.9999 = **99.8401%**.
2. Downtime = (1 − 0.998401) × 525,600 ≈ **840.6 min ≈ 14.0 h/yr**.
3. Parallel DB pair = 1 − (0.0001)² = 0.99999999. New series = 0.999 × 0.9995 × 0.99999999 ≈ **99.8500%** → ≈ 788.1 min ≈ 13.1 h/yr → saves ≈ **52.5 min/yr**.

**Trap.** Adding tiers multiplies unavailability — end-to-end is always worse than the weakest link; redundancy only helps the tier you parallelise.

### Group 2 · Autoscaling and capacity

#### B3 · Target-tracking policy [M6]

**Q.** An ASG runs 6 instances; average CPU is 75% against a 60% target. (a) New desired count? (b) Later average CPU falls to 40%?

**Solution.**
1. Scale-out: Desired = 6 × (75 ÷ 60) = 7.5 → round up = **8 instances**.
2. Scale-in: 6 × (40 ÷ 60) = **4 instances** (never below the min size).

**Trap.** It is a ratio formula, not "75 − 60 = 15% → add one". Always clamp to min/max.

#### B4 · Sizing + AZ headroom + cost [M6]

**Q.** An API peaks at 5,000 RPS. Each instance serves 200 RPS at 100% CPU; target utilization is 70%. Deploy across 3 AZs at $0.096/h. (a) Instances needed? (b) How many to survive one AZ failure? (c) Monthly 24/7 cost of both designs?

**Solution.**
1. Effective capacity = 200 × 0.7 = 140 RPS → ceil(5,000 ÷ 140) = ceil(35.71) = **36 instances** (12 per AZ).
2. Survive 1-of-3 AZ loss: capacity ≥ 5,000 × 3 ÷ 2 = 7,500 RPS → ceil(7,500 ÷ 140) = **54 instances** (18 per AZ). Check: remaining 2 AZs = 36 × 140 = 5,040 RPS ≥ 5,000 ✓.
3. Per instance-month = 0.096 × 730 = $70.08. Base = 36 × 70.08 = **$2,522.88/mo**; AZ-safe = 54 × 70.08 = **$3,784.32/mo**; survivability premium ≈ **$1,261.44/mo (+50%)**.

**Trap.** Forgetting target utilization gives 25 instead of 36; rounding down (35.71 → 35) breaks the peak.

### Group 3 · Kubernetes scheduling

#### B5 · Pods per node [M2 / M6]

**Q.** A node has 8 GB memory and 4 vCPU. Kubelet reserves 1 GB and 0.5 vCPU; eviction threshold 0.5 GB. A DaemonSet on the node requests 0.3 GB and 0.1 vCPU. App pods request 1.5 GB and 1 vCPU. How many app pods fit?

**Solution.**
1. Allocatable = 8 − 1 − 0.5 = **6.5 GB**; 4 − 0.5 = **3.5 vCPU**.
2. After the DaemonSet: 6.2 GB and 3.4 vCPU.
3. Memory limit: floor(6.2 ÷ 1.5) = 4; CPU limit: floor(3.4 ÷ 1.0) = 3 → **3 pods** (CPU is the binding constraint).
4. Check: 3 pods = 4.8 GB ≤ 6.5 and 3.1 vCPU ≤ 3.5 ✓; a 4th pod would need 4.1 vCPU > 3.4 ✗.

**Trap.** Scheduling uses **requests** (not limits); subtract DaemonSets; the binding constraint is the min across resources.

#### B6 · Cluster capacity [M2 / M6]

**Q.** 3 nodes, each with allocatable 3.5 vCPU / 6.5 GB. A ReplicaSet wants 8 replicas; each pod requests 1.2 vCPU / 2 GB. How many run, how many are Pending, and how many nodes are needed?

**Solution.**
1. Per node: CPU floor(3.5 ÷ 1.2) = 2; memory floor(6.5 ÷ 2) = 3 → **2 pods/node**.
2. Placed = 3 × 2 = 6 → **2 pods Pending**.
3. Nodes for 8 replicas = ceil(8 ÷ 2) = **4 nodes**.

**Trap.** The aggregate check (8 × 1.2 = 9.6 ≤ 3 × 3.5 = 10.5) looks fine but per-node **packing** is what binds — a classic distractor.

### Group 4 · Economics and rightsizing

#### B7 · Break-even between cloud and on-prem [M1 / M5]

**Q.** On-prem: $6,000 CapEx + $30/mo OpEx. Equivalent cloud: $110/mo, no CapEx. (a) 3-year totals? (b) Break-even horizon? (c) Verdict for 5-year and 10-year workloads?

**Solution.**
1. 3 years: on-prem = 6,000 + 30 × 36 = **$7,080**; cloud = 110 × 36 = **$3,960** → cloud saves $3,120.
2. Break-even: 6,000 ÷ (110 − 30) = **75 months ≈ 6.25 years**.
3. 5 years: $7,800 vs $6,600 → cloud still cheaper. 10 years: $9,600 vs $13,200 → **on-prem cheaper** (saves $3,600).

**Rule.** Short-lived / variable workloads → cloud; very long-lived, stable, fully utilised → owning can win.

#### B8 · Consolidation, energy and carbon [M5 + M9]

**Q.** 500 servers × 500 W, one workload each. Virtualise 4 workloads per host; each host draws 800 W. PUE = 1.5, $0.10/kWh, 0.5 kg CO2/kWh. (a) Hosts needed? (b) Annual energy and cost before/after? (c) CO2 saved per year?

**Solution.**
1. Hosts = 500 ÷ 4 = **125**.
2. IT power: 500 × 0.5 kW = 250 kW → 125 × 0.8 kW = 100 kW. Facility (× PUE 1.5): 375 kW → 150 kW.
3. Energy/yr: 375 × 8,760 = 3,285,000 kWh vs 150 × 8,760 = 1,314,000 kWh → saves **1,971,000 kWh = $197,100/yr**.
4. CO2 saved = 1,971,000 × 0.5 kg = **985.5 t/yr**.

**Trap.** Multiply IT load by PUE *before* converting to kWh — the overhead (cooling etc.) consumes energy too.

#### B16 · Rightsizing [M6]

**Q.** Four m5.xlarge instances (4 vCPU, $0.192/h) run at 20% average CPU. Target utilization is 50%. (a) What size should they be? (b) Monthly and annual saving?

**Solution.**
1. Used = 4 × 0.2 = 0.8 vCPU per instance → at 50% target: 0.8 ÷ 0.5 = 1.6 vCPU → **2 vCPU (m5.large, $0.096/h)**.
2. Saving = 4 × (0.192 − 0.096) × 730 = **$280.32/mo = $3,363.84/yr** (exactly 50%).

**Trap.** Utilisation is relative to provisioned size: convert to vCPU actually used first, divide by target utilization, then ceil to a real instance size.

#### B17 · Pay-per-use vs always-on [M6 / M1]

**Q.** Peak load needs 25 instances ($0.192/h). Profile: 12 business hours average 20 instances, 12 off-hours 3 instances. (a) Always-on daily cost? (b) Autoscaled daily cost? (c) Percentage saved?

**Solution.**
1. Always-on: 25 × 24 = 600 instance-h × 0.192 = **$115.20/day**.
2. Autoscaled: (20 × 12) + (3 × 12) = 276 instance-h × 0.192 = **$52.99/day**.
3. Saved = $62.21/day → **54%**, ≈ **$1,866.24/mo** (30 days).

**Point.** This is the CapEx-vs-OpEx essence in numbers: cloud turns idle capacity into zero cost.

#### B18 · Serverless cost [M4]

**Q.** A function runs 2M invocations/month at 512 MB, 200 ms average. Pricing: $0.20 per 1M requests + $0.0000166667 per GB-s (free tier ignored). (a) Monthly cost? (b) Compare with one VM at $0.096/h running 24/7.

**Solution.**
1. Requests: 2 × $0.20 = **$0.40**.
2. GB-s: 0.5 GB × 0.2 s = 0.1 per invocation × 2M = 200,000 GB-s × 0.0000166667 = **$3.33**.
3. Total ≈ **$3.73/mo** vs VM = 0.096 × 730 = **$70.08/mo** → ~95% cheaper at this spiky profile.

**Trap.** GB-s = memory(GB) × duration(s) **per invocation**; in a real exam, state whether the free tier is included.

### Group 5 · Migration

#### B9 · Transfer time and offline appliance [M5]

**Q.** Migrate 10 TB over a 100 Mbps line running at 60% efficiency. (a) Time at 60% efficiency? (b) Time at full rate? (c) An offline device takes 2 days shipping + 1 day ingest — which route wins?

**Solution.**
1. Bits = 10 × 10^12 × 8 = 8 × 10^13.
2. At 60 Mbps: 8 × 10^13 ÷ 6 × 10^7 = 1,333,333 s ≈ **370.4 h ≈ 15.4 days**.
3. At full rate: 8 × 10^13 ÷ 10^8 = 800,000 s ≈ **222.2 h ≈ 9.3 days**.
4. Offline ≈ 3 days → **offline wins** on elapsed time (and usually avoids egress fees).

**Trap.** ×8 bytes→bits, apply link efficiency, and use decimal TB. One-time bulk over a slow link → appliance; continuous sync → online.

#### B10 · Cold vs live migration [M5]

**Q.** An 8 TB database moves over a dedicated 200 Mbps line. Compare cold migration with live migration (initial copy + 30 min delta sync + 10 min cutover) in terms of downtime.

**Solution.**
1. Copy time = 8 × 10^12 × 8 ÷ 2 × 10^8 = 320,000 s = **88.9 h ≈ 3.7 days**.
2. Cold: downtime ≈ **3.7 days**. Live: initial copy happens while the system runs; downtime ≈ **10 min** (+ replication lag).

**Verdict.** For a hospital/order system, choose **live** migration; accept longer total elapsed time and higher complexity in exchange for minimal downtime.

### Group 6 · Storage

#### B11 · Storage tier break-even [M3]

**Q.** 5 TB of data: Standard at $0.023/GB-mo vs Infrequent-Access at $0.0125/GB-mo + $0.01/GB per retrieval. (a) Base monthly costs? (b) Break-even retrieval rate? (c) Decision if data is accessed once a quarter?

**Solution.**
1. Standard = 5,000 × 0.023 = **$115/mo**; IA = 5,000 × 0.0125 = **$62.50/mo**.
2. Monthly saving $52.50; each retrieval costs $50 → break-even = 52.5 ÷ 50 = **1.05 retrievals/mo**.
3. Quarterly ≈ 0.33 retrievals/mo: IA total = 62.50 + 50 ÷ 3 = **$79.17/mo** → saves **$35.83/mo ≈ $430/yr** → **choose IA**.

**Trap.** IA-type tiers also bill a minimum storage duration (~30 days) — mention it qualitatively even when the arithmetic ignores it.

#### B12 · Replication vs erasure coding [M3]

**Q.** 5 TB logical data. (a) Raw capacity with 3× replication? (b) With erasure coding (4+2)? (c) Capacity and cost difference at $0.02/GB-mo?

**Solution.**
1. 3× replication: 5 × 3 = **15 TB raw**.
2. EC(4+2): 5 × 6 ÷ 4 = **7.5 TB raw**.
3. Cost: 15,000 × 0.02 = $300 vs 7,500 × 0.02 = $150 → saves **$150/mo** for the same 2-failure tolerance.

**Point.** EC(4+2) survives any 2 failures with 1.5× overhead vs 3× — why cloud object/block backends use EC at scale.

### Group 7 · Performance

#### B13 · Little's Law [supports M8]

**Q.** A service handles 500 req/s with 0.2 s average response time. (a) Requests in the system? (b) At 1,000 req/s with the same 0.2 s? (c) What happens with a 150-thread pool at 1,000 req/s?

**Solution.**
1. L = λ × W = 500 × 0.2 = **100 concurrent requests**.
2. 1,000 × 0.2 = **200**.
3. Need 200 concurrent, have 150 → requests queue → W rises → utilisation climbs further: a feedback loop. Fix: scale out or raise capacity.

**Trap.** L counts requests in the whole system (executing + queueing), not just running ones.

#### B14 · Amdahl's Law [supports M9]

**Q.** A 100-hour job is 90% parallelisable. (a) Speedup and runtime on 8 cores? (b) On 32? (c) Theoretical maximum?

**Solution.**
1. S(8) = 1 ÷ (0.1 + 0.9/8) = 1 ÷ 0.2125 = **4.71×** → T = 100 × 0.2125 = **21.25 h**.
2. S(32) = 1 ÷ (0.1 + 0.9/32) = 1 ÷ 0.128125 = **7.80×** → T = **12.81 h**.
3. S_max = 1 ÷ 0.1 = **10×**.

**Point.** The serial fraction dominates as n grows — the reason multi-core/GPU gains flatten and why the "future computing" module stresses it.

### Group 8 · Green cloud

#### B15 · PUE improvement [M9]

**Q.** A data centre has 400 kW IT load at PUE 1.8; a retrofit brings PUE to 1.3. Tariff $0.10/kWh; emission factor 0.4 kg CO2/kWh. Annual savings in kWh, $ and CO2?

**Solution.**
1. Now: 400 × 1.8 = 720 kW; after: 400 × 1.3 = 520 kW → saves **200 kW**.
2. 200 × 8,760 = **1,752,000 kWh/yr = $175,200/yr**.
3. CO2 = 1,752,000 × 0.4 kg = **700.8 t/yr**.

**Trap.** PUE multiplies the IT load; current overhead alone = 400 × (1.8 − 1) = 320 kW.

---
## Part C — Exam-Style Composite Questions (10 marks each: 3 + 4 + 3)

### E1 · Kubernetes cluster capacity [M2 / M6]

**Scenario.** A cluster has 3 worker nodes, each with capacity 8 vCPU / 16 GB. Kubelet + OS reserve 1.0 vCPU / 1.0 GB per node; the eviction threshold is 0.5 GB. A per-node DaemonSet requests 0.1 vCPU / 0.5 GB. A Deployment runs 14 replicas, each pod requesting 1.5 vCPU / 3 GB.

**(a) [3 marks]** Define *allocatable* and explain why the scheduler uses requests rather than limits.
- Allocatable = capacity − kube-reserved − system-reserved − eviction-threshold; it is the resource actually available for pods.
- The scheduler packs pods by **requests** so that every pod is guaranteed its requested resources even at full node load; limits are burst ceilings used at runtime, not placement guarantees.

**(b) [4 marks]** How many pods fit per node? How many run on 3 nodes? How many nodes are needed for all 14?
- Allocatable = 7.0 vCPU / 14.5 GB. After DaemonSet: 6.9 vCPU / 14.0 GB.
- CPU: floor(6.9 ÷ 1.5) = 4; memory: floor(14.0 ÷ 3) = 4 → **4 pods/node** (both resources agree).
- On 3 nodes: 12 placed → **2 Pending**. Nodes needed = ceil(14 ÷ 4) = **4**.

**(c) [3 marks]** One node fails. What happens and how do you remediate?
- Capacity drops to 12 slots for 14 replicas → after rescheduling, **2 replicas stay Pending** (the Deployment keeps recreating them).
- Remediation: add a node / let the cluster-autoscaler scale the node group; plan N+1 headroom so a single node loss does not strand pods.

### E2 · Autoscaling + SLA + cost [M6 / M7]

**Scenario.** An API tier runs m5.large instances at $0.096/h; each serves 150 RPS at 100% CPU; target utilization 70%; peak 4,000 RPS; 3 AZs; month = 30 days. SLA chain: web tier 99.95% + DB 99.99% in series.

**(a) [3 marks]** Explain target-tracking autoscaling and why target utilization is kept below 100%.
- Desired = Current × (current metric ÷ target metric), rounded up on scale-out, clamped to min/max.
- Headroom absorbs bursts while new instances boot (provisioning lag), so a traffic spike does not become an outage.

**(b) [4 marks]** How many instances for the peak, and does the SLA chain support a 99.9% monthly commitment?
- Effective = 150 × 0.7 = 105 RPS → ceil(4,000 ÷ 105) = ceil(38.10) = **39 instances**.
- Composite = 0.9995 × 0.9999 = **99.9400%** → expected downtime = 0.0006 × 43,200 ≈ **25.9 min/mo**.
- 25.9 min ≤ 43.2 min → **meets 99.9%**, but 25.9 min > 21.6 min → **fails 99.95%**. Quote both comparisons for full marks.

**(c) [3 marks]** Monthly 24/7 cost, and the cost of surviving one AZ failure.
- Base: 39 × 0.096 × 730 = **$2,733.12/mo**.
- AZ-safe: per-AZ k with 2k × 105 ≥ 4,000 → k ≥ 19.05 → k = 20 → **60 instances** → 60 × 70.08 = **$4,204.80/mo** → premium ≈ **$1,471.68/mo** (+54%).

---

## Part D — Rapid-Fire Drills (one minute each)

| # | Drill | Answer |
|---|---|---|
| D1 | 2 GB file over 50 Mbps — transfer time? | 1.6 × 10^10 bits ÷ 5 × 10^7 = **320 s** |
| D2 | Downtime allowed by 99.9% in a 30-day month? | 43,200 × 0.001 = **43.2 min** |
| D3 | 10 pods × 0.8 vCPU; nodes with 3 vCPU allocatable — how many nodes? | floor(3 ÷ 0.8) = 3 pods/node → ceil(10 ÷ 3) = **4 nodes** (aggregate 8 ≤ 9 misleads) |
| D4 | 30 TB over 1 Gbps at 80% efficiency — time? | 2.4 × 10^14 ÷ 8 × 10^8 = 300,000 s ≈ **83.3 h ≈ 3.5 days** |
| D5 | Two independent 99.9% components in parallel? | 1 − 0.001² = **99.9999%** |
| D6 | Error budget for a 99.9% SLO over 30 days? | (1 − 0.999) × 43,200 = **43.2 min** |
| D7 | Amdahl: p = 0.75, n = 4? | 1 ÷ (0.25 + 0.1875) = **2.29×** |
| D8 | PUE 1.5 with 600 kW IT load — facility total and overhead? | 900 kW total, **300 kW overhead** |
| D9 | Monthly cost of $0.04/h running 24/7? | 0.04 × 730 = **$29.20** |
| D10 | 500 servers at 25% utilisation consolidated to 70%? | 500 × 25 ÷ 70 = 178.6 → **179 servers** |

---

## Assumptions and notes

- **Units:** decimal (1 TB = 1,000 GB; 1 GB = 10^9 B). If a question implies binary (TiB), say so and convert (× 1,024).
- **Windows:** billing month = 730 h; SLA month = 30 days = 43,200 min; year = 365 days = 525,600 min.
- **Rounding:** instances, nodes, storage and bandwidth always round **up** (ceiling); money and time to 2 decimals.
- **Prices** ($0.096/h, $0.192/h, $0.023/GB-mo, $0.0125/GB-mo, $0.01/GB retrieval, $0.20 per 1M requests, $0.0000166667/GB-s) are representative practice figures chosen for clean arithmetic — always use the prices *given in the question paper* when one is supplied.
- **Exam habit:** formula → substitution → answer with units, then one line of interpretation (e.g. "CPU is the binding constraint", "meets 99.9% but not 99.95%") — that interpretation line is where the 2–3 mark numerical sub-questions earn their remaining marks.
