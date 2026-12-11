# EC3 Question-Type → Concept Map (router to note_1)

> **How to use in the exam room:** read the question → classify its **type** below (the verb tells you) → take the answer skeleton → open the listed **§ sections of note_1** (`EC3_Cloud_Computing_Notes.md`). Every row also gives a model answer to imitate (**Q**) and a drill to rehearse (**B/E/D**).
>
> **Citation legend:** `§` = `EC3_Cloud_Computing_Notes.md` (note_1) · `Q` = `EC3_Question_Bank_With_Answers.md` · `B/E/D` = `CC_Formula_Cheatsheet_and_Numericals.md`. The question bank groups modules differently (its "Module 3 — IaaS" is notes Module 4), so this map uses **notes numbering** throughout and cites the bank only by Q number.

---

## 1 · The seven question types and their skeletons

A 10-mark EC3 question is almost always a **composite**: A or B (3–4) + C or D (3–4) + E or F (2–3). Learn the skeletons once, reuse them everywhere.

| Type | Paper trigger | What scores | Skeleton |
|---|---|---|---|
| **A · Define / Explain** | "What is X", "Explain how X works" | definition + mechanism + example | One-line definition → 2–3 mechanism steps → 1 concrete example |
| **B · Compare** | "Difference between", "Compare X and Y" | 3–4 contrast axes + when to use each | Axis-by-axis mini-table → "choose X when…, Y when…" |
| **C · Choose / Recommend** | "A company wants…, which…?" | correct choice + scenario-linked justification | **IDJR** (§0.2): Identify → Define → Justify (quote the scenario's numbers/constraints) → Risk |
| **D · Design / Architect** | "Design / propose an architecture for…" | named components + data flow + why each fits | Components → data flow → tie each choice to a stated constraint |
| **E · Justify / Debate** | "Why is…", "Critically evaluate" | position + 2–3 arguments + concession | Position → arguments with facts → concede one limitation |
| **F · Numerical** | "Calculate / How many / How long / Cost" | formula → substitution → units → caveat | Formula → substitute → answer with units → one assumption |
| **G · Diagnose** | "What went wrong", "Why are pods Pending" | cause → evidence → fix | Symptom → 2–3 candidate causes → pick with evidence → fix |

---

## 2 · Master map — each type → the concepts it hits in note_1

### Type A · Define / Explain

| Concept | Note_1 § | Bank |
|---|---|---|
| Cloud definition + NIST 3-4-5 | §1.1, §1.2 | Q1 |
| Five essential characteristics | §1.3 | Q30 |
| Service models (responsibility split) | §1.4 | Q10 |
| Hypervisor (VMM): definition, goals, types | §2.5 | Q3 |
| Namespaces and cgroups | §2.10 | Q4 |
| Why orchestration; K8s architecture | §3.1, §3.4 | Q5 |
| Core K8s objects (Pod / ReplicaSet / Deployment / Service) | §3.5 | Q5 |
| IaaS model and actors | §4.1 | Q7 |
| Region / AZ / Edge locations | §4.2 | Q7 |
| IAM: authentication vs authorization, roles, policies | §4.3 | Q8 |
| PaaS / SaaS definitions | §5.1, §5.2 | Q10, Q11 |
| Serverless: BaaS and FaaS | §5.3 | Q44 |
| VM provisioning — the 7 steps | §6.1 | Q12 |
| Infrastructure as Code | §6.6 | Q14 |
| Capacity management | §7.1 | Q15 |
| Virtual Infrastructure Manager (VIM) | §7.5 | Q15 |
| Multi-tenancy and isolation levels | §8.1 | Q19, Q54 |
| Shared responsibility model | §8.3 | Q20, Q56 |
| SLA / SLO / SLI | §8.4 | Q21 |
| Sovereign cloud, data residency, compliance | §8.6 | Q22 |
| 12-factor app | §9.2 | Q23 |
| APIs and API gateways | §9.3 | Q24 |
| Observability: logs, metrics, traces | §9.6 | Q24 |
| Edge computing / cloud-edge continuum | §9.8 | — |
| Green cloud computing | §9.11 | — |

### Type B · Compare

| Comparison | Note_1 § | Bank |
|---|---|---|
| Emulation vs virtualization | §2.3 | Q35 |
| Full vs para vs hardware-assisted virtualization | §2.4 | Q3, Q33 |
| Type 1 vs Type 2 hypervisor | §2.5 | Q3 |
| VM vs container | §2.12 | Q4 |
| OS vs application containers (LXC/LXD) | §2.11 | — |
| Docker Swarm vs Kubernetes | §3.8 | Q38 |
| Imperative vs declarative model | §3.2 | Q39 |
| Hybrid vs multi-cloud (vs multi-tenancy) | §1.6, §9.7 | Q19 |
| IaaS vs PaaS (five-model grid) | §1.4, §5.4 | Q11, Q45 |
| Monolith vs microservices vs serverless | §9.1 | Q45 |
| Vertical vs horizontal scaling | §7.3 | Q15 |
| Cold vs live vs storage migration | §6.4 | Q13, Q47 |
| On-demand vs reserved capacity models | §7.9 | Q50 |
| SLA-aware vs cost-aware scheduling | §7.10 | Q17 |
| RDS Multi-AZ vs Read Replicas | §4.7 | Q43 |
| Four deployment strategies | §9.5 | Q23 |
| Quantum vs neuromorphic vs photonic | §9.10 | — |

### Type C · Choose / Recommend (scenario)

| Decision the scenario asks for | Note_1 § | Bank |
|---|---|---|
| Deployment model (public / private / hybrid / community) | §1.5 | Q1, Q31 |
| Service-model choice (IaaS / PaaS / SaaS / FaaS / BaaS) | §1.4, §5.4 | Q10, Q45 |
| Storage selection (block / file / object, tiers) | §4.6 | Q9, Q42 |
| Database service selection | §4.7 | Q43 |
| Provider selection criteria | §1.10 | Q31 |
| Migration strategy — the 6 R's | §6.5 | Q13 |
| Purchase-model mix (on-demand / reserved) | §7.9 | Q50 |
| Serverless vs VM for a workload | §5.3 | Q44 |
| Multi-cloud vs hybrid-cloud posture | §1.6, §9.7 | Q1 |

### Type D · Design / Architect

| Design task | Note_1 § | Bank |
|---|---|---|
| Three-tier web app on AWS (reference architecture) | §4.8 | Q7 |
| VPC design + security layers | §4.5 | Q40 |
| IAM design (roles over long-lived keys) | §4.3 | Q41 |
| K8s deployment objects (Deployment / Service / HPA) | §3.5, §3.6 | Q5 |
| Fault-tolerant multi-AZ design | §8.2 | Q18, Q53 |
| Governance for 50+ servers (tags, quotas, guardrails) | §6.3 | Q14 |
| CI/CD pipeline | §9.4 | Q23 |
| Serverless image pipeline | §5.3 | Q44 |
| Edge + cloud architecture | §9.8 | — |
| Hybrid / multi-cloud operations | §9.7 | — |

### Type E · Justify / Debate

| Claim to argue | Note_1 § | Bank |
|---|---|---|
| "Cloud is evolution, not invention" | §1.7 | Q2 |
| CapEx → OpEx argument | §1.8 | Q2 |
| Cloud-native vs hosted web application | §1.9 | Q1 |
| Why horizontal scaling needs stateless design | §7.3 | Q15 |
| Why declarative + reconciliation self-heals | §3.2 | Q39 |
| Why multi-tenancy is the economic engine | §8.1 | Q19 |
| NIST characteristics in a private deployment | §1.3 | Q30 |
| Green cloud business case | §9.11 | — |

### Type F · Numerical

| Numerical | Note_1 § | Bank | Drill |
|---|---|---|---|
| Pods per node / cluster packing (requests vs allocatable) | §3.6, §7.11 | Q6, Q37 | B5, B6, E1, D3 |
| Autoscaling instance count | §7.2 | Q49 | B3, B4, E2 |
| Capacity planning — the 5-step method | §7.2 | Q15, Q16 | — |
| Lease placement / advance reservation (bin-packing) | §7.7, §7.9 | Q52 | — |
| CPU / memory overcommitment | §2.7 | Q32, Q34 | — |
| Migration transfer time / downtime | §6.4 | Q47 | B9, B10, D4 |
| Availability arithmetic (series/parallel, SLA downtime) | §8.2, §8.4 | Q53, Q55 | B1, B2, D2, D5, D6 |
| Rightsizing | §7.1 | Q51 | B16 |
| Purchase-model mix cost | §7.9 | Q50 | — |
| Provisioning time / cost | §6.1 | Q48 | — |
| Amdahl speedup | §7.8 | — | B14, D7 |
| CapEx / OpEx break-even | §1.8 | Q48 | B7, B17 |
| Serverless GB-s cost | §5.3 | Q44 | B18 |
| PUE / energy / carbon | §9.11 | — | B8, B15 |
| Storage tier cost | §4.6 | Q42 | B11 |

### Type G · Diagnose / Troubleshoot

| Symptom in the scenario | Note_1 § | Bank |
|---|---|---|
| Pods stuck Pending | §3.7 | Q36, Q37 |
| Replica mismatch / self-healing behaviour | §3.2, §3.5 | Q39 |
| Configuration drift between environments | §6.6, §6.7 | Q46 |
| Manual provisioning failures | §6.1, §6.7 | Q14 |
| "Works on my machine" deployments | §9.4 | Q23 |
| Scaling ceiling on one big instance | §7.3 | Q15 |
| SLA breach investigation | §8.4, §8.5 | Q21, Q55 |
| Security incident — who is responsible | §8.3 | Q20, Q56 |

---

## 3 · Reverse index — the exam verb tells you the type

| The question starts with… | It is type | First move |
|---|---|---|
| "Define / What is / Explain" | A | One-line definition, then mechanism steps |
| "Differentiate / Compare / vs" | B | 3–4 axes, end with "choose X when…" |
| "Recommend / Which / Suggest for" | C | Name the choice in sentence 1, then IDJR |
| "Design / Propose an architecture" | D | Components → data flow → constraint ties |
| "Why / Justify / Critically evaluate" | E | Position → 2–3 arguments → one concession |
| "Calculate / How many / How long / Cost" | F | Formula → substitution → units → caveat |
| "Why did X fail / Diagnose / Troubleshoot" | G | Causes → evidence → fix |

**Mark-depth rule (§0.2):** 2 marks = definition + example · 3 marks = + mechanism · 4 marks = + comparison/justification + limitation · numerical = always formula, substitution, units, caveat.

---

## 4 · Coverage grid — what each note_1 module attracts

| Notes module | Types that hit it | Highest-yield items |
|---|---|---|
| M1 Introduction | A, C, E, F | §1.7 evolution argument · §1.4 responsibility grid |
| M2 Virtualization & Containers | A, B, F | §2.4 three approaches · §2.12 VM vs container · §2.7 overcommitment |
| M3 Orchestration (Swarm/K8s) | A, B, D, F, G | §3.5 objects · §3.6 requests vs limits · §3.7 playbook |
| M4 IaaS and AWS | A, C, D | §4.8 reference architecture · §4.6 storage selection |
| M5 PaaS/SaaS/Serverless | A, B, C, F | §5.4 five-model grid · §5.3 FaaS GB-s cost |
| M6 Provisioning, Migration, IaC | A, C, E, F, G | §6.4 migration · §6.6–§6.7 IaC scenario |
| M7 Capacity & Scheduling | B, F | §7.2 five-step method · §7.10 SLA/cost-aware |
| M8 Availability, Security, SLA | A, B, C, F, G | §8.2 availability design · §8.4 SLA/SLO |
| M9 App Dev + Future Compute | A, B, D, E, F | §9.4 CI/CD · §9.2 12-factor · §9.11 green |

---

## 5 · Concept-confusion traps (the wrong idea changes the answer)

From §0.3 of note_1 — read this list the night before:

- **Multi-tenancy** (§8.1) is many *customers* on one provider's infrastructure — **multi-cloud** (§1.6) is many *providers*. Mixing these up flips a C-type answer.
- **AMI** (§4.4) = software template (OS + patches); **instance type** = hardware spec. F-type arithmetic uses the instance type, A-type definitions use the AMI.
- **etcd** only stores cluster state; **ReplicaSet/Deployment** maintain replicas; **Service** provides stable networking (§3.4–§3.5). G-type diagnosis must not blame etcd for replica counts.
- **CPU request** = scheduler reservation (drives placement); **CPU limit** = runtime cap (throttling) (§3.6). All pod-packing arithmetic uses requests.
- **Vertical** = bigger box with a ceiling; **horizontal** = more boxes behind a load balancer, needs stateless design (§7.3).
- **Availability**: series multiplies (end-to-end worse than the weakest tier); parallel redundancy = 1 − Π(1 − A) (§8.2). F-type answers must state which topology the scenario implies.
- **Hybrid** = on-prem + cloud; **multi-cloud** = multiple providers (§1.6, §9.7).

---

## 6 · File legend

| File | Cited as | Role |
|---|---|---|
| `EC3_Cloud_Computing_Notes.md` | § (note_1) | Concepts and definitions — the source of truth |
| `EC3_Question_Bank_With_Answers.md` | Q | Model answers to imitate |
| `CC_Formula_Cheatsheet_and_Numericals.md` | B / E / D | Formulas + worked drills (B1–B18, E1–E2, D1–D10) |
| `EC3_Slim_Note.md` | — | Exam-room lookup edition of note_1 |
