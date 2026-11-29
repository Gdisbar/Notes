# Software Architecture — 100 Scenario Questions with Complete Answers
*Closed-book practice set (BITS WILP SEZG651 / SSZG653, EC3).*

---

## How to use this set

**Every answer follows the same five-part shape. Learn the shape, and every scenario becomes fill-in-the-blanks:**

1. **Concern** — which quality attribute (or decision) is at stake, and why it matters to the business.
2. **Scenario (QAS)** — one sentence: *source · stimulus · artifact · environment · response · response measure.*
3. **Tactics / approach** — textbook names, grouped by category.
4. **Trade-offs / edge cases** — what it costs, what could go wrong.
5. **Validate** — how you would check it (measure, test, utility tree, ATAM, CBAM).

**Revision method:** cover the answer, say the five parts aloud in 60 seconds, then compare. If time permits, refine against your notes.

---

## Index

| Topic | Questions |
|---|---|
| Availability | 1–9 |
| Performance | 10–16 |
| Security | 17–23 |
| Modifiability | 24–29 |
| Interoperability | 30–33 |
| Testability | 34–37 |
| Usability | 38–40 |
| Other attributes (scalability, "X-abilities") | 41–42 |
| ASR, utility tree, business goals | 43–46 |
| Views and documentation | 47–49 |
| Layered architecture | 50–55 |
| Evaluation (ATAM and others) | 56–60 |
| Conformance, reconstruction, testing | 61–63 |
| Agile and architecture | 64–66 |
| Patterns | 67–77 |
| Cloud, multi-tenancy, CAP | 78–84 |
| Mobile | 85–88 |
| Big data and NoSQL | 89–92 |
| Security technologies | 93–94 |
| Machine learning | 95 |
| Management and governance | 96–97 |
| CBAM (economics) | 98–100 |
| **Appendix** | must-know lists |

---

# PART A — AVAILABILITY

### Q1 · Payment server crashes at peak (target 99.99%)
*An online payment service must keep running if its primary server crashes during peak hours, without losing any committed transaction.*

**Answer**
- **Concern:** availability — outage means lost revenue and customer trust. Fault type: **crash**.
- **Scenario (QAS):** "A heartbeat monitor detects the primary payment server has crashed (normal operation); the system fails over to a standby and continues processing within 30 seconds with no committed transaction lost."
- **Tactics:** *Detect* — heartbeat/ping-echo with a monitor. *Recover (prepare and repair)* — **active redundancy (hot spare)** with state kept in sync, or passive redundancy plus **state resynchronisation**; **transactions** and **rollback** for in-flight work. *Reintroduce* — run the repaired node in **shadow** mode, resynchronise state, then reinstate.
- **Trade-offs:** a hot spare roughly doubles cost; a short heartbeat interval detects faster but risks false positives; two nodes both believing they are primary (**split brain**) needs a monitor or quorum.
- **Validate:** 99.99% ≈ 53 minutes of downtime a year; measure time-to-detect and time-to-repair in failover drills.

### Q2 · Primary database fails — zero data loss
*The primary database server dies; the business accepts no data loss and wants automatic recovery.*

**Answer**
- **Concern:** availability *and* data integrity.
- **Scenario (QAS):** "The primary database crashes (normal operation); a replica is promoted automatically within 60 seconds, with all committed writes preserved."
- **Tactics:** **synchronous replication** (active redundancy for data) so the standby has every commit; **transactions** (atomic, durable commits); a **monitor** that triggers failover; after repair, **state resynchronisation** before reintroduction; **rollback** of uncommitted work.
- **Trade-offs:** synchronous replication adds write latency (performance ↓) and cost; asynchronous is faster but risks losing the last few commits; replication lag and split brain must be handled with quorum or fencing.
- **Validate:** recovery-time and recovery-point targets (RTO/RPO) tested with failure drills.

### Q3 · Intermittent network glitches
*Calls to a downstream service fail occasionally for a second or two, then work again.*

**Answer**
- **Concern:** availability against **transient** faults (omission, incorrect timing).
- **Scenario (QAS):** "A call times out because of a transient network fault (normal operation); the system retries and the user sees no error, with at most two seconds of added delay."
- **Tactics:** **exception detection** (timeouts), **retry** (only for transient faults, with a retry limit and back-off), **exception handling**, **ignore faulty behaviour** for spurious messages; make operations **idempotent** so a retry cannot double-apply.
- **Trade-offs:** unbounded retries create a **retry storm** that overloads a struggling service — use **bounded queues** and back-off; retries add latency.
- **Validate:** inject faults and measure the share of faults masked from users.

### Q4 · A release breaks production
*A new deployment introduces a serious bug; you must restore service quickly.*

**Answer**
- **Concern:** availability during change.
- **Scenario (QAS):** "A faulty release is detected in production (normal operation); the system returns to the previous version within 10 minutes with no data corruption."
- **Tactics:** **rollback** to a known-good state (a "rollback line"), **in-service software upgrade** (staged rollout), **shadow** operation of the new version before it takes traffic, **sandbox** and regression testing before release, **transactions** for state changes.
- **Trade-offs:** rollback is only safe if database changes are backward-compatible; blue-green needs duplicate capacity; staged rollout delays full benefit.
- **Validate:** time-to-restore and change-failure rate.

### Q5 · Memory leak degrades servers over days
*Servers slow down and eventually crash after about a week of uptime.*

**Answer**
- **Concern:** availability — a fault that accumulates.
- **Scenario (QAS):** "Memory use crosses its threshold (normal operation); the system drains the node and restarts it with no user-visible outage."
- **Tactics:** *Prevent faults* — **removal from service** (scheduled restart), **predictive model** (monitor memory trend), **condition monitoring**; *recover* — **escalating restart** (process → service → node).
- **Trade-offs:** planned restarts cost capacity and need coordination with the load balancer to drain traffic; the real fix is repairing the leak — this is a stop-gap.
- **Validate:** unplanned-failure count and mean time between failures.

### Q6 · Cloud instance or zone failure
*Your application runs in one cloud availability zone and that zone fails.*

**Answer**
- **Concern:** availability in an environment where **failure is normal** (thousands of servers).
- **Scenario (QAS):** "An availability zone becomes unreachable (normal operation); traffic shifts to another zone within one minute."
- **Tactics:** replicate across **zones** behind a **load balancer**, **auto-scaling** and automatic re-allocation, **remove single points of failure**, treat servers as **disposable**, redundant data with an explicit CAP choice (available vs consistent), **graceful degradation**.
- **Trade-offs:** cross-zone replication costs money and adds latency; strongly consistent data may become unavailable during a partition.
- **Validate:** controlled zone-failure drills; downtime budget (99.95% ≈ 4.4 hours/year).

### Q7 · The broker is a single point of failure
*Your Broker-based middleware has one broker; if it dies everything stops.*

**Answer**
- **Concern:** availability (and performance) — a known weakness of the Broker pattern.
- **Scenario (QAS):** "The broker process crashes (normal operation); a standby broker takes over within 10 seconds and clients reconnect automatically."
- **Tactics:** **maintain multiple copies** (replicated brokers — passive redundancy), **heartbeat** and **monitor**, **state resynchronisation**, client-side retry and reconnection; for load, **increase resources**.
- **Trade-offs:** replication adds complexity and state-sync overhead; clients must handle reconnection and duplicate messages.
- **Validate:** failover time in drills. *Pattern lesson: a pattern is under-specified — patch its weakness with tactics.*

### Q8 · Occasional wrong readings from a safety-critical sensor
*A control system sometimes receives incorrect (not missing) sensor values.*

**Answer**
- **Concern:** availability/safety against **incorrect response** faults.
- **Scenario (QAS):** "A sensor returns an erroneous value (normal operation); the system detects and ignores it and continues with the correct value."
- **Tactics:** **voting** (three redundant sensors/computations, majority wins — ideally with diverse implementations), **sanity checking** (reasonableness of values), **condition monitoring**, **exception detection**, **degradation** to a safe mode when unresolved.
- **Trade-offs:** voting needs redundant hardware and synchronisation (cost, weight); identical replicas share common-mode faults.
- **Validate:** fault-injection tests; fraction of faults detected and masked.

### Q9 · A non-critical service is down; checkout must continue
*The recommendation engine fails, but customers must still be able to pay.*

**Answer**
- **Concern:** availability through **partial failure**.
- **Scenario (QAS):** "The recommendation service becomes unavailable (normal operation); checkout continues and the page shows default items within 2 seconds."
- **Tactics:** **degradation** (drop less-critical functions), **exception handling** with a fallback, **timeouts** (exception detection), **ignore faulty behaviour**, isolate the dependency so failure cannot cascade, **reconfiguration** of remaining resources.
- **Trade-offs:** reduced user experience; extra code paths that must themselves be tested.
- **Validate:** inject failure of the non-critical service and confirm the critical path stays within its measure.

---

# PART B — PERFORMANCE

### Q10 · Product page slow at peak
*At peak load the product page takes 4 seconds; the target is under 1 second for 95% of requests.*

**Answer**
- **Concern:** performance — latency = processing time + blocked time.
- **Scenario (QAS):** "Users request the product page (peak load); the page is served within 1 second for 95% of requests."
- **Diagnose first:** is it **too much demand** or **too little resource/too much blocking**? Profile.
- **Tactics:** *Manage resources* — **cache** (multiple copies of data; CDN for static assets), **increase resources**, **increase concurrency**, **replicas**. *Control demand* — **prioritise events**, reduce overhead per request.
- **Trade-offs:** caches go stale and use memory; extra servers cost money; concurrency adds non-determinism (testability ↓).
- **Validate:** load test, 95th-percentile latency.

### Q11 · Registration form's drop-downs are slow (Aadhaar-style)
*A form loads States, Districts and Towns on every page view and is slow.*

**Answer**
- **Concern:** performance of read-heavy, rarely changing data.
- **Scenario (QAS):** "A user opens the form (normal load); the lists appear within 1 second."
- **Tactics:** **cache** the static lists in the back end (multiple copies of data — server-side so all users share them); **AJAX** to load districts and towns only when a state is chosen (reduce demand per request); optionally cache user-specific values client-side.
- **Trade-offs:** stale lists if reference data changes — add an invalidation policy; cache uses memory.
- **Validate:** page-load time and server load before and after.

### Q12 · Flood of events from IoT sensors
*Thousands of sensors send readings far faster than the system can process.*

**Answer**
- **Concern:** performance under overload.
- **Scenario (QAS):** "Sensors send 10× normal event rate (overload); the system keeps critical events within 500 ms and sheds the rest gracefully."
- **Tactics:** *Control demand* — **manage sampling rate**, **limit event response** (rate limit), **prioritise events**, **bound execution times**. *Manage resources* — **bound queue sizes**, **schedule resources**, scale out.
- **Trade-offs:** lower fidelity or dropped low-priority events; priority starvation of low-priority classes.
- **Validate:** throughput, latency of high-priority events, and miss rate under overload tests.

### Q13 · Too many layers and intermediaries slow the hot path
*A clean layered design makes a frequent operation pass through many layers and take too long.*

**Answer**
- **Concern:** performance versus modifiability.
- **Scenario (QAS):** "A common request arrives (normal load); it completes within 200 ms."
- **Tactics:** **reduce overhead** — remove intermediaries on the hot path, use a **façade** to cut round trips, batch calls, co-locate components; **increase resource efficiency** (better algorithms); keep full layering elsewhere.
- **Trade-offs:** bypassing layers **hurts modifiability** and weakens separation of concerns — document the exception and guard it with architecture-conformance checks.
- **Validate:** profile the path; measure latency before and after.

### Q14 · Database is the read bottleneck
*The primary database is saturated with read queries.*

**Answer**
- **Concern:** performance — resource contention at the data tier.
- **Scenario (QAS):** "Read requests arrive at peak; 95% complete within 100 ms."
- **Tactics:** **maintain multiple copies of data** (read replicas, caches), **connection pooling**, **stored procedures**, ORM tuning, indexes, **increase resources**, sharding for scale.
- **Trade-offs:** replica staleness (consistency), cache invalidation, operational complexity, replication lag.
- **Validate:** query latency, replica lag, cache hit ratio.

### Q15 · Nightly batch no longer finishes in its window
*Data volume grew and the nightly job now overruns into business hours.*

**Answer**
- **Concern:** performance (throughput) for batch processing.
- **Scenario (QAS):** "The nightly job starts with today's data; it completes within 4 hours."
- **Tactics:** **increase concurrency** (partition the work, **Map-Reduce**), **increase resource efficiency** (algorithm, I/O), **bound execution times**, **schedule resources**, scale out.
- **Trade-offs:** parallelism adds complexity and non-determinism; speed-up is limited by the serial part of the job (**Amdahl's law**); more nodes cost more.
- **Validate:** job duration versus data volume; scaling test.

### Q16 · Auto-scaling reacts too slowly to sudden spikes
*A flash sale triples traffic in minutes, but new instances take too long to come up.*

**Answer**
- **Concern:** performance (and availability) during rapid change.
- **Scenario (QAS):** "Traffic triples within five minutes (overload); latency stays within target."
- **Tactics:** **proactive or scheduled scaling** for known events, applications that are **self-aware** of resource needs, **queues** that absorb bursts, **limit event response** (throttling), **cache**, temporary **vertical scaling** for immediate relief, pre-warmed instances.
- **Trade-offs:** pre-provisioning costs money; throttling rejects some users.
- **Validate:** replay a spike in a load test; measure time-to-scale and latency during it.

---

# PART C — SECURITY

### Q17 · Disgruntled employee tries to change the pay-rate table
*An insider tries to modify payroll rates; the company wants it blocked or traced and corrected quickly.*

**Answer**
- **Concern:** security — confidentiality, **integrity**, accountability.
- **Scenario (QAS):** "A disgruntled employee from inside the corporate network tries to modify the pay-rate table during normal operation; the system maintains an audit trail and the correct data is restored within a day."
- **Tactics:** *Resist* — **identify, authenticate and authorise** actors, **limit access** (least privilege), **separate entities** (sensitive data in its own store). *Detect* — intrusion detection, integrity checks. *React* — **revoke access**, **inform actors**. *Recover* — restore from backup and keep an **audit trail** to trace the person.
- **Trade-offs:** tighter controls slow legitimate work; auditing costs storage and some performance; the attacker is *authorised*, so authentication alone is not enough.
- **Validate:** time to detect and recover; periodic access reviews.

### Q18 · Denial-of-service attack on a public website
*A flood of requests makes the site unavailable to real users.*

**Answer**
- **Concern:** availability and performance under attack (security).
- **Scenario (QAS):** "A botnet floods the site (normal operation); the system detects it and keeps serving legitimate users within normal response times."
- **Tactics:** *Detect* — **detect service denial** (compare traffic with known profiles), monitoring. *Resist* — **limit exposure** (fewer entry points), **limit access**, filtering at the firewall, **separate entities**; **bound queues** and **limit event response** (rate limits). *React/recover* — add capacity, availability-recovery tactics.
- **Trade-offs:** over-aggressive filtering blocks real users; extra capacity costs money; even **ping/echo health checks** can themselves be flooded — rate-limit them.
- **Validate:** simulated attack; legitimate-user success rate.

### Q19 · SQL-injection weakness in a web form
*A search box passes user text straight into a database query.*

**Answer**
- **Concern:** security — integrity and confidentiality of data.
- **Scenario (QAS):** "An external attacker submits malicious input (normal operation); the system treats it as data, rejects it, and logs the attempt."
- **Tactics:** *Resist* (data layer) — **parameterised queries**, **stored procedures**, input validation, a **least-privilege database account**, an ORM; **limit exposure**; *Detect* — logging and intrusion detection; *React* — **lock** or throttle the offending source.
- **Trade-offs:** stored procedures add maintenance; validation can reject legitimate odd inputs; security checks add small overhead.
- **Validate:** penetration tests with known injection strings.

### Q20 · "Sign in with Google" and read the user's calendar
*A new app should let users use an existing account and also read data held by another provider.*

**Answer**
- **Concern:** security — **authentication** (who are you) versus **authorisation** (what may this app do).
- **Scenario (QAS):** "A user signs in through an external identity provider (normal operation); the app never sees the password and can read only the permitted calendar data."
- **Tactics:** **OpenID** for *authentication* — the site redirects to the provider, which authenticates and returns an identity assertion; **OAuth** for *authorisation* — the provider issues a **token** that lets the app access the user's data in another site; **limit access** to the scopes granted.
- **Trade-offs:** dependence on the provider's availability; token theft risk — use short lifetimes and TLS.
- **Validate:** token scope tests; failure behaviour when the provider is down.

### Q21 · Sensitive data travels between a mobile app and a server
*Personal data moves over the public internet.*

**Answer**
- **Concern:** security — **confidentiality and integrity in transit**.
- **Scenario (QAS):** "A client sends personal data over the internet (normal operation); an eavesdropper cannot read or alter it."
- **Tactics:** **TLS/SSL**: client and server agree on a version and algorithms, the server authenticates with a **digital certificate**, and a **shared symmetric key** is generated for the session (symmetric encryption is faster than asymmetric); **verify message integrity**; also **encrypt data at rest**.
- **Trade-offs:** handshake and encryption cost (performance ↓), certificate management, no protection once data is on a compromised device.
- **Validate:** certificate and cipher configuration tests.

### Q22 · Multi-tenant SaaS: one tenant must never see another's data
*Many customers share one application and database.*

**Answer**
- **Concern:** security — tenant isolation (confidentiality).
- **Scenario (QAS):** "A user from tenant A requests data (normal operation); the system returns only tenant A's data."
- **Tactics:** a **tenant ID** on every row enforced centrally in the data-access layer, **separate schema or database** for sensitive tenants, **authenticate and authorise** per tenant, **separate entities**, encryption, audit logs.
- **Trade-offs:** the more you share, the cheaper but riskier (a missing filter leaks data; VM-escape and side-channel risks); more isolation raises cost and weakens customisation efficiency.
- **Validate:** automated cross-tenant access tests; security review of every query path.

### Q23 · Protect a public web application and an internal database
*Design the network perimeter.*

**Answer**
- **Concern:** security — **defence in depth** and limited attack surface.
- **Scenario (QAS):** "An external attacker probes the system (normal operation); they cannot reach the internal database, and attempts are detected."
- **Tactics:** **firewall** plus a **DMZ** (a buffer zone between the internet and the internal network — an attacker must pass two barriers), web servers in the DMZ and the database behind an inner firewall, packet filtering/application-layer filtering, NAT hiding, **limit exposure**, **limit access**, **detect intrusion**, logging.
- **Trade-offs:** more hops (latency), more to configure and monitor; no tactic is foolproof, so layer them.
- **Validate:** perimeter penetration tests; review of firewall rules.

---

# PART D — MODIFIABILITY

### Q24 · Add a new payment method within a week
*Marketing wants a new payment option.*

**Answer**
- **Concern:** modifiability — cost and risk of change; ask *what can change, how likely, who makes it, when.*
- **Scenario (QAS):** "A developer adds a new payment method at design time; the change is made, tested and deployed within three person-days with no change to existing payment modules."
- **Tactics:** **encapsulate** payments behind a stable interface; **use an intermediary** (adapter/strategy per method); **restrict dependencies** so only the payment module knows provider details; **abstract common services** (validation, logging).
- **Trade-offs:** an extra interface layer costs some performance and design effort — worth it because payment methods change frequently.
- **Validate:** count of modules touched and effort.

### Q25 · Hospital fees change often; business must change them without developers
**Answer**
- **Concern:** modifiability by non-developers.
- **Scenario (QAS):** "A hospital administrator changes a service fee at run time; it takes effect the same day with no code change."
- **Tactics:** **defer binding** — store fees and rules in **configuration/metadata or a rules/workflow engine** so the value is bound at run time rather than compile time; separate policy from mechanism.
- **Trade-offs:** later binding makes each change cheaper, but the mechanism costs more to build, is harder to test, and runtime lookup adds overhead. Defer binding only for changes that are **likely and frequent**.
- **Validate:** time and effort for a typical fee change (utility-tree scenario, e.g. rated high importance, low difficulty).

### Q26 · Replace the database or port to another platform
*Management wants to switch vendors.*

**Answer**
- **Concern:** modifiability and portability — avoid lock-in.
- **Scenario (QAS):** "A developer replaces the database product at design time; only the data-access layer changes, within two weeks."
- **Tactics:** **layers** (a data-access layer with a virtual-machine-like interface), **encapsulate** vendor specifics, an **ORM**/abstraction, **abstract data sources**, and the rule of thumb *never depend on a particular version of a commercial tool*.
- **Trade-offs:** abstraction can hide useful vendor features and add overhead; keep portability effort proportional to the likelihood of change.
- **Validate:** run the test suite on the alternative platform.

### Q27 · A small change ripples through 15 modules
*Coupling is high and every change is expensive.*

**Answer**
- **Concern:** modifiability — high coupling, low cohesion.
- **Scenario (QAS):** "A developer changes one business rule; at most two modules need modification."
- **Diagnose:** use the **uses structure** and dependency analysis to find the ripple paths.
- **Tactics:** **increase semantic coherence** (group responsibilities that serve one purpose), **split module**, **encapsulate**, **restrict dependencies**, **refactor** duplicates, **abstract common services**, **use an intermediary**.
- **Trade-offs:** refactoring costs effort now; more modules mean more interfaces and communication.
- **Validate:** change-impact metrics (modules touched per change).

### Q28 · Which changes deserve flexibility? (cost–benefit)
*You cannot make everything modifiable — how do you decide?*

**Answer**
- **Concern:** modifiability investment.
- **Approach:** list likely changes with **probability and cost-of-change** (from stakeholders and the utility tree); design flexible mechanisms only for changes that are **likely and costly**; otherwise rely on simple encapsulation. Rate scenarios (importance, difficulty) and attend to the high-importance ones first.
- **Tactics:** **defer binding** for frequent changes, **encapsulation** for moderate ones, none for unlikely ones.
- **Trade-offs:** over-engineering wastes effort (and slows performance); under-engineering makes the likely change expensive.
- **Validate:** compare predicted change cost with actual after the first changes; revisit with CBAM if budget-limited.

### Q29 · Remove the intermediary for speed — or keep it for flexibility?
**Answer**
- **Concern:** a classic **trade-off point** — performance versus modifiability.
- **Position:** an intermediary (adapter, broker, extra layer) reduces coupling and makes change cheaper, but adds overhead on every call. On a **hot path** with a **stable interface**, remove or bypass it; on a path where change is likely, keep it.
- **Tactics:** *reduce overhead* (performance) versus *use an intermediary* (modifiability).
- **Trade-offs:** document the choice as a **sensitivity/trade-off point** in an ATAM; add a conformance check so bypasses do not spread.
- **Validate:** measure the latency saved against the likely cost of future change.

---

# PART E — INTEROPERABILITY

### Q30 · A travel partner must query and book your hotel rooms
**Answer**
- **Concern:** interoperability — usefully exchanging *meaningful* information.
- **Scenario (QAS):** "A partner's system requests room availability for given dates (normal operation); the correct information is returned and a reservation is made, with 99.9% of requests handled correctly."
- **Tactics:** a **service layer** exposing *GetRoomAvailability (dates → rooms by type)* and *ReserveRoom (count, type, dates → success/failure)*; **discover service** (registry); **tailor interface** (translate formats); **orchestrate** multi-step flows; authenticate the partner and rate-limit.
- **Trade-offs/edge cases:** handle **duplicate requests, out-of-sequence messages and communication failure** (retry or queue and send later); idempotent reservation IDs; security exposure and load from external callers.
- **Validate:** contract tests with the partner; failure injection.

### Q31 · Two systems exchange data but misread each other (units, formats)
**Answer**
- **Concern:** **syntactic vs semantic** interoperability. Syntactic = the receiver can parse the data; **semantic** = both agree on its meaning (e.g. miles vs kilometres, date formats).
- **Scenario (QAS):** "System A sends a distance value (normal operation); System B interprets it correctly 99.9% of the time."
- **Tactics:** **tailor interface** (translation, normalisation), an agreed **data model/schema with explicit units**, **orchestrate**, validation at the boundary; reject and log unacceptable inputs.
- **Trade-offs:** translation adds latency and maintenance; a shared canonical model needs governance.
- **Validate:** data-contract tests with edge values.

### Q32 · Services appear and disappear dynamically
**Answer**
- **Concern:** interoperability — systems must **know about each other** at run time.
- **Scenario (QAS):** "A new service instance registers (normal operation); clients find and use it within five seconds."
- **Tactics:** **discover service** — a directory or registry lookup (possibly with indirection), **late binding** of the service location; **tailor interface** where versions differ.
- **Trade-offs:** the registry becomes a single point of failure (replicate it) and adds latency; binding to unknown services is a **security** risk — define a policy to reject and log unacceptable bindings.
- **Validate:** registration/de-registration tests; registry failure drill.

### Q33 · Integrate a legacy system that speaks a different protocol
**Answer**
- **Concern:** interoperability with an unchangeable system.
- **Scenario (QAS):** "The new system sends an order to the legacy system (normal operation); it is converted, delivered and acknowledged without changing the legacy system."
- **Tactics:** **tailor interface** — an **adapter/wrapper** that translates protocol and data (and buffers or smooths bursts); **orchestrate** multi-step interactions; a message queue for reliability.
- **Trade-offs:** the adapter is extra code to maintain and a potential bottleneck/failure point; translation costs latency; semantic gaps need explicit mapping.
- **Validate:** end-to-end tests with legacy data samples.

---

# PART F — TESTABILITY

### Q34 · Cannot test without calling the real payment gateway
**Answer**
- **Concern:** testability — **controllability** and **observability**.
- **Scenario (QAS):** "A tester runs the payment tests (test environment); 90% of the functionality is covered without the real gateway, using simulated responses."
- **Tactics:** **abstract data sources** and replaceable components (a **simulator/stub** for the gateway), **sandbox**, **specialised interfaces** to set and inspect state, **record/playback** of real exchanges.
- **Trade-offs:** simulators must be kept faithful to the real system; extra test interfaces need protection from production misuse.
- **Validate:** coverage and the share of tests that run without external dependencies.

### Q35 · An intermittent concurrency bug cannot be reproduced
**Answer**
- **Concern:** testability — **non-determinism** hides faults.
- **Scenario (QAS):** "A tester repeats a scenario under load (test environment); the failing interleaving is reproduced within 10 runs."
- **Tactics:** **limit non-determinism** (restrict unconstrained parallelism), **record/playback** of events, **executable assertions**, logging of the activity leading up to the fault, deterministic schedulers or seeded tests.
- **Trade-offs:** limiting concurrency may cost performance; heavy logging changes timing ("heisenbugs").
- **Validate:** repeat runs; measure reproduction rate.

### Q36 · Hidden state and tangled dependencies make testing hard
**Answer**
- **Concern:** testability — poor observability and high complexity.
- **Scenario (QAS):** "A developer tests one module in isolation (development); it can be set up and observed without starting the whole system."
- **Tactics:** **localise state storage**, **limit structural complexity** (reduce cyclic dependencies and external dependencies, enable **encapsulation**), **specialised interfaces** (test hooks), **abstract data sources**, executable assertions.
- **Trade-offs:** refactoring effort; test hooks add code paths.
- **Validate:** ability to unit-test each module independently; dependency metrics.

### Q37 · Limited time — which tests first? (using architecture)
**Answer**
- **Concern:** testing priorities and the link between architecture and testing.
- **Approach:** use the **utility tree** — test first the scenarios that are **high in business importance and high in architectural difficulty** (H,H); derive an **integration test plan** from module dependencies and interactions (the uses structure); prioritise quality-attribute scenarios, not only functions.
- **Supporting design:** switchable data sources, rollback of test changes so many tests can run, simulators for external systems.
- **Trade-offs:** lower-priority areas get less coverage — accept consciously and record the risk.
- **Validate:** defects found per test effort in the high-priority areas.

---

# PART G — USABILITY

### Q38 · Users make mistakes in a long form and want to undo
**Answer**
- **Concern:** usability — minimise the impact of user errors.
- **Scenario (QAS):** "A user makes an input error while filling a long form (normal operation); the user cancels or undoes it and loses no more than the last step."
- **Tactics:** *Support user initiative* — **undo** (keep prior state to restore), **cancel** (listen for the command, terminate, free resources, inform collaborators), **pause/resume**, **aggregate** (apply one action to a group).
- **Trade-offs:** undo needs stored state (memory and consistency handling); cancel must release resources and notify dependants correctly.
- **Validate:** error-recovery time, data lost on error, task-completion rate.

### Q39 · The system should anticipate what the user is trying to do
**Answer**
- **Concern:** usability — support **system initiative**.
- **Scenario (QAS):** "A new user begins a task (normal operation); the system offers relevant next steps and completes the task in fewer than five steps."
- **Tactics:** maintain a **task model** (infer what the user is attempting and offer help), a **user model** (knowledge level, preferences, expected response), a **system model** (expected behaviour, so it can give feedback such as progress and time remaining).
- **Trade-offs:** models add complexity and may raise **privacy** concerns; wrong predictions annoy users — keep them overridable.
- **Validate:** user testing (task time, errors, satisfaction).

### Q40 · A long-running operation must be pausable and cancellable
**Answer**
- **Concern:** usability and resource management.
- **Scenario (QAS):** "A user cancels a 10-minute export midway (normal operation); the operation stops within 2 seconds and all resources are released."
- **Tactics:** **cancel** (command listener, terminate, free resources, notify), **pause/resume** (checkpointing), **system model** to show progress, run the work asynchronously with a progress interface.
- **Trade-offs:** checkpointing adds complexity and storage; partial results must be consistent; cancellation of distributed work needs coordination.
- **Validate:** time-to-cancel, leaked-resource checks.

---

# PART H — OTHER ATTRIBUTES

### Q41 · Demand will grow 10× — scale up or scale out?
**Answer**
- **Concern:** **scalability** — horizontal (add servers to a cluster) versus vertical (add resources to one machine).
- **Scenario (QAS):** "User load grows tenfold over a year (growth); throughput and latency targets are still met with no redesign."
- **Reasoning:** *vertical* — simple, no application change, but has a ceiling and remains a single point of failure; *horizontal* — no hard ceiling, tolerates failure, fine-grained cost, but requires a **stateless or partitioned design**, a load balancer, and coordination (limited by the serial part of the workload).
- **Tactics:** stateless services, shared or partitioned data, caching, **maintain multiple copies**, auto-scaling.
- **Trade-offs:** distributed-systems complexity and consistency issues versus the limits of one big machine.
- **Validate:** scaling tests at 2×, 5×, 10×.

### Q42 · A new quality attribute with no standard theory (e.g., "green computing")
**Answer**
- **Concern:** how to handle an unfamiliar "X-ability".
- **Method (three steps):** (1) **model the attribute** — define it, its stimuli, responses and measures as a scenario; (2) **assemble tactics** from experience and literature (here: reduce data movement, scale down idle resources, efficient algorithms); (3) **construct a design checklist** by walking the seven design-decision categories.
- **Trade-offs:** energy savings may cost performance or availability (idle servers vs readiness).
- **Validate:** measure energy per transaction before and after.

---

# PART I — ASR, UTILITY TREE, BUSINESS GOALS

### Q43 · Find the ASRs in a vague requirements document for an online bank
**Answer**
- **Concern:** identifying **architecturally significant requirements (ASRs)** — those with a profound, measurable effect on the architecture.
- **Approach:** apply the indicators — **high business value or technical risk**, important to an influential stakeholder, **unique** (no existing component handles it), different from what the evolving design provides, or previously caused trouble. Use several sources: requirements documents and user stories, **leads from the seven design-decision categories**, stakeholder interviews (**Quality Attribute Workshop**), **business goals**, and the **utility tree**.
- **Likely ASRs for a bank:** security and auditability, availability (24×7), integrity of transactions, regulatory compliance, performance at peak, integration with third parties.
- **Edge case:** missing attributes in the document are themselves a warning — ask the stakeholders.
- **Validate:** each ASR is written as a scenario with a measure and agreed with the stakeholders.

### Q44 · Build a utility tree for a hospital patient-account system
**Answer**
- **Concern:** prioritising quality-attribute requirements.
- **Structure:** root *utility* → quality attributes (performance, availability, modifiability…) → refinements (e.g. transaction response time) → **scenarios**, each rated **(importance, difficulty) = (H/M/L, H/M/L)**.
- **Examples:** *Performance* — "update a patient's address under peak load completes in 0.75 s" **(H,M)**; "150 normalised transactions per second at peak" **(M,M)**. *Modifiability* — "a hospital changes a service fee by configuration within one day, no code change" **(H,L)**; "a maintainer fixes a defect in ≤3 person-days" **(H,M)**.
- **Use:** design first for **(H,H)** scenarios; reuse the tree in **ATAM** and to prioritise tests.
- **Validate:** stakeholders agree on ratings; each leaf is measurable.

### Q45 · Turn a business goal into quality attributes
*Goal: "Reduce claim-processing time by 40% within 12 months."*

**Answer**
- **Concern:** tracing quality attributes to business goals.
- **Method:** write goals as **"X to Y by when"** (current state → future state). A goal may lead to QAs, affect the architecture directly, or not affect it.
- **Derivation:** shorter processing → **performance** (throughput and latency of the claim workflow), **modifiability** (workflow/rules change without developers → workflow engine), **interoperability** (integrate with hospitals/insurers), **availability** (no stalled queues), **usability** (fewer manual steps).
- **Trade-offs:** each attribute costs something — prioritise through the utility tree.
- **Validate:** each derived QA becomes a scenario with a measure tied to the 40% target.

### Q46 · Is this requirement an ASR? ("The login page must be blue")
**Answer**
- **Concern:** distinguishing ASRs from ordinary requirements.
- **Test:** does it have a **profound, measurable effect on the structure**? Page colour does not — the architecture would be essentially the same. By contrast "the system must stay available at 99.99% across data-centre failures" **does** (it forces redundancy, replication and failover design), as does "support 10× load growth" or "integrate with an unchangeable legacy system".
- **Approach:** ask whether removing it would make the design **dramatically different**; whether it is costly or risky; whether it is unique.
- **Validate:** ASRs should appear as scenarios in the utility tree with high importance or high difficulty.

---

# PART J — VIEWS AND DOCUMENTATION

### Q47 · Which views to document for a high-traffic, globally distributed project?
**Answer**
- **Concern:** choosing views by stakeholder concern (Kruchten **4+1**).
- **Views:** **Logical** (end-user, functions), **Process** (integrators; concurrency, scalability, performance), **Development** (programmers/managers; module organisation, layers), **Physical** (system engineers; mapping to hardware, availability), plus **Scenarios** to tie them together.
- **Choice:** high traffic → emphasise the **Process** view (concurrency, scalability) and the **Physical** view (deployment); distributed team → the **Development** view (modules, work assignment). Not every project needs every view.
- **Principle:** document only what communicates the design and mitigates risk.
- **Validate:** each stakeholder can find the information they need in "their" view.

### Q48 · Stakeholders say "your architecture diagram doesn't help me"
**Answer**
- **Concern:** one diagram cannot serve every stakeholder.
- **Diagnosis:** the diagram mixes structures. A **structure** is the set of elements and relations; a **view** is a representation of a structure written for a particular stakeholder.
- **Fix:** match the structure to the concern — **module** structures (decomposition, uses, layers) for modifiability and work planning; **component-and-connector** structures (client-server, process, concurrency) for runtime behaviour; **allocation** structures (deployment, implementation, work assignment) for hardware, builds and teams — and give each audience their own view with its own notation.
- **Trade-offs:** more documents to keep consistent — keep a short guide on how views relate.
- **Validate:** ask each stakeholder to answer a typical question using only their view.

### Q49 · Map the 4+1 views to structures; how do the views relate?
**Answer**
- **Mapping:** Logical → module structure (object model); Process → C&C structure; Development → allocation to the development environment; Physical → allocation (deployment); Scenarios → ties them together.
- **Correspondence:** the views are interconnected; typically start from the Logical view and move to the Development and Process views, then the Physical view. Two strategies exist for logical-to-process mapping: **inside-out** (from the logical structure) and **outside-in** (from the physical structure). The bigger the project, the bigger the gap between logical and development views.
- **Supporting documents:** a Software Architecture Document and design guidelines recording key decisions.
- **Validate:** walk key scenarios across all views to check consistency.

---

# PART K — LAYERED ARCHITECTURE

### Q50 · Departure Control System (DCS): components per layer
*An airline needs a check-in and boarding system integrated with airport and partner systems.*

**Answer**
- **Concern:** modifiability, performance, availability, interoperability through **separation of concerns**.
- **Layers and components:** **Presentation** — check-in UI and kiosks; **Business** — check-in logic, seat allocation, baggage and weight rules, a **façade** and a **workflow/rules engine**; **Service layer** — interfaces to partners and airport systems; **Data** — passenger, flight and seat access with connection pooling; cross-cutting security, logging and operations.
- **Service-layer rule:** handle duplicate requests, out-of-sequence messages and communication failure with retry or queue-and-send-later.
- **Trade-offs:** each layer adds some latency; keep the hot path short.
- **Validate:** a utility-tree scenario such as "check-in completes in under 3 s at peak with one node failed", and conformance checks that no layer is skipped.

### Q51 · Shipping request needs three modules (container, transporter, ship)
**Answer**
- **Concern:** hiding complexity and reducing coupling.
- **Solution:** an **application façade** in the **business layer** exposing one operation, *PlaceShippingRequest*; the façade calls the modules that find the nearest empty container, the best transporter and a ship with spare capacity. A **workflow engine** can order the steps.
- **Benefits:** clients depend on one interface; a change in a module does not ripple outward; one place to change the flow.
- **Trade-offs:** the façade can become a "god object" and an extra hop; keep it thin and delegating.
- **Validate:** number of modules a client must know; ease of changing the flow.

### Q52 · Service-layer failures: duplicates, disorder, lost connections
**Answer**
- **Concern:** reliability of the **service layer**, which faces external systems.
- **Scenario (QAS):** "An external system sends a duplicate request (normal operation); the operation is applied once and the same response is returned."
- **Tactics:** **idempotent operations** and request IDs (duplicates), **sequence numbers/ordering** (out-of-sequence messages), **retry** and **queue-and-send-later** (communication failure), timeouts, exception handling, a clear error contract.
- **Trade-offs:** queues add latency and storage; storing IDs adds state.
- **Validate:** fault-injection tests for each of the three situations.

### Q53 · Client-side or server-side caching?
**Answer**
- **Concern:** performance in the presentation layer.
- **Reasoning:** **client-side** caches hold **per-user** data (preferences, addresses) — fast, no server round trip, but not shared and possibly stale. **Server-side** caches hold **shared** data (product codes, promotions) used by many users and back-end modules — one copy serves everyone. In practice use **both**.
- **Trade-offs:** staleness and invalidation, memory use, and **never cache sensitive data in the browser**.
- **Validate:** hit ratio, latency, and data-freshness requirement.

### Q54 · Excessive logging slows the system
**Answer**
- **Concern:** performance versus operability in the business layer.
- **Diagnosis:** **logging is expensive** (I/O, serialisation, contention).
- **Approach:** log only **actionable errors**, not routine events; use levels; **instrument** instead of logging everything — track request rate, error rate, duration and queue length; log asynchronously; implement logging as a **cross-cutting concern** (aspect-oriented) so it can be tuned centrally.
- **Trade-offs:** less logging means less detail when diagnosing incidents — keep a dynamic way to raise the level.
- **Validate:** latency with and without logging; ability to diagnose a test failure.

### Q55 · Insurance rules change monthly — and sessions must scale
**Answer**
- **Concern:** modifiability and scalability in the business layer.
- **Solution:** a **workflow engine and rules engine** (activities invoked step by step, manually or automatically, driven by metadata) so rule changes are **bound at run time** (defer binding); **session management** — client-based (cookies; scales well, limited data and weaker security) versus server-side persistent sessions (richer, but need shared storage for scaling).
- **Trade-offs:** rules engines are harder to test and debug; server-side sessions complicate horizontal scaling.
- **Validate:** time to change a rule; session behaviour when a server is removed.

---

# PART L — EVALUATION

### Q56 · Run an ATAM on this architecture — what happens and what do you produce?
**Answer**
- **Concern:** discovering risks and trade-offs early for the **most important** scenarios (it does not analyse everything).
- **Nine steps:** (1) present ATAM; (2) present business drivers; (3) present the architecture; (4) identify architectural approaches; (5) generate the **utility tree**; (6) **analyse approaches** against the top scenarios; (7) brainstorm and prioritise more scenarios with stakeholders; (8) analyse again; (9) present results. Phases: 0 preparation, 1 (steps 1–6) with decision-makers, 2 (steps 7–9) with wider stakeholders, 3 follow-up.
- **Outputs:** the architecture presentation, business goals, **prioritised scenarios**, **risks and non-risks**, **risk themes**, mapping of decisions to requirements, **sensitivity points** and **trade-off points**.
- **Cost:** about 20–30 person-days — use for large, risky projects; lightweight variants otherwise.
- **Validate:** the team agrees on the risk themes and owners for mitigation.

### Q57 · Classify findings: risk, non-risk, sensitivity point, trade-off point
*Decision: synchronous replication to a standby database; heartbeat every 30 s.*

**Answer**
- **Definitions:** a **risk** is a decision that may lead to undesirable consequences; a **non-risk** is a decision considered safe; a **sensitivity point** is a property of a component critical to achieving a quality-attribute response; a **trade-off point** is a sensitivity point for **more than one** attribute.
- **Findings:** *Non-risk* — synchronous replication guarantees no loss of committed data. *Sensitivity point* — the **heartbeat interval** determines time-to-detect a failure. *Risk* — a 30-second interval may violate a "recover within 30 seconds" requirement. *Trade-off point* — synchronous replication improves availability/integrity but **hurts performance** (write latency).
- **Output:** record each with the scenario, decision, rationale and consequence, then group into risk themes.
- **Validate:** confirm with the architect and quantify the effect.

### Q58 · Little time and budget — full ATAM or something lighter?
**Answer**
- **Concern:** choosing the evaluation effort.
- **Reasoning:** a **full ATAM** needs 20–30 person-days of an external team plus stakeholders — justified when a major mistake would be very costly. A **lightweight ATAM** takes half a day to a day, run by the internal team who already know the system, focusing on the top scenarios (a typical agenda is 4–6 hours). Peer review or the designer's own analysis can be even lighter.
- **Selection factors:** importance of the decision, number of alternatives, artefacts available, who sees the results, who evaluates, which stakeholders take part.
- **Trade-off:** less cost and ceremony versus less objectivity and coverage.
- **Validate:** record which risks the lighter review could miss and accept them explicitly.

### Q59 · Who should evaluate: the designer, peers, or outsiders?
**Answer**
- **Concern:** objectivity versus cost.
- **Designer self-evaluation** — the "test" in generate-and-test; continuous and cheap, but biased; depth depends on the importance of the decision and the number of alternatives.
- **Peer review** — scenarios chosen, architect presents, walk-through per scenario; cheap and repeatable, can be lightweight; less objective.
- **Outsiders** — objective and specialised, managers tend to listen; used for completed architectures and high-risk systems; costly and need ramp-up time.
- **Recommendation:** designer for every key decision, peer reviews regularly, outsiders (or full ATAM) at major milestones.
- **Validate:** findings are acted on.

### Q60 · Turn a long list of risks into risk themes
**Answer**
- **Concern:** communicating ATAM results to management.
- **Method:** group individual risks by **common root cause** — for example "no documented failover strategy", "insufficient test coverage of the integration layer", "single database as a bottleneck". For each theme state the **business impact** (which business goal it threatens) and a mitigation owner.
- **Why:** managers act on themes tied to business goals, not on dozens of technical findings.
- **Trade-offs:** grouping hides detail — keep the underlying list as an appendix.
- **Validate:** each theme maps to at least one business driver from step 2.

---

# PART M — CONFORMANCE, RECONSTRUCTION, TESTING

### Q61 · Code has drifted from the layered design (layers being skipped)
**Answer**
- **Concern:** **architectural conformance** — the code must match the documented architecture.
- **Diagnose:** reconstruct or analyse the as-built structure and compare with the intended one (for example, calls that skip a layer or bypass the data-access layer).
- **Fix and prevent:** an **architecturally evident coding style** (mark the layer or role in the code), **frameworks** that enforce structure (Spring, Hibernate), **code templates** (for example a fault-tolerant template), **updating the architecture documentation** when code changes (mark obsolete parts "no longer applicable"), plus reviews, team education, and folders per layer.
- **Trade-offs:** discipline and review effort; frameworks can create lock-in.
- **Validate:** automated dependency checks in the build.

### Q62 · A legacy system with no documentation must be migrated
**Answer**
- **Concern:** recovering the architecture so you can migrate and reuse parts.
- **Architecture reconstruction — four phases:** (1) **raw view extraction** from source code, build scripts and execution traces (classes, files, call relations, global data); (2) **database construction** in a common format; (3) **view fusion** — combine static and dynamic information with expert knowledge to group elements into layers/components; (4) **architecture analysis** — check conformance (for example, layers call only adjacent layers; data accessed only through the data layer).
- **Use:** identify reusable components (logging, security) and choose the migration target.
- **Trade-offs:** tool-assisted extraction is imperfect and needs expert review.
- **Validate:** walk-through with the people who know the system.

### Q63 · How does architecture help testing?
**Answer**
- **Concern:** the link between design and test effort.
- **Ways:** (1) the **utility tree** prioritises test cases by business importance and difficulty; (2) module dependencies and interactions define the **integration test plan**; (3) the architecture must be **designed for testability** — switchable data sources, ability to roll back test changes, replaceable components and simulators for payment, sensors or external identity systems.
- **Trade-offs:** testability mechanisms add interfaces and code that must be protected from misuse in production.
- **Validate:** coverage of high-priority quality scenarios and the share of tests runnable without external systems.

---

# PART N — AGILE AND ARCHITECTURE

### Q64 · A 20-person agile start-up — how much architecture up-front?
**Answer**
- **Concern:** balancing up-front architecture against rework.
- **Reasoning:** up-front architecture and risk work costs schedule; **rework** from late changes also costs schedule; the two trade off, producing a **sweet spot** that depends on size. For small systems (~10 KSLOC) the sweet spot is far to the left — agree only the **major patterns** and technology choices, work in short iterations, and use **spikes** to answer risky questions.
- **Guidance:** keep a lightweight architecture description, record key decisions, review them at each iteration, and refactor when **technical debt** rises.
- **Trade-offs:** speed now versus possible rework later.
- **Validate:** track rework and defects; revisit the amount of architecture as the system grows.

### Q65 · A 1,000-KSLOC programme with unstable requirements
**Answer**
- **Concern:** large scale demands more architecture, but instability makes a big-design-up-front risky.
- **Approach:** per the authors' advice — design quickly a **candidate architecture** that fixes the major structures and the ASRs; elaborate it incrementally; use **spikes/experiments** to settle trade-offs (for example latency of one design versus another); use **risk-driven milestones** (Incremental Commitment Model). A very large system warrants roughly 40% of the schedule on architecture and risk resolution.
- **Trade-offs:** commitment versus flexibility; too little up-front leads to costly rework, too much delays value.
- **Validate:** evaluate the candidate architecture early (lightweight ATAM) and adjust.

### Q66 · The agile team is accumulating technical debt — what to do?
**Answer**
- **Concern:** sustaining modifiability under rapid delivery.
- **Approach:** make the debt **visible** (list and rate it); **refactor** when debt gets too high rather than continuing to build on it; keep the architecture documentation **just enough** (write for the reader — but remember a future maintainer is a reader); add conformance checks; allocate time in each iteration for architectural work; an agile architect works **top-down** (structures for the QAs) and **bottom-up** (implementation constraints) at the same time.
- **Trade-offs:** time spent on debt reduces visible feature output now.
- **Validate:** modifiability scenarios (cost of the next change) and defect trends.
