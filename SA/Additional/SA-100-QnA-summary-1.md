# **Software Architecture — Condensed Scenario Q&A**

## **A. Availability (Q1–Q9)**

**Q1. Payment server crashes at peak**

Use heartbeat monitoring to detect crashes and active redundancy (hot standby) for failover. Synchronise state and use transactions/rollback to protect committed work. Validate failover time against the 99.99% availability target. Trade-off: cost and split-brain risk.

**Q2. Primary database fails — zero data loss**

Use synchronous replication, automatic failover, monitoring and state resynchronisation. Synchronous replication preserves committed writes but increases write latency. Validate RTO and RPO through failure drills.

**Q3. Intermittent network glitches**

Use timeouts, bounded retries, exponential back-off and exception handling. Make operations idempotent to prevent duplicate execution. Avoid retry storms through bounded queues and retry limits.

**Q4. Faulty production release**

Use rollback to a known-good version, staged deployment, shadow operation and regression testing. Ensure database changes are backward-compatible. Validate time-to-restore and change-failure rate.

**Q5. Memory leak causes eventual crashes**

Use condition monitoring and predictive monitoring to detect memory growth. Drain and restart affected nodes using escalating restart strategies. Scheduled restarts are temporary mitigation; fix the underlying leak.

**Q6. Cloud availability-zone failure**

Deploy redundant instances across multiple zones using load balancing, auto-scaling and replicated data. Apply graceful degradation and remove single points of failure. Trade-off: cross-zone cost, latency and CAP consistency/availability decisions.

**Q7. Message broker is a single point of failure**

Deploy replicated brokers with heartbeat monitoring, standby failover and state synchronisation. Clients should reconnect and handle duplicate messages. Trade-off: replication complexity and synchronisation overhead.

**Q8. Safety-critical sensor provides incorrect readings**

Use redundant sensors with voting, sanity checks, exception detection and condition monitoring. If correctness cannot be established, degrade to a safe mode. Validate using fault injection; beware of common-mode failures.

**Q9. Recommendation service fails but checkout must continue**

Use graceful degradation, timeouts, exception handling, fallback responses and dependency isolation. Preserve the critical checkout path while disabling recommendations. Validate by deliberately taking down the non-critical service.

## **B. Performance (Q10–Q16)**

**Q10. Product page slow during peak load**

Profile first to identify excessive demand or insufficient resources. Apply caching, CDN, concurrency, replicas and resource scaling. Validate using load tests and P95 latency.

**Q11. Registration dropdowns load slowly**

Cache rarely changing reference data on the server and use AJAX to load dependent lists only when required. Apply cache invalidation when data changes. Validate page-load time and server load.

**Q12. IoT sensors generate excessive events**

Control demand using sampling, rate limiting, event prioritisation and execution-time limits. Control resources using bounded queues, scheduling and horizontal scaling. Trade-off: dropped low-priority events and possible starvation.

**Q13. Too many layers slow down requests**

Reduce hot-path overhead by removing unnecessary intermediaries, batching calls, using façades and co-locating components. Retain layering elsewhere. Trade-off: performance improves but modifiability decreases.

**Q14. Database read bottleneck**

Use read replicas, caching, connection pooling, indexing, query optimisation and potentially sharding. Monitor replica lag and cache hit ratio. Trade-off: consistency, stale reads and operational complexity.

**Q15. Nightly batch exceeds its execution window**

Partition workloads and use concurrency, MapReduce, efficient algorithms and resource scheduling. Consider Amdahl's law: serial work limits parallel speed-up. Validate batch duration against increasing data volumes.

**Q16. Auto-scaling cannot handle sudden traffic spikes**

Use proactive scaling, pre-warmed instances, caching, queues, throttling and temporary vertical scaling. Trade-off: pre-provisioning costs money while throttling rejects requests. Validate with spike-load testing.

## **C. Security (Q17–Q23)**

**Q17. Insider modifies payroll data**

Apply authentication, authorisation, least privilege, separation of sensitive data, integrity checks and intrusion detection. Maintain audit trails, revoke access and restore backups. Authentication alone cannot stop authorised misuse.

**Q18. Denial-of-service attack**

Detect abnormal traffic and apply firewall filtering, rate limiting, bounded queues and exposure reduction. Add capacity and preserve legitimate traffic. Trade-off: aggressive filtering may block genuine users.

**Q19. SQL injection through a search form**

Use parameterised queries, input validation, least-privilege database accounts and ORM/stored procedures. Log suspicious activity and throttle offending sources. Validate through penetration testing.

**Q20. Google login with calendar access**

Use OpenID Connect for authentication and OAuth for authorisation. OAuth tokens grant scoped access without sharing the user's password. Protect tokens with TLS and short lifetimes.

**Q21. Sensitive data transmitted over the internet**

Use TLS/SSL with digital certificates, asymmetric key exchange and symmetric session encryption. Verify message integrity and encrypt data at rest. Trade-offs: encryption overhead and certificate management.

**Q22. Multi-tenant SaaS data isolation**

Enforce tenant identity in every data-access path, with authentication, authorisation, encryption and audit logging. Use separate schemas/databases for stronger isolation. Validate with automated cross-tenant access tests.

**Q23. Protect public application and internal database**

Use defence in depth: firewall, DMZ, web servers in the DMZ and database behind an internal firewall. Apply packet/application filtering, NAT, intrusion detection and least privilege. Validate through penetration testing.

## **D. Modifiability (Q24–Q29)**

**Q24. Add a new payment method quickly**

Encapsulate payment providers behind stable interfaces and use Adapter/Strategy patterns. Restrict dependencies so provider-specific changes remain isolated. Validate by measuring modules changed and development effort.

**Q25. Hospital administrators must change fees without developers**

Use configuration, metadata or a rules engine with runtime binding (defer binding). Separate business policy from implementation. Trade-off: greater initial complexity and runtime overhead.

**Q26. Replace database or migrate platforms**

Use a data-access layer, abstraction, ORM and encapsulation of vendor-specific functionality. Only the data-access layer should change. Trade-off: abstraction overhead and possible loss of vendor-specific features.

**Q27. Small change affects 15 modules**

Reduce coupling and increase cohesion through encapsulation, dependency restriction, module splitting, refactoring and shared abstractions. Use dependency analysis to identify ripple effects. Validate modules touched per change.

**Q28. Which changes deserve architectural flexibility?**

Prioritise changes using probability and cost-of-change. Use defer binding for frequent changes, encapsulation for moderate changes and avoid over-engineering unlikely changes. Use utility trees and CBAM to prioritise investments.

**Q29. Remove intermediary for performance or retain for flexibility?**

Remove intermediaries on stable, performance-critical hot paths; retain them where future changes are likely. This is a performance–modifiability trade-off point. Measure latency saved against future change cost.

## **E. Interoperability (Q30–Q33)**

**Q30. Travel partner must query and book hotel rooms**

Expose a service layer with defined contracts, service discovery, interface translation and orchestration. Handle duplicates through idempotency, ordering through sequence numbers and failures through retries/queues. Validate with partner contract tests.

**Q31. Systems exchange data but interpret it differently**

Distinguish syntactic interoperability (data can be parsed) from semantic interoperability (data has the same meaning). Use canonical schemas, explicit units, interface translation and boundary validation. Validate using data-contract tests.

**Q32. Services dynamically appear and disappear**

Use service discovery through a replicated registry and late binding of service locations. Validate registration and deregistration. Trade-off: registry availability, lookup latency and security of dynamically discovered services.

**Q33. Integrate an unchangeable legacy system**

Use an Adapter/Wrapper to translate protocols and data formats. Add message queues for reliable communication and orchestration for multi-step operations. Trade-off: adapter maintenance and potential bottlenecks.

## **F. Testability (Q34–Q37)**

**Q34. Cannot test without the real payment gateway**

Use abstraction, replaceable components, simulators, stubs, sandbox environments and record/playback. Focus on controllability and observability. Validate independent test coverage.

**Q35. Intermittent concurrency bug cannot be reproduced**

Reduce non-determinism using event recording/playback, deterministic scheduling, seeded tests, executable assertions and detailed logs. Trade-off: restricting concurrency may reduce performance; logging may alter timing.

**Q36. Hidden state and tangled dependencies**

Localise state, reduce cyclic dependencies, encapsulate modules and provide specialised test interfaces. Abstract external data sources. Validate independent unit testing and dependency complexity.

**Q37. Limited time — which tests first?**

Use the utility tree to prioritise scenarios with high business importance and high architectural difficulty (H,H). Derive integration tests from the uses structure and provide simulators/replaceable dependencies.

## **G. Usability (Q38–Q40)**

**Q38. Users make mistakes in long forms**

Provide undo, cancel, pause/resume and aggregation. Preserve previous state to support recovery. Validate error-recovery time, data loss and task-completion rate.

**Q39. System should anticipate user actions**

Use task, user and system models to predict user intent, provide suggestions and show feedback. Keep predictions overridable. Trade-off: complexity, privacy and incorrect predictions.

**Q40. Long-running operation must be cancellable**

Use asynchronous execution, cancellation listeners, checkpointing and pause/resume. Release resources and maintain consistent partial results. Validate cancellation time and resource leaks.

## **H. Other Quality Attributes (Q41–Q42)**

**Q41. Demand grows 10× — scale up or scale out?**

Vertical scaling adds resources to one machine but has hardware limits and a single point of failure. Horizontal scaling adds servers but requires stateless/partitioned services, load balancing and coordination. Validate at 2×, 5× and 10× load.

**Q42. New quality attribute such as green computing**

Define the attribute through measurable scenarios, identify relevant architectural tactics and build a design checklist. Example: reduce data movement, use efficient algorithms and scale down idle resources. Validate energy consumption per transaction.

## **I. ASRs, Utility Tree and Business Goals (Q43–Q46)**

**Q43. Identify ASRs in vague banking requirements**

Identify Architecturally Significant Requirements (ASRs) using business value, technical risk, stakeholder importance, uniqueness and design impact. Use stakeholder interviews, QAW, business goals and utility trees. Express every ASR as a measurable quality-attribute scenario.

**Q44. Build a utility tree for a hospital system**

Structure: Utility → Quality Attributes → Refinements → Scenarios. Rate each scenario by business importance and architectural difficulty (H/M/L). Prioritise H,H scenarios during architecture design and ATAM evaluation.

**Q45. Convert business goals into quality attributes**

Translate business goals into measurable targets (current state → desired state → deadline). Derive relevant attributes such as performance, modifiability, interoperability, availability and usability. Link each attribute to a measurable scenario.

**Q46. Is "login page must be blue" an ASR?**

An ASR has a significant, measurable impact on architectural structure. UI colour generally isn't an ASR; 99.99% availability, 10× scalability and legacy integration are. Ask: would removing this requirement dramatically change the architecture?

## **J. Architecture Views and Documentation (Q47–Q49)**

**Q47. Which views for a globally distributed, high-traffic system?**

Use Kruchten's 4+1 model:

- Logical: functionality and end-user concerns.
- Process: concurrency and performance.
- Development: modules and development organisation.
- Physical: deployment and hardware.
- Scenarios: connect and validate the views.

Emphasise Process and Physical views for high traffic.

**Q48. Stakeholders cannot understand one architecture diagram**

A structure represents elements and relationships; a view represents that structure for a particular stakeholder. Use module, component-and-connector (C&C) and allocation structures as appropriate. Maintain consistency across views.

**Q49. Map 4+1 views to architecture structures**

Logical → Module/Object structure; Process → C&C structure; Development → Development-environment allocation; Physical → Deployment allocation; Scenarios → Connect all views. Validate consistency by tracing important scenarios across views.

## **K. Layered Architecture (Q50–Q55)**

**Q50. Design layers for an airline Departure Control System**

- Presentation: check-in UI and kiosks.
- Business: check-in, seat allocation, baggage rules, façade and workflow engine.
- Service: external airport and partner integrations.
- Data: passenger, flight and seat repositories.

Apply security, logging and operations across layers. Keep hot paths short and validate performance and availability.

**Q51. Shipping request requires three modules**

Use an Application Façade in the business layer to expose one operation, `PlaceShippingRequest`, coordinating container, transporter and ship modules. This reduces client coupling. Keep the façade thin to avoid a God Object.

**Q52. Service layer receives duplicate, out-of-order and failed requests**

Use:

- Duplicate requests → Idempotency and request IDs.
- Out-of-order messages → Sequence numbers and ordering.
- Communication failures → Timeouts, retries and queue-and-send-later.

Validate each case through fault injection.

**Q53. Client-side versus server-side caching**

Client-side caching stores per-user data and avoids server round trips. Server-side caching stores shared data for multiple users and services. Use both where appropriate. Consider staleness, invalidation, memory and sensitive-data exposure.

**Q54. Excessive logging slows the application**

Use log levels, actionable-error logging, asynchronous logging and instrumentation for request rate, error rate, duration and queue length. Treat logging as a cross-cutting concern. Trade-off: reduced diagnostic detail.

**Q55. Insurance rules change monthly and sessions must scale**

Use workflow/rules engines with runtime binding (defer binding) for frequently changing business rules. Use client-based sessions for easier horizontal scaling or persistent server-side sessions with shared storage. Trade-off: rules-engine complexity and session-management overhead.

## **L. Architecture Evaluation (Q56–Q60)**

**Q56. Explain ATAM and its outputs**

ATAM has nine steps: present ATAM, business drivers and architecture; identify approaches; build utility tree; analyse approaches; generate stakeholder scenarios; analyse again; present results.

Outputs: prioritised scenarios, risks, non-risks, risk themes, sensitivity points and trade-off points. Full evaluation typically requires 20–30 person-days.

**Q57. Differentiate risk, non-risk, sensitivity and trade-off points**

- Risk: decision may produce undesirable consequences.
- Non-risk: decision considered safe.
- Sensitivity point: architectural property affecting a quality attribute.
- Trade-off point: sensitivity point affecting multiple quality attributes.

Example: synchronous replication improves integrity/availability but reduces performance.

**Q58. Full ATAM or lightweight ATAM?**

Use full ATAM (approximately 20–30 person-days) for large, high-risk systems. Use lightweight ATAM (approximately 4–6 hours) when budget and time are limited. Trade-off: lower cost but reduced coverage and objectivity.

**Q59. Designer, peers or external evaluators?**

- Designer: continuous, inexpensive but potentially biased.
- Peers: affordable, repeatable and useful for regular reviews.
- Outsiders: more objective and specialised but expensive.

Use designer evaluation continuously, peer reviews regularly and external evaluation at major milestones.

**Q60. Convert technical risks into risk themes**

Group risks by common root causes, identify their business impact and assign mitigation owners. Example: missing failover strategy, inadequate integration testing and database bottlenecks. Preserve individual risks as supporting details.

## **M. Conformance, Reconstruction and Testing (Q61–Q63)**

**Q61. Code deviates from layered architecture**

Perform architectural conformance analysis by comparing intended and as-built dependencies. Enforce boundaries using frameworks, coding conventions, templates, reviews and automated dependency checks. Update architecture documentation when necessary.

**Q62. Reconstruct architecture of an undocumented legacy system**

Four phases:

1. Raw view extraction from source, build scripts and execution traces.
2. Database construction in a common format.
3. View fusion using static/dynamic data and expert knowledge.
4. Architecture analysis for dependencies, layers and conformance.

Validate reconstructed architecture with domain experts.

**Q63. How does architecture help testing?**

Use utility trees to prioritise tests, module dependencies to derive integration tests, and testability-oriented design through replaceable components, simulators, switchable data sources and rollback. Validate coverage of high-priority scenarios.

## **N. Agile and Architecture (Q64–Q66)**

**Q64. How much upfront architecture for a small agile startup?**

Use lightweight upfront architecture: agree on major patterns and technologies, work iteratively and use spikes for risky decisions. Maintain key architectural decisions and refactor when technical debt increases. Balance initial design effort against future rework.

**Q65. Large 1,000-KSLOC project with unstable requirements**

Create a candidate architecture covering major structures and ASRs, then elaborate incrementally. Use experiments, risk-driven milestones and the Incremental Commitment Model. Evaluate early using lightweight ATAM.

**Q66. Agile team accumulating technical debt**

Make debt visible, prioritise and refactor it, maintain just-enough documentation, add conformance checks and allocate architectural work to every iteration. Balance short-term feature delivery against long-term modifiability.

## **Important revision strategy**

For EC3, I would focus on remembering these recurring concepts rather than memorising 66 separate answers:

| Concept                        | Questions |
| ------------------------------ | --------- |
| Availability tactics           | Q1–Q9     |
| Performance tactics            | Q10–Q16   |
| Security tactics               | Q17–Q23   |
| Modifiability tactics          | Q24–Q29   |
| Interoperability tactics       | Q30–Q33   |
| Testability tactics            | Q34–Q37   |
| Usability tactics              | Q38–Q40   |
| ASR and utility tree           | Q43–Q46   |
| Architecture views             | Q47–Q49   |
| Layered architecture           | Q50–Q55   |
| ATAM                           | Q56–Q60   |
| Conformance and reconstruction | Q61–Q63   |
| Agile architecture             | Q64–Q66   |

**My recommendation:** Learn the architectural tactic names and their application scenarios particularly well. In scenario-based questions, identifying the right tactic and justifying its trade-off is more useful than reproducing lengthy textbook explanations.

