
# **Software Architecture — 100 Scenario-Based Q&A: Condensed Notes**

## **Section A — Why Architecture Matters, Contexts and Definition (Q1–Q14)**

**Q1. Why invest in architecture instead of coding directly?**

Architecture determines quality attributes, supports change, enables early quality prediction, improves stakeholder communication, and captures difficult-to-change decisions. It also guides implementation, team structure, estimation, prototyping, reuse, component assembly and developer training.

**Q2. Why is quality determined by architecture rather than final testing?**

Quality must be designed into the system. Performance depends on resource usage and communication; modifiability on responsibility allocation and coupling; security on access control and protected communication; scalability on resource assumptions. Testing verifies these decisions but cannot fix fundamentally poor architectural choices.

**Q3. Why does maintenance cost exceed initial development cost?**

Around 80% of lifecycle cost can occur after deployment. Changes are **local** (one element), **non-local** (multiple elements, same architecture) or **architectural** (fundamental interaction changes). Good architecture makes frequent changes local through encapsulation and clear responsibilities.

**Q4. How does architecture help stakeholders agree on what is good?**

Architecture provides a common abstraction and communication language. Users prioritise performance and availability; customers focus on budget and schedule; managers focus on team coordination; architects balance these concerns using documented views and measurable quality attribute scenarios.

**Q5. What are examples of early, difficult-to-change decisions?**

Processor distribution, layering, synchronous versus asynchronous communication, hardware/OS dependencies, encryption and communication protocols. Changing these later can affect many elements, making them architectural changes.

**Q6. How does architecture constrain implementation?**

Architecture prescribes elements, interactions and responsibilities. For example, an architect allocates a 300 ms transaction budget across subsystems; each implementation team meets its own budget without needing to understand the entire system.

**Q7. How does architecture influence organisational structure?**

Through **Conway's Law**: system structure influences team structure. Architecture drives the work-breakdown structure, team ownership, communication channels, integration plans and maintenance responsibilities.

**Q8. How can architecture support an early executable prototype?**

Use **evolutionary prototyping**: build a skeletal system with communication, data access, logging, error handling and resource management, initially using stubs. Replace stubs incrementally while identifying performance and integration risks early.

**Q9. How should top-down and bottom-up project estimates be reconciled?**

Top-down estimates establish budget and schedule targets; bottom-up estimates from teams are usually more accurate for individual elements. Architecture defines the work units, allowing both estimates to be reconciled into a realistic development plan.

**Q10. How can architecture support products across multiple countries?**

Use a **software product line**. Reuse the architecture, requirements, code and infrastructure while defining fixed capabilities (accounts, ledger, security) and variable capabilities (currency, language, regulations).

**Q11. Should commodity services be built in-house?**

Prefer **COTS, open-source components or network services** where appropriate. Component assembly reduces time and cost, improves reliability and provides flexibility, provided components are isolated behind replaceable interfaces.

**Q12. Does architecture restrict developer creativity?**

Architecture restricts the design vocabulary to reduce complexity, improve reuse, interoperability, communication and analysis. It channels creativity toward differentiating functionality instead of repeatedly solving standard structural problems.

**Q13. Explain the Architecture Influence Cycle.**

Architecture is influenced by four contexts: **technical** (technology and quality requirements), **project lifecycle** (process and activities), **business** (organisational goals) and **professional** (architect skills). In return, architecture influences future requirements, organisational structure, business goals and future architectural choices.

**Q14. Why engage stakeholders early?**

Stakeholders have different concerns and constraints. Early engagement helps identify priorities, negotiate trade-offs, manage expectations and avoid late conflicts. Workshops such as QAW can capture and prioritise their scenarios.

## **Section B — Structures, Views and Documentation (Q15–Q28)**

**Q15. Define software architecture and its three implications.**

Architecture is the **set of structures needed to reason about a system**, comprising software elements, their relationships and their properties. It is an abstraction, every system has an architecture whether documented or not, and element behaviour is architectural when it affects system-level reasoning.

**Q16. Why is a box-and-line diagram insufficient?**

It omits element properties, relationship semantics and behaviour. An arrow could represent a call, message, data flow or deployment relationship. Proper architecture documentation must describe elements, relations and relevant properties.

**Q17. What are the three categories of architectural structures?**

- **Module structures:** code organisation and functional responsibility.
- **Component-and-connector (C&C) structures:** runtime components and their interactions.
- **Allocation structures:** mapping software to hardware, teams and development environments.

**Q18. Is there one single architecture diagram?**

No. Architecture consists of multiple structures. Module views help reason about modifiability; concurrency views about parallelism and performance; deployment views about performance, availability and security.

**Q19. Distinguish structure from view.**

A **structure** is the actual set of elements and relationships. A **view** is its documented representation for stakeholders. Architects design structures and document views.

**Q20. Name useful module structures.**

- **Decomposition:** hierarchical breakdown of modules; supports modifiability and team organisation.
- **Uses:** dependency relationships; supports incremental development and functional subsets.
- **Layer:** cohesive services exposed through interfaces; supports portability.
- **Data model:** entities and relationships.
- **Class/generalisation:** inheritance and reuse relationships.

**Q21. Name important C&C structures.**

- **Service:** independently developed services interacting.
- **Concurrency:** logical threads, parallelism and contention.
- **Shared-data/repository:** data producers, consumers and stores.
- **Client-server:** clients, servers and protocols.
- **Process:** processes/threads and their communication and synchronisation.

These support reasoning about runtime performance, security and availability.

**Q22. Which structure answers where modules run and who builds them?**

**Allocation structures:**

- **Deployment:** software components mapped to hardware.
- **Implementation:** software mapped to files and repositories.
- **Work assignment:** modules allocated to development teams.

**Q23. Why use the human-body analogy for architecture documentation?**

Different specialists view different body structures and behaviours. Similarly, software requires multiple interconnected views for different stakeholders. No single diagram describes everything.

**Q24. Explain Kruchten's 4+1 view model.**

- **Logical:** functionality and object model; end users.
- **Process:** concurrency and synchronisation; integrators.
- **Development:** code/module organisation; developers and managers.
- **Physical:** software-to-hardware mapping; system engineers.
- **Scenarios (+1):** use cases validate and connect the other four views.

**Q25. How do SEI structures map to 4+1, and how should documentation modernise?**

Module structures broadly map to Logical; C&C to Process; Allocation to Development and Physical. Modern documentation uses UML, API contracts, sequence diagrams, CI/CD and repository structures, containers/Kubernetes, deployment diagrams and Infrastructure as Code.

**Q26. What is architectural drift and how can it be prevented?**

Drift occurs when implementation stops conforming to architecture—for example, UI code directly accessing a database or bypassing a publish-subscribe mechanism. Prevent it through architecturally evident coding, frameworks, templates, code reviews, developer education and synchronised documentation.

**Q27. Is architecture documentation incompatible with Agile?**

No. **Write for the reader** and document the views stakeholders need. Use lightweight, evolving documentation. The notes cite Boehm and Turner's approximate up-front design sweet spots: 10 KSLOC—low; 100 KSLOC—20% of schedule; 1,000 KSLOC—40%.

**Q28. Should Agile projects use BDUF or no upfront design?**

Neither extreme. Establish an initial architecture, run experiments or **spikes** to resolve technical risks, and refactor when technical debt becomes excessive. Balance upfront risk reduction against later rework according to project size and complexity.

## **Section C — Quality Attributes, Scenarios and Tactics (Q29–Q52)**

**Q29. What are the three requirement categories, and how are quality requirements expressed?**

- **Functional:** what the system does.
- **Quality attributes:** how well the system behaves.
- **Constraints:** predetermined design decisions.

Express a quality attribute through six scenario parts: **source, stimulus, environment, artifact, response and response measure**.

**Q30. Write an availability scenario.**

A database crash occurs during normal operations. A heartbeat monitor detects it, logs and reports the fault, and switches to a hot standby. Measure availability percentage, detection time and recovery/failover time.

**Q31. What are the three availability tactic categories?**

- **Detect faults:** ping/echo, heartbeat, monitoring.
- **Recover from faults:** redundancy, retry, rollback.
- **Prevent faults:** removal from service, transactions.

The goal is to prevent faults from becoming observable failures or limit their effects.

**Q32. List availability detect-fault tactics.**

**Ping/echo, monitor, heartbeat, timestamp, sanity checking, condition monitoring, voting, exception detection and self-test.** They detect reachability problems, unhealthy states, invalid outputs, out-of-order events, replica disagreements and abnormal execution.

**Q33. What are the recover-from-fault tactics?**

Preparation/repair: **active redundancy (hot), passive redundancy (warm), cold spare, exception handling, rollback, software upgrade, retry, ignore faulty behaviour, degradation and reconfiguration.**

Reintroduction: **shadow, state resynchronisation, escalating restart and non-stop forwarding.**

**Q34. What are the prevent-fault tactics?**

**Removal from service, transactions, predictive model, exception prevention and increased competence set.** Also verify fault logging, notification, recovery responsibilities, coordination, queue capacity, binding-time compatibility and technology limitations.

**Q35. Define performance and its scenario.**

Performance is the ability to meet timing requirements under particular demand. Scenario parts: source, event stimulus, system/component artifact, operating environment, processing/service response and measures such as **latency, throughput, deadline, jitter and miss rate**.

**Q36. Which performance tactics control resource demand?**

**Manage sampling rate, limit event response, prioritise events, reduce overhead, bound execution time and increase resource efficiency.** For example, prioritise payment/bid submission over analytics during peak traffic.

**Q37. Which performance tactics manage resources?**

**Increase resources, increase concurrency, maintain multiple copies of computations, maintain multiple copies of data, bound queue sizes and schedule resources.**

**Q38. Why can an ESB reduce performance?**

Intermediaries improve modifiability but add processing and communication overhead. Evaluate responsibility allocation, coordination mechanisms, data model, component mapping, resource management, binding time and technology choices to identify bottlenecks.

**Q39. Define security using CIA and write a scenario.**

- **Confidentiality:** prevent unauthorised access.
- **Integrity:** prevent unauthorised modification.
- **Availability:** preserve legitimate access.

Supporting concepts: authentication, authorisation and nonrepudiation. A remote employee attempting to alter salary data should be blocked, logged and reported, with correct data restored.

**Q40. What are the four categories of security tactics?**

**Detect, resist, react and recover.** Detection includes intrusion detection, denial-of-service detection, message-integrity verification and message-delay detection.

**Q41. Which tactics resist attacks?**

**Identify actors, authenticate actors, authorise actors, limit access, limit exposure, encrypt data, separate entities and change default settings.** Apply these through identity controls, rate limits, TLS, network isolation and minimal public endpoints.

**Q42. What should happen after an intrusion?**

**React:** revoke access, lock computers/accounts and inform actors.\
**Recover:** use availability recovery techniques and maintain an **audit trail** to trace actions and restore data. Security must assume that attacks can succeed.

**Q43. Define modifiability and its planning questions.**

Modifiability concerns the **cost and risk of change**. Ask: **What can change? How likely is the change? When will it happen and who makes it?** Measure affected elements, effort, time, money, side effects and defects.

**Q44. What are the modifiability tactics?**

- **Split Module:** reduce module size.
- **Increase Semantic Coherence:** group related responsibilities.
- **Encapsulate:** hide implementation behind interfaces.
- **Use an Intermediary:** break direct dependencies.
- **Restrict Dependencies:** limit interactions.
- **Refactor:** remove duplicated responsibilities.
- **Abstract Common Services:** generalise shared functionality.
- **Defer Binding:** postpone decisions to build/runtime where appropriate.

For GST changes, isolate tax rules in a configurable rules engine.

**Q45. Define testability and give its scenario.**

Testability is the ease with which software can be made to demonstrate faults through execution-based testing. Components should expose controllable inputs and observable outputs/state. Measure test preparation time, coverage, fault detection effort and probability of revealing a fault.

**Q46. What are the testability tactics?**

**Control and observe state:** specialised interfaces, record/playback, localise state storage, abstract data sources, sandbox and executable assertions.

**Limit complexity:** limit structural complexity and non-determinism.

**Q47. What are the user-initiative usability tactics?**

**Cancel, pause/resume, undo and aggregate.** They let users stop operations, temporarily suspend them, restore earlier states and perform actions on groups of objects.

**Q48. What are the system-initiative usability tactics?**

Maintain a **task model**, **user model** and **system model**, plus appropriate feedback and assistance. The system uses these models to understand what the user is doing, adapt its behaviour and communicate expected outcomes.

**Q49. Define interoperability and its tactics.**

Interoperability is the ability of systems to exchange **meaningful information**. **Discover Service** locates the required service; **Orchestrate** coordinates invocation order; **Tailor Interface** translates, buffers or adapts information between systems.

**Q50. Define other important quality attributes.**

- **Variability:** planned production of system variants.
- **Portability:** move software across platforms.
- **Development distributability:** support distributed development.
- **Scalability:** horizontal (scale out) and vertical (scale up).
- **Deployability:** delivery and invocation on a host.
- **Mobility:** adaptation to mobile platform constraints.
- **Monitorability:** ability to monitor runtime behaviour.
- **Safety:** avoid or limit states causing harm.
- **Conceptual integrity:** consistent architectural design.
- **Marketability:** architecture itself contributes to product positioning.
- **Quality in use:** effectiveness, efficiency and freedom from risk.

**Q51. How do you design for a new quality attribute such as green computing?**

Use three steps: **model the attribute as a scenario, assemble relevant tactics from related quality attributes, and construct design checklists**. For green computing, measure energy/CO₂ and adapt performance or availability tactics such as shutting down idle resources.

**Q52. What are the pros and cons of standard quality-attribute lists?**

Standards such as ISO 25010 help identify overlooked concerns and create domain-specific checklists. However, no list is complete, categories can overlap, and irrelevant attributes can distract. Stakeholder goals and concrete scenarios must determine actual priorities.

## **Section D — ASRs, QAW, PALM and Architecture Activities (Q53–Q62)**

**Q53. Which requirements are architecturally significant?**

An **ASR** profoundly affects architecture. Examples: 10,000 concurrent users, real-time fraud detection and organisational customisation. A blue screen background is not an ASR because it does not significantly shape the system structure.

**Q54. What drives ASR identification, and what makes a requirement challenging?**

Drivers include business goals, stakeholder concerns, quality attributes, regulations, technology, budget and time-to-market. Requirements are challenging when implementation is not straightforward or presents technical risk—for example, real-time fraud detection, high availability or regulatory security.

**Q55. How do you identify ASRs from requirements documents?**

Start with user stories and explicit quality requirements, then examine design-decision categories: responsibility allocation, coordination, data, resources, mapping, binding time and technology. Also use business goals, stakeholder interviews/QAW, design decisions and utility trees.

**Q56. What are the seven QAW steps?**

1. Presentation and introduction.
2. Business mission presentation.
3. Architectural plan presentation.
4. Identify architectural drivers.
5. Brainstorm stakeholder scenarios.
6. Consolidate similar scenarios.
7. Prioritise scenarios through stakeholder voting.

**Q57. How are 40 QAW scenarios prioritised?**

Each stakeholder receives votes equal to **30% of the consolidated scenario count**—12 votes for 40 scenarios. Votes are allocated to important scenarios, then totalled to establish a stakeholder-backed priority ranking.

**Q58. Explain PALM.**

**PALM = Pedigreed Attribute eLicitation Method.** It connects quality attributes to the business goals that justify them. Steps include presenting business and architecture drivers, eliciting and prioritising business goals, identifying quality attributes, assigning a business-goal pedigree to each driver, and reviewing results.

**Q59. How do business goals relate to architecture?**

Express goals as **current state X → desired state Y by when**. Business goals may generate quality requirements, directly constrain architecture, or have no architectural impact. Each quality requirement should have a business justification.

**Q60. What is a utility tree and how do ASRs appear in it?**

A utility tree organises quality attributes into branches and detailed scenarios into leaves. Each leaf receives **importance and difficulty ratings (H/M/L)**. High-importance scenarios, especially difficult ones, are key architectural drivers.

**Q61. How should an architect choose an ASR identification method?**

- **Requirements document:** quickest starting point.
- **QAW:** rich, consensus-based stakeholder scenarios.
- **PALM:** connects drivers to business goals.
- **Utility tree:** organises, refines and prioritises scenarios.

The architect remains accountable for ASRs and must plan stakeholder engagement into the project.

**Q62. What architecture activities are required in every development process?**

**Make the business case; understand ASRs; create/select architecture; document and communicate it; analyse/evaluate it; implement and test against it; ensure conformance.** Waterfall, Agile, iterative and model-driven approaches differ in timing and formality, not in the need for these activities.

## **Section E — Architectural Patterns (Q63–Q80)**

**Q63. Define an architectural pattern and its properties.**

A pattern links **context, problem and solution**. Its solution defines element types, connectors, topology and semantic constraints. Patterns capture proven experience, provide shared vocabulary, document architecture, support quality attributes and act as building blocks for complex systems.

**Q64. When should you use the Layers pattern?**

Use **Layers** to separate concerns and enable independent development, portability and reuse. Each layer offers cohesive services through interfaces, with unidirectional allowed-to-use relationships. Weaknesses: extra complexity, up-front cost and runtime performance overhead.

**Q65. What are the Layers pattern variants?**

- **Relaxed Layered System:** a layer may use any lower layer, not just the adjacent one. More flexibility/performance, but less maintainability.
- **Layering through System Inheritance:** higher layers inherit lower-layer implementations. This creates tight coupling and the **fragile base class problem**.

Examples include virtual machines, APIs, information systems and Windows NT.

**Q66. When should you use Pipes and Filters?**

Use it for sequential stream transformations. **Filters** transform data incrementally; **pipes** transfer ordered data between filters. It supports reuse, recombination, parallel processing and rapid prototyping. Weaknesses include state sharing, transformation overhead and difficult error handling.

**Q67. When should you use the Blackboard pattern?**

Use **Blackboard** when no predetermined algorithm can solve an immature or complex problem, such as speech recognition. It contains a shared **blackboard**, independent **knowledge sources** and a **control component** that activates sources opportunistically based on current solution progress.

**Q68. When should you use the Broker pattern?**

Use **Broker** for distributed remote-service invocation without clients knowing server locations. Participants: **clients, servers, brokers, bridges, client-side proxies and server-side proxies**. It provides location transparency and heterogeneous interoperability, but adds latency, complexity and a potential single point of failure.

**Q69. When should you use MVC?**

Use **Model-View-Controller** for interactive applications with multiple representations of the same data. Model holds core data/functionality; View displays it; Controller handles input. Model changes notify registered views through publisher-subscriber change propagation. Weaknesses include coupling and update overhead.

**Q70. Compare MVC and PAC.**

**MVC:** one coherent model with multiple views/controllers.\
**PAC (Presentation-Abstraction-Control):** hierarchy of cooperating agents, each with presentation, abstraction and control. PAC suits systems such as air-traffic control with global, sector and individual-agent interfaces.

**Q71. When should you use Microkernel?**

Use **Microkernel** for extensible platforms supporting multiple applications and evolving hardware/software. Its five participants are **microkernel, internal servers, external servers/personality, adapters/emulators and clients**. It improves portability and extensibility but adds performance and design complexity.

**Q72. When should you use Reflection?**

Use **Reflection** when software must change selected behaviour at runtime without changing base-level source code. The **meta level** represents system structure/behaviour; the **base level** contains application logic; the **Metaobject Protocol (MOP)** modifies metaobjects and influences subsequent base-level behaviour.

**Q73. Compare Client-Server and Peer-to-Peer.**

- **Client-Server:** centralised service providers and requesting clients; suitable for payroll and controlled shared services. Risks: server bottleneck and single point of failure.
- **P2P:** equal peers share resources directly; suitable for file sharing and distributed communities. Risks: more difficult security, consistency, availability and recovery.

**Q74. When should you use SOA?**

Use **Service-Oriented Architecture** to expose business capabilities across heterogeneous platforms and organisations. Components include service providers, consumers, ESB, registry and orchestration server; connectors include SOAP, REST and asynchronous messaging. Weaknesses: complexity, middleware overhead and independent service evolution.

**Q75. Compare Publish-Subscribe and Shared-Data.**

- **Publish-Subscribe:** producers announce events and unknown consumers subscribe; useful for decoupled many-to-many event distribution. Risks: latency, ordering and delivery guarantees.
- **Shared-Data:** independent accessors read/write a persistent shared store. Risks: store bottleneck, single point of failure and tighter data coupling.

**Q76. When should you use Map-Reduce?**

Use **Map-Reduce** for large-scale distributed batch analysis. Map functions process data and emit key-value pairs; reduce functions aggregate results; infrastructure handles deployment, data movement and failure recovery. Avoid it for small datasets, uneven partitions or real-time processing.

**Q77. When should you use Multi-Tier?**

Use **Multi-Tier** to separate execution into logical groups such as presentation, application and data tiers. Components belong to exactly one tier. It enables independent deployment and scaling but introduces up-front cost and complexity.

**Q78. Why is there no architecture pattern that gives maximum quality at zero cost?**

Patterns address particular problems but have side effects on other quality attributes. **Tactics augment patterns** to meet system-specific requirements. For example, Broker improves distribution flexibility but may hurt performance and availability; adding resources or replicas introduces cost and further design trade-offs.

**Q79. What are the POSA pattern categories?**

- **From Mud to Structure:** Layers, Pipes and Filters, Blackboard.
- **Distributed Systems:** Broker.
- **Interactive Systems:** MVC, PAC.
- **Adaptable Systems:** Reflection, Microkernel.

The wider C&C catalogue also includes Client-Server, P2P, SOA, Publish-Subscribe, Shared-Data, Map-Reduce and Multi-Tier.

**Q80. How would you combine Layers, Microkernel and Pipes and Filters for a media-processing suite?**

Use a **hybrid**: Microkernel for the extensible core and plug-in codecs; Pipes and Filters for the stream-processing pipeline; Layers inside individual filters for portability. Patterns can be combined and augmented with tactics to satisfy specific quality requirements.

## **Section F — Evaluation, Conformance and Reconstruction (Q81–Q88)**

**Q81. Why evaluate architecture, and what are the three evaluation forms?**

Evaluate early to identify design problems and quality trade-offs before implementation makes them expensive. Three forms: **designer analysis, peer evaluation during design and external evaluation**. Peer review selects scenarios, presents the architecture, traces each scenario and records problems for correction or explicit acceptance.

**Q82. Explain ATAM and its nine steps.**

**ATAM (Architecture Tradeoff Analysis Method)** evaluates architecture against business goals and prioritised quality attributes.

1. Present ATAM.
2. Present business drivers.
3. Present architecture.
4. Identify architectural approaches.
5. Generate a quality attribute utility tree.
6. Analyse architectural approaches against scenarios.
7. Brainstorm and prioritise stakeholder scenarios.
8. Analyse approaches against new high-priority scenarios.
9. Present results: risks, nonrisks, sensitivity points, trade-off points and risk themes.

**Q83. Define risk, nonrisk, sensitivity point and trade-off point.**

- **Risk:** decision that may produce undesirable quality consequences.
- **Nonrisk:** decision judged safe.
- **Sensitivity point:** decision significantly affects a quality attribute.
- **Trade-off point:** decision affects multiple attributes in opposite directions.

Example: increasing heartbeat frequency improves failure detection but consumes more processing and network capacity. ATAM outputs include risks, nonrisks, risk themes, sensitivity points and trade-off points.

**Q84. What is Lightweight Architecture Evaluation?**

A smaller ATAM-based review for less risky projects, typically **4–6 hours or half a day**, often using internal reviewers. A full ATAM requires approximately **20–30 person-days** and is justified for large, costly, high-risk projects.

**Q85. How do you prevent code from drifting away from architecture?**

Use **architecturally evident coding styles, frameworks, code templates, updated architecture documentation, developer education and code reviews**. Tools such as SonarQube can detect prohibited dependencies and enforce architectural rules.

**Q86. How do you reconstruct an undocumented legacy architecture?**

Purpose: understand an undocumented system, support migration and identify reusable components.

Phases: **raw view extraction → database construction → view fusion → architecture analysis**. Combine static source-code analysis, dynamic execution traces and expert grouping. Tools include Dali, ARMIN, Lattix, SonarJ/SonarQube, Structure101 and DiscoTect.

**Q87. What techniques belong in the presentation and business layers?**

- **Presentation:** client/server caching, AJAX for asynchronous UI updates and responsive design.
- **Business:** application façade, session management, workflow/rules engines and aspect-oriented design for cross-cutting concerns such as logging, auditing, caching and security.

**Q88. What techniques belong in the data and services layers?**

- **Data:** connection pooling, replication/copies, transactions, ORM, stored procedures and parameterised SQL to prevent injection.
- **Services:** handle duplicate requests, out-of-order messages and communication failures using idempotency, sequencing, retries and queues.

Examples: cache Aadhaar location dropdown data; expose hotel booking through service APIs; use a façade for shipping workflows; use SSL/TLS to secure browser-server communication.

## **Section G — Testing, Cloud, Mobile, Big Data, Security and Management (Q89–Q96)**

**Q89. How does architecture support testing?**

1. Prioritise tests using high-value/high-impact utility-tree scenarios.
2. Build integration test plans from module dependencies and interactions.
3. Design for testability through replaceable data sources, rollback, simulators, sandboxing and observable system state.

**Q90. Define cloud, its NIST characteristics and models.**

**NIST characteristics:** on-demand self-service, ubiquitous network access, resource pooling, rapid elasticity, measured service and multi-tenancy.

**Service models:**

- **SaaS:** consume applications.
- **PaaS:** deploy applications using provider-supported platforms.
- **IaaS:** provision compute, storage and networking.

**Deployment models:** private, public, community and hybrid.

Cloud economics comes from economies of scale, hardware discounts, shared infrastructure, virtualisation, higher utilisation, lower administration cost and multi-tenancy.

**Q91. Explain CAP theorem and cloud availability.**

CAP states that a distributed system cannot simultaneously guarantee **Consistency, Availability and Partition Tolerance**. AP favours availability with eventual consistency; CP favours consistency while sacrificing availability during certain partitions.

Amazon's rule of thumb: favour availability when adding items to a cart, but consistency when submitting an order. HDFS handles failures through block replication, NameNode metadata and DataNode heartbeats/recovery.

**Q92. Explain cloud multi-tenancy and cloud-native applications.**

Multi-tenancy allows multiple organisations to share an application instance, with tenant separation such as `Org_ID`. Choose tenancy independently for web, application and data tiers based on workload, sensitivity and security.

Cloud risks include inadvertent data sharing, VM escape, side-channel attacks and denial of service. Cloud-native applications use PaaS, microservices, containers, CI/CD, DevOps, automation, loose coupling and elastic resources.

**Q93. Which mobile app type and Android components suit a courier application?**

Native apps provide performance and device access; web/PWAs simplify deployment; hybrid apps combine web technology with native capabilities. For a courier app requiring GPS/camera and offline operation, native or hybrid is suitable.

Android components:

- **Activity:** package list and delivery UI.
- **Service:** background server synchronisation.
- **Content Provider:** local SQLite/file storage.
- **Broadcast Receiver:** connectivity-restored event triggers sync.

**Q94. Compare Hadoop, Spark and NoSQL for fraud detection.**

- **Hadoop/HDFS/MapReduce:** distributed storage and batch processing of large historical datasets. HDFS replicates blocks; MapReduce uses map and reduce stages.
- **Spark:** distributed computing engine that supports in-memory processing and faster iterative analytics than traditional disk-oriented MapReduce.
- **NoSQL:** scalable distributed data storage, often using flexible schemas and eventual consistency.

For fraud detection, use Hadoop/Spark for historical pattern analysis; use a low-latency stream-processing or online service architecture for real-time detection rather than batch MapReduce.

**Q95. Which technologies support enterprise security and integration?**

- **OAuth:** delegated authorisation through tokens, allowing an application to access agreed resources without receiving the user's password.
- **LDAP:** directory-based identity lookup and validation, useful for frequent reads of relatively stable user data.
- **IAM:** enterprise authentication, authorisation, roles, delegation and identity federation.
- **Firewalls:** control network traffic using packet filtering, circuit-level gateways, application-layer filtering and address hiding/NAT.
- **DMZ:** buffer zone between the public Internet and internal network, typically protected by firewalls.
- **BPM tools:** automate and monitor business processes; logging frameworks such as Log4j capture operational information.

**Q96. Explain project planning, management and architectural governance.**

Planning starts top-down and is refined through bottom-up component estimates. The architect manages **quality attribute trade-offs and technical risks**; the PM manages **scope, features, schedule and project execution**. Track size, schedule deviation, productivity, defects, open issues and risks.

Governance has four responsibilities: **controls, compliance, processes and accountability**. PM and architect must coordinate on scope, schedule, cost, risk and stakeholder concerns.

## **Section H — CBAM, Architecture Competence, ML and Synthesis (Q97–Q100)**

**Q97. Explain CBAM.**

**CBAM (Cost Benefit Analysis Method)** compares architectural strategies economically. Build utility-response curves for quality scenarios, assign best/worst utility values of 100/0, weight scenarios by priority, calculate benefit:
$$B_i = \sum_j (b_{i,j} \times W_j)$$

where $b_{i,j} = U_{\text{expected}} - U_{\text{current}}$.

Then calculate:

$$VFC = \frac{B_i}{C_i}$$

Rank strategies by **Value for Cost** and select within budget, considering uncertainty and risk.

**Q98. What makes an effective software architect?**

Individual competence combines **technical knowledge, business knowledge and soft skills**. The SEI framework groups competence into **Duties, Skills and Knowledge**. Architects also need leadership, communication, negotiation, diplomacy, stakeholder management and the ability to explain trade-offs. Organisational competence requires standard processes, career paths and governance.

**Q99. Explain machine-learning types and the model-building process.**

- **Supervised:** learn from labelled data; classification/regression.
- **Unsupervised:** find patterns in unlabelled data; clustering.
- **Reinforcement:** learn actions through environmental feedback.
- **Deep learning:** neural networks for image, audio, video and language tasks.

Model development: **identify business problem → identify features → select algorithm → train/test/validate → experiment and improve**.

Example claim-image architecture: trigger → blob storage → Azure Function → ML service → classification result/metadata → claims processing. Tools: Scikit-learn, PyTorch, TensorFlow, Apache Mahout and Spark MLlib.

**Q100. Design a cloud-based GST filing SaaS system end-to-end.**

- **ASRs:** tenant isolation/security, peak availability and scalability, quarterly GST-rule modifiability, government-gateway interoperability, auditability and time-to-market.
- **Scenarios:** specify measurable security, availability and modifiability outcomes using the six-part quality attribute format.
- **Tactics:** heartbeats, hot redundancy, transactions and retries for availability; authentication, authorisation, encryption, tenant separation and audit for security; encapsulation, modularity and runtime-configurable rules for modifiability; prioritisation, auto-scaling and caching for performance.
- **Patterns:** Layers for application separation, Multi-Tier for deployment, SOA/Broker for government integration, Publish-Subscribe for notifications and MVC for UI.
- **Cloud:** SaaS with per-tier multi-tenancy, tenant-isolated data, load balancing, auto-scaling, replication, automation and no single point of failure.
- **CAP:** favour availability for uploads, but consistency for final filing/ledger operations.
- **Evaluation:** peer review, lightweight/full ATAM according to risk, and CBAM for cost-benefit decisions.
- **Governance:** conformance checks, frameworks, code templates, reviews, updated architecture documentation, reconciled PM/architect plans, risk tracking and the four governance responsibilities.

## **High-value concepts to revise together**

These are the connections worth remembering because they recur across multiple scenarios:

| If the question asks about…      | Recall these concepts                                    |
| -------------------------------- | -------------------------------------------------------- |
| Quality requirements             | Six-part quality attribute scenario                      |
| Fault tolerance                  | Availability: detect, recover, prevent                   |
| Security                         | Detect, resist, react, recover; CIA                      |
| Performance                      | Control demand vs manage resources                       |
| Modifiability                    | Split, encapsulate, restrict dependencies, defer binding |
| Testability                      | Control/observe state; limit complexity                  |
| Stakeholder requirements         | ASR, QAW, PALM, utility tree                             |
| Architecture evaluation          | ATAM, risk, nonrisk, sensitivity, trade-off              |
| Architecture consistency         | Conformance, drift, fitness checks                       |
| Distributed systems              | Broker, SOA, Client-Server, P2P                          |
| Data/event communication         | Shared-Data vs Publish-Subscribe                         |
| Extensible platforms             | Microkernel, Reflection                                  |
| Stream and large-data processing | Pipes and Filters vs Map-Reduce                          |
| Economic decisions               | CBAM and Value for Cost                                  |
| Cloud architecture               | NIST, SaaS/PaaS/IaaS, CAP, multi-tenancy                 |

**Exam technique:** For a scenario-based answer, use this compact sequence: **identify the problem → name the architectural concept/pattern → explain how it works → apply it to the scenario → state one limitation or trade-off.** That preserves the structure of the original model answers without requiring you to reproduce their full length.

