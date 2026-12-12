## **1. Cloud Fundamentals**

| Topic               | Remember this                                                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| NIST 3-4-5          | 3 models: IaaS/PaaS/SaaS; 4 deployments: Public/Private/Hybrid/Community; 5 characteristics: On-demand, Network access, Pooling, Elasticity, Measured service |
| IaaS                | Provider: hardware/virtualisation; Customer: OS, runtime, apps, data                                                                                          |
| PaaS                | Provider: infrastructure, OS, runtime; Customer: apps, data, configuration                                                                                    |
| SaaS                | Provider manages application; customer consumes it                                                                                                            |
| PaaS responsibility | Shared responsibility; security of cloud vs security in cloud                                                                                                 |
| Container           | Packages app + dependencies; shares host kernel                                                                                                               |
| Serverless/FaaS     | Event-triggered functions; provider manages execution infrastructure                                                                                          |
| BaaS                | Ready-made backend services through SDK/API                                                                                                                   |
| Public              | Provider-owned, public access                                                                                                                                 |
| Private             | Dedicated to one organisation                                                                                                                                 |
| Hybrid              | Private + public connected                                                                                                                                    |
| Community           | Shared by organisations with common requirements                                                                                                              |

**Deployment artifact:** VM → Container image → Application code → Function.

PDF: 18–51, 296–352

## **2. Virtualization & Compute**

| Topic                    | Remember this                                           |
| ------------------------ | ------------------------------------------------------- |
| Full virtualization (BT) | Guest OS unmodified; sensitive instructions translated  |
| Para-virtualization      | Guest OS modified; communicates using hypercalls        |
| Hardware-assisted        | CPU support (VT-x/AMD-V); hardware traps                |
| Hypervisor               | VMM; Type 1 = bare metal, Type 2 = hosted               |
| CPU overcommit           | Allocated vCPU exceeds physical CPU                     |
| Memory overcommit        | Virtual memory allocation exceeds physical RAM          |
| Storage overcommit       | Provisioned storage exceeds committed physical storage  |
| Advantages               | Consolidation, isolation, utilisation, portability      |
| Disadvantages            | Overhead, contention, host failure impact               |
| Cold migration           | VM powered off                                          |
| Live migration           | VM running; pre-copy → stop/copy → resume               |
| VM scheduling            | Placement based on capacity, SLA and cost               |
| Reservation              | Resources booked for future time                        |
| Best effort              | Allocation only when resources available                |
| Lease                    | Resources allocated for a time period                   |
| First Fit                | First host with sufficient capacity                     |
| First Fit Decreasing     | Sort largest first, then allocate                       |
| VIM                      | Manages virtual infrastructure pool; OpenNebula example |
| Capacity management      | Forecast → monitor → provision → scale                  |

**Amdahl's Law:**

$$ S=\frac{1}{(1-p)+p/s} $$

$p$ = parallel fraction; $s$ = parallel speedup.

PDF: 55–123, 353–479

## **3. IaaS & AWS**

| Topic             | Remember this                                                                  |
| ----------------- | ------------------------------------------------------------------------------ |
| IaaS architecture | Physical → Virtualisation → Management → API → Consumer                        |
| AWS Outposts      | AWS-managed infrastructure on customer premises                                |
| IAM               | Authentication = who; Authorization = what                                     |
| IAM Policy        | Effect + Action + Resource + Condition                                         |
| Least privilege   | Minimum permissions required                                                   |
| EC2               | Virtual compute instance                                                       |
| AMI               | Template to launch EC2                                                         |
| Instance types    | General, Compute, Memory, Storage, Accelerated                                 |
| EC2 tenancy       | Shared / Dedicated Instance / Dedicated Host                                   |
| Placement groups  | Cluster = performance; Spread = fault isolation; Partition = grouped isolation |
| VPC               | Isolated virtual network                                                       |
| Subnet            | IP range inside VPC                                                            |
| Route table       | Traffic routing                                                                |
| Internet Gateway  | Internet connectivity                                                          |
| NAT Gateway       | Private subnet outbound internet                                               |
| Security Group    | Stateful, instance/interface level                                             |
| NACL              | Stateless, subnet level                                                        |
| EBS               | Persistent block storage                                                       |
| S3                | Object storage                                                                 |
| EFS               | Shared file storage                                                            |
| RDS               | Managed relational database                                                    |
| IaC               | Infrastructure defined in code                                                 |
| Tags              | Ownership, environment, cost allocation                                        |
| Quotas            | Limit resource consumption                                                     |

**AWS quick differentiation:**

- EC2 = Compute
- EBS = Block
- S3 = Object
- EFS = File
- RDS = Relational DB

PDF: 120–200, 399–405

## **4. Containers & Orchestration**

| Topic         | Remember this                                   |
| ------------- | ----------------------------------------------- |
| Container     | OS-level virtualisation; shares kernel          |
| Namespace     | Isolation – PID, Network, Mount, IPC, User, UTS |
| cgroups       | Resource control – CPU, Memory, I/O             |
| LXC           | Linux container technology                      |
| Docker Client | CLI                                             |
| Docker Daemon | Manages Docker objects                          |
| REST API      | Client–daemon communication                     |
| Registry      | Stores images                                   |
| Image         | Read-only template/layers                       |
| Container     | Running image instance                          |
| Volume        | Persistent data                                 |
| Network       | Container communication                         |
| Dockerfile    | Instructions to build image                     |
| Swarm         | Docker-native orchestration                     |
| Kubernetes    | Container orchestration, scaling, self-healing  |

**Docker commands:**

| Command         | Purpose                  |
| --------------- | ------------------------ |
| `build`         | Build image              |
| `pull` / `push` | Download / upload image  |
| `run`           | Start container          |
| `ps`            | List containers          |
| `exec`          | Execute inside container |
| `logs`          | View logs                |
| `stop` / `rm`   | Stop / remove container  |

**Swarm vs Kubernetes:** Swarm = simpler Docker-native clustering; Kubernetes = richer orchestration and ecosystem.

**Kubernetes architecture:**

| Component          | Role                     |
| ------------------ | ------------------------ |
| API Server         | Entry point              |
| etcd               | Cluster state            |
| Scheduler          | Selects worker node      |
| Controller Manager | Reconciles desired state |
| Kubelet            | Manages Pods on worker   |
| Kube-proxy         | Service networking       |
| Container Runtime  | Runs containers          |

**K8s objects:**

- Pod = smallest deployable unit.
- Deployment = stateless rollout/replicas.
- ReplicaSet = maintains replica count.
- Service = stable network endpoint.
- ConfigMap = configuration.
- Secret = sensitive configuration.
- PVC = storage request.
- StatefulSet = stateful workloads.
- DaemonSet = Pod on selected nodes.

**K8s scheduling:** Pending Pod → Filter nodes → Score nodes → Bind node.

- Requests = scheduling reservation.
- Limits = resource ceiling.
- Taints/tolerations and affinity = placement constraints.

**FreshCart:** Web (React/Nginx) → API (Node/Express) → Redis + PostgreSQL. Remember Pods, Services, ConfigMaps, Secrets and persistent storage.

PDF: 201–295, 472–474

## **5. SLA, Multi-Tenancy & Cloud App Engineering**

| Topic            | Remember this                                               |
| ---------------- | ----------------------------------------------------------- |
| SLA              | Formal service commitment                                   |
| SLO              | Target within SLA                                           |
| SLI              | Actual measured indicator                                   |
| HA               | Maintain agreed availability                                |
| Reliability      | Consistent correct operation                                |
| SLA lifecycle    | Define → Negotiate → Implement → Monitor → Report → Improve |
| Availability     | Uptime / (Uptime + Downtime)                                |
| Multi-tenancy    | One application instance serves multiple tenants            |
| Multi-instance   | Separate application instance per tenant                    |
| Silo             | Dedicated stack; strongest isolation, expensive             |
| Pool             | Shared stack; cheaper, noisy-neighbour risk                 |
| Bridge           | Combination of shared and dedicated resources               |
| Shared DB tables | Tenant ID separates records                                 |
| Dedicated tables | Separate tenant tables                                      |

**12-Factor App – remember the keywords:**

1. Codebase
2. Dependencies
3. Config
4. Backing services
5. Build/Release/Run
6. Processes (stateless)
7. Port binding
8. Concurrency
9. Disposability
10. Dev/prod parity
11. Logs
12. Admin processes

**API Gateway:** Routing, authentication, rate limiting, transformation, logging.

**CI/CD:**

- CI = Continuous Integration (build/test).
- Continuous Delivery = release-ready, potentially manual approval.
- Continuous Deployment = automatic production deployment.

**Deployment strategies:**

- Rolling = gradual replacement.
- Blue-Green = switch between two environments.
- Canary = small percentage of traffic to new version.

**DORA – four metrics:**

- Deployment Frequency ↑
- Lead Time for Changes ↓
- Change Failure Rate ↓
- Time to Restore Service ↓

PDF: 480–593

## **6. Formula lookup**

| Formula                                           | Use                    |
| ------------------------------------------------- | ---------------------- |
| $S=1/((1-p)+p/s)$                                 | Amdahl's Law           |
| $Availability=Uptime/Total\ Time$                 | Availability           |
| $Downtime=(1-A)\times Period$                     | SLA downtime           |
| $PUE=Facility\ Energy/IT\ Energy$                 | Data-centre efficiency |
| $Overcommitment=Allocated/Physical\ Capacity$     | Resource allocation    |



## **7. PDF navigation – most useful bookmarks**

**Use these ranges when a question requires explanation or a diagram.**

| Question keyword           | PDF slides |
| -------------------------- | ---------- |
| Cloud basics               | 14–54      |
| Virtualization             | 55–105     |
| Hypervisor/IaaS/AWS intro  | 106–146    |
| AWS services               | 147–200    |
| Containers/Docker          | 201–251    |
| Swarm/Kubernetes           | 252–295    |
| PaaS/SaaS/BaaS/FaaS        | 296–352    |
| VM lifecycle/migration/IaC | 353–405    |
| Scheduling/VIM/capacity    | 406–479    |
| SLA                        | 480–523    |
| Multi-tenancy              | 524–561    |
| Cloud app development      | 562–593    |
| Future paradigms           | 594–623    |

