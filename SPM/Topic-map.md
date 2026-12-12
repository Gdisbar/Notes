## **1. Product Strategy, Roadmapping & Prioritization**

| Topic               | Remember this                                                                                                                    |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Story mapping       | Horizontal = user journey; vertical = alternative tasks. Release 1 = thin but complete journey. Never slice by technical layers. |
| Backlog             | Ordered list of implementation work; continuously reprioritised.                                                                 |
| Roadmap             | Problems/outcomes to solve over time; Now–Next–Later.                                                                            |
| Requirements        | Functional = what; NFR = how well; Constraints = restrictions.                                                                   |
| User stories        | As a [user], I want [capability], so that [benefit]. INVEST = Independent, Negotiable, Valuable, Estimable, Small, Testable.     |
| Opportunity scoring | Importance + max(0, Importance − Satisfaction). Above 15 = high opportunity; 10–15 = investigate; below 10 = low.                |
| Cost of Delay       | Value lost per week of waiting.                                                                                                  |
| CD3                 | Cost of Delay per week ÷ Duration. Higher first.                                                                                 |
| WSJF                | (Value + Urgency + Risk Reduction) ÷ Job Size. Higher first.                                                                     |
| MoSCoW              | Must = essential; Should = important; Could = optional; Won't = excluded this release.                                           |
| Product Tree        | Trunk = existing capabilities; branches = recent features; leaves = future ideas; roots = support/infrastructure.                |
| Buy a Feature       | Customers get limited budgets and purchase features; reveals trade-offs and willingness to pay.                                  |

**Important distinctions:**

- Opportunity scoring = WHERE is the value?
- CD3 = WHEN should we deliver?
- MoSCoW = WHAT fits in this release?
- Story mapping = HOW do we create a usable release?

PDF pp. 4–28

## **2. Metrics, Testing & Delivery**

### **Measurements & Analytics**

| Topic               | Remember this                                                                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| Four measurements   | Quantitative/Qualitative × Attitudinal/Behavioural.                                                     |
| NPS                 | % Promoters (9–10) − % Detractors (0–6); Passives = 7–8.                                                |
| A/B testing         | A = control, B = treatment; random allocation; compare predefined metric.                               |
| Optimisation        | Retention → Conversion → Acquisition.                                                                   |
| Qualitative testing | Observe users to understand WHY; analytics shows WHERE. Five users can uncover many usability problems. |
| PM dashboard        | Acquisition, Activation, Engagement, Retention, Conversion, Satisfaction.                               |

**Four measurement types:**

|              | Attitudinal          | Behavioural               |
| ------------ | -------------------- | ------------------------- |
| Quantitative | NPS, survey scores   | Clicks, conversion, churn |
| Qualitative  | Interviews, feedback | Usability observation     |

### **Delivery & Engineering**

| Topic                 | Remember this                                                                                                         |
| --------------------- | --------------------------------------------------------------------------------------------------------------------- |
| CI                    | Frequent integration, automated build/tests, shared main branch.                                                      |
| Continuous Delivery   | Every successful build is production-ready; human approves release.                                                   |
| Continuous Deployment | Successful builds automatically reach production.                                                                     |
| Feature flags         | Deploy code without exposing functionality to all users.                                                              |
| Canary                | Release to small user group, monitor, gradually expand.                                                               |
| Test pyramid          | Many unit tests → fewer integration tests → few E2E tests.                                                            |
| DORA 5                | Deployment frequency, change lead time, change failure rate, failed deployment recovery time, deployment rework rate. |
| Definition of Done    | Merged, tests pass, production deployed, metrics instrumented, rollback available.                                    |

**CI vs CD vs Deployment:** Integration → readiness → automatic production release.

**DORA:** Throughput = frequency + lead time; stability = failure rate + recovery time + rework rate.

PDF pp. 34–60, 87–125

## **3. UX & Design**

### **Discovery & Design Thinking**

| Topic                  | Remember this                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------- |
| Continuous Discovery   | Regular customer observation, problem validation and experimentation.                 |
| Continuous Integration | Frequent code integration and automated testing. Different from discovery.            |
| Design Thinking        | Observe → Define → Ideate → Prototype → Test.                                         |
| POV                    | User + Need + Insight.                                                                |
| HMW                    | How Might We...? Converts problem into an opportunity.                                |
| Three product tests    | Desirability (want it?), Feasibility (can build?), Viability (business makes sense?). |
| Four product risks     | Value, Usability, Feasibility, Business Viability.                                    |

### **Five-Day Design Sprint**

| Day       | Activity                     |
| --------- | ---------------------------- |
| Monday    | Map problem, goal and target |
| Tuesday   | Sketch alternative solutions |
| Wednesday | Decide and storyboard        |
| Thursday  | Build prototype              |
| Friday    | Test with customers          |

**Team:** Decider, Facilitator, Designer, Engineer, Customer expert, Business expert, Troublemaker.

**Sprint economics:** Run when expected avoided loss from a wrong decision exceeds sprint cost and delay cost.

### **UX Principles**

| Principle         | Key idea                                    |
| ----------------- | ------------------------------------------- |
| Proximity         | Nearby elements are related                 |
| Similarity        | Similar appearance implies similar function |
| Common region     | Elements within boundaries belong together  |
| Continuity        | Eye follows aligned paths                   |
| Closure           | Mind completes incomplete shapes            |
| Figure-ground     | Separates foreground from background        |
| Visual hierarchy  | Important information stands out            |
| Composition       | Alignment, contrast, whitespace, balance    |
| Responsive design | Layout adapts to screen size and device     |

### **Case Studies**

- **GE MRI:** Children feared scanners → adventure-themed environment → improve experience without changing core technology.
- **MediQueue:** Validate queue-management concept using prototype/sprint before expensive development.

PDF pp. 159–183

## **4. Artificial Intelligence in Products**

### **AI Product Lifecycle**

| Stage     | AI application               |
| --------- | ---------------------------- |
| Discover  | Analyse customer feedback    |
| Define    | Draft requirements/stories   |
| Prototype | Generate prototypes          |
| Launch    | Release notes, FAQs          |
| Learn     | Analyse metrics and feedback |

### **Building AI Products**

| Topic           | Remember this                                                                         |
| --------------- | ------------------------------------------------------------------------------------- |
| 90% test        | Would the product still be useful at 90% accuracy? What happens to the remaining 10%? |
| Predictive AI   | Classification/prediction                                                             |
| Generative AI   | Generates content                                                                     |
| Agentic AI      | Plans and executes multi-step tasks                                                   |
| Autonomy        | Suggest → Review → Act & Monitor → Human Decision                                     |
| Golden dataset  | Representative inputs + expert-approved answers.                                      |
| Evals           | Offline evaluation → online testing → production monitoring.                          |
| Success metrics | Quality + user outcomes + trust + business cost.                                      |

### **Responsible AI**

| Risk                   | Mitigation                           |
| ---------------------- | ------------------------------------ |
| Accuracy/hallucination | Grounding, evaluations               |
| Bias                   | Fairness testing                     |
| Privacy                | Data minimisation, access controls   |
| Security               | Guardrails, prompt-injection testing |
| Explainability         | Traceable sources                    |
| Accountability         | Human ownership                      |

**Case studies:**

- Air Canada: Incorrect chatbot information → company accountability.
- Amazon: Biased recruitment data → discriminatory outcomes.
- Klarna: Cost-focused automation → human support needed.
- Zillow: Forecasting errors → financial losses.

**AI Feature Canvas – 8 questions:**

Problem → Why AI? → Autonomy → Data → Success metric → Top risk → Guardrail → Kill criterion.

PDF pp. 186–208

## **5. Monetization, Pricing & Financial Models**

### **Pricing**

| Topic          | Remember this                                                                           |
| -------------- | --------------------------------------------------------------------------------------- |
| Cost-plus      | Cost + margin; ignores customer value.                                                  |
| Competitive    | Match/undercut competitors; price-war risk.                                             |
| Value-based    | Price based on customer benefit.                                                        |
| Pricing metric | Per seat, per use, hybrid, per outcome.                                                 |
| Tiers          | Starter, Growth, Enterprise. Anchor = high-priced tier; Fence = meaningful differences. |
| Freemium       | Paid conversion must cover free-user costs.                                             |

**Pricing rules:**

- Cost = floor; competitor = reference; value = ceiling.
- Price increase often impacts profit more than equivalent volume increase.
- Customer should retain 3–5× what they pay.
- Free break-even conversion:

$$\frac{\text{Free user cost}}{\text{Paid price} + \text{Free user cost}}$$

**Netflix India:** Basic ₹499 → ₹199 (60% reduction); needs approximately 2.5× users to maintain revenue.

### **Revenue Models**

Subscription | Usage | Transaction fee | Freemium | Advertising | Licence + AMC | Marketplace | Outcome-based.

| Metric         | Formula                                                     |
| -------------- | ----------------------------------------------------------- |
| MRR            | Monthly recurring revenue                                   |
| ARR            | MRR × 12                                                    |
| Revenue bridge | Opening + New + Expansion − Contraction − Churn             |
| NRR            | (Opening + Expansion − Contraction − Churn) ÷ Opening × 100 |
| GRR            | (Opening − Contraction − Churn) ÷ Opening × 100             |

**Remember:**

- NRR includes expansion; GRR excludes expansion.
- New customer revenue excluded from both.
- GRR cannot exceed 100%.
- ARR excludes one-time setup/training fees.

**Cases:**

- Freshworks: Existing customer expansion contributes to growth.
- Zerodha: Free delivery brokerage + flat-fee intraday/F\&O; revenue concentration risk.

### **Financial Modelling**

| Metric              | Formula                            |
| ------------------- | ---------------------------------- |
| Gross margin        | (Revenue − COGS) ÷ Revenue         |
| CAC                 | Sales & Marketing ÷ New customers  |
| Lifetime            | 1 ÷ Monthly churn                  |
| LTV                 | ARPA × Gross margin × Lifetime     |
| LTV:CAC             | LTV ÷ CAC                          |
| CAC payback         | CAC ÷ (ARPA × Gross margin)        |
| Contribution        | Price − Variable cost              |
| Break-even quantity | Fixed costs ÷ Contribution         |
| Runway              | Available cash ÷ Monthly net burn  |
| Rule of 40          | Revenue growth % + Profit margin % |

**Benchmarks in PDF:**

- LTV:CAC ≥ 3.
- CAC payback ≤ 18 months.
- Rule of 40 ≥ 40.

**Cases:**

- Coca-Cola Freestyle: AWS Lambda/pay-per-use reduced infrastructure costs.
- Unity: Unpredictable retrospective runtime fee → customer backlash.
- Lesson: Pricing should be predictable and linked to customer value.

PDF pp. 210–237

## **Final exam navigation – most useful page references**

| Need to solve                     | Jump to |
| --------------------------------- | ------- |
| Prioritisation                    | 8–15    |
| Roadmap / requirements / MoSCoW   | 17–24   |
| CI/CD / DORA                      | 34–54   |
| Measurement / NPS / A/B           | 87–103  |
| Retention / analytics             | 119–125 |
| Design thinking / sprint          | 160–173 |
| UX principles                     | 177–183 |
| AI / governance                   | 186–207 |
| Pricing / Netflix                 | 212–218 |
| ARR / NRR / revenue models        | 219–222 |
| Unit economics / financial models | 227–233 |

