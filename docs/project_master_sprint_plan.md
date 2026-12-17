# Dakiya Control Tower — CS-370 Semester Project Master Product, Architecture & Sprint Plan

**Project:** CS-370 Artificial Intelligence — Semester Project: *Smart City Delivery Control Tower* (Extension of Dakiya OEL)  
**Group Stamp:** `Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`  
**OEL Baseline (`de0537b9`):** `33×33` Grid | Start `(9, 4)` | Stops `((6, 17), (17, 20), (3, 10))` | Rival `interceptor` (`depth=3`) | Slip `0.22` | Official Twists `toll_gates_budget`, `wind_drift` | 3rd Custom Twist `jammer_zones`  
**Project Extension (`--project de0537b9`):** Fleet `3` | Capacity `7` per slot dispatch | Capabilities `V0:[standard]`, `V1:[standard, hazmat]`, `V2:[standard, hazmat, fragile]` | Special Classes `['hazmat', 'fragile']` | Daily Parcels `35` | Stress-Test Parcels `139` | Horizon `10` slots (`width=2`) | Charging Bays `2` | BN Extra Causes `['roadworks', 'sensor_outage']` | Risk Factor $\lambda = 1.73$ | Disruptions `[(slot=4, depot_outage, 1), (slot=6, vehicle_breakdown, V1), (slot=7, rival_swarm, 3)]`  
**Companion Docs:** [cs-370-ai-semester-project-smart-city-delivery-control-tower.md](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/cs-370-ai-semester-project-smart-city-delivery-control-tower.md) | [oel_master_sprint_plan.md](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/docs/oel_master_sprint_plan.md) | [3d_ui_tech_stack_and_design.md](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/docs/3d_ui_tech_stack_and_design.md)

---

## 1. Executive Product Summary (Product Manager View)

### 1.1 Product Vision
Evolve the completed **Dakiya OEL** single-vehicle autonomous courier (`S01`–`S12`, `80/80` passing tests) into a full **Smart City Delivery Control Tower** that preserves 100% of existing OEL functionality while adding multi-vehicle **CSP Fleet Scheduling** (Task 2), a simulator-trained **Bayesian Delivery Risk Engine** (Task 3), **Risk-Aware Multi-Stop Planning**, an **Integrated Daily Simulation & Disruption Rescheduling Loop**, a **4-Tool LangChain LLM Dispatcher**, and **Multi-Vehicle 3D Mission Control** (`streamlit run ui/app.py`).

### 1.2 Locked Architectural & Product Decisions (from `/grill-me` Review)

| Decision ID | Area | Locked Decision | Rationale & Impact |
| :--- | :--- | :--- | :--- |
| **PDEC-01** | **Codebase & OEL Compatibility** | **Preserve & extend OEL in-place**; clean repository hygiene first (`S12` merged cleanly, deleted `run_all.py` restored, new `--project` `oel_instance.py` kept). | Keeps all 80 OEL tests green, preserves `docs/oel_final_report.md`, and exposes clean `search.plan(start, goals)` + `search.cost(a, b)` facades directly from OEL search/world modules. |
| **PDEC-02** | **CSP Capacity Semantics** | **Per-slot / per-trip dispatch capacity (`vehicle_capacity = 7`)** with depot charging-bay reloads between active slots (`charging_bays = 2`). | `35` daily parcels and `139` stress-test parcels exceed `3 × 7 = 21` total simultaneous capacity; per-slot dispatch waves allow realistic multi-trip daily and stress-test satisfaction. |
| **PDEC-03** | **CSP Extra Rule `(f)`** | **Official-twist `toll_gates_budget` rule:** per-vehicle daily/slot toll gate exposure capped by a deterministic vehicle toll allowance (`toll_budget` partition). | Uses our official active twist (`TOLLS_ENABLED = True` by default), exercises toll-aware `cost(a, b)` directly, and visualizes toll arches in 3D. |
| **PDEC-04** | **UI Integration (`ui/app.py`)** | **Top Mode Switcher (`OEL Mode \| Control Tower Mode`)** inside existing `ui/app.py` sharing the Three.js `r147` WebGL2 diorama. | Keeps all 4 OEL tabs untouched while adding 3-vehicle animated fleet, charging bays, special parcel markers, risk heatmap overlay, disruption alerts, and 4 Control Tower tabs. |
| **PDEC-05** | **LLM Dispatcher Tools** | **Mode-aware tool registry:** retain `inspect_tolls_and_jammers` in OEL Mode; expose the exact 4 project tools (`plan_route`, `simulate`, `reschedule`, `query_risk`) in Control Tower Mode. | Satisfies Task 4's exact 4-tool specification behind strict Pydantic + world-state validation and Gemini + offline recorded replay fallback without breaking OEL Part D tests. |
| **PDEC-06** | **Reproducibility & Docs** | Unified `python run_all.py` (with `--oel-only` and `--project-only` flags) generating stamped `outputs/project/` artifacts + dedicated `docs/project_final_report.md` and `docs/project_viva_playbook.md`. | Meets Section 6 single-command reproducibility while keeping OEL outputs and `docs/oel_final_report.md` intact. |
| **PDEC-07** | **Micro-Sprint Discipline** | **10 Vertical Micro-Sprints (`P01`–`P10`)**, `~1–2 hrs` each, strictly following `CONTRIBUTING.md` branch-per-sprint & zero-co-author commit rules. | Every sprint delivers working domain code + `pytest` gate + immediate visible UI feedback in `streamlit run ui/app.py`. |

### 1.3 Semester Project Rubric & Requirements Traceability Matrix (RTM)

| Requirement / Rubric Area | Weight | Target Modules & Artifacts | Sprint(s) | Verification Gate |
| :--- | :---: | :--- | :--- | :--- |
| **OEL Reuse & Clean Facades** (`plan(start, goals)`, `cost(a, b)`) | Gate / 30% | `world/project_instance.py`, `search/api.py`, `search/__init__.py` | `P01` | `pytest tests/test_project_instance.py` + `80` OEL tests green |
| **Task 1: Rival Agent** (adversarial lookahead, 4+ eval, 30 games, slip replan) | 20–30% | Already built in `game/` (OEL Part C); wired into daily loop in `control_tower/` | OEL + `P07` | Existing `tests/test_game_search.py` + `tests/test_tournament.py` + Task 4 interceptions |
| **Task 2: Fleet Scheduling CSP** (6 rules `a–f`, MRV+FC, Min-Conflicts, 35 & 139 parcels) | 30% Imp / 20% Mod | `scheduling/csp_model.py`, `scheduling/solvers.py`, `experiments/exp_task2_csp.py` | `P02`–`P04` | From-scratch zero-CSP-lib check, both solvers on both instances, stamped table |
| **Task 3: Delivery Risk BN** (>=6 nodes, >=2,000 sim CPTs, `pgmpy` exact + explaining away, rejection sampling `1k`/`100k`, risk routing `1 + λP(delay)`) | 20% Mod / 30% Imp | `risk/bayesian_network.py`, `risk/inference.py`, `experiments/exp_task3_risk.py` | `P05`–`P06` | Counting CPTs over `>=2,000` runs, exact vs sampling comparison, documented route change |
| **Task 4: Daily Loop, 4-Tool Dispatcher & `C0/C1/C2` 95% CIs** | 20% Mod / 15% UI | `control_tower/daily_loop.py`, `llm_agent/` (`4` tools + `project_requests.py`), `experiments/exp_task4_*.py` | `P07`–`P09` | Live 3 disruptions handled, `>=10` plain-NL requests audited, `>=10` simulated days with 95% CIs |
| **One-Command Reproducibility & Dashboard** | 15% UI | `run_all.py`, `ui/app.py`, `ui/payloads.py`, `ui/static/js/*`, `utils/stamping.py` | `P01`–`P09` | `python run_all.py` + `streamlit run ui/app.py` (`Control Tower Mode`) + Group Stamp on all outputs |
| **IEEE Report, Ethics & Viva Drills** | 20% Conc / 15% Doc | `docs/project_final_report.md`, `docs/project_viva_playbook.md`, `README.md` | `P10` | 8–10p IEEE Markdown + `>=0.5p` ethics + live parameter modification drill |

---

## 2. Business Analysis & Functional Specifications (BA View)

### 2.1 Verified Official `--project` Parameters (`de0537b9`)
Executed from `oel_instance.py::make_project_extension(["454989", "467959", "465115"])`:
- **Fleet Size:** `3` vehicles (`V0`, `V1`, `V2`).
- **Vehicle Capacity:** `7` parcels per slot dispatch wave.
- **Vehicle Capabilities:**
  - `V0`: `["standard"]`
  - `V1`: `["standard", "hazmat"]`
  - `V2`: `["standard", "hazmat", "fragile"]` *(only vehicle able to carry `fragile`)*
- **Special Parcel Classes:** `["hazmat", "fragile"]` (+ `"standard"` baseline).
- **Daily Workload vs Stress Test:** `parcels_per_day = 35`, `stress_test_parcels = 139`.
- **Time Horizon & Windows:** `horizon_slots = 10` (slots `0..9`), `time_window_width_slots = 2`.
- **Depot Infrastructure:** `charging_bays = 2` *(at most 2 of 3 vehicles can load/recharge at depot `(9, 4)` in the same slot)*.
- **Bayesian Network Causes & Risk Factor:** `bn_extra_causes = ["roadworks", "sensor_outage"]`, `risk_lambda = 1.73`.
- **Scheduled Disruption Events:**
  1. **Slot `4` — `depot_outage` (`target = 1`):** Charging bays reduced by `1` (from `2` down to `1` bay) for `target` slot, invalidating any slot-4 multi-vehicle depot schedule over capacity.
  2. **Slot `6` — `vehicle_breakdown` (`target = 1`):** Vehicle `V1` breaks down at slot `6`; its undelivered parcels (`standard` and `hazmat`) must reschedule dynamically to `V0` / `V2` across slots `6..9`.
  3. **Slot `7` — `rival_swarm` (`target = 3`):** Rival `interceptor` gains `3` burst pursuit steps at slot `7`, increasing interception risk and triggering tactical/risk-aware replanning.

### 2.2 Formal Task Specifications & Compliance Rules
1. **Task 2 — Fleet Scheduling CSP (`scheduling/`):**
   - **Variables:** Parcel assignments `X_i = (vehicle_id, slot)` for `i ∈ {0..N-1}` (`N = 35` daily, `N = 139` stress test).
   - **Constraints:**
     - **(a) Time Window:** `p.window_start <= slot <= p.window_end`.
     - **(b) Capability Compatibility:** `p.parcel_class in vehicle_capabilities[vehicle_id]`.
     - **(c) Per-Slot Capacity:** Count of parcels assigned to `(v, t)` is `<= 7`.
     - **(d) OEL Travel-Time Feasibility:** Using `search.cost(a, b)`, ordered stop-to-stop route cost for parcels assigned to `(v, t)` fits within per-slot travel budget `SLOT_COST_BUDGET`, and transitions across consecutive active slots account for depot turnaround cost.
     - **(e) Depot Charging Bay Limit:** Number of distinct vehicles reloading/dispatching at the depot in slot `t` is `<= active_charging_bays(t)` (`2` normally, `1` during slot-4 outage).
     - **(f) Twist Rule (`toll_gates_budget`):** Estimated toll-gate charges along parcels assigned to vehicle `v` stay within `v`'s allocated share of `instance.toll_budget`.
   - **Algorithms (100% from scratch — zero `python-constraint` / `OR-Tools` / `simpleai`):**
     - Backtracking with **MRV** (Minimum Remaining Values + degree tie-breaker) and **Forward Checking** on unary/capacity/bay/time/toll constraints.
     - **Min-Conflicts** local search with conflict-minimizing greedy initialization and probabilistic plateau escape.
2. **Task 3 — Delivery Risk Bayesian Network (`risk/`):**
   - **Nodes (`6` nodes):** `weather ∈ {Clear, Rain}`, `rush_hour ∈ {OffPeak, Peak}`, `roadworks ∈ {None, Active}`, `sensor_outage ∈ {Ok, Outage}`, `congestion ∈ {Low, High}`, `delay ∈ {OnTime, Delayed}`.
   - **DAG Structure:**
     - `weather -> congestion`, `rush_hour -> congestion`, `roadworks -> congestion`
     - `congestion -> delay`, `sensor_outage -> delay`, `weather -> delay`
     *(Preserves multiple explaining-away v-structures, e.g., observing `delay=Delayed` raises `P(weather=Rain)` and `P(sensor_outage=Outage)`, then observing `sensor_outage=Outage` explains away `weather=Rain` / `congestion=High`.)*
   - **CPT Estimation:** Run grounded corridor simulator **`2,500` times (`>= 2,000`)**, logging joint assignments and computing empirical frequency CPTs by counting.
   - **Inference:** Exact inference via **`pgmpy`** (`VariableElimination`) + from-scratch **`rejection_sampling`** (`1,000` vs `100,000` samples; zero `pgmpy.sampling` calls).
   - **Risk-Aware Edge Cost:** `cost_risk(u, v) = base_cost(u, v) * (1.0 + 1.73 * P(delay=Delayed | corridor_evidence(u, v)))`.
3. **Task 4 — Integrated Daily Loop & 4-Tool Dispatcher (`control_tower/`, `llm_agent/`):**
   - **Daily Loop (`10` slots):** Initialize schedule via Task 2 CSP -> compute per-vehicle/slot routes via Task 3 Risk-Aware `search.plan()` -> step vehicles under `slip_probability=0.22`, wind drift, and Task 1 `interceptor` lookahead -> whenever slots `4`, `6`, `7` disruption events fire, call `reschedule` and update active assignments cleanly.
   - **Configurations Evaluated (`>= 10` simulated days; target `15` seeded days, `95% CIs`):**
     - `C0`: OEL baseline planner only (fixed round-robin parcel allocation, base terrain costs, no CSP conflict/bay validation, no dynamic disruption reschedule).
     - `C1`: `C0 + CSP scheduling` (MRV+FC valid daily schedule + live disruption rescheduling, base costs).
     - `C2`: `C1 + Risk-aware costs` (adds `1 + lambda * P(delay)` corridor risk weighting on top of `C1`).
   - **4-Tool Dispatcher (`plan_route`, `simulate`, `reschedule`, `query_risk`):** Strictly pre-validated via Pydantic + live world/schedule/BN state checks before execution; tested on `>= 10` plain-language requests (`12` curated requests covering normal routing, simulation, risk queries, disruption rescheduling, and adversarial traps) with full failure taxonomy.

---

## 3. Solution Architecture & Module Map (Architect View)

### 3.1 Layered Architecture (Pure AI Core <-> Versioned UI Bridge)

```mermaid
flowchart TD
    OEL_INST[oel_instance.py --project + config.py] --> WORLD[world/: instance, project_instance, cost_map, twists, simulator]
    WORLD --> SEARCH[search/: problem, uninformed, informed, heuristics, api plan/cost]
    WORLD --> GAME[game/: reduced_game, adversarial, evaluation, tournament]
    SEARCH --> CSP[scheduling/: csp_model, solvers MRV+FC & Min-Conflicts]
    WORLD --> RISK[risk/: bayesian_network 2500-sim CPT, inference pgmpy & Rejection Sampling]
    RISK --> SEARCH
    CSP --> TOWER[control_tower/: daily_loop + disruptions + C0/C1/C2]
    RISK --> TOWER
    GAME --> TOWER
    SEARCH --> TOWER
    TOWER --> LLM[llm_agent/: 4 tools + validator + Gemini/Replay + 12+ requests]
    RISK --> LLM
    TOWER --> EXP[experiments/: exp_task2_csp, exp_task3_risk, exp_task4_* + run_all.py]
    EXP --> OUT[outputs/project/: stamped CSVs, MDs, PNGs]
    TOWER --> BRIDGE[ui/payloads.py -> JSON schema]
    RISK --> BRIDGE
    CSP --> BRIDGE
    BRIDGE --> UI[ui/app.py OEL Mode / Control Tower Mode + Three.js 3D Diorama]
    OUT --> REPORT[docs/project_final_report.md]
```

### 3.2 Target Directory Additions (Zero Disrupted OEL Imports)

```text
OEL/
├── world/
│   └── project_instance.py      # [P01] ProjectExtension + load_project_instance() loader
├── search/
│   └── api.py                   # [P01] Clean OEL plan(start, goals) & cost(a, b) + risk multiplier hook
├── scheduling/
│   ├── __init__.py              # [P02/P03]
│   ├── csp_model.py             # [P02] ParcelTask, FleetSchedulingProblem, 6 constraints (a-f)
│   └── solvers.py               # [P03] From-scratch Backtracking (MRV+FC) & Min-Conflicts
├── risk/
│   ├── __init__.py              # [P05/P06]
│   ├── bayesian_network.py      # [P05] 6-node DAG + >=2,000 sim runs + counting CPT estimator
│   └── inference.py             # [P06] pgmpy exact VE, from-scratch rejection sampling, risk map
├── control_tower/
│   ├── __init__.py              # [P07]
│   └── daily_loop.py            # [P07] 10-slot multi-vehicle simulation, disruptions (4,6,7), C0/C1/C2
├── llm_agent/
│   ├── tools.py                 # [P08] Extended with reschedule & query_risk for Control Tower mode
│   ├── validator.py             # [P08] Pre-execution schema + state validators for 4 project tools
│   ├── agent.py                 # [P08] Mode-aware dispatcher (OEL 3-tool vs Control Tower 4-tool)
│   └── project_requests.py      # [P08] 12+ plain-NL Control Tower requests + offline recorded traces
├── experiments/
│   ├── exp_task2_csp.py         # [P04] Daily (35) vs Stress (139) solver benchmark
│   ├── exp_task3_risk.py        # [P06] CPT export, exact vs sampling error, route-change case study
│   ├── exp_task4_dispatcher.py  # [P08] Raw vs Validated 4-tool LLM dispatcher error taxonomy
│   └── exp_task4_control_tower.py # [P09] 15-day C0 vs C1 vs C2 benchmark with 95% CIs
├── run_all.py                   # [P01/P09] Restored OEL + extended unified --project/--oel-only runner
├── ui/
│   ├── app.py                   # [P01–P09] Top Mode Switcher (OEL Mode | Control Tower Mode) + 4 new tabs
│   ├── payloads.py              # [P01–P09] Backward-compatible multi-vehicle, risk heat & disruption payload
│   └── static/js/               # [P01, P06, P07] Charging bays, 3 fleet couriers, risk heatmap, hazard icons
└── docs/
    ├── project_master_sprint_plan.md # This PM/BA/Architect Master Plan & Sprint Tracker
    ├── project_final_report.md       # [P10] 8-10p IEEE Markdown report + >=0.5p Ethics reflection
    └── project_viva_playbook.md      # [P10] 5-min viva parameter drill + member Q&A walkthrough
```

---

## 4. Live Sprint Progress Tracker (Updated After Every Sprint)

> **Instructions for Coding Agents & Group Members:**  
> Update a sprint's row from `Planned` -> `In Progress` -> `Done` **only after** both `pytest` verification and the `streamlit run ui/app.py` **Control Tower Mode** visual checkpoint pass. Follow `CONTRIBUTING.md` commit formatting (zero co-author or tool attribution lines).

| Sprint | Title | Project Task | Branch Name | Status | Automated Gate | 3D UI / User Visual Check | Commit Ref |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **P01** | Repo Hygiene, `pgmpy`, `--project` Loader, `plan`/`cost` API & UI Switcher | Setup / Core API | `proj/p01-core-facade-ui-shell` | Done | Existing 80 OEL tests + `test_project_instance.py` (`86 passed`) | Top `Control Tower Mode \| OEL Mode` switcher + 2 charging bays in 3D depot | `proj/p01-core-facade-ui-shell` |
| **P02** | Daily (`35`) & Stress (`139`) Parcel Instances & 6-Constraint CSP Model | Task 2 | `proj/p02-csp-model-constraints` | Done | `pytest tests/test_csp_model.py` (`89 passed` total) | Tab 1 parcel table, capabilities matrix & 3D fragile/hazmat markers | `proj/p02-csp-model-constraints` |
| **P03** | From-Scratch Backtracking (`MRV+FC`) & `Min-Conflicts` Solvers | Task 2 | `proj/p03-csp-solvers` | Done | `pytest tests/test_csp_solvers.py` (`92 passed` total) | Tab 1 live solver picker, slot Gantt grid & 3D multi-vehicle paths | `proj/p03-csp-solvers` |
| **P04** | Task 2 Benchmark (`35` vs `139` Table & Scalability Analysis) | Task 2 | `proj/p04-csp-benchmark` | Done | `exp_task2_csp.py` + `pytest tests/test_csp_benchmark.py` (`94 passed` total) | Tab 1 stamped assignments/runtime comparison & chart | `proj/p04-csp-benchmark` |
| **P05** | 6-Node Bayesian Network & `>=2,000`-Run Simulator CPT Counting | Task 3 | `proj/p05-bn-cpt-simulator` | Done | `pytest tests/test_bn_model.py` (`98 passed` total) | Tab 2 BN DAG visualization, all 6 CPT tables & sample telemetry | `proj/p05-bn-cpt-simulator` |
| **P06** | `pgmpy` Exact Inference, Explaining Away, Rejection Sampling & Risk `plan()` | Task 3 | `proj/p06-bn-inference-risk-routing` | Done | `exp_task3_risk.py` + `pytest tests/test_bn_inference.py` (`102 passed` total) | Tab 2 live queries, `1k`/`100k` error bars & 3D risk heatmap + detour | `proj/p06-bn-inference-risk-routing` |
| **P07** | Multi-Vehicle Daily Loop (`10` Slots) & 3-Disruption Rescheduler | Task 4 | `proj/daily-sim-disruptions` | Planned | `pytest tests/test_daily_loop.py` | 3 animated fleet vehicles in Three.js + depot outage/breakdown HUD | — |
| **P08** | 4-Tool Control Tower Dispatcher (`plan_route`, `simulate`, `reschedule`, `query_risk`) | Task 4 | `proj/dispatcher-4tools` | Planned | `exp_task4_dispatcher.py` + `pytest tests/test_dispatcher_project.py` | Tab 4 interactive 4-tool NL dispatcher, SRA trace & 3D dispatch replay | — |
| **P09** | `C0` vs `C1` vs `C2` 15-Day Benchmark (`95%` CIs) & Unified `run_all.py` | Task 4 / E2E | `proj/c0-c1-c2-run-all` | Planned | `exp_task4_control_tower.py` + `python run_all.py` | Tab 3 Day `#1..#15` 3D replay, `C0/C1/C2` CI plots & viva button | — |
| **P10** | 8–10p IEEE Project Report, Ethics Reflection & Viva Playbook | Report / Viva | `proj/ieee-report-viva` | Planned | Full `run_all.py`, full `pytest`, 5-min viva drill | Clean Control Tower end-to-end demo & verified report metrics | — |

---

## 5. Detailed Micro-Sprint Specifications (Project Manager View)

Before starting **Sprint P01**, complete **Step 0 (Git & Baseline Sync)**:
1. Commit/merge the completed Sprint 12 OEL docs (`docs/ieee-report-viva`) cleanly to `main` (preserving `oel_instance.py`, keeping `.env`/secrets untracked).
2. Restore `run_all.py` from commit `b5d0b88` so `main` is verified green (`pytest` passes all 80 OEL tests + `python run_all.py` runs cleanly).
3. Cut each sprint branch `proj/...` from the latest verified `main`.

---

### Sprint P01 — Baseline Hygiene, `pgmpy`, `--project` Loader, `plan`/`cost` API & UI Switcher
- **Branch:** `proj/core-facade-ui-shell`
- **Problem Solved:** Wires the updated `oel_instance.py --project` schema into Python dataclasses, adds `pgmpy` cleanly to `.venv`/`requirements.txt`, exposes the exact reusable `plan(start, goals)` and `cost(a, b)` facades mandated by Project Section 1, and adds the top `OEL Mode | Control Tower Mode` switcher + charging-bay visuals.
- **Files Touched:**
  - `Modify`: `requirements.txt` (add `pgmpy`), `search/__init__.py`, `ui/state.py`, `ui/payloads.py`, `ui/app.py`, `ui/static/js/city_builder.js` (render charging bay pads at depot when `project_mode` payload is active).
  - `New`: `world/project_instance.py` (`ProjectExtension` dataclass + `load_project_instance()` calling `oel_instance.make_project_extension` + deterministic support for `config.py` viva overrides on fleet/lambda/disruptions), `search/api.py` (`plan(start, goals, ...)` and `cost(a, b, ...)` wrapping `DeliverySearchProblem` & `astar`), `tests/test_project_instance.py`.
- **Done Criteria:**
  1. `pgmpy` imports cleanly inside `.venv`; all 80 existing OEL tests pass with zero regressions.
  2. `load_project_instance()` reproduces `de0537b9` extension fields (`fleet_size=3`, `vehicle_capacity=7`, `parcels_per_day=35`, `stress_test_parcels=139`, `risk_lambda=1.73`, `3` disruptions).
  3. `search.plan(start, goals)` returns a legal obstacle-free path; `search.cost(a, b)` computes exact minimum travel cost between cells `a` and `b`.
- **Visible to User (`streamlit run ui/app.py`):** Switch between `OEL Mode` (all 4 original tabs intact) and `Control Tower Mode` (displays project summary header, fleet capability badges `V0/V1/V2`, 3 disruptions banner, and 2 glowing depot charging bays at `(9, 4)` in Three.js).
- **Suggested Commit:** `[Proj core] Added project extension loader, OEL plan/cost API, pgmpy and Control Tower UI shell`

---

### Sprint P02 — Task 2 Domain Model: Daily (`35`) & Stress (`139`) Instances + 6-Constraint Matrix
- **Branch:** `proj/csp-model-constraints`
- **Problem Solved:** Formalizes Task 2's Fleet Scheduling CSP over `(vehicle, slot)` variables for both `35`-parcel daily and `139`-parcel stress-test workloads, implementing exact verification for all 6 constraints `(a)–(f)`.
- **Files Touched:**
  - `New`: `scheduling/__init__.py`, `scheduling/csp_model.py` (`ParcelTask`, `VehicleSpec`, `FleetSchedulingProblem`, deterministic `generate_daily_parcels` / `generate_stress_test_parcels` seeded via `config.seed_for("project_csp")`, explicit rule evaluators for `(a)` time window, `(b)` parcel class capability, `(c)` per-slot capacity `<= 7`, `(d)` `search.cost(a, b)` slot travel feasibility, `(e)` depot `charging_bays <= 2`, `(f)` `toll_gates_budget` per-vehicle toll allowance, and `verify_schedule()` returning structured violation breakdown), `tests/test_csp_model.py`.
  - `Modify`: `ui/payloads.py`, `ui/app.py` (add `Fleet Schedule (Task 2)` tab showing parcel queue, capability matrix, and formal `(a)–(f)` rules table), `ui/static/js/city_builder.js` / `effects.js` (render special parcel markers for `hazmat` & `fragile` drops).
- **Done Criteria:**
  1. Synthetic valid and invalid assignments trigger exact named violations for every rule `(a)` through `(f)`.
  2. Generated `35`-parcel daily and `139`-parcel stress instances have reachable stops, valid 2-slot windows, and confirmed capable vehicles (`V2` covers all `fragile`).
  3. `pytest tests/test_csp_model.py` passes.
- **Visible to User (`streamlit run ui/app.py`):** Open `Control Tower Mode -> Fleet Schedule (Task 2)` to inspect all 35 parcels, vehicle capabilities, and see colored `hazmat`/`fragile`/`standard` drop beacons pinned across the 3D city.
- **Suggested Commit:** `[Proj csp-model] Formalized daily/stress parcel CSP model and 6 scheduling rules a-f`

---

### Sprint P03 — Task 2 Solvers: From-Scratch Backtracking (`MRV+FC`) & `Min-Conflicts`
- **Branch:** `proj/csp-solvers`
- **Problem Solved:** Implements both from-scratch CSP algorithms required by Task 2 (zero CSP libraries) and renders multi-vehicle slot schedules in 3D.
- **Files Touched:**
  - `New`: `scheduling/solvers.py` (`CSPSolveResult` storing `schedule`, `solved`, `assignments_tried`, `backtracks`, `runtime_ms`, `violations`; `solve_backtracking_mrv_fc` using unary pruning, MRV + degree tie-breaking, and incremental forward checks over capacity/charging bays/toll budget/travel cost; `solve_min_conflicts` using capability-filtered warm start + conflict-minimizing hill climbing with random walk plateau escape), `tests/test_csp_solvers.py`.
  - `Modify`: `scheduling/__init__.py`, `ui/payloads.py`, `ui/app.py` (Tab 1 adds solver selector `Backtracking (MRV+FC)` vs `Min-Conflicts`, dataset selector `Daily (35)` vs `Stress (139)`, vehicle×slot Gantt matrix, and interactive slot selector sending each active vehicle's planned `search.plan()` route into the 3D diorama).
- **Done Criteria:**
  1. `solve_backtracking_mrv_fc` solves the `35`-parcel daily instance cleanly with `0` constraint violations (`verify_schedule().is_valid == True`).
  2. `solve_min_conflicts` solves the `139`-parcel stress-test instance cleanly within budget with `0` violations and substantially fewer assignments tried / faster wall time than raw backtracking on large scale.
  3. Zero imports from `python-constraint`, `ortools`, `simpleai`, or `aima`.
- **Visible to User (`streamlit run ui/app.py`):** Run either CSP solver live in Tab 1, inspect the 3×10 Vehicle–Slot schedule grid, and click any time slot (e.g. `Slot 0` or `Slot 4`) to trace all scheduled vehicles' 3D routes departing the depot!
- **Suggested Commit:** `[Proj csp-solvers] Implemented from-scratch MRV+FC backtracking and Min-Conflicts solvers`

---

### Sprint P04 — Task 2 Benchmark (`exp_task2_csp.py`) & Scalability Comparison
- **Branch:** `proj/csp-benchmark`
- **Problem Solved:** Automates Task 2's required comparative study running both `MRV+FC` and `Min-Conflicts` on both Daily (`35`) and Stress-Test (`139`) instances and exports stamped tables/charts.
- **Files Touched:**
  - `New`: `experiments/exp_task2_csp.py` (runs both solvers on both workloads with deterministic node/step budgets, logs `assignments_tried`, `runtime_ms`, `solved`, `violations`, writes stamped CSV/MD + log-scale Matplotlib plot to `outputs/project/task2/`), `tests/test_csp_benchmark.py`.
  - `Modify`: `ui/app.py` (displays stamped Task 2 benchmark table, comparison plot, and algorithmic trade-off discussion inside Tab 1).
- **Done Criteria:**
  1. `python experiments/exp_task2_csp.py` completes quickly (`< 30s`) and saves stamped `task2_csp_comparison.csv`, `.md`, and `.png`.
  2. All 4 cells (`2 solvers × 2 instances`) report exact measured metrics without mocked numbers.
  3. `pytest tests/test_csp_benchmark.py` passes.
- **Visible to User (`streamlit run ui/app.py`):** Tab 1 displays the complete stamped Daily vs Stress-Test runtime and assignments-tried comparison matrix right beside the live 3D schedule view.
- **Suggested Commit:** `[Proj csp-bench] Added Daily vs Stress-Test CSP solver benchmark and stamped artifacts`

---

### Sprint P05 — Task 3 Part 1: 6-Node Delivery Risk Bayesian Network & `>=2,000`-Sim CPT Estimator
- **Branch:** `proj/bn-cpt-simulator`
- **Problem Solved:** Constructs our 6-node Delivery Risk DAG (`weather`, `rush_hour`, `roadworks`, `sensor_outage`, `congestion`, `delay`) and estimates every CPT empirically by counting across `2,500` stochastic corridor simulation runs.
- **Files Touched:**
  - `New`: `risk/__init__.py`, `risk/bayesian_network.py` (DAG definition, `run_risk_simulator(instance, ext, num_runs=2500)` grounding corridor outcomes in real `world/simulator.py` step delays/slips/jammer/wind transitions + `weather`/`rush_hour`/`roadworks`/`sensor_outage`, empirical counting `estimate_cpts_by_counting` with Laplace/count tracking, stamped DAG figure + CPT tables exporter), `tests/test_bn_model.py`.
  - `Modify`: `ui/app.py` (adds `Risk Network (Task 3)` tab rendering the BN topology, simulation count badge `N = 2,500 runs`, and interactive CPT inspector).
- **Done Criteria:**
  1. Every CPT row sums to `1.0` (`±1e-9`), reflects `>= 2,000` simulator trials (`2,500`), and exhibits statistically higher `P(delay | congestion=High, sensor_outage=Outage)` than `P(delay | congestion=Low, sensor_outage=Ok)`.
  2. `pytest tests/test_bn_model.py` passes.
- **Visible to User (`streamlit run ui/app.py`):** Open `Control Tower Mode -> Risk Network (Task 3)` to view the 6-node Bayesian Network graph (`roadworks` & `sensor_outage` included) and inspect every simulator-counted CPT table!
- **Suggested Commit:** `[Proj bn-model] Built 6-node Delivery Risk BN and 2500-run simulator CPT estimator`

---

### Sprint P06 — Task 3 Part 2: `pgmpy` Exact Inference, Explaining Away, Rejection Sampling & Risk-Aware `plan()`
- **Branch:** `proj/bn-inference-risk-routing`
- **Problem Solved:** Delivers exact `pgmpy` inference (including explaining away), from-scratch Rejection Sampling at `1,000` vs `100,000` samples, risk-weighted road cost `c * (1 + 1.73 * P(delay))`, and a 3D route-detour case study.
- **Files Touched:**
  - `New`: `risk/inference.py` (`build_pgmpy_model`, `exact_query`, `rejection_sampling` written 100% from scratch using NumPy/Python sampling, `build_risk_multiplier_map` computing per-cell `P(delay)` context risk factors), `experiments/exp_task3_risk.py` (runs `>=3` queries including explicit explaining-away query, benchmarks `1,000` vs `100,000` rejection sampling errors vs `pgmpy` exact, extracts and verifies an instance corridor route that switches path when `risk_lambda = 1.73` is active; outputs stamped CSV/MD/PNG to `outputs/project/task3/`), `tests/test_bn_inference.py`.
  - `Modify`: `search/api.py` (accept optional `risk_map` in `plan()` and `cost()` implementing `c * (1 + lambda * P(delay))`), `ui/payloads.py`, `ui/app.py`, `ui/static/js/effects.js` (render translucent amber/red risk heatmap tiles and visually compare Baseline vs Risk-Aware detour paths in 3D!).
- **Done Criteria:**
  1. Explaining-away check confirms `P(weather=Rain | delay=Delayed, roadworks=Active) < P(weather=Rain | delay=Delayed)`.
  2. Rejection sampling error shrinks materially from `1,000` to `100,000` samples compared against `pgmpy` `VariableElimination`.
  3. At least one documented `(start, stop)` query cleanly changes path under `risk_lambda = 1.73`.
- **Visible to User (`streamlit run ui/app.py`):** In Tab 2, toggle evidence checkboxes (`weather=Rain`, `rush_hour=Peak`, `roadworks=Active`, `sensor_outage=Outage`), compare Exact `pgmpy` vs `1k`/`100k` Rejection Sampling live, and toggle **Risk-Aware Corridor Overlay** to watch the 3D city heat-map glow and see Dakiya reroute around congested/outage corridors!
- **Suggested Commit:** `[Proj bn-risk] Added pgmpy inference, explaining-away check, rejection sampling and risk-aware routing`

---

### Sprint P07 — Task 4 Part 1: Multi-Vehicle Daily Loop & 3-Disruption Rescheduler
- **Branch:** `proj/daily-sim-disruptions`
- **Problem Solved:** Connects Task 1 rival (`interceptor`), Task 2 CSP schedule, Task 3 risk-aware planner, and `world/simulator.py` into a 10-slot multi-vehicle simulation loop reacting dynamically to slots `4`, `6`, `7` disruptions.
- **Files Touched:**
  - `New`: `control_tower/__init__.py`, `control_tower/daily_loop.py` (`DailyControlTowerSimulator` executing configurations `C0`, `C1`, `C2`; processes `depot_outage` at slot `4`, `vehicle_breakdown` (`V1`) at slot `6` with dynamic CSP parcel reassignment, and `rival_swarm` (`target=3` burst moves) at slot `7`; logs `on_time_rate`, `total_cost`, `interceptions`, `reschedule_events`, and multi-vehicle 3D frames), `tests/test_daily_loop.py`.
  - `Modify`: `ui/payloads.py`, `ui/static/js/entities.js`, `ui/static/js/timeline.js`, `ui/static/js/hud.js` (render all `3` color-coded fleet vehicles simultaneously, broken-down `V1` hazard marker at slot 6, rival `interceptor` pursuit, and live slot/disruption HUD banner).
- **Done Criteria:**
  1. Vehicle `V1` halts cleanly at slot `6`, and its remaining `standard` & `hazmat` parcels transfer dynamically to `V0`/`V2` without violating capabilities or capacity (`<= 7`).
  2. Slot `4` enforces `charging_bays = 1` outage; slot `7` executes `3` rival burst steps and logs interceptions accurately.
  3. `pytest tests/test_daily_loop.py` passes.
- **Visible to User (`streamlit run ui/app.py`):** Press **Play** in Control Tower Mode and watch all 3 fleet trucks depart charging bays, `V1` freeze with an alert icon at Slot `6` while `V2` dynamically picks up reassigned `hazmat` stops, and the Crimson `Interceptor` surge at Slot `7`!
- **Suggested Commit:** `[Proj daily-loop] Built 10-slot multi-vehicle control tower loop, disruptions and 3D fleet animation`

---

### Sprint P08 — Task 4 Part 2: 4-Tool Control Tower Dispatcher (`plan_route`, `simulate`, `reschedule`, `query_risk`)
- **Branch:** `proj/dispatcher-4tools`
- **Problem Solved:** Upgrades the LangChain Gemini dispatcher in Control Tower Mode to the exact 4 required project tools with strict pre-execution validation, `>= 10` progressive NL requests, and failure analysis.
- **Files Touched:**
  - `New`: `llm_agent/project_requests.py` (12 curated plain-language requests across `plan_route`, `simulate`, `reschedule`, `query_risk`, multi-step combos, and adversarial trap inputs + recorded deterministic replay file `llm_agent/project_recorded_traces.json`), `experiments/exp_task4_dispatcher.py` (compares Raw vs Validated execution across all 12 requests, cataloging every wrong tool choice or invented/illegal argument into `outputs/project/task4/`), `tests/test_dispatcher_project.py`.
  - `Modify`: `llm_agent/validator.py`, `llm_agent/tools.py`, `llm_agent/agent.py`, `llm_agent/__init__.py` (mode-aware support keeping OEL 3-tool mode intact while registering `RescheduleArgs`, `QueryRiskArgs`, `run_reschedule`, and `run_query_risk` for Control Tower Mode), `ui/app.py` (adds `Dispatcher (Task 4)` tab with 4-tool badge indicator, interactive command input, 12-request failure table, and 3D replay trigger).
- **Done Criteria:**
  1. Validator blocks invalid BN node/state names, out-of-range disruption slots (`!= 0..9`), nonexistent vehicle IDs, broken-vehicle assignments, and blocked stop coordinates before tool execution.
  2. All `80` OEL tests + new `tests/test_dispatcher_project.py` pass both offline (replay) and online (`--live-llm` optional).
- **Visible to User (`streamlit run ui/app.py`):** Open `Control Tower Mode -> Dispatcher (Task 4)`, type *"Vehicle 1 broke down at slot 6, reschedule hazmat parcels and check east corridor risk under rain"*, inspect Validator PASSED/REJECTED logs, and watch the updated fleet plan execute in 3D!
- **Suggested Commit:** `[Proj dispatcher] Added 4-tool Control Tower LLM dispatcher, validator and 12-request failure audit`

---

### Sprint P09 — Task 4 Part 3: `C0` vs `C1` vs `C2` 15-Day Benchmark (`95%` CIs) & Unified `run_all.py`
- **Branch:** `proj/c0-c1-c2-run-all`
- **Problem Solved:** Runs Task 4's flagship multi-day statistical evaluation comparing `C0` (OEL only), `C1` (`+ CSP scheduling`), and `C2` (`+ Risk-aware costs`) across `15` simulated days (`>= 10`) with `95% CIs`, and extends `run_all.py` for one-command full project reproduction.
- **Files Touched:**
  - `New`: `experiments/exp_task4_control_tower.py` (computes mean and 95% confidence intervals for `on_time_delivery_rate`, `total_route_cost`, and `rival_interceptions` across `C0`, `C1`, `C2`, saving stamped tables and CI plots to `outputs/project/task4/`), `tests/test_project_e2e.py`.
  - `Modify`: `run_all.py` (orchestrates OEL Parts A–E + Project Tasks 2–4 cleanly with `--oel-only` and `--project-only` options, runtime summary, and manifest), `ui/app.py` (`Daily Loop & Metrics (Task 4)` tab displaying Day `#1..#15` 3D selector, disruption event telemetry, stamped `C0/C1/C2` 95% CI plots, and live Viva Parameter Snapshot check).
- **Done Criteria:**
  1. `python run_all.py --project-only` completes cleanly and stamps every `.png`, `.csv`, and `.md` under `outputs/project/`.
  2. Full `python run_all.py` (OEL + Control Tower) executes end-to-end with exit code `0`.
  3. `pytest` passes the complete suite (`OEL + Project`).
- **Visible to User (`streamlit run ui/app.py` & CLI):** Run `python run_all.py` once, then open `Control Tower Mode -> Daily Loop & Metrics` to view the `C0/C1/C2` 95% CI plots and replay any simulated day `#1..#15` directly in the 3D viewport!
- **Suggested Commit:** `[Proj eval-runall] Added 15-day C0/C1/C2 comparison with 95% CIs and unified run_all.py`

---

### Sprint P10 — IEEE Final Project Report (`8–10` Pages `.md`), Ethics Reflection & Viva Playbook
- **Branch:** `proj/ieee-report-viva`
- **Problem Solved:** Compiles submission-ready Markdown IEEE final report with grounded experimental numbers, half-page+ Ethics & Societal Safeguards reflection, and a rehearsed 5-minute viva live-modification playbook.
- **Files Touched:**
  - `New`: `docs/project_final_report.md` (8–10 page IEEE-format Markdown report: Abstract, I. Introduction & OEL Reuse (`plan`/`cost`), II. Adversarial Rival [Task 1], III. Fleet Scheduling CSP & Daily vs Stress Analysis [Task 2], IV. Bayesian Delivery Risk, Explaining Away & Risk Routing [Task 3], V. Daily Loop, 4-Tool LLM Dispatcher Failure Study & `C0/C1/C2` 95% CIs [Task 4], VI. 3D Control Tower UI & Limitations, VII. Ethics & Societal Safeguards — analyzing downstream harm to delayed neighborhoods from biased risk penalties and confident wrong LLM dispatcher decisions + human-in-the-loop/validator/fairness caps, References), `docs/project_viva_playbook.md` (5-min live parameter drill + 3–4 member line-by-line Q&A).
  - `Modify`: `README.md` (document Control Tower setup, `pgmpy` dependency, `--project` commands, and updated milestone status), `docs/project_master_sprint_plan.md` (mark `P01`–`P10` `Done`).
- **Done Criteria:**
  1. Every metric, CI, CPT entry, and figure path in `docs/project_final_report.md` matches a clean zero-edit `python run_all.py` run verbatim.
  2. Live 5-minute viva parameter drill verified (`risk_lambda` or `SLIP_PROBABILITY_OVERRIDE` modified -> rerun `< 5 min` -> restored cleanly).
  3. Full `pytest` passes (`0` failures, `0` skipped) and live `streamlit run ui/app.py` verified across both `OEL Mode` and `Control Tower Mode`.
- **Visible to User:** Complete IEEE project report (`docs/project_final_report.md`), 5-minute live viva rehearsal guide (`docs/project_viva_playbook.md`), and full working 3D Smart City Delivery Control Tower!
- **Suggested Commit:** `[Proj docs-viva] Compiled IEEE project report, ethics safeguards and viva playbook`

---

## 6. Coding-Agent Execution Protocol (How to Run Sprints `P01`–`P10`)

When asking a coding agent to execute **Sprint $P_k$**:
1. **Sync & Branch:** Check clean `main` (Step 0 completed before `P01`), then `git checkout -b <branch>` from `main`.
2. **Read Context First:** Agent reads **this sprint's card** in `docs/project_master_sprint_plan.md`, relevant companion contracts (`docs/3d_ui_tech_stack_and_design.md` for `ui/` changes), and target module interfaces before coding.
3. **Strict Academic Rules Check:** Zero imports of `networkx` path functions, `simpleai`, AIMA search/logic packages, `python-constraint`, `ortools`, or `pgmpy.sampling` (`pgmpy` is permitted strictly for BN structure + exact inference). Write `MRV+FC`, `Min-Conflicts`, and `Rejection Sampling` 100% from scratch.
4. **Decoupling & Stamping:** `scheduling/`, `risk/`, `control_tower/`, `search/`, `game/`, `world/`, and `llm_agent/` never import `streamlit` or `ui/`. Every CSV, MD, console summary, and Matplotlib figure stamps `config.STAMP`.
5. **Dual Verification Gate:**
   - Run `pytest` inside `.venv` (confirming both new sprint tests and existing OEL tests pass).
   - Launch `streamlit run ui/app.py` (check `Control Tower Mode` + `OEL Mode` + Three.js rendering + browser console zero errors).
6. **Tracker Update & Commit:** Update Section 4's Live Sprint Progress Tracker row to `Done`, run the `CONTRIBUTING.md`-formatted commit (zero co-author/tool lines), and present the **Visible to User** verification steps clearly.
