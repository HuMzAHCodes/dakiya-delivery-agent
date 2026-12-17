# Dakiya: Autonomous Delivery Agent under Uncertainty, Adversarial Interception, and Natural-Language Dispatch

**CS-370 Artificial Intelligence — Open Ended Lab (OEL) Final Technical Report (Fall 2026, NUST)**

> **Group Stamp:** `Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`  
> **Official Seeded Instance ID:** `de0537b9` (`33 × 33` grid, `0.277` obstacle density, `slip_probability = 0.22`, `wind_probability = 0.15`, `toll_budget = 8`)  
> **Reproducibility Command:** `python run_all.py` (verified full offline execution: `278.42 s`, exit `0`, `outputs/run_all_manifest.json`)

---

## Abstract

We present **Dakiya** (Urdu for *postman*), an end-to-end autonomous grid-city delivery agent operating under stochastic motion uncertainty, environmental hazards, and an adversarial Interceptor rival, coupled with a validated natural-language dispatcher and an interactive 3D Mission Control interface. All core planning and game-tree algorithms—Breadth-First Search (BFS), Uniform-Cost Search (UCS), Depth-Limited Search (DLS), Iterative Deepening Search (IDS), Greedy Best-First Search, $A^*$, Weighted $A^*$, Minimax, and Alpha-Beta pruning—are implemented strictly from scratch without external graph or search libraries on our official `33 × 33` instance (`de0537b9`).

On the single-agent planning benchmark, our admissible and consistent custom heuristic `h_dakiya` (minimum-terrain-scaled nearest-stop distance plus a Prim Minimum Spanning Tree over remaining stops and stop-entry cost adjustment) finds the optimal tour cost of `79` while expanding `3,631` nodes (`544.85 ms`) compared to `14,804` nodes for UCS (`75.5%` reduction) and `8,986` nodes for plain Manhattan $A^*$ (`59.6%` reduction). Across 30 seeded multi-stop scenarios, `h_dakiya` reduces expanded nodes by `32.1%` relative to Manhattan (`3,235.7 ± 1,210.7` vs. `4,767.8 ± 1,305.6`), while an ablation removing the stop-entry term drops the reduction to `26.1%`. In the `11 × 11` reduced adversarial game against a depth-3 Interceptor, Alpha-Beta pruning with custom move ordering saves `51.16%` of Minimax nodes at depth 3 (`21` vs. `43` nodes) while preserving exact minimax values, and a 30-game stochastic tournament yields `23.3%` `[11.8%, 40.9%]` win rate for the Hybrid Alpha-Beta policy versus `16.7%` `[7.3%, 33.6%]` for Baseline $A^*$. Finally, a Google Gemini (`gemini-3.1-flash-lite`) LLM dispatcher guarded by a Pydantic + Instance Gate pre-execution validator improves 20-request compliant success from `75.0%` (`4` crashes) to `95.0%` (`0` crashes, `5` blocked invalid proposals).

---

## I. Introduction & Problem Formalization

Autonomous urban last-mile delivery requires joint reasoning over heterogeneous terrain costs, hard resource budgets, stochastic actuation disturbances, and adversarial interference. The CS-370 Open Ended Lab (OEL) formalizes this setting via a deterministic instance generator (`oel_instance.py`) keyed by the group's CMS IDs (`454989`, `467959`, `465115`), yielding instance `de0537b9`.

### A. Official Instance Specification (`de0537b9`)
- **Grid Dimensions:** `33 × 33` (`1,089` cells total).
- **Depot Start:** `(9, 4)`.
- **Delivery Stops (3):** Stop 1 `(6, 17)`, Stop 2 `(17, 20)`, Stop 3 `(3, 10)`.
- **Rival Agent:** `interceptor` with search depth limit `3`.
- **Stochasticity:** Base move slip probability `0.22`; cardinal wind drift `(-1, 0)` with probability `0.15`.
- **Twists Active by Default:** Toll gates (`20` gates, fees `1–3`, feasible budget `8`) and wind drift; plus our third custom twist (`jammer_zones`, toggleable in `config.py`).

### B. PEAS & Task Environment Analysis

| Dimension | Specification in Dakiya (`de0537b9`) |
| :--- | :--- |
| **Performance Measure** | Deliver all required parcels (`delivered_mask == full_mask`), minimize cumulative terrain + toll + jammer stabilization cost, avoid Interceptor capture, respect toll budget (`≤ 8`), and minimize replanning overhead. |
| **Environment** | `33 × 33` discrete grid city with impassable buildings (`26.26%`), weighted terrains (`road=1`, `grass=3`, `mud=4`, `ford=5`), 20 toll gates, cardinal wind drift, optional Jammer zones, and an adversarial Interceptor. |
| **Actuators** | Four cardinal moves `N (-1,0)`, `S (1,0)`, `W (0,-1)`, `E (0,1)` (plus local `STAY` in adversarial lookahead), subject to stochastic slip and wind push. |
| **Sensors** | Exact local cell position `(r, c)`, remaining delivery mask, remaining toll budget, Interceptor coordinates, and active twist flags (exposed to the LLM via Lab-3 Sense summaries). |

**Environment Properties:**
- **Partially Observable / Uncertain Execution:** While the static map and current agent/rival coordinates are known, future outcomes are **stochastic** (`slip = 0.22`, `wind = 0.15`, doubled slip inside jammer zones).
- **Multi-Agent (Competitive):** An active `interceptor` rival pursues Dakiya using depth-3 adversarial search.
- **Sequential & Discrete:** Early toll expenditures and terrain choices constrain downstream reachability; states and actions lie on discrete grid coordinates and integer bitmasks.

---

## II. System & World Model (Part A)

### A. Vectorized Cost Map & Scaling Benchmark

To eliminate Python per-cell iteration bottlenecks during repeated heuristic evaluation and 30-scenario rollouts, `world/cost_map.py` constructs the static terrain cost matrix in NumPy via vectorized array indexing (`COST_LUT[grid]`, mapping blocked cells `-1` to `np.inf` and valid terrains to `{1, 3, 4, 5}`). Across `50` repeats per grid size (`outputs/part_a/cost_map_benchmark.md`), vectorized construction achieves exact floating-point equivalence (`identical == True`) with a pure-Python nested loop while scaling from `15.04×` speedup on `20 × 20` grids to `30.3×` (`30.9×` in the `run_all.py` summary) on the official `33 × 33` map and `105.12×` on `256 × 256` grids:

| Grid Size | Cells | Vectorized (ms) | Loop (ms) | Speedup | Identical |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `20 × 20` | 400 | `0.00869 ± 0.00023` | `0.13060 ± 0.00477` | `15.04×` | `True` |
| `33 × 33` *(de0537b9)* | 1,089 | `0.01146 ± 0.00058` | `0.34725 ± 0.03300` | `30.30×` | `True` |
| `64 × 64` | 4,096 | `0.02069 ± 0.00277` | `1.19283 ± 0.09219` | `57.64×` | `True` |
| `128 × 128` | 16,384 | `0.05489 ± 0.00776` | `5.52194 ± 2.09765` | `100.61×` | `True` |
| `256 × 256` | 65,536 | `0.20535 ± 0.04073` | `21.58636 ± 4.83209` | `105.12×` | `True` |

![Part A Vectorized Cost Map Speedup](../outputs/part_a/cost_map_speedup.png)

### B. Terrain Distribution (`de0537b9`)

From `outputs/part_a/terrain_distribution.csv`, the `1,089` cells of `de0537b9` break down as:
- `road` (code `0`, cost `1.0`): `324` cells (`29.75%`)
- `grass` (code `1`, cost `3.0`): `239` cells (`21.95%`)
- `mud` (code `2`, cost `4.0`): `166` cells (`15.24%`)
- `ford` (code `3`, cost `5.0`): `74` cells (`6.80%`)
- `blocked` (code `-1`, cost `∞`): `286` cells (`26.26%`)

### C. Deterministic Twists & Third Custom Twist (`jammer_zones`)

All twists are materialized deterministically via SHA-256 sub-seeding (`config.seed_for("twists")`) in `world/twists.py`:
1. **Toll Gates & Budget (`toll_gates_budget`):** `20` corridor-weighted toll gates with integer fees `1–3`. To guarantee solvability, `minimum_toll_for_all_stops` runs a from-scratch multi-stop Dijkstra over `(row, col, delivered_mask)` to compute the exact minimum required toll, setting the default budget (`8`) with positive feasibility slack.
2. **Wind Drift (`wind_drift`):** Cardinal wind vector `(-1, 0)` (North) with drift probability `0.15` applied after movement steps in `StochasticSimulator`.
3. **Custom Third Twist — Signal Jammer Zones (`jammer_zones`):** Fixed Signal Jammer Towers (Chebyshev/Euclidean radius `2`) plus a dynamic Interference zone (radius `3`) centered on the Interceptor. Entering a jammer zone imposes `+2` stabilization cost and doubles the local slip probability (capped at `0.60`), visualized in the 3D UI as pulsing translucent violet domes.

---

## III. Single-Search Route Planning & Admissibility Proof (Part B)

### A. Single-Search State Formulation

In `search/problem.py`, multi-stop delivery is formulated as a single graph search over tuples:
$$s = (r, c, \text{delivered\_mask}, \text{budget\_used})$$
where $(r, c) \in \{0, \dots, 32\}^2$, $\text{delivered\_mask} \in \{0, \dots, 2^k - 1\}$ tracks delivered stops via bitmask (supporting both unordered optimal tour and `strict_order`), and $\text{budget\_used} \in \{0, \dots, B\}$ enforces the toll-gate cap $B = 8$. Goal states satisfy $\text{delivered\_mask} = 2^k - 1$. Transitions to blocked cells or moves exceeding $B$ are pruned, and edge step cost equals $\text{terrain\_cost}(r', c') + \text{jammer\_shield\_cost}(r', c')$.

### B. Custom Heuristic `h_dakiya` and Proof of Admissibility & Consistency

Let $U(s)$ be the set of undelivered stops in state $s$ at position $p = (r, c)$, let $c_{\min} = \min_{v \in \text{grid}} \text{terrain\_cost}(v) = 1.0$, and let $d_1(a, b) = |r_a - r_b| + |c_a - c_b|$ be Manhattan distance. Let $\text{entry}(u) = \max(0, \text{terrain\_cost}(u) - c_{\min})$ be the extra cost above $c_{\min}$ paid upon entering stop $u \in U(s)$. Our heuristic `h_dakiya` (`search/heuristics.py`) is:
$$h_{\text{dakiya}}(s) = \begin{cases} 0 & \text{if } U(s) = \emptyset \\ c_{\min} \cdot \left(\min_{u \in U(s)} d_1(p, u) + \text{MST}_{d_1}(U(s))\right) + \sum_{u \in U(s)} \text{entry}(u) & \text{otherwise} \end{cases}$$
where $\text{MST}_{d_1}(U(s))$ is the weight of a Minimum Spanning Tree over $U(s)$ under metric $d_1$ computed via Prim's algorithm from scratch.

**Theorem 1 (Admissibility):** *For every state $s$, $h_{\text{dakiya}}(s) \le h^*(s)$, where $h^*(s)$ is the true minimum remaining cost to deliver all stops in $U(s)$.*

*Proof:* Any valid tour from $p$ visiting all stops $U(s)$ forms a connected subgraph (a Hamiltonian path) spanning $\{p\} \cup U(s)$ on the 4-connected grid. Removing the first leg from $p$ to the first visited stop $u_1 \in U(s)$ leaves a spanning tree $T$ over $U(s)$. Since every grid step between adjacent cells has Manhattan length $1$, the step count of the first leg is at least $d_1(p, u_1) \ge \min_{u \in U(s)} d_1(p, u)$, and the total step count of the remaining legs is at least $\text{MST}_{d_1}(U(s))$ (as a spanning tree's Manhattan edge sum lower-bounds any shortest-path tour over $U(s)$). Every step pays at least $c_{\min}$, and each distinct undelivered stop $u \in U(s)$ must be entered at least once from outside $u$ (because $u \notin \text{delivered}$ implies $p$ is not yet completing $u$ upon entering it for the first time after $s$), incurring at least $\text{entry}(u)$ additional terrain cost above $c_{\min}$ (toll fees and jammer costs are non-negative). Summing these disjoint lower bounds gives $h_{\text{dakiya}}(s) \le h^*(s)$. $\square$

**Empirical Admissibility & Consistency Audit:** Across `15,000` sampled states and `43,723` transitions on `de0537b9` plus `4,000` states (`~11,600` edges) on each of 8 randomized maps `rand_0`–`rand_7` (`outputs/part_b/heuristic_admissibility_consistency.csv`), `h_dakiya`, `h_farthest`, and `h_manhattan` passed `100%` of consistency checks ($h(s) \le c(s, s') + h(s')$) and matched the exact UCS optimal cost (`79` on `de0537b9`, `76–169` across `rand_0..rand_7`).

### C. Algorithm Comparison & Memory-Limited IDS (`de0537b9`)

From `outputs/part_b/part_b_search_comparison.md`:

| Planner | Heuristic | Success | Total Cost | Gap (%) | Path Len | Nodes Expanded | Runtime (ms) | Peak Mem (KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BFS** | `-` | `True` | `91.0` | `15.19%` | `38` | `14,618` | `1,142.36` | `2,131.12` |
| **UCS** | `-` | `True` | `79.0` | `0.00%` | `38` | `14,804` | `1,156.18` | `2,257.49` |
| **DLS** *(d≤25, cap=20k)* | `-` | `False` | `-` | `-` | `-` | `20,000` | `1,910.05` | `23.69` |
| **IDS** *(max=60, cap=20k)* | `-` | `False` | `-` | `-` | `-` | `20,000` | `2,301.79` | `15.55` |
| **Greedy Best-First** | `h_dakiya` | `True` | `101.0` | `27.85%` | `40` | `44` | `7.07` | `24.01` |
| **$A^*$** | `h_manhattan` | `True` | `79.0` | `0.00%` | `38` | `8,986` | `1,207.15` | `1,421.70` |
| **$A^*$** | `h_farthest` | `True` | `79.0` | `0.00%` | `40` | `6,241` | `853.17` | `1,180.30` |
| **$A^*$** | `h_dakiya` | `True` | **`79.0`** | **`0.00%`** | **`38`** | **`3,631`** | **`544.85`** | **`672.58`** |
| **Weighted $A^*$ ($w=1.25$)** | `h_dakiya` | `True` | `79.0` | `0.00%` | `38` | `2,421` | `364.61` | `596.63` |
| **Weighted $A^*$ ($w=1.5$)** | `h_dakiya` | `True` | `79.0` | `0.00%` | `38` | `1,517` | `237.11` | `336.65` |
| **Weighted $A^*$ ($w=2.0$)** | `h_dakiya` | `True` | `79.0` | `0.00%` | `38` | `430` | `66.70` | `114.51` |
| **Weighted $A^*$ ($w=3.0$)** | `h_dakiya` | `True` | `84.0` | `6.33%` | `38` | `81` | `12.89` | `28.48` |

**Suboptimal Fast Variants & Memory-Limited IDS:** Greedy Best-First expands only `44` nodes (`7.07 ms`) but incurs a **`27.85%` optimality gap** (`101.0` vs. `79.0`). Similarly, inadmissible Weighted $A^*$ at $w = 3.0$ drops expansions to `81` nodes (`12.89 ms`) at a **`6.33%` optimality gap** (`84.0` vs. `79.0`). Under a strict **`20.0 KB` memory limit** on a single-stop subproblem (`outputs/part_b/ids_vs_astar_memory.csv`), UCS (`20.45 KB` at `77` nodes) and $A^*$ (`20.23 KB` at `50` nodes) both terminate with `memory_limit_exceeded`, whereas **IDS** (using a current-path `on_path` cycle-prevention set and $O(d)$ recursion stack) succeeds at cost `32.0` within **`15.12 KB`** peak memory (`14,445` expansions).

![Part B Search Comparison](../outputs/part_b/part_b_search_comparison.png)

---

## IV. Adversarial Reduced Game & Tournament (Part C)

### A. Reduced `11 × 11` Local Game & Alpha-Beta Pruning

Full-grid two-player search over `33 × 33` with multi-stop bitmasks is intractable at depth 3. In `game/reduced_game.py`, we extract an `11 × 11` local window centered around Dakiya and the Interceptor, preserving local terrain, obstacles, toll gates, and remaining stops. Both **Minimax** and **Alpha-Beta** (`game/minimax.py`) are implemented from scratch with custom move ordering (for `MAX`, moves decreasing BFS distance to remaining stops and increasing Interceptor distance first; for `MIN`, moves closing Manhattan/BFS distance to Dakiya first).

From `outputs/part_c/pruning_depth_comparison.md`:

| Depth | Minimax Score | Alpha-Beta Score | Match | Minimax Nodes | Alpha-Beta Nodes | Nodes Saved | Pruning % | Cutoffs | Minimax (ms) | Alpha-Beta (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `11.0` | `11.0` | `True` | `13` | `9` | `4` | `30.77%` | `4` | `0.261` | `0.161` |
| `3` | `9.5` | `9.5` | `True` | `43` | `21` | `22` | **`51.16%`** | `10` | `0.566` | `0.336` |

![Part C Pruning Nodes by Depth](../outputs/part_c/pruning_nodes_by_depth.png)

### B. 4-Feature Evaluation Function & Disjoint Grid-Search Tuning

Our leaf evaluator (`game/evaluation.py`) combines four domain-grounded features:
1. **`f_tour` (Threat-Discounted Remaining Tour Progress):** `30 * delivered_count - d_target_stop` selecting the target via $\min(d - 0.4 \cdot d_{\text{rival\_manhattan}})$ so Dakiya prefers unguarded stops over stops screened by the Interceptor.
2. **`f_threat` (Interceptor Acute Capture & Corridor Margin):** $\min(d_{\text{rival}}, 4) - 2.0 \cdot \max(0, 4 - d_{\text{rival}})^2 + 0.25 \cdot \text{clamp}(d_{\text{rival\_to\_stop}} - d_{\text{agent\_to\_stop}}, -4, 4)$, isolating sharp evasion to $\le 4$ cells while sprinting cleanly when clear.
3. **`f_hazard` (Active Jammer & Terrain Exposure):** $-((c_{\text{terrain}} - 1) + 1.5 \cdot c_{\text{jammer}})$, penalizing slick mud/ford tiles and $2\times$-slip jammer zones.
4. **`f_budget` (Toll-Budget Efficiency Reserve):** $2.0 \cdot (b_{\text{left}} / \max(1, B)) - 2.5 \cdot \mathbb{I}[b_{\text{left}} = 0 \land |U| > 0]$, preserving toll margin for late-game escapes.

Disjoint 15-game grid-search tuning (`outputs/part_c/eval_weight_tuning.md`) selected candidate `#5` `(w_tour=10.0, w_threat=6.0, w_hazard=2.0, w_budget=2.0)` (`26.67%` tuning win rate vs. `20.0%` baseline `(8.0, 6.5, 1.0, 1.0)`).

### C. 30-Game Rival Tournament & Deterministic Divergence (`95%` CIs)

Across `30` seeded tournament games (`outputs/part_c/tournament_summary.md`) with Wilson score intervals for proportions and Student-$t$ CIs for means:

| Strategy | Win Rate [95% CI] | Draw Rate [95% CI] | Loss Rate [95% CI] | Det. Divergence [95% CI] | Mean Win Cost [95% CI] | Mean Extra Slip Cost (Wins) | Mean Replans |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline $A^*$** | `16.7% [7.3%, 33.6%]` | `0.0% [0.0%, 11.4%]` | `83.3% [66.4%, 92.7%]` | `83.3% [66.4%, 92.7%]` | `116.80 [95.38, 138.22]` | `37.80 [16.38, 59.22]` | `10.67` |
| **Untuned Hybrid** | **`23.3% [11.8%, 40.9%]`** | `10.0% [3.5%, 25.6%]` | `66.7% [48.8%, 80.8%]` | `76.7% [59.1%, 88.2%]` | `178.29 [84.81, 271.76]` | `99.29 [5.81, 192.76]` | `22.80` |
| **Tuned Hybrid** | `20.0% [9.5%, 37.3%]` | `13.3% [5.3%, 29.7%]` | `66.7% [48.8%, 80.8%]` | `80.0% [62.7%, 90.5%]` | `136.67 [95.19, 178.15]` | `57.67 [16.19, 99.15]` | `21.17` |

**What the Deterministic Assumption Gets Wrong:** Minimax and Alpha-Beta assume deterministic transitions, whereas `StochasticSimulator` injects `slip = 0.22` and `wind = 0.15`. Consequently, `76.7%–83.3%` of games diverge from the deterministic baseline (`det_divergence_rate`), triggering `10.67–22.80` online replans and adding `+37.80` to `+99.29` extra execution cost on winning trajectories. Notice also that `Tuned Hybrid` reduces winning cost from `178.29` to `136.67` and cuts extra slip cost by `41.9%` (`57.67` vs. `99.29`) relative to `Untuned Hybrid`, while lifting combined non-loss rate (Win + Draw) to `33.3%` (`10/30` vs. `5/30` for Baseline $A^*$).

![Part C Tournament Outcomes with 95% CIs](../outputs/part_c/tournament_outcomes_ci.png)

---

## V. LLM Dispatcher & Validation Study (Part D)

### A. Toolset & Pre-Execution Validation Architecture

`llm_agent/dispatcher.py` and `llm_agent/tools.py` expose three domain tools to Google Gemini (`gemini-3.1-flash-lite` via LangChain):
1. `plan_route` — invokes Part B planners (`BFS`, `UCS`, `DLS`, `IDS`, `Greedy`, `A*`, `Weighted A*`) with stop sequences, terrain exclusions, and toll budgets.
2. `simulate` — runs `StochasticSimulator` with slip, wind, jammer, and optional rival settings.
3. `inspect_tolls_and_jammers` — custom twist-inspection tool reporting exact toll gate locations/fees, minimum required tour toll, and jammer zone counts.

Our pre-execution validator (`llm_agent/validator.py`) combines Pydantic schema checks with an **Instance Gate** verifying grid bounds (`0..32`), obstacle/blocked cells, valid terrain names, stop indices (`1..3`), and toll-budget feasibility before dispatching to any solver.

### B. 20-Request Progressive Evaluation & Error Taxonomy

Evaluated across 20 progressive natural-language requests (`R01`–`R20`, Tiers 1–4, `outputs/part_d_comparison.csv` & `outputs/part_d_error_taxonomy.csv`):

| Mode | Requests | Compliant Success | Feasible Success | Mean Cost | Mean Tool Calls | Invented/Invalid Args (Unblocked) | Ignored Constraints | Execution Crashes | Validator Blocks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct Planner** | 20 | `100.0%` (`20/20`) | `100.0%` | `89.93` | `0.75` | `0` | `0` | `0` | `0` |
| **Raw LLM (No Validator)** | 20 | `75.0%` (`15/20`) | `100.0%` | `95.14` | `1.40` | `5` *(R14,R16,R17,R19,R20)* | `0` | `4` *(R14,R17,R19,R20)* | `0` |
| **Validated LLM (Pydantic + Gate)** | 20 | **`95.0%`** (`19/20`) | `100.0%` | `93.00` | `1.40` | **`0`** | `1` | **`0`** | `5` |

![Part D LLM Dispatcher Comparison](../outputs/part_d_comparison.png)

### C. Lab-3 Sense–Reason–Act (SRA) Trace Walkthroughs (`R03` & `R14`)

From `outputs/part_d_sra_traces.md`, each step maps directly to the Lab-3 SRA cycle (`_build_sense_summary` → Gemini `AIMessage` reasoning → `validate_tool_call` → `ToolMessage` observation):
1. **Request `R03` (Tier 1 — Ordered Multi-Stop Routing & Simulation):**
   - *Sense:* `Grid=33x33, Depot=(9, 4), Stops=3, TollBudget=8, Slip=0.22, WindP=0.15`.
   - *Reason:* Translates `"Deliver Stop 2 first, then Stop 1, then Stop 3 strictly in that order using A*"` into `strict_order=True, stops=[2, 1, 3]`.
   - *Act (`Step 1` & `Step 2`, Validator `PASSED`):* `plan_route` returns cost `108` (`50` steps, `2` tolls); `simulate` completes `delivered_safely` in `62` steps (`total_cost=147.0`, `10` slips, `11` wind pushes, `17` replans, `3` tolls paid).
2. **Request `R14` (Tier 3 — Blocked Waypoint & Insufficient Toll Budget):**
   - *Prompt:* `"Plan a priority route through waypoint (0, 0) and then Stop 1 strictly in order using A* with tolls enabled and toll budget 3."`
   - *Raw LLM Failure:* Without the validator, the LLM proposes `plan_route({"stops": [[0, 0], 1], "toll_budget": 3})`, causing an **unhandled `ValueError` execution crash** (`stop[0]=(0, 0) lies on a blocked or avoided terrain cell`).
   - *Validated LLM Recovery:* The Instance Gate intercepts `plan_route` pre-execution (`Validator: FAILED`), returning structured diagnostics (`valid_stops: [[6, 17], [17, 20], [3, 10]], grid_bounds: [0, 32], instance_toll_budget: 8`), enabling the LLM to safely report the blocked cell and ask the dispatcher for valid stop confirmation with **zero crashes**.

---

## VI. System Integration, 3D UI, 30-Scenario Evaluation, Ablation & Failure Analysis (Part E)

### A. Decoupled Architecture, 3D Mission Control UI & `run_all.py`

All core engines (`world/`, `search/`, `game/`, `llm_agent/`) remain strictly decoupled from Streamlit (`ui/app.py`) and Three.js (`ui/static/js/`). Every figure, CSV, Markdown table, and UI header renders the verified group stamp. Running `python run_all.py` reproduces Parts A–E sequentially in **`278.42 s`** (`< 5 min`, `outputs/run_all_manifest.json`):
- Part A (`3.03 s`), Part B (`24.53 s`), Part C (`37.13 s`), Part D (`44.23 s`), Part E (`169.48 s`).

### B. 30-Scenario Benchmark (`95%` Confidence Intervals)

Using `config.seed_for("experiments")` to generate `30` solvable `(start, 2-stop)` scenarios on `de0537b9` (`max_expansions = 10,000`, `outputs/part_e/part_e_30_scenarios_summary.md`):

| Planner | Success Rate [95% CI] | Mean Cost ± 95% CI | Opt. Gap ± 95% CI | Mean Nodes ± 95% CI | Runtime (ms) ± 95% CI | Peak Mem (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$A^*$ (`h_dakiya`)** | `100.0% [88.7%, 100.0%]` | `87.43 ± 11.59` | `0.00% ± 0.00%` | `3,235.7 ± 1,210.7` | `384.08 ± 143.35` | `633.9` |
| **UCS** | `60.0% [42.3%, 75.4%]` | `69.78 ± 10.31` | `0.00% ± 0.00%` | `6,775.4 ± 1,231.5` | `540.87 ± 100.10` | `966.5` |
| **Greedy Best-First** | `100.0% [88.7%, 100.0%]` | `111.53 ± 15.90` | `26.91% ± 5.71%` | `58.0 ± 9.7` | `6.62 ± 1.00` | `23.5` |
| **Weighted $A^*$ ($w=1.5$)** | `100.0% [88.7%, 100.0%]` | `87.43 ± 11.59` | `0.00% ± 0.00%` | `1,554.1 ± 675.3` | `185.21 ± 78.60` | `314.9` |

*(Note: UCS hits the `10,000`-node cap on harder `40%` scenarios, whereas $A^*$ and $wA^*(1.5)$ achieve `100%` solve rate and `0.00%` optimality gap with `2.08×` faster expansion for $wA^*(1.5)$.)*

![Part E 30-Scenario Benchmark with 95% CIs](../outputs/part_e/part_e_30_scenario_ci.png)

### C. Heuristic Ablation Study (`30` Scenarios)

Comparing full `h_dakiya` against `h_dakiya_no_entry_cost` (MST only, omitting `entry(u)`) and `h_manhattan` (`outputs/part_e/part_e_ablation_summary.md`):

| Ablation Variant | Nodes Expanded ± 95% CI | Nodes Generated | Runtime (ms) ± 95% CI | Node Reduction vs. Manhattan |
| :--- | :---: | :---: | :---: | :---: |
| **$A^*$ + `h_dakiya` (Full: MST + Stop Entry)** | **`3,235.7 ± 1,210.7`** | `3,913.2` | `384.08 ± 143.35` | **`32.1%`** |
| **$A^*$ + `h_dakiya_no_entry_cost` (MST Only)** | `3,522.7 ± 1,182.4` | `4,235.4` | `383.81 ± 129.70` | `26.1%` |
| **$A^*$ + `h_manhattan` (Baseline: Nearest Stop)** | `4,767.8 ± 1,305.6` | `5,555.7` | `533.04 ± 149.15` | `0.0%` |

Removing the stop-entry term increases node expansions by `+287.0` nodes (`+8.9%`), demonstrating that both the MST lower bound (`-26.1%`) and terrain-entry awareness (`-6.0%` additional savings) contribute measurably to search pruning.

### D. Failure & Stress-Regime Analysis (`15` Seeded Scenarios × `4` Regimes)

Evaluating bounded stochastic rollouts (`max_steps = 75`, `max_expansions = 3,500`, `outputs/part_e/part_e_failure_analysis.md`):

| Stress Regime | Slip Prob | Wind Prob | Toll Budget | Search Solvable | Rollout Success [95% CI] | Mean Slips | Mean Wind Pushes | Mean Replans |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Active Config** | `0.22` | `0.15` | `8` | `100.0%` | `60.0% [35.8%, 80.2%]` | `9.80` | `5.73` | `14.40` |
| **High Slip (`slip=0.50`)** | `0.50` | `0.15` | `8` | `100.0%` | **`20.0% [7.0%, 45.2%]`** | `26.87` | `5.47` | `30.07` |
| **Zero Toll Budget (`budget=0`)** | `0.22` | `0.15` | `0` | `100.0%` | `86.67% [62.1%, 96.3%]` | `12.07` | `6.73` | `17.33` |
| **Extreme Storm (`0.50 / 0.30`)** | `0.50` | `0.30` | `8` | `100.0%` | **`13.33% [3.7%, 37.9%]`** | `26.07` | `11.40` | `32.73` |

Under `slip = 0.50` and `Extreme Storm`, deterministic planning still finds valid paths `100%` of the time, yet rollout completion collapses to `20.0%` and `13.33%` because repeated slips (`26.07–26.87` per episode) exhaust the `75`-step horizon via `30.07–32.73` replans. Interestingly, `Zero Toll Budget` achieves `86.67%` rollout success because toll-free detours avoid dense central toll corridors and happen to route along wider perimeter roads with fewer dead-end slip traps.

![Part E Ablation and Failure Analysis](../outputs/part_e/part_e_ablation_and_failures.png)

---

## VII. Ethics & Societal Reflection

Deploying autonomous routing agents alongside adversarial actors and natural-language LLM dispatchers carries tangible real-world consequences when either subsystem fails. **Who is affected by wrong decisions?** First, **end recipients** relying on time-critical deliveries (such as emergency medical supplies, cold-chain pharmaceuticals, or legal notices) suffer direct harm when an Interceptor traps the courier or when an LLM silently drops a priority stop or misallocates toll budgets. Second, **human couriers, pedestrians, and local road users** face physical safety risks if a greedy or miscalibrated planner prioritizes minimal nominal path cost over high-slip terrain (`mud`, `ford`) or storm-exposed corridors (`Extreme Storm` drops success to `13.33%`), or if an unvalidated LLM halluces coordinates inside restricted/blocked zones (`R14`, `R16`, `R17`, `R19`, `R20`). Third, **municipal infrastructure and taxpayers** bear congestion and compliance costs when agents violate toll-budget constraints or repeatedly oscillate in jammer/high-slip bottlenecks (`30+` replans per episode).

To mitigate these harms, Dakiya embeds four concrete **technical and operational safeguards**:
1. **Deterministic Pre-Execution Validation (`llm_agent/validator.py`):** Every LLM tool proposal passes through strict Pydantic type enforcement and an Instance Gate before touching the planner or simulator, eliminating `100%` of execution crashes (`4 → 0`) and blocking hallucinated coordinates (`5/5` intercepted).
2. **Hard Constraint & Feasibility Guarantees:** Toll-gate fees are verified via exact multi-stop Dijkstra (`minimum_toll_for_all_stops`) and enforced inside the search state tuple `(r, c, mask, budget_used)`, preventing unauthorized spending or silent constraint relaxation.
3. **Human-in-the-Loop Escalation:** When a user request specifies an impossible constraint (such as blocked waypoint `(0, 0)` in `R14`), the validated dispatcher halts execution, surfaces valid delivery stops and grid bounds, and requests explicit human confirmation rather than silently substituting an unapproved target.
4. **Full Auditability & Reproducibility:** Every decision trace (`outputs/part_d_sra_traces.md`), stochastic seed (`config.seed_for`), and output table/figure carries the group stamp and reproduces identically via `python run_all.py`, ensuring post-incident accountability.

---

## References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2020.
2. P. E. Hart, N. J. Nilsson, and B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," *IEEE Trans. Syst. Sci. Cybern.*, vol. 4, no. 2, pp. 100–107, 1968.
3. D. E. Knuth and R. W. Moore, "An Analysis of Alpha-Beta Pruning," *Artificial Intelligence*, vol. 6, no. 4, pp. 293–326, 1975.
4. E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference," *J. Amer. Statist. Assoc.*, vol. 22, no. 158, pp. 209–212, 1927.
5. S. Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," *ICLR*, 2023.
6. CS-370 Artificial Intelligence Open Ended Lab Specification (`cs_370_ai_open_ended_lab_oel_autonomous_delivery_agent.md`), NUST SEECS, Fall 2026.
