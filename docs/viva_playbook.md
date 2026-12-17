# Dakiya — CS-370 OEL Viva & Live Modification Playbook

> **Group Stamp:** `Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`  
> **Official Instance:** `de0537b9` (`33 × 33` grid, `0.277` obstacle density, `slip = 0.22`, `wind = 0.15`, `toll_budget = 8`)

---

## 1. Pre-Viva Authenticity & Baseline Verification (< 60 Seconds)

Run these commands in `.venv` before entering the viva room:

```powershell
# 1. Verify official seeded instance ID matches CMS IDs
.\.venv\Scripts\python.exe oel_instance.py 454989 467959 465115
# Expected: instance_id == de0537b9

# 2. Verify full test suite passes (0 failures, 0 skipped)
.\.venv\Scripts\python.exe -m pytest -q

# 3. Verify clean baseline reproduction (already ~4m 38s offline)
.\.venv\Scripts\python.exe -u run_all.py
```

---

## 2. The 5-Minute Live Parameter Override Drill (OEL Section 6)

When the instructor requests a live parameter change (e.g., *"Change slip probability to `0.50` and show me what breaks"*):

### Step-by-Step Execution (< 5 Minutes Total)
1. **Open `config.py`** and locate the live override block:
   ```python
   SLIP_PROBABILITY_OVERRIDE: float | None = 0.5  # temporarily changed from None
   ```
2. **Option A — Fast Interactive UI Demo (~15 seconds):**
   - Launch `streamlit run ui/app.py` (or click **Rerun** in the open browser).
   - Confirm the sidebar metric immediately shows **`Slip = 0.50`** and the group stamp **`Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`**.
   - Open **Tab 4: Metrics & Reproducibility** and click **"Run Viva Snapshot (10 Rollouts)"** to see rollout success drop sharply and replan/slip counts surge in real time.
   - Open **Tab 1** (Stochastic Rollout) or **Tab 2** (Game Replay) to visually show Dakiya slipping off planned road corridors and triggering frequent $A^*$ replans.
3. **Option B — Full End-to-End CLI Reproduction (~6 minutes at `slip=0.50` vs ~4.6 minutes baseline):**
   - Run `.\.venv\Scripts\python.exe -u run_all.py` and observe `outputs/run_all_manifest.json` (`"slip_probability": 0.5`, verified drill runtime `367.88 s`).
   - Verified `slip=0.50` drill delta: Part C Hybrid win rate collapses from **`23.3%`** to **`0.0% [0.0%, 11.4%]`**, and Part E Baseline Active Config rollout success collapses from **`60.0%`** to **`13.33% [3.7%, 37.9%]`** (`29.73` slips, `32.93` replans).
4. **Restore Clean Baseline:**
   - Set `SLIP_PROBABILITY_OVERRIDE = None` in `config.py` and re-run `python run_all.py` after the demo so the repository returns to the exact `de0537b9` baseline (`slip = 0.22`).

---

## 3. Primary Ownership Map & Cross-Part Readiness

*Per OEL Section 6: "Each member answers questions on any part, not only the part they wrote."*

| Group Member | CMS ID | Primary Owned Modules | Cross-Part Backup Focus |
| :--- | :---: | :--- | :--- |
| **Muhammad Hamza Haider** | `454989` | `world/` (Cost Map, Twists, Simulator), `ui/` (3D Mission Control), `run_all.py` | Part B Heuristics & Part D Validator |
| **Muhammad Azfar** | `467959` | `search/` (BFS, UCS, DLS, IDS, Greedy, $A^*$, `h_dakiya`), `experiments/exp_part_b.py` | Part A Twists & Part C Alpha-Beta |
| **Abdullah Saeed** | `465115` | `game/` (Reduced `11×11` Game, Minimax, Alpha-Beta, Eval Tuning), `llm_agent/` (Gemini Tools + Validator) | Part B Proofs & Part E 95% CIs |

---

## 4. Examiner Q&A Bank (Line-by-Line Defense)

### Q1 (Part B): Why is `h_dakiya` admissible and consistent? What happens if you remove the stop-entry term?
- **Answer:** `h_dakiya` (`search/heuristics.py`) computes:
  $$h_{\text{dakiya}}(s) = c_{\min} \cdot \left(\min_{u \in U(s)} d_1(p, u) + \text{MST}_{d_1}(U(s))\right) + \sum_{u \in U(s)} \max(0, \text{cost}(u) - c_{\min})$$
  where $c_{\min} = 1.0$. Every valid tour from $p$ covering $U(s)$ has at least $\min_u d_1(p, u)$ steps to reach the first stop and at least $\text{MST}_{d_1}(U(s))$ steps to connect the remaining stops, each costing $\ge c_{\min}$. Each undelivered stop $u$ must also be entered once, paying at least $\text{cost}(u) - c_{\min}$ extra terrain cost. Since all components are disjoint lower bounds, $h_{\text{dakiya}} \le h^*$.
- **Consistency & Empirical Proof:** Verified `True` across `15,000` states (`43,723` edges) on `de0537b9` and `8` random maps (`outputs/part_b/heuristic_admissibility_consistency.csv`). On `de0537b9`, `A* + h_dakiya` expands `3,631` nodes vs. `8,986` for Manhattan (`-59.6%`) and `14,804` for UCS (`-75.5%`).
- **Ablation (`outputs/part_e/part_e_ablation_summary.md`):** Over `30` seeded scenarios, full `h_dakiya` expands `3,235.7 ± 1,210.7` nodes (`-32.1%` vs. Manhattan `4,767.8`). Removing `entry(u)` (`h_dakiya_no_entry_cost`) increases expansions to `3,522.7 ± 1,182.4` (`-26.1%` vs. Manhattan).

### Q2 (Part A / C / E): What breaks if `slip_probability` becomes `0.50`?
- **Answer:**
  1. **Search vs. Execution Gap (`outputs/part_e/part_e_failure_analysis.md`):** Deterministic `A*` still finds valid plans `100.0%` of the time, but stochastic rollout completion over `15` scenarios (`max_steps = 75`) collapses from **`60.0%`** (`slip = 0.22`) to **`20.0% [7.0%, 45.2%]`**, and to **`13.33% [3.7%, 37.9%]`** under Extreme Storm (`slip = 0.50, wind = 0.30`).
  2. **Replanning & Step Explosion:** Mean slips jump from `9.80` to `26.87` per episode and online replans double from `14.40` to `30.07`, exhausting the step budget before all stops are visited.
  3. **Deterministic Game Search Assumption (`game/minimax.py`):** Minimax and Alpha-Beta assume deterministic transitions, so high slip invalidates planned evasive corridors (`76.7%–83.3%` deterministic divergence even at `slip = 0.22`).

### Q3 (Part C): Why does Alpha-Beta pruning save fewer (or more) nodes depending on your move ordering?
- **Answer:** Alpha-Beta pruning achieves its theoretical $O(b^{d/2})$ bound only when the best move for `MAX` (highest value) and `MIN` (lowest value) is explored first, immediately tightening $[\alpha, \beta]$ windows and triggering $\beta$-cutoffs / $\alpha$-cutoffs on sibling branches. Without ordering (or with poor ordering), bounds remain $[-\infty, +\infty]$ and Alpha-Beta degrades toward Minimax $O(b^d)$. With our domain-aware ordering in `game/minimax.py` (prioritizing moves that close BFS distance to unguarded stops for `MAX` and moves that close distance to Dakiya for `MIN`), Alpha-Beta saves **`30.77%`** of nodes at depth 2 (`9` vs. `13`) and **`51.16%`** at depth 3 (`21` vs. `43`) while returning exact matching scores (`11.0` and `9.5`).

### Q4 (Part D): Why did the LLM fail on Request `R14`, and how did the validation layer fix it?
- **Answer:** Request `R14` asks: *"Plan a priority route through waypoint (0, 0) and then Stop 1 strictly in order using A* with tolls enabled and toll budget 3."*
  - **Raw LLM Failure (`outputs/part_d_sra_traces.md`):** Cell `(0, 0)` on `de0537b9` is an **impassable blocked obstacle**. Without a pre-execution gate, the LLM proposes `plan_route({"stops": [[0, 0], 1], "toll_budget": 3})`, triggering an unhandled `ValueError: stop[0]=(0, 0) lies on a blocked or avoided terrain cell`. Across all `20` requests, Raw LLM suffers `5` unblocked invalid argument proposals (`R14, R16, R17, R19, R20`), `4` execution crashes, and `75.0%` compliant success.
  - **Validated LLM Fix (`llm_agent/validator.py`):** Our Pydantic + Instance Gate intercepts `plan_route` before execution, returns structured feedback (`grid_bounds: [0, 32]`, `valid_stops: [[6, 17], [17, 20], [3, 10]]`, `instance_toll_budget: 8`), prevents the crash (`4 → 0` crashes), blocks all `5/5` invalid calls, and lifts 20-request compliant success from **`75.0%` to `95.0%`**.

### Q5 (Part B): How does IDS behave under a `20.0 KB` memory limit compared with UCS and $A^*$?
- **Answer:** In `outputs/part_b/ids_vs_astar_memory.csv`, `UCS` (`20.45 KB` at `77` nodes) and `A*` (`20.23 KB` at `50` nodes) both hit `memory_limit_exceeded` because they retain `explored` and priority-queue frontier sets ($O(b^d)$ space). `IDS` (`search/uninformed.py`) uses $O(d)$ recursion stack memory plus a current-path `on_path` set (`set` of active ancestors) to prevent cycles without storing a global closed list, solving the problem at cost `32.0` using only **`15.12 KB`** peak memory (`14,445` expansions).

### Q6 (Part A / Twists): How does the 3rd twist (`jammer_zones`) work, and how are tolls guaranteed feasible?
- **Answer:** In `world/twists.py`, `jammer_zones` places seeded Signal Jammer Towers (radius `2`) and a dynamic Interference zone (radius `3`) around the Interceptor; stepping inside imposes `+2` stabilization cost and `2×` local slip probability (capped at `0.60`). For tolls, `minimum_toll_for_all_stops` runs a from-scratch multi-stop Dijkstra over `(row, col, delivered_mask)` to compute the exact minimum toll needed to reach all stops and sets the default budget (`8`) strictly above that floor.

---

## 5. Quick Verified Numbers Cheat Sheet (`run_all.py`, `de0537b9`)

- **Total `run_all.py` Runtime:** `278.42 s` (Part A `3.03 s`, Part B `24.53 s`, Part C `37.13 s`, Part D `44.23 s`, Part E `169.48 s`)
- **Part A Speedup:** `30.3×` (`30.9×` summary) on `33 × 33` (`0.01146 ms` vs. `0.34725 ms`), `105.12×` on `256 × 256`
- **Part B Optimal Cost:** `79.0` (`A* + h_dakiya`: `3,631` nodes, `544.85 ms`; `UCS`: `14,804` nodes; `Greedy`: `101.0`, `27.85%` gap; `wA*(3.0)`: `84.0`, `6.33%` gap)
- **Part C Pruning & Tournament:** Depth 3 saves `51.16%` (`21` vs. `43`); 30-game Hybrid win `23.3% [11.8%, 40.9%]` vs. Baseline $A^*$ `16.7% [7.3%, 33.6%]`
- **Part D 20-Request Eval:** Raw `75.0%` (`4` crashes) → Validated `95.0%` (`0` crashes, `5` validator blocks)
- **Part E 30-Scenario & Ablation:** `h_dakiya` reduces nodes by `32.1%` vs. Manhattan (`3,235.7` vs. `4,767.8`); `h_dakiya_no_entry_cost` reduces by `26.1%` (`3,522.7`)
