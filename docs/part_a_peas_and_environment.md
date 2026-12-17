# Part A — World Model, PEAS Formalisation & Environment Analysis

**Group Stamp:** `Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`  
**Official Instance ID:** `de0537b9` (`33 x 33` grid, `1,089` cells, start `(9, 4)`, stops `((6, 17), (17, 20), (3, 10))`)  
**Rival:** `interceptor` (`adversary_search_depth = 3`)  
**Assigned Twists:** `toll_gates_budget`, `wind_drift`  
**Group Custom Twist (3rd Twist):** `jammer_zones` (Signal Jammer Zones — localized interference around fixed towers `radius = 2` and the moving interceptor `radius = 3`)

---

## 1. Cost-Map Representation & Vectorized Construction

Each cell in `instance.grid` (`33 x 33` read-only `int64` NumPy array) carries an integer code:
- `0` -> `road` (`unit_cost = 1`, `324` cells / `29.75%`)
- `1` -> `grass` (`unit_cost = 3`, `239` cells / `21.95%`)
- `2` -> `mud` (`unit_cost = 4`, `166` cells / `15.24%`)
- `3` -> `ford` (`unit_cost = 5`, `74` cells / `6.80%`)
- `-1` -> `blocked` (`unit_cost = np.inf`, `286` cells / `26.26%`, obstacle density target `0.277`)

In [world/cost_map.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/world/cost_map.py), `build_cost_map_vectorized(instance)` constructs a 5-element `float64` lookup vector `[1.0, 3.0, 4.0, 5.0, np.inf]` and evaluates `lookup[instance.grid]` in a single C-backed NumPy fancy-indexing pass (`-1` maps directly to index `4 = np.inf`). This matches the pure-Python nested loop `build_cost_map_loop(instance)` bit-for-bit (`np.array_equal(...) == True`) while avoiding per-cell Python bytecode dispatch.

---

## 2. Formal PEAS Description (All Three Twists Included)

| PEAS Component | Dakiya Autonomous Delivery Agent Specification (`de0537b9`) |
| :--- | :--- |
| **Performance Measure** | **Maximize** number of stops delivered (`3 / 3`) and **win margin** over the `interceptor` rival; **minimize** cumulative terrain traversal cost (`road=1, grass=3, mud=4, ford=5`), toll fees spent within `toll_budget`, slip/wind/jammer replanning penalties, and total step count. Severe penalty for `toll_budget < 0`, capture/blockage failure, or hitting unvisited stops timeout. |
| **Environment** | A `33 x 33` grid city (`1,089` cells, `286` blocked obstacles), depot at `(9, 4)`, delivery stops at `(6, 17)`, `(17, 20)`, `(3, 10)`, dynamic `interceptor` rival (`depth = 3`), stochastic movement noise (`slip_probability = 0.22`), seeded **Toll Gates** (`toll_gates_budget`), directional **Wind Drift** (`wind_drift`), and optional **Signal Jammer Zones** (`jammer_zones`: `2x` slip risk capped at `0.60` and `+2` stabilization penalty inside tower radius `2` or interceptor radius `3`). |
| **Actuators** | 4-directional cardinal movement actions `{Up, Down, Left, Right}` attempted on the grid; parcel drop-off triggered upon entering an undelivered stop; toll payment deduction at toll-gate cells; replanning invocation after stochastic displacement (`slip`, `wind_drift`, or `jammer` perturbation). |
| **Sensors** | Current agent cell `(row, col)`, remaining undelivered-stops bitmask (`delivered_mask`), remaining `toll_budget`, observable terrain grid & traversal costs, toll-gate coordinates/fees, wind direction vector & probability, jammer zone radius/coordinates, and current `interceptor` position. *(Under Part D, natural-language dispatch requests also enter via the LLM tool-calling interface.)* |

---

## 3. Environment Classification (6 Properties Justified)

| Environment Property | Classification | Justification Tied to `de0537b9` & All 3 Twists |
| :--- | :--- | :--- |
| **Observable** | **Fully Observable** *(state variables)* / *Locally Focused* in Part C | The agent observes the complete `33x33` terrain map, `start`, `delivery_stops`, `toll_gates`, `wind_direction`, active `jammer_zones`, and `interceptor` location (`fog_partial_observability` was not assigned to `de0537b9`). In Part C, adversarial search reduces planning to an `11x11` tactical bounding window only for tractability, not sensor blindness. |
| **Deterministic vs. Stochastic** | **Stochastic** | Even though Part B single-search planners optimize over a deterministic model, real execution applies `slip_probability = 0.22` (causing unintended lateral deflection), `wind_drift` (probabilistic downwind push along `wind_direction`), and `jammer_zones` (doubling local slip probability up to `0.60`), requiring closed-loop replanning. |
| **Episodic vs. Sequential** | **Sequential** | Every movement decision changes downstream `(row, col)`, permanently updates `delivered_mask`, consumes finite `toll_budget`, and shifts relative proximity to the `interceptor` rival—early toll-heavy shortcuts can exhaust budget and render remaining stops unreachable later. |
| **Static vs. Dynamic** | **Dynamic** | While terrain tiles and fixed buildings remain static, the adversarial `interceptor` moves concurrently on its turn (`depth = 3`), and its moving `radius = 3` jammer field dynamically shifts hazard zones across the map over time. |
| **Discrete vs. Continuous** | **Discrete** | Positions lie on finite integer grid coordinates `{0..32} x {0..32}`, time progresses in discrete turns/steps, actions are finite `{N, S, E, W}`, and `delivered_mask` / `toll_budget` take finite discrete integer states. |
| **Single-Agent vs. Multi-Agent** | **Multi-Agent (Competitive / Zero-Sum in Part C)** | Beyond terrain friction, Dakiya interacts strategically with an active `interceptor` adversary attempting to cut off corridors or capture/delay Dakiya within its lookahead horizon (`depth = 3`). |

---

## 4. Agent Architecture Selection: Goal-Based & Utility-Based vs. Simple Reflex

- **Why a Simple Reflex Agent Fails:** A simple reflex agent chooses actions solely from the current percept (`if front_is_road: move_forward`) without internal state or lookahead. In `de0537b9`, a reflex policy fails immediately for four structural reasons:
  1. **Blocked-corridor traps & dead-ends:** With `26.26%` obstacles (`286` blocked cells), local greedy choices cycle or trap the courier in cul-de-sacs.
  2. **Multi-stop ordering & state memory:** Without tracking `delivered_mask`, a stateless rule cannot tell whether `(6, 17)` still needs a parcel and either loops indefinitely or skips stops.
  3. **Budget feasibility (`toll_gates_budget`):** Choosing a cheap immediate step through a toll gate without planning remaining `toll_budget` leaves the agent stranded when later corridors also require tolls.
  4. **Adversarial interception & risk tradeoff:** Avoiding `mud (4)`, `ford (5)`, `jammer_zones (+2 & 2x slip)`, and `interceptor` corridors requires weighing multi-step expected utility rather than reactive condition-action rules.

- **Why Dakiya Combines Goal-Based and Utility-Based Design:**
  - **Goal-Based Core (Part B):** Formulates a single multi-stop state `DeliveryState(row, col, delivered_mask, budget_left)` whose goal predicate `delivered_mask == ALL_STOPS` guarantees complete delivery of all `3` stops (`BFS`, `UCS`, `DLS`, `IDS`, `A*`).
  - **Utility-Based Optimization (Part B/C):** Ranks legal paths and adversarial moves by minimizing cumulative terrain, toll, and jammer costs (`UCS`/`A*`) and maximizing a multi-feature weighted utility function (`game/evaluation.py`: tour lower bound, interceptor separation, jammer/mud exposure, and toll-budget reserve) under stochastic slip (`0.22`) and `wind_drift`.
