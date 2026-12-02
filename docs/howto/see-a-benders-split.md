<!--
SPDX-FileCopyrightText: mathspec contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# See what a spec splits into for Benders decomposition

This guide shows how to split the specification of an optimisation model
([a spec](../reference/glossary.md#spec)) into the master and the subproblem
of a Benders decomposition, and read both as YAML and as math before any data
is attached.

You need mathspec [installed](installation.md) and a whole spec that loads,
with no entries under
[`given:`](../reference/language/parameters-variables-constraints.md#given).

## Split the spec

Save the spec in the "Source" tab below as `source.yaml`. It chooses the
capacity `cap` of each technology once, where `cap_max` allows one, and
dispatches `gen` in every snapshot. Split it with `cap` as the first stage:

```python
import mathspec as ms

split = ms.benders('source.yaml', ['cap'])
print(split.master.to_yaml())
print(split.sub.to_yaml())
```

The "Master" and "Subproblem" tabs show what the two calls print, and the math
the typesetter prints from each:

<!-- prettier-ignore-start -->
<!-- benders:split:begin -->

=== "Source"

    === "YAML"

        ```yaml
        description: Capacity chosen once, where a technology can be built, and dispatched in every snapshot.
        dimensions:
          tech: { dtype: str }
          snapshot: { dtype: int }
          site: { dtype: str }
        parameters:
          invest_cost: { dims: [tech] }
          cost: { dims: [tech] }
          demand: { dims: [snapshot] }
          cap_max: { dims: [tech], description: the most a tech can build }
          site_area: { dims: [site] }
        conditions:
          buildable: { condition: cap_max > 0 }
        variables:
          cap: { dims: [tech], where: buildable, bounds: { lower: 0, upper: cap_max } }
          gen: { dims: [tech, snapshot], bounds: { lower: 0 } }
        expressions:
          invest: { expression: sum(invest_cost * cap) }
        constraints:
          within_cap: { dims: [tech, snapshot], expression: gen <= cap }
          balance: { dims: [snapshot], expression: "sum(gen, over=tech) == demand" }
          budget: { dims: [], expression: "sum(cap) <= 100" }
        assumptions:
          demand_positive: { holds: demand >= 0 }
          area_positive: { holds: site_area > 0 }
        objective:
          sense: minimize
          expression: invest + sum(cost * gen)
        ```

    === "Math"

        Capacity chosen once, where a technology can be built, and dispatched in every snapshot.

        _Conditions_

        **`buildable`**

        ```math
        \mathrm{buildable}_{e} \iff \mathrm{cap}^{\mathrm{max}}_{e} > 0 \qquad \forall\, e \in \mathcal{E}
        ```

        _Variable domains_

        **`cap`**

        ```math
        0 \le \mathit{cap}_{e} \le \mathrm{cap}^{\mathrm{max}}_{e} \qquad \forall\, e \in \mathcal{E} \,:\, \mathrm{buildable}_{e}
        ```

        **`gen`**

        ```math
        \mathit{gen}_{t,e} \ge 0 \qquad \forall\, t \in \mathcal{T},\ e \in \mathcal{E}
        ```

        _Definitions_

        **`invest`**

        ```math
        \mathit{invest} = \sum_{e \in \mathcal{E}} \mathrm{invest}^{\mathrm{cost}}_{e} \cdot \mathit{cap}_{e}
        ```

        _Objective_

        ```math
        \min \mathit{invest} + \sum_{t \in \mathcal{T},\ e \in \mathcal{E}} \mathrm{cost}_{e} \cdot \mathit{gen}_{t,e}
        ```

        _Subject to_

        **`balance`**

        ```math
        \sum_{e \in \mathcal{E}} \mathit{gen}_{t,e} = \mathrm{demand}_{t} \qquad \forall\, t \in \mathcal{T}
        ```

        **`budget`**

        ```math
        \sum_{e \in \mathcal{E}} \mathit{cap}_{e} \le 100
        ```

        **`within_cap`**

        ```math
        \mathit{gen}_{t,e} \le \mathit{cap}_{e} \qquad \forall\, t \in \mathcal{T},\ e \in \mathcal{E}
        ```

        _Assumptions_

        **`area_positive`**

        ```math
        \mathrm{site\_area}_{s} > 0 \qquad \forall\, s \in \mathcal{S}
        ```

        **`demand_positive`**

        ```math
        \mathrm{demand}_{t} \ge 0 \qquad \forall\, t \in \mathcal{T}
        ```

=== "Master"

    === "YAML"

        ```yaml
        version: 0
        description: Capacity chosen once, where a technology can be built, and dispatched in every snapshot.
        dimensions:
          feasibility_cut:
            dtype: int
            description: the feasibility cuts
          optimality_cut:
            dtype: int
            description: the optimality cuts
          tech: { dtype: str }
        parameters:
          cap_feasibility_slope:
            dims: [feasibility_cut, tech]
            where: buildable
            description: the slope of each feasibility cut in 'cap'
          cap_max:
            dims: [tech]
            description: the most a tech can build
          cap_optimality_slope:
            dims: [optimality_cut, tech]
            where: buildable
            description: the slope of each optimality cut in 'cap'
          feasibility_constant:
            dims: [feasibility_cut]
            description: the constant of each feasibility cut
          invest_cost: { dims: [tech] }
          optimality_constant:
            dims: [optimality_cut]
            description: the constant of each optimality cut
          recourse_lower:
            dims: []
            description: a lower bound on the objective of the subproblem
        conditions:
          buildable: cap_max > 0
        variables:
          cap:
            dims: [tech]
            where: buildable
            bounds: { lower: 0.0, upper: cap_max }
          recourse:
            dims: []
            bounds: { lower: recourse_lower }
            description: the objective of the subproblem, as the cuts bound it
        expressions:
          invest: sum(invest_cost * cap)
        objective:
          sense: minimize
          expression: invest + recourse
        constraints:
          budget:
            dims: []
            expression: sum(cap) <= 100
          feasibility_cuts:
            dims: [feasibility_cut]
            expression: sum(cap_feasibility_slope * cap, over=tech) <= feasibility_constant
          optimality_cuts:
            dims: [optimality_cut]
            expression: recourse >= optimality_constant + sum(cap_optimality_slope * cap, over=tech)
        ```

    === "Math"

        Capacity chosen once, where a technology can be built, and dispatched in every snapshot.

        _Conditions_

        **`buildable`**

        ```math
        \mathrm{buildable}_{t} \iff \mathrm{cap}^{\mathrm{max}}_{t} > 0 \qquad \forall\, t \in \mathcal{T}
        ```

        _Variable domains_

        **`cap`**

        ```math
        0 \le \mathit{cap}_{t} \le \mathrm{cap}^{\mathrm{max}}_{t} \qquad \forall\, t \in \mathcal{T} \,:\, \mathrm{buildable}_{t}
        ```

        **`recourse`**

        ```math
        \mathit{recourse} \ge \mathrm{recourse}^{\mathrm{lower}}
        ```

        _Definitions_

        **`invest`**

        ```math
        \mathit{invest} = \sum_{t \in \mathcal{T}} \mathrm{invest}^{\mathrm{cost}}_{t} \cdot \mathit{cap}_{t}
        ```

        _Objective_

        ```math
        \min \mathit{invest} + \mathit{recourse}
        ```

        _Subject to_

        **`budget`**

        ```math
        \sum_{t \in \mathcal{T}} \mathit{cap}_{t} \le 100
        ```

        **`feasibility_cuts`**

        ```math
        \sum_{t \in \mathcal{T}} \mathrm{cap}^{\mathrm{feasibility,slope}}_{f,t} \cdot \mathit{cap}_{t} \le \mathrm{feasibility\_constant}_{f} \qquad \forall\, f \in \mathcal{F}
        ```

        **`optimality_cuts`**

        ```math
        \mathit{recourse} \ge \mathrm{optimality\_constant}_{o} + \sum_{t \in \mathcal{T}} \mathrm{cap}^{\mathrm{optimality,slope}}_{o,t} \cdot \mathit{cap}_{t} \qquad \forall\, o \in \mathcal{O}
        ```

=== "Subproblem"

    === "YAML"

        ```yaml
        version: 0
        description: Capacity chosen once, where a technology can be built, and dispatched in every snapshot.
        dimensions:
          snapshot: { dtype: int }
          tech: { dtype: str }
        parameters:
          cap_fixed:
            dims: [tech]
            where: buildable
            description: the value of 'cap' that the master proposes
          cap_max:
            dims: [tech]
            description: the most a tech can build
          cost: { dims: [tech] }
          demand: { dims: [snapshot] }
        conditions:
          buildable: cap_max > 0
        variables:
          cap: { dims: [tech], where: buildable }
          gen:
            dims: [snapshot, tech]
            bounds: { lower: 0.0 }
        objective:
          sense: minimize
          expression: sum(cost * gen)
        constraints:
          balance:
            dims: [snapshot]
            expression: sum(gen, over=tech) == demand
          cap_fixing:
            dims: [tech]
            where: buildable
            expression: cap == cap_fixed
            description: holds 'cap' to the value that the master proposes
          within_cap:
            dims: [snapshot, tech]
            expression: gen <= cap
        assumptions:
          demand_positive: demand >= 0
        ```

    === "Math"

        Capacity chosen once, where a technology can be built, and dispatched in every snapshot.

        _Conditions_

        **`buildable`**

        ```math
        \mathrm{buildable}_{e} \iff \mathrm{cap}^{\mathrm{max}}_{e} > 0 \qquad \forall\, e \in \mathcal{E}
        ```

        _Variable domains_

        **`cap`**

        ```math
        \mathit{cap}_{e} \in \mathbb{R} \qquad \forall\, e \in \mathcal{E} \,:\, \mathrm{buildable}_{e}
        ```

        **`gen`**

        ```math
        \mathit{gen}_{t,e} \ge 0 \qquad \forall\, t \in \mathcal{T},\ e \in \mathcal{E}
        ```

        _Objective_

        ```math
        \min \sum_{t \in \mathcal{T},\ e \in \mathcal{E}} \mathrm{cost}_{e} \cdot \mathit{gen}_{t,e}
        ```

        _Subject to_

        **`balance`**

        ```math
        \sum_{e \in \mathcal{E}} \mathit{gen}_{t,e} = \mathrm{demand}_{t} \qquad \forall\, t \in \mathcal{T}
        ```

        **`cap_fixing`**

        ```math
        \mathit{cap}_{e} = \mathrm{cap}^{\mathrm{fixed}}_{e} \qquad \forall\, e \in \mathcal{E} \,:\, \mathrm{buildable}_{e}
        ```

        **`within_cap`**

        ```math
        \mathit{gen}_{t,e} \le \mathit{cap}_{e} \qquad \forall\, t \in \mathcal{T},\ e \in \mathcal{E}
        ```

        _Assumptions_

        **`demand_positive`**

        ```math
        \mathrm{demand}_{t} \ge 0 \qquad \forall\, t \in \mathcal{T}
        ```

<!-- benders:split:end -->
<!-- prettier-ignore-end -->

The master holds `cap` with its bounds, `budget`, which reads `cap` alone, and
`invest`, the objective term that reads `cap` alone. It adds `recourse` and the
two kinds of cut over dimensions whose members are data. The subproblem holds
`gen`, `balance` and `within_cap`, keeps `cap` free and holds it to
`cap_fixed` with `cap_fixing`. Neither spec keeps `site`, `site_area` or the
assumption about it, because no entry of either reads them, so neither asks
for that data.

## Print a split as math

Print either spec as any other:

```python
print(ms.to_markdown(split.master))
```

The output starts with the symbol tables, then the math that the "Math" tab
under "Master" contains.

## Check the split

A tool attaches data to each spec and runs the loop. Check that the split
keeps what you expect before it does:

```python
print(sorted(split.master.constraints))
print(sorted(split.sub.parameters))
```

```text
['budget', 'feasibility_cuts', 'optimality_cuts']
['cap_fixed', 'cap_max', 'cost', 'demand']
```

[Splitting a spec for Benders decomposition](../reference/decomposition.md)
lists what goes where, the names `benders` adds and every refusal.
