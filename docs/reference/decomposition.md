<!--
SPDX-FileCopyrightText: mathspec contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# Splitting a spec for Benders decomposition

[`benders`](api.md#mathspec.benders) splits one specification of an
optimisation model ([a spec](glossary.md#spec)) into the two specs of a Benders
decomposition: the master, which decides the first-stage variables, and the
subproblem, which decides the rest once those are fixed. mathspec splits the
spec before any data is attached, and runs no solver. A tool that runs the
decomposition attaches data to both specs and adds cuts to the master as data.
This page describes what goes into each spec, the names `benders` adds, and
every refusal.

```python
import mathspec as ms

split = ms.benders('expansion.yaml', ['cap'])
```

`split.master` and `split.sub` are ordinary specs, so `to_yaml`, the
[typesetting functions](typeset.md) and an engine take them as they take any
other spec.

## What goes where

`benders` sorts each entry by the variables it reads, after following named
expressions and macros to the variables in them. A first-stage variable is one
that `first_stage` names.

| The source spec has                                                           | The master has                                        | The subproblem has                                                               |
| ----------------------------------------------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------- |
| a first-stage variable                                                        | the variable as written                               | the variable with no bounds and the domain `continuous`, and a fixing constraint |
| any other variable                                                            | nothing                                               | the variable as written                                                          |
| a constraint that reads first-stage variables only                            | the constraint                                        | nothing                                                                          |
| any other constraint                                                          | nothing                                               | the constraint                                                                   |
| a term of the objective that reads first-stage variables only, or no variable | the term                                              | nothing                                                                          |
| a term of the objective that reads variables, none of them first-stage        | nothing                                               | the term                                                                         |
| a `piecewise:` or `sos:` entry over first-stage variables                     | the entry                                             | nothing                                                                          |
| a dimension, relation, parameter, condition, named expression or macro        | the entry, where the master uses it                   | the entry, where the subproblem uses it                                          |
| an assumption                                                                 | the assumption, where the master has every name in it | the assumption, where the subproblem has every name in it                        |

A term of the objective is one operand of a `+` or `-` at the top level of
`objective.expression`. In `sum(invest_cost * cap) + sum(cost * gen)` the
terms are `sum(invest_cost * cap)` and `sum(cost * gen)`. Both specs minimise.
Where every term of the objective goes to the master, the objective of the
subproblem is `0`. Where the source spec has no objective, the subproblem has
none, and the master minimises `recourse` alone.

A spec keeps a dimension, relation, parameter, condition, named expression or
macro where one of its entries spells the name in an expression, `dims:`,
`where:`, bound or relation side. A description, an argument of a macro
template and the keyword of a call, such as `over=` or a macro's `cost=`, are
not read, so a name in one of them keeps nothing.

An assumption that names entries of both stages, such as `invest_cost > cost`
where only the master reads `invest_cost` and only the subproblem reads `cost`,
is in neither spec, so no engine checks it on either. A tool that runs the
decomposition checks it on the source spec's data.

## An example

The source spec decides the capacity `cap` of each technology once, and the
dispatch `gen` in each snapshot:

```yaml title="expansion.yaml"
dimensions:
  tech: { dtype: str }
  snapshot: { dtype: int }
parameters:
  invest_cost: { dims: [tech] }
  cost: { dims: [tech] }
  demand: { dims: [snapshot] }
variables:
  cap: { dims: [tech], bounds: { lower: 0 } }
  gen: { dims: [tech, snapshot], bounds: { lower: 0 } }
constraints:
  within_cap: { dims: [tech, snapshot], expression: gen <= cap }
  balance: { dims: [snapshot], expression: "sum(gen, over=tech) == demand" }
objective:
  sense: minimize
  expression: sum(invest_cost * cap) + sum(cost * gen)
```

```python
print(split.sub.to_yaml())
```

```text
version: 0
dimensions:
  snapshot: {dtype: int}
  tech: {dtype: str}
parameters:
  cap_fixed:
    dims: [tech]
    description: the value of 'cap' that the master proposes
  cost: {dims: [tech]}
  demand: {dims: [snapshot]}
variables:
  cap: {dims: [tech]}
  gen:
    dims: [snapshot, tech]
    bounds: {lower: 0.0}
objective:
  sense: minimize
  expression: sum(cost * gen)
constraints:
  balance:
    dims: [snapshot]
    expression: sum(gen, over=tech) == demand
  cap_fixing:
    dims: [tech]
    expression: cap == cap_fixed
    description: holds 'cap' to the value that the master proposes
  within_cap:
    dims: [snapshot, tech]
    expression: gen <= cap
```

The subproblem keeps `cap` as a free variable and holds it to `cap_fixed`
with `cap_fixing`. No expression is rewritten, so the dual of `cap_fixing` is
the slope of an optimality cut. `invest_cost` is not in the subproblem,
because only the master reads it.

```python
print(split.master.to_yaml())
```

```text
version: 0
dimensions:
  feasibility_cut:
    dtype: int
    description: the feasibility cuts
  optimality_cut:
    dtype: int
    description: the optimality cuts
  tech: {dtype: str}
parameters:
  cap_feasibility_slope:
    dims: [feasibility_cut, tech]
    description: the slope of each feasibility cut in 'cap'
  cap_optimality_slope:
    dims: [optimality_cut, tech]
    description: the slope of each optimality cut in 'cap'
  feasibility_constant:
    dims: [feasibility_cut]
    description: the constant of each feasibility cut
  invest_cost: {dims: [tech]}
  optimality_constant:
    dims: [optimality_cut]
    description: the constant of each optimality cut
  recourse_lower:
    dims: []
    description: a lower bound on the objective of the subproblem
variables:
  cap:
    dims: [tech]
    bounds: {lower: 0.0}
  recourse:
    dims: []
    bounds: {lower: recourse_lower}
    description: the objective of the subproblem, as the cuts bound it
objective:
  sense: minimize
  expression: sum(invest_cost * cap) + recourse
constraints:
  feasibility_cuts:
    dims: [feasibility_cut]
    expression: sum(cap_feasibility_slope * cap, over=tech) <= feasibility_constant
  optimality_cuts:
    dims: [optimality_cut]
    expression: recourse >= optimality_constant + sum(cap_optimality_slope * cap, over=tech)
```

Each cut is a member of `optimality_cut` or `feasibility_cut`, so a tool adds
a cut by adding a member and its rows of data, and the master spec stays the
same. `recourse_lower` is data too: without a lower bound, a master with no
cuts is unbounded.

## What a tool attaches to each spec

Each spec declares the data it reads and nothing else, so a tool attaches to
each the part of the source spec's data that it declares, and the data below.

| Spec           | Data a tool attaches, beside the source data the spec declares                                                                 |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| the subproblem | `cap_fixed`, the capacity the master proposes                                                                                  |
| the master     | `recourse_lower`, a lower bound on the subproblem objective, and the members and rows of each cut dimension, which start empty |

A tool then solves the master, fixes `cap_fixed` to its answer, solves the
subproblem and adds a cut from it to the master as data, until the bounds
meet. specsolve runs this loop with
[`decomposition=`](https://specsolve.readthedocs.io/en/latest/howto/decompose/).

## The names `benders` adds

`benders` returns a [`BendersSplit`](spec.md#mathspec.spec.BendersSplit), which
has every name it adds, so a tool reads each name from it. For each
first-stage variable `v`:

| Name                  | Kind       | In             | Dimensions                         |
| --------------------- | ---------- | -------------- | ---------------------------------- |
| `v_fixed`             | parameter  | the subproblem | the dimensions of `v`              |
| `v_fixing`            | constraint | the subproblem | the dimensions of `v`              |
| `v_optimality_slope`  | parameter  | the master     | `optimality_cut` and those of `v`  |
| `v_feasibility_slope` | parameter  | the master     | `feasibility_cut` and those of `v` |

Once for the master:

| Name                   | Kind       | Dimensions        |
| ---------------------- | ---------- | ----------------- |
| `recourse`             | variable   | none              |
| `recourse_lower`       | parameter  | none              |
| `optimality_cut`       | dimension  | not applicable    |
| `optimality_constant`  | parameter  | `optimality_cut`  |
| `optimality_cuts`      | constraint | `optimality_cut`  |
| `feasibility_cut`      | dimension  | not applicable    |
| `feasibility_constant` | parameter  | `feasibility_cut` |
| `feasibility_cuts`     | constraint | `feasibility_cut` |

`v_fixed`, `v_fixing` and each slope have the `where:` of `v`, so they have a
row only where `v` exists. `benders` returns the same two specs for the same
spec and first stage every time.

## Refusals

`benders` refuses, before it builds either spec, a split that the cuts do not
describe exactly. Each message names the entry and the change that removes the
refusal.

| The source spec or the call has                                    | Write instead                                                      |
| ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| a name in `first_stage` that is not a variable                     | the name of a variable                                             |
| no first-stage variable, or every variable first-stage             | a first stage that leaves each spec at least one variable          |
| a string as `first_stage`                                          | a list of names, such as `['cap']`                                 |
| entries under `given:`                                             | the merged spec that declares them                                 |
| `sense: maximize`                                                  | `sense: minimize` and the negated expression                       |
| a term of the objective that reads first-stage and other variables | two sums, one over each                                            |
| an `integer` or `binary` variable in the subproblem                | the variable first-stage, or `continuous`                          |
| a product of two variables in the subproblem                       | both variables first-stage, or the constraint without the product  |
| a `piecewise:` or `sos:` entry over a variable in the subproblem   | its variables first-stage                                          |
| an entry with a name that `benders` adds                           | another name for the entry, with [`rename`](composition.md#rename) |

A constraint that multiplies a first-stage variable by another variable stays
in the subproblem, so `benders` refuses it as a product of two variables.

Here `first_stage` names a variable that `expansion.yaml` does not declare:

```python
ms.benders('expansion.yaml', ['capp'])
```

```text
LanguageError: benders: first_stage names 'capp', which is not a variable. Did you mean 'cap'?
```

Here one term of the objective reads `cap` and `gen` together:

```python
mixed = ms.override('expansion.yaml', [{'objective': {'expression': 'sum(invest_cost * cap + cost * gen)'}}])
ms.benders(mixed, ['cap'])
```

```text
LanguageError: benders: the objective term 'sum((invest_cost * cap) + (cost * gen))' reads the first-stage variable 'cap' and the variable 'gen'. Write them as two sums, one over each.
```

!!! info "See also"

    - [See what a spec splits into for Benders decomposition](../howto/see-a-benders-split.md),
      for a split printed as YAML and as math

    - [`benders`](api.md#mathspec.benders) and
      [`BendersSplit`](spec.md#mathspec.spec.BendersSplit), for the signatures
    - [Composing specs](composition.md), for `merge` and `rename`
