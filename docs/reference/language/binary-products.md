<!--
SPDX-FileCopyrightText: mathspec contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# Binary products

A binary product is a product of a `domain: binary` variable and another
variable in a constraint or the objective
([a product of two variables](expressions.md#where-a-product-of-two-variables-is-allowed)).
Such a product makes the row quadratic, and mathspec loads and prints it as
written. `spec.reformulate()` and `spec.reformulate('binary_products')` rewrite each such
row into linear rows: one new variable for each product, and rows that hold
that variable equal to the product, for a solver that takes no quadratic row.
The rows are exact: they relax and approximate nothing.

A product is not a [formulation](formulations.md). It is part of a row the file
wrote, and it never sits under `formulations:`.

In the spec below, `on` switches a generator on and `p` is its output at each
snapshot:

```yaml
dimensions:
  g: { dtype: str }
  t: { dtype: str }

parameters:
  cap: { dims: [g] }
  load: { dims: [t] }

variables:
  p:
    dims: [g, t]
    bounds: { lower: 0, upper: cap }
  "on":
    dims: [g]
    domain: binary

constraints:
  balance:
    dims: [t]
    expression: sum(p * on, over=g) == load
```

```math
\sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathit{on}_{g} = \mathrm{load}_{t} \qquad \forall\, t \in \mathcal{T}
```

`reformulate('binary_products')` replaces `p * on` with the variable `p_times_on`,
so `balance` becomes `sum(p_times_on, over=g) == load`. It adds these rows:

```math
p^{\mathrm{times,on}}_{g,t} \le \mathrm{cap}_{g} \cdot \mathit{on}_{g} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
```

```math
p^{\mathrm{times,on}}_{g,t} \le p_{g,t} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
```

```math
p^{\mathrm{times,on}}_{g,t} \ge p_{g,t} - \mathrm{cap}_{g} \cdot \left( 1 - \mathit{on}_{g} \right) \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
```

Where `on` is `0`, the first row and the lower bound of `p_times_on` hold it
at `0`. Where `on` is `1`, the second and third rows hold it at `p`.

## What a product is written out as

For a product `x * b`, with `b` binary and `x` bounded by `lower` and `upper`
(each a number or a parameter), the reformulation writes:

| Written out           | What it states                                                                                                                                                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `x_times_b`           | a variable over the dimensions of `x` and of `b`, with the `where:` of both joined by `AND`, between `min(lower, 0)` and `max(upper, 0)` where those are numbers |
| `x_times_b_off_upper` | `x_times_b <= upper * b`, written only where `upper` is not `0`                                                                                                  |
| `x_times_b_off_lower` | `x_times_b >= lower * b`, written only where `lower` is not `0`                                                                                                  |
| `x_times_b_on_upper`  | `x_times_b <= x - lower * (1 - b)`                                                                                                                               |
| `x_times_b_on_lower`  | `x_times_b >= x - upper * (1 - b)`                                                                                                                               |
| `x_times_b_bounded`   | an assumption that each bound that is a parameter is finite wherever `x_times_b` exists                                                                          |

Where `lower` or `upper` is `0`, the row left out is the bound that
`x_times_b` declares. Each row has the dimensions and the `where:` of
`x_times_b`.

For two binaries `a * b`, the reformulation writes `a_times_b`, between `0` and
`1`, and three rows: `a_times_b_first` is `a_times_b <= a`,
`a_times_b_second` is `a_times_b <= b`, and `a_times_b_both` is
`a_times_b >= a + b - 1`. A binary times itself is the binary, so `b * b`
becomes `b` and adds nothing.

The name of a product variable is the names of its two factors joined by
`_times_`. The factor that is not binary comes first. Two binaries come in
name order, so `start * on` and `on * start` both become `on_times_start`. One
pair has one variable: every row and the objective that multiply `x` by `b`
read `x_times_b`. A parameter or a number in the product stays outside it, so
`cost * p * on` becomes `cost * p_times_on`. A sum times a binary is written
out term by term, so `(p + 2) * on` becomes `p_times_on + 2 * on`.

The reformulation writes out a product in a constraint, in the objective, in a
named expression that one of them reads, and in a macro that one of them
calls. A row that holds a product has its macro calls written out too. A
named expression that no constraint and no objective reads is a report, and
the reformulation leaves it as written. A product with no binary in it, such as
`p * q` or `p * p`, stays as written.

## Refused products

`reformulate('binary_products')` and `reformulate()` with no argument refuse a product
that they cannot write out exactly, and name the product. To keep the products
as written, call `reformulate('piecewise', 'sos')`. For `p * on` with no `upper` on `p`, it prints:

```text
constraint 'balance': the product p * on multiplies 'p' by the binary 'on', and 'p' declares no upper bound, so no linear row holds the product at 'p'. Declare bounds: {upper: ...} on 'p', a number or a parameter.
```

It also refuses:

- a binary times something that is not a variable, such as
  `shift(p, along=t, offset=1) * on` or `sum(p, over=t) * on`. mathspec
  suggests a variable set equal to that part in a constraint.
- a factor with a number as its `missing:`. Outside its `where:` the product
  is that number times the other factor, and the product variable does not
  exist there.
- a name that the reformulation writes when the file already declares it, or
  when another pair writes it too.

!!! info "See also"

    - [See what a piecewise curve, an SOS or a binary product is reformulated into](../../howto/see-a-reformulation.md)
      for a spec printed before and after its reformulation.
    - [Formulations](formulations.md) for the other kinds that `reformulate()` converts.
