<!--
SPDX-FileCopyrightText: mathspec contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# See what a piecewise curve, an SOS or a binary product is reformulated into

This guide shows how to write a piecewise curve (a
[`piecewise:`](../reference/language/formulations.md) entry), a special ordered
set (an [SOS](../reference/glossary.md#special-ordered-set-sos)) or a binary
variable times a bounded one out as plain entries. You can then hand the
reformulated file to software that builds the model
([an engine](../reference/glossary.md#tool)) but cannot read an
[`sos:`](../reference/language/formulations.md#sos) entry or a quadratic row.

You need mathspec [installed](installation.md) and the specification of an
optimisation model ([a spec](../reference/glossary.md#spec)) that loads.

## Write a piecewise curve out

Save the spec in the "Before" tab below as `before.yaml`, and load it. Its
curve has `method: sos2`:

```python
import mathspec as ms

spec = ms.to_spec('before.yaml')
```

Write out only the piecewise curve with `spec.reformulate('piecewise')`, which keeps
every `sos:` entry. Then write out both with `spec.reformulate()`:

<!-- prettier-ignore-start -->
<!-- reformulation:curve:begin -->

=== "Before"

    === "YAML"

        ```yaml
        dimensions:
          bp: { dtype: int, ordered: true }

        parameters:
          x_bp: { dims: [bp] }
          y_bp: { dims: [bp] }

        variables:
          x: { dims: [], bounds: { lower: 0 } }
          y: { dims: [], bounds: { lower: 0 } }

        formulations:
          piecewise:
            curve:
              along: bp
              dims: []
              method: sos2
              links:
                x: [x, x_bp]
                y: [y, y_bp]
        ```

    === "Math"

        _Variable domains_

        **`x`**

        ```math
        x \ge 0
        ```

        **`y`**

        ```math
        y \ge 0
        ```

        _Subject to_

        **`curve`**

        ```math
        \left( x,\ y \right) \in \mathrm{pwl}_{b \in \mathcal{B}}(\mathrm{x}^{\mathrm{bp}}_{b},\ \mathrm{y}^{\mathrm{bp}}_{b})
        ```

        _Assumptions_

        **`curve_complete`**

        ```math
        \mathrm{x}^{\mathrm{bp}}_{b} \text{ is defined} \wedge \mathrm{y}^{\mathrm{bp}}_{b} \text{ is defined} \qquad \forall\, b \in \mathcal{B}
        ```

=== "`reformulate('piecewise')`"

    === "YAML"

        ```yaml
        dimensions:
          bp: { dtype: int, ordered: true }

        parameters:
          x_bp: { dims: [bp] }
          y_bp: { dims: [bp] }

        variables:
          x: { dims: [], bounds: { lower: 0 } }
          y: { dims: [], bounds: { lower: 0 } }
          curve_lam:
            dims: [bp]
            bounds: { lower: 0, upper: 1 }
            description: convex-combination weight on a breakpoint

        constraints:
          curve_convexity:
            dims: []
            expression: sum(curve_lam, over=bp) == 1
          curve_x:
            dims: []
            expression: (x) == sum(curve_lam * x_bp, over=bp)
          curve_y:
            dims: []
            expression: (y) == sum(curve_lam * y_bp, over=bp)

        formulations:
          sos:
            curve:
              variable: curve_lam
              along: bp
              type: 2

        assumptions:
          curve_complete:
            holds: x_bp AND y_bp
            description: >-
              piecewise 'curve': every breakpoint the curve runs through needs a row in
              'x_bp', 'y_bp'. A missing row does not shorten the curve. Attach the rows,
              or declare a where: that sets how far the curve runs.
        ```

    === "Math"

        _Variable domains_

        **`curve_lam`**

        ```math
        0 \le \mathit{curve\_lam}_{b} \le 1 \qquad \forall\, b \in \mathcal{B}
        ```

        **`x`**

        ```math
        x \ge 0
        ```

        **`y`**

        ```math
        y \ge 0
        ```

        _Subject to_

        **`curve_convexity`**

        ```math
        \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} = 1
        ```

        **`curve_x`**

        ```math
        x = \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} \cdot \mathrm{x}^{\mathrm{bp}}_{b}
        ```

        **`curve_y`**

        ```math
        y = \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} \cdot \mathrm{y}^{\mathrm{bp}}_{b}
        ```

        **`curve`**

        ```math
        \left( \mathit{curve\_lam}_{b} \right)_{b \in \mathcal{B}} \in \mathrm{SOS}2
        ```

        _Assumptions_

        **`curve_complete`**

        ```math
        \mathrm{x}^{\mathrm{bp}}_{b} \text{ is defined} \wedge \mathrm{y}^{\mathrm{bp}}_{b} \text{ is defined} \qquad \forall\, b \in \mathcal{B}
        ```

=== "`reformulate()`"

    === "YAML"

        ```yaml
        dimensions:
          bp: { dtype: int, ordered: true }

        parameters:
          x_bp: { dims: [bp] }
          y_bp: { dims: [bp] }

        variables:
          x: { dims: [], bounds: { lower: 0 } }
          y: { dims: [], bounds: { lower: 0 } }
          curve_lam:
            dims: [bp]
            bounds: { lower: 0, upper: 1 }
            description: convex-combination weight on a breakpoint
          curve_seg:
            dims: [bp]
            domain: binary
            description: a binary per segment, 1 where the two members it spans may be nonzero

        constraints:
          curve_convexity:
            dims: []
            expression: sum(curve_lam, over=bp) == 1
          curve_x:
            dims: []
            expression: (x) == sum(curve_lam * x_bp, over=bp)
          curve_y:
            dims: []
            expression: (y) == sum(curve_lam * y_bp, over=bp)
          curve_pick:
            dims: []
            expression: sum(curve_seg, over=bp) <= 1
          curve_adjacency:
            dims: [bp]
            expression: curve_lam <= (sum_back(curve_seg, along=bp, window=2))

        assumptions:
          curve_complete:
            holds: x_bp AND y_bp
            description: >-
              piecewise 'curve': every breakpoint the curve runs through needs a row in
              'x_bp', 'y_bp'. A missing row does not shorten the curve. Attach the rows,
              or declare a where: that sets how far the curve runs.
        ```

    === "Math"

        _Variable domains_

        **`curve_lam`**

        ```math
        0 \le \mathit{curve\_lam}_{b} \le 1 \qquad \forall\, b \in \mathcal{B}
        ```

        **`curve_seg`**

        ```math
        \mathit{curve\_seg}_{b} \in \{0, 1\} \qquad \forall\, b \in \mathcal{B}
        ```

        **`x`**

        ```math
        x \ge 0
        ```

        **`y`**

        ```math
        y \ge 0
        ```

        _Subject to_

        **`curve_adjacency`**

        ```math
        \mathit{curve\_lam}_{b} \le \sum_{b' \in \mathcal{B} \,:\, 0 \le b - b' < 2} \mathit{curve\_seg}_{b'} \qquad \forall\, b \in \mathcal{B}
        ```

        **`curve_convexity`**

        ```math
        \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} = 1
        ```

        **`curve_pick`**

        ```math
        \sum_{b \in \mathcal{B}} \mathit{curve\_seg}_{b} \le 1
        ```

        **`curve_x`**

        ```math
        x = \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} \cdot \mathrm{x}^{\mathrm{bp}}_{b}
        ```

        **`curve_y`**

        ```math
        y = \sum_{b \in \mathcal{B}} \mathit{curve\_lam}_{b} \cdot \mathrm{y}^{\mathrm{bp}}_{b}
        ```

        _Assumptions_

        **`curve_complete`**

        ```math
        \mathrm{x}^{\mathrm{bp}}_{b} \text{ is defined} \wedge \mathrm{y}^{\mathrm{bp}}_{b} \text{ is defined} \qquad \forall\, b \in \mathcal{B}
        ```

<!-- reformulation:curve:end -->
<!-- prettier-ignore-end -->

`reformulate('piecewise')` writes the curve out as the weights `curve_lam`, the row
that makes them sum to one and one row per entry of `links:`. The call keeps the SOS that the curve states as an `sos:` entry,
and `reformulate()` writes that SOS out too. `curve_complete`, a statement about the data
([an assumption](../reference/language/assumptions.md)), stays in the spec
after either call writes the curve out.

Keep this Python session open, because later steps use `spec` and `ms`.

## Print the reformulation as math

Print `before.yaml` with each entry that is reformulated
([formulation](../reference/glossary.md#formulation)) written out as plain
entries:

=== "Command line"

    ```bash
    python -m mathspec markdown before.yaml --reformulate
    ```

=== "Python"

    ```python
    print(ms.to_markdown(spec.reformulate()))
    ```

The command and the Python call print the symbol tables of the spec, then the
math. The "Math" tab under `reformulate()` in the section above contains the same
math without the symbol tables.

## Write an SOS out

Save the spec in the "Before" tab below as `sos.yaml`, and write it out with
`ms.to_spec('sos.yaml').reformulate()`. In this spec, the `sos:` entry `pick`
requires at most one member of `p` to be non-zero:

<!-- prettier-ignore-start -->
<!-- reformulation:set:begin -->

=== "Before"

    === "YAML"

        ```yaml
        dimensions:
          g: { dtype: str }

        variables:
          p:
            dims: [g]
            bounds: { lower: 0, upper: 10 }

        formulations:
          sos:
            pick:
              variable: p
              along: g
              type: 1
        ```

    === "Math"

        _Variable domains_

        **`p`**

        ```math
        0 \le p_{g} \le 10 \qquad \forall\, g \in \mathcal{G}
        ```

        _Subject to_

        **`pick`**

        ```math
        \left( p_{g} \right)_{g \in \mathcal{G}} \in \mathrm{SOS}1
        ```

=== "`reformulate()`"

    === "YAML"

        ```yaml
        dimensions:
          g: { dtype: str }

        variables:
          p:
            dims: [g]
            bounds: { lower: 0, upper: 10 }
          pick_seg:
            dims: [g]
            domain: binary
            description: a binary per member, 1 where that member may be nonzero

        constraints:
          pick_pick:
            dims: []
            expression: sum(pick_seg, over=g) <= 1
          pick_nonzero:
            dims: [g]
            expression: p <= 10.0 * (pick_seg)
        ```

    === "Math"

        _Variable domains_

        **`p`**

        ```math
        0 \le p_{g} \le 10 \qquad \forall\, g \in \mathcal{G}
        ```

        **`pick_seg`**

        ```math
        \mathit{pick\_seg}_{g} \in \{0, 1\} \qquad \forall\, g \in \mathcal{G}
        ```

        _Subject to_

        **`pick_nonzero`**

        ```math
        p_{g} \le 10 \cdot \mathit{pick\_seg}_{g} \qquad \forall\, g \in \mathcal{G}
        ```

        **`pick_pick`**

        ```math
        \sum_{g \in \mathcal{G}} \mathit{pick\_seg}_{g} \le 1
        ```

<!-- reformulation:set:end -->
<!-- prettier-ignore-end -->

`reformulate()` replaces `pick` with the binary variable `pick_seg` and two
constraints.

## Write a binary product out

Save the spec in the "Before" tab below as `product.yaml`, and write it out
with `ms.to_spec('product.yaml').reformulate('binary_products')`. `reformulate()` with
no argument writes it out too. In this spec,
`balance` multiplies the output `p` by the binary `on`:

<!-- prettier-ignore-start -->
<!-- reformulation:product:begin -->

=== "Before"

    === "YAML"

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

    === "Math"

        _Variable domains_

        **`on`**

        ```math
        \mathit{on}_{g} \in \{0, 1\} \qquad \forall\, g \in \mathcal{G}
        ```

        **`p`**

        ```math
        0 \le p_{g,t} \le \mathrm{cap}_{g} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        _Subject to_

        **`balance`**

        ```math
        \sum_{g \in \mathcal{G}} p_{g,t} \cdot \mathit{on}_{g} = \mathrm{load}_{t} \qquad \forall\, t \in \mathcal{T}
        ```

=== "`reformulate('binary_products')`"

    === "YAML"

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
          p_times_on:
            dims: [g, t]
            bounds: { lower: 0 }
            description: "'p' times the binary 'on'"

        constraints:
          balance:
            dims: [t]
            expression: sum(p_times_on, over=g) == load
          p_times_on_off_upper:
            dims: [g, t]
            expression: p_times_on <= cap * on
          p_times_on_on_upper:
            dims: [g, t]
            expression: p_times_on <= p
          p_times_on_on_lower:
            dims: [g, t]
            expression: p_times_on >= p - cap * (1 - on)

        assumptions:
          p_times_on_bounded:
            holds: cap
            description: >-
              The rows of 'p_times_on' multiply the binary 'on' by 'cap', so each needs a finite value at every
              coordinate of the product. Attach a finite bound, or leave the coordinate out with a where: on 'p'.
        ```

    === "Math"

        _Variable domains_

        **`on`**

        ```math
        \mathit{on}_{g} \in \{0, 1\} \qquad \forall\, g \in \mathcal{G}
        ```

        **`p`**

        ```math
        0 \le p_{g,t} \le \mathrm{cap}_{g} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        **`p_times_on`**

        ```math
        p^{\mathrm{times,on}}_{g,t} \ge 0 \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        _Subject to_

        **`balance`**

        ```math
        \sum_{g \in \mathcal{G}} p^{\mathrm{times,on}}_{g,t} = \mathrm{load}_{t} \qquad \forall\, t \in \mathcal{T}
        ```

        **`p_times_on_off_upper`**

        ```math
        p^{\mathrm{times,on}}_{g,t} \le \mathrm{cap}_{g} \cdot \mathit{on}_{g} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        **`p_times_on_on_lower`**

        ```math
        p^{\mathrm{times,on}}_{g,t} \ge p_{g,t} - \mathrm{cap}_{g} \cdot \left( 1 - \mathit{on}_{g} \right) \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        **`p_times_on_on_upper`**

        ```math
        p^{\mathrm{times,on}}_{g,t} \le p_{g,t} \qquad \forall\, g \in \mathcal{G},\ t \in \mathcal{T}
        ```

        _Assumptions_

        **`p_times_on_bounded`**

        ```math
        \mathrm{cap}_{g} \text{ is defined} \qquad \forall\, g \in \mathcal{G}
        ```

<!-- reformulation:product:end -->
<!-- prettier-ignore-end -->

`reformulate('binary_products')` replaces `p * on` with the variable `p_times_on`,
and adds three rows and the assumption that `cap` is finite.

## Check the reformulated spec

Load the reformulated spec again, to check that mathspec accepts it as a spec of
its own:

```python
ms.to_spec(spec.reformulate().to_yaml())
```

The call returns a `Spec` without an error. Save the YAML text that `to_yaml()`
returns as a file, and hand the file to an engine that reads only plain
entries.

!!! info "See also"

    - [`Spec.reformulate()`](../reference/spec.md#mathspec.spec.Spec.reformulate), for every
      argument the call accepts and what it returns
    - [the rows of an SOS written out](../reference/language/formulations.md#what-a-set-is-written-out-as),
      for the rows of each constraint that `reformulate()` writes for an SOS
    - [the rows of a binary product written out](../reference/language/binary-products.md#what-a-product-is-written-out-as),
      for the rows that `reformulate('binary_products')` writes
    - [writing a formulation out](../reference/language/formulations.md),
      for the entries that each formulation adds
