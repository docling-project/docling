# Flat document

## Formatting

All combinations: sub, sup, ~~strike~~, ~~strike-sub~~, ~~strike-sup~~, underline, underline-sub, underline-sup, ~~underline-strike~~, ~~underline-strike-sub~~, ~~underline-strike-sup~~, _italic_, _italic-sub_, _italic-sup_, ~~_italic-strike_~~, ~~_italic-strike-sub_~~, ~~_italic-strike-sup_~~, _italic-underline_, _italic-underline-sub_, _italic-underline-sup_, ~~_italic-underline-strike_~~, ~~_italic-underline-strike-sub_~~, ~~_italic-underline-strike-sup_~~, **bold**, **bold-sub**, **bold-sup**, ~~**bold-strike**~~, ~~**bold-strike-sub**~~, ~~**bold-strike-sup**~~, **bold-underline**, **bold-underline-sub**, **bold-underline-sup**, ~~**bold-underline-strike**~~, ~~**bold-underline-strike-sub**~~, ~~**bold-underline-strike-sup**~~, _**bold-italic**_, _**bold-italic-sub**_, _**bold-italic-sup**_, ~~_**bold-italic-strike**_~~, ~~_**bold-italic-strike-sub**_~~, ~~_**bold-italic-strike-sup**_~~, _**bold-italic-underline**_, _**bold-italic-underline-sub**_, _**bold-italic-underline-sup**_, ~~_**bold-italic-underline-strike**_~~, ~~_**bold-italic-underline-strike-sub**_~~, ~~_**bold-italic-underline-strike-sup**_~~.

Inline: **bold** text, code `print(1)`, a formula $a+b$, an external [link](https://example.com/docs) and a reference to [the lists](#lists).

### Heading with **bold**, _italic_, `code`, $x^{2}$ and [a link](https://example.com/h)

#### Third level with ~~strike~~ and H2O

Text under the third level.

## Lists

- Level one with **bold** and `code`
  - Level two with _italic_ and $a+b$
    - Level three with a [link](https://example.com/l) and underline
  - Level two again
- Level one again

1. First with ~~strike~~
   1. Nested with x2
      1. Third level with [a reference](#formatting)
   2. Nested second
2. Second

## Tables

| Feature | Example |
|---|---|
| Formatting | **bold** and _italic_ |
| Code | call `x = 1` |
| Formula | $a+b$ |
| Link | [link](https://example.com/t) |
| Reference | [the code](#code) |
| Mixed | **b** `c` $d$ [e](https://example.com/e) |

## Code

A code block:

```python
def add(a, b):
    return a + b
```
