# Flat document

## Formatting

All combinations: sub, sup, ~~strike~~, ~~strike-sub~~, ~~strike-sup~~, underline, underline-sub, underline-sup, ~~underline-strike~~, ~~underline-strike-sub~~, ~~underline-strike-sup~~, *italic*, *italic-sub*, *italic-sup*, ~~*italic-strike*~~, ~~*italic-strike-sub*~~, ~~*italic-strike-sup*~~, *italic-underline*, *italic-underline-sub*, *italic-underline-sup*, ~~*italic-underline-strike*~~, ~~*italic-underline-strike-sub*~~, ~~*italic-underline-strike-sup*~~, **bold**, **bold-sub**, **bold-sup**, ~~**bold-strike**~~, ~~**bold-strike-sub**~~, ~~**bold-strike-sup**~~, **bold-underline**, **bold-underline-sub**, **bold-underline-sup**, ~~**bold-underline-strike**~~, ~~**bold-underline-strike-sub**~~, ~~**bold-underline-strike-sup**~~, ***bold-italic***, ***bold-italic-sub***, ***bold-italic-sup***, ~~***bold-italic-strike***~~, ~~***bold-italic-strike-sub***~~, ~~***bold-italic-strike-sup***~~, ***bold-italic-underline***, ***bold-italic-underline-sub***, ***bold-italic-underline-sup***, ~~***bold-italic-underline-strike***~~, ~~***bold-italic-underline-strike-sub***~~, ~~***bold-italic-underline-strike-sup***~~.

Inline: **bold** text, code `print(1)`, a formula $a+b$, an external [link](https://example.com/docs) and a reference to [the lists](#lists).

### Heading with **bold**, *italic*, `code`, $x^{2}$ and [a link](https://example.com/h)

#### Third level with ~~strike~~ and H2O

Text under the third level.

## Lists

- Level one with **bold** and `code`
    - Level two with *italic* and $a+b$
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
| - | - |
| Formatting | **bold** and *italic* |
| Code | call `x = 1` |
| Formula | $$a+b$$ |
| Link | [link](https://example.com/t) |
| Reference | [the code](#code) |
| Mixed | **b** `c` $d$ [e](https://example.com/e) |

## Code

A code block:

```python
def add(a, b):
    return a + b
```
