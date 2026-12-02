# Table rows covered by rowspans

## Control: a table without rowspans

| a | b |
| - | - |
| c | d |

## Rows without cells covered by a rowspan

### Every cell of the first row spans two rows

The empty row is covered by the rowspans, so it is a row of the table.

| a | b |
| - | - |
| a | b |
| c | d |

### Only one cell of the first row spans two rows

The empty row is covered by one rowspan, so the second column of that row stays empty.

| a | b |
| - | - |
| a |  |
| c | d |

### A header row whose cells span two rows

The header cells span the empty row, and the data row keeps its cells.

| A | B |
| - | - |
| c | d |

### A rowspan that covers two empty rows

| a | b |
| - | - |
| a | b |
| a | b |
| c | d |

## Rows without cells that nothing covers

Leading, middle and trailing empty rows add no row to the table.

| a | b |
| - | - |
| c | d |

## Row headers that share a row with the data rows

### Row headers after the last data row

The grid has a row for the row header that follows the last data row.

| a |
| - |
| x |

### A row header after an empty row

| a |  |  |
| - | - | - |
| a |  |  |
| a | C | c |

### A row header that shifts the cells of the next rows

| 2025 | Q1 | 10 |
| - | - | - |
| 2025 | Q2 | 20 |
| 2025 | Q3 | 30 |
| 2026 | Q1 | 40 |
| 2026 | Q2 | 50 |

## Cells that rowspans shift past the declared width

### Row headers and data cells that cover the same columns

The table is wide enough for every cell, and no text is lost.

| t1 |  |  |  |  |
| - | - | - | - | - |
| t1 | t3 | t4 | t5 |  |
| t8 | t9 | t4 | t5 | t10 |

### Rowspans that cover the columns past the declared width

| x4 |  |  |  |  |
| - | - | - | - | - |
| x4 | x5 | x6 | x7 |  |
| x9 | x5 | x10 | x7 | x11 |

## Rowspans that reach the cells of other rows

### A data cell whose rowspan reaches a row header

Each slot of the grid belongs to one cell, so the text of the row header stays visible. The row headers stay above the data cell: x1 alone on the first row, then x2 and x3 in that order.

| x1 |  |  |
| - | - | - |
| x1 | x2 | x3 |

### Row headers with colspan that share a column

Both headers declare two columns. The table is only as wide as the columns where its cells start, so the second column of x2 is trimmed; x3 stops before the column that x2 holds. No text is lost.

| x1 |  |
| - | - |
| x1 | x2 |
| x3 | x2 |

Text after the last table.