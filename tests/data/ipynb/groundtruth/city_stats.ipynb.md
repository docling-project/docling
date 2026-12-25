# Swiss city statistics

This notebook loads a small table of **Swiss cities** and plots it.

Steps:

- load the data
- compute the density
- plot the result

<!-- image -->

Pipeline sketch

```python
import pandas as pd

df = pd.read_csv("cities.csv")
print("Loaded", len(df), "rows")
print("Columns:", list(df.columns))
```

```
Loaded 3 rows
Columns: ['city', 'population', 'area_km2']
```

```python
df
```

|  | city | population | area_km2 |
| - | - | - | - |
| 0 | Zurich | 421878 | 87.88 |
| 1 | Geneva | 203856 | 15.93 |
| 2 | Basel | 173863 | 23.91 |

## Density

The density is $\rho = P / A$.

```python
df["density"] = df.population / df.area_km2
df.plot.bar(x="city", y="density")
```

```
<Axes: xlabel='city'>
```

<!-- image -->

```python
from IPython.display import Math

Math(r"\bar{\rho} = \frac{1}{n}\sum_i \rho_i")
```

$$\displaystyle \bar{\rho} = \frac{1}{n}\sum_i \rho_i$$

```bash
%%bash
wc -l cities.csv
```

```
4 cities.csv
```

```python
df.loc[10]
```

```
---------------------------------------------------------------------------
KeyError                                  Traceback (most recent call last)
Cell In[6], line 1
----> 1 df.loc[10]

KeyError: 10
```

.. note:: Data from the Swiss Federal Statistical Office.