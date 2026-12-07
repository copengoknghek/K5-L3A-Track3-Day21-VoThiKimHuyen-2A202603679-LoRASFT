# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.07 | 1.00 | 947 | 16631 | live |
| base-tool-few | tool | few | 0.30 | 0.27 | 1.00 | 1920 | 13283 | live |
| base-sql-few | sql | few | 0.28 | 0.17 | 0.68 | 471 | 1816 | live |
| adapted-tool-zero | tool | zero | 0.99 | 0.98 | 1.00 | 1055 | 3405 | live |
| adapted-sql-few | sql | few | 0.38 | 0.30 | 0.98 | 471 | 1354 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 0.9833
 },
 "tokens_per_solved": {
  "base_best": 13283,
  "adapted": 3405
 },
 "regression": {
  "contract": "sql",
  "base": 0.1667,
  "adapted": 0.3,
  "delta": 0.1333
 }
}
```
