# Trial report

Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.
`level` = drift from the taught layout (0 = identical). Disturbance: **none**.

## Task success rate (all parts in tray)

| level | baseline | vision | closed |
|---|---|---|---|
| 1.0 | 0% (parts 0%, n=2) | 100% (parts 100%, n=2) | 100% (parts 100%, n=2) |

## Per mode (all levels)

| mode | success | mean sim time s | retries | re-sequenced | safety faults | collisions | speed violations | min separation m |
|---|---|---|---|---|---|---|---|---|
| baseline | 0% | 20.9 | 0 | 0 | 1 | 1 | 26 | - |
| vision | 100% | 32.6 | 0 | 0 | 0 | 0 | 528 | - |
| closed | 100% | 58.5 | 0 | 4 | 0 | 3 | 1474 | - |
