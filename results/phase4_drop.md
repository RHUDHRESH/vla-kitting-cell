# Trial report

Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.
`level` = drift from the taught layout (0 = identical). Disturbance: **drop**.

## Task success rate (all parts in tray)

| level | vision | closed |
|---|---|---|
| 0.0 | 0% (parts 50%, n=20) | 100% (parts 100%, n=20) |
| 0.5 | 0% (parts 45%, n=20) | 90% (parts 95%, n=20) |
| 1.0 | 0% (parts 42%, n=20) | 85% (parts 92%, n=20) |

## Per mode (all levels)

| mode | success | mean sim time s | retries | re-sequenced | safety faults | collisions | speed violations | min separation m |
|---|---|---|---|---|---|---|---|---|
| vision | 0% | 26.5 | 0 | 0 | 2 | 2 | 20828 | - |
| closed | 92% | 45.4 | 63 | 0 | 0 | 0 | 29935 | - |
