# Trial report

Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.
`level` = drift from the taught layout (0 = identical). Disturbance: **human**.

## Task success rate (all parts in tray)

| level | vision | closed |
|---|---|---|
| 0.0 | 100% (parts 100%, n=20) | 100% (parts 100%, n=20) |
| 0.5 | 90% (parts 95%, n=20) | 90% (parts 95%, n=20) |
| 1.0 | 85% (parts 92%, n=20) | 85% (parts 92%, n=20) |

## Per mode (all levels)

| mode | success | mean sim time s | retries | re-sequenced | safety faults | collisions | speed violations | min separation m |
|---|---|---|---|---|---|---|---|---|
| vision | 92% | 36.9 | 0 | 0 | 2 | 2 | 15926 | -0.006 |
| closed | 92% | 40.8 | 3 | 0 | 0 | 0 | 20624 | -0.006 |
