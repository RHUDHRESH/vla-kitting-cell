# Trial report

Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.
`level` = drift from the taught layout (0 = identical). Disturbance: **displace**.

## Task success rate (all parts in tray)

| level | vision | closed |
|---|---|---|
| 0.0 | 0% (parts 45%, n=20) | 90% (parts 90%, n=20) |
| 0.5 | 0% (parts 38%, n=20) | 60% (parts 72%, n=20) |
| 1.0 | 0% (parts 38%, n=20) | 70% (parts 78%, n=20) |

## Per mode (all levels)

| mode | success | mean sim time s | retries | re-sequenced | safety faults | collisions | speed violations | min separation m |
|---|---|---|---|---|---|---|---|---|
| vision | 0% | 26.3 | 0 | 0 | 2 | 2 | 20946 | - |
| closed | 73% | 47.0 | 98 | 1 | 0 | 0 | 34910 | - |
