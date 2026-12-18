# Phase 1 trial report

Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.
`level` = how far the cell drifts from the taught layout (0 = identical).

## Task success rate (all parts in tray)

| level | baseline | oracle |
|---|---|---|
| 0.0 | 100% (parts 100%, n=20) | 100% (parts 100%, n=20) |
| 0.25 | 0% (parts 32%, n=20) | 100% (parts 100%, n=20) |
| 0.5 | 0% (parts 8%, n=20) | 100% (parts 100%, n=20) |
| 0.75 | 0% (parts 0%, n=20) | 100% (parts 100%, n=20) |
| 1.0 | 0% (parts 0%, n=20) | 90% (parts 95%, n=20) |

## Mean sim time per task (s)

| level | baseline | oracle |
|---|---|---|
| 0.0 | 23.6 | 23.6 |
| 0.25 | 24.0 | 24.1 |
| 0.5 | 24.1 | 23.3 |
| 0.75 | 24.0 | 24.3 |
| 1.0 | 24.1 | 23.5 |
