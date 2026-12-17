# Results

Reports and raw numbers for every trained run. Start with the `report.txt` files.

| Folder | Runs | What is inside |
| --- | --- | --- |
| `early/` | S0, E2 | Training reports and Sintel results |
| `2026-12-06/` | E5, C1, R1, C2 | Training reports, Sintel results (`sintel/`) and the step-count check (`iters/`) |
| `2026-12-08/` | C3, compared with C2 | Training report and the step-count comparison (`iters_report.txt`) |

Each report names the code it ran with a 12-character fingerprint of `src/flowww/`. The 2026-12-08 reports (`7adb734df7e9`) match commit `67e685c`. Any edit to the package changes the fingerprint, so later commits have a different one.

Checkpoints (`*.pt`) are not stored in the repository. C2's `best.pt` is attached to the [v0.8.0 release](https://github.com/RustyPanda101/flowww/releases/tag/v0.8.0).
