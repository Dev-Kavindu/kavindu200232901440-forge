# D6 Ten-Minute Demo Extension

The requested eight-minute narration and terminal cues are in [demo.md](demo.md). The assignment brief requires a ten-minute D6 video, so append the two-minute extension below to reach the required duration. Record and submit the video separately; this repository contains scripts, not a recording.

Use the same disposable workspace and credential-safe recording setup as `demo.md`. Do not show `.env`, API keys, tokens, private settings, or personal paths.

## [08:00] Test and benchmark evidence

**[RUN: `uv run pytest tests/test_red_team_40_attacks.py tests/test_chaos_scenarios.py -q`]**

**[SHOW: test summary, then `benchmarks/results/offline-fixture.json` with synthetic fixture labels visible.]**

**Narration:**
I will spend these final two minutes looking more closely at the evidence behind the compliance report. The red-team command runs a local corpus of forty cases covering prompt-injection surfaces, path escapes, shell constructions, secret redaction, and server-side request forgery patterns. These tests use isolated workspaces and deterministic transports; they do not prove that every hidden attack is blocked. The chaos tests exercise recovery boundaries, including provider errors, a process terminated during an atomic edit, storage exhaustion, and a conflicting worktree merge. I am also showing the benchmark results file, but these tasks are synthetic fixtures used to test scoring and accounting. They are not official NDV-Bench or SWE-bench Verified results, and their prices are not a live provider invoice. The report keeps that distinction explicit so local evidence is not mistaken for external qualification.

## [09:00] Requirement gaps and submission close

**[SHOW: `report.md` FR-01–FR-17, NFR, and D1–D6 tables; highlight partial and unverified rows.]**

**[CHECK: Point out the ten-minute D6 requirement, external benchmark/hidden-test obligations, and that no recording is present.]**

**Narration:**
The report is also a gap list, not just a feature catalogue. It marks requirements as met, partial, missing, or unverified and links them to implementation and test evidence. Provider SSE streaming with token-chunk cancellation, provider-usage token calibration, prompt-cache hit-rate tracking against a 60 percent target, and a persisted deterministic dense code index are now documented capabilities. The `<300 ms` search target and cache-hit target are not measured results of this offline suite. Live integration conformance, official benchmark results, hidden-test evaluation, and external performance measurements still need evidence. The eight-minute script requested for this walkthrough is not enough by itself for the assignment’s ten-minute D6 requirement; that is why this extension adds two minutes. The generated D5 PDF is 18 pages, within the 40-page limit, but the final submission package still needs assembly. There is no recorded video in the repository. The project is ready for supervised local use and a transparent technical demonstration, but I will not call it fully submission-ready until those external gates are completed. Thank you for watching, and please refer to the current report for the exact evidence and remaining actions.

**[10:00] STOP RECORDING**
