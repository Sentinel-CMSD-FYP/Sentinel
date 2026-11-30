# Note for the supervisor: tracking count-error target

> **Outcome (reported by Ahmed, 30 November 2026):** the supervisor approved the 25% target and approved night and dusk as out of scope. The signature on the Phase 0 sheet is not confirmed.

**Measured.** 37.9% with the 45-frame filter (35.2% without). DroneCrowd test, 30 clips, 5,092 people, frozen settings, second look, not blind.

**Update, 30 November.** After a per-clip fix to Model B's score threshold (decision 0017), the same measure gives **16.8%** (day only 16.0%), which meets both 25% and 35%. It is the third look at the test split and not blind: the cause was found on test clips, and the rule was chosen on validation. ID switches remain (about 1 per person), so identity stability is still judged by eye only.

**Target history.** The draft Phase 0 sheet said 25%. On 18 October, after a first test result of 38.7%, we moved to 35% with 25% as stretch. The 37.9% of run 2 missed both; the 16.8% above meets both.

**Cause.** Mainly Model B's head detections. Perfect identities (an oracle, not a real tracker) raise IDF1 only from 0.388 to 0.454.

**Plan.** Improve B in Tier 2, with a success rule and Kaggle-hours cap fixed before training.

**Decisions needed.**
1. Target in the signed Phase 0 sheet: **we propose 25%** (the original draft value, met by the 16.8% result above). The alternative is 35% with 25% stretch.
2. Approve night out of scope (not excluded at kickoff) and dusk reported separately?
3. Sign the sheet.

Details: `docs/tracking-count-target-issue.md`.
