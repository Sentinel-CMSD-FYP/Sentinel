# 0023 The rule-based risk score
Date: 2026-12-01   Owner: Ahmed
Context: the first scorer for the risk layer of decision 0022, so the path from the models to the dashboard exists before any model is trained.
Decision:
- `risk = min(1, density / critical)`, with an optional convergence term that is **off** (weight 0): no sourced or validated scale exists for it.
- **Critical density 5 people/m2**, chosen by Ahmed (2026-12-01). Source: Helbing and Mukerji 2012, "Crowd Disasters as Systemic Failures: Analysis of the Love Parade Disaster", arXiv 1206.5856: above 4 to 5 persons per m2 congestion can build up quickly; the paper quotes Fruin that at about 7 per m2 the crowd becomes almost a fluid mass.
- Flag when risk >= 1.0 (the critical density is reached) for 3 scored ticks in a row (3 is a starting value, not tuned). A zone is scored only after 10 ticks of valid density and flow features, so the first score comes about 11 ticks (about 11 s at 25 fps) into a clip.
- **On a 300-frame (12 s) clip these settings can never flag** (found 2026-12-01, decision 0027
  section 9): 2 ticks are scored and 3 in a row are needed. A clip needs at least 13 ticks (306
  frames at the current timing) before the first flag is possible.
- Offline runs only (`run_models`, uploads). The live scheduler cannot run a module that reads three model chains; "all" leaves risk out of live streams.
- The dashboard colour scale is fixed at 0 to 1; the layer is hidden by default.

**Not validated.** No labelled crowd-risk data has been used; no precision, recall or lead time exists. It restates a density rule and does not predict.

Known limits:
- Geometry is assumed (60 m, 84 degrees) unless a clip states it. Density depends on the square of altitude, so an altitude error of 20 % changes density by about 30 to 56 %.
- The "A sees people, B does not" check of decision 0022 is **not implemented**: on val the annotation sides with B where they disagree, so the check would make counts worse (decision 0034). When A's frame total is at most 200 the counts come from B, so B missing people lowers the risk. Both models can also fail together. A low risk must not be read as safe.
- The layer has no `b_reliable` field yet (decision 0022 lists it). `stop_go` is computed since 2026-12-01 (decision 0029) and the rule does not use it.
- Zones that are not scored are blank in the viewer, not grey.
Evidence: `ml/tests/test_risk_module.py` (synthetic scenes with known answers).
Alternatives and why not: threshold 7 people/m2 (later warning); an untuned convergence weight (would invent a number that changes alerts).
Open issues: thresholds on validation (needs the simulator); live support; the disagreement check; viewer panel with reasons.
