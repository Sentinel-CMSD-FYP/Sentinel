# 0039. A risk model switch: rule by default, models G and F on request

Date: 2026-12-03   Owner: Ahmar   Status: accepted. Follows 0038 (G and F built, not better than the rule).
* The live risk worker computes the rule and, when their weights and xgboost are present, models G
  and F on every tick (about 1 ms in total: `inplace_predict`, one thread, no attribution). The
  extra scores travel in the risk sample as `risk_g`, `valid_g`, `risk_f`, `valid_f`; the offline
  layer files are unchanged.
* The site has one setting, `Site.risk_scorer` (`rule`, `g`, `f`), default `rule`. It decides which
  score fills the cell risk, the bands, the zone peak and the alerts for everyone at once (site wide,
  so two people never see different alerts). `GET` and `PUT /api/v1/sites/<id>/risk-model`; `PUT`
  needs the capability `SET_RISK_MODEL` (Coordinator, Administrator) and is written to the audit log
  and the event log. A model whose weights are missing cannot be selected.
* Alerts follow the selected model and record it (`Alert.risk_model`, `riskModel` on the wire, and
  "Model G" on the alert card and in the event text). The alert threshold stays the zone's (0.70 by
  default), close to the validated thresholds of G (0.66) and F (0.70).
* Every zone update carries `riskModels` (the zone peak of each model), and each Live map panel shows
  "Rule, G, F" side by side, so a model can be watched without turning it on.
* Frontend: the "Risk model" selector on the Live map and the Alerts tab; G and F are marked
  experimental and the text says they have not matched the rule on accuracy yet.

Scope note (Ahmar, 2026.12.03): the simulated dataset (0027 Part A) will not be built for Tier 2. Remaining work: improve G and F, and A and B on sparse and moderate crowds.
