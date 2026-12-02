# 0036. No dummy data: an empty Live map until footage runs

Status: accepted (Ahmar, 2026.12.02 night). Rule: the product shows what the backend measured from
real footage, or an honest empty state that says what to do next.

## What changed

1. The seed holds a neutral site and nothing about a place. `apps/ops/seed.py` creates the site
   "Sentinel site" (a 60 by 40 grid of 5 m cells, origin 0, 0 as a local frame), the four drones
   (labels Drone 1 to Drone 4, no source clip, no zone) and the test accounts. No zones, no exits,
   no thresholds, no alerts. A database that still has the older seed (site "Mina, Jamarat
   Bridge") has its site replaced at the next start; accounts are kept.
2. A zone is derived from footage. `Engine.set_source` gives a drone a clip, then
   `_derive_zone` places the ground the clip covers (the drone footprint, sized from the camera and
   the video shape) on a part of the grid no other drone holds, names the zone after the clip and
   gives it default thresholds. The drone observes it at once (no transit). Reset
   (`{"reset": true}`) clears the source: open alerts of the zone are cleared, the zone and its
   thresholds are deleted and the drone returns to idle (an `IdleSource` that never reads).
3. The four samples are `footage.SAMPLE_CLIPS` (real01 to real04); the library marks them with
   `sample: true` so the web can offer them.
4. The Live map (S02) draws nothing until some drone covers ground. It then shows one card:
   "Please import a video to run Sentinel over it, or select one of the four sample videos to see
   how Sentinel runs." with "Import a video" (opens the drone page with the import panel) and one
   button per sample. Roles that cannot assign a drone see the same text and who to ask.
5. No satellite imagery. The Esri tile layer is removed from `SiteMap`, so no screen draws a place
   that was not measured; the grid origin of the web (`SITE_ORIGIN_LAT_LON`) is 0, 0.
6. The web reads the site configuration again when a drone starts or stops covering ground
   (`onCoverageChange`), so a derived zone appears at once on every screen.

## Left as is

* `VITE_BACKEND=mock` (the self contained proposal defence demo) keeps its scripted data. It is a
  separate build mode and is not the product.
* The photograph and caption on the sign in page are a historical record, not data.

## Tests

Backend `test_ops.py`: seed holds no venue data, a legacy venue is replaced and accounts are kept,
a zone is derived from footage and cleared on reset (the older tests build a fixed test venue in
`install_test_venue`). Web: `LiveEmptyState.test.tsx`, `siteGrid.test.ts`, footage panel tests.
