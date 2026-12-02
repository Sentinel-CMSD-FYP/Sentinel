# Real drone footage: the four videos

The four videos in `drone-footage-videos/` (next to the repository, not in git) are the real
footage the product is validated on (decision 0035). They are ingested as the clips `real01` to
`real04` in `data/samples/` (not in git) and appear first in the site's footage library.

| clip | file | size | frame rate | length | split | what it shows |
|---|---|---|---|---|---|---|
| real01 | 01_slightly-dense-crowd-footage-elevating-camera.mp4 | 1920 x 1080 | 23.98 | 77.5 s | development | a spread out crowd, the drone climbs |
| real02 | 02_dense-crowd -footage-hilly-area_fast-moving-drone.mp4 | 3840 x 2026 | 23.98 | 31.0 s | development | a packed festival street on hilly ground, a fast drone |
| real03 | 03_dense-crowd-footage-in-an-event.mp4 | 3840 x 2160 | 29.97 | 9.0 s | held out | the start area of a running event, a slow pan |
| real04 | 04_Narrow-street-crowd-footage_static-drone.mp4 | 1080 x 1920 | 59.94 | 21.7 s | held out | a packed narrow market street, a static drone, portrait |

What is not known: the source, author, licence and camera (drone model, altitude, field of view)
of each video. Ahmar collected them; until those facts are written here, the videos are used for
validation only and are not redistributed or shown outside the project team. Without a stated
camera, the ground scale is measured from the people and vehicles in each video (decision 0035
section 11) instead of being assumed.

Labels: 32 crops (8 per clip) counted by Claude by eye, single annotator, rough
(`eval/labels/real_footage/`). They support a count error, not an F1. Held out clips are scored
once per frozen configuration (`eval/labels/real_footage/held_out_scored.json`).
