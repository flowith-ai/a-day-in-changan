# Walking

Each viewpoint is a panorama with depth, rendered with the light the film has at that moment. The page shows the panorama itself while you stand still. While you move, it places the two nearest panoramas back in space by their depth and blends between them.

```sh
python3 fetch.py city
.venv/bin/python walk/points.py                                          # where the viewpoints are
tools/bl.sh scene/panorama.py walk/points.json x 8192 24                 # x is the crossroads; "all" renders all 231
.venv/bin/python walk/develop.py out/walk out/faces                      # the grade of the film, six cube faces
.venv/bin/python walk/encode.py out/faces walk/page/n                    # images for the web
.venv/bin/python walk/pack.py                                            # graph, stops and map in data.json
python3 -m http.server -d walk/page 8000
```

A viewpoint that has not been rendered is left out, and its neighbours are joined. A single street is already enough to walk in.

The page plays the film from `walk/page/film/m.m3u8`. To make it, download the film and cut it into segments:

```sh
python3 fetch.py film && mkdir -p walk/page/film
ffmpeg -i film.mp4 -c:v libx264 -crf 21 -g 120 -keyint_min 120 -sc_threshold 0 -c:a aac -b:a 192k \
  -f hls -hls_time 4 -hls_playlist_type vod -hls_segment_type fmp4 walk/page/film/m.m3u8
```

| File | What it does |
| --- | --- |
| `page/main.js` | Film, stops, input, map, sound |
| `page/walk.js` | Drawing: panoramas at rest, depth meshes in motion |
| `page/sign.js` | The visitor's text on the banner, following its folds |
| `leaves.py` | Gives each clump of leaves one smooth depth, so tree crowns move as a whole (used by `encode.py`) |
| `points.py` | Places the viewpoints and keeps them clear of people |
