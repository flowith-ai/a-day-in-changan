# A Day in Tang Chang'an

[Chinese edition of this guide](README.zh-CN.md) · [Walk through the city](https://a-day-in-changan.pages.dev/?lang=en) · [Watch the film](https://github.com/flowith-ai/a-day-in-changan/releases/download/v1.0.0/a-day-in-changan.mp4) · [Open it on Flowith](https://flowith.io/community/a-day-in-changan)

![The whole of Chang'an at dawn, seen from the northwest](docs/dawn.jpg)

**One shot · 84 square kilometres · 238,786 buildings · 4,023 people and animals · built in code, rendered in Blender on one computer**

Around the year 750, Chang'an was very likely the largest city in the world. Its wooden houses are gone. What remains is a street plan in the ground, measured by archaeologists in the 1950s and 60s, and what the people who lived there wrote down.

This project puts the city back at full size. The film is a single flight from first light to dusk: over the walls as the dawn drums open the gates, down into the West Market at three in the afternoon, and up again as the last drumbeats close them. Then the city stays open, and you can walk in it.

| The wards | The West Market | Dusk |
| --- | --- | --- |
| ![Rows of wards beside a tree-lined avenue](docs/wards.jpg) | ![A street in the West Market](docs/street.jpg) | ![The city at dusk](docs/dusk.jpg) |

## Walk in

**[Open the city](https://a-day-in-changan.pages.dev/?lang=en)**

Play the film and stop it anywhere. The camera comes to rest, and you are standing there. Look around, fly from ward to ward, or walk down the market street past the camels and the flatbread ovens. Write a name and it hangs on a shop banner, folds and all.

It runs in a browser, on a phone too. Nothing to install.

## Open it on Flowith

**[Open the project on Flowith](https://flowith.io/community/a-day-in-changan)**

Flowith keeps the agent, the models, the project files and the compute on one canvas. This project was made of many small jobs of very different kinds: reading excavation reports, writing geometry, cutting sound, checking thousands of frames. On one canvas they stay next to each other, several agents can work at once, and each job can use the model that suits it. The film, the city plan, the evidence and the source are all there. Ask about anything you see, or say what you want to build next.

## Render it

You need [Blender 5.3](https://www.blender.org/download/), Python 3.9 or newer, FFmpeg, about 12 GB of disk and 32 GB of memory. The film was rendered on an Apple M5 Max.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3 fetch.py city
tools/bl.sh scene/film.py still 2440 960 64 live=data/crowd.npz sun=route skyaz=246
.venv/bin/python tools/still.py still 2440
```

The second to last line renders frame 2440, the crossroads in the afternoon. The last one develops it like a photograph and saves `out/still_02440.jpg`. Loading the city takes one to two minutes. After that a full HD frame took nine seconds on average.

The whole film is three overlapping passes, one for each sky, developed together:

```sh
tools/bl.sh scene/film.py ga 0-647 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=94 sky=qwantani_sunrise_puresky cloud=0
tools/bl.sh scene/film.py gb 568-3602 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=246 hook=patch
tools/bl.sh scene/film.py gc 3523-4159 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=266 sky=kloppenheim_06_puresky cloud=0
.venv/bin/python tools/develop.py
```

Every pass picks up where it stopped. The light, haze and exposure are decided after rendering, so you can turn afternoon into evening in [tools/grade.py](tools/grade.py) without rendering again.

To take a panorama from any place in the city, add a point to [walk/points.json](walk/points.json) and run [scene/panorama.py](scene/panorama.py).

## How the city works

| Part | What it does |
| --- | --- |
| [City plan](city/plan.py) | Walls, wards, gates, palaces and markets in metres, from the survey published in 1978. [plan.json](city/plan.json) is plain data and useful on its own. Here is the [map](docs/plan.png). |
| [Layout](scene/city.py) | Turns the plan into 238,786 buildings, 717,650 wall segments and 155,065 trees, placed by the rules Tang writers describe. |
| [Buildings](lib/arch.py) | Tang shops, halls and towers from columns, brackets and tiles, generated as geometry. |
| [West Market](scene/market.py) | The northeast crossroads at walking distance: ruts, ditches, stalls, goods, awnings. |
| [People](lib/kit_people.py) | Nineteen people. Their clothes are cut flat like Tang garments, then draped and simulated on moving bodies. |
| [Animals](lib/kit_animals.py) | Bactrian camels, oxen and donkeys with loads, harness and grown fur. |
| [Crowd](scene/flow.py) | Everyone's path for the whole film, solved at once. It keeps feet from sliding, people from walking through each other, and anyone from appearing on screen. |
| [Camera](scene/route.py) | One path from the sky to eye level and back. |
| [Light](tools/grade.py) | Sun, sky and haze are rendered apart and joined as a photograph. Dawn, day and dusk are one continuous exposure. |
| [Sound](sound/mix.py) | Field recordings placed in the scene. The echo of the drums is calculated from the walls of the city. |
| [Walking](walk/) | Panoramas with depth, and a page that moves between them in [three.js](https://threejs.org/). |

Objects and materials inside the Blender files have Chinese names, because the code looks them up by name. [Here is a glossary](docs/scene-names.md).

Reuse only what you need. The street plan, the building generator, the cloth solver and the crowd planner each work without the rest.

## What is documented and what is inferred

The overall size of the city, the widths of the avenues, the two markets, their streets, ditches and shops follow published excavations. Roof shapes, shop fronts, storey heights, who stood where, and the tone of the drums are inferred. So is the number of buildings, which comes from filling the wards.

[The evidence page](docs/evidence.md) goes through it item by item, with sources. If you know better, please open an issue. Corrections from people who study the period are the most useful thing you can give this project.

The closing titles of the film are not part of this repository.

## Rights

The [MIT license](LICENSE) covers the software. The city data and our own models are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The film and its sound have separate terms. Please keep the [credits and source links](CREDITS.md) with the work.
