# model-terrarium website

One static page, built from `site/src/` into `site/public/`.

## Build and look at it locally

```bash
python3 site/build.py                          # fills in the trace and proof from docs/media/data/, copies pictures
python3 -m http.server -d site/public 8000     # then open http://localhost:8000
```

## What's in it

- `src/index.html`, `src/style.css`: the page. No scripts, no trackers, no third-party requests.
- `build.py`: writes `public/index.html` with the "One answer, traced" span waterfall and the proof table generated
  from `docs/media/data/eiffel-trace.json`, so the numbers on the page are the run's numbers.
- `public/media/explainer.mp4` (720p, 3.5 MB) and `poster.jpg`: the narrated explainer, drawn and voiced for this
  project by `docs/media/video/model_terrarium_video.py` ([how to render](../docs/media/README.md)).
- `public/media/*.png`, `architecture.svg`, `architecture-phone.svg`: copied from `docs/media/` by the build.
- `public/fonts/`: Archivo, Source Serif 4 and IBM Plex Mono, self-hosted, under the SIL Open Font License
  (licences alongside). The same type family as prodproxy's site, with model-terrarium's own colours.

The "Explore GPT-2" section links to the interactive explorers on niranjan-ingale.web.app; those pages go live with
that site.

## Publish (when it's time)

GitHub Pages can serve `site/public` (copy it into `docs/` or use a Pages workflow), or Firebase Hosting with
`site/public` as the public directory.

## Live site

GitHub Pages serves the `gh-pages` branch at https://ingaleniranjan365.github.io/model-terrarium/. To update it, copy
`site/public/` (plus an empty `.nojekyll`) to that branch's root and push.
