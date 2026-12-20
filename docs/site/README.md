# LanceDB Functions, by example

The sources of the docs site for this repo. Part one explains LanceDB
Functions from the Enterprise 1.16.1 docs. Parts two and three walk through the
Streamlit app a page per screen, and part four is reference: the command line,
configuration, troubleshooting, every step's options and a glossary.

```bash
make -C docs/site          # build into build/site/ and check it
make -C docs/site serve    # then open http://localhost:8600
```

The site is published to GitHub Pages by `.github/workflows/docs.yml` on every
push to `main` that touches it. Pull requests build and check it, and attach the
built site to the run as an artifact.

## Publishing

The repo is public, and so is the site at
<https://lancedb.github.io/feature-engineering-examples/>. Before the first
deploy, someone with admin rights sets **Settings > Pages > Source** to
*GitHub Actions*.

## What the build needs

- The repo's own environment (`uv sync --group dev` at the repo root).
  `tools/build.py` runs it to read the step spec, the console scripts and the
  package versions, and stops if the counts in `book.yaml` disagree with them.
- `uv` and Google Chrome, only for retaking screenshots (`make screens`).

The pages load their fonts from Google Fonts.

## Layout

```
docs/site/
├── README.md              this file
├── Makefile               all · site · check · serve · images · screens · runs · clean
├── book.yaml              pages in order (key, file, title, blurb, part, app menus), the
│                          counts the pages quote, the menus, the docs pages, the tool lines
├── glossary.yaml          the glossary: definition, source tag, page key
├── book.css               the pages' design: type, colours, cards, tables, diagrams
├── site.css, site.js      the web frame: top bar, sidebar, page scaling, previous/next,
│                          and the one-column phone layout
├── pages/                 one HTML fragment per page
├── assets/                LanceDB logo and mark (SVG)
├── img/                   cropped screenshots the pages use
└── tools/
    ├── build.py           fragments, generated tables and links -> build/site/
    ├── check.py           the checks below
    ├── capture.py         screenshots the running app, view-only, with hosts and keys masked
    ├── app_runs.py        the three runs the pages show, started from the app's own buttons
    └── prepare_images.py  crops screens/ into img/ (the crop table is at the top)
```

Each page is a fragment laid out at 816 px, the width of the original print
design. `site.js` scales it to the window. `build.py` writes one HTML file per
`book.yaml` entry (`27-jobs.html` becomes `jobs.html`) and fills the tokens the
fragments use: `{{p:p27}}` becomes a link to that page with its title as the
text, and `{{n:steps}}` a count from `book.yaml`. The step matrix, the step
cards, the command list and the versions table are generated from the step
spec.

On a phone (below 700 px) scaling the whole sheet down would leave body text at
about 4 px. There `site.js` keeps the zoom at 1.2-1.45 and narrows the sheet
instead, and the phone block at the end of `site.css` reflows it into one
column: grids stack, the step matrix and wide tables scroll sideways, tables of
up to four columns become one card per row (`site.js` copies the column
headings onto the cells), and the "Where things run" diagram runs top to
bottom. Tablets and desktops keep the print layout, scaled.

Tapping a screenshot opens it in a viewer (`site.js`, styled in `site.css`)
with its numbered pins. Phones open it at the image's own size, the app at 1x,
to pan and pinch; wider windows open it fitted, and a click shows it at its own
size. Back, Escape, the close button or a tap outside the image closes it.

## Checks

`make check` runs `tools/check.py` on the built site. It fails on:

1. a page `book.yaml` lists that was not built;
2. a word or construction from the writing rules' banned list, or an unfilled
   `{{token}}`;
3. anything that looks like an endpoint, bucket, key or job owner, in the text
   or in an attribute;
4. a link to a missing page or anchor, or a missing image or stylesheet.

## Screenshots

`make screens` drives Chrome at 1440 px wide and 2x pixels against a running
app (`BASE=http://localhost:8502 make screens` for an app on another port). It
only looks: it opens pages, switches tabs, picks from select boxes, selects grid
rows and asks for nearest neighbours, and it refuses to click Run, Stop, Cancel
job, Drop version, Cleanup, Delete and the rest. Before each shot it rewrites
the cluster hostname, S3 paths and job owners in the page's text, and it
refuses to shoot if anything unmasked is left.

`make runs` is the exception. It clicks three buttons: Run on FineWeb-Edu's
"3 - Text stats" tab, Run in the Stats page's `uv run stats` expander, and Dry
run on Cleanup. The first registers a Function and fills a column on the
cluster.

Most pages need data on the cluster: an example page with no tables shows only
its forms. Run the examples' steps first (the repo README's runbooks), then
`make runs screens images`, and look at every crop in `img/`. The crop boxes in
`tools/prepare_images.py` are in screenshot pixels and need adjusting when the
app's layout changes. The raw screenshots in `screens/` are not committed.

## Editorial choices

- The audience is engineers who will run the examples. The pages name no
  hostnames, buckets or internal projects; screens show
  `<your-cluster-endpoint>` and `s3://<bucket>/…`.
- The OpenAI pages describe the steps and quote the README's run records.
  Building the site spends nothing on OpenAI and writes no Secret.
- The video on the demo cluster shows an identifiable person whose rights are
  unknown, so the site shows no video frames. The row-detail page uses the
  Images example, and the Video page shows its status, SQL and a diagram.
- The docs disagree with themselves in places: whether auto refresh is on by
  default, whether Python `add_columns` takes `gpu_class`, the default error
  policy across releases, the scope of a Secret. Part one states only what one
  page settles.
