# Build the docs site from this folder:  make        (from the repo root: make -C docs/site)
# The repo supplies the counts and the step spec (checked by tools/build.py) and,
# for screenshots, the running app.
REPO ?= $(abspath $(CURDIR)/../..)
# Where the running app answers, for `make screens` and `make runs`.
BASE ?= http://localhost:8501
# Where `make serve` shows the built site.
PORT ?= 8600
PY   := $(REPO)/.venv/bin/python -I
PW   := uv run --no-project --with playwright==1.64.0 python
SITE := build/site

.PHONY: all site check serve images screens runs clean

all: site check

site:              ## book.yaml + glossary.yaml + pages/ + img/ -> build/site/
	FE_REPO=$(REPO) $(PY) tools/build.py --out $(SITE)

check:             ## wording, leaks, links and images in the built site
	$(PY) tools/check.py $(SITE)

serve: site        ## the site at http://localhost:$(PORT)
	$(PY) -m http.server $(PORT) --bind 127.0.0.1 -d $(SITE)

images:            ## crop screens/ into img/
	$(PY) tools/prepare_images.py

screens:           ## needs the app running: cd $(REPO) && uv run app
	$(PW) tools/capture.py --out screens --base $(BASE)

runs:              ## the three app runs the pages show (they start work on the cluster)
	$(PW) tools/app_runs.py --out screens --base $(BASE) --which text-stats
	$(PW) tools/app_runs.py --out screens --base $(BASE) --which stats
	$(PW) tools/app_runs.py --out screens --base $(BASE) --which dry-run

clean:
	rm -rf build
