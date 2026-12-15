"""Crop the raw screenshots in screens/ into the JPEGs the pages use (img/).

Run with any Python that has Pillow, for example the repo's own venv (make images):

    ../../.venv/bin/python tools/prepare_images.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parents[1]

# name: (screenshot in screens/, crop box in screenshot pixels, output width)
# Screenshots are 2880 px wide (1440 CSS px at 2x); the app's sidebar ends at x=600.
CROPS: dict[str, tuple[str, tuple[int, int, int, int], int]] = {
    # cover and the sample pages
    "cover-overview": ("01-overview", (0, 0, 2880, 1400), 1800),
    "video-page": ("09-video-page", (640, 240, 2760, 1010), 1600),
    "functions-detail": ("12-functions-detail-image_info", (640, 0, 2760, 3620), 1300),
    # p12 meet the app
    "light-overview": ("90-overview-light", (0, 0, 2880, 1400), 1600),
    "menu-text": ("02-nav-text", (849, 44, 1163, 308), 400),
    "menu-media": ("02-nav-media", (994, 44, 1250, 372), 400),
    "menu-browse": ("02-nav-browse", (1163, 44, 1419, 436), 400),
    "menu-tools": ("02-nav-tools", (1350, 44, 1620, 244), 400),
    "sidebar": ("01-sidebar", (0, 0, 600, 1000), 420),
    # p13 one spec, two front doors
    "run-live": ("20-run-text-stats-live", (0, 0, 1960, 1288), 1000),
    "form-fineweb-sample": (
        "03-fineweb-step1-fineweb-sample-form",
        (0, 0, 1000, 314),
        700,
    ),
    # p14 anatomy
    "anatomy-fineweb": ("03-fineweb-page", (600, 0, 2880, 3780), 1000),
    # p15 fineweb
    "fineweb-status": ("03-fineweb-page", (640, 240, 2760, 1260), 1440),
    # p16 products
    "products-embed": ("04-products-step2-embed-products", (0, 0, 1960, 1364), 1000),
    "products-rows": ("04-products-page", (640, 2365, 2760, 3056), 1440),
    # p17, p18 openai
    "openai-status": ("05-openai-page", (640, 240, 2760, 1800), 1440),
    "openai-bulk-embed": (
        "05-openai-step7-openai-bulk-embed",
        (0, 0, 1960, 1482),
        1000,
    ),
    # p19 images
    "images-status": ("06-images-page", (640, 770, 2760, 1160), 1440),
    "images-gallery": ("10b-images-gallery", (640, 1170, 2760, 3090), 900),
    # p20 pdfs
    "pdfs-status": ("07-pdfs-page", (640, 630, 2760, 890), 1440),
    "pdfs-rows": ("07-pdfs-page", (640, 2165, 2760, 2670), 1440),
    "pdfs-chunk-form": ("07-pdfs-step2-chunk-pdfs", (0, 0, 1960, 948), 1000),
    # p21 audio
    "audio-status": ("08-audio-page", (640, 715, 2760, 1040), 1440),
    "audio-row": ("10c-audio-row-detail", (640, 960, 2760, 2040), 1440),
    # p23 debugging
    "jobs-failed-detail": ("11-jobs-failed-detail", (640, 1480, 2760, 2830), 1000),
    # p25, p26 tables
    "tables-images": ("10b-images", (640, 240, 2760, 2050), 1440),
    "tables-schema": ("10b-images-schema", (640, 900, 2760, 1870), 900),
    "row-detail": ("10b-images-row-detail", (640, 1990, 2760, 4130), 900),
    "row-neighbours": ("10b-images-neighbours", (640, 3950, 2760, 5710), 900),
    # p27 jobs
    "jobs-list": ("11-jobs", (640, 240, 2760, 1480), 1440),
    "jobs-detail": ("11-jobs-detail", (640, 1420, 2760, 2880), 1000),
    # p29 stats
    "stats-list": ("14-stats", (640, 240, 2760, 1550), 1440),
    "stats-detail": ("14-stats-detail-images", (640, 1350, 2760, 3070), 1000),
    "stats-cli": ("14-stats-cli", (0, 0, 1960, 2358), 900),
    # p30 runs, cleanup, delete table
    "runs": ("13-runs", (640, 240, 2760, 1700), 900),
    "cleanup": ("15-cleanup", (640, 240, 2760, 1610), 900),
    "delete-table": ("16-delete-table", (640, 240, 2760, 820), 900),
}


def main() -> None:
    out = HERE / "img"
    out.mkdir(exist_ok=True)
    for name, (shot, box, width) in CROPS.items():
        im = Image.open(HERE / "screens" / f"{shot}.png").convert("RGB").crop(box)
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im.save(out / f"{name}.jpg", quality=86, optimize=True, progressive=True)
        print(f"img/{name}.jpg  {im.width}x{im.height}")


if __name__ == "__main__":
    main()
