# libann workbench

An interactive showcase of libann. The library's own C sources are compiled to WebAssembly with plain clang
(no Emscripten) and driven from one self-contained HTML page: nothing is sent anywhere, and every network on the
page is trained and run by the C code.

The live page is served by GitHub Pages from `docs/index.html` in this repository.

| Tab | What it shows |
|---|---|
| Learn live | 2D classification with tap-to-add points; the decision boundary updates as `ann_train_step` runs |
| Draw a digit | A 64-64-10 network reads your drawing; tell it the right digit and it fine-tunes on the spot |
| Optimizer race | SGD, Momentum, AdaGrad, RMSProp and Adam on the same network and data |
| Hypertuning | Grid, random, Bayesian and TPE search in background workers, with a landscape heat map and a look inside the Bayesian search's Gaussian process |
| Fashion | The repo's pre-trained `mnist-fashion.nnb` (86.98% on the full test set), with a sketch pad |

## Build

Needs clang with the `wasm32` target, `wasm-ld` (Debian/Ubuntu: `apt install clang lld`), python3 and node 18+.

    cd workbench
    make page          # build/libann.wasm, then build/standalone.html
    make test          # node-only checks (library behaviour in the WebAssembly build)
    make pages         # copy the page to ../docs/index.html for GitHub Pages

Browser checks use Playwright:

    npm install
    npx playwright install chromium     # or: export CHROMIUM_PATH=/path/to/chrome
    make test-browser

The build compiles the library files listed in `wasm/sources.txt` straight from the repository root, so the page
always reflects the current sources. After adding a library source file that the page needs, add it to that list.

## Layout

    wasm/        build.sh, sources.txt, and the freestanding C support the library needs in a browser:
                 libc.c + shim/ (allocator, in-memory files, printf/scanf, PRNG), showcase.c (glue exported to JS)
    src/         page.html (template), core.js (datasets + wasm host + Net wrapper), app.js (all the UI)
    tools/       build_page.py (assembles the single HTML file), digit training scripts
    assets/      digits.nnb, the digit model trained with libann (regenerate with `make digits`)
    test/        node and headless-browser checks (test/fixtures holds the held-out digits)

## Notes for changing things

* `libc.c` provides only what the library needs. If a library change pulls in a new C function, the link or compile
  step fails with an undeclared or undefined symbol; add it to `wasm/shim/` and `wasm/libc.c`.
  Math functions (exp, log, pow, tanh, sin, cos) are imported from JavaScript.
* The module is built with `ANN_NO_THREADS`; the page gets its parallelism from Web Workers (one module copy each).
* `showcase.c` holds two pieces of glue: `showcase_tune` runs one of the library's four searches over a learning-rate by
  batch-size space and reports each trial through the progress callback, and `showcase_gp` replays the Bayesian search's
  Gaussian process (the library's own `gp_fit_hyperparams`, `gp_predict` and `gp_expected_improvement`) for the model view.
  `test/gp_browser.mjs` checks that output against an independent JavaScript implementation.
* The figures quoted on the page (Fashion accuracy, the share of later trials each search lands in the good region) are
  measured, not asserted. `test/tune_probe.mjs` re-measures the search comparison; update the note in `src/page.html` if the
  library's search behaviour changes.
