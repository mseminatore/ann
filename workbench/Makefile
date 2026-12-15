# libann workbench: the library compiled to WebAssembly, plus the showcase page.
# Needs: clang with the wasm32 target, wasm-ld, python3, node 18+.   (See README.md)
LIB_SRC := $(addprefix ../,$(shell grep -v '^\#' wasm/sources.txt)) $(wildcard ../*.h)

.PHONY: all wasm page test test-browser pages digits clean
all: page

wasm: build/libann.wasm
build/libann.wasm: wasm/build.sh wasm/sources.txt wasm/libc.c wasm/showcase.c $(wildcard wasm/shim/*.h wasm/shim/sys/*.h) $(LIB_SRC)
	bash wasm/build.sh

page: build/standalone.html
build/standalone.html: build/libann.wasm tools/build_page.py src/page.html src/core.js src/app.js assets/digits.nnb
	python3 tools/build_page.py

# Quick checks that need only node
test: build/libann.wasm
	node test/smoke.mjs
	node test/fashion_acc.mjs
	node test/checks.mjs

# Headless-browser checks (npm install first; set CHROMIUM_PATH to use an existing Chrome)
test-browser: page
	node test/lines.mjs
	node test/interact.mjs
	node test/tune_quick.mjs
	node test/gp_browser.mjs

# Publish: the repo's GitHub Pages site serves ../docs/index.html
pages: page
	cp build/standalone.html ../docs/index.html

# Retrain the digit model from scratch (needs numpy, scipy, scikit-learn, pillow)
digits:
	mkdir -p build
	python3 tools/make_digits_data.py
	node tools/train_digits.mjs h=64 act=2 lr=0.002 epochs=30 out=assets/digits.nnb

clean:
	rm -rf build
