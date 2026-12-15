"""Assemble the self-contained page: template + core.js + app.js + embedded wasm, models and samples."""
import base64, re, csv, pathlib
root = pathlib.Path(__file__).resolve().parent.parent      # workbench/
lib = root.parent                                           # the library repo
b64 = lambda b: base64.b64encode(b).decode()
rd = lambda p: (root / p).read_bytes()

wasm = rd('build/libann.wasm')
digits = rd('assets/digits.nnb')
fashion = (lib / 'data/mnist-fashion.nnb').read_bytes()

# 200 Fashion-MNIST test samples (first 20 of each class): [label, 784 pixels] per sample
per, got, out = 20, [0] * 10, bytearray()
with open(lib / 'data/fashion-mnist_test.csv') as f:
    rdr = csv.reader(f); next(rdr)
    for row in rdr:
        c = int(row[0])
        if got[c] < per:
            got[c] += 1; out += bytes([c]) + bytes(int(v) for v in row[1:785])
        if sum(got) == per * 10: break

count = lambda p: sum(1 for _ in open(p, 'rb'))
srcs = [l.strip() for l in open(root / 'wasm/sources.txt') if l.strip() and not l.startswith('#')]
lines_c = sum(count(lib / n) for n in srcs)
shim_lines = count(root / 'wasm/libc.c') + count(root / 'wasm/showcase.c') + sum(count(root / f'wasm/shim/{n}') for n in ['stdio.h','stdlib.h','string.h','math.h','time.h','assert.h','alloca.h','ctype.h'])

core = re.sub(r'^export ', '', (root / 'src/core.js').read_text(), flags=re.M)
app = (root / 'src/app.js').read_text()
page = (root / 'src/page.html').read_text()
for k, v in {
    '__WASM_B64__': b64(wasm), '__DIGITS_B64__': b64(digits), '__FASHION_B64__': b64(fashion), '__FSAMPLES_B64__': b64(bytes(out)),
    '__LINES_C_NUM__': str(lines_c), '__LINES_C__': f'{lines_c:,}', '__SHIM_LINES__': str(shim_lines),
}.items():
    page = page.replace(k, v)
page = page.replace('__CORE__', core).replace('__APP__', app)

(root / 'build/page.html').write_text(page)                       # artifact content (skeleton is added at publish time)
standalone = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
              '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
              '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}'
              'body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}</style></head><body>'
              + page + '</body></html>')
(root / 'build/standalone.html').write_text(standalone)
print(f'page {len(page)/1e6:.2f} MB | wasm {len(wasm)} B | digits {len(digits)} B | fashion {len(fashion)} B | samples {sum(got)} | C lines {lines_c} | shim lines {shim_lines}')
