# Image & Tensor Watch

A watch window for in-memory images and tensors while debugging C++ and Python in VS Code,
modeled on Microsoft's [Image Watch](https://github.com/microsoft/image-watch) for Visual Studio.

![Four views: BGR, float with NaN/Inf and viridis colormap, NV12, 2-channel float](docs/grid.png)

- **Your own image types** through natvis, using the same scheme as Image Watch (`[type]`,
  `[channels]`, `[width]`, `[height]`, `[data]`, `[stride]`, `[planes]`, `[range]`), so existing
  Image Watch natvis files work unchanged — or through a small JSON descriptor that works with
  every debugger.
- **Element types** UINT8, INT8, UINT16, INT16, UINT32, INT32, INT64, FLOAT16, BFLOAT16, FLOAT32,
  FLOAT64; 1..N channels; BGR/RGB/BGRA/RGBA/RG/UV/YUV, NV12, YUY2, multi-plane images.
- **Tensors** (libtorch `at::Tensor` in C++, `torch.Tensor` in Python): any number of dimensions,
  shown as 2-D slices — step through a dimension with the mouse wheel, or see all slices of it as
  **tiles**; display range over the whole tensor. See [Tensors](#tensors).
- **Up to four views** side by side (1, 2 horizontal, 2 vertical, 2×2) with **linked viewports**
  (zoom, pan and cursor follow each other) as an option.
- **Pixel values drawn into the pixels** when zoomed in far enough; the status bar shows the
  value under the cursor, min/max, NaN/Inf counts.
- Display range: type range, auto (min/max) or custom; per-channel view; gray, jet, viridis,
  inferno and turbo colormaps for single channels; NaN shown in magenta.
- **Locals** of the current frame that are images are listed automatically, plus a persistent
  **watch list**; everything refreshes when the debugger stops or you select another frame.
- Image Watch expressions: `@mem(address, type, channels, width, height[, stride])` and the
  operators `@band`, `@abs`, `@diff`, `@scale`, `@thresh`, `@clamp`, `@norm8`, `@norm16`,
  `@fliph`, `@flipv` (nestable).
- Save a view as PNG; Ctrl+C copies the value under the cursor.

![Linked views zoomed in, pixel values and hover in both](docs/zoom.png)

## Debuggers

| Debugger | Type | Status |
|---|---|---|
| Microsoft C++ (MSVC, `cppvsdbg`) | C/C++ extension | tested end-to-end |
| CodeLLDB (`lldb`) | CodeLLDB extension | tested end-to-end |
| GDB / LLDB via MI (`cppdbg`) | C/C++ extension | uses the same DAP requests; not tested yet |
| `lldb-dap`, GDB's native DAP | | should work; not tested yet |
| Python (`debugpy`) | Python Debugger extension | torch tensors only; tested end-to-end |

The extension only uses standard Debug Adapter Protocol requests (`evaluate`, `variables`,
`scopes`, `readMemory`), so any adapter that implements `readMemory` can work.

## Install

```
npm ci
npm run build
npm run package        # -> image-tensor-watch-0.1.1.vsix
code --install-extension image-tensor-watch-0.1.1.vsix
```

Or open this folder in VS Code and press F5 ("Run Extension (demo workspace)", or the *torch* /
*torch_py* workspace for the libtorch and PyTorch samples). Each sample has its own
`.vscode/launch.json`; the torch ones assume torch in the conda env
`~/miniconda3/envs/yolo2` — adjust `LIBTORCH` in `samples/torch/.vscode/tasks.json`, the `PATH`
in its `launch.json`, and `python` in `samples/torch_py/.vscode/launch.json` to your install.

## Use

1. Start debugging; when the debugger stops, open **Image & Tensor Watch** — the bottom-panel tab,
   or *Image & Tensor Watch: Open Image & Tensor Watch* from the command palette for an editor-area panel.
2. Images among the locals appear under **Locals**. Add expressions under **Watch** with the input
   box, the *Add to Image & Tensor Watch* context-menu entry in the Variables/Watch views or the editor
   (selection or word under the cursor), or *Image & Tensor Watch: Add Watch Expression…*.
3. Click an item to show it in the active view (outlined), or drag it onto any view. Double-click
   a watch expression to edit it.
4. Mouse wheel zooms around the cursor, drag pans, double-click or `F` fits, `1` is 1:1, `+`/`-`
   zoom, Ctrl+C copies the hovered pixel. **Link views** keeps zoom, pan and cursor in sync.
5. Right-click an image for Copy Pixel Value, Copy Pixel Position and Value, Copy Image (as
   displayed, 8-bit PNG), Zoom to Fit, Zoom
   1:1 and Save as PNG; right-click a list item to copy its expression, add a local to the watch
   list or remove a watch.

## Tensors

![A 64-channel feature map stack as tiles, and slice 18 zoomed in with its values](docs/tensors.png)

**libtorch** (`at::Tensor`, `torch::Tensor`, `at::TensorBase`, also through pointers and
references) works with cppvsdbg and CodeLLDB without configuration: the extension reads the
`c10::TensorImpl` (sizes, strides, storage offset, dtype, data pointer) from the debug information
of your own program — libtorch's PDBs are not needed. Strided views (`permute`, `select`, `slice`,
`expand`) are fine. Only CPU tensors can be read; watch a `.cpu()` copy of CUDA tensors. dtypes:
uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, bool (shown as 0/1),
quantized ints (raw values).

**PyTorch** with the Python Debugger (`debugpy`): locals of type `Tensor`/`Parameter` are listed,
and any expression that yields a tensor can be watched (`x[0]`, `feat.permute(0, 2, 3, 1)`, CUDA
tensors too). There is no memory access from Python, so the tensor is copied once
(`detach().cpu().contiguous()`) and transferred through `evaluate` in 1 MB pieces: about 1 s for
16 MB.

![The same feature maps as a 3-D stack, and a CHW tensor with low values transparent](docs/tensors-3d.png)

**Viewing.** The last two dimensions are shown (Y, X); a last dimension of 3 or 4 after two larger
ones (`[H, W, 3]`) is shown as RGB(A) — the *channels last* checkbox switches that. Every other
dimension gets a slider above the image:

- mouse wheel over a slider, or **Shift+wheel** / **PageUp** / **PageDown** over the image, steps
  the active (outlined) dimension; the plain wheel over the image still zooms;
- **Tiles** shows every slice of the active dimension in a scrollable grid (wheel or drag scrolls,
  Ctrl+wheel or `+`/`-` sizes the tiles); click a tile to show that slice, Esc to go back;
- **3D** stacks the slices of the active dimension in depth, semi-transparent (*low values
  transparent* lets high activations show through); drag rotates, wheel zooms, Shift+wheel moves
  the highlighted slice, double-click resets the view, Esc goes back;
- *Auto* range is the min/max of the whole tensor, so slices are comparable; the status bar shows
  the full index of the element under the cursor, e.g. `[0, 3, 12, 15]`.

The whole tensor is read when it is shown (limit: `imageWatch.maxImageSizeMB`), slicing is then
instant. `@`-operators do not apply to tensors.

## Custom image types

### natvis (Image Watch scheme)

Give the type an `<Expand>` with these items; the extension reads them by name:

| Item | Value |
|---|---|
| `[type]` | `UINT8`, `INT8`, `UINT16`, `INT16`, `UINT32`, `INT32`, `FLOAT16`, `FLOAT32`, `FLOAT64` (also C names like `float`, OpenCV depth codes) |
| `[channels]` | a number, or `RGB`, `BGR`, `RGBA`, `BGRA`, `RG`, `UV`, `YUV`, `NV12`, `YUY2`. A plain 3 or 4 means BGR(A), like Image Watch (setting `imageWatch.defaultChannelOrder`) |
| `[width]`, `[height]` | size in pixels |
| `[data]` | pointer to the first pixel; for multi-plane images one pointer per plane separated by `,` `;` or `\|`, or a single pointer when planes follow each other |
| `[stride]` | bytes per row (one per plane, or one for all) |
| `[planes]` | optional, number of planes (channels are per plane) |
| `[range]` | optional display range `lo;hi` |

```xml
<Type Name="Image">
  <UIVisualizer ServiceId="{A452AFEA-3DF6-46BB-9177-C0B08F318025}" Id="1" />
  <Expand>
    <Synthetic Name="[type]" Condition="type == PixType::U8"><DisplayString>UINT8</DisplayString></Synthetic>
    <Synthetic Name="[type]" Condition="type == PixType::F32"><DisplayString>FLOAT32</DisplayString></Synthetic>
    <Item Name="[channels]">channels</Item>
    <Item Name="[width]">width</Item>
    <Item Name="[height]">height</Item>
    <Item Name="[data]">data</Item>
    <Item Name="[stride]">stride</Item>
  </Expand>
</Type>
```

Templates work as usual: `<Type Name="Tensor&lt;float,*&gt;">` binds the wildcard to `$T1`.
See [samples/demo/demo.natvis](samples/demo/demo.natvis) for more.

Natvis files are taken from the debug configuration's `visualizerFile`, from the
`imageWatch.natvisFiles` setting, and from all `*.natvis` files in the workspace
(`imageWatch.scanWorkspaceNatvis`).

**How they are evaluated.** If the debugger applies the natvis itself (cppvsdbg, cppdbg), the
extension reads the `[width]`… children it shows. Otherwise the extension interprets the natvis
on its own: bare names become members of the object, `this` a pointer to it, `$T1`… template
arguments, `Condition`s are honored and `{…}` in `DisplayString`s is expanded. That is what makes
natvis work with CodeLLDB — and with cppvsdbg for Image Watch's own natvis files, because **VS
Code's cppvsdbg ignores a natvis file that contains `<UIVisualizer>` elements** (observed with C/C++
extension 1.35). Simple expressions (member paths, arithmetic, comparisons, enum tests, casts) are
computed by the extension from member values, which keeps refreshes fast; anything else is sent
to the debugger.

### JSON descriptors (any debugger)

In `.vscode/imagewatch.json` (or the `imageWatch.types` setting). Expressions use the same natvis
semantics; literals (`"UINT16"`, `3`, `"RGB"`) need no evaluation.

```jsonc
{
  "types": [
    {
      "name": "Plane",               // natvis-style pattern, e.g. "MyImage<*>"
      "type": "UINT16",              // or an expression yielding a name / OpenCV depth code, or "$T1"
      "channels": 1,                 // number, format name or expression
      "width": "cols",
      "height": "rows",
      "stride": "pitch",             // default: width * channels * element size
      "strideUnit": "bytes",         // or "elements" / "pixels"
      "data": "buf",
      "condition": "buf != 0",       // optional
      "typeMap": { "32": "FLOAT32" } // optional raw value -> type name
    }
  ]
}
```

### Built in

`cv::Mat`, `cv::Mat_<T>`, `cv::Matx<T,m,n>`, `IplImage` and 2-D / 3-D C arrays (`float a[H][W]`,
`unsigned char a[H][W][3]`) work without any configuration (`imageWatch.builtinTypes`).
Pointers to image types are dereferenced.

### Expressions

| Expression | Meaning |
|---|---|
| `@mem(ptr, FLOAT32, 1, w, h[, strideBytes])` | raw memory (any argument may be an expression) |
| `@band(img, n)` | channel `n` |
| `@diff(a, b)` | `a - b` (float) |
| `@abs(img)`, `@scale(img, s)`, `@clamp(img, lo, hi)` | per value |
| `@thresh(img, t)` | 255 where value > t, else 0 |
| `@norm8(img)`, `@norm16(img)` | divide by 255 / 65535 |
| `@fliph(img)`, `@flipv(img)` | mirror |

## Settings

| Setting | Default | |
|---|---|---|
| `imageWatch.natvisFiles` | `[]` | extra natvis files / globs |
| `imageWatch.scanWorkspaceNatvis` | `true` | load all workspace `*.natvis` |
| `imageWatch.types` | `[]` | JSON descriptors |
| `imageWatch.builtinTypes` | `true` | cv::Mat, IplImage, C arrays |
| `imageWatch.locals.enabled` | `true` | list images among locals |
| `imageWatch.locals.probe` | `all` | also ask the debugger about locals of unknown struct types (finds natvis embedded in a PDB); `known` is cheaper |
| `imageWatch.maxImageSizeMB` | `512` | largest image read |
| `imageWatch.defaultChannelOrder` | `BGR` | meaning of a plain 3/4 `[channels]` |
| `imageWatch.readChunkKB` | `1024` | `readMemory` request size |

The *Image & Tensor Watch* output channel logs loaded natvis types, refresh timings and memory reads.

## Development

```
npm ci
npm run build          # dist/extension.js, dist/webview.js
npm test               # unit tests (node:test)
npm run test:e2e       # builds samples/demo with MSVC and debugs it in a real VS Code with cppvsdbg
node out/test/e2e/run.js lldb      # same with CodeLLDB
# libtorch (samples/torch; LIBTORCH = libtorch or pip torch dir, IW_TORCH_PATH = dirs of its DLLs):
set IW_WORKSPACE=torch& set IW_SUITE=torch& node out/test/e2e/run.js cppvsdbg|lldb
# Python (samples/torch_py; IW_PYTHON = python.exe with torch):
set IW_WORKSPACE=torch_py& set IW_SUITE=python& node out/test/e2e/run.js debugpy
# a sample's own launch.json configuration (build task, PATH, interpreter):
set IW_WORKSPACE=torch& set IW_SUITE=launch& set IW_LAUNCH=demo_torch (cppvsdbg)& set IW_SOURCE=demo_torch.cpp& set IW_EXPECT=chw& node out/test/e2e/run.js cppvsdbg
node test/harness/make.mjs && node test/harness/shoot.mjs   # webview screenshots from e2e data
node test/harness/menu-check.mjs   # context menu, webview side
node test/harness/tensor-check.mjs # tensor slicing and tiles, webview side (after the libtorch e2e)
```

The e2e runner uses the installed VS Code (`VSCODE_PATH` to override) and links the C/C++,
CodeLLDB and Python extensions from `~/.vscode/extensions` into a temporary extensions folder.
`IW_TRACE=1` logs every DAP request with its duration.

Layout: `src/core` is debugger- and VS Code-independent (resolver, natvis, expression rewriting
and local evaluation, packing, rendering, operators); `src/debug` talks DAP; `src/panel` holds the
controller and webview hosts; `webview/` is the UI.

## Limitations

- Only interleaved and simple planar layouts (plus NV12/YUY2); no YV12/IYUV yet.
- No D3D/GPU resources and no image files (`@file`) as in Image Watch.
- Tensors: CUDA memory cannot be read from C++; numpy arrays, complex, sparse and nested tensors
  are not supported; libtorch layouts older than ~1.10 are not recognized.
- Natvis `<Intrinsic>`, `<CustomListItems>` and view-specific items are not interpreted by the
  extension (they work when the debugger applies the natvis itself).

## License

[MIT](LICENSE)
