# Weidr - Advanced Visual Media Handler

Media workflow application for browsing, comparing, analyzing, and transforming visual files at scale.
Combines embedding-driven search/classification with batch file actions, format conversion, and tool integrations for practical library curation.

---

## Usage

Clone this repository and ensure Python 3 and the required packages are installed from requirements.txt. Optionally, run `pip install -r requirements-optional.txt` for platform-specific extras (e.g. keychain integration, EXIF tools). Note: some dependencies in requirements.txt (e.g. **torch**) may need to be installed from the provider’s site (e.g. [pytorch.org](https://pytorch.org)) for GPU support specific to your system.

Two native libraries are not installed by that pip command. If either is missing, Weidr still starts and shows a warning toast. From the activated environment, install both and restart:

```bash
python scripts/install_native_extras.py
```

On Windows, `install_native_extras.bat` does the same thing. `--check` only reports what is missing. The script installs Cairo with conda on Windows (into the active environment), Homebrew on macOS, or the distro package on Linux. It installs VLC with winget, Homebrew, or the distro package. Windows may ask for administrator approval for VLC.

- **Cairo**, for SVG conversion. The toast says "SVG conversion is unavailable because the Cairo library was not found." `cairosvg` is already listed in requirements.txt; it loads the Cairo shared library when it is imported. The media-type window (`Ctrl+V`) shows the same install hint and leaves SVG disabled until the library is found. On Windows, conda-forge Cairo also installs a newer ICU, and a defaults-channel GLib can replace gettext's `intl-8.dll` with a copy Cairo cannot load. Weidr loads the Windows ICU before Qt and the packaged gettext library before Cairo, so that clash does not have to be fixed by hand. Leave the conda package cache in place; the gettext DLL is loaded from there.

- **VLC**, for video and audio playback. The toast says "Video playback is unavailable because VLC was not found." A built executable needs VLC too: libVLC is not bundled. The script installs it from the [VideoLAN](https://www.videolan.org) package.

Run `app_qt.py` to start the PySide6 (Qt) UI. For more details, see [USAGE.md](https://www.github.com/tomhallmain/Weidr/blob/master/USAGE.md).

### Driving the app without the UI

The core packages (`src/Weidr/compare/`, `src/Weidr/files/`, `src/Weidr/image/`) contain no Qt imports, so a script or automated agent can import them directly and run comparisons, browse and navigate a directory, mark/move/delete files, run directory-wide conversions, and build and run classifier pipelines — with no window open and no `QApplication`. `src/utils/headless_app_actions.py` supplies the Qt-free stand-in for the UI callbacks the core expects. This is a library-level capability, not a command endpoint.

Weidr also has a persistent, no-UI entry point (`app_headless.py`) and an MCP server (`extensions/mcp_server.py`) for driving either it or a live `app_qt.py` window from an external agent. The server needs the optional `mcp` package and stays off until `mcp_server_port` is set in `configs/config.json` (in Weidr's data directory, below), or `--port` is passed to the headless entry point (`python app_headless.py --base-dir <dir> --port <port>`). It binds to loopback addresses only.

Start from `scripts/agent_headless_demo.py`, which is both the worked example and the reference:

```bash
python scripts/agent_headless_demo.py --api    # the calls, their arguments, and the traps
python scripts/agent_headless_demo.py          # run every demo end to end
python scripts/agent_headless_demo.py --list   # or pick one with --only NAME
```

It runs against a throwaway directory of generated images with the app cache redirected into it, so it never touches your media or saved pipelines. The `--api` output is written to be handed to an agent as its instructions.

### Building an executable

`python build_exe.py` compiles `app_qt.py` with [Nuitka](https://nuitka.net) into a single executable, `dist/Weidr` (`dist\Weidr.exe` on Windows). `--with-headless` also compiles `app_headless.py` into `dist/WeidrHeadless`, which takes the same arguments as `python app_headless.py` and has no Qt; it is a second full compile. Running from source (`python app_qt.py`, `start_qt.bat`) is unaffected.

The first start of each build unpacks it to `unpacked/weidr-<build time>` in the Weidr data folder (`%APPDATA%\Weidr` on Windows, `~/.local/share/Weidr` elsewhere). This takes a while and several GB; later starts reuse the folder. Each start removes the folders of older builds that are not running.

Requirements:
- A C compiler: on Windows, Visual Studio Build Tools (or Nuitka downloads MinGW itself); on macOS, the Xcode Command Line Tools; on Linux, gcc.
- Disk space for the build environment and output: the ML stack (torch, TensorFlow, transformers, ...) makes both several GB.
- Time: compiling this dependency tree takes a long time.
- Memory: the last step of each compile compresses the payload, with one compression thread per Nuitka job. Before it starts, the build estimates how much memory that needs and, if less is free, waits until it is (close other programs, or press Enter to go ahead). `--min-free-memory=<GiB>` sets the amount, and 0 turns the wait off. `--jobs=N` uses fewer threads, which needs less memory but also makes the C compile slower. The wait needs [app-release](https://github.com/tomhallmain/release-tools) installed, which ships the plugin that does it; without it the build warns and does not wait.

The script installs `requirements-build.txt` into its own `.venv-build`, so nothing from your active environment is bundled. pip installs the CPU build of torch there on Windows; for CUDA torch, install it into `.venv-build` from [pytorch.org](https://pytorch.org) first, or pass `--current-env` to build with the running interpreter. Other arguments are passed to Nuitka. Nuitka does not cross-compile: build on each target OS. Each executable built ends with its `--smoke-test`, which loads the configuration, translations, image plugins and compare modules without opening a window or starting a server.

Post-quantum (OQS) encryption is left out by default. `python build_exe.py --with-oqs` includes it: it installs liboqs-python into `.venv-build` and bundles the liboqs library (liboqs-python builds liboqs on first use when none is installed, which needs git, CMake and a C compiler; or set `OQS_INSTALL_PATH` to an existing install). If your encryption keys were created with OQS, which happens whenever liboqs-python was installed when you first ran Weidr, a build without it cannot read your encrypted data: it starts with an empty cache, leaves the encrypted files untouched, saves to `app_info_cache.no_oqs.json` instead, and refuses password-protected actions.

Each build records its environment in `build/nuitka/`: `build-requirements.lock.txt` (the build venv's `pip freeze`) and `build_info.json` (version, build id, package versions, and this checkout's commit and uncommitted changes), which is bundled. Each step's duration is logged, to the console and to `build/logs/build_exe-<build id>.log`. To repeat a known good build, delete `.venv-build` and run `python build_exe.py --lock=<saved lock file>`. The executable logs its build at startup, and warns with a toast when the checkout it was built from has changed since. The version comes from the `VERSION` file at the repo root.

Releasing is `app-release <checkout>`, a separate tool (installed with pipx) that rebuilds the executables behind the checkout, stages them in `dist/release/v<version>/` and publishes them as a GitHub release; see the [release-tools README](https://github.com/tomhallmain/release-tools) for its options.

Not included in the build, as when running from source:
- Cairo: SVG conversion needs the Cairo shared library. Run `python scripts/install_native_extras.py` from the checkout. It is not bundled.
- libVLC: the same script installs VLC for video playback.
- GIMP, diff-pdf, Teikr and other external programs.
- Model weights: downloaded to the Hugging Face cache on first use.
- `requirements-optional.txt` packages (OCR, PEEK), except the MCP server's `mcp`, which is included; post-quantum encryption only with `--with-oqs`.

Weidr keeps its configuration, caches and logs in its data directory, both when run from source and as an executable: `%APPDATA%\Weidr` on Windows, `~/.local/share/Weidr` elsewhere (macOS included). Native crashes are recorded in `logs/weidr_faults.log` there. Running from source moves files that earlier versions kept in the checkout (`configs/config.json` and any other user configs in `configs/`, `app_info_cache.enc` with its backups, `classifier_prediction_cache.enc`, `file_paths.json`, `assets/pipelines/`) into that directory at the same relative paths, and the compare cache for windows without a base directory from `~/.weidr/compare_cache_no_dir` (the executable does this too). A file already there is replaced, unless the old copy was modified more recently: then both stay where they are and the log says so. Folders are merged file by file the same way. No backup of a replaced file is kept. Run from source once before the first start of an executable to bring your setup over; the executable cannot see the checkout, and on its first start without a configuration it creates `configs/config.json` from the example config.

---

## Media Browser

The UI can be used as a media file browser. The following features are available that your OS default photo viewer application may not have:
<details>
<summary>View Features</summary>
<ul>
    <li>Auto-resize images to fill the screen</li>
    <li>Auto-refresh directory files</li>
    <li>Slideshow (customizable)</li>
    <li>Optionally play and compare video files and other media - typically will use the first image found for the comparison.</li>
    <li>Go to file by string search or by index (1-based), or to a page of the displayed PDF/ePub</li>
    <li>PDFs and ePubs reopen at the page last viewed</li>
    <li>Mark groups of files to enable quick transitions and comparisons</li>
    <li>Mark favorite media and access them quickly via the Favorites window</li>
    <li>Save reusable embedding vectors ("search seeds") from a supergroup or single file, independent of the source media, via the Embedding Seed Library</li>
    <li>Move, copy, and delete marked file groups without overwriting system clipboard</li>
    <li>Intercept marked-file transfers with ordered rules that block a move or transform the file on its way out (first match wins)</li>
    <li>Revert and modify historical file action changes</li>
    <li>Quickly find directories via recent directory picker window</li>
    <li>Stores session info about seen directories (useful for directories with many media files)</li>
    <li>Browse a list of files from a CSV, TSV or JSON file in place of a directory, with each file's row shown in the media details window (see <a href="#file-lists">File Lists</a>)</li>
    <li><a href="https://github.com/tomhallmain/Teikr" target="_blank">Teikr</a> integration for image generation</li>
    <li><a href="https://github.com/tomhallmain/refacdir" target="_blank">refacdir</a> intgration for file operations</li>
    <li>Find related images and prompts from embedded Stable Diffusion workflows</li>
    <li>Sort files by related images and prompts</li>
    <li>View raw image metadata</li>
    <li>Content filtering of images and videos based on their text encoding similarity (automatically hide, move to dir, delete etc)</li>
    <li>Search and install image classifier models from Hugging Face directly in-app</li>
    <li>Create PDFs from marked files with customizable quality and compression options</li>
    <li>Password protection system for sensitive operations with configurable session timeouts</li>
    <li>Extract text using OCR from images</li>
    <li>Chat with a local LLM (Basalt, Ollama, llama.cpp, LM Studio, vLLM), or a paid hosted one through an OpenAI-compatible API, about the current image, video or PDF (see <a href="USAGE.md#llm-features">LLM Features</a>)</li>
    <li>Set custom title bar colors for specific directories</li>
    <li>In-window media playback controls (timeline and play/pause) for video and animated GIF files</li>
    <li>Edit the current video into a new sibling file: strip audio, drop container metadata, cut at the playback position, or silence an audio range</li>
    <li>Convert or resize a whole directory at once: images to JPG, SVG to PNG, scale to a target pixel area, or copy videos without metadata</li>
    <li>Apply custom aspect ratio settings to image display</li>
    <li>Capture screenshots from time-based media with a keyboard shortcut and configurable save directory</li>
    <li>Interactively crop images, animated GIFs, SVGs, PDFs, and videos</li>
    <li><a href="https://github.com/vslavik/diff-pdf" target="_blank">diff-pdf</a> integration for creating visual diffs from two files (including non-PDF)</li>
</ul>
</details>

For image files, zoom and drag functionality is available in both browsing mode as well as when viewing grouped media after a comparison has been run.

Note that depending on your configuration, videos, GIFs, PDFs, SVGs, and HTML may be disabled; use the file-type configuration window (`Ctrl+V`) or edit `image_types` / `video_types` in config. Default extensions and optional dependencies (HEIC, AVIF, VLC, etc.) are listed in [USAGE.md](USAGE.md#supported-file-types-defaults).

---

### Favorites Window

You can mark any media file (image, video, etc.) as a favorite and access all favorites quickly using the Favorites window (Ctrl+F). This is especially useful when working with directories containing many files, as it allows you to keep persistent preferred items easily accessible for future searches and actions.

### Directory Notes

The Directory Notes feature allows you to maintain persistent notes and marked files for individual directories. You can add notes to specific files, mark files for later reference, and export or import your notes and marked files as text or JSON files. This is separate from the runtime marked files used for moving files, making it useful for long-term organization and documentation of your media collections.

### File Lists

A window can browse a list of files, wherever they are, in place of a directory: for example a CSV of a model's misclassified images. Open the Recent Directories window and choose **File List…** to see what the window is browsing and to turn list mode on or off. The same button in the picker for a new window opens a list in a new window.

Each list opened from the dialog is saved with its path column, filter and sort (the 20 most recent). They appear under **Saved file lists** at the bottom of the Recent Directories window, where **Open** reopens one as it was set up, in this window or, from the new-window picker, in a new one.

- **List file**: a CSV or TSV whose first row is the header, or a JSON array of paths. Relative paths are taken from the list file's folder. Recently used lists are offered again.
- **Path column**: for a CSV/TSV, the column holding the paths to browse, shown with sample values. The first column whose values are mostly existing files is chosen by default.
- **Only rows where**: optionally browse only the rows with one value in a column, e.g. `true_label = cat`; each value shows how many rows have it.
- **Sort**: list order, or any column (numbers compare as numbers, text in natural order), ascending or descending. While the list is open, the same choices appear in the sidebar's sort menu after the usual sorts.
- **Move between folders**: optionally two columns naming folders, e.g. `true_label` → `predicted_label`. **Ctrl+Shift+F**, or **Move there** under the row in the media details, moves the current file from the folder in its path named in the first column to the folder named in the second, keeping the folders below it: `data/A/CONVERTED/x.png` with `A` → `B` goes to `data/B/CONVERTED/`. The move is refused, with the reason, when the path has no folder with the first value or more than one, or the target folder doesn't exist. It is a marks move that leaves your marks alone: the file keeps its place and row in the list, and Ctrl+Z moves it back.
- **Open in**: this window or a new one. A window keeps its directory for everything but browsing; turning list mode off, or choosing a directory, returns to it.

The dialog reports how many rows were found, missing (the missing paths can be copied), duplicated, empty or of an unsupported type. The path column, sort, filter and folder columns are remembered for each list file and header row.

For a file from a CSV/TSV list, the media details window shows its row: every column with its value, and buttons to copy, open, or open the folder of values that are existing files. Moving marked files (and undoing the move), or a pipeline run over the list, keeps them in the list with their row, and the details note where a moved file was listed. **Export list…** writes the files currently browsed to a new CSV: a `current_path` column followed by the list's columns. The list file itself is never modified.

Searches and group compares in a window browsing a list run over the listed files; the groups location filter then counts each folder as a location.

In the thumbnail grid, hovering over a file shows its row. Lists open when Weidr closes are reopened at the next start, with their path column, filter and sort; a file moved while the list was open comes back as missing, since the list file still names its old path (export the list to keep the new paths).

---

## Performing Media Comparisons

Group large media sets by visual similarity using both embedding and color-comparison modes, or search by similarity to an input image or text embedding, then refine analysis with classifier models (H5/PyTorch/ONNX) and rule-driven actions. For fine-point document/image review workflows, marked files can also be compared with `diff-pdf` output to highlight precise differences. Multiple embedding models are supported:

<details>
<summary>View Embedding Models</summary>
- CLIP (default): 512D embeddings, high zero-shot performance
- SigLIP: 768D or 1024D embeddings, excellent retrieval performance
- ALIGN: 640D embeddings, high accuracy for retrieval
- FLAVA: 768D embeddings, good for complex reasoning
- X-VLM: 256D embeddings, efficient for region-text tasks - requires local copy of [X-VLM](https://github.com/zengyan-97/X-VLM)
- LAION: 1024D embeddings, high-quality visual-language understanding - based on CLIP ViT-H/14 architecture
- EVA CLIP: 1024D embeddings, large-scale CLIP variant from BAAI - requires `open-clip-torch`
- MetaCLIP: 1024D embeddings, Meta's improved CLIP training data curation on ViT-H/14
- V-JEPA 2: 1024D embeddings, video-primary world model encoder - supports images, video, and GIF; media-to-media similarity only (no text search)
- Face Embedding: 512D ArcFace identity embeddings via InsightFace `buffalo_l`; images with no detected face are skipped; media-to-media only (no text search) - requires `insightface` and `onnxruntime-gpu`
- CLAP Audio Embedding: audio-domain embeddings for comparing and text-searching audio tracks, rather than the visual content of a file

Each model offers different tradeoffs between accuracy, speed, and resource usage. The default CLIP model provides a good balance for most use cases.
</details>

---

## Prevalidation Rules and Classifier Actions

The application includes a flexible prevalidation system that can automatically process media before they're shown to the user, as well as classifier actions that can be run ad-hoc on selected directories. Both are managed through a unified window (shortcut: `Ctrl+J`) with tabs for Classifier Actions, Pipelines, Prevalidations, Seek to Trigger, Lookaheads, and Profiles. This is useful for:

<details>
<summary>View Use Cases</summary>
<ul>
<li>Automatically skipping, hiding, blurring or deleting unwanted media</li>
<li>Moving or copying media to specific directories based on content</li>
<li>Filtering media using CLIP embeddings, embedding prototypes, H5 image classifiers, PyTorch image classifiers, prompt string detection</li>
<li>Setting up rules that apply to specific directories</li>
<li>Running one-off classification actions on selected directories</li>
<li>Building multi-step decision logic (branching, grouping, AND/OR/NOT/XOR condition composition) for cases a single rule can't express</li>
</ul>
</details>

Prevalidation rules and classifier actions can be configured with:

<details>
<summary>View Rule Options</summary>
<ul>
<li>Multiple validation types enabled simultaneously, combined with OR (any enabled type can trigger the action) or AND (every enabled type must match) logic</li>
<li>Positive and negative text prompts shared across embedding and prompt validation</li>
<li><strong>Embedding prototypes</strong>: Create prototype embeddings from directories of sample images, then compare images against these prototypes. Supports both positive and negative prototypes with configurable weighting (lambda) for fine-tuning similarity matching</li>
<li>Custom thresholds for embedding-based matching</li>
<li>Different actions (skip, hide, notify, move, copy, delete, add mark, blur)</li>
<li>Directory-specific rules, including reusable <strong>Profiles</strong> that scope multiple rules to the same directories and file lists at once</li>
<li>H5 model-based classification rules</li>
<li>PyTorch model-based classification rules (supports .pth, .pt, .safetensors, and .bin formats)</li>
<li>ONNX model-based classification rules (no architecture specification needed — the model graph is self-contained)</li>
<li>Separate image and audio classifier domains, plus a model-strategy classification mode for classifiers that expose ranked categories</li>
<li>Filename substring matching and related-file ("base stem") existence checks</li>
<li>Yes/no questions to an LLM (local or hosted), asked once per file and optionally with a minimum confidence; audio files go to a separate audio service (see <a href="USAGE.md#llm-features">LLM Features</a>)</li>
<li>Dynamic media (video/GIF) sampling with pseudo-static detection to avoid redundant checks on near-identical frames</li>
<li><strong>Lookaheads</strong>: named, reusable checks (embedding text or a reference to another prevalidation) that veto a rule's match when triggered, shareable across multiple rules</li>
<li>Per-category confirmation for automatic sorts: nominate the destination categories that should prompt before a file auto-moved into them is displayed</li>
</ul>
</details>

Prevalidations automatically run on media as you browse, while classifier actions can be executed manually on selected media directories when needed. These features are particularly useful for maintaining clean media collections and automating local content filtering. Prevalidations can be toggled on or off per directory/window via the context menu or the dedicated keybind — the setting is remembered per directory and defaults to the global `enable_prevalidations` config value for directories opened for the first time. The classifier action management window allows copying between types of classifier action to reduce the burden of action configuration.

For decision logic that a single rule's OR/AND combination can't express — branching on intermediate results, grouping conditions, or NOT/XOR composition — the **Pipelines** tab builds a node-based decision tree: each node evaluates a condition (embedding, prompt, classifier rank, filename, related-image, a composite AND/OR/NOT/XOR of other conditions, etc.) and routes to an outcome (execute an action, continue to the next node, jump to a named node, or accept/reject). The **Seek to Trigger** tab lets you interactively jump the currently displayed video/GIF/PDF to the first sampled frame that would trigger a chosen rule, useful for tuning thresholds without a full re-run.

Classifier models can be added manually or discovered through the in-app model manager, which supports searching Hugging Face repositories, viewing model cards, and installing selected model files. The **Suggested Models** tab offers curated, one-click installs for models known to work well with this app:
- [Coherence Detection](https://huggingface.co/reddesert/coherence_detection) - A PyTorch ResNet-34 model for classifying AI-generated images into coherent, incoherent, or semi-incoherent categories
- [NSFW Detection](https://huggingface.co/reddesert/nsfw_detection) - A PyTorch ResNet-34 safetensors classifier model for filtering out some types of NSFW content
- [Deep Image Orientation Detection](https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection) - A PyTorch EfficientNetV2 model (4-way: 0°/90°/180°/270°) for detecting images that are sideways or upside-down, e.g. from a camera/scanner defaulting to one orientation

---

## Classifier Action Pipelines

A classifier action pipeline is a saved, multi-step decision tree that works out what should happen to each file it is given: nodes test conditions in turn and the first conclusive one decides the outcome. It is the branching form of the rules described above, for sorting logic a single prevalidation rule's AND/OR combination can't express.

Once built in the **Pipelines** tab, a pipeline can be run four ways: **Run Current** applies it to the displayed file only, **Run** applies it across every directory and file list in the selected profile, **Run on List…** across a file list, and **Rerun Last** repeats a previous run. Pipelines can also test a list's columns; see [USAGE.md](USAGE.md#file-lists-in-pipelines). A pipeline scoped to a profile can also join the prevalidation pass, so it applies as you browse instead of on demand.

A matching node can fire any of the standard actions — skip, hide, notify, blur, rotate, add mark, move, copy, delete — or scramble the image, or hand it to Teikr for generation. Batch runs report what was evaluated and which actions fired, and write a JSON record of the run beside it; that record is what **Rerun Last** reads back, so a large sort can be reviewed before it is repeated.

---

## PEEK Frame Detection

[PEEK](https://github.com/momentslab/peek) is a query-free video-frame selector: given a video or GIF, it scores candidate frames and picks the most essential ones, with no text prompt needed. Weidr uses it to extract those frames as PNGs, either from the currently displayed video/GIF or in a batch across every eligible file in the current directory (right-click menu, or the `extract_peek_frames`/`extract_peek_frames_batch` MCP tools). Each extracted frame is tagged with a `related_image` pointer back at its source file, so it shows up in the related-image window like any other derived image. Longer videos get proportionally more extracted frames (`peek_minutes_per_extra_frame`), and videos over `peek_max_video_duration_seconds` (10 minutes by default) are skipped as unreliable to extract from.

This is an optional feature, off by default (`enable_peek_frame_detection` in config). It requires the `peek` package, installed separately:

```
pip install git+https://github.com/momentslab/peek
```

PEEK's pretrained weights (downloaded automatically from Hugging Face on first use) are licensed **CC-BY-NC-SA-4.0 (non-commercial)**; the PEEK code itself is Apache-2.0.

---

## Limitations

**NOTE** - It is not currently possible to undo or modify a delete action, however unless the delete folder is explicitly set to null in the config it is likely the deleted items will be saved in a trash folder before being fully removed.

