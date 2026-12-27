# Weidr - Usage

Clone this repository and ensure Python 3 and the required packages are installed from requirements.txt.

Run `python app_qt.py` to start the PySide6 (Qt) UI.

You can also run comparison from the command line. The compare logic lives in the `Weidr.compare` package under `src/`. From the `src` folder:

```
python -m Weidr.compare.compare_embeddings_clip --dir /path/to/media
python -m Weidr.compare.compare_colors --dir /path/to/media
python -m Weidr.compare.compare_color_histogram --dir /path/to/media
```

Supported command line options: `--dir`, `--counter`, `--include`, `--search`, `-o`/`--overwrite`, `--threshold`, `-v` (verbose), `-h`/`--help`. Embedding modules use `--threshold=float` (similarity, default 0.9); color matching uses `--threshold=int` (color diff) and `--use_thumb`; color histogram uses `--threshold=float` (L1 distance, default 0.2). Multiple embedding modes exist (e.g. `compare_embeddings_clip`, `compare_embeddings_siglip`, `compare_embeddings_laion`); each shares the same CLI.

<details>
<summary>View Usage Details</summary>

Useful for detecting duplicates or finding associations between large unstructured sets of media files. File management controls are available after the analysis has completed.

Individual media files can be passed to search against the full data set by passing flag `--search` with the path of the search file, or setting a search file in the UI before running comparison.

The color matching compare mode is faster than embedding comparison but less robust. In the group comparison case, since every image must be compared to every other image the time complexity is $\mathcal{O}(n^2)$. To remedy this issue for large media sets, set the `store_checkpoints` config setting to enable process caching to close and pick up where you left off previously, but ensure no files are added or removed from the comparison directory before restarting a compare job.

The color histogram compare mode groups images by the similarity of their overall HSV colour distribution rather than pixel-level colour or learned embeddings. It is useful for finding images with similar colour moods or for identifying gaps in colour coverage across a dataset. Like color matching, it supports GIF and video by averaging histograms across sampled frames. The threshold is an L1 distance in [0, 1]; lower values mean stricter grouping.

When using embedding compare modes, you can search your image-based media files by text - both positive and negative. Commas will break the texts to search into multiple parts, to be combined in a final set of results. If there is a good embedding signal for the search texts it will likely return the media files you are looking for. It will take a while to load the first time as embeddings need to be generated. If a list of preset text searches is defined in your config JSON, you can cycle between them with the dedicated shortcut found below.

If a search image is set simultaneously with search text, its embedding will be factored into the search at a weight equal to a single search text part.
</details>

---

## Running Tests

Run from the project root with `pytest` (requires `pytest` and `pytest-qt` from `requirements.txt`). To run only the fast unit tests: `pytest tests/unit/`.

---

## Purging Legacy App-Identifier Credentials

If the app's encryption identifier changes (e.g. after a rename), `app_info_cache.py` transparently falls back to the old identifier to decrypt your existing cache, then re-encrypts it under the new one — but leaves the old identifier's OS keyring credentials in place, since they're the only copy until you've confirmed the migration worked.

Once you're confident the new identifier is working, run `python scripts/purge_legacy_app_identifiers.py` to clean up the old credentials. It's a dry run by default; pass `--execute` (and `--yes` to skip the confirmation prompt) to actually delete. It refuses to run unless the current cache decrypts successfully under the current identifier, and it will never delete the current identifier's own credentials.

---

## Configuration

<details>
<summary>View Configuration Details</summary>

`locale` supports any of the following locales:

- en (English)
- de (Deutsh)
- fr (Français)
- es (Español)
- it (Italiano)
- pt (Português)
- ru (Русский)
- ja (日本語)
- ko (한국어)
- zh (中文)

`clip_model` defines the CLIP model to use for generating CLIP embeddings.

`image_types` and `video_types` define which extensions appear in directory browse lists (merged into `file_types` at startup). Additional categories are toggled separately:

| Config flag | Effect |
|-------------|--------|
| `enable_videos` | Include `video_types` in browse |
| `enable_gifs` | Include `.gif` |
| `enable_pdfs` | Include `.pdf` |
| `enable_svgs` | Include `.svg` |
| `enable_html` | Include `.html` and `.htm` |

You can change extension lists in `config.json` or the **type configuration** window (`Ctrl+V`). Defaults match `configs/config_example.json`.

### Supported file types (defaults)

**Still images** (`image_types`): `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.webp`, `.bmp`, `.heic`, `.heif`, `.avif`, `.ico`, `.jfif`, `.jpe`, `.pjpeg`, `.pjp`, `.apng`, `.jxl`, `.dib`, `.psd`

- **HEIC / HEIF / AVIF** need optional Pillow plugins (`pillow-heif`, `pillow-avif-plugin`) on some systems; Qt may decode others natively.
- **JPEG XL (`.jxl`)** is in the default browse list but has **no Qt reader**; install `pip install pillow-jxl-plugin` so Pillow can decode (libjxl is bundled with that wheel on most platforms). Without it, `.jxl` files appear in browse but may fail to display.
- **Animated WebP and APNG** play like GIF when Qt reports animation (`QMovie`); otherwise they show as a static frame. `.webp` and `.apng` are in `image_types`; animated playback does not require extra packages beyond Qt.
- **`.dib`** is the same bitstream as `.bmp`; **`.psd`** decodes via Pillow's built-in PSD reader (composite/flattened view only — no per-layer access). Neither needs an optional plugin.

**Video** (`video_types`, requires `enable_videos`): `.mp4`, `.mkv`, `.avi`, `.wmv`, `.mov`, `.flv`, `.webm`, `.m4v`, `.ogv`, `.mpeg`, `.mpg` — playback uses **VLC** when installed.

**Audio** (`audio_types`, requires `enable_audio`): `.mp3`, `.flac`, `.ogg`, `.opus`, `.wav`, `.m4a`, `.m4b`, `.aac`, `.wma`, and related extensions — playback uses **VLC**; not included in embedding compare or classifier prevalidation.

**Other browse types** (flags above): GIF, PDF (first page for compare/cache), SVG, HTML (HTML uses headless render + first-page raster for cache; can be slow on first open).

**Not in defaults:** Camera RAW (`.cr2`, `.nef`, `.dng`, etc.) and other legacy/scientific-imaging extensions (JPEG 2000, Netpbm, `.qoi`, `.xpm`, `.sgi`/`.rgb`/`.rgba`); add an extension to `image_types` if you want them in browse (decode may still need extra libraries — RAW in particular needs a dedicated develop pipeline, not just an extension).

**Go to file** can open paths outside `file_types`; browse and compare gathering respect the configured lists. Its related-file search looks in a target directory, or in a saved file list picked under **Saved file lists** in the Target Directories window; editing the field or picking a directory returns to a directory.

**PDF and ePub pages**: `Up` / `Down` turn pages, and **Go To Page** in the Go to file window (`Ctrl+G`) jumps to a page of the displayed document. A document reopens at the page last viewed, also after a restart; this is kept for the 500 documents paged through most recently, by file path, so a file moved, or renamed outside the app, opens at its first page.

**Renaming**: **Rename…** in the right-click menu, or `F2`, renames the displayed file in its directory. The extension stays. If the name is taken, the app asks whether to replace the existing file, which is then deleted like any other file (to the trash, unless `delete_instantly` is set); undoing the rename does not bring it back. Marks, favorites, directory notes, the page position, compare results and an open file list follow the new name. **Update references in related images** also changes the metadata of PNG images in the same directory that name the file as the image they were made from (`related_image`, or a ComfyUI `LoadImage` node); it is preselected for up to 200 media files. **Undo** in the File Actions window restores the name and those references.

**Related images** (`Ctrl+Shift+Y`), besides marking related files:
- **Report for current stem group** / **Report for all stem groups** list which categories of the chosen pipeline a stem group (files with the same base name) still lacks. A date in or right after the first part of the name belongs to the base name, with its time: `photo_2026-01-01_12-00_edit.png` belongs to `photo_2026-01-01_12-00.png`. The pipeline's own checks for existing files decide; nothing is generated or changed. A note marks categories that count as covered only because of a file name ending in a number, such as `name_1280.png`.
- **Correct references to the current directory** updates PNG images whose stored related image has moved, along with them, into the current directory. Of the former directories they name, the one with the most correctable references is corrected, after a preview. This cannot be undone.
- **Mark files referring to this directory** marks the window's files whose stored related image lies in the directory entered. **Mark files whose related image is not at the stored path** and **Mark the largest group whose originals are now here** find outdated references; the second marks what **Correct references to the current directory** would change.
- **Change references of marked files…** finds and replaces text in the related image paths stored in the marked PNG files, for example after a directory was moved. A path is changed only if a file exists at the new one. The preview lists every change, starting with unusual matches such as only part of a name. This cannot be undone.
- **Move marked files…** (`Ctrl+M`) moves them. A pipeline that checks only the directory it runs on does not find files moved into a subdirectory and can request them again.

`media_volume_use_eq` controls how per-instance video volume is applied. When `true` (default), an audio equalizer preamp is used to give each player its own independent volume level. When `false`, the legacy `audio_set_volume` call is used instead, which is global across all players but has no equalizer drawbacks (preamp floor, slight transition delay).

`file_check_interval_seconds` defines the interval between auto-updates to identify recent file changes.

`slideshow_interval_seconds` defines the interval between slideshow transitions.

`sort_by` defines the default media browsing sort setting upon starting the application.

`trash_folder` defines the target folder for media deletion. If not set, deletion will send the file to your system's default trash folder.

`enable_prevalidations` sets the global default for the prevalidation system. The active state is tracked per directory/window — each directory inherits this default the first time it is opened, and any subsequent toggle (via the context menu or keybind) is remembered for that directory independently.

`image_classifier_models` defines a list of classifier model definitions used by prevalidations and classifier actions. These can now be managed directly in the UI (see the **Hugging Face Model Manager** section below), but manual config editing is still supported.

If the `sd_prompt_reader_loc` config setting is pointing to your local copy of [stable-diffusion-prompt-reader](https://github.com/receyuki/stable-diffusion-prompt-reader) then opening image details for an image with a stable diffusion prompt will give prompt information found in the image.

`tag_suggestions_file` should point to a JSON list that provides suggested tags for images for easy access in adding tags, if desired.

`use_file_paths_json` and `file_paths_json_path` make the main window browse a JSON array of paths at startup. In this mode removed files are written back to that JSON file. Prefer the File List dialog (README, "File Lists"), which leaves the list file unchanged; this setting is planned for removal.

`text_embedding_search_presets_exclusive` enables the search results returned by preset search texts to be exclusive of eachother to more accurately categorize. Note that since some text embeddings have a much stronger signal than others clustering on those searches can occur.

`store_checkpoints` will cache a group comparison process at certain checkpoints for later restart.
</details>

---

## Hugging Face Model Manager

Use the Hugging Face model manager window to search, install, edit, and remove classifier model entries from the UI (shortcut: `Ctrl+Shift+M`).

It keeps `image_classifier_models` in config in sync with what you manage in the window.

If editing manually, each `image_classifier_models` entry should include:

- `model_name`: unique display name for the model
- `model_location`: local model path (`.h5`, `.pth`, `.pt`, `.safetensors`, `.bin`, `.onnx`, etc.)
- `model_categories`: non-empty list of class/category names
- `backend`: `auto`, `hdf5`/`tensorflow`, `pytorch`, or `onnx`
- Optional: `use_hub_keras_layers` (H5 models)
- Optional Hugging Face metadata: `hf_repo_id`, `hf_selected_filename`
- Optional advanced backend args in `model_kwargs` (for example `architecture_module_name`, `architecture_class_path`, `weights_only`, `device`, `input_shape`, `use_transformers_auto_model`, `hf_pretrained_path`, and — ONNX only — `rescale`, `channels_first`)

For many `.safetensors` models, set architecture details in `model_kwargs` (at minimum `architecture_module_name` unless using transformers auto-model loading). See `configs/config_example.json` for examples.

**ONNX (`.onnx`) models** need no architecture specification at all — the computation
graph is embedded in the file, so `onnxruntime.InferenceSession` can load it directly.
`device` selects the execution provider (`auto`/`cuda`/`cpu`; requires `onnxruntime-gpu`,
already in `requirements.txt`, for `cuda`). `input_shape` is inferred from the model's own
declared input tensor shape when left blank. Preprocessing defaults to ImageNet-style
normalization (`normalize_mean`/`normalize_std`, overridable) after an assumed NCHW
(`channels_first`) layout and a 0–1 rescale — matching how most PyTorch-exported ONNX
models (including the classic ImageNet classifiers in the
[ONNX Model Zoo](https://github.com/onnx/models?tab=readme-ov-file#image_classification))
expect their input. Older Caffe-lineage exports that expect raw BGR pixel values with
per-channel mean subtraction only aren't covered by these defaults and may need
`rescale: false` plus matching `normalize_mean`/`normalize_std` values.

---

## Embedding Seed Library

The Embedding Seed Library (shortcut: `Ctrl+Shift+L`, or the sidebar button under Compare tools) stores named embedding vectors that can be reused as search inputs across directories and compare sessions, independent of the files that originally produced them. This is useful for capturing a visual concept once (e.g. "warm indoor portraits") and reusing it as a search seed later, even after the original source images have been moved, renamed, or deleted.

There are two ways to capture a seed, both via the right-click context menu on any media:

- **From a supergroup**: while in GROUP mode with meaningful supergroups computed, choose "Save Supergroup as Embedding Seed…" to save the mean of the current supergroup's member-group centroids.
- **From a single file**: choose "Add Current Media to Embedding Seed Library…" (available for images, video, GIF, PDF, and SVG). You pick which embedding architecture to use for the capture, independent of whatever compare mode is currently active.

Each seed records the embedding architecture (e.g. CLIP, SigLIP) it was captured with. In the library window, select a seed and click **Search** or **Add to Negative Search** to run a standalone search using that seed's vector as a positive or negative input (this replaces whatever search was previously active, rather than combining with it). If the active compare mode's architecture doesn't match the seed's, the search is refused with a warning instead of silently producing meaningless results — switch compare mode first.

Seeds can be renamed, tagged, deprecated (hidden from use but kept for reference), or deleted from the library window, and the list can be filtered by tag.

---

## Thumbnail Grid

`Ctrl+Shift+G` switches between the single media view and a grid of thumbnails, when browsing and in compare results. The grid shows 200 at a time; `PgUp` / `PgDn` change page. Clicking a thumbnail returns to the single view on that file.

---

## Compare Settings Window

Open with **Compare Settings** in the sidebar or `Ctrl+Shift+C`. A compare can run up to 10 instances (e.g. CLIP plus color matching), each with its own settings, combined by **AND** (a file must match every instance), **OR** (any instance) or **WEIGHTED** (scores weighted per instance). Filters set here are applied to the files before comparison. **Recent Analyses** reloads an earlier setup (an entry for a compare over a file list names the list, and loading it applies its settings only, without reopening the list); **Reset to Default** returns to a single CLIP instance with no filters.

---

## Location Filter (group compares)

In GROUP or DUPLICATES mode, **Location filter…** in the sidebar narrows the results to groups whose files sit in two or more locations, e.g. the same image filed under two class folders. A file's location is its folders at a range of levels under the compare's base directory, level 1 being the base directory's subfolders: for `<base>/A/B/f.jpg`, levels 1–1 give `A` and 1–2 give `A/B`. The dialog previews the locations and how many groups span them. The setting is kept per base directory. When no group spans, every group is shown. A group that stops spanning while you fix it stays until you move on to another group.

---

## Key and Mouse Bindings

While the UI elements support normal usage in most cases, there are many bindings that enable extended functionality, mostly to minimize UI content unrelated to image viewers.

Press Shift+H to open up a help window with all key bindings. A directory with media files must be set before most of the bindings will have any effect. The group bindings are only functional in GROUP mode after a comparison has been run.

---

## Move Marks Window

This window helps with efficient filing of file marks.

<details>
<summary>View File Marks Details</summary>
<p>When the move marks window is open -- with or without GUI -- marks can be moved to a target directory by pressing the Enter key, or with the GUI elements if visible. After pressing the Enter key, a number of things can occur:</p>

<ul>
<li>If no target directories have been set, a folder picker window will open to set a new directory.</li>
<li>If a marks action has been run previously, simply pressing Enter without a filter set will use the directory last used for the move or copy action.</li>
<li>If target directories have been set and a filter is set, the move or copy operation will use the first target directory in the filtered list.</li>
<li>If shift key is pressed along with Enter, the files will be copied instead of moved.</li>
<li>If control key is pressed, any previously marked directories will be ignored and a folder picker window will open to set a new target directory.</li>
<li>If alt key is pressed, the penultimate mark target dir will be used as target directory. This is useful when you want to successively copy files to one directory and then move them to another, without having to re-filter each time.</li>
</ul>
<p>Simply typing letters while the mark window is open will filter the list of mark target directories, even if the GUI is not present. The backspace key will delete letters from the filter. You can scroll through the list of saved target directories using arrow keys.</p>
<p>To bypass the move marks window, use the Ctrl+R or Ctrl+E shortcuts to immediately run the previous and penultimate actions respectively on the current selection. You can also use number keys or Ctrl+T as hotkeys for persistent marks actions. To see the full list of file action hotkeys and their current settings open the hotkey actions window by pressing Ctrl+H on the marks window.</p>
<p>Ctrl+Z will undo the previous file marks move or copy action. If an earlier action needs to be reversed or modified, open the file actions window to verify the action in the history list and reverse it via the UI.</p>
<p>The same window includes a <code>Create PDF</code> action: it combines marked files into a single PDF and lets you choose quality/compression behavior.</p>
<p>The same window also includes a <code>Diff PDFs</code> action: with exactly two marked files, it creates a visual diff PDF using <code>diff-pdf</code>. If the marked inputs are not PDFs, they are converted to temporary PDFs first.</p>
</details>

---

## File Actions Window

The file actions window displays a certain number of completed actions, as defined in the config JSON. Similar to the move marks window, typing will add to a text filter that filters the actions by the target directory basenames.

On this window the previous file action media can be viewed and reversed or the action can be modified if desired.

**Export CSV** writes the whole history, oldest first, one row per file: `timestamp, kind, action, auto, target, source, destination`. Rows are what was recorded, not checked against the disk: undone moves stay listed, and a move where some files failed can pair a source with the wrong destination. Only the last `file_actions_history_max` actions are kept.

---

## File Action Sets

File action sets let you combine multiple copy and/or move actions into a single operation. Open the window from the "File action sets" button in the File actions section of the sidebar.

The top section shows all actions in the pool as cards. Click a card to select or deselect it — selected cards form the current set. Only one Move action may be selected at a time. Use **Add from Hotkeys** or **Add from Recent** to populate the pool; ✕ removes a card from the pool.

**Execute** runs all selected actions against the current marks (auto-marking the active file if nothing is marked). Copies run before any move. Frequent selections can be saved as named presets and loaded by clicking a preset card.

Press **Ctrl+Shift+T** in any app window to execute the current set on the active file without opening the window.

---

## Interceptor Rules

**Interceptor rules** in the sidebar's file actions section opens an ordered list of rules checked whenever marked files are moved or copied to a target directory. A rule matches on target directory (optionally including its subdirectories), text contained in the filename, media type, and move, copy or both. A matching rule either **blocks** the transfer, with a warning, or **transforms** the file first (convert to JPG, or improve image). Only the first matching rule applies, so order matters. If a transform fails, the file is transferred unchanged.

---

## Auto-sort Confirmation

`Ctrl+Shift+K` opens the media most recently moved by an automatic sort (classifier actions, prevalidations, pipelines). **Auto-sort confirmation** in the sidebar takes a comma-separated list of categories, matched case-insensitively against the destination folder's name; media sorted into one of them asks for confirmation before it is shown.

---

## File Lists in Pipelines

A file list (README, "File Lists") can be what a pipeline runs over and what its conditions read.

- **Running over a list**: **Run on List…** in the Pipelines tab runs over the list open in the window, or one chosen in the File List dialog; the dialog's **Run Pipeline…** does the same for the list set up there. Files run in the list's sort order, and actions treat each file's own folder as the base directory; missing files are reported. Files the run moves stay in the window's list with their row. With the pipeline setting **Record moved files in the file list** (on by default), the run also writes each moved file's new path into a column of the CSV/TSV list file named `weidr_current_path:<path column>`, added as the last column when missing; the path column is not changed, and loading the list again finds the files at their new place. A list file that cannot be written (e.g. open in another program) is logged as a warning; JSON lists are not written. A stopped run resumes over the list read again, and is refused if the list changed by more than the files already processed.
- **Profiles with lists**: in the Profiles tab, **Add File List…** adds a list to a profile. **Run** on the profile goes over its directories, then its lists. While a window browses a list, prevalidation applies the global rules and those of profiles containing that list; folder-based exclusions don't apply, and a MOVE rule whose target is the file's own folder is skipped.
- **File List Column condition**: tests a column of the file's row: equals, not equal, one of (one value per line), contains, regular expression, less/greater (a dot or comma as decimal separator), empty or not empty; text comparisons ignore case unless **Case-sensitive** is set. **When missing** (no list, the file not listed, a JSON list, or no such column) decides between no match, match, or ending the file's evaluation without an action. The node's score is the number read, or the cell's text. The row is that of the file the pipeline reached, also when the preferred file of its group is evaluated in its place. Results that read a row aren't cached by prevalidation.
- **Columns in LLM questions**: `{column}` in a question inserts the row's value (trimmed, line breaks as spaces, at most 200 characters); `{{` and `}}` stand for braces. Quote inserted values (`The list labels this "{label}". Is that right?`) so the model reads them as data. Without a value the question isn't asked and **When a value is missing** applies. With **Record per-node decisions** the run dump shows the question as asked. The editor's **Insert Column** offers the columns of the list open in the window.
- **Earlier nodes in LLM questions** (with or without a list): `{node:Name}` inserts `yes` or `no` for the result of node *Name* earlier in the same evaluation, `{score:Name}` its score with two decimals (an LLM question's confidence, a classifier's or embedding's score); a group's child is `Group/Child`. Questions can build on each other this way in any number, e.g. a second question that is only asked when the first was unsure and names the other models' votes. Each question is a request of its own, so it has to say what the model should know of earlier answers. A node that was not evaluated for the file (or has no score) counts as a missing value; "Run Node on Current Media" runs no earlier nodes.
- **Unsure and missing confidences** (pipeline LLM questions): **Allow "unsure" as an answer** tells the model to answer yes, no or unsure, so the question itself needs no such instruction; unsure never matches, is not asked again, and lowers the confidence of a yes or no by its probability. A minimum confidence only applies where the server reports token probabilities; elsewhere a yes or no counts as given and the run report warns once per node. **Require a confidence** makes such an answer count as unsure instead, so on a server without token probabilities the node never matches.
- **Fallback model after a refusal** (pipeline runs): when a model refuses a question and the retry model set in the LLM settings answers it, the run's later questions about that file go to the retry model first, at temperature 0, however many follow; the next file starts with the node's model again. A node that names its own model keeps it, and "Run Node on Current Media" doesn't bind. The run report counts these questions.
- **MCP**: `open_file_list`, `close_file_list`, `get_file_record`, `get_file_list` and `export_file_list` do over MCP what the File List dialog does, in a live window or a headless session. `run_pipeline` takes `list_path` (with `path_column`, `filter_column`, `filter_value`) or `open_list: true`, in place of a profile; `resume_pipeline` resumes list runs.

---

## Text Recognition (OCR)

Needs the optional `surya-ocr` package (`requirements-optional.txt`); its models are downloaded on first use.

- **Run OCR** in the media details window (`Shift+O`) shows the text in the current image. It runs in the background.
- **OCR Text condition** (pipelines): matches files whose recognized text contains one of the texts you list, e.g. to sort invoices or memes with a certain phrase. Since recognition makes mistakes, **Max character distance** sets how many characters may be wrong, missing or extra (default 2, 0 for an exact match); it is limited to one per three characters, and texts under four characters have to occur exactly. The node's score is the similarity of the closest text, so a run dump shows near misses. Without texts to look for, any text matches and the score is the number of characters found. A minimum number of characters (without spaces) and lines and a minimum average confidence can be set as well. For "does not contain", put the condition in a **Composite** with NOT.
- **Videos, GIFs and documents** are judged by sampled frames or pages with the pipeline's dynamic media ratios. Each sample is one recognition run, so long files take a while. Audio files never match.
- **When recognition fails**, the file is left without an action and listed in the run report. Without a supported Surya version, a pipeline with an active OCR node can be saved, but not run or activated.
- **Prevalidation**: an OCR node runs for every file you browse to; put a cheaper node before it.
- Recognized text is kept in memory only, until Weidr exits or the file changes.

---

## LLM Features

Weidr can ask an LLM server about media: a local one (Basalt, llama.cpp, LM Studio or vLLM through the OpenAI-compatible API, or Ollama through its native API) or a hosted, paid API (see **Paid APIs** below). Set it up in the configuration window's **LLM** tab (`llm_*` keys in `config.json`); everything stays off until **Enable LLM Features** is on. **Test Connection** checks the server and lists its models.

- **LLM question in rules**: a classifier action or prevalidation can ask a yes/no question ("Is there a cat?") and match on yes or no, optionally with a minimum confidence. Pipelines have the same check as the **LLM question** condition. The question is asked once per file: videos, GIFs and PDFs go as the whole video where the model reads video, otherwise as up to 8 frames or pages in one request. The question runs last, after the cheaper checks, and an unanswered question never triggers an action. **Test on Current Media** in the rule editor shows the answer.
- **LLM classifiers**: in **Model Manager → LLM Classifiers**, define a classifier by its categories (one per line, optionally `name: description`), optional instructions, model and fallback category. It can be used wherever an image classifier can (rules, pipelines, compare filters), marked "(LLM)" in the pickers. Each file costs one request, and dynamic media is judged as a whole. Scores are graded only when the backend reports token probabilities; otherwise the chosen category scores 1.0, so only rank 1 is meaningful. **Test on Current Media** shows the ranking, the chosen category, the duration and the raw answer.
- **Media chat**: **Chat About This Media** in the media details window (`Shift+T`) opens a chat about the current file. It can follow the displayed media, send the file's metadata, and copy the conversation as Markdown, with or without the model's reasoning.
- **Audio**: questions about audio files go to the separate systemone audio service (**Audio Service** in the LLM tab, `llm_audio_*` keys), which answers with a probability. The first 30 seconds are sent by default (`llm_audio_max_seconds`); ffmpeg must be installed.
- **Ollama**: choose the **Ollama (native API)** backend. Unlike Ollama's OpenAI-compatible `/v1` address, it returns token probabilities (needed for confidences) and accepts a context size (`llm_context_length`) and a keep-alive time (`llm_keep_alive`).
- **MCP**: `ask_llm_question` and `ask_llm_about_media` give an external agent the same question and a one-round chat.
- **Paid APIs**: the OpenAI-compatible backend also reaches hosted APIs, e.g. OpenAI (`https://api.openai.com/v1`). For Claude, choose the **Anthropic** backend (server URL blank, model e.g. `claude-opus-5-5`, or `claude-haiku-5-5` at a fraction of the cost per file): it shows Claude's reasoning in the chat and sends PDFs as documents rather than page images. Enter the API key and the model name; the key is kept in Weidr's encrypted storage, not in `config.json`. Each question is a paid request, and a prevalidation asks for every file shown, so set **Daily Request Limit for Remote Servers** (`llm_daily_request_limit`); the LLM tab shows the requests sent. Hosted APIs return no token probabilities through this route, so confidences are unavailable there.

Media sent to a server on another computer leaves this one; the configuration window warns when a server URL is not local. Such a server gets images without their embedded metadata (EXIF such as GPS, generation parameters) and PDFs as page images; the file name goes only with **Send Metadata**. **Send Images as JPEG Without Metadata** (`llm_send_images_as_jpeg`) re-encodes every image, video frame and rendered page as JPEG without metadata for any server, local ones included; a video sent whole stays as it is. Requests name Weidr in their User-Agent header.

