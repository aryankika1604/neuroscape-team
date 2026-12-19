# NEUROSCAPE

**Look inside an AI model.** Follow a sentence up a tower of 28 layers, watch a language model make up its mind about the next word, and wander a 3D map of 2,226 words and 612 photos.

![NEUROSCAPE in motion: a sentence on one floor of the tower, two towers side by side, and the map of words and photos](docs/images/teaser.gif)

**[Try it in your browser](https://aryankika1604.github.io/neuroscape-team/)** · nothing to install · CS460 Computer Graphics, UMass Boston, Fall 2026

> The web version runs on saved examples, so most of the project works right in the browser. To use **every** feature, including typing your own sentence and switching off any attention head, [run it on your computer](#all-features-on-your-computer).
>
> **Works best in Chrome.** In Safari the 3D picture sometimes does not show.

## Description

NEUROSCAPE is an interactive 3D website that helps you explore what happens inside a language model. Follow a sentence through the model, see its next-token predictions, and compare how it handles the same word in different sentences.

There are two places to explore:

- **LLM Lab** shows how a language model processes text. The model is drawn as a tower: your sentence as typed at the bottom, then one floor for each of the model's 28 layers.
- **Related words** shows connections between words and photos using a separate AI model. Pick a word and its eight closest words fly out of the map and line up around it.

### Why we built it

Large language models (LLMs) have become powerful tools that many of us use every day. As three computer science students, we were curious about what happens after we type a question: how does a model process our words and decide what comes next?

When we started our CS460 project, we decided to turn that curiosity into something visual. We wanted people to explore these ideas by clicking, comparing, and watching changes, even if they have never studied AI.

Every number on screen comes from running the real models.

## Installation

There are two ways to use NEUROSCAPE. The web version needs no setup. Running it on your computer adds the live language model, so every feature works.

| Feature | Web version | On your computer |
| --- | :---: | :---: |
| The tower with the six saved examples | Yes | Yes |
| Comparing sentences and attention heads | Yes | Yes |
| The saved "Remove a head" experiments | Yes | Yes |
| Space view and Guesses by layer | Yes | Yes |
| Related words, photos, UMAP and PCA | Yes | Yes |
| **Your text**: run the model on a sentence you type | No | Yes |
| Switching off **any** attention head | No | Yes |

### Web version

Open **https://aryankika1604.github.io/neuroscape-team/** in Chrome. There is nothing to install.

### All features, on your computer

You need Python 3.12, [`uv`](https://docs.astral.sh/uv/), a modern browser, and an internet connection for the first run.

1. Clone this repository and open a terminal in its folder.
2. Install the Python packages:
   ```sh
   cd pipeline
   uv sync
   ```
3. Start the server. It serves the page and runs the language model. The first start downloads the model (Qwen3-0.6B-Base), so it takes a while:
   ```sh
   uv run python llm_server.py
   ```
4. Open **http://127.0.0.1:8000**. **More → Your text** and switching off any head now work.

On later visits, only steps 3 and 4 are needed.

To view the saved examples without running the model, start the plain server from the repository folder instead:

```sh
python3 tools/serve.py
```

Use one server at a time.

### Rebuilding the data (optional)

The data the page loads is already in `data/`. To build it again from scratch, run these from the `pipeline` folder. This downloads the source photos and the CLIP model:

```sh
uv run python fetch_images.py
uv run python build.py
uv run python build_llm.py
uv run python validate.py
```

Model weights, caches, and the downloaded source photos stay out of Git.

## Usage

The site opens on **LLM Lab** with the sentence "The capital of Japan is". If you touch nothing, it rides up the tower by itself and shows the answer.

1. Choose **Guess the next word** or **Same word, two meanings** at the bottom, or open **More** for the other examples.
2. Press **Play**, scroll, or click a floor number on the left to move through the tower.
3. Click a word tile for its details. Go to **floor 28** for the model's final prediction.
4. Switch to **Related words** at the top, then pick a word or type any phrase.

### Controls

| Where | Key or action | What it does |
| --- | --- | --- |
| Everywhere | Drag | Turn the view |
| Everywhere | Scroll or pinch (Ctrl + scroll in the tower) | Zoom |
| Everywhere | **P** | Present: hide the controls and go full screen |
| Everywhere | **R** | Put the camera back |
| Everywhere | **B** | Turn the glow on or off |
| Everywhere | **?** | Help for the current tab |
| Everywhere | **Esc** | Close or stop whatever is open |
| LLM Lab | Scroll, **↑** / **↓** | One floor up or down |
| LLM Lab | **←** / **→** | Previous or next word |
| LLM Lab | **Home** / **End** | Bottom or top floor |
| LLM Lab | **Space** | Play or pause |
| LLM Lab | **O** | The whole tower |
| LLM Lab | **C** | Compare two sentences side by side |
| LLM Lab | **[** / **]** | Previous or next attention head |
| LLM Lab | Click an amber line, then **Delete** | Switch off the head behind that line |
| Related words | **/** | Jump to the search box |
| Related words | **F**, then **W A S D** and **Q / E** | Free flight |

### Links that open a particular view

Add one of these to the end of the address:

| Link ending | Opens |
| --- | --- |
| `?trace=bank&floor=9&compare=1` | The "bank" example on floor 9, both sentences |
| `?trace=repeat&cut=2-5` | The repeating pattern with floor 2, head 5 switched off |
| `?view=space&trace=capital&play=1` | Space view of the first example, playing |
| `?select=dog` | Related words with "dog" in the middle |
| `?q=underwater research laboratory` | Related words for a phrase of your own |

## Visuals

### 1. Follow a sentence through the model

Each floor of the tower is one layer, or processing step, in the model. Press **Play** or choose a floor to follow the sentence. Brighter points show where a word's internal representation changes more.

![The full tower, with one floor for each model layer](docs/images/layer-tower.png)

### 2. See what the model predicts next

Choose an example or enter your own text through **More → Your text**. The model reads text in small pieces called **tokens**. A token can be a word, part of a word, or punctuation.

The prediction card shows possible next tokens and their probabilities. The top floor shows the final prediction; guesses on earlier floors are only estimates. Running your own sentences needs the local Python model server.

![The model's next-token predictions for a sentence about Japan](docs/images/next-token.png)

### 3. Compare the same word in different sentences

"Bank" can mean a place for money or the side of a river. Choose **Same word, two meanings** to compare how the model represents it in each sentence. Links connect matching words; stronger links mean their representations are more alike.

![The word bank compared in two sentences on the same floor](docs/images/sentence-comparison.png)

### 4. Explore attention connections

Select a token to see which tokens it gives attention to. The lines show these connections. You can also inspect an **attention head**, one small part of the model that makes these connections. The model has 16 of them on every floor.

![Attention connections between tokens in a repeating color pattern](docs/images/attention.png)

### 5. Switch off a head and compare the result

Use **More → Remove a head** to compare the original run with a run where one attention head is switched off. See whether the prediction changes, then use **Reset** to return to the original. Saved experiments work without live inference; new experiments need the model server.

![The prediction after an attention head is switched off, compared with the original run](docs/images/head-removal.png)

### 6. Watch tokens move in Space view

Open **More → Space view** for another way to explore the same sentences. Each dot is a token, and each color is a sentence. Move through the layers to follow how the model's representation changes. Click a dot for its predictions and similar tokens.

This is a simplified 3D view of much larger sets of numbers, so distances on screen only tell part of the story.

![Space view with a selected token and its predictions](docs/images/space-view.png)

Open **Guesses by layer** to see how the next-token guess changes from one layer to the next.

![A table of next-token guesses across the model's layers](docs/images/layer-guesses.png)

### 7. Find related words and photos

In **Related words**, pick a word or search for a phrase. The selected word appears with eight related words and matching photos from the project's image collection. Click another word to keep exploring.

The percentages measure similarity, not the chance that a word is the correct answer. This map uses CLIP, a model that compares text and images.

![Related words and photos arranged around the selected word](docs/images/related-words.png)

### 8. Switch between UMAP and PCA

Use the **Layout** menu to choose UMAP or PCA. These are two ways to turn the model's numbers into a 3D map. UMAP emphasizes nearby groups; PCA shows the main directions of variation. Switching layouts moves the points but keeps the same words, photos, and similarity scores.

![The concept map using the PCA layout](docs/images/pca-layout.png)

## How it is built

| Framework or tool | What we used it for |
| --- | --- |
| HTML and CSS | Page structure, menus, controls, and styling |
| JavaScript | User interactions, scene updates, and connecting the interface to the data |
| Three.js and WebGL | Rendering the 3D scenes, camera controls, objects, and connections |
| GLSL shaders | Visual effects for points, connections, and animations |
| Python, PyTorch, and Hugging Face Transformers | Running Qwen3-0.6B-Base and collecting token representations, attention weights, and predictions |
| CLIP and Transformers.js | Creating word and image embeddings, including searches in the browser |
| UMAP and scikit-learn PCA | Converting embeddings into positions for the 3D concept map |

### The graphics work

- **Instancing.** The photos, the word tiles, and the floors and balls of the tower are drawn with instancing, and all the words of the map are one point cloud. Thousands of items cost a handful of draw calls.
- **Our own shaders.** The points, photos, tower, rings, sky, and flowing lines all use GLSL we wrote (`src/shaders/`), with a bloom pass for the glow.
- **Morphing on the GPU.** Every item carries two positions. Switching between UMAP and PCA, or moving words onto the rings, is one blend value changing in the vertex shader.
- **Generated geometry.** The tubes are built by hand: a ring of vertices swept along a curve (`src/scene/tube.js`).
- **Camera.** Flights use quaternion slerp for the turn, and the tower view works out its own distance so a floor always fills the free part of the screen (`src/lab/towerView.js`).
- **Picking.** Clicking a word is a ray cast written out by hand, with a tolerance in pixels (`src/interact/picker.js`).

For a file-by-file guide, read the [code tour](docs/CODE_TOUR.md). The [presenter notes](docs/NOTES.md) explain each step in plain words, and the [original proposal](proposal/) shows where we started.

## Future Improvements

- Host the model server, so that **Your text** and switching off any head also work on the web version. Today they need the local server.
- Add more language models and let the viewer compare two of them on the same sentence. The project uses one small model, Qwen3-0.6B-Base.
- Grow the Related words map beyond its 2,226 words and 612 photos.

## Common problems and solutions

**Q: I see the words and menus, but the 3D picture is missing or black.**
A: This sometimes happens in Safari. Open the page in Chrome. If you want to stay in Safari, try a hard reload with **Cmd + Shift + R**.

**Q: The page stays on "Loading…" or says it could not load `data/universe.json`.**
A: The wrong server is running, or the `data` folder is missing. Start the page with `python3 tools/serve.py` or `llm_server.py`, not with `python3 -m http.server`. If `data` is missing, see [Rebuilding the data](#rebuilding-the-data-optional).

**Q: The server says the port is already in use.**
A: Another server is still running. Stop it first, or start the plain server on another port with `python3 tools/serve.py --port 8001`.

**Q: The page looks half broken after I changed or pulled files.**
A: The browser is still using old files. Press **Cmd + Shift + R** (Mac) or **Ctrl + Shift + R** once.

**Q: "Your text" says it needs the local server.**
A: That is expected on the web version. Typing your own sentence runs the language model, which only happens when `pipeline/llm_server.py` is running on your computer. The saved examples work everywhere.

**Q: My first typed phrase in Related words takes a long time.**
A: The first new phrase downloads the CLIP text model (about 127 MB) into your browser. It is cached after that. Add `?lite` to the address for a smaller 64 MB version that is a little less exact.

## Authors and acknowledgment

- Aryan Kikaganeshwala
- Pratham Patel
- Sneh Rojivadia

We used the pretrained [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0) and [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) (MIT) models, [Three.js](https://threejs.org) (MIT) for 3D graphics, and [Transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0) to run CLIP in the browser. The photos are CC0 works from Wikimedia Commons; point at a photo in the app to see its credit.

We also used Claude Code to help with planning and implementation.

The code is released under the [MIT License](LICENSE).
