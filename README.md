# NeuroScope

CS460 Final Project

## What is NeuroScope?

NeuroScope is an interactive 3D website that helps you explore what happens inside a language model. Follow a sentence through the model, see its next-token predictions, and compare how it handles the same word in different sentences.

There are two places to explore: **LLM Lab**, which shows how a language model processes text, and **Related words**, which shows connections between words and photos using a separate AI model.

## Why we built it

Large language models (LLMs) have become powerful tools that many of us use every day. As three computer science students, we were curious about what happens after we type a question: how does a model process our words and decide what comes next?

When we started our CS460 project, we decided to turn that curiosity into something visual. We wanted people to explore these ideas by clicking, comparing, and watching changes, even if they have never studied AI.

## Frameworks and Tools Used

| Framework or tool | What we used it for |
| --- | --- |
| HTML and CSS | Page structure, menus, controls, and styling |
| JavaScript | User interactions, scene updates, and connecting the interface to the data |
| Three.js and WebGL | Rendering the 3D scenes, camera controls, objects, and connections |
| GLSL shaders | Visual effects for points, connections, and animations |
| Python, PyTorch, and Hugging Face Transformers | Running Qwen3-0.6B-Base and collecting token representations, attention weights, and predictions |
| CLIP and Transformers.js | Creating word and image embeddings, including searches in the browser |
| UMAP and scikit-learn PCA | Converting embeddings into positions for the 3D concept map |

## What you can explore

### 1. Follow a sentence through the model

Each floor of the tower is one layer, or processing step, in the model. Press **Play** or choose a floor to follow the sentence. Brighter points show where a word’s internal representation changes more.

![The full tower, with one floor for each model layer](docs/images/layer-tower.png)

### 2. See what the model predicts next

Choose an example or enter your own text through **More → Your text**. The model reads text in small pieces called **tokens**. A token can be a word, part of a word, or punctuation.

The prediction card shows possible next tokens and their probabilities. The top floor shows the final prediction; guesses on earlier floors are only estimates. Running your own sentences needs the local Python model server.

![The model's next-token predictions for a sentence about Japan](docs/images/next-token.png)

### 3. Compare the same word in different sentences

“Bank” can mean a place for money or the side of a river. Choose **Same word, two meanings** to compare how the model represents it in each sentence. Links connect matching words; stronger links mean their representations are more alike.

![The word bank compared in two sentences on the same floor](docs/images/sentence-comparison.png)

### 4. Explore attention connections

Select a token to see which tokens it gives attention to. The lines show these connections. You can also inspect an **attention head**, one small part of the model that makes these connections.

![Attention connections between tokens in a repeating color pattern](docs/images/attention.png)

### 5. Switch off a head and compare the result

Use **More → Remove a head** to compare the original run with a run where one attention head is switched off. See whether the prediction changes, then use **Reset** to return to the original. Saved experiments work without live inference; new experiments need the model server.

![The prediction after an attention head is switched off, compared with the original run](docs/images/head-removal.png)

### 6. Watch tokens move in Space view

Open **More → Space view** for another way to explore the same sentences. Each dot is a token, and each color is a sentence. Move through the layers to follow how the model’s representation changes. Click a dot for its predictions and similar tokens.

This is a simplified 3D view of much larger sets of numbers, so distances on screen only tell part of the story.

![Space view with a selected token and its predictions](docs/images/space-view.png)

Open **Guesses by layer** to see how the next-token guess changes from one layer to the next.

![A table of next-token guesses across the model's layers](docs/images/layer-guesses.png)

### 7. Find related words and photos

In **Related words**, pick a word or search for a phrase. The selected word appears with eight related words and matching photos from the project’s image collection. Click another word to keep exploring.

The percentages measure similarity, not the chance that a word is the correct answer. This map uses CLIP, a model that compares text and images.

![Related words and photos arranged around the selected word](docs/images/related-words.png)

### 8. Switch between UMAP and PCA

Use the **Layout** menu to choose UMAP or PCA. These are two ways to turn the model’s numbers into a 3D map. UMAP emphasizes nearby groups; PCA shows the main directions of variation. Switching layouts moves the points but keeps the same words, photos, and similarity scores.

![The concept map using the PCA layout](docs/images/pca-layout.png)

## Moving around

Rotate, zoom, and pan to explore the scenes. Use **Fit view** in Space view to bring the dots back into view, **Present** for a cleaner presentation, and **?** for help with the current tab.

Our graphics work includes interactive 3D objects, glowing points and lines, and smooth movement between views and layers.

## Running locally

<details>
<summary>Setup and launch commands</summary>

You need Python 3.12, `uv`, a modern browser, and an internet connection for the first setup. Run these commands from the repository folder:

```sh
cd pipeline
uv sync
uv run python fetch_images.py
uv run python build.py
uv run python build_llm.py
uv run python validate.py
uv run python llm_server.py
```

Open **http://127.0.0.1:8000**. The first setup downloads models and photos and prepares the map and saved examples, so it can take a while.

On later visits, just run:

```sh
cd pipeline
uv run python llm_server.py
```

To view the prepared examples without running the model, run this from the repository folder instead:

```sh
python3 tools/serve.py
```

Use one server at a time. Model files, caches, downloaded photos, and generated data stay out of Git; the scripts above recreate the required data.

</details>

## Group Members

- Aryan Kikaganeshwala
- Pratham Patel
- Sneh Rojivadia

## Credits

We used pretrained Qwen and CLIP models. We also used Claude Code to help with planning and implementation.
