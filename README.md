# NeuroScope
## CS460 Final Project

## Group Members

- Aryan Kikaganeshwala
- Pratham Patel
- Sneh Rojivadia

## About the Project

NeuroScope is an interactive 3D website for exploring how AI models represent words and images. We wanted to combine our interest in AI with the computer graphics concepts we learned in CS460.

The project has two main parts: a language model viewer and a concept map. Users can move around the scenes, select items, and explore relationships visually.

## What We Implemented

### Language Model Viewer

We show a language model as a tower, where each floor represents a model layer. Users can enter a sentence or choose a saved example and explore its tokens across the layers.

Users can select tokens, view attention connections, and inspect the model’s next-token predictions. They can also turn off an attention head and compare the result with the original run. Live prompts and these experiments use a local Python server.

### Concept Map

We display words and images in a shared 3D space using CLIP embeddings. Users can search for concepts, add an image, and explore related items.

The map supports UMAP and PCA layouts, with animated transitions between them. These methods reduce the embeddings to three dimensions so we can display them.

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

## Computer Graphics Features

We used perspective cameras, 3D transformations, interactive object selection, custom shaders, and bloom effects. Camera controls let users rotate, zoom, and pan around the scenes. Animated transitions help users follow changes between layouts and model layers.

## Credits

We used pretrained Qwen and CLIP models. We also used Claude Code to help with planning and implementation.
