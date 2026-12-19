# Code tour

A short guide to the code, file by file: what each file does, in what order things happen, and what to know before reading it.
Read it next to the code. Each part below covers one group of files.

## Pipeline: building the Related words data

These four Python files run on our own computer, not in the browser. They turn lists of words and a set of photos into the files in `data/` that the web page loads. The usual order is `fetch_images.py` (once), then `build.py`, then `validate.py`. All three use `common.py`.

Two ideas to know first:

- **A vector for every meaning.** The CLIP model turns a word or a picture into a list of 512 numbers, called an embedding. Things with a similar meaning get similar lists.
- **Similar means "points the same way".** We scale every vector to length 1. Then multiplying two vectors number by number and adding up (the dot product) gives their *cosine similarity*: close to 1 for the same direction, close to 0 for unrelated.

### `pipeline/common.py`: shared helpers

- Holds what more than one script needs: where the folders are, the names of the models, and a few small functions.
- `load_concepts` reads the word lists in `pipeline/concepts/`, one file per category, and skips repeated words.
- `load_clip` loads the model. `clip_text` and `clip_images` turn words and pictures into vectors.
- `clip_text` can put each word into several short sentences and average their vectors. `build.py` uses three ("dog", "a photo of dog", "the concept of dog"). The browser does the same, so both get the same numbers.
- `clip_text_layers` looks inside the model: it returns what the text part of CLIP holds at the start and after each of its 12 layers, not only at the end.
- `l2` scales vectors to length 1. `knn` finds each item's most similar items. `purity` measures how often those neighbours are in the same category. `centre` subtracts the average vector.
- Idea to know first: all CLIP vectors share a large common part. Subtracting the average (`centre`) removes it, and what is left shows the differences between concepts much better.

### `pipeline/fetch_images.py`: finding photos

- Run once, with an internet connection. It searches Wikimedia Commons for free (CC0) photos of about 200 everyday things, such as "dog" or "lighthouse". (Openverse can be chosen as the source instead.)
- The search terms are the block of words `QUERIES` at the top. Only terms that are also in our concept lists are used.
- For each term, in order: search, download the candidates (4 at a time), ask CLIP how well each picture matches "a photo of <term>", keep the best 3.
- A picture is skipped if it matches too weakly, or if it is nearly the same as one already kept for that term.
- Pictures are saved in `pipeline/raw_images/`. The list of kept pictures, with author, licence and source page, is saved in `pipeline/cache/images_selected.json` after every term.
- Idea to know first: a search engine only matches words in file names and descriptions, so some results do not show the thing at all. CLIP looks at the picture itself, so it can pick the ones that really do.

### `pipeline/build.py`: making the data files

- The main script. `main()` at the bottom is a numbered list of steps; read it first, then the function for each step.
- Step 1: turn every concept and every photo into a vector, and centre texts and images separately (their own average is subtracted from each).
- Step 2: for every item, find its 16 most similar items using the full 512 numbers. These are the "true neighbours".
- Step 3: make two 3D layouts. PCA keeps the three directions in which the concepts differ most. UMAP tries to keep similar concepts close together. Both are fitted on the words only; the photos are placed into them afterwards.
- For each layout a "trust" score is computed per point: how many of its true neighbours are still its neighbours in 3D.
- Step 4: make one more layout for each layer inside the text model, going from the last layer down to the first. Each layer's layout starts from the one above it.
- The web page reads the vectors, both UMAP and PCA layouts, the atlas and the credits. The Layout selector switches the map with the existing morph animation. The per-layer layouts, the neighbour table and the trust scores were used by views that have been removed from the page. `build.py` still writes them and `validate.py` still checks them; the neighbour table is also what the board is checked against.
- Step 5: write everything: the number arrays, one big picture with all photos as small tiles (the atlas), a larger preview of every photo, the credits, and `universe.json` with the labels and settings. It also writes `data/parity_fixture.json`, a few known vectors used to check that the browser computes the same numbers.
- Idea to know first: 512 numbers cannot be drawn, so they are squeezed into 3. Something is always lost when doing that, which is why we store the true neighbours and the trust scores next to the layouts.
- Second idea: every layout is shifted and scaled to the same size (nine in ten points within 100 units of the middle) and turned to face the same way as the others (`rotation_to_match`). This is what makes switching between layouts a small move and not a jump.
- Running it again on the same computer gives exactly the same files, because every random choice uses a fixed seed.

### `pipeline/validate.py`: checking the data files

- Run after `build.py`. It reads only the files in `data/`, like the web page does, and checks that they fit together.
- `main()` reads the counts from `universe.json` (how many items, how many numbers per vector, how many layers) and then calls one function per group of checks.
- It checks that each file has the right size, that no number is missing or infinite, that vectors have length 1, that layouts have the expected size, and that every photo has a tile, a preview and a credit with a free licence.
- It also picks 50 items at random, finds the most similar item for each from scratch, and compares that with what is stored.
- `check_related_words` checks the board: for every one of the 2,226 words it works out the 8 most similar words again and compares them with the stored neighbour table, checks that every similarity fits the board's scale (between 0 and 1), and that the 8 are in order.
- `check_related_photos` is about the photo row. It prints how many words have 3, fewer or no photos above the 20% cut-off (for information), and checks that a word's best photo is much less similar than its nearest word (the reason photos are not put on the board), and that each of the five start words is a stored word with at least two photos.
- Each check prints `ok` or `FAIL`. If anything failed, the script ends with an error, so a broken build is noticed.
- Idea to know first: the binary files are just long rows of numbers with no header. `universe.json` is the only place that says how to read them, so the two must always agree.

## Pipeline: the language model

These files run a small language model (Qwen3-0.6B, 28 layers) on our own computer and record what happens inside it while it reads a sentence. The recordings are the "trace" files in `data/llm/` that the Lab page draws as a tower: one floor per layer, one column per token (a token is a word or a piece of a word). `llm_trace.py` does the work; `build_llm.py` uses it to write the recorded examples, `check_llm.py` uses it to test them, and `llm_server.py` uses it to trace sentences typed on the page. `spike.py` and `tools/serve.py` are two small helpers that do not use the language model.

Three ideas to know first:

- **A hidden state is the model's notes on one token.** For every token the model keeps a list of 1,024 numbers. Each of the 28 layers reads these lists and adds to them. We record the list before the first layer (floor 0) and after every layer, so a sentence of 6 tokens gives 29 x 6 lists. Two lists are compared by their *cosine similarity*: 1 means they point the same way, 0 means they are unrelated.
- **Reading a guess off a layer.** At the very top the model turns the last token's list into a probability for every possible next word. We apply that same last step to the list of *every* layer (this is called the "logit lens"). It shows what the model would answer if it had to stop at that floor, and so on which floor the final answer first appears.
- **Switching a head off.** Inside every layer, 16 "attention heads" each look back at earlier tokens and each write a part of the layer's update. Switching a head off means setting what that one head writes to zero and letting the rest of the model run as usual. Comparing this run with the untouched one shows what the head was contributing.

### `pipeline/llm_trace.py`: running the model and packing a trace

- The shared module: the three scripts below import it. The constants at the top are the limits (4 sentences, 24 tokens each) and how numbers are stored in a file.
- `load_llm` loads the model. `run_sentence` is one run of the model on one sentence (a "forward pass"). It returns a dictionary of arrays: the hidden states, the attention weights of every head, and the top 5 next-word guesses read off every layer (`logit_lens`).
- A "hook" is a function PyTorch calls while the model runs. Two are used: `forward_pass` uses one to catch the last layer's output before the model normalises it, and `switch_head_off` uses one to zero what a single head writes. `head_slice` finds which columns belong to that head.
- `trace` turns the runs of one to four sentences into one file. In order: put all tokens side by side, mark the first token of each sentence, compute the numbers the page needs (`trace_arrays`), write a JSON header (`meta`), and `pack` both.
- The numbers: 3D positions for the Space view (`shared_projection`), how alike every pair of tokens is (`cosine_matrices`), and how far each token's list turned from one layer to the next (`change_matrix`, shown as an angle by `change_degrees`).
- `shared_projection` squeezes the 1,024 numbers into 3 with PCA: it keeps the three directions in which the lists differ most. One set of three axes is used for every layer, so the floors can be compared with each other.
- `change_summary` picks the scale the page uses for that turning. `answer_floor` finds the floor from which the top guess is the final answer and stays it.
- `intervene` runs a sentence twice, once with a head switched off and once untouched, and packs both into one trace so the page can show them together.
- `pack` writes the file format (`.nst`): 4 bytes with the length of the header, the JSON header, then the arrays as raw numbers, each starting at a multiple of 8 bytes. `unpack` reads it back.
- Idea to know first: the first token of every sentence behaves unlike the others (its list becomes very long and then stops changing). It is recorded as it is, but left out when axes and scales are chosen, so that it does not hide everything else.

### `pipeline/build_llm.py`: writing the recorded examples

- Writes `data/llm/`: one trace file per example, a few extra traces with one head switched off, and `index.json`, the list the page reads. With these files the Lab works without any server.
- `EXAMPLES` at the top is the content: for each example its sentences, a note, and a "story" of at most four short captions, each tied to one floor and one token.
- `main()` is the list of steps: load the model, empty the folder, call `build_example` for every example, write the index.
- `build_example`, in order: run every sentence, tidy the story (`resolve_story`), check the claims (`verify`), write the trace, record the heads that are switched off (`record_interventions`), print a summary to read.
- `verify` is the important part. Every number or word quoted in a note or caption ("least alike at floor 9: 53%", "Tokyo from floor 24") is tested against the real run by an `assert` in `verify_bank`, `verify_capital` and so on. If the model did not do what the text says, the build stops.
- `pick_interventions` decides which heads to record. It switches off each of the 448 heads in turn and measures how much the probability of the model's answer changes. It keeps the head that lowers it most, the head that raises it most, and any head a story points at.
- Idea to know first: the captions were written after looking at the numbers, and the asserts keep the two together. Changing a sentence or the model means the asserts must be measured again.
- Running it again on the same computer gives exactly the same files.

### `pipeline/check_llm.py`: checking the numbers

- Run after `build_llm.py`. It loads the model, runs a few sentences again and tests the facts the Lab relies on. Each test prints `ok` or `FAIL`; any `FAIL` ends the script with an error.
- `main()` is the list of sections, in the order they are printed. Each section is one function named `check_...`. Some hand a result to the next one (for example the trace that later sections read).
- First the raw material: the hidden states have the right shape and floor 0 is exactly the input (`check_hidden_states`), every row of attention adds up to 1 and no token looks at a later one (`check_attention`), and the guess read off the top layer equals the model's real output (`check_logit_lens`).
- `check_causality`: the same word starts with the same list in two sentences and ends with a different one, and two sentences that are equal up to the last word have equal lists up to there.
- Then what the tower draws: the turning between layers and its scale, attention averaged over the 16 heads, the "how alike" meter, the floor where the answer appears, and the answer card. Each is worked out again from a fresh run and compared with what the trace file stores.
- `check_head_off` shows that switching a head off removes exactly what that head writes: the layers below are unchanged bit for bit, the layers above change.
- `check_example_list` reads `data/llm/index.json` like the page does. `print_measurements` at the end only prints numbers; they are what the page's default settings were chosen from.
- Idea to know first: a check compares two ways of getting the same number, one from the model directly and one from the file the browser will load. If they agree, the picture on the page is the model's real behaviour.

### `pipeline/llm_server.py`: the optional local server

- Serves the site like a plain web server and also runs the model, so the Lab can trace any sentence typed into it. Without it the site still works with the recorded examples.
- Built with FastAPI. Three addresses: `GET /api/health` (tells the page the model is there), `POST /api/trace` (sentences in, one trace out) and `POST /api/intervene` (one sentence, a layer and a head in; a trace with the head switched off out).
- `TraceRequest` and `InterveneRequest` describe what a request must contain; anything else is refused with status 422 before the model runs. A layer or head that the model does not have is refused with the same status.
- `main()`: read the options, stop if the port is already taken (`port_in_use`), start loading the model in the background, start the server.
- `get_llm` loads the model the first time it is needed. `lock` makes sure only one request uses the model at a time.
- Everything else is the static site: the folders in `STATIC_FOLDERS` and `index.html`. `always_revalidate` adds a header to every answer that tells the browser to check for newer files, so an edited JavaScript file is picked up on the next reload.
- Idea to know first: the server listens only on this computer (127.0.0.1). The trace it sends has exactly the same format as the recorded files, so the page draws both with the same code.

### `pipeline/spike.py`: early measurements for the concept map

- An experiment from the first day, kept for reference. It answers three questions ("gates") about the CLIP model before the concept map was built on it. It only prints numbers; it writes no files.
- `main()` loads the concept lists and CLIP, then runs the three gates in order.
- `gate_1_cluster_quality`: are concepts of the same category near each other? It prints "purity" (the share of a concept's 10 nearest neighbours that are in its own category) for three ways of wrapping a concept in a sentence, and for a second text model (MiniLM) as a comparison.
- `gate_4_fusion`: blend two concepts, for example "human" and "robot", and print the concepts nearest to the blend. `slerp` does the blending along the arc between the two vectors, so the blend keeps length 1.
- `gate_5_layers`: the same purity after each layer of CLIP's text model, for two ways of turning the token vectors of a text into one vector.
- Idea to know first: the numbering has gaps on purpose. Gates 2 and 3 need images and a browser and are done elsewhere (`build.py`, `tools/parity.html`).

### `tools/serve.py`: a plain static server

- Serves the project folder on `http://127.0.0.1:8000` with nothing but Python's standard library. No model: the Lab then offers the recorded examples only.
- `Handler` is Python's ready-made file server with three small changes, one per method.
- `__init__` makes it always serve the project folder (`ROOT`), whichever folder the script is started from.
- `end_headers` adds the header `Cache-Control: no-cache` to every answer.
- `log_message` prints a request only when it failed (status 4xx or 5xx), so the terminal stays quiet while the page loads its many files.
- `main()`: read `--port`, stop with a message if the port is already taken (`port_in_use`), then serve until stopped with Ctrl+C.
- `port_in_use` tries to connect to the port on both addresses that "localhost" can mean (127.0.0.1 and ::1). Two servers on the same port number, one on each address, would otherwise look like a half-working page.
- Idea to know first: `no-cache` does not mean "never keep a copy". It means "ask the server whether the copy is still current before using it". Without it a browser can go on using old JavaScript after a file was edited.

## The LLM Lab in the browser

These nine files are the part of the LLM Lab that reads a recorded run of the language model and draws it. `trace.js` reads the file. `tower.js`, `tiles.js` and `tower.glsl.js` draw the main view, the "tower": one floor per layer of the model, with the words of the sentence on every floor. `lab.js` loads the examples and switches between the views, and together with `tokenScene.js` it is also the older "Space view". The controls of the tower (buttons, captions, camera) are in `towerView.js`; the answer card and the "how alike" meters it places on the screen are `card.js` and `meters.js`.

Three ideas to know first:

- **A trace file holds one finished run of the model.** The model was run on a few sentences on our own computer (`pipeline/llm_trace.py`) and everything we want to show was saved in one `.nst` file: the sentences cut into tokens (words or pieces of words), and for every token on every layer how much it changed, how similar it is to every other token, where it "looks" (attention) and what the model would guess as the next word. The browser only looks these numbers up. It never runs the model and never changes a value.
- **Position means only word order, floor and sentence.** In the tower, left to right is the order of the words, up is the layer (floor 0 is the input, the top floor is the output), and front to back is which sentence it is. No measured number moves anything sideways. (The one small exception is that a word tile is lifted a little off its floor.)
- **Everything measured is shown by brightness, colour or thickness.** How much a token changed is how bright it is and how thick the column below it is. How much one word looks at another is how amber that word's tile is. How alike the same word is in two sentences is how thick and bright the bridge between them is. Selection is never shown by brightness: it is a ring or a white frame.

### `src/lab/trace.js`: reading a trace file

- `parseTrace` opens a `.nst` file. The file starts with 4 bytes that say how long the text part is. Then comes that text (JSON: the sentences, the sizes, and a list of where every array is), then the arrays as raw numbers. The arrays are not copied; each one is a typed view on its part of the file.
- The `Trace` class wraps the result. `L` is the number of layers, `H` the number of attention heads per layer, `N` the number of tokens. `tokens` is one flat list of all tokens of all sentences; a token's place in it is its "token index", which the other files use everywhere.
- Every other method is a small look-up: `change` and `turn` (how much a token changed on the way up to a layer, as a number and as an angle in degrees), `changeShare` (the same as a value from 0 to 1, which is what gets drawn), `cos` (how similar two tokens are), `attention` and `attentionRow` (where a token looks), `lens` (the model's top guesses for the next word at a layer), `twins` (the same word in other places), `answer` (the model's real next word and the floor where it first appears).
- At the bottom are three small helpers for showing a token as text, for example making a leading space visible.
- Idea to know first: every array is one long flat list. A value that belongs to (layer, token) sits at index `layer * N + token`. Arrays with more parts continue the same way, for example the cosine of tokens a and b on a layer is at `(layer * N + a) * N + b`.
- Second idea: cosine similarity says whether two lists of numbers point the same way (1 = same direction, 0 = nothing in common). The pipeline computed it from the model's full 1024 numbers per token and stored it as a whole number (cosine times 32767). `cos` only divides by 32767 again. `turn` goes the other way: the file stores "1 minus the cosine between a token's state on this layer and on the layer below", and the arc cosine of that cosine is the angle the state turned by.

### `src/lab/tower.js`: the 3D scene of the tower

- `TowerScene` holds everything that is drawn in the tower: the floors, one sphere per token per floor, a column from each sphere to the one above it, the bridges between two sentences, the thin attention lines, and the word tiles (made by `tiles.js`).
- The constants at the top are the sizes of the frame (distance between floors, width of a letter, gap between two rows) and the few numbers that turn a data value into a radius.
- The constructor makes what never changes: the materials, the two rings, the line buffer and the tiles. `setTrace` is called for every new trace. It reads as a list of steps: lay out the tokens along the sentence (`_layoutTokens`), make meshes that are big enough (`_makeFloors`, `_makeSpheres`, `_makeColumns`), then choose which sentences to show (`setTowers`).
- `_rebuild` writes the positions and values into the meshes: for each shown sentence its floors (`_writeFloors`), then its spheres and columns (`_writeSentence`). All spheres are one "instanced" mesh: one shape drawn many times, each with its own position, colour and glow, which is much faster than many separate meshes.
- `position(token, layer)` is the one place that decides where something is: x from the word's place in the sentence, y from the floor number, z from the row of its sentence. `_column` turns "how much the token changed" into the radius and brightness of a column, in a straight line.
- `bridgePairs` and `_rebuildBridges` join the same word in two rows on every floor. The radius and brightness of a bridge are the cosine similarity of the two states on that floor; a cosine of 0 or less gets no bridge.
- `attentionOn(layer)` asks the trace where the selected token looks on a floor and returns a list with the exact shares. `_colourTiles` turns those tiles amber and `_drawLines` draws one thin curved line from each of them to the selected tile. A line is a Bezier curve that bows upwards, higher the further apart the two tiles are, so that lines do not run through each other.
- `update` runs once per frame. Each part (`_updateTilesAndSpheres`, `_updatePickable`, `_updateAttention`, `_updateBridges`, `_updateRings`) first builds a short text "key" from the things it depends on, such as the floor and the selected token, and does its work again only if that key has changed since last time. So a frame in which nothing changed costs almost nothing.
- Idea to know first: an "intervention" trace holds the same sentence twice, once with one attention head switched off and once untouched. The changed run is drawn as the tower. The untouched run is drawn behind it as a darker "ghost", only from the changed floor up, because below that floor the two runs are identical.
- Second idea: seen from far away (the whole tower) the tokens are spheres; when the camera is parked at one floor, that floor shows word tiles and the spheres are hidden. `tilesOn` says which of the two it is, and it is set by `towerView.js`.

### `src/lab/tiles.js`: word tiles on the floor in focus

- `WordTiles` draws every token of the floor in focus as an upright slab with its word written on the front.
- `setWords` is called when the sentences change. It draws all the words once with the ordinary 2D canvas into one picture (`drawWordAtlas`) and uses that picture as the texture of every tile; each tile shows its own rectangle of it. All tiles are one instanced mesh.
- `setShares` gives every tile its value for the floor that is shown (how much its token changed, 0 to 1). The value sets how bright the tile is and how far it is lifted off the floor. `setAmber` says how amber each tile is (attention), and `setMarks` puts a frame on the selected tile and the tile under the pointer.
- `topOf`, `footOf` and `centreOf` give points on a tile, so that lines and small notes can be attached to it.
- `pick(ray)` finds the tile under the mouse without any library help: every tile faces the viewer, so its front is a rectangle in a plane of constant z. The ray from the camera reaches that plane at one point, and the tile is hit if the point lies inside its rectangle. The nearest hit wins.
- Idea to know first: brightness and lift show the same number on purpose, so the tile that changed most stands out twice. Where a tile stands and how wide it is only say which word it is.
- This file was already written in the plain style and was not changed in this pass.

### `src/lab/towerView.js`: the controller of the tower

- The tower shows one sentence going through the language model: one floor per layer, one column per word. This file does not draw the 3D objects (that is `tower.js`). It decides what is shown and reacts to the viewer: where the camera stands, which floor and which word are in focus, and everything written over the picture.
- Idea to know first: the class `TowerView` remembers a small state, and everything else follows from it. The main parts are `floorTarget` (the floor we want), `scene.floor` (the floor shown right now, which follows smoothly), `pose` (`'overview'` for the whole tower or `'floor'` for close up), `scene.selected` (the word in focus), `scene.head` (which attention head), `compare` (a second sentence as a second row) and `story` (set while the guided ride is playing).
- Second idea: nothing is drawn directly when the state changes. A method changes the state, and the next frame brings the screen up to date. To avoid writing the same HTML 60 times a second, each part has a "key": a short text made of what it depends on (for example floor, word and head for the drawer). It is written again only when its key is a new one.
- The numbers at the top are all the settings: camera angles, how much screen is kept free, how long camera moves take, how scrolling is counted, sizes of labels. The top comment lists the order of the sections.
- **When an example is loaded**, `lab.js` calls `setTrace`. It goes back to one row and floor 0, hands the trace to the 3D scene, selects the last word, sets the question above the tower, makes the labels of the sentence (`_labels`), flies the camera to the whole tower (`overview`) and writes the controls (`render`).
- `render` writes the control strip (example buttons, floor up and down, Play, a note, the row for your own text), then the tower's part of the More menu (`_renderMore`) and the ruler with one mark per floor (`_rulerHtml`). Each piece of HTML has its own small method, and `_listenToStrip` says what the buttons do.
- **The camera** has two poses. `overview` frames the whole tower and `_floorPose` frames one floor from a little above. Both give a box to `_fitPose`, which finds where the camera must stand so that the box just fills the part of the screen that the page's controls leave free (`_free`).
- The maths in `_fitPose`: each corner of the box is projected onto the picture by hand (its sideways and upward parts divided by its depth times the tangent of half the field of view). Then the aim is moved until the box is centred, and the distance is scaled until it fits. With perspective the near side of a box grows faster than the far side, so one correction is not exact. The loop repeats it 20 times and each pass gets closer.
- **On every frame**, `update` runs six steps in order: (1) `_advanceRide` moves the wanted floor if Play or the story is running; (2) `_followFloor` lets the shown floor and the camera glide a share of the way towards it; (3) `_updateScene` tells the 3D scene to draw word tiles (close up) or small spheres (whole tower); (4) `_updateLabels` keeps the percentages, row names and short explanations at their places; (5) `_updateForFloor` writes the floor number, the answer cards, the "how alike" meters and the drawer again if their key changed, and puts the cards and meters at their places; (6) `_updatePlayButton` switches the button between Play and Pause.
- **When the viewer clicks** in the picture, `app.js` (through `lab.js`) first asks `pick` what is under the pointer: a word tile, a sphere, or an attention line. Lines are thin, so `_pickLine` measures on screen how many pixels the pointer is from each line. The answer goes to `select`: a word becomes the selected word and opens the drawer, and a line goes to `_chooseLine`, which works out the attention head behind it and offers to remove that head.
- **Keys and scrolling**: `_onKey` handles the arrows (floor up and down, word left and right), Space (Play), O (whole tower), `[` and `]` (attention head), C (second row) and Delete (remove the chosen head). `_onWheel` moves one floor per notch of a mouse wheel. A trackpad sends many small steps, so they are added up and one swipe moves exactly one floor.
- **The story ride**: `startStory` plays the captions stored with the example. `_storyStep` arrives at a step (its rows, its word, its head, its floor and its caption). `_storyFrame` holds the caption for a few seconds and then glides to the next step's floor, starting and stopping gently. `firstLook` plays it once by itself on a first visit, up to the floor where the answer appears. Any click, key or scroll calls `stopStory` and hands control back.
- **The drawer** (`_drawer`) lists numbers for the selected word on the current floor: how much it changed, the model's next-word guesses, the words it looks at, and how alike it is to the same word in another sentence (with a small line chart over all floors, `_sparkline`).
- **Removing a head**: `removeHead` asks `lab.js` to show the model's run without one attention head. Afterwards the note in the strip says what changed, the two rows are named "before" and "after" (`_makeHints`), and the answer card adds what the untouched model guessed (`_guessBefore`).
- Good to know: some names are short because the browser tests read them and they could not be renamed (`story.i` is the number of the story step, `story.t` the seconds spent on it, `camFloor` the floor the camera is framed on). They are explained where they are set, in the constructor.

### `src/lab/card.js`: the answer card

- At the end of the sentence a card says what the model would write next if it were read out on the current floor: the top guess with its probability, and up to two runner-ups as smaller bars. All bars use the same scale, 0 to 100 %.
- Idea to know first: a card is ordinary HTML laid over the 3D picture. On every frame its 3D anchor point is projected with the camera (`screenPoint`) and the card is moved to that place with a CSS transform.
- `AnswerCards` keeps a list of card elements. `setCount` adds or removes elements until there are as many as sentences shown, `setContent` fills one card, and `place` moves it.
- `place` also keeps a card on screen: it is pushed back inside the free area and away from the right edge, not drawn under the controls. It returns the height of the card's top edge, so that the card of the row behind can be kept above it.
- `cardHtml` builds the HTML of a card from a plain object (`heading`, `guesses`, `note`, `before`), and `barHtml` makes one bar. `towerView.js` decides what goes into that object (`_cardContent`); this file only shows it.
- `guessWord` spells out tokens that would look empty or broken, for example "(a space)" or "(a new line)". `percent` turns 0.47 into "47%".

### `src/lab/meters.js`: the "how alike" meters

- When two sentences stand as two rows, a small meter sits between every pair of matching words (the same word in both rows). It shows one number: how alike the model's two internal states of that word are on this floor.
- Idea to know first: the number is the cosine similarity of the two states (do the two lists of numbers point the same way?), which the pipeline computed and stored in the trace. Nothing is computed here. It is written as a percentage: 100% means the same direction, 0% nothing in common.
- `AlikeMeters` works like the answer cards: `setCount` makes the right number of elements, `setValue` writes the text and sets the length of the bar, and `place` centres a meter on a 3D point using `screenPoint` from `card.js`.
- With more than three meters each one is written short ("53%" and not "53% alike"), so that they do not cover each other.
- `towerView.js` chooses the pairs (`_fillMeters`) and where each meter sits (`_placeMeters`: nearer the back row, where the front tiles do not cover it).

### `src/lab/lab.js`: loading examples and the Space view

- `Lab` is the controller of the whole LLM Lab. It owns the current trace and the two views: the tower (`this.tower`, in `towerView.js`) and the older Space view (`this.scene`, in `tokenScene.js`). `this.kind` says which one is showing. Most actions start with "if the tower is showing, pass this on to the tower".
- First part of the file, loading: `enter` loads `data/llm/index.json` (the list of examples) and the first example. `loadExample` fetches one `.nst` file and hands it to `setTrace`, which gives the trace to both views.
- `probeServer` asks whether the optional local server (`pipeline/llm_server.py`) is running. With it, `runCustom` can send typed sentences to be traced live. Without it the page still works: it then only shows recorded files.
- `removeHead` shows what happens when one attention head is switched off. If that removal was recorded it loads the recorded file, otherwise it asks the server. The untouched trace is kept in `this.base`, so that `resetIntervention` can go back to it.
- Second part, the Space view's actions: `setLayer`, `play`, `select`, `frame` (move the camera to fit the tokens) and a few switches. `update` runs once per frame: it lets the shown layer glide towards the chosen layer (`_advanceLayer`), updates the scene, and moves the word labels to their tokens (`_placeLabels`).
- Third part, the Space view's HTML. `renderContext` writes the side bar (`_renderSide`) and the layer slider (`_renderLayerBar`) and connects the buttons (`_wireContext`). `renderPanel` writes the panel of the selected token from four pieces: attention (`_attentionHtml`), the model's guesses for the next word (`_lensHtml`), the same word in other sentences with a small chart (`_twinsHtml`, `_sparkline`) and the most similar tokens (`_nearestHtml`). `drawHeatmap` paints the attention of the whole sentence as a grid of squares, and `renderLens` writes the table of guesses for every layer and position.
- Idea to know first: the HTML is written as text and replaced as a whole whenever something changes, and the buttons are connected again each time. To avoid doing this every frame, `update` builds a short key (layer, selected token, attention settings) and writes the panel again only when the key has changed.
- Second idea: "logit lens" means reading the model's answer early. Normally only the last layer is turned into a guess for the next word; here the same read-out is applied to every layer, to see on which floor the final answer first shows up.

### `src/lab/tokenScene.js`: the 3D scene of the Space view

- `TokenScene` draws the older view: every token is a sphere placed by a 3D projection of its state (the positions come straight from the trace file), and moving the layer slider moves the spheres.
- The constructor makes the spheres (one instanced mesh with the planet shader), a small "sun" that marks the selected token and is also the light, the tubes for reading order and attention, and three axis lines. `setTrace` colours the tokens by sentence and makes room for their paths.
- `update` runs once per frame: `_computeCurrent` works out where every token is for the current layer, `_updateSpheres` places and sizes the spheres, `_updateSun` moves the sun and the light, `_updateReadingOrder` draws one thin tube per sentence through its words, then the paths and the attention arcs are brought up to date.
- `layerPosition` reads a token's position on a whole layer. For a slider value between two layers, `_computeCurrent` blends the two positions in a straight line. This is only for a smooth picture: the model has no "layer 7.4".
- `_rebuildTrajectories` draws the path of a token through all layers as straight pieces from layer to layer. `_rebuildArcs` draws a curved arc from the selected token to every token it looks at; a stronger attention weight gives a thicker and brighter arc.
- Idea to know first: a sphere's radius grows with its distance from the camera (`_unitAt`), so it always covers the same number of pixels. Zooming in therefore pulls a tight group of tokens apart instead of blowing them up into one blob.
- Second idea: a few tokens (usually the first token of a sentence) lie very far from all the others. `layerPosition` pulls such a token back to a fixed distance and reports it as "off scale"; it is then drawn at half size at the edge, so that one outlier does not shrink everything else to a dot.

### `src/shaders/tower.glsl.js`: the tower's shaders

- Holds the GLSL code of the tower as text: a vertex shader (where each corner of a shape goes on screen) and a fragment shader (what colour each pixel gets) for five things: floor, token sphere, column, ring and word tile. `tower.js` and `tiles.js` hand these texts to Three.js.
- Floor: a see-through rectangle with a grid and a border. The floor the viewer is on is drawn brighter; close up, the other floors keep only a faint border.
- Token sphere: ordinary lighting to make it look round (Lambert for the light side, Blinn-Phong for a small highlight, a rim so the outline shows) on a deliberately dark surface, plus light the sphere gives off itself. That emitted light is the data value times a constant, so twice the change is twice the light.
- Column (also used for bridges): light that is added to the picture, as bright as a base value plus a gain times the data value. A sine around the tube makes it look round.
- Ring: a flat square that faces the camera; only the pixels between an inner and an outer radius are coloured.
- Tile: a lit slab whose brightness is the data value, the word from the texture on its front face, an amber tint for attention, and a frame for the selected or hovered tile.
- Idea to know first: `fwidth(x)` tells how much a value changes from one pixel to the next. Dividing a distance by it gives the distance in pixels, and blending an edge over about one pixel is what makes grid lines and ring edges smooth instead of jagged at any zoom (anti-aliasing).
- Second idea: `uCut` is a height and a range. Pixels further than that range from that height are simply not drawn. This is how, close up, only the floors near the viewer stay visible. Nothing that shows data is ever dimmed with distance, because here brightness is data.

## The app shell and the Related words tab

These files run in the browser. They load the data that the pipeline made, draw the Related words tab (a board with one word in the middle and its 8 most similar words around it, in front of a dim map of every word and photo), and connect the search box and the buttons to it. The LLM Lab (in `src/lab/`) is a second view inside the same app and is covered in its own part.

Three ideas to know first:

- **One object owns everything.** `main.js` makes one `App` (in `app.js`). It owns the renderer, the camera and both views (Related words and the lab). The user-interface files never touch the 3D scene themselves: they call methods of the app (`app.select`, `app.setMode`, ...) and listen for its events (`bus.on('select', ...)`).
- **Every point has two positions, and the shader draws a mix of them.** The graphics card holds position `a` and position `b` for every item, and one number `mix` from 0 to 1. To move the 8 words onto the board, the code writes the board positions into `b` and lets `mix` run from 0 to 1. Going back to the map works the same way.
- **Similarity is always measured in all 512 numbers.** The 8 words and the photos come from the full vectors (a dot product of two vectors of length 1 is their cosine similarity). The 3D map is only a rough picture of that, which is why it is a backdrop and the board is the measurement.

### `src/main.js`: starting the app

- `main()` reads as a list of steps: load the data (moving the loading bar), make the app and the lab, connect the user interface, decide which tab the link opens, start the frame loop, remove the loading screen, then apply the link.
- `linkOpensMap` decides which tab opens. The app opens on the LLM Lab; a link that names something on the Related words tab (`?select=`, `?q=`, `?mode=explore`, ...) opens that tab. So does an old link to a view that was removed (`?fusion=`, `?lens=`, `?honesty=`, ...).
- `namesAWord` says whether the link itself chooses what to show. If it does not, the first look starts (the page picks "dog" after two seconds).
- `applyDeepLink` puts the app into the state the address asks for: `applyWordsLink` for the Related words tab (`?select=`, `?q=`, `?fly=`), `openLab` for the lab (`?trace=`, `?floor=`, `?token=`, `?cut=`, ...). `openLab` first waits until the lab has loaded its first example.

### `src/app.js`: the app

- The class `App` builds the scene (`_buildScene`), the labels, camera control and picking (`_buildInteraction`), and then runs the frame loop (`_loop`). Its constants are at the top of the file.
- `_loop` runs once per frame: move the morph forward, update the camera, copy the shared numbers (`uMix`, `uTime`, `uScale`, `uFocus`) into the shaders, update every scene object, draw, and send the `frame` event.
- `select(index)` is the centre of the tab. It asks the universe for the 8 most similar stored words and for the photos that match, then `_showBoard` moves the words onto the board, shows the rings and the photo row, picks the five region names, and flies the camera to a fixed place in front of the board.
- `_refreshStates` lights the chosen word and its 8 words, writes their labels ("puppy 69%"), and dims everything else.
- `choosePhrase(text)` handles text typed by the viewer. A stored word is simply chosen. Anything else is turned into a vector by the CLIP model in the browser (`src/ai/`), added as a new star, and chosen. Its label says "computed in your browser". Nothing is saved.
- `_canPick` is what makes the map a backdrop: photos can never be clicked, and while a word is chosen only its 8 words can.
- Pointer handling is in `_onPointerDown`, `_onPointerMove`, `_onPointerUp`: a press that moves less than 5 pixels is a click. Hover picking runs at most once per frame. Any input anywhere on the page stops the slow turn of the camera.
- `setMode` opens one of the two tabs, `'llm'` or `'explore'`. Any other name (from an old link) opens Related words.
- Idea to know first: the app is the only place that changes `state.mode` and `state.selected`. Everything else reads them.

### `src/core/state.js`: shared state and small helpers

- `bus` is a very small event system: `bus.on(name, callback)` to listen, `bus.emit(name, data)` to tell everyone. It lets the user interface react to the app without the app knowing who listens.
- `state` is one plain object with what is shown now: the tab, the chosen and the hovered item, the 8 words, the photos and the time.
- `easeInOut` turns a steady 0-to-1 into one that starts and ends gently.
- `escapeHtml` makes text safe to put into HTML. Everything a user typed goes through it.

### `src/core/renderer.js`: renderer, camera and glow

- `createRenderer(canvas)` makes the WebGL renderer, the scene, the camera and the bloom pass (the glow around bright things), and returns them in one object.
- `resize` keeps the picture as large as the window. `updateScale` computes `view.scale`: how many pixels one world unit covers at a distance of 1. The star shader and the picker both need this number.
- Idea to know first: with a perspective camera, something twice as far away looks half as big. `view.scale / depth` is the size in pixels of one world unit at that depth.

### `src/data/loader.js`: loading the data files

- `loadUniverse(onProgress)` fetches `data/universe.json`, then the vectors, the averages, both map layouts (UMAP and PCA) and the photo credits, and reports progress from 0 to 1 for the loading bar.
- `fetchDataFile` tries a download up to three times with a short wait in between, so one network hiccup does not break the page.
- `fetchNumbers` turns a binary file into a `Float32Array`: the files are just long rows of numbers, and `universe.json` says how to read them.

### `src/data/embeddings.js`: the vector maths

- `normalize` scales a vector to length 1.
- `centre` subtracts the average vector and normalises again: the same step the pipeline does, so that a vector made in the browser fits the stored ones.
- `Space` holds all vectors in one long array. `sims(query)` gives the similarity of the query to every item (a dot product each); `topK(query, k, skip)` gives the `k` most similar ones.
- `place` gives a new vector a 3D position: the weighted average of where its 8 most similar words sit, with more weight for the more similar ones. It is used for a typed phrase.

### `src/scene/universe.js`: all the items and the morph

- `Universe` owns every per-item array: the vectors, the map positions, the colours, the kind (word, photo or typed phrase) and the state. The arrays have room for 192 typed phrases.
- `morphTo(layout, seconds)` starts a move to other positions; `update(dt)` moves it forward each frame. `cur` is the same blend computed in JavaScript, for picking and labels.
- `nearestWords(vector, count, leaveOut)` gives the most similar stored words, and `nearestPhotos(vector, count)` the stored photos at or above the 20% cut-off. Both use `_rank`, which ranks one kind of item at a time: similarities between a word and a photo are on a lower scale than between two words.
- `addPhrase(label, vector, now, layout)` puts a typed phrase in: `place` gives it a position in both layouts among its most similar words, and `_voteCategory` gives it the colour of the category of its 5 most similar words.
- `centroids()` gives the middle and the spread of each category; the nebulae and the region names use it.

### `src/scene/board.js`: the board

- `distanceFor(similarity)` is the one rule of the board: distance from the middle = 30 × (1 − similarity). `percent(similarity)` writes a similarity as "69%".
- `layoutFor(home, centre, neighbours)` copies the map positions and moves only the 8 words: each one goes to its distance, in the direction of one of 8 fixed spots (`WORD_ANGLES`). The angle means nothing; it only spreads the words out. Four spots are on the left and four on the right, and the four most similar words (the ones closest to the middle) get the spots at the left and right, where labels have the most room.
- The rings are one flat square with a shader (`shaders/board.glsl.js`). `ringLabels()` gives the five labels 80% to 0%, each written at its own ring.
- `show`, `hide` and `update` fade the rings in and out.

### `src/scene/photoRow.js`: the photos under the board

- Up to three flat squares in the 3D scene, each textured with its own rectangle of the atlas. They are not HTML images.
- `update` runs every frame: `_boardBottom` finds how far below the middle the lowest point of the board appears (by perspective), and the row is hung just under it, along the camera's own "right" direction, facing the camera.
- `tileAt(x, y)` says which tile is under the mouse, by projecting each tile to the screen. `setHovered` lights its frame and shows its credit (`creditText`).

### `src/scene/conceptCloud.js`: the stars

- One `THREE.Points` object for all items: one point each, drawn by `shaders/point.glsl.js`.
- It only connects the universe's arrays to the shader as attributes. All the work happens in the shader.

### `src/scene/imageCloud.js`: the photos on the map

- One square is drawn once per item ("instanced"); the shader throws away the squares of items that are not photos.
- All photos are tiles in one big picture, the atlas (`_loadAtlas`). Each item knows the rectangle of its tile. The photo row uses the same atlas.

### `src/scene/environment.js`: sky, nebulae, shockwaves

- `_createSky` makes the star background (computed in the shader, no picture). `_createNebulae` puts one soft cloud at the middle of each category. `_createRings` makes four rings that are used again and again.
- `shockwave(index, colour)` starts a ring at a typed phrase when it appears.
- `update` keeps the nebulae on their categories and lets the rings grow and fade.

### `src/scene/labels.js`: text labels

- Labels are ordinary HTML elements placed over the picture. There is a fixed pool of 288; nothing is created while the app runs.
- Each frame `update` collects what should be labelled (`_collectEntries`: the chosen word and its 8 words, the ring values and the photo heading, the hovered item, region names, a few items near the camera), projects each point to the screen (`_project`) and moves one pooled element there (`_show`).
- A label entry with `awayFrom` is written on the outer side of its point: to the left when its point is left of that item on screen. The 8 words of the board use it, so no label runs across the board.
- `regionNamesBelow` keeps region names out of the top of the page, where the heading is.
- `set(group, entries)` replaces one group of labels (`'sel'`, `'board'`, `'hover'`, `'tags'`). The lab shows its labels through the same object (`app.labels`).
- `regions` is the list of region names to write large while a board is shown (the five nearest); with no board, all sixteen names are shown small, and names that would overlap are moved down a row (`clearOfOtherClusters`).

### `src/scene/tube.js`: tubes along curves

- `TubeBatch` holds the geometry of several tubes in one mesh. `write(slot, points, radius, ...)` builds one tube along a list of points; `commit(count)` sends the result to the graphics card. The lab uses it for columns, attention lines and bridges.
- At every point of the curve a ring of vertices is placed around it. To do that, each point needs two directions at a right angle to the curve.
- Idea to know first (parallel transport): those two directions are not computed fresh at every point, because then the rings could suddenly flip and the tube would twist. The pair from the previous point is carried along and only corrected so it stays at a right angle to the curve (`updateFrame`, `removePartAlongTangent`).
- `sampleBezier` gives points along a quadratic Bezier curve, at equal steps of the curve's parameter `t` from 0 to 1.

### `src/interact/cameraRig.js`: moving the camera

- Three ways of moving, and `update` runs exactly one per frame: a flight (`_updateTravel`), free flight with the keyboard (`_updateFly`, on the F key), or the ordinary orbit control, which can also turn slowly by itself (`autoRotate`).
- `travelToPose(position, target)` starts a flight and returns a promise that resolves on arrival. `reset` flies back to the opening view.
- During a flight the position moves along a straight line with a gentle start and stop, and the direction is blended with a quaternion slerp, which turns the camera evenly and by the shortest way. The field of view widens a little in the middle for a sense of speed.
- The numbers that set the feel (durations, fly speed) are named constants at the top.

### `src/interact/picker.js`: what is under the mouse

- `ray(x, y)` builds the ray from the camera through a point of the page. `pick(x, y)` returns the index of the item under it, or -1.
- For every item it computes the distance from the item's centre to the ray: with `along` = how far along the ray the closest point is (a dot product), the distance squared is `|toItem|² − along²` (Pythagoras).
- A star has no size in the world, so it counts as hit within 11 pixels; those pixels are converted to world units at the star's depth. The lab's balls use their real size.
- `canPick(i)` lets the owner say which items may be picked right now. The app uses it to make the map a backdrop.
- The lab makes its own `Picker`s for its points; a picker works on anything that has a count, positions and kinds.
- Of all items that are hit, the one closest to the ray wins, with a small preference for items nearer the camera.

### `src/ui/words.js`: the line, the five words and the trail

- `START_WORDS` are the five words offered when the tab opens. Each has at least two photos above the cut-off (`validate.py` checks that).
- The first look: `startFirstLook` waits two seconds and then chooses the first word. Any click, key or scroll cancels the wait (`cancelFirstLook`).
- The trail: `addToTrail` remembers the last five words; choosing a word that is already in the trail goes back to it and drops what came after. `drawTrail` draws it as buttons.

### `src/ui/chrome.js`: buttons, menus and keys

- `initChrome` calls one small function per part of the page: the More menu, the two tabs, the Reset button, the model status chip, the help sheet, presentation mode and the keyboard shortcuts.
- `toast(message)` shows a short message at the bottom of the page. Other files import it.
- `syncMode` makes the tabs and the More menu match what is open. It runs whenever the app says that the tab or the lab's view changed.
- `handleEscape` decides what the Escape key closes, in a fixed order.

### `src/ui/search.js`: the search field

- While typing, `matchingItems` lists stored words whose label starts with (or contains) the text. This is plain text matching and needs no model.
- The last suggestion always takes the text exactly as typed (`app.choosePhrase`): the CLIP model then runs in the browser on that phrase.
- Arrow keys move the highlight, Enter chooses (`chooseRow`).

### `src/ai/embedClient.js`: asking the model, from the page

- The CLIP text model runs in a web worker, so the page does not freeze while it computes. This file is the page's side: `text(phrase)` returns a promise for a vector.
- The worker is only created on first use (`_start`), so a visitor who never types a new phrase never downloads the model.
- Every request gets a number, and the answer carries the same number; that is how each promise finds its own answer (`_call`, `_onMessage`).
- Before a vector is returned, the stored average is subtracted and it is scaled to length 1 again (`centre`), so it fits the stored vectors. Phrases that were asked before are answered from a small cache.

### `src/ai/embedWorker.js`: CLIP in the browser

- Runs the text half of the model with the transformers.js library. `handleMessage` answers the two kinds of message: `config` and `text`.
- The model is downloaded only when first needed (`loadText`), and `progressReporter` tells the page how far the download is.
- `embedText` follows the same recipe as the pipeline: put the phrase into each of the three templates, embed, scale each result to length 1, add them up, scale to length 1 again.
- Idea to know first: the browser must compute exactly what the pipeline computed, or new vectors would not fit the stored ones. `tools/parity.html` checks this.

### `src/shaders/point.glsl.js`: the star shader

- The vertex shader places each star at the mix of its two positions, and decides its size and brightness from its state (normal, neighbour, selected, hovered).
- Size on screen is `size * uScale / depth`: perspective done by hand, because a GL point has a fixed size in pixels.
- Stars that are lit stand still; the others drift a little. On the board a star's distance from the middle is a measurement, so it must not sway.
- The fragment shader turns the square point into a round star with a soft halo and a bright centre.

### `src/shaders/image.glsl.js`: the photo shader

- The square is pushed out from the item's centre in view space (where x is right and y is up on the screen), so it always faces the camera. This is called a billboard.
- The fragment shader looks the photo up in the atlas, rounds the corners and draws a frame in the category colour. Photos fade far back while a board is shown.

### `src/shaders/board.glsl.js`: the rings and the photo tiles

- The ring shader draws on one flat square. For each pixel it takes the distance from the middle and asks how far that is from the nearest ring; `fwidth` turns that into pixels, so the line is about one pixel wide and smooth at any zoom.
- The photo tile shader shows one rectangle of the atlas, with rounded corners from a signed distance (negative inside the shape, positive outside) and a thin frame that lights up under the mouse.

### `src/shaders/planet.glsl.js`: lighting by hand

- Used by the lab's Space view (`src/lab/tokenScene.js`) for its spheres.
- The light is written out term by term: ambient (a little light everywhere), Lambert diffuse (the cosine of the angle between the surface and the light), Blinn-Phong specular (a small highlight), a Fresnel rim (a glow at the outline), and a light that gets weaker with distance.
- The surface pattern is not a picture: it is computed from noise, different for every sphere.
- The sun gives off light itself, so its shader has no lighting formula, only a moving noise pattern.

### `src/shaders/noise.glsl.js`: random numbers for shaders

- A shader cannot ask for a random number. `hash13` and `hash33` scramble a position into numbers that look random but are always the same for the same position.
- `vnoise` blends such numbers smoothly between the corners of a grid; `fbm` adds four layers of it at finer and finer scales, which gives the cloudy look.

### `src/shaders/env.glsl.js`: sky, nebula and ring shaders

- The sky computes its stars and the band of dust from the view direction alone, with the hash and noise functions.
- A nebula is a billboard filled with noise that is itself shifted by noise (this gives wisps), fading out towards its rim and when the camera is inside it.
- The ring is a thin circle that fades as it grows.

### `src/shaders/flow.glsl.js`: the tube shader

- Used by the lab's tubes. The colour runs from one end colour to the other.
- Brightness is the sum of a steady glow and pulses that travel along the tube (the Space view uses the pulses; the tower switches them off); `uReveal` cuts the tube off so that it can grow out from its start.

### `tools/parity.html`: do browser and pipeline agree?

- A page for us, not for visitors. It embeds a few known phrases with the model in the browser and compares the result with the vectors the Python pipeline stored (`data/parity_fixture.json`).
- It shows the cosine similarity per phrase and passes if the mean is at least 0.97 and every phrase at least 0.95.

## The tests

The files in `tools/tests/` open the page in a real Chrome and check what a viewer would see. They are not part of the website.

### `tools/tests/e2e_ten_seconds.mjs`: the first ten seconds

- Opens the page and sends no click, key or scroll.
- Every quarter of a second it asks the page what is on screen: the question, the sentence as word tiles, and the answer card.
- All three must be there, with the ride stopped, within 10 seconds. It also compares the word on the card with the model's real answer read from the trace.
- This is the simplest test file. Read it first to see how the others work.

### `tools/tests/e2e_words_ten_seconds.mjs`: the first ten seconds of Related words

- The same idea for the second tab: open `?mode=explore` and send no click, key or scroll.
- Within 10 seconds the page must show the line, a word in the middle, and 8 labelled words around it.
- It works out the similarity of each of the 8 words again from the two stored vectors, and checks that a more similar word is never further from the middle than a less similar one.

### `tools/tests/e2e_words.mjs`: Related words in detail

- The first look, the board and its rings, the walk and the trail, the photo row and its credits, the backdrop and the slow turn, a typed phrase, fly mode, old links, and what was removed.
- It is written in the same plain style as the code: small helper functions that run inside the page and report what is there (`lookAtBoard`, `lookAtPhotos`, ...), and one `check(...)` per thing that must be true.
- The part about a typed phrase downloads the CLIP model, so it needs the internet.

### `tools/tests/e2e_first.mjs`, `e2e_tower.mjs`, `e2e_lab.mjs`: the larger tests of the lab

- `e2e_first.mjs`: the opening ride, how any input stops it, and that every link to an example still opens it.
- `e2e_tower.mjs`: the tower in detail: tiles, brightness, attention, the answer card, two rows and meters, removing a head, the controls and the More menu.
- `e2e_lab.mjs`: the older Space view. It needs the local model server.
- Each one moves the real mouse and presses real keys, then reads values from the page and compares them with what the data says they should be. Every comparison is one `check('what should be true', condition, details)` line.
- These three files were written while the app was built and are dense: many checks, long lines. They were left as they are on purpose, because they are the proof that the readability pass changed nothing.
- `shot.mjs` takes one screenshot of a given link. It was used for the figures in the report.
- Idea to know first: the tests read numbers from the same objects the page draws from (for example `neuroscape.lab.tower`), so a test can say "the meter must show exactly what the trace file says".
