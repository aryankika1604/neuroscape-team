# Presenter notes

Plain-language notes for each step of the tower work. Use them when presenting.
Every number below comes from running the real model; none is made up.

## Phase 0 – Baseline

- We saved the whole working project as one commit before changing anything.
- If something breaks later, we can always go back to this point.

## Phase 1 – The data behind the tower

- The model reads a sentence in 28 steps. We call each step a floor. Floor 0 is the raw words.
- For every word on every floor we now record how much its meaning-vector **turned** since the floor below.
- We show that turn as an angle. 0° means "did not change". 90° means "completely different direction".
- What the real numbers look like: the first step (floor 0 to 1) turns every word by about 80–90°. After that a normal step is about 20°, and the biggest is between 35° and 60°, depending on the sentence.
- Because we use an angle, one simple scale (0° to about 91°) shows both the big first step and the small later ones. Nothing is cut off or stretched.
- The very first word of a sentence behaves oddly in this model: it changes a lot on floors 1–3 and then almost freezes (under 1° per floor) from floor 4 to 26. We draw it as it is, but we do not let it set the scale, and the legend says so.
- Attention is "which earlier words a word looks at". The model has 16 attention heads per floor. By default we show their **average**, and say that it is an average.
- An honest surprise: from floor 4 up, most of that average attention (roughly half to nine tenths) goes to the first word. We show this as it is.
- Each example now has a short story: at most 4 captions of at most 12 words. Every caption is checked by code against the model, so a caption cannot say something the model did not do.
- Example of a messy but true caption: on floor 18 the model briefly guesses "are" after "The dog near the trees", then corrects itself to "is" by floor 25.

## Phase 2 – The tower (structure only)

- The Lab now opens on a **tower**. It is the model's own shape: 29 floors stacked up, floor 0 at the bottom (the words as typed) and floor 28 at the top (the answer).
- Each floor is a see-through plate. On it sits one ball for every word piece of the sentence.
- A thin line joins the same word from floor to floor, so you can follow one word all the way up.
- Where a ball sits means only three plain things: left-to-right is the order of the words, up is the floor, and depth is which sentence. No measurement is hidden in the position.
- The sentence is written along the bottom. When the model splits a word into pieces ("fish" + "erman"), the pieces sit together so it still reads as one word.
- The ruler on the left lists floors 0 to 28 and marks where you are. Click a number to go there.
- Scroll, or press the up and down arrows, to move one floor at a time. The camera glides; it does not jump. Dragging still turns the view, and pinch or Ctrl + scroll zooms.
- "Whole tower" shows everything at once. "Play" rides from the bottom floor to the top.
- Clicking a ball tells the program exactly which word and which floor you clicked. We tested this from far away and from close up.
- At this stage all balls and lines look the same on purpose. The real measurements are added in the next phase.
- The earlier view is still there under "Space view".

## Phase 3 – Real measurements on the tower

- Now the tower shows what the model actually did. Each thing you see stands for exactly one measurement.
- **Glow and line thickness** = how much that word changed since the floor below. A bright ball on a thick line means a big change. A dim ball on a thin line means it barely moved. The legend prints the scale (0° to about 91°).
- You can see at a glance that the first floor changes everything a lot, and that the first word of the sentence goes dim and stays dim from floor 4 up.
- **Arcs** on the current floor show which earlier words the selected word is looking at. A thicker arc means a bigger share of its attention. A pulse runs from the word being looked at to the word doing the looking.
- By default the arcs are the **average of the model's 16 attention heads**, and the legend says so. You can pick one head from the menu or with the [ and ] keys.
- Honest result: on most floors the fattest arc goes to the first word. That is what this model does, so we show it.
- Floor 0 is just the typed words, so there are no arcs there. One line says so.
- **Labels** next to the last word show the model's best guess for the next word, with its probability, on every floor. A faint label means the model is unsure. The label on the top floor is boxed: that one is the model's real answer.
- Clicking a ball opens a small drawer: the top 5 guesses, the words it looks at most, and how alike it is to the same word in the other sentences.
- Selecting a word draws a white ring around it. We never make it brighter, because brightness already means "how much it changed".
- Two cautions we keep on screen as one line each: guesses are rough on early floors, and attention shows where a word looks, not why the model answers as it does.

## Phase 4 – Comparing sentences

- Some examples have two or three sentences. The "Compare" button gives each sentence its **own tower**, standing side by side. They never share the same space, so nothing is drawn on top of anything else.
- Compare is off when you start. One click (or the C key) turns it on or off.
- Each tower has its own colour, its own sentence written along the bottom, and its own next-word guesses.
- Where two sentences contain the same word, a **bridge** joins the two balls on every floor.
- A thick, bright bridge means the model treats the word the same way in both sentences on that floor. A thin, faint bridge means it treats them differently. The number behind it is the similarity of the two states, measured in all 1,024 dimensions.
- The "bank" example: at floor 0 all three bridges are full, because the word alone is identical. Going up, the bridge from the river bank thins out (thinnest at floor 9, similarity 0.53) and then partly recovers (about 0.8 at the top). The bridge between the two money banks stays thick the whole way (never below 0.87).
- The "cannot see ahead" example: the two sentences differ only in the last word, and all 12 earlier words have full bridges on every floor. That is the model reading left to right.
- If the word you selected is shared, only its bridges are drawn, so one comparison is easy to read. Otherwise all shared words are joined.
- When you go close to a floor with several towers, only that floor and the ones next to it are drawn, so the rows read like lines of text. The other floors are hidden, not dimmed, because brightness already has a meaning.
- The tower now uses a longer camera lens, so the columns look straight and parallel, like a building drawing.

## Phase 5 – Guiding the viewer and a cleaner screen

- The site now **opens on the LLM Lab**. The star map of concepts is the second tab, called "Concept map".
- The top of the screen has only: the two tabs, a "More" menu, "Present" and "?". Fusion, Lens, the Tour and the earlier "Space view" are inside "More". Old links still work.
- **Story**: press the Story button (or S). The example plays as three or four short captions. For each one the camera goes to the right floor and the right word by itself. Press Esc, or move yourself, and you are back in control.
- Every caption is one of the checked sentences from Phase 1, so the story can only say things the model really did.
- **Present**: press P (or the Present button). All buttons and panels disappear and the page goes full screen. Only the tower, its words and the captions stay. Press P or Esc to get the controls back. Good for the demo.
- There are no side panels and no paragraphs on the main screen any more. Each control has a short name. Hover over anything to get a longer explanation, or open the "?" page, which is now the one place where everything is explained.
- Three honest warnings stay on screen, one short line each: guesses are rough low down; arcs show where a word looks, not why; gliding between floors is only animation.
- "Your text" (in More) lets you type your own sentence and see its tower. This needs the small local server, and the menu says so when the server is not running.
- The first time you open the Concept map it plays its opening animation, as before.
- We also removed leftover code and styles that nothing used.

## Phase 6 – Touch it: switch one part of the model off

- A language model has many small parts called attention heads: 16 on each of the 28 floors. Each head lets words look at other words in its own way.
- Now you can **switch one head off** and run the model again. Everything below that floor stays the same; everything above it is computed again without that head.
- The bright tower is the new run. Behind it, from that floor up, stands a **faint copy of the original run**. Short bridges join each word to its copy: a thick bridge means the removal hardly changed that word, a thin one means it changed a lot.
- One line under the controls gives the answer before and after, for example: "Floor 2 · head 5 removed: green 75% → , 17% · green now 0%". Where a floor's guess changed, the old guess is shown as "was …".
- "Reset" brings the untouched model back.
- How to do it: click an arc on a floor, then press Delete. An arc is the average of 16 heads, so the program picks the one head that carries most of that arc and tells you which.
- On the public site there is no model running, so we recorded a few removals per example. They are in the "Remove a head…" menu. With the local server you can remove any head.
- We did not hand-pick the recorded ones for looks. The program tried all 448 heads and kept the one that hurts the answer most and the one that helps it most.
- Honest results: removing floor 1 head 4 makes "Tokyo" disappear completely (47% to 0%). But removing the famous-looking "copy" head (floor 4 head 11) barely matters: "green" only drops from 75% to 72%. The model has other ways to get there. Some heads even make the answer better when removed.
- We checked in code that a removal takes away exactly that one head's contribution and nothing else, and that the floors below it are identical to the bit.

## Phase 7 – Documentation

- The README is rewritten in plain words. It now starts with the tower, because that is the main thing we show.
- It has a table that says what each thing on screen means, a list of keys, what each example shows, and how to run and rebuild everything.
- It lists every check the code makes against the model, so a reader can see why the pictures can be trusted.
- The report (`report/report.tex`) describes the tower under the course topics it uses: transformations and instancing, camera and projection, lighting and shaders, generated geometry, picking, and animation.
- All report figures were taken again from the current site: four of the tower, four of the concept map.
- Two parts are left empty on purpose, in both the README and the report: **who did what**, and **how AI tools were used**. The team has to write these.
- Still to do by hand: add team names and the site link, and compile the report once (it has not been compiled yet).

## After a review – four fixes

- Removing a head now acts on the sentence you are looking at. Before, it always changed the first sentence, even if you had clicked in the second tower.
- We ran the tower tests against a plain web server with no model running, to be sure the public site works. All 81 checks pass there.
- Old links to the earlier view still do what they did (for example a link with the guess table opens that table).
- We looked at every story step on screen. Three captions talked about "every floor" while the camera showed only three floors, so those steps now show the whole tower. One caption quoted a number that was not drawn anywhere, so we replaced it. Close-up steps on a shared word now open the small drawer, which shows the exact similarity the caption mentions.
- One old concept-map test failed now and then. It uploaded a fresh screenshot each time, so its input kept changing. It now uses one fixed picture.

## Running it without surprises

- Start **one** server, not two. `python3 tools/serve.py` shows the recorded examples. `cd pipeline && uv run python llm_server.py` does the same and also runs the model. Both now refuse to start if the port is already taken.
- Open `http://127.0.0.1:8000`.
- If the page looks half broken after the files changed, press Cmd + Shift + R once. Browsers keep old files for a while; both servers now tell the browser to check for new ones.

## Second round, step 1: the first look

- The page now opens on the "capital" example: "The capital of Japan is". One line above the tower asks "What word comes next?".
- If you touch nothing, the ride starts by itself. It begins on floor 0, stops for a moment on floor 17, and ends on floor 24. That takes about five seconds.
- Floor 24 is not a number we chose. It is the first floor from which the model's top guess is "Tokyo" and stays "Tokyo" all the way up. The code works it out from the recorded run and checks it.
- A short caption appears when its floor is reached. There are three on the way: the sentence climbs 28 layers, from floor 17 the model expects a blank, at floor 24 Tokyo becomes the top guess.
- Every caption is still checked against the model when the example files are built. If one were not true, the build would stop.
- Any click, any key or a scroll stops the ride at once and you are in control. It never starts again by itself.
- Play and Story are now one button. Play runs the same ride, slower, with every caption up to the top floor. Space does the same. The S key is gone.
- A link that names something (an example, a floor, compare) opens exactly that and does not autoplay.
- The glide between floors is only animation. No number is ever blended between two floors.
- To see it: open the page and wait. To see it again: reload, or press Play.

## Second round, step 2: words, not balls

- Close up, the floor you are on no longer shows a row of balls. Each word of the sentence is a small standing tile with the word written on it.
- Two things about a tile are real data, and both show the same number: how bright the tile is, and how far it is lifted off the floor. The number is "how much did this word change since the floor below".
- A word that did not change is dark and stands low. A word that changed a lot is bright and stands higher. The writing has the same colour on every tile, so a dark tile is as easy to read as a bright one.
- Where a tile stands still means only word order. The small lift is the one place where height inside a floor is data. We chose that on purpose, and it is much smaller than a floor.
- The scale is set by the biggest change on floors 2 to 28. Floor 1 always changes more than that (the code checks this), so on floor 1 every tile is drawn at full. The "?" page says so in one line.
- You can still click: a click anywhere on a tile selects that word. The selected tile gets a white frame. Its brightness does not change, because brightness is data.
- How it is drawn: all words are painted once into one picture with the 2D canvas. Every tile is a box that shows its own piece of that picture. All tiles together are one mesh, lit by a small shader we wrote by hand.
- "Whole tower" still shows the balls and the lines between floors, as before.
- To see it: open the page and let it play, or go to any floor and look at the row of words.

## Second round, step 3: one floor at a time

- Close up, only the floor you are on is drawn in full: its grid, its word tiles, its lines.
- Every other floor is now just a thin, faint outline. You can still see that the tower goes on above and below, but nothing there competes for your eye.
- The camera also moves closer to the floor, so the words are larger.
- This is hiding, not dimming. We never make data fainter because it is far away, since brightness is data. Things on other floors are simply not drawn until you go there.
- "Whole tower" (the O key) still shows everything: all 29 floors with their balls and the lines between them.
- To see it: go to any floor, then press O and compare.

## Second round, step 4: the answer card

- The purple guess labels beside every floor are gone. They were small, there were 29 of them, and nobody knew which one to read.
- Now there is one card at the end of the sentence, on the floor you are on. It shows the word the model would write next if we read its mind on this floor, with the probability as a number and as a bar.
- Under it are up to two runner-ups, as smaller bars. All bars use the same scale: the full width of the card is 100%. A runner-up that rounds to 0% is left out.
- Only the top floor is what the model really answers. On that floor the card is titled "The model's answer". On every other floor it says "Guess on this floor" and reminds you that it is not the real answer.
- Floor 0 is the sentence exactly as typed, so the card says "No guess yet".
- Sometimes the best guess is not a word. A line of underscores is shown as "____ (a blank)" and a bare space as "(a space)", so the card never looks empty or broken. The percentage is still the real one.
- The floor ruler on the left has a small dot beside each floor where the top guess changes. For the capital sentence the last dot is floor 24, where "Tokyo" arrives and stays.
- After a head is removed, the card adds one line with what the model guessed before, when that differs.
- The check script now also confirms the card's numbers: the three probabilities fall in order, the top floor matches the model's own output, and the dots match a fresh run of the model.

## Second round, step 5: attention as highlighting

- The thick glowing arc is gone. It was the loudest thing on screen and nobody could say what its thickness meant.
- Now one word is selected (the last word, unless you click another). The words it "looks at" on this floor turn amber, and a thin line joins each of them to the selected word.
- In front of every amber tile is the exact share of attention, for example "7%". These numbers are never rescaled.
- How amber a tile is, is relative: the strongest word other than the first is fully amber, the others in proportion. Without this, every tile would look almost the same, because the shares are small.
- The first word of a sentence is a special case. In this model it soaks up most of the attention on most floors (the check script counts 25 of 28 floors for our test sentence). If we lit it, it would drown everything else.
- So the first word is not lit. A small note in front of it says, for example, "78% resting on the first word". Click the note and the first word is lit too, with its own line.
- The shares are the average of the model's 16 attention heads, unless you pick one head under "More". The note says which.
- Shares under 2% are not shown. Floor 0 has no attention at all, so nothing is lit there.
- Tile brightness still means "how much this word changed". Only the colour and the edge of a tile show attention, so the two do not mix.
- You can still click a line and press Delete to remove the head behind it (this needs the local server for heads that were not recorded).
- Attention shows where a word looks. It does not show why the model answers as it does.

## Second round, step 6: compare as two rows

- Compare used to put up to three towers side by side, seen from a corner. It was hard to see which word belonged to which sentence.
- Now a second sentence stands directly behind the first, as a second row on the same floor. The front row is green, the back row is purple. Neither is amber, because amber already means attention.
- Where both rows contain the same word, one small meter sits between the two tiles. It says "how alike", for example "53% alike".
- That number is the cosine similarity stored in the trace file: how much the model's two internal versions of that word point the same way. 100% means identical, 0% means nothing in common. It is shown as it is, not rescaled.
- For the bank example the meter reads 100% on floor 0 (the word has no context yet), drops to 53% on floor 9, and comes back to 80% at the top. The story captions quote these same numbers, and the build script checks them against the model.
- If the selected word is shared, only its meter is shown. Otherwise every shared word gets one. When there are many (the trophy example has 12) they are written short: just "100%".
- Two rows at most. An example with three sentences shows the first two. Clicking a word of the third sentence in the side panel makes that sentence the second row.
- Each row has its own small answer card with the top guess only.
- The view after removing a head uses the same two rows: the changed run in front, the untouched run faint behind it, with a meter for every word.
- On the whole tower the two towers stand one behind the other, joined by a bridge on every floor. Its thickness is the same number.

## Second round, step 7: fewer controls, labels where things are

- The strip at the bottom now has only what a first-time viewer needs: the example, floor down, floor up, and Play.
- Whole tower, Compare, the attention head list and "Remove a head" moved into the "More" menu at the top right, under the heading "This example". The keys still work (O, C, [ and ], Delete).
- The legend box in the corner is gone. Instead, short labels sit next to the thing they explain.
- In front of the floor: "Brighter, higher tile = the word changed more on this floor", and when a word is selected, "Amber = the words 'is' looks at".
- On the whole tower the same line reads "Brighter ball, thicker line = the word changed more on that floor", next to the top floor.
- Under the floor ruler: "● top guess changes", which explains the small dots beside some floor numbers.
- After a head is removed, the two rows are named "after" (front) and "before" (back).
- Nothing on the main screen is given in degrees any more, and there are no notes about how values are scaled. The side panel shows "Changed on this floor" as a bar instead of an angle. The bar is the same value that sets the tile's brightness.
- The cautions that used to be in the legend (gliding between floors is only animation; attention shows where a word looks, not why) are still in the "?" sheet, and the answer card still says that only the top floor is the model's real answer.
- No data changed in this step, so there is no new data check; the browser tests check the new controls and labels.

## Second round, step 8: the ten-second test

- New test file: `tools/tests/e2e_ten_seconds.mjs`. It opens the page in a real Chrome and then does nothing: no click, no key, no scroll.
- Every quarter of a second it looks at the page and writes down when three things first appear.
- The question: "What word comes next?".
- The sentence: "The capital of Japan is", one tile per word, every tile inside the window.
- The final guess: "Tokyo" on the answer card. The test reads the model's real answer (its top guess on the top floor) from the trace and compares the card with it.
- All three must be on screen together, with the ride stopped, less than 10 seconds after the page starts to load. On this machine it takes about 6.6 seconds.
- The ride stops on floor 24, where "Tokyo" first becomes the top guess and stays. So the card shows floor 24's real number (70%), not the top floor's (47%). The caption under it says the guess stays to the top; the test checks that too.
- The test works with the plain static server, so it also covers the GitHub Pages version.
- It is part of `npm test`.

## Second round, step 9: two example buttons

- The example list on the strip is replaced by two buttons.
- "Guess the next word" is the capital example ("The capital of Japan is"). It is still what the page opens on.
- "Same word, two meanings" is the bank example. It now opens as two rows straight away: the river sentence in front and one money sentence behind, with the question "How alike is 'bank' in these two sentences?".
- The bank trace file still holds three sentences (the older Space view and old links use all three). The tower offers only the first two: the side panel no longer lists the third one. An old link to a word of the third sentence still works.
- The other four examples moved into the "More" menu, under "More examples", with plainer names: "Same start, different last word", "Continuing a pattern", "Spring: a season or a coil?" and "'is' or 'are'?".
- When one of those four (or your own text) is on screen, neither button is lit and the strip shows its name instead.
- Links such as `?trace=lookahead` or `?trace=repeat&cut=2-5` work as before. The tests open every one of them.
- Which examples get a button, and that the bank example is two rows only, is written in `pipeline/build_llm.py` and stored in `data/llm/index.json`. The page reads it from there.
- The traces were rebuilt because the names changed. A comparison of every file before and after shows the numbers are byte-for-byte the same; only the title (and the new bank question) differ.
- On the whole tower with two sentences, one more line of text now says what a bridge means: the same word in both sentences, thicker when more alike.

## Second round, step 10: documents and figures

- The README, the "?" page and the report now describe the tower as it is after steps 1 to 9: word tiles, the answer card, amber attention, two rows with meters, two example buttons.
- The four tower pictures in `report/figures/` were taken again from the finished page.
- How to show it in two minutes:
- Open the page and say nothing for seven seconds. It asks "What word comes next?", shows "The capital of Japan is", rides up and stops on floor 24 with "Tokyo" on the card.
- Point at the tiles: brighter and higher means the word changed more on this floor. Amber means the words that "is" looks at, with the exact share in front.
- Press the up arrow to floor 28: the card now says "The model's answer: Tokyo 47%".
- Click "Same word, two meanings", then Play. The meter between the two "bank" tiles goes from 100% to 53% and back to 80%.
- Open More → Remove a head → floor 1, head 4. The answer "Tokyo" is gone. The row behind shows the model before the change.
- Still to be written by the team, not by the tool: who did what, and how AI tools were used (README, report, ATTRIBUTION.md), plus the names and the link to the live page.

## Related words, step 1: the first look

- The second tab is now called "Related words". The old name was "Concept map".
- When the tab opens it shows one line, "Pick a word. See what the AI thinks is related.", the search box, and five words to try.
- The five words are dog, ocean, coffee, piano and bicycle. They are everyday things from five different groups (animals, nature, food, music, sport).
- Each of the five has at least four photos that are similar enough to count (20% or more), and eight nearest words that are easy to read. A test measures this from the stored vectors.
- If the viewer does nothing for two seconds, the first word (dog) is chosen. Any click, key or scroll before that stops it, and then the viewer chooses.
- A link that names a word, such as `?select=ocean`, shows that word and does not wait.
- The opening animation of the map (all stars flying out of one point) is gone. It took over four seconds, and the point of this tab is now to show an answer quickly.
- The map turns slowly when the tab opens, until the viewer touches it.
- What a chosen word looks like has not changed yet: it still shows the old sun, planets and side panel. Step 2 replaces that with the board.
- The new test file is `tools/tests/e2e_words.mjs` (11 checks). It is part of `npm test`.

## Related words, step 2: the target board

- When a word is chosen, the camera flies to it and it becomes the middle of a round board that lies flat in the scene.
- Its 8 most similar words fly from their places on the map onto the board. Everything else is dimmed.
- "Most similar" is measured on the full stored vectors (512 numbers per word), not on the 3D map. Only the 2,226 stored words can be neighbours.
- How far a word sits from the middle is the measurement: distance = 30 units x (1 - similarity). 100% alike would be the middle, 0% is the rim. The scale is the same for every word.
- Thin rings mark 80%, 60%, 40%, 20% and 0%, each with its value written on it. Every neighbour is labelled with its word and its similarity, for example "puppy 69%".
- The direction around the middle means nothing. The words are spread evenly, the most similar one first, so the labels do not cover each other.
- With real data the 8 words usually sit between the 60% and the 20% ring: for a typical word the nearest one is about 50% alike and the eighth about 31%. This is what the model says; the scale is not stretched to fill the board.
- The move uses the same mechanism as every other layout change in the app: each item has two positions and the shader blends them.
- Stars that are lit up no longer sway, so their distance on the board stays exact.
- The sun, the planets and the arcs no longer appear for a chosen word, and the side panel no longer opens for it. Their code is removed in step 6.
- New data check in `pipeline/validate.py`: for all 2,226 words, the 8 most similar words worked out from scratch match the stored neighbour file, and all their similarities lie between 0 and 1 (lowest 0.159, highest 0.920).
- The test file `e2e_words.mjs` now has 18 checks. It works out the 8 words again in the page and compares names, percentages and distances with what is drawn. The old test file `e2e.mjs` was retired.

## Related words, step 3: the walk

- A click on one of the 8 words around the middle makes that word the new middle. Its own 8 most similar words fly in, and the old ones fly back to the map.
- This is one more use of the same morph: the new board is written as the target, and everything moves there from where it is now.
- Under the five start words a trail shows the words you walked through, for example "dog › puppy › kitten". It appears from the second word on and remembers the last five.
- A click on a word of the trail goes back to it. The trail is then cut at that word.
- While a board is shown, only its 8 words can be hovered and clicked. The dimmed stars and photos behind it are a backdrop and do not react.
- A click on empty space does nothing. Esc removes the board.
- Double-click no longer flies anywhere: one click on a word is all there is.
- The picking is still the hand-written ray test in `src/interact/picker.js`. It only got one more question to ask: "may this item be picked right now?"
- The test file `e2e_words.mjs` now has 24 checks. It clicks the real star of "puppy" with the mouse, then a dimmed star, then walks through six words and goes back.

## Related words, step 4: the photos

- Under the board there is a row headed "Photos the AI matches". It shows up to three stored photos that the model finds most similar to the chosen word.
- The 20% cut-off stays: a photo is shown only if its similarity to the word is 0.2 or more. A word with two such photos shows two. A word with none shows no row and no heading ("dragon" is one).
- No number is written on the photos, and they are not placed on the board. The similarity between a word and a photo is on a lower scale than between two words, so the two cannot share one ruler.
- The photos are not HTML images. Each one is a flat square in the 3D scene, textured with its own rectangle of the atlas (the one big picture that holds all 612 photos). A small hand-written shader rounds the corners and draws the frame.
- The row always hangs just below the board as the camera sees it, and the tiles always face the camera. Their place is worked out again every frame: the lowest point of the board is found by perspective, and the row goes under it.
- Pointing at a photo lights its frame and shows its credit below it: title, maker, licence and source, read from `data/credits.json`.
- To leave room for the row, the camera now looks at a point a little under the middle of the board.
- The test file `e2e_words.mjs` now has 29 checks. It works out again which photos should be shown and compares the atlas rectangle of every tile.

## Related words, step 5: the backdrop

- The whole map stays in the scene behind the board, as a backdrop. Its stars are dimmed to about a seventh of their brightness and its photos to a tenth.
- Only five region names are written on it, in large dim letters: the regions whose middles are nearest to the chosen word. With no word chosen, all sixteen names are shown small, as before.
- The camera turns slowly around the board by itself (about two degrees per second). It turns around a point straight under the middle of the board, so the board stays in place.
- Any input stops the turning: a click, a key or a scroll, anywhere on the page. It starts again the next time the tab is opened.
- The backdrop turns because the camera moves; nothing was added to the shaders for it.
- The backdrop does not react to the mouse while a word is chosen (that was done in step 3).
- The test file `e2e_words.mjs` now has 32 checks. It measures the angle of the camera around the board before and after a key press.

## Related words, step 6: what was removed

- Removed from the page: Fusion and its ride, Lens, the Layers slider, the Tour, the sun and planets, the pulsing connection tubes, the UMAP/PCA and Honesty buttons, Add image, saved additions, the legend, the side panel of the map, the Explore/Layers buttons and double-click travel.
- The Related words tab now has: the search box, the five words, the board, the photo row, the trail, and a Reset button. Fly mode is still on the F key and in the help sheet, with no button.
- Typing still works. A phrase that is not a stored word is turned into a vector by the CLIP model running in the browser, and becomes the middle of the board. Its 8 words are the stored words most similar to that vector. The middle label says "computed in your browser". Nothing is saved: after a reload the phrase is gone.
- One thing to know: for a typed phrase the percentages come from a vector made in the browser, not from a stored one. The pipeline checker (`validate.py`) cannot check those; the browser test works them out again from the same vector.
- Six files were deleted (`fusionPath.js`, `planets.js`, `connections.js`, `tour.js`, `panel.js`, `context.js`), and the code that only they used was cut from the other files. The browser no longer downloads five data files it does not need (the PCA map, the per-layer maps, the neighbour table and the two trust files). They stay in `data/` because the pipeline and its checks still use them.
- No course topic disappeared. Lighting, generated tubes, the pulse shader and the timeline ride all still live in the LLM Lab. The pulses and the planet shader are now only seen in the Lab's Space view (More menu); the tower draws its tubes without pulses.
- Some techniques are gone even though their topic stays: blending two word vectors along an arc (slerp), a camera that follows a curved path, turning nearby stars into lit spheres, colouring stars by how well the map keeps their neighbours, the blend between two layers, and the canvas texture for uploaded images.
- Old links (`?fusion=`, `?lens=`, `?mode=layers`, `?layout=pca&honesty=1`, `?cat=`, `?tour=1` and so on) open the Related words tab like a plain link. They do not throw errors or show an error message.
- The test file `e2e_words.mjs` now has 41 checks. New ones: the typed phrase, Fly on F, the smaller `?lite` model, the removed controls, the files no longer downloaded, and ten old links.

## Related words, step 7: the ten-second test

- New test file: `tools/tests/e2e_words_ten_seconds.mjs`. It opens the Related words tab in a real Chrome and then does nothing: no click, no key, no scroll.
- Every quarter of a second it looks at the page and writes down when each thing first appears.
- The line: "Pick a word. See what the AI thinks is related.".
- A word in the middle ("dog", which the page picks by itself after two seconds), with its label inside the window.
- 8 words around it, each with a label of the form "puppy 69%".
- The order: going down the list from most to least similar, the distance from the middle never gets smaller. The test measures the distance between the two stars in the 3D scene, not on the screen, because the board is tilted.
- The numbers: the test works out each similarity again from the two stored vectors, and checks that the distance is 30 × (1 − similarity).
- All of it must be on screen together, with the words at rest, less than 10 seconds after the page starts to load. On this machine it takes about 4.2 seconds.
- The test works with the plain static server, so it also covers the GitHub Pages version. It is part of `npm test`.
- Found while running all tests after step 6: the Lab's strip of controls stayed on screen after switching to the Related words tab (the deleted file used to hide it). The Lab now hides its own strip when it closes.

## Related words, step 8: documents and figures

- The README, the "?" page, the report, the code tour and ATTRIBUTION.md now describe the Related words tab as it is: the board, the rings, the photo row, the trail, the dim map behind it, and a typed phrase.
- The four old pictures of the concept map in `report/figures/` are replaced by four of Related words: the tab as it opens, the board for "dog" with its photos, a walk with its trail, and a word with no photo row.
- `pipeline/validate.py` now prints how full the photo rows are (how many words have 3, fewer or no photos above the 20% cut-off), and has new checks for the reason photos are not on the board (a word's best photo is far less similar than its nearest word: 0.19 against 0.50), and for the five start words (each a stored word with at least two photos).
- Found while taking the pictures: on some boards two labels sat on each other (for example "linear algebra 62%" and "calculus 58%"), and a region name could sit behind the heading. Fixed in four small ways. The 8 words now go to 8 fixed spots, four on the left and four on the right, with the four most similar words at the left and right where there is the most room. Each label is written on the outer side of its word, and the word in the middle is written centred under its star. Region names that would be behind the heading are left out. The distances did not change: distance is still 30 × (1 − similarity), and the direction still means nothing. A new check in `e2e_words.mjs` (now 42 checks) looks at eight boards for labels that cover each other; it fails on the old layout and passes on the new one. We also looked at 121 boards spread over the whole word list by script: none had two labels on each other.
- A limit to know: the labels are arranged for the view a board opens in. The slow turn moves the view about 2 degrees per second. After 15 seconds the labels are still readable; after 40 seconds (about 80 degrees) some of them cover each other. Any click, key or scroll stops the turn. Clicking the word again (in the five words or the trail) brings the opening view back.
- How to show it in one minute:
- Click the "Related words" tab and wait two seconds. The page picks "dog". Eight words glide from the map onto the board.
- Point at "puppy 69%" close to the middle and "horse 33%" further out: distance is the measurement, and the rings are the ruler. The direction means nothing.
- Click "puppy". It becomes the middle and the trail says dog › puppy. Click "dog" in the trail to go back.
- Point at a photo under the board: its title, maker and licence appear. Say why photos have no number: words and photos are not on the same scale.
- Type "a sleepy dragon" in the search box and press Enter. The model runs in the browser; the label says "computed in your browser".
- Still to be written by the team, not by the tool: who did what, and how AI tools were used (README, report, ATTRIBUTION.md), plus the names and the link to the live page. The report has not been compiled here (no LaTeX on this machine): compile it once and look at the new figure.
