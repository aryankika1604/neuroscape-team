// Loads the files written by pipeline/build.py.

export const DATA_URL = new URL('../../data/', import.meta.url);

const MAX_TRIES = 3;            // a file that fails to download is tried this many times in all
const RETRY_WAIT_MS = 300;      // wait before the second try; the wait grows with every try

/** Wait for a number of milliseconds. */
function sleep(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/** Download one file from data/. A dropped connection is retried, then reported. */
async function fetchDataFile(name) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(new URL(name, DATA_URL));
      if (!response.ok) throw new Error(`Could not load data/${name} (${response.status})`);
      return response;
    } catch (err) {
      if (attempt >= MAX_TRIES) throw err;
      await sleep(RETRY_WAIT_MS * attempt);
    }
  }
}

/** Download a binary file and read it as one long row of numbers (ArrayType says which kind of number). */
async function fetchNumbers(name, ArrayType) {
  const response = await fetchDataFile(name);
  const buffer = await response.arrayBuffer();
  return new ArrayType(buffer);
}

/** Download the photo credits. Without photos there is no such file, and the list is empty. */
async function fetchCredits(meta) {
  if (!meta.nImage) return [];
  const response = await fetchDataFile('credits.json');
  return response.json();
}

/**
 * Download everything the Related words tab needs. `onProgress` is called with a number from 0 to 1
 * each time one more file has arrived. Returns { meta, emb, means, umap, pca, credits }.
 */
export async function loadUniverse(onProgress = () => {}) {
  // universe.json says how to read all the other files, so it comes first.
  const metaResponse = await fetch(new URL('universe.json', DATA_URL));
  if (!metaResponse.ok) throw new Error('Could not load data/universe.json. Run pipeline/build.py first.');
  const meta = await metaResponse.json();

  // All other downloads start now and run at the same time.
  const downloads = {
    emb: fetchNumbers('embeddings.f32', Float32Array),
    means: fetchNumbers('means.f32', Float32Array),
    umap: fetchNumbers('layout_umap.f32', Float32Array),
    pca: fetchNumbers('layout_pca.f32', Float32Array),
    credits: fetchCredits(meta),
  };
  const names = Object.keys(downloads);
  const data = { meta };
  let finished = 0;

  /** Wait for one download, keep its result and report the progress. */
  async function collect(name) {
    data[name] = await downloads[name];
    finished += 1;
    onProgress(finished / names.length);
  }
  await Promise.all(names.map(collect));

  // The files must have the sizes that universe.json promises.
  const { count, dim } = meta;
  if (data.emb.length !== count * dim) throw new Error('embeddings.f32 does not match universe.json');
  if (data.umap.length !== count * 3) throw new Error('layout_umap.f32 does not match universe.json');
  if (data.pca.length !== count * 3) throw new Error('layout_pca.f32 does not match universe.json');
  return data;
}
