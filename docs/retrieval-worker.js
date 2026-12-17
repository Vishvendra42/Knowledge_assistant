import {bm25, buildIndex, fuse, ranked} from "./search.mjs";

const candidateLimit = 20;
const cdn = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/dist/transformers.min.js";
const embeddingModel = "Xenova/all-MiniLM-L6-v2";
const rerankingModel = "Xenova/ms-marco-MiniLM-L-6-v2";
let texts = [], index, vectors, lastQuestion, denseScores;
let pairScores = new Map();
let encoder, classifier, tokenizer, runtime;

function notify(text) { self.postMessage({type:"progress", text}); }
async function transformers() {
  if (!runtime) {
    runtime = await import(cdn);
    runtime.env.allowLocalModels = false;
    runtime.env.backends.onnx.wasm.numThreads = 1;
  }
  return runtime;
}
function progress(name) {
  return event => {
    if (event.status === "progress" && event.file?.endsWith(".onnx") && event.total) {
      notify("Downloading " + name + " · " + Math.round(100 * event.loaded / event.total) + "%");
    }
  };
}
async function dense(question) {
  if (denseScores) return denseScores;
  if (!encoder) {
    notify("Loading the MiniLM embedding model…");
    const {pipeline} = await transformers();
    encoder = await pipeline("feature-extraction", embeddingModel, {
      device:"wasm", dtype:"q8", revision:"751bff37182d3f1213fa05d7196b954e230abad9",
      progress_callback:progress("embedding model")
    });
  }
  const embed = async input => (await encoder(input, {pooling:"mean", normalize:true})).tolist();
  if (!vectors) {
    const built = [];
    for (let i = 0; i < texts.length; i += 8) {
      notify("Embedding passages " + (i+1) + "–" + Math.min(i+8, texts.length) + " of " + texts.length);
      built.push(...await embed(texts.slice(i, i+8)));
    }
    vectors = built;
  }
  notify("Searching by meaning…");
  const [query] = await embed([question]);
  denseScores = vectors.map(v => v.reduce((sum, x, i) => sum + x * query[i], 0));
  return denseScores;
}
async function rerank(question, candidates) {
  const missing = candidates.filter(i => !pairScores.has(i));
  if (missing.length && !classifier) {
    notify("Loading the MS MARCO cross-encoder…");
    const {AutoTokenizer, AutoModelForSequenceClassification} = await transformers();
    const revision = "a09144355adeed5f58c8ed011d209bf8ee5a1fec";
    [tokenizer, classifier] = await Promise.all([
      AutoTokenizer.from_pretrained(rerankingModel, {revision}),
      AutoModelForSequenceClassification.from_pretrained(rerankingModel, {
        device:"wasm", dtype:"q8", revision, progress_callback:progress("cross-encoder")
      })
    ]);
  }
  for (let start = 0; start < missing.length; start += 4) {
    const ids = missing.slice(start, start+4);
    notify("Reranking question–passage pairs…");
    const inputs = tokenizer(ids.map(() => question), {
      text_pair:ids.map(id => texts[id]), padding:true, truncation:true, max_length:512
    });
    const {logits} = await classifier(inputs);
    if (logits.data.length !== ids.length) throw Error("Unexpected cross-encoder output");
    ids.forEach((id, i) => pairScores.set(id, Number(logits.data[i])));
  }
  return [...candidates].sort((a,b) => pairScores.get(b)-pairScores.get(a) || a-b);
}

self.onmessage = async ({data}) => {
  if (data.type === "document") {
    texts = data.texts;
    index = buildIndex(texts);
    vectors = null; lastQuestion = null; denseScores = null; pairScores.clear();
    return;
  }
  try {
    const {question, mode, reranking, k} = data;
    if (lastQuestion !== question) {
      lastQuestion = question; denseScores = null; pairScores.clear();
    }
    const start = performance.now();
    const lexical = mode === "dense" ? null : bm25(index, question);
    const semantic = mode === "bm25" ? null : await dense(question);
    const scores = mode === "hybrid" ? fuse(semantic, lexical, candidateLimit) : (semantic || lexical);
    const candidates = ranked(scores).slice(0, candidateLimit);
    const retrieved = performance.now();
    const final = reranking ? await rerank(question, candidates) : candidates;
    const hits = final.slice(0, k).map(id => ({
      id, retrievalRank:candidates.indexOf(id)+1, score:reranking ? pairScores.get(id) : scores[id]
    }));
    const best = hits[0];
    const related = Boolean(best) && (semantic ? semantic[best.id] >= 0.35 : lexical[best.id] > 0);
    self.postMessage({
      type:"result", hits, supported:related && (!reranking || best.score >= 0),
      scoreType:reranking ? "Rerank logit" : ({hybrid:"Fusion score",dense:"Cosine",bm25:"BM25 score"})[mode],
      retrieveMs:retrieved-start, rerankMs:performance.now()-retrieved, candidates:candidates.length
    });
  } catch (error) {
    self.postMessage({type:"error", text:"Search could not finish. Retry the model download, or choose BM25 with reranking off to search without model downloads."});
    console.warn("Retrieval failed", error?.message);
  }
};
