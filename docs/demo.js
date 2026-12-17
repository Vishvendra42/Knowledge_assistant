import {excerpt} from "./search.mjs";

const el = id => document.getElementById(id);
const modes = {hybrid:"Hybrid", dense:"Dense", bm25:"BM25"};
const hints = {
  hybrid:"Combines semantic and keyword rankings.",
  dense:"Finds similar meanings with MiniLM embeddings.",
  bm25:"Ranks passages by the words in your question."
};
let passages = [], pdfURL = "./field-guide.pdf", objectUrl, sample = true, working = false;
let worker, pending, displayedQuestion = null;
const activeMode = () => document.querySelector("input[name=mode]:checked").value;
const mobile = window.matchMedia("(max-width:710px)");
el("settings").open = !mobile.matches;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function pageLink(page, text) {
  const a = node("a", text, "page-link");
  a.href = pdfURL + "#page=" + page; a.target = "_blank"; a.rel = "noopener";
  return a;
}
function progress(message) {
  el("progressText").textContent = message;
  el("progress").hidden = false;
  el("status").textContent = message;
}
function setBusy(value) {
  working = value;
  for (const id of ["question","modes","rerank","topK","ask","upload","reset"]) el(id).disabled = value;
  for (const button of el("examples").querySelectorAll("button")) button.disabled = value;
  el("form").setAttribute("aria-busy", String(value));
  if (!value) el("progress").hidden = true;
}
async function run(task) {
  if (working) return;
  el("message").hidden = true;
  setBusy(true);
  try { await task(); }
  catch (error) {
    const message = error.message || "The operation could not finish.";
    el("message").textContent = message;
    el("message").hidden = false;
    el("status").textContent = message;
  } finally { setBusy(false); }
}
function searchWorker() {
  if (!worker) {
    worker = new Worker(new URL("./retrieval-worker.js", import.meta.url), {type:"module"});
    worker.onmessage = ({data}) => {
      if (data.type === "progress") return progress(data.text);
      const job = pending;
      pending = null;
      if (data.type === "error") job?.reject(Error(data.text));
      else job?.resolve(data);
    };
    worker.onerror = event => {
      const job = pending;
      pending = null; worker.terminate(); worker = null;
      job?.reject(Error(event.message || "Search worker stopped. Run the search again."));
    };
    worker.postMessage({type:"document", texts:passages.map(p=>p.text)});
  }
  return worker;
}
function retrieve(question, mode, reranking, k) {
  const active = searchWorker();
  return new Promise((resolve, reject) => {
    pending = {resolve, reject};
    active.postMessage({type:"query", question, mode, reranking, k});
  });
}
function hideResult() {
  displayedQuestion = null;
  el("result").hidden = true;
  el("preview").hidden = false;
}
function updateSettings() {
  const mode = activeMode();
  el("modeHint").textContent = hints[mode];
  el("kValue").value = el("topK").value;
  el("settingSummary").textContent = modes[mode] + " · K " + el("topK").value;
}
function renderDocument(title, detail, total, previews) {
  el("docTitle").textContent = title;
  el("docDetail").textContent = detail;
  el("docMeta").textContent = total + (total===1 ? " page" : " pages") + " · " + passages.length + (passages.length===1 ? " passage" : " passages");
  el("original").classList.toggle("sample-cover",sample);
  el("original").href = el("previewLink").href = pdfURL;
  el("original").setAttribute("aria-label", "Open "+title+" PDF");
  el("reset").hidden = sample;
  el("examples").hidden = !sample;
  el("previewPages").replaceChildren(...previews.map(({page, title, image}) => {
    const tile = pageLink(page,"");
    tile.className = "preview-tile";
    const frame = node("div",null,"sheet-frame");
    const img = node("img");
    img.alt = ""; img.src = image;
    frame.append(img);
    tile.append(frame,node("span","Page "+String(page).padStart(2,"0"),"page-number"));
    if (title) tile.append(node("strong",title));
    return tile;
  }));
  hideResult();
  if (worker) worker.postMessage({type:"document", texts:passages.map(p=>p.text)});
  el("status").textContent = "Ready to search";
}
async function loadSample() {
  const response = await fetch("./sample.json");
  if (!response.ok) throw Error("Could not load the sample PDF passages.");
  passages = await response.json();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null; pdfURL = "./field-guide.pdf"; sample = true;
  el("question").value = "How long does the backup battery last during a power outage?";
  const previews = ["Opening the station","Backup power","Sample collection"].map((title, i) => ({
    page:i+1, title, image:"./guide-page-"+(i+1)+".webp"
  }));
  renderDocument("Aster Field Station", "Operations guide", 3, previews);
}
async function upload(file) {
  if (!file) return;
  if (file.size > 10*1024*1024) throw Error("Choose a PDF smaller than 10 MB.");
  progress("Reading PDF on this device…");
  const pdfjs = await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
  const pdf = await pdfjs.getDocument({data:await file.arrayBuffer(),isEvalSupported:false}).promise;
  const found = [], previews = [], total = pdf.numPages;
  try {
    if (total > 60) throw Error("Use the local app for PDFs longer than 60 pages.");
    for (let page = 1; page <= total; page++) {
      progress("Reading page "+page+" of "+total+"…");
      const pdfPage = await pdf.getPage(page);
      const data = await pdfPage.getTextContent();
      const content = data.items.map(item=>item.str||"").join(" ").replace(/\s+/g," ").trim();
      let chunk = "";
      for (const token of content.split(" ").filter(Boolean)) {
        if (chunk && chunk.length+token.length+1 > 800) { found.push({page,text:chunk}); chunk=""; }
        chunk += (chunk ? " " : "") + token;
      }
      if (chunk) found.push({page,text:chunk});
      if (previews.length < 3 && content) {
        const base = pdfPage.getViewport({scale:1});
        const viewport = pdfPage.getViewport({scale:380/Math.max(base.width,base.height)});
        const canvas = document.createElement("canvas");
        canvas.width = Math.ceil(viewport.width); canvas.height = Math.ceil(viewport.height);
        await pdfPage.render({canvasContext:canvas.getContext("2d"),viewport}).promise;
        previews.push({page,image:canvas.toDataURL("image/webp",0.75)});
      }
      pdfPage.cleanup();
    }
  } finally { await pdf.destroy(); }
  if (!found.length) throw Error("This file has no searchable text. Use the local OCR app for scanned PDFs.");
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file); pdfURL = objectUrl; passages = found; sample = false;
  el("question").value = "";
  renderDocument(file.name, "Uploaded document", total, previews);
}
function renderHit(hit, rank, data, reranking) {
  const passage = passages[hit.id];
  const details = node("details", null, "hit");
  details.open = rank === 1;
  const head = document.createElement("summary");
  head.append(node("span",String(rank).padStart(2,"0"),"rank"),node("span","Page "+passage.page,"hit-title"),
    node("span",data.scoreType+" "+hit.score.toFixed(data.scoreType==="Fusion score"?4:2),"score"));
  details.append(head, node("blockquote",passage.text));
  const label = reranking ? "Open page "+passage.page+" ↗ · Retrieval rank "+hit.retrievalRank : "Open page "+passage.page+" ↗";
  details.append(pageLink(passage.page,label));
  return details;
}
async function ask() {
  const question = el("question").value.trim();
  if (!question || !passages.length) return;
  const mode = activeMode(), reranking = el("rerank").checked, k = Number(el("topK").value);
  hideResult();
  progress("Searching your document…");
  const data = await retrieve(question, mode, reranking, k);
  const best = passages[data.hits[0].id];
  el("answer").textContent = data.supported ? excerpt(question,best.text) : "I couldn’t find supporting evidence in this document.";
  el("answerBadge").textContent = data.supported ? "Extractive" : "Insufficient evidence";
  el("answerFooter").replaceChildren();
  if (data.supported) el("answerFooter").append(pageLink(best.page,"Source [1] · Page "+best.page+" ↗"));
  el("hitCount").textContent = data.hits.length+" of "+passages.length;
  const elapsed = ms => ms >= 1000 ? (ms/1000).toFixed(1)+" s" : ms < 1 ? "<1 ms" : Math.round(ms)+" ms";
  el("summary").textContent = modes[mode]+" · Retrieval "+elapsed(data.retrieveMs) +
    (reranking ? " · Reranked "+data.candidates+" in "+elapsed(data.rerankMs) : " · Rerank off");
  el("source").replaceChildren(...data.hits.map((hit,i)=>renderHit(hit,i+1,data,reranking)));
  el("preview").hidden = true; el("result").hidden = false;
  displayedQuestion = question;
  el("status").textContent = "Search complete. "+data.hits.length+" passages returned. "+el("answer").textContent;
}
el("form").addEventListener("submit",event=>{event.preventDefault();run(ask);});
el("question").addEventListener("keydown",event=>{
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault(); el("form").requestSubmit();
  }
});
el("examples").addEventListener("click",event=>{
  const q = event.target.closest("button")?.dataset.question;
  if (q) {el("question").value = q;run(ask);}
});
el("upload").addEventListener("change",()=>{
  const file=el("upload").files[0]; el("upload").value="";run(()=>upload(file));
});
el("reset").addEventListener("click",()=>run(loadSample));
el("question").addEventListener("input",hideResult);
for (const input of document.querySelectorAll("input[name=mode],#rerank")) {
  input.addEventListener("change",()=>{updateSettings();hideResult();});
}
el("topK").addEventListener("input", updateSettings);
el("topK").addEventListener("change",()=>{if(displayedQuestion === el("question").value.trim()) run(ask);});
updateSettings();
run(loadSample);
