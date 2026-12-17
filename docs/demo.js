import {excerpt} from "./search.mjs?v=4";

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
  el("uploadStatus").textContent = "";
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
    if (image) { img.alt = ""; img.src = image; frame.append(img); }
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
  progress("Opening " + file.name + "…");
  const {readPDF} = await import("./pdf-reader.js");
  const {passages:found, previews, total, scanned} = await readPDF(file, progress);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file); pdfURL = objectUrl; passages = found; sample = false;
  el("question").value = "";
  renderDocument(file.name, scanned ? "Uploaded document · English OCR" : "Uploaded document", total, previews);
  el("uploadStatus").textContent = "Ready to search. Enter a question about this PDF.";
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
  if (!question) throw Error("Enter a question about the PDF.");
  if (!passages.length) throw Error("Choose a PDF to search.");
  let mode = activeMode(), reranking = el("rerank").checked;
  const k = Number(el("topK").value);
  hideResult();
  progress("Searching your document…");
  let data, fallback = "";
  try {
    data = await retrieve(question, mode, reranking, k);
  } catch (error) {
    if (mode === "bm25" && !reranking) throw error;
    mode = "bm25";
    reranking = false;
    fallback = "Model search unavailable. Used keyword search. ";
    data = await retrieve(question, mode, reranking, k);
  }
  const evidence = data.supported ? excerpt(question, passages, data.hits[0].id) : null;
  el("answer").textContent = evidence?.answer ?? "I couldn’t find supporting evidence in this document.";
  el("answerBadge").textContent = data.supported ? "Extractive" : "Insufficient evidence";
  el("answerFooter").replaceChildren();
  evidence?.pages.forEach((page, i) => {
    if (i) el("answerFooter").append(" · ");
    el("answerFooter").append(pageLink(page,"Source ["+(i+1)+"] · Page "+page+" ↗"));
  });
  el("hitCount").textContent = data.hits.length+" of "+passages.length;
  const elapsed = ms => ms >= 1000 ? (ms/1000).toFixed(1)+" s" : ms < 1 ? "<1 ms" : Math.round(ms)+" ms";
  el("summary").textContent = fallback + modes[mode]+" · Retrieval "+elapsed(data.retrieveMs) +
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
function chooseFile(file) {
  if (!file || working) return;
  el("uploadStatus").textContent = "";
  run(async () => {
    try {
      await upload(file);
    } catch (error) {
      const reason = error.name === "PasswordException" ? "This PDF requires a password." : error.message;
      el("uploadStatus").textContent = "Could not open " + file.name + ". " + reason;
      throw error;
    }
  });
}
el("upload").addEventListener("change",()=>{
  const file=el("upload").files[0];
  el("upload").value="";
  chooseFile(file);
});
const dropArea = document.querySelector(".library");
dropArea.addEventListener("dragover",event=>event.preventDefault());
dropArea.addEventListener("drop",event=>{
  event.preventDefault();
  chooseFile(event.dataTransfer.files[0]);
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
