const el = id => document.getElementById(id);
const stop = new Set("a an and are as at be by can do does during for from how in is it of on or that the this to was what when where which who why with long".split(" "));
const words = text => (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter(x => !stop.has(x));
const sentences = text => text.match(/[^.!?]+(?:[.!?]+|$)/g)?.map(s => s.trim()).filter(Boolean) || [text];
let passages = [], vectors = null, encoder = null, objectUrl = null, sample = true;
let pdfURL = "./field-guide.pdf";

function busy(value) {
  for (const id of ["question", "mode", "ask", "upload", "reset"]) el(id).disabled = value;
  for (const button of el("examples").querySelectorAll("button")) button.disabled = value;
}
function renderDocument(title, detail) {
  el("docTitle").textContent = title;
  el("docDetail").textContent = detail;
  el("original").href = pdfURL;
  el("reset").hidden = sample;
  el("examples").hidden = !sample;
  el("result").hidden = true;
  el("status").textContent = "Ready to search";
  vectors = null;
}
async function loadSample() {
  const response = await fetch("./sample.json");
  if (!response.ok) throw Error("Could not load the sample PDF passages.");
  const data = await response.json();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null; pdfURL = "./field-guide.pdf"; sample = true; passages = data;
  el("question").value = "How long does the backup battery last during a power outage?";
  renderDocument("Aster Field Station", "Operations guide · 3 pages");
}

function bm25(terms, texts) {
  const docs = texts.map(words);
  const average = docs.reduce((n,d) => n+d.length, 0) / docs.length || 1;
  const unique = [...new Set(terms)];
  const idf = new Map(unique.map(t => {
    const df = docs.filter(d => d.includes(t)).length;
    return [t, Math.log(1 + (docs.length - df + 0.5)/(df + 0.5))];
  }));
  return docs.map(d => unique.reduce((score, t) => {
    const tf = d.reduce((n,v) => n + Number(v === t), 0);
    return score + idf.get(t) * tf * 2.5 / (tf + 1.5*(0.25 + 0.75*d.length/average));
  }, 0));
}
function order(scores) { return scores.map((_,i) => i).sort((a,b) => scores[b]-scores[a] || a-b); }
async function semantic(question) {
  if (!encoder) {
    el("status").textContent = "Loading the MiniLM model into this browser. The first search can take a minute…";
    const { pipeline, env } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/dist/transformers.min.js");
    env.allowLocalModels = false;
    if (env.backends.onnx.wasm) env.backends.onnx.wasm.numThreads = 1;
    encoder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {device:"wasm", dtype:"q8"});
  }
  const embed = async input => (await encoder(input,{pooling:"mean",normalize:true})).tolist();
  if (!vectors) {
    el("status").textContent = "Embedding passages…";
    const embedded = [];
    for (let start=0; start<passages.length; start+=8) {
      embedded.push(...await embed(passages.slice(start,start+8).map(p=>p.text)));
    }
    vectors = embedded;
  }
  const [q] = await embed([question]);
  return vectors.map(v => v.reduce((sum,x,i) => sum+x*q[i],0));
}
async function ask() {
  const question = el("question").value.trim();
  if (!question || !passages.length) return;
  const terms = words(question);
  const keyword = bm25(terms, passages.map(p=>p.text));
  let ranking = order(keyword), evidence = keyword[ranking[0]] > 0, method = "BM25";
  if (el("mode").value === "hybrid") {
    try {
      const dense = await semantic(question);
      const semanticOrder = order(dense);
      const fusion = passages.map(()=>0);
      for (const list of [semanticOrder,ranking.filter(i=>keyword[i]>0)]) {
        list.forEach((i,k)=>{fusion[i]+=1/(61+k);});
      }
      ranking=order(fusion); evidence=dense[ranking[0]]>=0.35; method="MiniLM + BM25 · rank fusion";
    } catch (err) {
      console.warn("Semantic search unavailable", err.message);
      method="BM25 · model download or inference unavailable";
    }
  }
  el("source").replaceChildren();
  const hit = passages[ranking[0]];
  const lines = sentences(hit.text);
  const scored = bm25(terms, lines);
  const n = order(scored)[0];
  if (evidence && (scored[n]>0 || method.startsWith("MiniLM"))) {
    el("answer").textContent = (scored[n]>0 ? lines[n] : hit.text) + " [1]";
    const link = document.createElement("a"), quote = document.createElement("p");
    link.href=pdfURL+"#page="+hit.page; link.target="_blank";link.rel="noopener";
    link.textContent="Source [1] · Page "+hit.page+" ↗"; quote.textContent=hit.text;
    el("source").append(link,quote);
  } else {
    el("answer").textContent="I couldn’t find supporting evidence in this document.";
  }
  el("result").hidden=false; el("status").textContent=method+" · "+passages.length+" passages searched";
}
async function upload(file) {
  if (!file) return;
  if (file.size>10*1024*1024) throw Error("Choose a PDF smaller than 10 MB.");
  el("status").textContent="Reading the PDF in this browser…";
  const pdfjs=await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc="https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
  const pdf=await pdfjs.getDocument({data:await file.arrayBuffer(),isEvalSupported:false}).promise;
  const found=[]; const total=pdf.numPages;
  try {
    if(total>60) throw Error("Use the local app for PDFs longer than 60 pages.");
    for(let page=1;page<=total;page++){
      const data=await (await pdf.getPage(page)).getTextContent();
      const content=data.items.map(item=>item.str||"").join(" ").replace(/\s+/g," ").trim();
      let chunk="";
      for(const token of content.split(" ").filter(Boolean)){
        if(chunk.length+token.length>800 && chunk){found.push({page,text:chunk});chunk="";}
        chunk+=(chunk?" ":"")+token;
      }
      if(chunk) found.push({page,text:chunk});
    }
  } finally { await pdf.destroy(); }
  if(!found.length) throw Error("This scan needs OCR. Open it in the full local app.");
  if(objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl=URL.createObjectURL(file);pdfURL=objectUrl;passages=found;sample=false;
  el("question").value="";renderDocument(file.name,total+" pages · "+found.length+" passages");
}
async function run(task) {
  busy(true);
  try { await task(); }
  catch(err) { el("status").textContent=err.message || "The operation could not finish."; }
  finally { busy(false); }
}
el("form").addEventListener("submit",event=>{event.preventDefault();run(ask);});
el("examples").addEventListener("click",event=>{
  const q=event.target.closest("button")?.dataset.question;
  if(q){el("question").value=q;run(ask);}
});
el("upload").addEventListener("change",()=>{const file=el("upload").files[0];el("upload").value="";run(()=>upload(file));});
el("reset").addEventListener("click",()=>run(loadSample));
for(const id of ["question","mode"]) el(id).addEventListener("input",()=>{ el("result").hidden=true; });
run(loadSample);
