import * as pdfjs from "./vendor/pdfjs/pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdfjs/pdf.worker.min.mjs", import.meta.url).href;
const ocrDir = new URL("./vendor/ocr/", import.meta.url).href;

async function renderPage(page, maxSide) {
  const base = page.getViewport({scale:1});
  const viewport = page.getViewport({scale:maxSide / Math.max(base.width, base.height)});
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(viewport.width);
  canvas.height = Math.ceil(viewport.height);
  await page.render({canvasContext:canvas.getContext("2d"), viewport}).promise;
  return canvas;
}

async function startOCR() {
  await import("./vendor/ocr/tesseract.min.js");
  return window.Tesseract.createWorker("eng", 1, {
    workerPath:ocrDir + "worker.min.js",
    corePath:ocrDir + "tesseract-core-lstm.wasm.js",
    langPath:ocrDir,
    workerBlobURL:false
  });
}

export async function readPDF(file, progress) {
  const pdf = await pdfjs.getDocument({data:await file.arrayBuffer(), isEvalSupported:false}).promise;
  const passages = [], previews = [];
  let ocr, scanned = 0;
  try {
    if (pdf.numPages > 60) throw Error("Use the local app for PDFs longer than 60 pages.");
    for (let number = 1; number <= pdf.numPages; number++) {
      const position = "page " + number + " of " + pdf.numPages;
      progress("Reading " + position + "…");
      const page = await pdf.getPage(number);
      try {
        const data = await page.getTextContent();
        let text = data.items.map(item => item.str || "").join(" ");
        if (!text.trim()) {
          progress("Recognizing printed English on " + position + "…");
          ocr ??= await startOCR();
          const recognition = await ocr.recognize(await renderPage(page, 2200));
          text = recognition.data.text;
          scanned++;
        }
        let chunk = "";
        for (const word of text.split(/\s+/).filter(Boolean)) {
          if (chunk && chunk.length + word.length + 1 > 800) {
            passages.push({page:number, text:chunk});
            chunk = "";
          }
          chunk += (chunk ? " " : "") + word;
        }
        if (chunk) passages.push({page:number, text:chunk});
        if (previews.length < 3 && chunk) {
          let image;
          try {
            image = (await renderPage(page, 380)).toDataURL("image/webp", 0.75);
          } catch {
            // A page can contain searchable text even when its artwork cannot render.
          }
          previews.push({page:number, image});
        }
      } finally {
        page.cleanup();
      }
    }
    if (!passages.length) throw Error("No readable text was found. Try a clearer scan or a PDF with selectable text.");
    return {passages, previews, total:pdf.numPages, scanned};
  } finally {
    try { await ocr?.terminate(); } finally { await pdf.destroy(); }
  }
}
