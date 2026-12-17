# Browser PDF and OCR dependencies

The public demo serves these upstream distribution files directly so PDF reading and English OCR work when third-party hosts are unavailable.

| Package | Version | Bundled files |
| --- | --- | --- |
| pdfjs-dist | 4.10.38 | Legacy browser module and PDF worker |
| tesseract.js | 5.1.1 | Browser library and OCR worker |
| tesseract.js-core | 5.1.1 | Portable LSTM WebAssembly build |
| @tesseract.js-data/eng | 1.0.0 | Quantized English language data from `4.0.0_best_int` |

The adjacent license files are from the upstream packages. The English language data is distributed under Apache License 2.0.
