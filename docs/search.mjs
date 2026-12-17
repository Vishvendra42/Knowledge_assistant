// Retrieval and extraction operations shared by the search worker and the UI.
const stop = new Set(("a an and are as at be by can do does during for from how in is it of on or " +
  "that the this to was what when where which who why with long").split(" "));

export function terms(text) {
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter(term => !stop.has(term));
}

export function buildIndex(texts) {
  const postings = new Map();
  const lengths = texts.map((text, id) => {
    const tokens = terms(text);
    const counts = new Map();
    for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
    for (const [token, count] of counts) {
      if (!postings.has(token)) postings.set(token, []);
      postings.get(token).push({id, count});
    }
    return tokens.length;
  });
  const average = lengths.reduce((sum, n) => sum + n, 0) / lengths.length || 1;
  return {postings, lengths, average};
}

export function bm25(index, question) {
  const {postings, lengths, average} = index;
  const scores = new Array(lengths.length).fill(0);
  for (const term of new Set(terms(question))) {
    const hits = postings.get(term) || [];
    const idf = Math.log(1 + (lengths.length - hits.length + 0.5) / (hits.length + 0.5));
    for (const {id, count} of hits) {
      scores[id] += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[id] / average));
    }
  }
  return scores;
}

export const ranked = scores => scores.map((_, i) => i).sort((a,b) => scores[b] - scores[a] || a-b);

export function fuse(dense, lexical, limit = 20) {
  const scores = new Array(dense.length).fill(0);
  for (const list of [ranked(dense), ranked(lexical).filter(i => lexical[i] > 0)]) {
    list.slice(0, limit).forEach((id, i) => { scores[id] += 1 / (61 + i); });
  }
  return scores;
}

function sentencesOf(text) {
  return text.trim().split(/(?<=[.!?])\s+/u);
}

function continues(left, right) {
  return right.page >= left.page && right.page <= left.page + 1 &&
    !/[.!?]["'”’)]*$/u.test(left.text.trim()) && !/^[•●]/u.test(right.text.trim());
}

export function excerpt(question, passages, index) {
  const {text, page} = passages[index];
  const sentences = sentencesOf(text);
  const scores = bm25(buildIndex(sentences), question);
  const best = ranked(scores)[0];
  let answer = scores[best] > 0 ? sentences[best] : text.trim();
  const pages = new Set([page]);
  if (text.trim().startsWith(answer)) {
    for (let i = index - 1; i >= 0 && continues(passages[i], passages[i+1]); i--) {
      const parts = sentencesOf(passages[i].text);
      answer = parts.at(-1) + " " + answer;
      pages.add(passages[i].page);
      if (parts.length > 1 || answer.length >= 2400) break;
    }
  }
  if (scores[best] <= 0 || best === sentences.length - 1) {
    for (let i = index + 1; i < passages.length && continues(passages[i-1], passages[i]); i++) {
      const parts = sentencesOf(passages[i].text);
      answer += " " + parts[0];
      pages.add(passages[i].page);
      if (parts.length > 1 || answer.length >= 2400) break;
    }
  }
  return {answer, pages:[...pages].sort((a,b) => a-b)};
}
