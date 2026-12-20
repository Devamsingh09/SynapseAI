/**
 * Turns an answer into pieces to speak. Every word ends up in exactly one
 * piece: anything that can't be spoken yet stays in the buffer.
 */

// The server cuts a request off at 500 characters.
const MAX_CHUNK = 400;
// Shorter sentences ("Yes.") are spoken together with the next one.
const MIN_CHUNK = 12;
// The first piece may end at a comma, so the answer starts sooner.
const FIRST_CLAUSE_MIN = 40;

// A sentence end needs whitespace after it, so "3.5" and "Node.js" stay whole.
const BOUNDARY = /[.!?…।]+["'”’)\]*_]*(?=\s)|\n+/g;
const ABBREVIATION = /(?:^|[\s("'])(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|approx|e\.g|i\.e|u\.s|u\.k|[a-z])\.$/i;
const LIST_NUMBER = /(?:^|\n)\s*\d{1,3}\.$/;
const SPEAKABLE = /[\p{L}\p{N}]/u;

export function stripMarkdownForSpeech(text) {
  if (!text) return "";
  return text
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/^\s*[-*_]{3,}\s*$/gm, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/#{1,6}\s+/g, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim();
}

// Where the next piece ends, or -1 if it isn't complete yet.
function nextEnd(text, { min, first, flush }) {
  BOUNDARY.lastIndex = 0;
  let match;
  while ((match = BOUNDARY.exec(text)) !== null) {
    const end = match.index + match[0].length;
    const piece = text.slice(0, end);
    if (end > MAX_CHUNK) break;
    if (match[0][0] === "\n") {         // a line (list item, heading) stands alone
      if (SPEAKABLE.test(piece)) return end;
      continue;
    }
    if (ABBREVIATION.test(piece) || LIST_NUMBER.test(piece)) continue;
    const next = text.slice(end).trimStart();
    if (!next && !flush) return -1;    // wait to see how it continues
    if (/^\p{Ll}/u.test(next)) continue;   // "5 p.m. yesterday"
    if (stripMarkdownForSpeech(piece).length >= min) return end;
  }
  if (text.length > MAX_CHUNK) {       // no usable sentence end: split between words
    const part = text.slice(0, MAX_CHUNK);
    const clause = Math.max(...[". ", "! ", "? ", "\n", ", ", "; "].map((s) => part.lastIndexOf(s)));
    const space = part.lastIndexOf(" ");
    return clause > MAX_CHUNK / 3 ? clause + 1 : space > 0 ? space : MAX_CHUNK;
  }
  if (first) {
    const clause = /^[\s\S]+?[,;:](?=\s)/.exec(text.slice(FIRST_CLAUSE_MIN));
    if (clause) return FIRST_CLAUSE_MIN + clause[0].length;
  }
  return flush ? text.length : -1;
}

/**
 * Pieces of `buffer` after `spokenUpTo` that are ready to be spoken.
 * `flush`: the answer is complete, so return everything that is left.
 */
export function extractNewSpeechChunks(buffer, spokenUpTo, { flush = false, min = MIN_CHUNK } = {}) {
  const chunks = [];
  let position = spokenUpTo;
  while (position < buffer.length) {
    const end = nextEnd(buffer.slice(position), { min, first: position === 0, flush });
    if (end < 0) break;
    const chunk = buffer.slice(position, position + end).trim();
    if (SPEAKABLE.test(chunk)) chunks.push(chunk);
    position += end;
  }
  return { chunks, newSpokenUpTo: position };
}

// A complete answer for "Read aloud": fewer, longer pieces.
export function splitForSpeech(text) {
  return extractNewSpeechChunks(text.replace(/```[\s\S]*?```/g, "\n"), 0, { flush: true, min: 150 }).chunks;
}
