import { createStreamingTranscriber } from "./transcriber";

let recognizer;
class FakeRecognition {
  constructor() { recognizer = this; }
  start() {}
  stop() {}
  abort() {}
}

// Results as Chrome reports them: [text, isFinal]
function report(resultIndex, ...results) {
  recognizer.onresult({
    resultIndex,
    results: results.map(([transcript, isFinal]) => Object.assign([{ transcript }], { isFinal })),
  });
}

// What the server makes of it: the latest text of each utterance, in order.
function listen() {
  const texts = {};
  window.webkitSpeechRecognition = FakeRecognition;
  createStreamingTranscriber({ onResult: (utterance, text) => { texts[utterance] = text; } }).start();
  return () => Object.keys(texts).map(Number).sort((a, b) => a - b).map((u) => texts[u]).filter(Boolean).join(" ");
}

test("the last words are not repeated when Chrome merges an unfinished sentence", () => {
  const heard = listen();
  report(0, ["what is the capital", false], [" of Maharashtra", false]);
  expect(heard()).toBe("what is the capital of Maharashtra");
  report(0, ["what is the capital of", false], [" Maharashtra", false]);
  expect(heard()).toBe("what is the capital of Maharashtra");
  report(0, ["what is the capital of Maharashtra", false]);
  expect(heard()).toBe("what is the capital of Maharashtra");
  report(0, ["what is the capital of Maharashtra", true]);
  expect(heard()).toBe("what is the capital of Maharashtra");
});

test("a second sentence is added to the first, and real repetition is kept", () => {
  const heard = listen();
  report(0, ["hello", true]);
  report(1, ["hello", true], [" it is very", false], [" very good", false]);
  report(2, ["hello", true], [" it is very", false], [" very very good", false]);
  expect(heard()).toBe("hello it is very very very good");
  report(1, ["hello", true], [" it is very very good", true]);
  expect(heard()).toBe("hello it is very very good");
});
