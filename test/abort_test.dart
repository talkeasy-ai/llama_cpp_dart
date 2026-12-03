/// Integration test for `abortableDecode`: cancelling a generate interrupts
/// the running `llama_decode`, prompt prefill included.
///
/// Needs a CPU build of the pinned llama.cpp (the abort callback is a Dart
/// callback, safe only on the CPU backend):
///
///   LLAMA_CPP_DART_LIB=$(pwd)/build/macos-cpu/install/lib/libllama.dylib \
///   LLAMA_CPP_DART_MODEL=/path/to/model.gguf \
///     dart test test/abort_test.dart
library;

import 'dart:async';
import 'dart:io';

import 'package:llama_cpp_dart/llama_cpp_dart.dart';
import 'package:test/test.dart';

void main() {
  final libPath = Platform.environment['LLAMA_CPP_DART_LIB'];
  final modelPath = Platform.environment['LLAMA_CPP_DART_MODEL'];
  if (libPath == null || libPath.isEmpty) {
    test('LLAMA_CPP_DART_LIB not set', () {}, skip: 'set LLAMA_CPP_DART_LIB');
    return;
  }
  if (modelPath == null || modelPath.isEmpty) {
    test('LLAMA_CPP_DART_MODEL not set', () {},
        skip: 'set LLAMA_CPP_DART_MODEL');
    return;
  }

  // Long enough that its prefill takes a clearly measurable time.
  final longPrompt = List.generate(
    120,
    (i) => 'Line $i: the quick brown fox jumps over the lazy dog.',
  ).join('\n');

  late LlamaEngine engine;

  setUpAll(() async {
    engine = await LlamaEngine.spawn(
      libraryPath: libPath,
      modelParams: ModelParams(path: modelPath, gpuLayers: 0),
      contextParams: const ContextParams(
        nCtx: 4096,
        nBatch: 512,
        nUbatch: 128,
        nThreads: 4,
        nThreadsBatch: 4,
      ),
      abortableDecode: true,
    );
  });

  tearDownAll(() async => engine.dispose());

  /// Runs a generate to completion; returns its text and elapsed time.
  Future<(String, Duration)> run(EngineSession session,
      {String? prompt, int maxTokens = 8}) async {
    final clock = Stopwatch()..start();
    final text = StringBuffer();
    await for (final ev in session.generate(
      prompt: prompt,
      addSpecial: prompt != null,
      sampler: SamplerParams.greedyDefault,
      maxTokens: maxTokens,
    )) {
      if (ev is TokenEvent) text.write(ev.text);
    }
    return (text.toString(), clock.elapsed);
  }

  /// Starts a generate and cancels it after [after], before any token.
  Future<void> startAndCancel(EngineSession session,
      {String? prompt, required Duration after}) async {
    final sub = session
        .generate(
          prompt: prompt,
          addSpecial: prompt != null,
          sampler: SamplerParams.greedyDefault,
          maxTokens: 8,
        )
        .listen((_) => fail('no token expected before the cancel'));
    await Future<void>.delayed(after);
    await sub.cancel();
  }

  // Sessions share KV sequence 0 (as in the app), so each test keeps at
  // most one session holding KV at a time and disposes it before the next.

  test('cancelling during prefill frees the engine almost at once', () async {
    final baseline = await engine.createSession();
    final (_, full) = await run(baseline, prompt: longPrompt, maxTokens: 1);
    await baseline.dispose();
    // ignore: avoid_print
    print('full prefill: ${full.inMilliseconds} ms');
    expect(full, greaterThan(const Duration(milliseconds: 400)),
        reason: 'prompt too short to tell an abort from a normal finish');

    final victim = await engine.createSession();
    await startAndCancel(victim, prompt: longPrompt, after: full ~/ 5);
    // Queued behind the victim's prefill: without the abort, this waits for
    // the rest of it.
    final clock = Stopwatch()..start();
    await victim.dispose();
    final next = await engine.createSession();
    final (_, nextRun) = await run(next, prompt: 'Hi', maxTokens: 1);
    await next.dispose();
    final wait = clock.elapsed;
    expect(nextRun, lessThan(full));
    // ignore: avoid_print
    print('next turn after cancel: ${wait.inMilliseconds} ms');
    expect(wait, lessThan(full * 0.4));
  });

  test('a session aborted mid-prefill generates the same text afterwards',
      () async {
    final reference = await engine.createSession();
    final (expected, full) = await run(reference, prompt: longPrompt);
    await reference.dispose();

    final aborted = await engine.createSession();
    addTearDown(aborted.dispose);
    await aborted.append(longPrompt, addSpecial: true);
    await startAndCancel(aborted, after: full ~/ 4);

    // The prompt is still pending in the session; generating now must
    // prefill it cleanly from the start and match the reference.
    final (actual, _) = await run(aborted);
    expect(actual, expected);
  });

  test('a later generate is not aborted by an earlier cancel', () async {
    final first = await engine.createSession();
    await startAndCancel(first,
        prompt: longPrompt, after: const Duration(milliseconds: 50));
    await first.dispose();

    final second = await engine.createSession();
    addTearDown(second.dispose);
    // Checks that the generate finished rather than its text: the model may
    // legitimately answer with end-of-turn first, which is empty text.
    final events = await second
        .generate(
          prompt: longPrompt,
          addSpecial: true,
          sampler: SamplerParams.greedyDefault,
          maxTokens: 8,
        )
        .toList();
    final done = events.whereType<DoneEvent>().single;
    expect(done.generatedCount, greaterThan(0));
  });
}
