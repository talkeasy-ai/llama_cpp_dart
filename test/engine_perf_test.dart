/// Integration test for LlamaEngine.perf / tokenize (perf counters and
/// token counts reachable from the isolate API).
///
///   LLAMA_CPP_DART_LIB=$(pwd)/build/macos/install/lib/libllama.dylib \
///   LLAMA_CPP_DART_MODEL=/path/to/model.gguf \
///     dart test test/engine_perf_test.dart
library;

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
    test(
      'LLAMA_CPP_DART_MODEL not set',
      () {},
      skip: 'set LLAMA_CPP_DART_MODEL',
    );
    return;
  }

  late LlamaEngine engine;

  setUpAll(() async {
    engine = await LlamaEngine.spawn(
      libraryPath: libPath,
      modelParams: ModelParams(path: modelPath, gpuLayers: 99),
      contextParams: const ContextParams(
        nCtx: 1024,
        nBatch: 512,
        nUbatch: 512,
        noPerf: false,
      ),
    );
  });

  tearDownAll(() => engine.dispose());

  Future<int> generate(EngineSession session, String prompt) async {
    var tokens = 0;
    await for (final ev in session.generate(
      prompt: prompt,
      addSpecial: true,
      sampler: SamplerParams.greedyDefault,
      maxTokens: 8,
    )) {
      if (ev is TokenEvent) tokens++;
    }
    return tokens;
  }

  group('LlamaEngine.tokenize', () {
    test('matches the prompt tokens the context evaluates', () async {
      const prompt = 'The quick brown fox jumps over the lazy dog because';
      final ids = await engine.tokenize(prompt, addSpecial: true);
      expect(ids, isNotEmpty);
      expect(
        await engine.countTokens(prompt, addSpecial: true),
        ids.length,
      );

      final session = await engine.createSession();
      addTearDown(session.dispose);
      await engine.resetPerf();
      await generate(session, prompt);
      final perf = await engine.perf();
      expect(perf.promptTokens, ids.length);
    });

    test('touches no session state', () async {
      final session = await engine.createSession();
      addTearDown(session.dispose);
      await engine.tokenize('some text that is never evaluated');
      await engine.resetPerf();
      await generate(session, 'Hi');
      final perf = await engine.perf();
      expect(perf.promptTokens, await engine.countTokens('Hi', addSpecial: true));
    });

    test('empty text has no tokens', () async {
      expect(await engine.tokenize(''), isEmpty);
    });
  });

  group('LlamaEngine.perf', () {
    test('counts prompt and generated tokens with their times', () async {
      final session = await engine.createSession();
      addTearDown(session.dispose);
      await engine.resetPerf();
      final generated = await generate(session, 'Once upon a time, there');
      final perf = await engine.perf();

      expect(perf.promptTokens, greaterThan(1));
      expect(perf.promptEvalMs, greaterThan(0));
      // The last sampled token is not decoded, so llama.cpp evaluates
      // one fewer token than the stream yields.
      expect(perf.generatedTokens, inInclusiveRange(generated - 1, generated));
      expect(perf.evalMs, greaterThan(0));
      expect(perf.promptTokensPerSecond, greaterThan(0));
    });

    test('reset: true zeroes the counters after the read', () async {
      final session = await engine.createSession();
      addTearDown(session.dispose);
      await generate(session, 'Hello there');

      final before = await engine.perf(reset: true);
      expect(before.promptTokens, greaterThan(0));

      // llama.cpp reports at least 1 for both counts (llama_perf_context
      // clamps them), so "nothing since the reset" reads as 1 token in 0 ms.
      final after = await engine.perf();
      expect(after.promptTokens, 1);
      expect(after.generatedTokens, 1);
      expect(after.promptEvalMs, 0);
      expect(after.evalMs, 0);
    });
  });
}
