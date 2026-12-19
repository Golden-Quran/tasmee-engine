// Builds the C engine as WebAssembly into dist/, and puts the model and the span table next to
// it (the repository keeps one copy of each, under Sources/; dist/ is not in git).
//
//     node build.mjs            needs emcc (the Emscripten SDK) on the PATH
//
// Two modules come out, the same code with and without the wasm SIMD kernels: a browser too old
// for SIMD takes the second, and both give the same bits.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..");
const dist = join(here, "dist");

// What tasmee.js calls. Everything else stays inside the module.
const exported = [
  "malloc", "free",
  "tsm_version", "tsm_kernels",
  "tsm_buf_free", "tsm_text_readable",
  "tsm_model_from_memory", "tsm_model_free",
  "tsm_table_parse", "tsm_table_free", "tsm_table_size",
  "tsm_engine_new", "tsm_engine_free", "tsm_engine_feed", "tsm_engine_end", "tsm_engine_reset_ayah",
  "tsm_engine_poll",
  "tsm_checker_new", "tsm_checker_free", "tsm_checker_set_last_word", "tsm_checker_feed",
  "tsm_checker_end", "tsm_checker_hear", "tsm_checker_session", "tsm_checker_done",
  "tsm_checker_current_ayah", "tsm_checker_error", "tsm_checker_level", "tsm_checker_expected",
  "tsm_locator_from_table", "tsm_locator_free", "tsm_locator_locate",
];

const sources = readdirSync(join(repo, "c", "src")).filter((f) => f.endsWith(".c")).sort()
  .map((f) => join(repo, "c", "src", f));

function build(name, flags) {
  const emcc = process.platform === "win32" ? "emcc.bat" : "emcc";
  execFileSync(emcc, [
    ...sources, join(here, "src", "glue.c"),
    "-I" + join(repo, "c", "include"), "-I" + join(repo, "c", "src"),
    // As c/CMakeLists.txt builds it: no fused multiply-add the code did not ask for.
    "-std=c11", "-O3", "-ffp-contract=off", "-DNDEBUG", "-D_DEFAULT_SOURCE", "-DTSM_SHARED", "-DTSM_BUILD",
    ...flags,
    "--no-entry", "-sSTANDALONE_WASM=1", "-sALLOW_MEMORY_GROWTH=1", "-sINITIAL_MEMORY=64MB",
    "-sSTACK_SIZE=1MB", "-sEXPORTED_FUNCTIONS=" + exported.map((f) => "_" + f).join(","),
    "-o", join(dist, name),
  ], { stdio: "inherit" });
  console.log(name, statSync(join(dist, name)).size, "bytes");
}

mkdirSync(dist, { recursive: true });
build("tasmee.wasm", ["-msimd128"]);
build("tasmee-nosimd.wasm", []);
copyFileSync(join(repo, "Sources/TasmeeEngine/Model/tasmee/model.tsm"), join(dist, "model.tsm"));
copyFileSync(join(repo, "Sources/TasmeeEngine/Resources/tasmee/word_spans.json"), join(dist, "word_spans.json"));
for (const f of ["MODEL_LICENSE.md", "NOTICE"]) copyFileSync(join(repo, f), join(dist, f));
