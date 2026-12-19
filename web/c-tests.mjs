// The C library's own test suites (c/tests), compiled to WebAssembly and run in Node: the
// pinned hashes of c/tests/test_engine.c must hold for the wasm SIMD kernels and for the
// plain loops, as they do for every native CPU.
//
//     node c-tests.mjs           needs emcc (the Emscripten SDK) on the PATH
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repo = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = mkdtempSync(join(tmpdir(), "tasmee-wasm-tests-"));
const sources = readdirSync(join(repo, "c", "src")).filter((f) => f.endsWith(".c")).sort().map((f) => join(repo, "c", "src", f));
const emcc = process.platform === "win32" ? "emcc.bat" : "emcc";

try {
  for (const suite of ["test_engine", "test_checker", "test_grader"]) {
    for (const [kernels, flags] of [["simd128", ["-msimd128"]], ["portable", []]]) {
      const js = join(out, `${suite}-${kernels}.cjs`);
      execFileSync(emcc, [
        ...sources, join(repo, "c", "tests", suite + ".c"),
        "-I" + join(repo, "c", "include"), "-I" + join(repo, "c", "src"),
        "-std=c11", "-O3", "-ffp-contract=off", "-D_DEFAULT_SOURCE", ...flags,
        // The tests read the model and their vectors from the repository: Node's own file system.
        "-sNODERAWFS=1", "-sALLOW_MEMORY_GROWTH=1", "-sSTACK_SIZE=1MB", "-sEXIT_RUNTIME=1",
        "-o", js,
      ], { stdio: "inherit" });
      console.log(`--- ${suite} (${kernels})`);
      execFileSync(process.execPath, [js], { cwd: repo, stdio: "inherit" });
    }
  }
} finally {
  rmSync(out, { recursive: true, force: true });
}
