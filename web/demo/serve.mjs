// A static server for the demo page: node demo/serve.mjs [port], then open the address it prints.
// (A page cannot load modules, WebAssembly or the microphone from file://.)
import { createServer } from "node:http";
import { createReadStream, statSync } from "node:fs";
import { dirname, extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".tsm": "application/octet-stream", ".wav": "audio/wav", ".md": "text/plain; charset=utf-8",
};

export function serve(port = 8080) {
  const server = createServer((request, response) => {
    let path = decodeURIComponent(new URL(request.url, "http://x").pathname);
    if (path === "/") path = "/demo/index.html";
    const file = normalize(join(root, path));
    if (file !== root && !file.startsWith(root + sep)) return response.writeHead(403).end();
    let size;
    try {
      const s = statSync(file);
      if (!s.isFile()) throw new Error("not a file");
      size = s.size;
    } catch {
      return response.writeHead(404).end("not found");
    }
    response.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream", "content-length": size,
                              "cache-control": "no-cache" });
    createReadStream(file).pipe(response);
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve(server)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const server = await serve(+process.argv[2] || 8080);
  console.log(`http://127.0.0.1:${server.address().port}/`);
}
