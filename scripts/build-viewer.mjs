import {cp, mkdir} from "node:fs/promises";
import {build} from "esbuild";

const out = "build/replay";
await mkdir(out, {recursive: true});
await build({
  entryPoints: ["web/wake/app.tsx"],
  outfile: `${out}/wake.js`,
  bundle: true, minify: true, charset: "utf8", legalComments: "inline",
});
await cp("web/wake/index.html", `${out}/index.html`);
await cp("web/wake/style.css", `${out}/wake.css`);
await cp("web/wake/wing-membrane.png", `${out}/wing-membrane.png`);
await cp("licenses", `${out}/licenses`, {recursive: true});
await cp("NOTICE.txt", `${out}/licenses/NOTICE.txt`);
await cp("diagnostics/flight/anatomy/FlyBody-LICENSE.txt", `${out}/licenses/FlyBody.txt`);
