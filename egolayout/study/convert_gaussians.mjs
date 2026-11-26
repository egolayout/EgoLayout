#!/usr/bin/env node

import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";

function usage() {
  console.error(
    "Usage: node --max-old-space-size=12288 convert_gaussians.mjs " +
      "INPUT.ply OUTPUT.ksplat [--sh-degree 2] [--compression-level 1] " +
      "[--minimum-alpha 1] [--min-gaussians 1]",
  );
}

function parseArguments(argv) {
  const positional = [];
  const options = {
    shDegree: 2,
    compressionLevel: 1,
    minimumAlpha: 1,
    minGaussians: 1,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const value = argv[index];
    if (!value.startsWith("--")) {
      positional.push(value);
      continue;
    }
    const next = argv[++index];
    if (next === undefined) throw new Error(`Missing value for ${value}`);
    if (value === "--sh-degree") options.shDegree = Number(next);
    else if (value === "--compression-level") options.compressionLevel = Number(next);
    else if (value === "--minimum-alpha") options.minimumAlpha = Number(next);
    else if (value === "--min-gaussians") options.minGaussians = Number(next);
    else throw new Error(`Unknown option: ${value}`);
  }
  if (positional.length !== 2) {
    usage();
    process.exit(2);
  }
  if (![0, 1, 2].includes(options.shDegree)) throw new Error("--sh-degree must be 0, 1, or 2");
  if (![0, 1, 2].includes(options.compressionLevel)) {
    throw new Error("--compression-level must be 0, 1, or 2");
  }
  if (!Number.isInteger(options.minimumAlpha) || options.minimumAlpha < 0 || options.minimumAlpha > 255) {
    throw new Error("--minimum-alpha must be an integer in [0, 255]");
  }
  return { input: positional[0], output: positional[1], ...options };
}

async function loadConverter(projectRoot) {
  const vendorDir = path.join(projectRoot, "vendor");
  const viewerPath = path.join(vendorDir, "gaussian-splats-3d.module.js");
  const threePath = path.join(vendorDir, "three.module.min.js");
  const threeCorePath = path.join(vendorDir, "three.core.min.js");
  const temporaryDir = await fs.mkdtemp(path.join(os.tmpdir(), "ksplat-converter-"));
  const temporaryThree = path.join(temporaryDir, "three.module.min.mjs");
  const temporaryThreeCore = path.join(temporaryDir, "three.core.min.mjs");
  const temporaryModule = path.join(temporaryDir, "gaussian-splats-3d.module.mjs");
  let threeSource = await fs.readFile(threePath, "utf8");
  threeSource = threeSource.replaceAll("./three.core.min.js", "./three.core.min.mjs");
  await fs.writeFile(temporaryThreeCore, await fs.readFile(threeCorePath));
  await fs.writeFile(temporaryThree, threeSource);
  let source = await fs.readFile(viewerPath, "utf8");
  const threeUrl = pathToFileURL(temporaryThree).href;
  source = source.replaceAll("from 'three'", `from '${threeUrl}'`);
  source = source.replaceAll('from "three"', `from "${threeUrl}"`);
  await fs.writeFile(temporaryModule, source);
  globalThis.window = {
    setTimeout: globalThis.setTimeout,
    clearTimeout: globalThis.clearTimeout,
    setInterval: globalThis.setInterval,
    clearInterval: globalThis.clearInterval,
  };
  try {
    return await import(pathToFileURL(temporaryModule).href);
  } finally {
    await fs.rm(temporaryDir, { recursive: true, force: true });
  }
}

function exactArrayBuffer(buffer) {
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const projectRoot = path.dirname(fileURLToPath(import.meta.url));
  const inputPath = path.resolve(options.input);
  const outputPath = path.resolve(options.output);
  const input = await fs.readFile(inputPath);
  const GaussianSplats3D = await loadConverter(projectRoot);

  console.error(
    `Converting ${inputPath} with SH${options.shDegree}, compression=${options.compressionLevel}, ` +
      `minimumAlpha=${options.minimumAlpha}`,
  );
  const splatBuffer = await GaussianSplats3D.PlyLoader.loadFromFileData(
    exactArrayBuffer(input),
    options.minimumAlpha,
    options.compressionLevel,
    true,
    options.shDegree,
  );
  const header = GaussianSplats3D.SplatBuffer.parseHeader(splatBuffer.bufferData);
  const sectionHeaders = GaussianSplats3D.SplatBuffer.parseSectionHeaders(
    header,
    splatBuffer.bufferData,
    GaussianSplats3D.SplatBuffer.HeaderSizeBytes,
    true,
  );
  const minimumShDegree = Math.min(...sectionHeaders.map((section) => section.sphericalHarmonicsDegree));

  if (header.splatCount < options.minGaussians) {
    throw new Error(
      `Converted asset has only ${header.splatCount} Gaussians; expected at least ${options.minGaussians}`,
    );
  }
  if (header.compressionLevel !== options.compressionLevel) {
    throw new Error(
      `Converted compression level is ${header.compressionLevel}; expected ${options.compressionLevel}`,
    );
  }
  if (minimumShDegree < options.shDegree) {
    throw new Error(`Converted asset contains SH${minimumShDegree}; expected SH${options.shDegree}`);
  }

  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  const temporaryOutput = `${outputPath}.tmp-${process.pid}`;
  await fs.writeFile(temporaryOutput, Buffer.from(splatBuffer.bufferData));
  await fs.rename(temporaryOutput, outputPath);
  console.log(
    JSON.stringify(
      {
        input: inputPath,
        output: outputPath,
        gaussians: header.splatCount,
        compression_level: header.compressionLevel,
        spherical_harmonics_degree: minimumShDegree,
        bytes: splatBuffer.bufferData.byteLength,
      },
      null,
      2,
    ),
  );
}

main().catch((error) => {
  console.error(error?.stack || String(error));
  process.exit(1);
});
