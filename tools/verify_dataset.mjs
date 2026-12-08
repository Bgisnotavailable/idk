// Execute every emitted JavaScript program and compare its pixels to its PNG.
import { createHash } from 'node:crypto';
import { createReadStream, readFileSync, writeFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const script = fileURLToPath(import.meta.url);

function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

function readPng(file) {
  const png = readFileSync(file);
  if (!png.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) {
    throw new Error('Invalid PNG signature');
  }
  let width, height;
  const chunks = [];
  for (let offset = 8; offset < png.length;) {
    const length = png.readUInt32BE(offset);
    const type = png.toString('ascii', offset + 4, offset + 8);
    const data = png.subarray(offset + 8, offset + 8 + length);
    if (data.length !== length) throw new Error('Truncated PNG');
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      if (data[8] !== 8 || data[9] !== 6 || data[10] || data[11] || data[12]) {
        throw new Error('Expected noninterlaced RGBA8 prepared PNG');
      }
    } else if (type === 'IDAT') {
      chunks.push(data);
    }
    offset += length + 12;
  }
  const scanlines = inflateSync(Buffer.concat(chunks));
  const stride = width * 4 + 1;
  if (scanlines.length !== height * stride) throw new Error('PNG data length mismatch');
  const rgba = Buffer.alloc(width * height * 4);
  for (let y = 0; y < height; y++) {
    if (scanlines[y * stride] !== 0) throw new Error('Unexpected prepared PNG filter');
    scanlines.copy(rgba, y * width * 4, y * stride + 1, (y + 1) * stride);
  }
  return { width, height, rgba };
}

class ImageDataShim {
  constructor(data, width, height) {
    if (!(data instanceof Uint8ClampedArray) || data.length !== width * height * 4) {
      throw new Error('Invalid ImageData');
    }
    this.data = data;
    this.width = width;
    this.height = height;
  }
}

async function verifyShard(folder, shard) {
  const lines = readline.createInterface({
    input: createReadStream(path.join(folder, 'jsonl', shard)),
    crlfDelay: Infinity,
  });
  let count = 0;
  for await (const line of lines) {
    if (!line.trim()) continue;
    const record = JSON.parse(line);
    const sourcePng = readPng(path.join(folder, record.image));
    const code = record.messages.find(message => message.role === 'assistant').content;
    const execute = new Function('ImageData', `${code}\n
      const context = {
        imageSmoothingEnabled: true,
        putImageData(image, x, y) {
          if (x !== 0 || y !== 0) throw new Error('Unexpected drawing offset');
          this.output = image;
        }
      };
      drawSprite(context);
      if (context.imageSmoothingEnabled) throw new Error('Smoothing was enabled');
      return context.output;
    `);
    const rendered = execute(ImageDataShim);
    if (rendered.width !== sourcePng.width || rendered.height !== sourcePng.height
        || rendered.width !== record.width || rendered.height !== record.height) {
      throw new Error(`Dimensions differ: ${record.image}`);
    }
    const bytes = Buffer.from(rendered.data.buffer, rendered.data.byteOffset, rendered.data.byteLength);
    if (!bytes.equals(sourcePng.rgba) || sha256(bytes) !== record.rgba_sha256) {
      throw new Error(`JavaScript/PNG pixel mismatch: ${record.image}`);
    }
    count++;
  }
  const stats = statSync(path.join(folder, 'jsonl', shard));
  return { shard, count, size: stats.size, mtimeMs: stats.mtimeMs };
}

if (!isMainThread) {
  try {
    parentPort.postMessage({ result: await verifyShard(workerData.folder, workerData.shard) });
  } catch (error) {
    parentPort.postMessage({ error: error.stack });
  }
} else {
  const folder = path.resolve(process.argv[2] || path.join(path.dirname(script), '..', 'prepared_folder'));
  const closedOnly = process.argv.includes('--closed-shards');
  const resume = closedOnly || process.argv.includes('--resume');
  const summaryPath = path.join(folder, 'preparation_summary.json');
  const summary = existsSync(summaryPath) ? JSON.parse(readFileSync(summaryPath, 'utf8')) : null;
  if (!summary && !closedOnly) throw new Error('Preparation is still running; use --closed-shards for an interim check');
  let selectedShards;
  if (closedOnly && !summary) {
    const all = readdirSync(path.join(folder, 'jsonl')).filter(name => /^(train|validation)-\d+\.jsonl$/.test(name)).sort();
    const latest = new Map();
    for (const name of all) latest.set(name.split('-')[0], name);
    selectedShards = all.filter(name => latest.get(name.split('-')[0]) !== name);
  } else selectedShards = summary.shards;
  const progressPath = path.join(folder, 'verification_progress.json');
  // A normal invocation always checks every PNG again. Resuming is reserved for
  // the live preparation run, whose content-addressed PNGs are immutable.
  const checkpoint = resume && existsSync(progressPath) ? JSON.parse(readFileSync(progressPath, 'utf8')) : {shards: []};
  const previous = checkpoint.shards.filter(item => {
    if (!selectedShards.includes(item.shard)) return false;
    const stats = statSync(path.join(folder, 'jsonl', item.shard));
    return stats.size === item.size && stats.mtimeMs === item.mtimeMs;
  });
  const checked = new Set(previous.map(item => item.shard));
  const shards = selectedShards.filter(name => !checked.has(name));
  const started = Date.now();
  let next = 0, verified = previous.reduce((sum, item) => sum + item.count, 0), complete = previous.length;
  const results = [...previous];
  let lastReport = Date.now();
  async function runWorkerLoop() {
    while (next < shards.length) {
      const shard = shards[next++];
      const result = await new Promise((resolve, reject) => {
        const worker = new Worker(script, { workerData: { folder, shard } });
        worker.once('error', reject);
        worker.once('message', message => {
          if (message.error) reject(new Error(message.error));
          else resolve(message.result);
        });
        worker.once('exit', code => {
          if (code) reject(new Error(`Verification worker exited with ${code}`));
        });
      });
      verified += result.count;
      complete++;
      results.push(result);
      writeFileSync(progressPath, JSON.stringify({images: verified, shards: results}, null, 2) + '\n');
      if (Date.now() - lastReport >= 15000 || complete === selectedShards.length) {
        console.log(`JavaScript verified: ${verified.toLocaleString()} images; ${complete}/${selectedShards.length} shards`);
        lastReport = Date.now();
      }
    }
  }
  try {
    await Promise.all(Array.from({ length: Math.min(4, shards.length) }, runWorkerLoop));
    if (closedOnly && !summary) {
      console.log(`Interim check passed: ${verified.toLocaleString()} images in ${results.length} completed shards. Full dataset verification remains pending.`);
      process.exit(0);
    }
    if (verified !== summary.counts.kept) throw new Error('Verified count differs from prepared count');
    const verification = { status: 'passed', images: verified, shards: results, elapsed_seconds: (Date.now() - started) / 1000, method: 'Execute createSprite and drawSprite in Node.js, decode each prepared PNG independently, and compare all RGBA bytes and dimensions' };
    writeFileSync(path.join(folder, 'verification.json'), JSON.stringify(verification, null, 2) + '\n');
    summary.verification.javascript_execution = `passed for all ${verified} retained images`;
    writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + '\n');
    console.log(`PASS: all ${verified.toLocaleString()} JavaScript renderings exactly match their prepared PNGs.`);
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  }
}
