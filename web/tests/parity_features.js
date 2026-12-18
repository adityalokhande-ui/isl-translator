// node parity_features.js <json>  -> compares JS features with the Python ones
const fs = require('fs');
const F = require('../js/features.js');
const d = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const nan = (a) => a.map((f) => f.map((p) => p.map((v) => (v === null ? NaN : v))));
const raw = { pose: nan(d.raw.pose), left: nan(d.raw.left), right: nan(d.raw.right) };
const got = F.clipToSequence(raw, 30);
let worst = 0;
if (got.length !== d.expected.length || got[0].length !== F.FEATURE_DIM) { console.log('FAIL shape', got.length, got[0].length); process.exit(1); }
for (let t = 0; t < got.length; t++) for (let k = 0; k < F.FEATURE_DIM; k++) worst = Math.max(worst, Math.abs(got[t][k] - d.expected[t][k]));
console.log(worst < 1e-4 ? `OK  features parity, max abs diff ${worst.toExponential(2)}` : `FAIL features parity, max abs diff ${worst}`);
process.exit(worst < 1e-4 ? 0 : 1);
