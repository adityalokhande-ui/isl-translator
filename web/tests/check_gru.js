// node check_gru.js <json> -> runs GRURunner and compares with the stored reference logits
const fs = require('fs');
const { GRURunner } = require('../js/gru.js');
const m = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const r = new GRURunner(m);
const res = r.selfCheck(1e-4);
const p = r.predict(m.check.input);
console.log(res.ok ? `OK  GRU selfCheck, max abs error ${res.maxAbsError.toExponential(2)}, top="${p.label}" (${p.confidence.toFixed(3)})` : `FAIL GRU ${JSON.stringify(res)}`);
process.exit(res.ok ? 0 : 1);
