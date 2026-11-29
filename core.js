/* Shared core (browser + node tests): SAM preprocessing, prompt decoding, auto-segmentation. Mirrors tools/auto_ref.py */
(function (root) {
  const S = 1024;
  const MEAN = [123.675, 116.28, 103.53], STD = [58.395, 57.12, 57.375];
  const GRID = 7, MIN_IOU = 0.82, MIN_STAB = 0.85, MIN_AREA = 0.004, MAX_AREA = 0.80, NMS_IOU = 0.70, CONTAIN = 0.92, MAX_OBJ = 24;

  // rgba: Uint8(Clamped)Array of the working image (long side == 1024) -> planar float tensor data 3x1024x1024
  function preprocess(rgba, w, h) {
    const out = new Float32Array(3 * S * S), plane = S * S;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4, o = y * S + x;
      out[o] = (rgba[i] - MEAN[0]) / STD[0];
      out[plane + o] = (rgba[i + 1] - MEAN[1]) / STD[1];
      out[2 * plane + o] = (rgba[i + 2] - MEAN[2]) / STD[2];
    }
    return out;
  }

  function count(m) { let c = 0; for (let i = 0; i < m.length; i++) if (m[i]) c++; return c; }
  function iou(a, b) { let I = 0, U = 0; for (let i = 0; i < a.length; i += 7) { const x = a[i], y = b[i]; if (x && y) I++; if (x || y) U++; } return U ? I / U : 0; }
  function containment(a, b) { let I = 0, ca = 0, cb = 0; for (let i = 0; i < a.length; i += 7) { if (a[i]) ca++; if (b[i]) cb++; if (a[i] && b[i]) I++; } const m = Math.min(ca, cb); return m ? I / m : 0; }
  function union(masks, n) { const o = new Uint8Array(n); for (const m of masks) for (let i = 0; i < n; i++) if (m[i]) o[i] = 1; return o; }
  function subtract(a, b) { const o = new Uint8Array(a.length); for (let i = 0; i < a.length; i++) if (a[i] && !b[i]) o[i] = 1; return o; }
  function bbox(m, w, h) {
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    return x1 < 0 ? null : [x0, y0, x1, y1];
  }
  function paintCircle(m, w, h, cx, cy, r, v) {
    const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(w - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(h - 1, Math.ceil(cy + r)), r2 = r * r;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const dx = x - cx, dy = y - cy; if (dx * dx + dy * dy <= r2) m[y * w + x] = v ? 1 : 0; }
  }
  function stability(l) { let hi = 0, lo = 0; for (let i = 0; i < l.length; i++) { if (l[i] > 1) hi++; if (l[i] > -1) lo++; } return lo ? hi / lo : 0; }
  function nms(c, iouThr, conThr, max) {
    const s = c.slice().sort((a, b) => b.score - a.score), kept = [];
    for (const k of s) { let ok = true; for (const q of kept) if (iou(k.mask, q.mask) > iouThr || containment(k.mask, q.mask) > conThr) { ok = false; break; } if (ok) kept.push(k); if (kept.length >= max) break; }
    return kept;
  }

  // points: [{x,y,positive}] in working-image pixels (== SAM 1024 frame because long side is 1024)
  async function decode(ort, dec, emb, w, h, points, prevLow) {
    const n = points.length + 1, coords = new Float32Array(n * 2), labels = new Float32Array(n);
    points.forEach((p, i) => { coords[i * 2] = p.x; coords[i * 2 + 1] = p.y; labels[i] = p.positive ? 1 : 0; });
    labels[n - 1] = -1; // padding point (no box prompt)
    const feeds = {
      image_embeddings: emb,
      point_coords: new ort.Tensor('float32', coords, [1, n, 2]),
      point_labels: new ort.Tensor('float32', labels, [1, n]),
      mask_input: new ort.Tensor('float32', prevLow || new Float32Array(256 * 256), [1, 1, 256, 256]),
      has_mask_input: new ort.Tensor('float32', new Float32Array([prevLow ? 1 : 0]), [1]),
      orig_im_size: new ort.Tensor('float32', new Float32Array([h, w]), [2]),
    };
    const r = await dec.run(feeds);
    const logits = r.masks.data, mask = new Uint8Array(logits.length);
    if (logits.length !== w * h) throw new Error('mask size mismatch');
    for (let i = 0; i < logits.length; i++) if (logits[i] > 0) mask[i] = 1;
    return { mask, low: new Float32Array(r.low_res_masks.data), iou: r.iou_predictions.data[0], stability: stability(logits) };
  }

  async function autoSegment(ort, dec, emb, w, h, onProgress, gridN) {
    const GN = gridN || GRID; const cands = [], total = GN * GN; let done = 0;
    for (let j = 0; j < GN; j++) for (let i = 0; i < GN; i++) {
      const r = await decode(ort, dec, emb, w, h, [{ x: (i + 0.5) / GN * w, y: (j + 0.5) / GN * h, positive: true }], null);
      const area = count(r.mask) / (w * h);
      if (r.iou >= MIN_IOU && r.stability >= MIN_STAB && area >= MIN_AREA && area <= MAX_AREA) cands.push({ mask: r.mask, score: r.iou * r.stability });
      done++; if (onProgress) await onProgress(done, total);
    }
    return nms(cands, NMS_IOU, CONTAIN, MAX_OBJ);
  }

  const api = { S, preprocess, count, iou, containment, union, subtract, bbox, paintCircle, stability, nms, decode, autoSegment };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.SegCore = api;
})(typeof self !== 'undefined' ? self : this);
