(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ExplorerCore = factory();
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Plot time (s from odor onset) <-> video time (s), with the container-rate sync of trial_explorer.sync_params.
  function videoTime(tRel, sync) { return sync.t0 + tRel * sync.rate; }
  function trialTime(videoT, sync) { return (videoT - sync.t0) / sync.rate; }

  // CSS transform (transform-origin 0 0) that maps a square crop box onto a viewPx square viewport.
  function cropTransform(crop, viewPx) {
    var s = viewPx / crop.side, tx = -crop.x0 * s, ty = -crop.y0 * s;
    return {scale: s, tx: tx, ty: ty, css: "translate(" + tx + "px, " + ty + "px) scale(" + s + ")"};
  }

  // axis = {left, width, tMin, tMax}
  function timeToX(t, axis) { return axis.left + (t - axis.tMin) / (axis.tMax - axis.tMin) * axis.width; }
  function xToTime(x, axis) { return axis.tMin + (x - axis.left) / axis.width * (axis.tMax - axis.tMin); }

  function nearestSample(t, tStart, dt, n) {
    var i = Math.round((t - tStart) / dt);
    return Math.min(Math.max(i, 0), n - 1);
  }

  function isGap(v) { return v === null || v === undefined || (typeof v === "number" && isNaN(v)); }

  // Runs of [t, y] pairs, broken at null / NaN.
  function segments(values, tStart, dt) {
    var out = [], cur = [];
    for (var i = 0; i < values.length; i++) {
      if (isGap(values[i])) {
        if (cur.length) { out.push(cur); cur = []; }
      } else {
        cur.push([tStart + i * dt, values[i]]);
      }
    }
    if (cur.length) out.push(cur);
    return out;
  }

  // Ticks at steps of 1/2/5 x 10^k inside [lo, hi], at most about maxTicks of them.
  function niceTicks(lo, hi, maxTicks) {
    var span = hi - lo;
    if (!(span > 0) || !(maxTicks > 0)) return [lo];
    var raw = span / maxTicks, mag = Math.pow(10, Math.floor(Math.log10(raw))), step = mag;
    var mults = [1, 2, 5, 10];
    for (var j = 0; j < mults.length; j++) {
      step = mults[j] * mag;
      if (span / step <= maxTicks) break;
    }
    var first = Math.ceil(lo / step - 1e-9), out = [];
    for (var k = first; k * step <= hi + 1e-9; k++) out.push(Math.round(k * step * 1e9) / 1e9);
    return out;
  }

  // left plot margin wide enough for right-aligned lane labels (12 px font, ~6.5 px a character)
  function axisLeft(names, min) {
    var n = 0; (names || []).forEach(function (x) { n = Math.max(n, String(x).length); });
    return Math.max(min, Math.ceil(n * 6.5 + 12));
  }
  return {axisLeft: axisLeft, videoTime: videoTime, trialTime: trialTime, cropTransform: cropTransform, timeToX: timeToX,
          xToTime: xToTime, nearestSample: nearestSample, segments: segments, niceTicks: niceTicks};
}));
