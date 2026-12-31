/* rack.js — 사방탁자를 세우고 돌린다.
 *
 * 선반은 테두리만 있는 수평면, 기둥은 가는 세로 선. 작업은 선반 위에 선 판이다.
 * 투시를 쓰지 않으므로 어느 각도에서도 제도(製圖) 처럼 보인다.
 */
(function () {
  'use strict';

  var WORKS = window.WORKS || [];
  var Runner = window.PreviewRunner;
  var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var fine = matchMedia('(hover: hover) and (pointer: fine)').matches;

  var room = document.getElementById('room');
  var rack = document.getElementById('rack');
  var indexEl = document.getElementById('index');
  var readout = document.getElementById('readout');
  var asciiEl = document.getElementById('ascii');

  /* 선반 기본 치수 (배율 적용 전) */
  var BW = 840, BH = 600, BD = 230;
  var S = 1, W = BW, H = BH, D = BD;

  var turn = -32, target = -32;
  var pieces = [], entries = [], rows = [];
  var out = null;

  /* 작업을 놓을 자리 — 칸(0~2) × 단(0~2). 비는 자리를 남겨 숨을 틔운다. */
  var SLOTS = [[0, 0], [2, 0], [0, 1], [1, 1], [1, 2], [2, 2]];

  function px(v) { return v.toFixed(1) + 'px'; }

  /* ── 크기 ─────────────────────────────────────────────────────── */
  function fit() {
    var w = innerWidth, h = innerHeight;
    /* 축측 투상에서 돌릴 때의 최악 폭은 √(W²+D²), 높이는 H·cos(rx) + 그 폭·sin(rx).
       어느 각도로 돌려도 화면을 넘지 않게 이 값으로 맞춘다. */
    var RX = 24 * Math.PI / 180;
    var spread = Math.sqrt(BW * BW + BD * BD);
    var pw = spread;
    var ph = BH * Math.cos(RX) + spread * Math.sin(RX);
    var narrow = w < 760;
    S = Math.min((w - (narrow ? 34 : 180)) / pw, (h - (narrow ? 280 : 170)) / ph);
    S = Math.max(0.26, Math.min(1.1, S));
    W = BW * S; H = BH * S; D = BD * S;
    var r = document.documentElement.style;
    r.setProperty('--s', S.toFixed(4));
    r.setProperty('--W', px(W));
    r.setProperty('--H', px(H));
    r.setProperty('--D', px(D));
    place();
    entries.forEach(function (e) { if (e) e.dirty = true; });
    Runner.kick();
  }

  /* ── 뼈대 ─────────────────────────────────────────────────────── */
  function skeleton() {
    var frag = document.createDocumentFragment();
    /* 선반널 넷 */
    for (var i = 0; i < 4; i++) {
      var s = document.createElement('div');
      s.className = 'shelf';
      s.dataset.i = i;
      frag.appendChild(s);
    }
    /* 기둥 여덟 — 칸을 가르는 자리마다 앞뒤로 */
    [-0.5, -1 / 6, 1 / 6, 0.5].forEach(function (fx) {
      [-0.5, 0.5].forEach(function (fz) {
        var p = document.createElement('div');
        p.className = 'post';
        p.dataset.fx = fx; p.dataset.fz = fz;
        frag.appendChild(p);
      });
    });
    rack.appendChild(frag);
  }

  function place() {
    /* 선반 높이 — 위에서 아래로 네 장 */
    var ys = [-H / 2, -H / 6, H / 6, H / 2];
    rack.querySelectorAll('.shelf').forEach(function (s) {
      s.style.setProperty('--y', px(ys[+s.dataset.i]));
    });
    rack.querySelectorAll('.post').forEach(function (p) {
      p.style.setProperty('--x', px(+p.dataset.fx * W));
      p.style.setProperty('--z', px(+p.dataset.fz * D));
    });
    /* 작업 판 */
    var bayW = W / 3, tierH = H / 3;
    var pw = bayW * 0.84, ph = tierH * 0.70;
    pieces.forEach(function (el, i) {
      var bay = SLOTS[i][0], tier = SLOTS[i][1];
      el.style.setProperty('--pw', px(pw));
      el.style.setProperty('--ph', px(ph));
      el.style.setProperty('--x', px((bay - 1) * bayW));
      /* 그 단의 아래 선반 위에 선다 */
      el.style.setProperty('--y', px(ys[tier + 1] - ph / 2 - 1.5));
      el.style.setProperty('--z', px(-D * 0.06));
    });
  }

  /* ── 작업 판 ──────────────────────────────────────────────────── */
  function fileName(w) {
    return w.no + '_' + w.title + (w.status === 'live' ? '.html' : '.wip');
  }

  function buildPieces() {
    WORKS.slice(0, SLOTS.length).forEach(function (w, i) {
      var live = w.status === 'live';
      var el = document.createElement(live ? 'a' : 'div');
      el.className = 'piece' + (live ? '' : ' piece--wip');
      if (live) {
        el.href = 'works/' + w.slug + '/';
        el.setAttribute('aria-label', w.no + ' ' + w.title);
      } else {
        el.tabIndex = 0;
        el.setAttribute('role', 'img');
        el.setAttribute('aria-label', w.no + ' ' + w.title + ' 준비 중');
      }

      var cv = document.createElement('canvas');
      el.appendChild(cv);

      var tag = document.createElement('span');
      tag.className = 'piece__tag';
      tag.textContent = w.title;
      el.appendChild(tag);

      rack.appendChild(el);
      pieces.push(el);

      var entry = Runner.mount(cv, w.preview);
      entries.push(entry);
      if (entry && fine) Runner.track(entry, el);

      function on(v) {
        if (v) {
          if (out && out !== el) out.classList.remove('is-out');
          out = el; el.classList.add('is-out');
          readout.textContent = fileName(w);
          rows[i].classList.add('on');
        } else {
          el.classList.remove('is-out');
          if (out === el) { out = null; readout.textContent = ''; }
          rows[i].classList.remove('on');
        }
      }
      el.__on = on;

      if (fine) {
        el.addEventListener('pointerenter', function () { on(true); });
        el.addEventListener('pointerleave', function () { on(false); });
      } else {
        el.addEventListener('click', function (ev) {
          if (!el.classList.contains('is-out')) { ev.preventDefault(); on(true); }
        });
      }
      el.addEventListener('focus', function () { on(true); });
      el.addEventListener('blur', function () { on(false); });
    });
  }

  /* ── 목록 — 파일명으로 ────────────────────────────────────────── */
  function buildIndex() {
    WORKS.slice(0, SLOTS.length).forEach(function (w, i) {
      var live = w.status === 'live';
      var r = document.createElement(live ? 'a' : 'span');
      r.textContent = fileName(w);
      if (live) r.href = 'works/' + w.slug + '/';
      r.addEventListener('pointerenter', function () { pieces[i].__on(true); });
      r.addEventListener('pointerleave', function () { pieces[i].__on(false); });
      indexEl.appendChild(r);
      rows.push(r);
    });
  }

  /* ── 아스키 바탕 ──────────────────────────────────────────────── */
  var CH = '  ..:-=+';        /* 진한 글자를 빼서 바탕이 넘치지 않게 */
  var aw = 0, ah = 0, at = 0;
  function asciiFit() {
    /* 글자 한 칸의 크기를 직접 재서 격자를 맞춘다 */
    var probe = document.createElement('span');
    probe.style.cssText = 'position:absolute;visibility:hidden;white-space:pre;' +
      'font:11px/1.02 "Azeret Mono",monospace;letter-spacing:.04em';
    probe.textContent = '0'.repeat(100);
    document.body.appendChild(probe);
    var cw = probe.getBoundingClientRect().width / 100;
    var lh = 11 * 1.02;
    probe.remove();
    aw = Math.ceil(innerWidth / cw) + 1;
    ah = Math.ceil(innerHeight / lh) + 1;
  }
  function asciiDraw() {
    if (!aw) return;
    var t = at * 0.0006, s = '';
    for (var y = 0; y < ah; y++) {
      for (var x = 0; x < aw; x++) {
        var v = Math.sin(x * 0.055 + t) * Math.cos(y * 0.10 - t * 0.7)
              + Math.sin((x + y) * 0.035 + t * 1.3) * 0.6;
        var k = Math.max(0, Math.min(CH.length - 1,
                Math.round((v + 1.6) / 3.2 * (CH.length - 1))));
        s += CH[k];
      }
      s += '\n';
    }
    asciiEl.textContent = s;
  }

  /* ── 돌리기 ───────────────────────────────────────────────────── */
  function loop(now) {
    var d = target - turn;
    if (Math.abs(d) > 0.01) {
      turn += d * (reduce ? 1 : 0.1);
      rack.style.setProperty('--turn', turn.toFixed(2) + 'deg');
    }
    if (!reduce && now - at > 120) { at = now; asciiDraw(); }
    requestAnimationFrame(loop);
  }

  function initInput() {
    room.addEventListener('wheel', function (ev) {
      ev.preventDefault();
      var d = Math.abs(ev.deltaY) > Math.abs(ev.deltaX) ? ev.deltaY : ev.deltaX;
      target += d * 0.16;
    }, { passive: false });

    var drag = null;
    room.addEventListener('pointerdown', function (ev) {
      if (ev.target.closest('.piece')) return;
      drag = { x: ev.clientX, t: target };
      room.classList.add('is-drag');
      room.setPointerCapture(ev.pointerId);
    });
    room.addEventListener('pointermove', function (ev) {
      if (drag) target = drag.t + (ev.clientX - drag.x) * 0.3;
    });
    function end() { drag = null; room.classList.remove('is-drag'); }
    room.addEventListener('pointerup', end);
    room.addEventListener('pointercancel', end);

    document.addEventListener('keydown', function (ev) {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      var t = ev.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (ev.key === 'ArrowRight') { ev.preventDefault(); target += 22; }
      else if (ev.key === 'ArrowLeft') { ev.preventDefault(); target -= 22; }
      else if (ev.key === 'Escape' && out) out.__on ? out.__on(false) : out.classList.remove('is-out');
    });
  }

  function init() {
    if (!rack) return;
    Runner.palette({ ink: '#141412', dim: '#c2c2bc', sig: '#b8402a', bg: '#ffffff' });
    skeleton();
    buildIndex();
    buildPieces();
    fit();
    asciiFit();
    asciiDraw();
    initInput();
    rack.style.setProperty('--turn', turn + 'deg');
    addEventListener('resize', function () { fit(); asciiFit(); asciiDraw(); });
    requestAnimationFrame(loop);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else { init(); }
})();
