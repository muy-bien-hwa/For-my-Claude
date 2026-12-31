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
  var pieces = [], entries = [], rows = [], things = [];
  var out = null;

  /* 작업을 놓을 자리 — 칸(0~2) × 단(0~2). 비는 자리를 남겨 숨을 틔운다. */
  var SLOTS = [[0, 0], [2, 0], [0, 1], [1, 1], [1, 2], [2, 2]];

  /* 빈 세 자리에 놓는 기물. 선으로만 그린 상자다.
     arrova 의 선반에도 모형과 책이 놓여 있다 — 빈 칸을 비워만 두면 빠진 것처럼 보인다.
     w·h·d 는 칸 크기에 대한 비율, ry 는 제 자리에서 틀어 놓는 각도. */
  var THINGS = [
    /* 책갑 — 뉘어 쌓은 책 세 권. lift 는 제 아래 권들의 두께를 더한 값이다. */
    { bay: 1, tier: 0, parts: [
      { w: .50, h: .085, d: .52, x: 0,    z: 0,    ry: -4, lift: 0 },
      { w: .46, h: .075, d: .48, x: .02,  z: .03,  ry: 3,  lift: .085 },
      { w: .42, h: .070, d: .45, x: -.01, z: -.02, ry: -7, lift: .160 } ] },
    /* 함 — 뚜껑 있는 궤. 뚜껑은 몸 높이(.30)만큼 올려 그 위에 앉힌다. */
    { bay: 2, tier: 1, parts: [
      { w: .40, h: .30, d: .44, x: 0, z: 0, ry: 11, lift: 0 },
      { w: .44, h: .04, d: .48, x: 0, z: 0, ry: 11, lift: .30 } ] },
    /* 지통 — 두루마리를 세워 두는 통. 키를 달리해 둘을 세운다. */
    { bay: 0, tier: 2, parts: [
      { w: .16, h: .62, d: .16, x: -.15, z: .05,  ry: 0,  lift: 0 },
      { w: .12, h: .38, d: .12, x: .06,  z: -.06, ry: 24, lift: 0 },
      { w: .30, h: .055, d: .34, x: .17, z: .09,  ry: -13, lift: 0 } ] }
  ];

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

  /* 선으로만 그린 직육면체. 면 여섯 장에 테두리만 준다. */
  function prism() {
    var g = document.createElement('div');
    g.className = 'thing';
    ['f', 'b', 'r', 'l', 'u', 'd'].forEach(function (k) {
      var s = document.createElement('i');
      s.className = 'thing__f thing__f--' + k;
      g.appendChild(s);
    });
    return g;
  }

  function buildThings() {
    THINGS.forEach(function (t) {
      t.parts.forEach(function (q) {
        var el = prism();
        el.dataset.q = JSON.stringify(q);
        el.dataset.bay = t.bay; el.dataset.tier = t.tier;
        rack.appendChild(el);
        things.push(el);
      });
    });
  }

  function placeThings(ys, bayW, tierH) {
    things.forEach(function (el) {
      var q = JSON.parse(el.dataset.q);
      var w = bayW * q.w, h = tierH * q.h, d = D * q.d;
      var floor = ys[+el.dataset.tier + 1];
      el.style.setProperty('--w', px(w));
      el.style.setProperty('--h', px(h));
      el.style.setProperty('--d', px(d));
      el.style.setProperty('--x', px((+el.dataset.bay - 1) * bayW + bayW * q.x));
      el.style.setProperty('--y', px(floor - h / 2 - 1.5 - tierH * (q.lift || 0)));
      el.style.setProperty('--z', px(D * q.z));
      el.style.setProperty('--ry', (q.ry || 0) + 'deg');
    });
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
    placeThings(ys, bayW, tierH);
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
    /* 선반을 돌리면 바탕도 같이 흐른다 */
    var t = at * 0.0006 + turn * 0.012, s = '';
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
  /* 판은 앞면만 그린다. 90도를 넘기면 뒤에서 보게 되어 글이 뒤집힌다.
     다만 90도 가까이 가면 판이 모로 서서 아무것도 읽히지 않으므로,
     52도에서 묶는다 — 이쯤이 선반 안쪽을 들여다볼 수 있으면서
     판의 앞면도 아직 충분히 보이는 한계다. (cos52° ≈ 0.62) */
  var LIMIT = 52;
  function clamp(v) { return Math.max(-LIMIT, Math.min(LIMIT, v)); }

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
      target = clamp(target + d * 0.16);
    }, { passive: false });

    var drag = null;
    room.addEventListener('pointerdown', function (ev) {
      if (ev.target.closest('.piece')) return;
      drag = { x: ev.clientX, t: target };
      room.classList.add('is-drag');
      room.setPointerCapture(ev.pointerId);
    });
    room.addEventListener('pointermove', function (ev) {
      if (drag) target = clamp(drag.t + (ev.clientX - drag.x) * 0.3);
    });
    function end() { drag = null; room.classList.remove('is-drag'); }
    room.addEventListener('pointerup', end);
    room.addEventListener('pointercancel', end);

    document.addEventListener('keydown', function (ev) {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      var t = ev.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (ev.key === 'ArrowRight') { ev.preventDefault(); target = clamp(target + 22); }
      else if (ev.key === 'ArrowLeft') { ev.preventDefault(); target = clamp(target - 22); }
      else if (ev.key === 'Escape' && out) out.__on ? out.__on(false) : out.classList.remove('is-out');
    });
  }

  function init() {
    if (!rack) return;
    Runner.palette({ ink: '#141412', dim: '#c2c2bc', sig: '#b8402a', bg: '#ffffff' });
    skeleton();
    buildThings();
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
