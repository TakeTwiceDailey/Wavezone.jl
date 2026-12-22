<!-- The home page's logo: waves from a pulsing body spread over the grid, infinity folds into view, and
     the camera tilts until space has become the logo's spacetime diagram.
     Plays once per page load, and again on a click. With reduced motion or without JavaScript, the
     finished logo is shown.
     The shapes in logo_animation.svg are those of logo/wavezone-lockup-tagline.svg, rounded to 0.01. -->
<script lang="ts">
let played = false  // since the page loaded; returning to the home page shows the finished logo
</script>

<script setup lang="ts">
// @ts-nocheck
import { onMounted, onUnmounted, ref } from 'vue'
import logo from './logo_animation.svg?raw'

const el = ref(null), ready = ref(false)

// The logo is a Penrose diagram in units where scri+ runs from (0,0) to (100,100). Here R is the
// distance from its axis and T the height above its middle, so light moves at 45 degrees and
// scri+ is R + T = 100. Everything is drawn from (R, T) by one orthographic camera that starts
// above the grid and ends edge-on. Stylised, not a simulation.
const NS = 'http://www.w3.org/2000/svg'
const AX = 37.2, AY = 166.56, K1 = 1.32      // the logo's axis, middle height and scale
const CX = 439, S = 142                      // the opening view: centre, and radius of infinity
const END = 6.8
const T = { on:[0,.6], fold:[1.25,2.4], tilt:[2.75,4.6], half:[4.5,5.2], pan:[4.45,5.45], swap:[5.8,6.0], words:[5.1,6.1], tag:[5.75,6.65] }
const EMIT = [.55, 1.55, 2.55], T0 = [-72, -32, 8], COL = ['purple', 'green', 'red']
const BEND = .002                            // curvature of a slice

const clamp = x => Math.min(1, Math.max(0, x))
const span = (t, [a, b]) => clamp((t - a)/(b - a))
const smooth = x => x*x*x*(x*(6*x - 15) + 10)

// Time on the axis: steady while the source pulses, then on to the top corner.
const TOP = 5.8
const clock = t => t < 2.55 ? 8 + 40*(t - 2.55) : (u => 8 + 92*(1.217*u - .217*u*u))(clamp((t - 2.55)/(TOP - 2.55)))
// A slice through the axis at Ta is T = Ta + BEND R^2; it meets scri+ at R = rim(Ta).
const rim = Ta => (Math.sqrt(1 + 4*BEND*Math.max(0, 100 - Ta)) - 1)/(2*BEND)
const front = d => d <= 0 ? 0 : (1 - Math.sqrt(Math.max(0, 1 - 4*BEND*d)))/(2*BEND)   // R - BEND R^2 = d
const ARR = T0.map(a => (100 - a)/2)         // R where each wave meets scri+

// A slice through the grid, as in GridSchematic.vue: a square block and the round patches about it, with
// the same spacing h in both. Its outer circle starts off screen, and is infinity.
const ROUT = 460, NC = 9, Q = ROUT/3, grid = [], blocks = []
{ const at = (side, u, w) => { const e = Math.hypot(1, u), r = Q*e + w*(ROUT - Q*e)   // straight out from the square
    let p = [r/e, r*u/e]
    for (let k = 0; k < side; k++) p = [-p[1], p[0]]
    return p }
  const line = (n, f) => Array.from({ length:n + 1 }, (_, i) => f(i/n))
  for (let i = 0; i <= NC; i++) { const v = Q*(2*i/NC - 1), to = i % NC ? grid : blocks
    to.push(line(NC, x => [v, Q*(2*x - 1)]), line(NC, x => [Q*(2*x - 1), v])) }
  for (let side = 0; side < 4; side++) {
    for (let i = 0; i < NC; i++) (i ? grid : blocks).push(line(8, w => at(side, 2*i/NC - 1, w)))
    for (let j = 1; j <= NC; j++) (j < NC ? grid : blocks).push(line(18, x => at(side, 2*x - 1, j/NC))) } }

function make(root) {
  const $ = id => root.querySelector('#wz-' + id)
  const show = (e, o) => { e.style.opacity = o; e.style.visibility = o > .002 ? 'visible' : 'hidden' }
  const el = (parent, tag, cls) => { const e = document.createElementNS(NS, tag); if (cls) e.setAttribute('class', cls); parent.appendChild(e); return e }
  const set = (e, o) => { for (const k in o) e.setAttribute(k, o[k]) }
  // The logo's squiggles as (distance along the ray, distance off it), in logo units.
  const wig = COL.map((c, n) => $('wave-' + c).getAttribute('points').trim().split(' ').map(p => p.split(',').map(Number))
    .map(([x, y]) => [(x - (y - (100 - T0[n])))/Math.SQRT2, (x + (y - (100 - T0[n])))/Math.SQRT2]))
  const waves = COL.map(c => { const g = $('rings'); return {
    trail: [0, 1, 2].map(() => el(g, 'ellipse', 'ring s-' + c)), hist: [0, 1, 2, 3].map(() => el(g, 'ellipse', 'ring s-' + c)),
    flash: el($('flash'), 'ellipse', 'ring s-' + c), left: el($('mirror'), 'path', 'wave s-' + c),
    right: el($('rays'), 'path', 'wave s-' + c), dot: el($('dots'), 'circle', 'f-' + c) } })

  return function render(t) {
    const Ta = clock(t), Rm = rim(Ta), Tm = 100 - Rm
    const alpha = Math.PI/2*smooth(span(t, T.tilt)), s = Math.sin(alpha), c = Math.cos(alpha)
    const f = smooth(span(t, T.fold)), pan = smooth(span(t, T.pan)), tilt = smooth(span(t, T.tilt)), swap = span(t, T.swap)
    const k = S/rim(clock(Math.min(t, T.tilt[0]))), K = k + (K1 - k)*tilt     // px per unit
    const ox = CX + (AX - CX)*pan, oy = 167 + (AY - 167)*tilt
    const Y = z => oy - K*s*z, on = smooth(span(t, T.on))
    // Distance on the opening grid -> R on the slice. Folding brings infinity in from off screen.
    const zoom = 1 + (S/ROUT - 1)*f, fold = d => d*zoom
    const ell = (e, R, z) => set(e, { cx:ox, cy:Y(z), rx:K*R, ry:Math.max(.01, K*R*c) })

    // Grid, lying on the current slice.
    const go = on*(1 - smooth(span(t, [T.tilt[0] + .3, T.tilt[1] - .1])))
    show($('grid'), .5*go); show($('blocks'), .9*go)
    const lay = lines => lines.map(l => 'M' + l.map(([x, y]) => { const d = Math.hypot(x, y) || 1e-9, R = fold(d)/S*Rm
      return (ox + K*R*x/d).toFixed(1) + ' ' + (Y(Ta + BEND*R*R) + K*R*c*y/d).toFixed(1) }).join('L')).join('')
    if (go > .002) { $('grid').setAttribute('d', lay(grid)); $('blocks').setAttribute('d', lay(blocks)) }
    // The view fades towards its edges, clear of the page's text, until the whole disc fits.
    const fits = smooth(clamp((235 - fold(ROUT))/80))
    set($('fade'), { gradientTransform:`translate(${ox} ${oy}) scale(1 ${.44 + .56*fits})`, r:430 + 500*fits })

    // Spacetime: the region between the far past and the top corner.
    const body = side => { const b = 100*c, p = []            // convex outline of two cones on a common circle
      const cut = s > c ? Math.asin(Math.min(1, b/(100*s))) : Math.PI/2
      for (let i = 0; i <= 24; i++) { const a = -cut + 2*cut*i/24; p.push([ox + side*K*100*Math.cos(a), oy + K*b*Math.sin(a)]) }
      return 'M' + [[ox, oy - K*Math.max(100*s, b)], ...p, [ox, oy + K*Math.max(100*s, b)]].map(q => q[0].toFixed(2) + ' ' + q[1].toFixed(2)).join('L') + 'Z' }
    const bo = smooth(clamp((tilt - .3)/.5))
    $('fillR').setAttribute('d', body(1)); $('fillL').setAttribute('d', body(-1)); show($('fillR'), bo); show($('fillL'), bo)
    const half = smooth(span(t, T.half)), edge = smooth(span(t, [T.tilt[1] - .25, T.tilt[1] + .3]))
    set($('mirror'), { transform:`translate(${ox} 0) scale(${1 - half} 1) translate(${-ox} 0)` }); show($('mirror'), half < 1 ? 1 - half*half : 0)
    for (const [id, x] of [['pastR', 1], ['pastL', -1]]) { set($(id), { d:`M${ox + x*K*100} ${oy}L${ox} ${oy + K*100}` }); show($(id), edge) }
    set($('axis'), { d:`M${ox} ${oy - K*100}V${oy + K*100}` }); show($('axis'), half)

    // Infinity: the slice's rim, then the edge it sweeps out.
    ell($('rim'), Rm*fold(ROUT)/S, Tm); show($('rim'), smooth(clamp((f - .1)/.4))*(1 - smooth(clamp((tilt - .55)/.4))))
    for (const [id, x] of [['scriR', 1], ['scriL', -1]]) { set($(id), { d:`M${ox + x*K*100} ${oy}L${ox + x*K*Rm} ${oy - K*Tm}`, 'stroke-width':7.4*K }); show($(id), smooth(clamp((tilt - .8)/.2))) }
    // "Now": the slice seen from the side.
    const nowLine = side => { const p = []; for (let i = 0; i <= 16; i++) { const R = Rm*i/16; p.push((ox + side*K*R).toFixed(2) + ' ' + (oy - K*(Ta + BEND*R*R)).toFixed(2)) } return 'M' + p.join('L') }
    const no = .8*smooth(clamp((tilt - .75)/.25))*(1 - smooth(clamp((Ta - 80)/18)))
    $('nowR').setAttribute('d', nowLine(1)); $('nowL').setAttribute('d', nowLine(-1)); show($('nowR'), no); show($('nowL'), no)

    waves.forEach((w, n) => {
      const age = t - EMIT[n], Rn = Math.min(front(Ta - T0[n]), ARR[n]), there = Rn >= ARR[n] - 1e-6
      // A wave sent out before the fold ends crosses the grid at a steady speed, reaching infinity when it
      // reaches scri+, and eases onto its place in spacetime as the camera tilts.
      const Re = age => { const R = Math.min(front(clock(EMIT[n] + age) - T0[n]), ARR[n])
        if (EMIT[n] >= T.fold[1]) return R
        const m = smooth(span(t, [T.tilt[0], T.tilt[0] + .6]))
        return (1 - m)*fold(Math.min(ROUT, VG[n]*Math.max(0, age)))/S*Rm + m*R }
      w.trail.forEach((e, j) => { const a = age - .07*j, R = a > 0 ? Re(a) : 0
        const gone = there ? smooth(clamp((t - tArr[n])/.25)) : 0
        ell(e, R, T0[n] + (tilt > 0 ? Rn : 0) || 0); if (tilt === 0) e.setAttribute('cy', Y(Ta))
        e.setAttribute('stroke-width', [6, 4, 2.6][j]); show(e, a > 0 ? on*[1, .55, .3][j]*(1 - gone)*(1 - smooth(clamp((tilt - (j ? 0 : .6))/(j ? .3 : .35)))) : 0) })
      // The cone each wave leaves in spacetime, as rings that stack up.
      w.hist.forEach((e, j) => { const R = ARR[n]*(j + 1)/4; ell(e, R, T0[n] + R); e.setAttribute('stroke-width', 2)
        show(e, R <= Rn ? .6*smooth(clamp((tilt - .08)/.3))*(1 - smooth(clamp((tilt - .55)/.35))) : 0) })
      const h = there ? clamp((t - tArr[n])/.6) : 0
      ell(w.flash, ARR[n]*(1 + .10*h), 100 - ARR[n]); w.flash.setAttribute('stroke-width', 9*(1 - h) + .5); show(w.flash, h > 0 && h < 1 ? .8*(1 - h)*(1 - tilt) : 0)
      // The cone's outline, which exists once the camera is lower than 45 degrees; it becomes the squiggle.
      const L = Rn*Math.SQRT2, q = s > c ? c/s : 1, amp = smooth(clamp((tilt - .55)/.4))
      const ex = Rn*Math.sqrt(1 - q*q), ey = s*Rn - c*q*Rn, len = Math.hypot(ex, ey)
      if (len > .5 && age > 0) { const u = [ex/len, ey/len], p = wig[n], m = [], g = len/L
        for (let i = 0; i < p.length && p[i][0] <= L; i++) m.push([u[0]*p[i][0]*g + u[1]*p[i][1]*amp, u[1]*p[i][0]*g - u[0]*p[i][1]*amp])
        const path = x => 'M' + m.map(v => (ox + x*K*v[0]).toFixed(2) + ' ' + (Y(T0[n]) - K*v[1]).toFixed(2)).join('L')
        for (const [e, x] of [[w.right, 1], [w.left, -1]]) { if (m.length) e.setAttribute('d', path(x)); e.setAttribute('stroke-width', 4.5*K*(.5 + .5*amp)); show(e, m.length > 1 ? smooth(clamp((tilt - .5)/.2)) : 0) }
      } else { show(w.right, 0); show(w.left, 0) }
      const pop = age > 0 ? 1 + 1.1*Math.exp(-age/.16)*Math.min(1, age/.05) : 0
      set(w.dot, { cx:ox, cy:Y(T0[n]), r:(7*K1 + 2.2*(1 - tilt))*pop }); show(w.dot, age > 0 ? 1 : 0)
    })
    // The pulsing body itself, until the camera tilts away from it.
    set($('source'), { cx:ox, cy:Y(Ta), r:9.5 }); show($('source'), t < EMIT[0] ? on : 0)

    // Hand over to the logo's own shapes, which lie exactly underneath.
    show($('scene'), 1 - swap); show($('mark'), swap > 0 ? 1 : 0)
    const words = [...$('words').children], w = T.words, d = (w[1] - w[0])*.5
    words.forEach((e, i) => { const a = w[0] + i/Math.max(1, words.length - 1)*d, p = smooth(span(t, [a, a + d])); show(e, p); e.setAttribute('transform', `translate(0 ${6*(1 - p)})`) })
    const p = smooth(span(t, T.tag)); show($('tagline'), p); set($('tagline'), { transform:`translate(0 ${6*(1 - p)})` })
  }
}
// When each wave reaches scri+.
const tArr = T0.map(a => { const goal = a + ARR[T0.indexOf(a)] - BEND*ARR[T0.indexOf(a)]**2; let lo = 0, hi = TOP; for (let i = 0; i < 40; i++) { const m = (lo + hi)/2; clock(m) < goal ? lo = m : hi = m } return hi })
// Each wave's speed across the grid, so that it reaches the grid's edge just as it reaches scri+.
const VG = tArr.map((ta, n) => ROUT/(ta - EMIT[n]))

let render, time = 0, last = null, frame = 0
function tick(ts) {
  if (last !== null) time = Math.min(END, time + Math.min(0.1, (ts - last)/1000))
  last = ts
  render(time)
  frame = time < END ? requestAnimationFrame(tick) : 0
}
function play() {
  cancelAnimationFrame(frame)
  time = 0; last = null
  frame = requestAnimationFrame(tick)
}

onMounted(() => {
  render = make(el.value)
  const still = new URLSearchParams(location.search).get('t')  // ?t=3.2 freezes a frame, for checks
  if (still !== null) render(+still)
  else if (played || matchMedia('(prefers-reduced-motion: reduce)').matches) render(END)
  else { render(0); play() }
  played = true
  ready.value = true
})
onUnmounted(() => cancelAnimationFrame(frame))
</script>

<template>
  <div ref="el" class="wz-logo" :class="{ ready }" @click="play" v-html="logo" />
</template>

<style>
.wz-logo { --wz-grid:#4063d8; --wz-fill:#E6EAF7; --wz-line:#A3A8B8; --wz-ink:#1E2233; --wz-red:#CB3C33; --wz-green:#389826; --wz-purple:#9558B2; --wz-grey:#596075 }
:root.dark .wz-logo { --wz-grid:#7a95ea; --wz-fill:#2B3350; --wz-line:#5D6580; --wz-ink:#EEF1F8; --wz-red:#E8726A; --wz-green:#5DBB4A; --wz-purple:#C08ADB; --wz-grey:#B4BACB }
.wz-logo svg { display:block; width:100%; overflow:visible; cursor:pointer }
.wz-logo .grid,.wz-logo .line,.wz-logo .now,.wz-logo .scri,.wz-logo .ring,.wz-logo .wave { fill:none; stroke-linecap:round; stroke-linejoin:round }
.wz-logo .grid { stroke: var(--wz-grid); stroke-width:1.5 }
.wz-logo .blocks { stroke-width:2.6 }
.wz-logo .now { stroke: var(--wz-grid); stroke-width:3 }
.wz-logo .line { stroke: var(--wz-line) }
.wz-logo .scri { stroke: var(--wz-ink) }
.wz-logo .f-fill { fill: var(--wz-fill) }
.wz-logo .f-ink { fill: var(--wz-ink) }
.wz-logo .f-grey { fill: var(--wz-grey) }
.wz-logo .s-red { stroke: var(--wz-red) }
.wz-logo .f-red { fill: var(--wz-red) }
.wz-logo .s-green { stroke: var(--wz-green) }
.wz-logo .f-green { fill: var(--wz-green) }
.wz-logo .s-purple { stroke: var(--wz-purple) }
.wz-logo .f-purple { fill: var(--wz-purple) }
/* Hidden until the first frame is drawn, so that the finished logo does not flash. */
@media (scripting: enabled) { .wz-logo:not(.ready) { visibility: hidden; } }
</style>
