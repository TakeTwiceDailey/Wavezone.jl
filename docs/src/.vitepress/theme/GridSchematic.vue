<!-- The blocks of the grid, for docs/src/methods/grid.md: a slice through the cube and the patches. The
     lines follow the solver's map from the cube to the sphere (cube_to_sphere_face_point in
     src/domain/cubed_sphere.jl), with even radial spacing. Colours follow the light and dark themes. -->
<script setup lang="ts">
const H = 116, ROUT = 262, REXC = 46   // half the cube's side, the outer radius, the excised radius
const N = 13, NR = 10                  // points along the cube and along a patch's radius

const xy = ([x, y]) => x.toFixed(1) + ' ' + y.toFixed(1)
const path = pts => 'M' + pts.map(xy).join('L')
const steps = (n, f) => Array.from({ length: n + 1 }, (_, i) => f(i/n))

// The point of a patch at u along the cube's face (-1 to 1) and w outwards (0 to 1).
function patch(side, u, w) {
  const r = H + w*(ROUT - H), F = Math.sqrt(((ROUT - r) + (r - H)*(1 + u*u))/(ROUT - H))
  let p = [r/F, u*r/F]
  for (let k = 0; k < side; k++) p = [-p[1], p[0]]
  return p
}

const face = steps(N - 1, x => 2*x - 1)
// Lines of the cube stop at the excised circle.
const cube = face.slice(1, -1).flatMap(v => {
  const c = v*H, cut = Math.abs(c) < REXC ? Math.sqrt(REXC*REXC - c*c) : 0
  const runs = cut ? [[-H, -cut], [cut, H]] : [[-H, H]]
  return runs.flatMap(([a, b]) => [path([[c, a], [c, b]]), path([[a, c], [b, c]])])
}).join('')
const sides = [0, 1, 2, 3].map(side => ({
  fill: path([...steps(1, x => patch(side, 2*x - 1, 0)), ...steps(24, x => patch(side, 1 - 2*x, 1))]) + 'Z',
  grid: face.slice(1, -1).map(u => path(steps(12, w => patch(side, u, w)))).join('') +
        steps(NR - 1, w => w).slice(1, -1).map(w => path(steps(24, x => patch(side, 2*x - 1, w)))).join(''),
  seam: path(steps(12, w => patch(side, 1, w))),
}))
const shared = [0, 1, 2, 3].flatMap(side => face.slice(0, -1).map(u => patch(side, u, 0)))
const tip = (a => [ROUT*Math.cos(a), -ROUT*Math.sin(a)])(Math.PI/9)
</script>

<template>
  <svg class="wz-grid-schematic" viewBox="-272 -272 544 544" role="img"
       aria-label="A slice through the grid: a square Cartesian block with a circular hole in the middle, surrounded by four curved patches that end on a circle.">
    <defs>
      <marker id="wz-gs-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0 1L9 5L0 9Z" />
      </marker>
    </defs>
    <path :d="`M${-H} ${-H}H${H}V${H}H${-H}ZM${REXC} 0A${REXC} ${REXC} 0 1 0 ${-REXC} 0A${REXC} ${REXC} 0 1 0 ${REXC} 0Z`" class="cube" />
    <path v-for="(s, i) in sides" :key="'f' + i" :d="s.fill" :class="i % 2 ? 'patch-b' : 'patch-a'" />
    <path :d="cube" class="line on-cube" />
    <path v-for="(s, i) in sides" :key="'g' + i" :d="s.grid" class="line" :class="i % 2 ? 'on-b' : 'on-a'" />
    <path v-for="(s, i) in sides" :key="'s' + i" :d="s.seam" class="edge" />
    <rect :x="-H" :y="-H" :width="2*H" :height="2*H" class="edge" />
    <circle :r="ROUT" class="edge" />
    <circle v-for="(p, i) in shared" :key="'p' + i" :cx="p[0]" :cy="p[1]" r="2.8" class="point" />
    <circle :r="REXC" class="hole" />

    <g class="arrows">
      <path :d="`M${-H + 3} ${H - 19}H${H - 3}`" class="both" />
      <path :d="`M${-ROUT + 3} 0H${-H - 4}`" class="both" />
      <path :d="`M0 0L${xy(tip)}`" class="out" />
    </g>
    <circle r="3" class="point" />
    <g class="names">
      <text y="-86">Cartesian cube</text>
      <text y="-180">patch</text>
      <text y="190">patch</text>
      <text y="26">excised</text>
    </g>
    <g class="keys">
      <text :y="H - 28">l</text>
      <text :x="-(H + ROUT)/2" y="-10">nr points</text>
      <text x="184" y="-52">Rout</text>
    </g>
  </svg>
</template>

<style>
.wz-grid-schematic { --gs-cube:#4063d8; --gs-a:#389826; --gs-b:#9558b2; --gs-hole:#cb3c33; display:block; width:100%; max-width:520px; margin:24px auto }
:root.dark .wz-grid-schematic { --gs-cube:#8aa2f2; --gs-a:#62bd50; --gs-b:#c08adb; --gs-hole:#e8726a }
.wz-grid-schematic path, .wz-grid-schematic rect, .wz-grid-schematic circle { fill:none; stroke-linejoin:round; stroke-linecap:round }
.wz-grid-schematic .cube { fill:var(--gs-cube); fill-opacity:.13; fill-rule:evenodd }
.wz-grid-schematic .patch-a { fill:var(--gs-a); fill-opacity:.12 }
.wz-grid-schematic .patch-b { fill:var(--gs-b); fill-opacity:.12 }
.wz-grid-schematic .line { stroke-width:1; stroke-opacity:.55 }
.wz-grid-schematic .on-cube { stroke:var(--gs-cube) }
.wz-grid-schematic .on-a { stroke:var(--gs-a) }
.wz-grid-schematic .on-b { stroke:var(--gs-b) }
.wz-grid-schematic .edge { stroke:var(--vp-c-text-1); stroke-width:2 }
.wz-grid-schematic .hole { fill:var(--vp-c-bg); stroke:var(--gs-hole); stroke-width:3 }
.wz-grid-schematic .point, .wz-grid-schematic marker path { fill:var(--vp-c-text-1) }
.wz-grid-schematic .arrows path { stroke:var(--vp-c-text-1); stroke-width:1.8 }
.wz-grid-schematic .both { marker-start:url(#wz-gs-arrow); marker-end:url(#wz-gs-arrow) }
.wz-grid-schematic .out { marker-end:url(#wz-gs-arrow) }
.wz-grid-schematic text { fill:var(--vp-c-text-1); stroke:var(--vp-c-bg); stroke-width:6; stroke-linejoin:round; paint-order:stroke; text-anchor:middle; font-size:18px; font-weight:500 }
.wz-grid-schematic .keys text { font-family:var(--vp-font-family-mono); font-size:16px }
</style>
