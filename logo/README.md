# Wavezone.jl logo

The mark is a radial Penrose diagram. The left edge is the axis r = 0, the bold upper edge is future null infinity (scri+), and the shaded triangle is the whole spacetime, conformally compactified. Three outgoing waves in the Julia colours (red, green, purple) start from the axis and travel at 45° until they reach scri+. That is what the hyperboloidal layer lets Wavezone do on a finite grid: carry outgoing radiation all the way out to infinity. The mark doesn't depict any particular source, so it fits any problem the code solves.

The palette is ink `#1E2233`, slate `#596075`, and the Julia red `#CB3C33`, green `#389826` and purple `#9558B2`. The wordmark is Inter Bold, with ".jl" in Julia purple. The tagline is Inter Regular. Text is converted to outlines, so the SVGs need no fonts.

`make_logo.py` generates every file here:

```bash
python3 make_logo.py path/to/inter-roman-latin.woff2
```

It needs `fontTools` (with `brotli`), Pillow and `python3-gi` with GdkPixbuf/librsvg. The argument is the Inter font file `inter-roman-latin.woff2`, which ships with VitePress, for example. Edit `TAGLINE` in the script to change the tagline.

## Which file to use where

| Use | File |
|---|---|
| README header (light theme) | `wavezone-lockup-tagline.svg` |
| README header (dark theme) | `wavezone-lockup-tagline-dark.svg`, via `<picture>` / `prefers-color-scheme` (see below) |
| Docs site | in `docs/src/public/`: `wavezone-logo-small.svg` and `-small-dark` as `logo-small.svg` and `logo-small-dark.svg` (top bar); the home page's animated logo is `docs/src/.vitepress/theme/logo_animation.svg`, made from `wavezone-lockup-tagline.svg` |
| Favicon | `favicon.ico` (16, 32 and 48 px), or `png/wavezone-logo-small-32.png` |
| GitHub avatar / app icon | `png/wavezone-icon-1024.png` (light) or `png/wavezone-icon-dark-1024.png` |
| GitHub social preview (Settings → Social preview) | `wavezone-social-light.png` or `wavezone-social-dark.png` (1280 × 640) |
| Slides, posters, papers | `wavezone-lockup-tagline.svg` / `wavezone-lockup-stacked.svg` |
| One-colour print | `wavezone-logo-mono.svg` (black), `wavezone-logo-mono-white.svg` (white on dark) |
| Anything 64 px or smaller | the `-small` files (longer waves and heavier lines, so they stay readable) |

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logo/wavezone-lockup-tagline-dark.svg">
  <img alt="Wavezone.jl" src="logo/wavezone-lockup-tagline.svg" width="650">
</picture>
```

## Files

Top-level SVGs (transparent unless noted):

- `wavezone-logo.svg`, `wavezone-logo-dark.svg`: the primary mark for light and dark backgrounds
- `wavezone-logo-mono.svg`, `wavezone-logo-mono-white.svg`: one colour, black or white
- `wavezone-logo-small.svg`, `-small-dark`, `-small-mono`, `-small-mono-white`: simplified mark for small sizes
- `wavezone-icon.svg`, `wavezone-icon-dark.svg`, `wavezone-icon-small.svg`, `wavezone-icon-dark-small.svg`: rounded app-icon tiles (opaque tile, transparent corners)
- `wavezone-lockup-horizontal.svg` plus `-dark`, `-mono` and `-mono-white`: mark and wordmark side by side
- `wavezone-lockup-tagline.svg`, `wavezone-lockup-tagline-dark.svg`: horizontal lockup with the tagline on two lines
- `wavezone-lockup-stacked.svg`, `wavezone-lockup-stacked-dark.svg`: mark above the wordmark
- `wavezone-social-light.svg/.png`, `wavezone-social-dark.svg/.png`: GitHub social-preview cards, 1280 × 640, opaque
- `favicon.ico`: 16, 32 and 48 px, from the simplified mark

`png/` holds raster exports: icons at 1024, 512 and 256 px, small icons at 128, 64 and 32 px, the mark at 512 px tall, the small mark at 64 and 32 px, the horizontal lockup 1200 px wide and the tagline lockup 1600 px wide, in both light and dark.
