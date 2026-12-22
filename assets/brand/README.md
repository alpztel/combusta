# Combusta brand files

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="lockup-on-dark.svg">
  <img src="lockup.svg" alt="Combusta logo: a letter C with one golden part, followed by the name" height="72">
</picture>

## The idea

The mark is the letter C, drawn as a crank circle. Crank angle runs clockwise: top dead centre is on the left, and the opening on the right is the gas exchange, which the analysis leaves out. The inner circle is offset from the outer one, so the letter is thickest where the charge burns. The golden part is the burn. It is a symbol, not a plot; its angles are not measured values.

In the [preview image](../social_preview.png), every ray is one crank angle of a manufactured cycle, and its length grows with the cylinder pressure at that angle. The data are synthetic.

## Files

| File | Use |
| :--- | :--- |
| [`lockup.svg`](lockup.svg), [`lockup-on-dark.svg`](lockup-on-dark.svg) | Mark and name: documents, slides, web pages |
| [`mark.svg`](mark.svg), [`mark-on-dark.svg`](mark-on-dark.svg) | Mark alone, where the name appears nearby |
| [`mark-black.svg`](mark-black.svg), [`mark-white.svg`](mark-white.svg) | Printing in one colour |
| [`../logo.svg`](../logo.svg), [`icon-512.png`](icon-512.png) | Square icon, from 32 pixels |
| [`favicon.svg`](favicon.svg) | Square icon below 32 pixels, with a heavier letter |
| [`../social_preview.png`](../social_preview.png) | Preview of shared links, 1280 × 640 |

## Colours

| Name | Value | Use |
| :--- | :--- | :--- |
| Navy | `#004488` | Letter, icon, page header |
| Gold | `#DDAA33` | The burn; nothing else in the logo |
| Ink | `#00264D` | Name, dark backgrounds |
| White | `#FFFFFF` | Letter and name on dark backgrounds |

Navy and gold are the first two colours of the figures that Combusta draws.

## Rules

- Keep free space around the logo, at least as wide as the golden part.
- Use the mark from 24 pixels and the lockup from 100 pixels in width.
- Do not turn, stretch, or recolour the logo, and do not add shadows or outlines.
- On photographs or coloured backgrounds, use the square icon.

The name is set in Instrument Sans Bold, drawn as outlines. The font is under the SIL Open Font License ([`tools/fonts`](../../tools/fonts/InstrumentSans-OFL.txt)). All files are written by [`tools/make_brand.py`](../../tools/make_brand.py); change the script, not the files.
