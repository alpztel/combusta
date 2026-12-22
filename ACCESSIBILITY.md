# Accessibility

Combusta is a Python library with a command-line interface. It has no graphical user interface; its outputs are text, Markdown reports, CSV and LaTeX tables, and PNG, PDF, or SVG figures.

## What is supported

- **Text first.** All scalar results are available as text: the command line prints the result tables, and each report is accompanied by a CSV file with the values in SI and display units. The crank-angle curves shown in the figures come from the input traces (CSV files) and are available as arrays from the Python API (for example `CycleMetrics.heat_release` and `PreChamberResult`).
- **Plain formats.** Reports are Markdown with standard headings and tables; figures are embedded with a short descriptive alternative text.
- **Colour.** Figures use the colours #004488, #DDAA33, and #BB5566 for the first three series, which form Paul Tol's high-contrast scheme designed to remain distinguishable for readers with colour-vision deficiencies. Every figure has a legend, and markers (circles in sweep plots) or line styles (dotted CA50 and MBT markers, dashed fits) carry additional meaning.
- **Documentation.** The README and the files in `docs/` are plain Markdown, and the [documentation site](https://alpztel.github.io/combusta/) is built from them; equations are written in LaTeX source, which remains readable as text where it is not rendered.
- **Documentation site.** It has a light and a dark colour scheme and follows the setting of the system. Body text, links, and code have a contrast of at least 4.5:1 in both, the level for normal text in WCAG 2 (AA). Links in running text are underlined, every figure has an alternative text, and headings follow their order without gaps. The pages reflow on small screens; wide tables and equations scroll on their own.

## Known limitations

- Figures with more than three series rely on colour and legend order to distinguish the fourth and later series.
- Alternative texts of figures in reports are short labels, not descriptions of the curves.
- Equations on the documentation site are drawn by MathJax, which needs JavaScript; without it the LaTeX source is shown.
- The documentation site was checked with own measurements of contrast, alternative texts, and heading order in December 2026, not with a screen reader and not in a formal WCAG audit.
- The figure style (font sizes, line widths) is fixed for printed publications and is not configurable yet.

## Reporting a barrier

If something in Combusta's output or documentation is hard or impossible for you to use, please open an [issue](https://github.com/alpztel/combusta/issues/new/choose) describing the output, what you tried, and the assistive technology you use. Accessibility problems are treated as bugs.
