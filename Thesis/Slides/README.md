# Slides

Beamer slides (16:9, same as Google Slides).

- `slides.tex` — the shared preamble. It includes the slides in order with `\input`.
- `pages/` — one `.tex` file per slide. Each file holds one `\begin{frame} ... \end{frame}`.

## Generate the slides

Run this from this folder:

```bash
pdflatex slides.tex
```

This writes `slides.pdf`.

To get PNGs you can drop into Google Slides (one per slide, 200 dpi):

```bash
pdftoppm -png -r 200 slides.pdf slide
```

Clean up the build files:

```bash
rm -f slides.{aux,log,nav,out,snm,toc}
```

## Add a slide

1. Create `pages/NN_name.tex` containing a single frame:

   ```latex
   \begin{frame}{Title}
     ...
   \end{frame}
   ```

2. Add `\input{pages/NN_name}` to `slides.tex` where you want the slide to appear.
3. Rebuild with `pdflatex slides.tex`.

If a slide needs a new package or TikZ library, add it to the preamble in `slides.tex`.
