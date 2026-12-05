# Anh-Thu Le — personal website

Built with [al-folio](https://github.com/alshedivat/al-folio) (Jekyll). Deployed by `.github/workflows/deploy.yml` to the `gh-pages` branch.

Where things live:

- `_config.yml`: name, URL/baseurl, site settings
- `_pages/about.md`: home page bio; `_data/cv.yml`: CV page content (education, experience, teaching, service, awards); `_journal/`: journal notes; `_notebooks/<category>/<subcategory>/<note>.md`: knowledge notes with `[[Note Title]]` links, `parents: [Index Note]` to file a note under an index, `order:` for the position in its chapter, and `status: seed` for a planned note not written yet. `/notebooks/` and each `hub: true` note show the notes as a book (parts, numbered chapters, previous/next links; built by `_plugins/notebooks.rb`; part and chapter order in `_data/notebooks.yml`). The notebook uses its own standalone layout (`_layouts/notebook-book.liquid`, no personal navbar) so it can be shared on its own; figures are inline SVG inside each note, and interactive figures are `<div class="nb-widget" data-widget="…">` blocks drawn by `assets/js/notebook-widgets.js` (core + helpers) and `notebook-widgets-{math,ml,dl,systems}.js`; each note also gets a numbered Contents box built from its headings
- `_bibliography/papers.bib`: publications (`selected={true}` shows on the home page)
- `_news/`: news items
- `_data/socials.yml`: email, GitHub, Google Scholar links
- `assets/img/prof_pic.jpg`: profile photo

Local preview: `bundle install && bundle exec jekyll serve`, then open http://localhost:4000/
