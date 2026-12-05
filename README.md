# Anh-Thu Le — personal website

Built with [al-folio](https://github.com/alshedivat/al-folio) (Jekyll). Deployed by `.github/workflows/deploy.yml` to the `gh-pages` branch.

Where things live:

- `_config.yml`: name, URL/baseurl, site settings
- `_pages/about.md`: home page bio; `_data/cv.yml`: CV page content (education, experience, teaching, service, awards); `_journal/`: journal notes
- `_bibliography/papers.bib`: publications (`selected={true}` shows on the home page)
- `_news/`: news items
- `_data/socials.yml`: email, GitHub, Google Scholar links
- `assets/img/prof_pic.jpg`: profile photo

Local preview: `bundle install && bundle exec jekyll serve`, then open http://localhost:4000/
