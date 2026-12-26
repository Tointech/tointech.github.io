# Anh-Thu Le — personal website

Built with [al-folio](https://github.com/alshedivat/al-folio) (Jekyll). Deployed by `.github/workflows/deploy.yml` to the `gh-pages` branch.

Where things live:

- `_config.yml`: name, URL/baseurl, site settings
- `_pages/about.md`: home page bio; `_data/cv.yml`: CV page content (education, experience, teaching, service, awards); `_blog/`: blog posts, i.e. paper notes, field overviews and how-to guides (each with a `category:` from `_data/blog.yml`); `_journal/`: personal journal entries (`category: life`), with trips in `_journal/travel/` (photos in `assets/img/travel/<trip>/`, see `_journal/travel/sample-trip.md`); both lists are drawn by `_includes/entry-index.liquid`; old addresses stay working through `redirect_from:` in front matter (`_plugins/redirect_from.rb`); `_notebooks/<category>/<subcategory>/<note>.md`: knowledge notes with `[[Note Title]]` links, `parents: [Index Note]` to file a note under an index, `order:` for the position in its chapter, and `status: seed` (draft, not reviewed yet) or `status: leaf` (reviewed). `/notebooks/` and each `hub: true` note show the notes as a book (parts, numbered chapters, previous/next links; built by `_plugins/notebooks.rb`; part and chapter order in `_data/notebooks.yml`). The notebook uses its own standalone layout (`_layouts/notebook-book.liquid`, no personal navbar) so it can be shared on its own; figures are inline SVG inside each note, and interactive figures are `<div class="nb-widget" data-widget="…">` blocks drawn by `assets/js/notebook-widgets.js` (core + helpers) and `notebook-widgets-{math,ml,dl,systems}.js`; each note also gets a numbered Contents box built from its headings
- `_bibliography/papers.bib`: publications (`selected={true}` shows on the home page)
- `_news/`: news items
- `_data/socials.yml`: email, GitHub, Google Scholar links
- `assets/img/prof_pic.jpg`: profile photo

Local preview: `bundle install && bundle exec jekyll serve`, then open http://localhost:4000/

## Editing online

https://tointech.github.io/admin/ is an editor for the blog, the journal and the notebook ([Sveltia CMS](https://sveltiacms.app/), configured in `admin/config.yml`). It works on a phone too. Each save is a commit to `main`, and the site redeploys in a few minutes. After editing online, run `git pull` before working in a local copy.

Sign in with a GitHub token (one-time per browser):

1. GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token.
2. Repository access: only `Tointech/tointech.github.io`. Permissions: **Contents: Read and write** (Metadata: read-only is added automatically). Choose an expiry.
3. Open `/admin/`, choose "Sign in with token" and paste the token. The browser remembers it until you log out.

### Marking notebook notes as reviewed

Notes start as 🌱 seed (not reviewed yet). After signing in at `/admin/`, open any note in the same browser: a **Mark as reviewed** button appears under its title. It sets the note to 🍃 leaf in both languages with one commit; the same button turns it back into a seed. Visitors do not see the button, and GitHub refuses the change without a token that can write to this repository.

### Publishing

Blog posts and notebook notes are hidden until their header says `published: true`; without that line they are not built, listed, searched or linked on the public site (`_config.yml`, `_plugins/publishing.rb`). To read everything, run `bin/preview` and open http://localhost:4000/. Each post and note there has a **Publish** button once you are signed in at `/admin/` in the same browser; a note is published in both languages. Published pages show you **Unpublish** in the same place. Entries with `author: Claude (AI)` were written by AI.

This hides pages from the website only. The repository is public, so the source files can still be read on GitHub.

To add a collection or a field (for example `_news/`), edit `admin/config.yml`.
