# frozen_string_literal: true

require "cgi"
require "fileutils"
require "json"

# Notebooks: Obsidian-style knowledge notes in the `notebooks` collection.
#
# - Folder structure gives the category and subcategory (a "chapter"):
#     _notebooks/<category>/<subcategory>/<note>.md   (subcategory optional)
# - [[note-file-name]], [[Note Title]], [[note|shown text]] and [[note#Heading]]
#   become links to that note. Unknown targets render as grey "missing" text.
# - `parents: [Distance Measures]` puts a note inside one or more index notes. The note shows
#   them as linked index tags (`parent_notes`), and each index note lists its members (`children`).
# - A hub note (`hub: true`) gets `toc_html`: a book-style table of contents of its category,
#   chapters = subfolders (order from `chapters:` in _data/notebooks.yml, else A–Z),
#   sections = notes (order from `order:` in the note, else A–Z), with members nested under an index
#   note of the same chapter.
# - site.data["notebook_book"] is the same structure for every category (a "part", ordered as in
#   _data/notebooks.yml), used for the book-style list on /notebooks/.
# - site.data["notebook_graph"] holds nodes and links for the graph on /notebooks/:
#     kind "link"    a [[link]] or parent relation between two notes (drawn once)
#     kind "hub"     faint line from a note to its category hub, if not linked already
#     kind "missing" a [[link]] to a note that does not exist yet (ghost node)
#
# Languages: the `notebooks` collection is the English book (/notebooks/), `notebooks_vi` the Vietnamese one
# (/vi/notebooks/, same file paths in _notebooks_vi/). Each is built on its own: its own book, graph and links.
# A Vietnamese note keeps English [[link]] targets; they resolve to the Vietnamese note at the same path (by file
# name, or by the English note's title and aliases), and to the English note when there is no translation yet.
# Every note gets `alt_url`, the same page in the other language (or that language's front page), for the
# EN/VI switch. Vietnamese data: site.data["notebook_book_vi"], site.data["notebook_graph_vi"].
module Notebooks
  WIKILINK = /\[\[([^\]|#]+)(#[^\]|]*)?(?:\|([^\]]+))?\]\]/.freeze

  # Path of a note inside its collection folder: "math/calculus/derivatives.md" for both languages.
  def self.rel_path(doc)
    doc.relative_path.sub(%r{\A_notebooks(_vi)?/}, "")
  end

  def self.ui(site, lang, key)
    site.data.dig("notebooks", "ui", lang.to_s, key) || site.data.dig("notebooks", "ui", "en", key) || key
  end

  # Minutes to read a note at about 200 words a minute: prose, code and quiz text count; SVG drawings, HTML tags
  # and the inside of formulas do not (a formula counts as one word).
  def self.read_minutes(markdown)
    text = markdown.to_s.gsub(%r{<svg\b.*?</svg>}m, " ").gsub(/\$\$.*?\$\$/m, " x ").gsub(/<[^>]+>/, " ")
    [(text.scan(/[[:alnum:]][[:alnum:]'’-]*/).size / 200.0).round, 1].max
  end

  def self.lang_of(item)
    item.data["lang"].to_s == "vi" ? "vi" : "en"
  end

  class Generator < Jekyll::Generator
    safe true
    priority :high

    LANGS = { "en" => ["notebooks", "", "/notebooks/"], "vi" => ["notebooks_vi", "_vi", "/vi/notebooks/"] }.freeze

    def generate(site)
      coll = site.collections["notebooks"]
      return unless coll

      # Hidden notes are seeds, published ones are leaves (_plugins/publishing.rb).
      [coll, site.collections["notebooks_vi"]].compact.flat_map(&:docs).each do |d|
        d.data["status"] = d.data["published"] == true ? "leaf" : "seed"
      end

      @site = site
      @base = site.config["baseurl"].to_s
      en_docs = coll.docs
      vi_docs = site.collections["notebooks_vi"]&.docs || []
      en_by_path = en_docs.to_h { |d| [Notebooks.rel_path(d), d] }
      vi_by_path = vi_docs.to_h { |d| [Notebooks.rel_path(d), d] }

      @fallback = nil
      build(en_docs, "en", {})
      en_index = @index
      unless vi_docs.empty?
        @fallback = en_index
        twins = vi_docs.to_h { |d| [d, en_by_path[Notebooks.rel_path(d)]] }
        build(vi_docs, "vi", twins)
      end

      # Reading time from the English text (both languages show the same number).
      en_docs.each { |d| d.data["read_min"] = Notebooks.read_minutes(d.content) unless d.data["hub"] }
      vi_docs.each do |d|
        next if d.data["hub"]

        twin = en_by_path[Notebooks.rel_path(d)]
        d.data["read_min"] = twin ? twin.data["read_min"] : Notebooks.read_minutes(d.content)
      end

      en_docs.each do |d|
        d.data["lang"] ||= "en"
        d.data["alt_url"] = vi_by_path[Notebooks.rel_path(d)]&.url || LANGS["vi"][2]
      end
      vi_docs.each do |d|
        d.data["lang"] = "vi"
        d.data["alt_url"] = en_by_path[Notebooks.rel_path(d)]&.url || LANGS["en"][2]
      end
    end

    private

    # One language's book. `twins` maps a translated note to its English original, whose title and aliases
    # also find the translation (so [[English Title]] links work unchanged in translated text).
    def build(docs, lang, twins)
      @lang = lang
      @front = LANGS[lang][2]
      suffix = LANGS[lang][1]
      @index = {}

      docs.each do |doc|
        parts = Notebooks.rel_path(doc).split("/")
        doc.data["category"] ||= parts.length > 1 ? parts[0] : "misc"
        doc.data["subcategory"] ||= parts[1] if parts.length > 2
        key = File.basename(parts.last, ".*")
        twin = twins[doc]
        names = [key, key.tr("-", " "), doc.data["title"]] + Array(doc.data["aliases"])
        names += [twin.data["title"]] + Array(twin.data["aliases"]) if twin
        names.compact.each do |name|
          @index[name.to_s.strip.downcase] ||= doc
        end
      end

      pairs = {}    # undirected note-to-note links, keyed by sorted pair of urls
      missing = {}  # unresolved names: name => list of source urls
      @children = Hash.new { |h, k| h[k] = [] }
      @parents = {}

      docs.each do |doc|
        targets = []
        doc.content = doc.content.gsub(WIKILINK) do
          name = Regexp.last_match(1).strip
          anchor = Regexp.last_match(2)
          label = Regexp.last_match(3)
          target = lookup(name)
          other = target.nil? && @fallback && (@fallback[name.downcase] || @fallback[name.downcase.tr("-", " ")])
          # Shown text: the label if given; a link through an alias shows the alias as written
          # ([[bf16]] reads "bf16"); a link by title or file name shows the note's title.
          via_alias = target && Array(target.data["aliases"]).any? { |a| a.to_s.strip.casecmp?(name) }
          text = (label || (target && !via_alias ? target.data["title"] : name)).to_s.strip
          if other
            # Not translated yet: link to the note in the other language.
            hash = anchor ? "##{Jekyll::Utils.slugify(anchor[1..].delete("'’"))}" : ""
            %(<a class="wikilink wikilink-other" href="#{@base}#{other.url}#{hash}" hreflang="en">#{(label || other.data["title"]).to_s.strip}</a>)
          elsif target
            targets << target unless target == doc
            hash = anchor ? "##{Jekyll::Utils.slugify(anchor[1..].delete("'’"))}" : ""
            %(<a class="wikilink" href="#{@base}#{target.url}#{hash}">#{text}</a>)
          elsif !@site.unpublished
            text # public site: say nothing of a note that is hidden or not written
          else
            (missing[name] ||= []) << doc.url
            %(<span class="wikilink-missing" title="No note yet">#{text}</span>)
          end
        end

        names = Array(doc.data["parents"]) + Array(doc.data["parent"])
        @parents[doc] = names.map do |name|
          parent = lookup(name.to_s)
          (missing[name.to_s.strip] ||= []) << doc.url if parent.nil? && @site.unpublished
          parent
        end.compact.uniq - [doc]
        @parents[doc].each { |parent| @children[parent] << doc }

        (targets + @parents[doc]).uniq.each do |target|
          key = [doc.url, target.url].sort
          pairs[key] = { "source" => key[0], "target" => key[1], "kind" => "link" }
        end
      end

      degree = Hash.new(0)
      pairs.each_key do |a, b|
        degree[a] += 1
        degree[b] += 1
      end

      # Faint structural link from every note to its category hub, when not already linked.
      hubs = docs.select { |d| d.data["hub"] }.group_by { |d| d.data["category"] }
      structural = []
      docs.each do |doc|
        next if doc.data["hub"]

        Array(hubs[doc.data["category"]]).each do |hub|
          key = [doc.url, hub.url].sort
          next if pairs.key?(key)

          structural << { "source" => doc.url, "target" => hub.url, "kind" => "hub" }
        end
      end

      ghost_nodes = []
      ghost_links = []
      missing.each do |name, sources|
        id = "missing:#{name.downcase}"
        ghost_nodes << { "id" => id, "title" => name, "missing" => true, "degree" => sources.uniq.size }
        sources.uniq.each { |src| ghost_links << { "source" => src, "target" => id, "kind" => "missing" } }
      end

      docs.each do |doc|
        doc.data["parent_notes"] = summaries(@parents[doc])
        doc.data["children"] = summaries(sorted(@children[doc].uniq))
      end

      # The whole notebook read as a book: parts (categories) -> chapters (subfolders) -> numbered notes.
      site = @site
      site.data["notebook_book#{suffix}"] = book(docs)
      # Book number ("II.4.1") and previous / next note in reading order.
      by_url = docs.to_h { |d| [d.url, d] }
      reading = site.data["notebook_book#{suffix}"].flat_map do |part|
        part["chapters"].flat_map { |ch| ch["entries"].map { |e| [part, ch, e] } }
      end
      reading.each_with_index do |(part, ch, e), i|
        doc = by_url[e["url"]]
        doc.data["book_num"] = "#{part['num']}.#{e['num']}"
        doc.data["book_chapter"] = "#{part['num']}.#{ch['num']} #{ch['title']}"
        doc.data["book_chapter_title"] = ch["title"]
        doc.data["prev_note"] = i.positive? ? reading[i - 1][2].slice("title", "url") : nil
        doc.data["next_note"] = reading[i + 1] && reading[i + 1][2].slice("title", "url")
      end
      docs.select { |d| d.data["hub"] }.each do |hub|
        hub.data["toc_html"] = toc_html(@trees[hub.data["category"]] || [])
      end

      site.data["notebook_graph#{suffix}"] = {
        "nodes" => docs.map do |doc|
          {
            "id" => doc.url,
            "title" => doc.data["title"],
            "url" => @base + doc.url,
            "category" => doc.data["category"],
            "subcategory" => doc.data["subcategory"],
            "hub" => doc.data["hub"] ? true : false,
            "status" => doc.data["status"],
            "degree" => degree[doc.url],
          }
        end + ghost_nodes,
        "links" => pairs.values + structural + ghost_links,
      }
    end

    def lookup(name)
      key = name.to_s.strip.downcase
      @index[key] || @index[key.tr("-", " ")]
    end

    def summaries(docs)
      docs.map { |d| { "title" => d.data["title"], "url" => d.url, "status" => d.data["status"] } }
    end

    def sorted(docs)
      docs.sort_by { |d| [d.data["order"] || 999, d.data["title"].to_s.downcase] }
    end

    def humanize(slug)
      s = slug.to_s.tr("-", " ")
      s.empty? ? "General" : s[0].upcase + s[1..]
    end

    ROMAN = %w[I II III IV V VI VII VIII IX X].freeze

    # Parts in the order of _data/notebooks.yml (others A–Z). Each part holds its numbered chapters;
    # each chapter a flat list of entries (depth 1 = section, 2+ = members nested under an index note).
    # Category settings, with this language's labels and chapter titles over the English ones.
    def categories
      base = @site.data.dig("notebooks", "categories") || {}
      over = @lang == "en" ? {} : (@site.data.dig("notebooks", @lang, "categories") || {})
      base.to_h do |key, c|
        o = over[key] || {}
        [key, c.merge(o.reject { |k, _| k == "chapter_titles" }).merge("chapter_titles" => (c["chapter_titles"] || {}).merge(o["chapter_titles"] || {}))]
      end
    end

    def statuses
      base = @site.data.dig("notebooks", "statuses") || {}
      base.merge(@lang == "en" ? {} : (@site.data.dig("notebooks", @lang, "statuses") || {}))
    end

    def book(docs)
      config = categories
      order = config.keys.map(&:to_s)
      @trees = {}
      cats = docs.map { |d| d.data["category"].to_s }.uniq.sort_by { |c| [order.index(c) || 999, c] }
      cats.each_with_index.map do |cat, i|
        notes = docs.select { |d| d.data["category"].to_s == cat }
        hub = notes.find { |d| d.data["hub"] }
        tree = chapter_tree(cat, notes.reject { |d| d.data["hub"] })
        @trees[cat] = tree
        c = config[cat] || {}
        chapters = tree.map do |ch|
          entries = flatten(ch["sections"], 1)
          ch.reject { |k, _| k == "sections" }.merge("entries" => entries, "count" => entries.size)
        end
        {
          "key" => cat, "num" => ROMAN[i] || (i + 1).to_s, "label" => c["label"] || cat,
          "color" => c["color"] || "#888", "color_dark" => c["color_dark"] || c["color"] || "#888",
          "hub" => hub && { "title" => hub.data["title"], "url" => hub.url },
          "count" => chapters.sum { |ch| ch["count"] }, "chapters" => chapters,
        }
      end
    end

    def chapter_tree(category, docs)
      chapter_order = Array(categories.dig(category, "chapters")).map(&:to_s)
      chapters = docs.group_by { |d| d.data["subcategory"].to_s }
      keys = chapters.keys.sort_by { |k| [k.empty? ? 1 : 0, chapter_order.index(k) || 999, k] }
      in_category = docs.to_h { |d| [d, true] }
      seen = {}
      tree = keys.each_with_index.map do |key, i|
        num = (i + 1).to_s
        # A note is listed under its index when that index is in the same chapter; otherwise at chapter level
        # (the index still lists it under "In this index", and the note shows the index tag).
        top = sorted(chapters[key].reject { |d| @parents[d].any? { |p| same_chapter?(p, d, in_category) } })
        {
          "key" => key, "num" => num, "title" => categories.dig(category, "chapter_titles", key) || humanize(key),
          "filter" => key.empty? ? category : "#{category}/#{key}",
          "sections" => section_tree(top, num, in_category, seen),
        }
      end
      # Notes whose indexes only point at each other (a cycle) would be lost: list them at chapter level.
      tree.each do |ch|
        left = sorted(chapters[ch["key"]].reject { |d| seen[d] })
        ch["sections"] += section_tree(left, "#{ch['num']}.x", in_category, seen) unless left.empty?
      end
      tree
    end

    def section_tree(notes, prefix, in_category, seen)
      notes.reject { |d| seen[d] }.each { |d| seen[d] = true }.each_with_index.map do |doc, i|
        num = "#{prefix}.#{i + 1}"
        members = sorted(@children[doc].uniq.select { |c| same_chapter?(doc, c, in_category) && !seen[c] })
        { "doc" => doc, "num" => num, "sections" => section_tree(members, num, in_category, seen) }
      end
    end

    def same_chapter?(a, b, in_category)
      in_category[a] && in_category[b] && a.data["subcategory"].to_s == b.data["subcategory"].to_s
    end

    def flatten(sections, depth)
      sections.flat_map do |s|
        d = s["doc"]
        twin_title = @lang == "en" ? nil : @fallback && (@fallback[File.basename(d.path, ".*").tr("-", " ")]&.data&.fetch("title", nil))
        text = ([d.data["title"], d.data["subtitle"], twin_title] + Array(d.data["aliases"]) + Array(d.data["tags"])).compact.join(" ").downcase
        [{
          "title" => d.data["title"], "subtitle" => d.data["subtitle"], "url" => d.url, "num" => s["num"], "depth" => depth,
          "status" => d.data["status"], "updated" => d.data["updated"], "text" => text,
        }] + flatten(s["sections"], depth + 1)
      end
    end

    # Book-style contents for a hub: numbered chapters (subfolders), sections and nested members.
    def toc_html(tree)
      word = Notebooks.ui(@site, @lang, "contents")
      html = +%(<nav class="nb-toc" aria-label="#{word}"><h2>#{word}</h2><ol class="nb-toc-list">)
      tree.each do |ch|
        html << %(<li class="nb-toc-chapter"><div class="nb-toc-row"><span class="nb-toc-num">#{ch['num']}</span>)
        html << %(<a class="nb-toc-title" href="#{@base}#{@front}##{ch['filter']}">#{CGI.escapeHTML(ch['title'])}</a></div>)
        html << sections_html(ch["sections"])
        html << "</li>"
      end
      html << "</ol></nav>"
    end

    def sections_html(sections)
      return "" if sections.empty?

      html = +"<ol>"
      sections.each do |s|
        doc = s["doc"]
        st = doc.data["status"].to_s
        info = statuses[st] || {}
        review = %( data-review-url="#{doc.url}")
        html << %(<li><div class="nb-toc-row#{st == 'seed' ? ' nb-seed' : ''}"#{review}><span class="nb-toc-num">#{s['num']}</span>)
        html << %(<a href="#{@base}#{doc.url}">#{CGI.escapeHTML(doc.data['title'].to_s)}</a>)
        html << %(<span class="nb-toc-dots"></span><span class="nb-toc-status" title="#{CGI.escapeHTML(info['label'].to_s)}">#{info['icon']}</span></div>)
        html << sections_html(s["sections"])
        html << "</li>"
      end
      html << "</ol>"
    end
  end

  # Book-style contents at the top of every note, built from the note's own h2/h3 headings (kramdown gives
  # them ids) and put where the layout leaves the <!-- nb-page-toc --> marker. Sections are numbered from the
  # note's place in the book (note 9.4 -> sections 9.4.1, 9.4.2; subsections 9.4.1.1), and the same numbers
  # are added to the headings in the text. Blog posts put the same marker in their text and get the same
  # Contents without the numbers: a post is read on its own, not as part of a book.
  module PageToc
    module_function

    MARK = "<!-- nb-page-toc -->"
    # End-matter headings: kept on the page, but unnumbered and left out of the Contents, as in a book.
    UNLISTED = ["learn more", "tìm hiểu thêm"].freeze

    def unlisted?(inner)
      UNLISTED.include?(inner.gsub(/<[^>]+>/, "").strip.downcase)
    end

    def apply(item)
      return unless item.output&.include?(MARK)

      out = item.output
      a = out.index('<article class="post-content">')
      b = a && out.index("</article>", a)
      body = a && b ? out[a...b] : ""
      heads = body.scan(%r{<h([23]) id="([^"]+)"[^>]*>(.*?)</h\1>}m)
      if heads.count { |h| h[0] == "2" && !unlisted?(h[2]) } < 2
        item.output = out.sub(MARK, "")
        return
      end

      base = item.data["book_num"].to_s.split(".", 2)[1]
      prefix = base ? "#{base}." : ""
      plain = item.respond_to?(:collection) && item.collection&.label == "blog"
      n2 = 0
      n3 = 0
      rows = +""
      skip = false
      numbered = body.gsub(%r{<h([23]) id="([^"]+)"([^>]*)>(.*?)</h\1>}m) do
        level, id, attrs, inner = Regexp.last_match.captures
        skip = unlisted?(inner) if level == "2"
        next Regexp.last_match(0) if skip
        if level == "2"
          n2 += 1
          n3 = 0
          num = "#{prefix}#{n2}"
        else
          n3 += 1
          num = "#{prefix}#{[n2, 1].max}.#{n3}"
        end
        label = inner.gsub(/<[^>]+>/, "").strip
        rows << %(<li class="nb-toc-l#{level}"><div class="nb-toc-row">)
        rows << %(<span class="nb-toc-num">#{num}</span>) unless plain
        rows << %(<a href="##{id}">#{label}</a><span class="nb-toc-dots"></span></div></li>)
        next %(<h#{level} id="#{id}"#{attrs}>#{inner}</h#{level}>) if plain

        %(<h#{level} id="#{id}"#{attrs}><span class="nb-sec-num">#{num}</span> #{inner}</h#{level}>)
      end
      lang = Notebooks.lang_of(item)
      toc = %(<nav class="nb-toc nb-page-toc" aria-label="#{Notebooks.ui(item.site, lang, 'contents_note')}"><h2>#{Notebooks.ui(item.site, lang, 'contents')}</h2><ol class="nb-toc-list">#{rows}</ol></nav>)
      item.output = out[0...a] + numbered + out[b..].to_s
      item.output = item.output.sub(MARK, toc)
    end
  end

  # Two repairs to the text of a note, for narrow columns. A table gets a box of its own, so a wide one scrolls sideways
  # inside it and the text stays put. And a formula is kept on one line with the characters that touch it: browsers may
  # break a line on either side of a formula, which leaves a lone full stop at the start of the next line.
  module TextLayout
    module_function

    TAGS_OR_TEXT = %r{(<(script|style|svg|pre|code)\b.*?</\2>|<[^>]*>)|([^<]+)}m
    FORMULA = /([(\["“‘]*)(\\\((?:(?!\\\)).)*\\\))([^\s<>&\\]{0,14})/m

    def apply(doc)
      out = doc.output
      a = out&.index('<article class="post-content">')
      b = a && out.index("</article>", a)
      return unless b && doc.data["layout"] == "notebook"

      body = out[a...b].gsub(TAGS_OR_TEXT) do
        tag, text = Regexp.last_match.values_at(1, 3)
        next tag.sub(/\A<table\b/, '<div class="nb-table"><table').sub(%r{\A</table>}, "</table></div>") if tag

        text.gsub(FORMULA) do
          before, formula, after = Regexp.last_match.captures
          before.empty? && after.empty? ? formula : %(<span class="nb-glue">#{before}#{formula}#{after}</span>)
        end
      end
      doc.output = out[0...a] + body + out[b..]
    end
  end

  # The "Why it matters" quote that opens a note becomes a card with a heading, and moves above the Contents together
  # with the "Builds on / Leads to" line below it. A note that opens in another way is left as it is.
  module WhyCard
    module_function

    OPENING = %r{(<article class="post-content">\s*)<blockquote>\s*<p><strong>([^<]+)</strong>\s*(.*?)</blockquote>\s*(<p class="nb-path">.*?</p>)}m
    TOC = '<nav class="nb-toc nb-page-toc"'

    def apply(doc)
      return unless doc.output && doc.data["layout"] == "notebook"

      out = doc.output
      m = out.match(OPENING)
      return unless m

      card = %(<section class="nb-why"><p class="nb-why-title">#{m[2].strip.chomp('.')}</p>\n<p>#{m[3]}</section>\n#{m[4]}\n)
      toc = m.pre_match.rindex(TOC)
      doc.output = if toc
                     m.pre_match[0...toc] + card + m.pre_match[toc..] + m[1] + m.post_match
                   else
                     m.pre_match + m[1] + card + m.post_match
                   end
    end
  end

  # The notebook is shared on its own: on its pages the browser tab and link previews read
  # "<note> · AI Notebook" instead of "<note> | <site owner>" (a `vi: book_title` in _data/notebooks.yml would rename it there).
  # Each page also gets hreflang links to itself and to the same page in the other language.
  module ShareTitles
    module_function

    FRONT = ["/notebooks/", "/vi/notebooks/"].freeze

    def apply(item)
      return unless item.output && item.data["layout"].to_s.start_with?("notebook") && item.url.start_with?(*FRONT)

      site = item.site
      lang = Notebooks.lang_of(item)
      book = (lang == "en" ? nil : site.data.dig("notebooks", lang, "book_title")) || site.data.dig("notebooks", "book_title") || "AI Notebook"
      title = item.data["title"].to_s
      full = FRONT.include?(item.url) || title.empty? || title.casecmp?("notebooks") ? book : "#{title} · #{book}"
      esc = CGI.escapeHTML(full)
      out = item.output
      out = out.sub(%r{<title>.*?</title>}m, "<title>#{esc}</title>")
      out = out.sub(/(<meta property="og:site_name" content=")[^"]*(")/, "\\1#{CGI.escapeHTML(book)}\\2")
      out = out.sub(/(<meta property="og:title" content=")[^"]*(")/, "\\1#{esc}\\2")
      out = out.sub(/(<meta name="twitter:title" content=")[^"]*(")/, "\\1#{esc}\\2")
      out = out.sub(/(<meta property="og:locale" content=")[^"]*(")/, "\\1#{lang == 'vi' ? 'vi_VN' : 'en_US'}\\2")
      if (alt = item.data["alt_url"])
        root = "#{site.config['url']}#{site.config['baseurl']}"
        other = lang == "vi" ? "en" : "vi"
        links = %(<link rel="alternate" hreflang="#{lang}" href="#{root}#{item.url}">) +
                %(<link rel="alternate" hreflang="#{other}" href="#{root}#{alt}">)
        out = out.sub("</head>", "#{links}</head>")
      end
      item.output = out
    end
  end

  # Full-text search on the front pages: every note's text, split into its sections, written to
  # /notebooks/search.json and /vi/notebooks/search.json after the site is written. assets/js/notebooks.js loads
  # it the first time a reader types in the search box.
  module SearchIndex
    module_function

    FILES = { "en" => "notebooks/search.json", "vi" => "vi/notebooks/search.json" }.freeze

    def reset
      @notes = { "en" => [], "vi" => [] }
    end

    def plain(html)
      text = html.gsub(%r{<(svg|script|style|math)\b.*?</\1>}m, " ")
                 .gsub(%r{<span class="nb-sec-num">.*?</span>}m, " ")
                 .gsub(/\\\(.*?\\\)|\\\[.*?\\\]/m, " ")
                 .gsub(/<[^>]+>/, " ")
      CGI.unescapeHTML(text).gsub(/\s+/, " ").strip
    end

    def add(doc)
      return unless doc.respond_to?(:collection) && doc.collection && %w[notebooks notebooks_vi].include?(doc.collection.label)
      return if doc.data["hub"] || doc.output.nil?

      reset unless @notes
      out = doc.output
      a = out.index('<article class="post-content">')
      b = a && out.index("</article>", a)
      return unless a && b

      body = out[a...b]
      sections = []
      parts = body.split(%r{(<h[23] id="[^"]+"[^>]*>.*?</h[23]>)}m)
      id = ""
      head = ""
      parts.each do |part|
        if (m = part.match(%r{\A<h[23] id="([^"]+)"[^>]*>(.*?)</h[23]>\z}m))
          id = m[1]
          head = plain(m[2])
        else
          text = plain(part)
          sections << [id, head, text] unless text.empty?
        end
      end
      @notes[Notebooks.lang_of(doc)] << { "u" => doc.url, "t" => doc.data["title"].to_s, "s" => sections }
    end

    def write(site)
      return unless @notes

      FILES.each do |lang, rel|
        path = File.join(site.dest, rel)
        FileUtils.mkdir_p(File.dirname(path))
        File.write(path, JSON.generate(@notes[lang].sort_by { |n| n["u"] }))
      end
      reset
    end
  end
end

Jekyll::Hooks.register :site, :pre_render do |_site, _payload|
  Notebooks::SearchIndex.reset
end

Jekyll::Hooks.register :documents, :post_render do |doc|
  Notebooks::PageToc.apply(doc)
  Notebooks::ShareTitles.apply(doc)
  Notebooks::SearchIndex.add(doc)
  Notebooks::TextLayout.apply(doc)
  Notebooks::WhyCard.apply(doc)
end

Jekyll::Hooks.register :site, :post_write do |site|
  Notebooks::SearchIndex.write(site)
end

Jekyll::Hooks.register :pages, :post_render do |page|
  Notebooks::ShareTitles.apply(page)
  Notebooks::TextLayout.apply(page)
end
