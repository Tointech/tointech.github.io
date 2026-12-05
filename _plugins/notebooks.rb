# frozen_string_literal: true

require "cgi"

# Notebooks: Obsidian-style knowledge notes in the `notebooks` collection.
#
# - Folder structure gives the category and subcategory (a "chapter"):
#     _notebooks/<category>/<subcategory>/<note>.md   (subcategory optional)
# - [[note-file-name]], [[Note Title]], [[note|shown text]] and [[note#Heading]]
#   become links to that note. Unknown targets render as grey "missing" text.
# - `parents: [Distance Measures]` puts a note inside one or more index notes. The note shows
#   them as linked index tags (`parent_notes`), and each index note lists its members (`children`).
# - Each note gets `backlinks` (notes that link to it).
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
module Notebooks
  WIKILINK = /\[\[([^\]|#]+)(#[^\]|]*)?(?:\|([^\]]+))?\]\]/.freeze

  class Generator < Jekyll::Generator
    safe true
    priority :high

    def generate(site)
      coll = site.collections["notebooks"]
      return unless coll

      @site = site
      @base = site.config["baseurl"].to_s
      docs = coll.docs
      @index = {}

      docs.each do |doc|
        parts = doc.relative_path.sub(%r{\A_notebooks/}, "").split("/")
        doc.data["category"] ||= parts.length > 1 ? parts[0] : "misc"
        doc.data["subcategory"] ||= parts[1] if parts.length > 2
        key = File.basename(parts.last, ".*")
        ([key, key.tr("-", " "), doc.data["title"]] + Array(doc.data["aliases"])).compact.each do |name|
          @index[name.to_s.strip.downcase] ||= doc
        end
      end

      backlinks = Hash.new { |h, k| h[k] = [] }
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
          # Shown text: the label if given; a link through an alias shows the alias as written
          # ([[bf16]] reads "bf16"); a link by title or file name shows the note's title.
          via_alias = target && Array(target.data["aliases"]).any? { |a| a.to_s.strip.casecmp?(name) }
          text = (label || (target && !via_alias ? target.data["title"] : name)).to_s.strip
          if target
            targets << target unless target == doc
            hash = anchor ? "##{Jekyll::Utils.slugify(anchor[1..])}" : ""
            %(<a class="wikilink" href="#{@base}#{target.url}#{hash}">#{text}</a>)
          else
            (missing[name] ||= []) << doc.url
            %(<span class="wikilink-missing" title="No note yet">#{text}</span>)
          end
        end

        names = Array(doc.data["parents"]) + Array(doc.data["parent"])
        @parents[doc] = names.map do |name|
          parent = lookup(name.to_s)
          (missing[name.to_s.strip] ||= []) << doc.url unless parent
          parent
        end.compact.uniq - [doc]
        @parents[doc].each { |parent| @children[parent] << doc }

        (targets + @parents[doc]).uniq.each do |target|
          backlinks[target] << doc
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
        doc.data["backlinks"] = summaries(backlinks[doc].uniq.sort_by { |d| d.data["title"].to_s.downcase })
        doc.data["parent_notes"] = summaries(@parents[doc])
        doc.data["children"] = summaries(sorted(@children[doc].uniq))
      end

      # The whole notebook read as a book: parts (categories) -> chapters (subfolders) -> numbered notes.
      site.data["notebook_book"] = book(docs)
      # Book number ("II.4.1") and previous / next note in reading order.
      by_url = docs.to_h { |d| [d.url, d] }
      reading = site.data["notebook_book"].flat_map do |part|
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

      site.data["notebook_graph"] = {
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

    private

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
    def book(docs)
      config = @site.data.dig("notebooks", "categories") || {}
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
      chapter_order = Array(@site.data.dig("notebooks", "categories", category, "chapters")).map(&:to_s)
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
          "key" => key, "num" => num, "title" => @site.data.dig("notebooks", "categories", category, "chapter_titles", key) || humanize(key),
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
        text = ([d.data["title"]] + Array(d.data["aliases"]) + Array(d.data["tags"])).join(" ").downcase
        [{
          "title" => d.data["title"], "url" => d.url, "num" => s["num"], "depth" => depth,
          "status" => d.data["status"], "updated" => d.data["updated"], "text" => text,
        }] + flatten(s["sections"], depth + 1)
      end
    end

    # Book-style contents for a hub: numbered chapters (subfolders), sections and nested members.
    def toc_html(tree)
      html = +%(<nav class="nb-toc" aria-label="Contents"><h2>Contents</h2><ol class="nb-toc-list">)
      tree.each do |ch|
        html << %(<li class="nb-toc-chapter"><div class="nb-toc-row"><span class="nb-toc-num">#{ch['num']}</span>)
        html << %(<a class="nb-toc-title" href="#{@base}/notebooks/##{ch['filter']}">#{CGI.escapeHTML(ch['title'])}</a></div>)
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
        info = @site.data.dig("notebooks", "statuses", st) || {}
        review = st == "seed" ? "" : %( data-review-url="#{doc.url}")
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
  # are added to the headings in the text.
  module PageToc
    module_function

    MARK = "<!-- nb-page-toc -->"
    # End-matter headings: kept on the page, but unnumbered and left out of the Contents, as in a book.
    UNLISTED = ["learn more"].freeze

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
        rows << %(<li class="nb-toc-l#{level}"><div class="nb-toc-row"><span class="nb-toc-num">#{num}</span>)
        rows << %(<a href="##{id}">#{label}</a><span class="nb-toc-dots"></span></div></li>)
        %(<h#{level} id="#{id}"#{attrs}><span class="nb-sec-num">#{num}</span> #{inner}</h#{level}>)
      end
      toc = %(<nav class="nb-toc nb-page-toc" aria-label="Contents of this note"><h2>Contents</h2><ol class="nb-toc-list">#{rows}</ol></nav>)
      item.output = out[0...a] + numbered + out[b..].to_s
      item.output = item.output.sub(MARK, toc)
    end
  end

  # The notebook is shared on its own: on its pages the browser tab and link previews read
  # "<note> · AI Notebook" instead of "<note> | <site owner>".
  module ShareTitles
    module_function

    def apply(item)
      return unless item.output && item.data["layout"].to_s.start_with?("notebook") && item.url.start_with?("/notebooks/")

      book = item.site.data.dig("notebooks", "book_title") || "AI Notebook"
      title = item.data["title"].to_s
      full = item.url == "/notebooks/" || title.empty? || title.casecmp?("notebooks") ? book : "#{title} · #{book}"
      esc = CGI.escapeHTML(full)
      out = item.output
      out = out.sub(%r{<title>.*?</title>}m, "<title>#{esc}</title>")
      out = out.sub(/(<meta property="og:site_name" content=")[^"]*(")/, "\\1#{CGI.escapeHTML(book)}\\2")
      out = out.sub(/(<meta property="og:title" content=")[^"]*(")/, "\\1#{esc}\\2")
      out = out.sub(/(<meta name="twitter:title" content=")[^"]*(")/, "\\1#{esc}\\2")
      item.output = out
    end
  end
end

Jekyll::Hooks.register :documents, :post_render do |doc|
  Notebooks::PageToc.apply(doc)
  Notebooks::ShareTitles.apply(doc)
end

Jekyll::Hooks.register :pages, :post_render do |page|
  Notebooks::ShareTitles.apply(page)
end
