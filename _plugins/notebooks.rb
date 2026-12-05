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
#   sections = notes (order from `order:` in the note, else A–Z), with members nested under their index.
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
          text = (label || (target ? target.data["title"] : name)).to_s.strip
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

      docs.select { |d| d.data["hub"] }.each do |hub|
        hub.data["toc_html"] = toc_html(hub, docs.select { |d| d.data["category"] == hub.data["category"] && !d.data["hub"] })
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

    # Book-style contents for a hub: numbered chapters (subfolders), sections and nested members.
    def toc_html(hub, docs)
      category = hub.data["category"]
      chapter_order = Array(@site.data.dig("notebooks", "categories", category, "chapters")).map(&:to_s)
      chapters = docs.group_by { |d| d.data["subcategory"].to_s }
      keys = chapters.keys.sort_by { |k| [k.empty? ? 1 : 0, chapter_order.index(k) || 999, k] }
      in_category = docs.to_h { |d| [d, true] }

      html = +%(<nav class="nb-toc" aria-label="Contents"><h2>Contents</h2><ol class="nb-toc-list">)
      keys.each_with_index do |key, i|
        num = (i + 1).to_s
        # A note is listed under its index when that index is in this category; otherwise at chapter level.
        top = sorted(chapters[key].reject { |d| @parents[d].any? { |p| in_category[p] } })
        href = "#{@base}/notebooks/##{category}#{key.empty? ? '' : "/#{key}"}"
        html << %(<li class="nb-toc-chapter"><div class="nb-toc-row"><span class="nb-toc-num">#{num}</span>)
        html << %(<a class="nb-toc-title" href="#{href}">#{CGI.escapeHTML(humanize(key))}</a></div>)
        html << sections(top, num, in_category, {})
        html << "</li>"
      end
      html << "</ol></nav>"
    end

    def sections(notes, prefix, in_category, seen)
      return "" if notes.empty?

      html = +"<ol>"
      notes.each_with_index do |doc, i|
        next if seen[doc]

        seen[doc] = true
        num = "#{prefix}.#{i + 1}"
        status = @site.data.dig("notebooks", "statuses", doc.data["status"].to_s, "icon")
        html << %(<li><div class="nb-toc-row"><span class="nb-toc-num">#{num}</span>)
        html << %(<a href="#{@base}#{doc.url}">#{CGI.escapeHTML(doc.data['title'].to_s)}</a>)
        html << %(<span class="nb-toc-dots"></span><span class="nb-toc-status">#{status}</span></div>)
        members = sorted(@children[doc].uniq.select { |c| in_category[c] })
        html << sections(members, num, in_category, seen)
        html << "</li>"
      end
      html << "</ol>"
    end
  end
end
