# frozen_string_literal: true

require "json"

# Notebooks: Obsidian-style knowledge notes in the `notebooks` collection.
#
# - Folder structure gives the category and subcategory:
#     _notebooks/<category>/<subcategory>/<note>.md   (subcategory optional)
# - [[note-file-name]], [[Note Title]], [[note|shown text]] and [[note#Heading]]
#   become links to that note. Unknown targets render as grey "missing" text.
# - Each note gets `backlinks` (notes that link to it).
# - site.data["notebook_graph"] holds nodes and links for the graph on /notebooks/:
#     kind "link"    a [[link]] between two notes (either direction, drawn once)
#     kind "hub"     faint line from a note to its category hub (`hub: true`), if not linked already
#     kind "missing" a [[link]] to a note that does not exist yet (ghost node)
#   It is also written to /notebooks/graph.json for the local graph on each note page.
module Notebooks
  WIKILINK = /\[\[([^\]|#]+)(#[^\]|]*)?(?:\|([^\]]+))?\]\]/.freeze

  class Generator < Jekyll::Generator
    safe true
    priority :high

    def generate(site)
      coll = site.collections["notebooks"]
      return unless coll

      docs = coll.docs
      base = site.config["baseurl"].to_s
      index = {}

      docs.each do |doc|
        parts = doc.relative_path.sub(%r{\A_notebooks/}, "").split("/")
        doc.data["category"] ||= parts.length > 1 ? parts[0] : "misc"
        doc.data["subcategory"] ||= parts[1] if parts.length > 2
        key = File.basename(parts.last, ".*")
        ([key, key.tr("-", " "), doc.data["title"]] + Array(doc.data["aliases"])).compact.each do |name|
          index[name.to_s.strip.downcase] ||= doc
        end
      end

      backlinks = Hash.new { |h, k| h[k] = [] }
      pairs = {}    # undirected note-to-note links, keyed by sorted pair of urls
      missing = {}  # unresolved [[targets]]: name => list of source urls

      docs.each do |doc|
        targets = []
        doc.content = doc.content.gsub(WIKILINK) do
          name = Regexp.last_match(1).strip
          anchor = Regexp.last_match(2)
          label = Regexp.last_match(3)
          target = index[name.downcase] || index[name.downcase.tr("-", " ")]
          text = (label || (target ? target.data["title"] : name)).to_s.strip
          if target
            targets << target unless target == doc
            hash = anchor ? "##{Jekyll::Utils.slugify(anchor[1..])}" : ""
            %(<a class="wikilink" href="#{base}#{target.url}#{hash}">#{text}</a>)
          else
            (missing[name] ||= []) << doc.url
            %(<span class="wikilink-missing" title="No note yet">#{text}</span>)
          end
        end
        targets.uniq.each do |target|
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
        doc.data["backlinks"] = backlinks[doc].uniq.sort_by { |d| d.data["title"].to_s.downcase }
                                              .map { |d| { "title" => d.data["title"], "url" => d.url } }
      end

      site.data["notebook_graph"] = {
        "nodes" => docs.map do |doc|
          {
            "id" => doc.url,
            "title" => doc.data["title"],
            "url" => base + doc.url,
            "category" => doc.data["category"],
            "subcategory" => doc.data["subcategory"],
            "hub" => doc.data["hub"] ? true : false,
            "degree" => degree[doc.url],
          }
        end + ghost_nodes,
        "links" => pairs.values + structural + ghost_links,
      }

      # The same graph as a file, loaded by the local graph on each note page.
      json = Jekyll::PageWithoutAFile.new(site, site.source, "notebooks", "graph.json")
      json.content = JSON.generate(site.data["notebook_graph"])
      json.data["layout"] = nil
      json.data["sitemap"] = false
      json.data["render_with_liquid"] = false
      site.pages << json
    end
  end
end
