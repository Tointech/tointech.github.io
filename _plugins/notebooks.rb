# frozen_string_literal: true

# Notebooks: Obsidian-style knowledge notes in the `notebooks` collection.
#
# - Folder structure gives the category and subcategory:
#     _notebooks/<category>/<subcategory>/<note>.md   (subcategory optional)
# - [[note-file-name]], [[Note Title]], [[note|shown text]] and [[note#Heading]]
#   become links to that note. Unknown targets render as grey "missing" text.
# - Each note gets `backlinks` (notes that link to it).
# - site.data["notebook_graph"] holds nodes and links for the graph on /notebooks/.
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
      links = []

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
            %(<span class="wikilink-missing" title="No note yet">#{text}</span>)
          end
        end
        targets.uniq.each do |target|
          links << { "source" => doc.url, "target" => target.url }
          backlinks[target] << doc
        end
      end

      degree = Hash.new(0)
      links.each do |l|
        degree[l["source"]] += 1
        degree[l["target"]] += 1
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
        end,
        "links" => links,
      }
    end
  end
end
