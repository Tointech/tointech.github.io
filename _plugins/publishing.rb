# frozen_string_literal: true

require "cgi"

# Publishing: blog posts and notebook notes are hidden until the site owner ticks them as published.
#
# - _config.yml sets `published: false` for both collections, so Jekyll leaves an entry out of the site, its lists,
#   the search, the feed and the sitemap until its own header says `published: true`.
# - `bin/preview` (jekyll serve --unpublished) builds everything, for the owner to read on their own computer.
# - Every entry carries a bar, hidden from visitors, where the signed-in owner switches it (assets/js/publish-admin.js).
#
# This plugin keeps traces of hidden entries out of the public build: links to them become plain text, their pictures
# are not copied, and a section with nothing published leaves the menu.
module Publishing
  COLLECTIONS = %w[blog notebooks notebooks_vi].freeze
  IMAGES = ["/assets/img/blog/", "/assets/img/notebook/"].freeze
  # Notebook pages that are switched like a note.
  PAGES = ["/notebooks/glossary/", "/notebooks/notation/", "/vi/notebooks/glossary/", "/vi/notebooks/notation/"].freeze
  LINK = %r{<a\b[^>]*\bhref="(?:https://tointech\.github\.io)?(/(?:blog|notebooks|vi/notebooks)/[^"#?]*)[^"]*"[^>]*>(.*?)</a>}m

  class Generator < Jekyll::Generator
    safe true
    priority :lowest

    def generate(site)
      site.data["preview"] = site.unpublished ? true : false
      return if site.unpublished

      docs = COLLECTIONS.flat_map { |c| site.collections[c]&.docs || [] }
      { "/blog/" => "blog", "/notebooks/" => "notebooks" }.each do |url, label|
        next unless (site.collections[label]&.docs || []).empty?

        site.pages.select { |p| p.url == url || p.url == "/vi#{url}" }.each do |p|
          p.data["nav"] = false
          p.data["sitemap"] = false
        end
      end

      text = (docs + site.documents + site.pages).uniq.map { |d| "#{d.content} #{d.data.values_at('img', 'image', 'thumbnail', 'og_image').join(' ')}" }.join("\n")
      site.static_files.reject! do |f|
        path = f.relative_path.start_with?("/") ? f.relative_path : "/#{f.relative_path}"
        path.start_with?(*IMAGES) && !text.include?(File.basename(path))
      end
    end
  end

  module_function

  def urls(site)
    @urls = nil unless @site.equal?(site)
    @site = site
    @urls ||= (site.pages + site.documents).to_h { |d| [d.url.chomp("/"), true] }
  end

  def unlink(item)
    return if item.site.unpublished || item.output.nil? || !item.output.include?("<a")

    base = item.site.config["baseurl"].to_s
    item.output = item.output.gsub(LINK) do |all|
      url, inner = Regexp.last_match.captures
      known = urls(item.site).key?(url.delete_prefix(base).chomp("/"))
      known || File.extname(url) != "" ? all : inner
    end
  end

  def bar(item)
    entry = item.respond_to?(:collection) ? COLLECTIONS.include?(item.collection&.label) : PAGES.include?(item.url)
    return unless entry && item.output

    site = item.site
    base = site.config["baseurl"]
    live = item.data["published"] == true
    path = CGI.escapeHTML(item.respond_to?(:collection) ? item.relative_path : item.path)
    html = %(<div class="nb-status-bar nb-publish-bar#{live ? ' nb-is-live' : ''}" id="publish-bar" data-path="#{path}" data-published="#{live}" data-signin="#{base}/admin/"#{site.unpublished ? '' : ' hidden'}>) +
           %(<span class="nb-status-icon" aria-hidden="true">#{live ? '🌐' : '🔒'}</span>) +
           %(<p class="nb-status-text">#{live ? '<strong>Published.</strong> Everyone can read this.' : '<strong>Not published.</strong> It is not on the public site.'}</p></div>) +
           %(<script defer src="#{base}/assets/js/publish-admin.js?v=#{version(site)}"></script>)
    at = item.output.index('<header class="post-header')
    finish = at && item.output.index("</header>", at)
    return unless finish

    item.output = item.output.dup.insert(finish + "</header>".length, "\n#{html}\n")
  end

  def version(site)
    @version ||= File.mtime(File.join(site.source, "assets/js/publish-admin.js")).to_i
  end
end

%i[documents pages].each do |kind|
  Jekyll::Hooks.register kind, :post_render, priority: :low do |item|
    Publishing.unlink(item)
    Publishing.bar(item)
  end
end
