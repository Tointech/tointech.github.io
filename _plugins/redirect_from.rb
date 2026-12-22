# Old addresses that still work: a page or collection entry lists them in its front matter,
#   redirect_from: /journal/old-name/          (one address, or a list; folder-style)
# and each one becomes a small page that sends the reader to the entry's current address.
# The redirect pages stay out of the sitemap and ask search engines not to index them.
# Below that, the blog's tag, category and year links get the same treatment (see the end of generate).
require "json"
require "set"

module RedirectFrom
  class RedirectPage < Jekyll::PageWithoutAFile
    def initialize(site, from, to)
      dir = from.delete_prefix("/").delete_suffix("/")
      super(site, site.source, dir, "index.html")
      target = to.include?("://") ? to : site.baseurl.to_s + to
      absolute = to.include?("://") ? to : site.config["url"].to_s + target
      self.data = { "layout" => nil, "sitemap" => false, "redirect_to" => target }
      self.content = <<~HTML
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <title>Moved</title>
        <link rel="canonical" href="#{absolute}">
        <meta name="robots" content="noindex">
        <meta http-equiv="refresh" content="0; url=#{target}">
        <script>location.replace(#{target.to_json} + location.hash);</script>
        </head>
        <body><p>This page has moved to <a href="#{target}">#{absolute}</a>.</p></body>
        </html>
      HTML
    end
  end

  class Generator < Jekyll::Generator
    safe true
    priority :lowest

    def generate(site)
      taken = (site.pages + site.documents).map(&:url).to_set
      (site.pages + site.documents).each do |item|
        Array(item.data["redirect_from"]).each do |from|
          from = from.to_s.strip
          next if from.empty?
          # Folder-style addresses only, like the site's own: /journal/old-name/
          from = "/#{from.delete_prefix("/").delete_suffix("/")}/"
          if taken.include?(from)
            Jekyll.logger.warn "redirect_from:", "#{from} in #{item.relative_path} is already a page; skipped"
            next
          end
          taken << from
          site.pages << RedirectPage.new(site, from, item.url)
        end
      end

      # al-folio's post layout links the year, tags and category of every page under /blog/ to
      # archive pages (/blog/2026/, /blog/tag/x/, /blog/category/x/), which only exist for _posts.
      # Send those links to the matching filter on the blog page instead.
      blog = site.collections["blog"]
      return unless blog
      blog.docs.each do |doc|
        targets = { "/blog/#{doc.date.year}/" => "/blog/" }
        Array(doc.data["tags"]).each { |t| targets["/blog/tag/#{Jekyll::Utils.slugify(t.to_s)}/"] = "/blog/##{Jekyll::Utils.slugify(t.to_s)}" }
        Array(doc.data["categories"]).each { |c| targets["/blog/category/#{Jekyll::Utils.slugify(c.to_s)}/"] = "/blog/##{Jekyll::Utils.slugify(c.to_s)}" }
        targets.each do |from, to|
          next if taken.include?(from)
          taken << from
          site.pages << RedirectPage.new(site, from, to)
        end
      end
    end
  end
end
