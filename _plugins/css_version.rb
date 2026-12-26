# frozen_string_literal: true

require "digest/md5"

# The theme versions main.css (main.css?v=…) by its own Sass only, so an edit to this site's assets/css/main.scss kept
# the old address and browsers went on showing the cached old styles. This adds main.scss to the version.
module SiteCssVersion
  def bust_css_cache(file_name)
    "#{super}-#{Digest::MD5.file(File.join(@context.registers[:site].source, 'assets/css/main.scss')).hexdigest[0, 8]}"
  end
end

# Registered once the gems are loaded, so that it wraps their filter of the same name.
Jekyll::Hooks.register :site, :after_init do |_site|
  Liquid::Template.register_filter(SiteCssVersion)
end
