/**
 * Blog engine — loads markdown posts from /posts and renders them.
 *
 * To add a new blog post:
 *   1. Create a new .md file in the /posts directory.
 *   2. Add YAML-style front matter at the top:
 *        ---
 *        title: My Project
 *        date: 2025-01-15
 *        tags: [ML, Research]
 *        summary: A short description shown on the blog list.
 *        ---
 *   3. Write your post in Markdown below the front matter.
 *   4. Add the filename to POSTS array below (or use auto-discovery).
 *
 * The post will automatically appear on the blog page.
 */

/** Manually list posts here (filename in /posts without extension). */
const POSTS = [
  "kernels-and-chips",
  "welcome",
];

/**
 * Parse front matter + markdown body from raw text.
 */
function parsePost(raw, slug) {
  // Allow leading blank lines and CRLF (common in checked-in markdown).
  const fmMatch = raw.match(/^\s*---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
  if (!fmMatch) {
    return { slug, title: slug, date: "", tags: [], summary: "", body: raw };
  }
  const frontMatter = fmMatch[1];
  const body = fmMatch[2];

  const meta = {};
  frontMatter.split("\n").forEach((line) => {
    const idx = line.indexOf(":");
    if (idx === -1) return;
    const key = line.slice(0, idx).trim();
    let val = line.slice(idx + 1).trim();
    // Parse arrays like [a, b, c]
    if (val.startsWith("[") && val.endsWith("]")) {
      val = val
        .slice(1, -1)
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    }
    meta[key] = val;
  });

  return {
    slug,
    title: meta.title || slug,
    date: meta.date || "",
    tags: meta.tags || [],
    summary: meta.summary || "",
    image: meta.image || "",
    body,
  };
}

/**
 * Minimal markdown -> HTML converter.
 * Supports: headings, bold, italic, code blocks, inline code,
 * links, images, tables, lists, blockquotes, paragraphs, hr.
 */
function markdownToHtml(md) {
  let html = md;

  // Side-by-side two-column blocks:
  // :::side-by-side
  // ...left markdown...
  // :::right
  // ...right markdown...
  // :::
  const splits = [];
  html = html.replace(
    /^:::side-by-side\r?\n([\s\S]*?)\r?\n:::right\r?\n([\s\S]*?)\r?\n:::$/gm,
    (m, leftMd, rightMd) => {
      splits.push(
        `<div class="article-split"><div class="article-split-col">${markdownToHtml(leftMd.trim())}</div><div class="article-split-col">${markdownToHtml(rightMd.trim())}</div></div>`
      );
      return `\u0000S${splits.length - 1}\u0000`;
    }
  );

  // Interactive HTML embeds:
  // :::embed embeds/latency-hiding.html 575
  html = html.replace(
    /^:::embed[ \t]+(\S+)(?:[ \t]+(\d+))?[ \t]*$/gm,
    (m, src, height) => {
      const h = height || "560";
      splits.push(
        `<iframe class="article-embed" src="${src}" data-embed-src="${src}" style="height:${h}px" loading="lazy" scrolling="no" title="Interactive diagram"></iframe>`
      );
      return `\u0000S${splits.length - 1}\u0000`;
    }
  );

  // Code blocks (```lang\n...```)
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (m, lang, code) => {
    const escaped = code
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    return `<pre><code>${escaped}</code></pre>`;
  });

  // Math ($$display$$ and $inline$): stash before other transforms mangle it.
  // Inline math can't start/end with whitespace or be followed by a digit,
  // so prose like "$5 and $10" is left alone.
  const math = [];
  html = html.replace(
    /(<pre>[\s\S]*?<\/pre>|`[^`]+`)|\$\$([\s\S]+?)\$\$|\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?!\d)/g,
    (m, code, display, inline) => {
      if (code) return code;
      math.push({ tex: display ?? inline, displayMode: display !== undefined });
      return `\u0000M${math.length - 1}\u0000`;
    }
  );

  // Escape remaining HTML
  html = html.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // Headings
  html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");

  // Horizontal rule
  html = html.replace(/^---$/gm, "<hr>");

  // Blockquote
  html = html.replace(/^&gt; (.+)$/gm, "<blockquote>$1</blockquote>");

  // Bold and italic
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");

  // Inline code
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  // Images: ![alt](url)
  html = html.replace(
    /!\[([^\]]*)\]\(([^)]+)\)/g,
    '<img src="$2" alt="$1">'
  );

  // Links: [text](url)
  html = html.replace(
    /\[([^\]]+)\]\(([^)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );

  // Markdown pipe tables
  const parseTableRow = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .replace(/\\\|/g, "\u0000PIPE\u0000")
      .split("|")
      .map((cell) => cell.trim().replace(/\u0000PIPE\u0000/g, "|"));

  html = html.replace(
    /(?:^|\n)((?:\|?.+\|.+\n)\|?[\t ]*:?-{3,}:?[\t ]*(?:\|[\t ]*:?-{3,}:?[\t ]*)+\|?(?:\n\|?.+\|.*)+)(?=\n|$)/g,
    (m, block) => {
      const lines = block.trim().split("\n");
      const sepCells = parseTableRow(lines[1]);
      if (!sepCells.length || !sepCells.every((c) => /^:?-{3,}:?$/.test(c))) {
        return m;
      }
      const aligns = sepCells.map((c) => {
        if (c.startsWith(":") && c.endsWith(":")) return "center";
        if (c.endsWith(":")) return "right";
        if (c.startsWith(":")) return "left";
        return "";
      });
      let headerCells = parseTableRow(lines[0]);
      let bodyLines = lines.slice(2);
      // Handle pasted tables that start with a blank header row above the separator
      if (headerCells.every((c) => c === "") && bodyLines.length > 0) {
        headerCells = parseTableRow(bodyLines.shift());
      }
      const cellAttr = (i) => (aligns[i] ? ` style="text-align:${aligns[i]}"` : "");
      const thead =
        "<thead><tr>" +
        headerCells.map((c, i) => `<th${cellAttr(i)}>${c}</th>`).join("") +
        "</tr></thead>";
      const tbody =
        "<tbody>" +
        bodyLines
          .map((line) => {
            const cells = parseTableRow(line);
            return (
              "<tr>" +
              cells.map((c, i) => `<td${cellAttr(i)}>${c}</td>`).join("") +
              "</tr>"
            );
          })
          .join("") +
        "</tbody>";
      return `\n\n<div class="article-table-wrap"><table>${thead}${tbody}</table></div>\n\n`;
    }
  );

  // Unordered lists (preserve surrounding blank lines so following paragraphs get <p> tags)
  html = html.replace(/(?:^|\n)((?:- .+(?:\n|$))+)/g, (m, block) => {
    const items = block
      .trim()
      .split("\n")
      .map((l) => l.replace(/^- /, "").trim())
      .map((l) => `  <li>${l}</li>`)
      .join("\n");
    return `\n\n<ul>\n${items}\n</ul>\n\n`;
  });

  // Ordered lists
  html = html.replace(/(?:^|\n)((?:\d+\. .+(?:\n|$))+)/g, (m, block) => {
    const items = block
      .trim()
      .split("\n")
      .map((l) => l.replace(/^\d+\. /, "").trim())
      .map((l) => `  <li>${l}</li>`)
      .join("\n");
    return `\n\n<ol>\n${items}\n</ol>\n\n`;
  });

  // Paragraphs (lines not already wrapped in tags)
  html = html
    .split(/\n{2,}/)
    .map((block) => {
      const trimmed = block.trim();
      if (!trimmed) return "";
      if (/^(<(h\d|ul|ol|pre|blockquote|hr|img|div)|\u0000S\d+\u0000$)/.test(trimmed)) return trimmed;
      return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
    })
    .filter(Boolean)
    .join("\n");

  html = html.replace(/\u0000M(\d+)\u0000/g, (m, i) => renderMath(math[i]));
  html = html.replace(/\u0000S(\d+)\u0000/g, (m, i) => splits[i]);

  return html;
}

/** Render a TeX snippet with KaTeX, falling back to the raw source. */
function renderMath({ tex, displayMode }) {
  if (window.katex) {
    return katex.renderToString(tex.trim(), { displayMode, throwOnError: false });
  }
  const escaped = tex.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return displayMode ? `$$${escaped}$$` : `$${escaped}$`;
}

/** Format date string nicely. */
function formatDate(dateStr) {
  if (!dateStr) return "";
  const d = new Date(dateStr);
  if (isNaN(d)) return dateStr;
  return d.toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
}

/** Fetch and parse a single post by slug. */
async function fetchPost(slug) {
  const res = await fetch(`posts/${slug}.md`);
  if (!res.ok) throw new Error(`Post "${slug}" not found`);
  const raw = await res.text();
  return parsePost(raw, slug);
}

/** Render the blog list page. */
async function renderBlogList(container) {
  if (!container) return;
  container.innerHTML = '<div class="loading">Loading posts…</div>';

  const posts = [];
  for (const slug of POSTS) {
    try {
      const post = await fetchPost(slug);
      posts.push(post);
    } catch (e) {
      console.warn(e.message);
    }
  }

  // Sort by date descending
  posts.sort((a, b) => new Date(b.date) - new Date(a.date));

  if (posts.length === 0) {
    container.innerHTML =
      '<div class="loading">No posts yet. Check back soon!</div>';
    return;
  }

  container.innerHTML = posts
    .map(
      (p) => `
      <a class="blog-post-link" href="post.html?slug=${p.slug}">
        <div class="card${p.image ? " card--with-thumb" : ""}">
          ${
            p.image
              ? `<div class="blog-card-thumb"><img src="${p.image}" alt="${p.title}" loading="lazy"></div>`
              : ""
          }
          <div class="blog-card-body">
            <div class="card-header">
              <div>
                <div class="card-title">${p.title}</div>
                <div class="card-subtitle">${p.summary}</div>
              </div>
              <div class="card-date">${formatDate(p.date)}</div>
            </div>
            ${
              p.tags && p.tags.length
                ? `<div>${p.tags
                    .map((t) => `<span class="card-tag">${t}</span>`)
                    .join("")}</div>`
                : ""
            }
          </div>
        </div>
      </a>`
    )
    .join("");
}

/** Render a single post page based on ?slug= query param. */
async function renderPost(container) {
  if (!container) return;
  const params = new URLSearchParams(window.location.search);
  const slug = params.get("slug");

  if (!slug) {
    container.innerHTML =
      '<div class="loading">No post specified. <a href="blog.html">Back to blog</a></div>';
    return;
  }

  container.innerHTML = '<div class="loading">Loading…</div>';

  try {
    const post = await fetchPost(slug);
    document.title = `${post.title} — ${SITE_CONFIG.name}`;

    container.innerHTML = `
      <a class="back-link" href="blog.html">← Back to blog</a>
      <h1>${post.title}</h1>
      <div class="article-meta">${formatDate(post.date)}${
      post.tags && post.tags.length
        ? " · " + post.tags.map((t) => `#${t}`).join(" ")
        : ""
    }</div>
      ${
        post.image
          ? `<div class="article-hero"><img src="${post.image}" alt="${post.title}"></div>`
          : ""
      }
      <div class="article-body">${markdownToHtml(post.body)}</div>`;
  } catch (e) {
    container.innerHTML = `
      <a class="back-link" href="blog.html">← Back to blog</a>
      <div class="loading">Post not found. <a href="blog.html">Return to blog</a></div>`;
  }
}

/**
 * Homepage feed: merge short updates + recent posts, newest first.
 * Updates are status notes (not clickable). Posts link to the blog.
 */
async function renderRecentFeed(container, limit = 5) {
  if (!container) return;

  const updates = (SITE_CONFIG.updates || []).map((u) => ({
    kind: "update",
    date: u.date,
    title: u.title,
    summary: u.text,
  }));

  const posts = [];
  for (const slug of POSTS) {
    try {
      const p = await fetchPost(slug);
      posts.push({
        kind: "post",
        date: p.date,
        title: p.title,
        summary: p.summary,
        slug: p.slug,
      });
    } catch (e) {
      console.warn(e.message);
    }
  }

  const items = [...updates, ...posts]
    .sort((a, b) => new Date(b.date) - new Date(a.date))
    .slice(0, limit);

  if (items.length === 0) {
    container.innerHTML = '<div class="loading">No updates yet.</div>';
    return;
  }

  container.innerHTML = items
    .map((item) => {
      const kindLabel = item.kind === "post" ? "Post" : "Update";
      const body = `
        <div class="feed-item feed-item--${item.kind}">
          <div class="feed-meta">
            <span class="feed-kind">${kindLabel}</span>
            <span class="feed-date">${formatDate(item.date)}</span>
          </div>
          <div class="feed-title">${item.title}</div>
          <div class="feed-summary">${item.summary}</div>
        </div>`;
      if (item.kind === "post") {
        return `<a class="feed-link" href="post.html?slug=${item.slug}">${body}</a>`;
      }
      return body;
    })
    .join("");
}

window.renderBlogList = renderBlogList;
window.renderPost = renderPost;
window.renderRecentFeed = renderRecentFeed;
window.markdownToHtml = markdownToHtml;
window.formatDate = formatDate;

if (typeof window !== "undefined" && window.addEventListener) {
  window.addEventListener("message", (event) => {
    const data = event.data;
    if (!data || data.type !== "embed-height" || typeof data.height !== "number") return;
    document.querySelectorAll("iframe.article-embed").forEach((frame) => {
      if (frame.contentWindow === event.source) {
        frame.style.height = `${Math.ceil(data.height)}px`;
      }
    });
  });
}

