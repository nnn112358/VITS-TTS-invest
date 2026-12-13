/* VITS 系譜 論文日本語訳 — 共通リーダー機能（ナビ・目次・表ラップ・図の拡大・進捗バー） */
(() => {
  const PAPERS = [
    { id: "fish_speech", name: "Fish-Speech", venue: "arXiv 2024", role: "後継（Bert-VITS2 推奨移行先）", model: "bert", arxiv: "https://arxiv.org/abs/2411.01156", dir: "fish_speech_2411.01156", lic: "CC BY 4.0", licUrl: "https://creativecommons.org/licenses/by/4.0/" },
    { id: "openvoice", name: "OpenVoice", venue: "arXiv 2023", role: "同じ作者の論文（声の複製）", model: "melo", arxiv: "https://arxiv.org/abs/2312.01479", dir: "openvoice_2312.01479", lic: "CC BY-NC-SA 4.0", licUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/" },
    { id: "limmits24", name: "LIMMITS'24 VITS2", venue: "arXiv 2024", role: "応用（VITS2 + BERT）", model: "vits2", arxiv: "https://arxiv.org/abs/2406.17801", dir: "limmits2024_vits2_2406.17801", lic: "CC BY 4.0", licUrl: "https://creativecommons.org/licenses/by/4.0/" },
    { id: "jchar_tts", name: "VITS vs Style-Bert-VITS2", venue: "IEEE UEMCON 2025", role: "比較（日本語のキャラクター音声）", model: "sbv2", arxiv: "https://arxiv.org/abs/2505.17320", dir: "JCharTTS_2505.17320", lic: "CC BY-NC-SA 4.0", licUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/" },
    { id: "melo_clone", name: "翻訳と声の複製システム", venue: "Forum Acusticum 2025", role: "応用（30 分の音声で追加学習）", model: "melo", arxiv: "https://arxiv.org/abs/2507.02530", dir: "melo_clone_2507.02530", lic: "CC BY-NC-SA 4.0", licUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/" },
    { id: "deepfake26", name: "合成音声の検出", venue: "arXiv 2026", role: "応用（検出対象として使用）", model: "melo", arxiv: "https://arxiv.org/abs/2601.20510", dir: "tts_deepfake_2601.20510", lic: "CC BY 4.0", licUrl: "https://creativecommons.org/licenses/by/4.0/" },
    { id: "sanotts", name: "sanoTTS", venue: "arXiv 2026", role: "派生（マイコン向け超軽量蒸留）", model: "sanotts", arxiv: "https://arxiv.org/abs/2608.21378", dir: "sanotts_2608.21378", lic: "CC BY 4.0", licUrl: "https://creativecommons.org/licenses/by/4.0/" },
  ];

  const curId = document.body.dataset.paper;
  const cur = PAPERS.find(p => p.id === curId);
  const article = document.querySelector(".paper-article");
  if (!article) return;

  // 1. 読書進捗バー
  const bar = document.createElement("div");
  bar.className = "read-progress";
  document.body.prepend(bar);

  // 2. 上部ナビゲーションバー
  const topbar = document.createElement("nav");
  topbar.className = "topbar";
  topbar.setAttribute("aria-label", "論文ナビゲーション");
  const backHash = cur ? `#${cur.model}` : "";
  const navLinks = PAPERS.map(p => {
    const href = `../${p.dir}/${p.dir}.ja.html`;
    return `<a href="${href}" class="${p.id === curId ? "active" : ""}">${p.name}</a>`;
  }).join("");
  const extLinks = cur
    ? `<a href="${cur.arxiv}" target="_blank" rel="noopener">arXiv</a>`
    : "";
  const fontCtl = `<span class="font-ctl" aria-label="文字サイズ調整"><button type="button" id="fs-dec" title="文字を小さく">A-</button><button type="button" id="fs-inc" title="文字を大きく">A+</button></span>`;
  topbar.innerHTML = `<a class="topbar-back" href="../../index.html${backHash}">← 系譜図</a><a class="topbar-back" style="background:var(--accent-soft);color:var(--accent-ink);border:1px solid color-mix(in srgb,var(--accent-ink) 35%,transparent)" href="../../papers.html">論文リスト</a><div class="paper-nav">${navLinks}</div>${fontCtl}<div class="topbar-ext">${extLinks}</div>`;
  document.body.insertBefore(topbar, bar.nextSibling);
  const nav = topbar.querySelector(".paper-nav"), on = nav.querySelector(".active");
  if (on) nav.scrollLeft = on.offsetLeft - nav.offsetLeft - (nav.clientWidth - on.offsetWidth) / 2;  // 今の論文が見える位置へ

  // 文字サイズ調整（localStorage に保存）
  let fontSize = Math.min(20, Math.max(13, parseFloat(localStorage.getItem("paper_fs") || "15.5") || 15.5));
  const applyFs = () => { document.documentElement.style.setProperty("--body-size", `${fontSize}px`); try { localStorage.setItem("paper_fs", String(fontSize)); } catch {} };
  applyFs();
  topbar.querySelector("#fs-dec")?.addEventListener("click", () => { fontSize = Math.max(13, +(fontSize - 1).toFixed(1)); applyFs(); });
  topbar.querySelector("#fs-inc")?.addEventListener("click", () => { fontSize = Math.min(20, +(fontSize + 1).toFixed(1)); applyFs(); });

  // 3. ヘッダにメタ情報バッジ・読了目安を差し込む
  const hdr = article.querySelector(".paper-header");
  if (hdr && cur && !hdr.querySelector(".paper-meta")) {
    const bodyChars = [...article.querySelectorAll("p, li")].filter(el => !el.closest(".paper-header, .ref-list, .references")).reduce((n, el) => n + el.textContent.trim().length, 0);
    const mins = Math.max(1, Math.round(bodyChars / 550));
    const meta = document.createElement("div");
    meta.className = "paper-meta";
    meta.innerHTML = `<span class="paper-pill">${cur.name} · ${cur.venue}</span><span class="paper-role">${cur.role}</span><a class="paper-role" href="${cur.licUrl}" target="_blank" rel="noopener" style="text-decoration:none">日本語訳 (${cur.lic})</a><span class="read-time">読了目安 約${mins}分（${bodyChars.toLocaleString()}字）</span>`;
    hdr.prepend(meta);
    const licNote = document.createElement("p");
    licNote.style.cssText = "margin:10px 0 0;padding:8px 12px;font-size:12px;line-height:1.6;color:var(--muted);background:var(--op);border-radius:8px;border:1px solid var(--line)";
    licNote.innerHTML = `本ページは <a href="${cur.arxiv}" target="_blank" rel="noopener">arXiv 原論文</a>（ライセンス: <a href="${cur.licUrl}" target="_blank" rel="noopener">${cur.lic}</a>）の日本語訳（改変）です。原著の著作権は著者に帰属します。`;
    hdr.append(licNote);
  }

  // 4. テーブルを横スクロールラッパーで包む
  article.querySelectorAll("table").forEach(tbl => {
    if (tbl.parentElement?.classList.contains("table-wrap")) return;
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.appendChild(tbl);
  });

  // 5. 目次（TOC）の自動生成
  const headings = [...article.querySelectorAll("h2, h3")].filter(h => !h.closest(".paper-header"));
  const usedIds = new Set();
  const tocItems = headings.map((h, i) => {
    let id = h.id || `sec-${i + 1}`;
    while (usedIds.has(id)) id += "-";
    usedIds.add(id);
    h.id = id;
    return { id, level: h.tagName === "H3" ? 3 : 2, text: h.textContent.trim(), el: h };
  });

  const buildTocHtml = () =>
    `<ul class="toc-list">${tocItems.map(t => `<li class="toc-h${t.level}"><a href="#${t.id}">${t.text.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c])}</a></li>`).join("")}</ul>`;

  const tocAside = document.querySelector(".toc-aside");
  if (tocAside && tocItems.length) {
    tocAside.innerHTML = `<div class="toc-title">目次</div>${buildTocHtml()}`;
  }
  const tocMob = document.querySelector(".toc-mobile");
  if (tocMob && tocItems.length) {
    tocMob.innerHTML = `<summary>目次（${tocItems.length} セクション）</summary>${buildTocHtml()}`;
    tocMob.addEventListener("click", e => { if (e.target.closest("a")) tocMob.open = false; });
  }

  // 6. スクロールスパイ & 進捗バー & トップへ戻るボタン
  const toTop = document.createElement("button");
  toTop.type = "button";
  toTop.className = "to-top";
  toTop.setAttribute("aria-label", "先頭に戻る");
  toTop.textContent = "↑";
  toTop.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
  document.body.appendChild(toTop);

  const tocLinkMap = new Map();
  if (tocAside) {
    tocAside.querySelectorAll("a").forEach(a => tocLinkMap.set(a.getAttribute("href").slice(1), a));
  }

  let activeId = null;
  const onScroll = () => {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
    bar.style.width = `${pct}%`;
    toTop.classList.toggle("show", window.scrollY > 400);

    if (tocAside && tocItems.length) {
      let curSec = tocItems[0].id;
      for (const t of tocItems) {
        if (t.el.getBoundingClientRect().top <= 110) curSec = t.id;
        else break;
      }
      if (curSec !== activeId) {
        if (activeId && tocLinkMap.has(activeId)) tocLinkMap.get(activeId).classList.remove("active");
        activeId = curSec;
        const link = tocLinkMap.get(activeId);
        if (link) {
          link.classList.add("active");
          link.scrollIntoView({ block: "nearest" });
        }
      }
    }
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // 7. 参考文献（References）のタイトル・URL・論文リンクを見やすく整形
  const LOCAL_TITLE_MATCH = [
    ["glow_tts", /glow-tts|generative flow for text-to-speech via monotonic alignment/i],
    ["hifigan", /hifi-gan|generative adversarial networks for efficient and high fidelity speech synthesis/i],
    ["vits", /conditional variational autoencoder with adversarial learning for end-to-end text-to-speech/i],
    ["vits2", /\bvits2\b|improving quality and efficiency of single-stage text-to-speech/i],
    ["fish_speech", /fish-speech|leveraging large language models for advanced multilingual text-to-speech/i],
    ["mb_istft_vits", /lightweight and high-fidelity end-to-end text-to-speech with multi-band generation/i],
    ["istftnet", /\bistftnet\b|fast and lightweight mel-spectrogram vocoder incorporating inverse short-time/i],
    ["multiband_melgan", /multi-band melgan/i],
    ["fastpitch", /\bfastpitch\b|parallel text-to-speech with pitch prediction/i],
    ["one_tts_align", /one tts alignment to rule them all/i],
    ["openvoice", /\bopenvoice\b|versatile instant voice cloning/i],
    ["ecapa_tdnn", /\becapa-tdnn\b|emphasized channel attention, propagation and aggregation/i],
    ["campplus", /\bcam\+\+\b|context-aware masking network for speaker verification/i],
    ["wavlm", /\bwavlm\b|large-scale self-supervised pre-training for full stack speech processing/i],
    ["roberta_wwm", /pre-training with whole word masking for chinese bert/i],
    ["fly_tts", /\bfly-tts\b/i],
    ["limmits24", /\blimmits'?24\b/i],
    ["wenetspeech4tts", /\bwenetspeech4tts\b/i],
  ];
  const LOCAL_BY_ID = Object.fromEntries(PAPERS.map(p => [p.id, p]));
  const LOCAL_BY_ARXIV = Object.fromEntries(
    PAPERS.map(p => [(p.arxiv.match(/(\d{4}\.\d{4,5})/) || [])[1], p]).filter(x => x[0])
  );

  const linkifyHtml = (html) => {
    // 既存の <a>...</a> と HTML タグを保護しつつ、プレーンな URL / arXiv / DOI をリンク化
    return html.replace(/(<a\b[^>]*>[\s\S]*?<\/a>|<[^>]+>)|((?:https?:\/\/[^\s<>"'）)]+[^\s<>"'）).,;:])|(?:arXiv(?:\s+preprint\s+arXiv)?[:\s]+|CoRR,\s*vol\.\s*abs\/|abs\/)(\d{4}\.\d{4,5}(?:v\d+)?)|(?:\b10\.\d{4,9}\/[^\s<>"',;）)]+[^\s<>"',;）).]))/gi,
      (m, tag, _all, arxId) => {
        if (tag) return tag;
        if (arxId) {
          const clean = arxId.replace(/v\d+$/i, "");
          return `<a href="https://arxiv.org/abs/${clean}" target="_blank" rel="noopener">${m}</a>`;
        }
        if (/^https?:\/\//i.test(m)) {
          return `<a href="${m}" target="_blank" rel="noopener">${m}</a>`;
        }
        if (/^10\.\d{4,9}\//.test(m)) {
          return `<a href="https://doi.org/${m}" target="_blank" rel="noopener">${m}</a>`;
        }
        return m;
      }
    );
  };

  const splitRefHtml = (rawHtml) => {
    let html = rawHtml.trim();
    let num = "";
    const mNum = html.match(/^\[(\d+)\]\s*/);
    if (mNum) {
      num = mNum[1];
      html = html.slice(mNum[0].length);
    }

    // HTML タグ（特に <a href="...">）をトークンに退避して属性の " が誤マッチしないようにする
    const tags = [];
    const masked = html.replace(/<a\b[^>]*>[\s\S]*?<\/a>|<[^>]+>/gi, (m) => {
      tags.push(m);
      return `\uE000${tags.length - 1}\uE001`;
    });
    const unmask = (s) => s.replace(/\uE000(\d+)\uE001/g, (_, i) => tags[+i]);
    const cleanText = (s) => unmask(s).replace(/<[^>]+>/g, "").trim();
    const isBadTitle = (t) => {
      const p = cleanText(t);
      return !p || p.length < 4 || /https?:\/\/|www\.|^doi:/i.test(p) || /\uE000/.test(t);
    };

    // Pattern 1: Quoted title immediately after author list (Authors, "Title," ... or Authors. “Title” ...)
    const mQuote = masked.match(/^([\s\S]*?(?:,|\.|et al\.|et al\.\uE000\d+\uE001)\s+)([“"])([^”"\uE000]{4,280}?)([”"])([\s\S]*)$/);
    if (mQuote && !/\(\d{4}[a-z]?\)\.\s+[^“"]{6,}/.test(mQuote[1])) {
      const title = mQuote[3].replace(/[,.]\s*$/, "").trim();
      if (!isBadTitle(title)) {
        const authors = unmask(mQuote[1]).replace(/,\s*$/, "").trim();
        const rest = unmask(mQuote[5]).replace(/^[,.\s]+/, "").trim();
        return { num, title: unmask(title), meta: [authors, rest].filter(Boolean).join(" — ") };
      }
    }

    // Pattern 2: Author (YYYY)[.,] Title. Venue
    const mYear = masked.match(/^([\s\S]*?\(\d{4}[a-z]?\)[.,]?\s+)([^\uE000]{6,260}?)(?:\.\s+|\s+(?=(?:In\s|Proc\.|IEEE|arXiv|External Links|\uE000)))([\s\S]*)$/i);
    if (mYear) {
      const title = mYear[2].replace(/[,.]\s*$/, "").trim();
      if (!isBadTitle(title)) {
        const authors = unmask(mYear[1]).replace(/[.,\s]+$/, "").trim();
        const rest = unmask(mYear[3]).replace(/^[,.\s]+/, "").trim();
        return { num, title: unmask(title), meta: [authors, rest].filter(Boolean).join(" — ") };
      }
    }

    // Pattern 3: Authors. Title. [In ]<em>Venue</em>... (greedy author prefix skips initials and "et al.")
    const mEm = html.match(/^([\s\S]+)\.\s+([^.<][^<]{5,260}?)\.\s+((?:In\s+)?<em>[\s\S]*)$/i);
    if (mEm && !mEm[1].includes("<em>") && !/https?:\/\//i.test(mEm[2])) {
      const authors = mEm[1].trim();
      const title = mEm[2].trim();
      const rest = mEm[3].trim();
      return { num, title, meta: [authors, rest].filter(Boolean).join(" — ") };
    }

    // Pattern 4: Book / <em>Title</em>
    const mBook = html.match(/^([^<]{3,160}?)\.\s+<em>([^<]{5,260})<\/em>\.?\s*([\s\S]*)$/);
    if (mBook && !/https?:\/\//i.test(mBook[2])) {
      const authors = mBook[1].trim();
      const title = mBook[2].replace(/[,.]\s*$/, "").trim();
      const rest = mBook[3].trim();
      return { num, title, meta: [authors, rest].filter(Boolean).join(" — ") };
    }

    // Pattern 5: Fallback — Authors. Title. Rest (skipping initials like "J. Smith.")
    const mPlain = masked.match(/^([\s\S]{4,220}?(?<![A-Z]))\.\s+([^.\uE000]{6,240}?)(?:\.\s+|,\s+\d{4})([\s\S]*)$/);
    if (mPlain) {
      const title = mPlain[2].trim();
      if (!isBadTitle(title)) {
        return { num, title: unmask(title), meta: [unmask(mPlain[1]).trim(), unmask(mPlain[3]).trim()].filter(Boolean).join(" — ") };
      }
    }

    return { num, title: "", meta: html };
  };

  article.querySelectorAll("h2").forEach(h2 => {
    if (!/^(?:\d+\.?\s*)?(?:References|参考文献)(?:\s*\(References\))?$/i.test(h2.textContent.trim())) return;
    let curEl = h2.nextElementSibling;
    const containers = [];
    while (curEl && !/^H[12]$/.test(curEl.tagName)) {
      containers.push(curEl);
      curEl = curEl.nextElementSibling;
    }
    const items = [];
    containers.forEach(el => {
      if (el.tagName === "OL" || el.tagName === "UL") {
        el.querySelectorAll(":scope > li").forEach(li => items.push({ id: li.id, html: li.innerHTML }));
      } else if (el.classList.contains("references")) {
        const lis = el.querySelectorAll("li");
        if (lis.length) {
          lis.forEach(li => items.push({ id: li.id, html: li.innerHTML }));
        } else {
          el.querySelectorAll(":scope > p").forEach(p => items.push({ id: p.id, html: p.innerHTML }));
        }
      } else if (el.tagName === "P" && /^\[\d+\]/.test(el.textContent.trim())) {
        items.push({ id: el.id, html: el.innerHTML });
      }
    });
    if (!items.length) return;

    const ul = document.createElement("ul");
    ul.className = "ref-list";
    items.forEach((it, idx) => {
      const { num, title, meta } = splitRefHtml(it.html);
      const linkedMeta = linkifyHtml(meta);
      const plainTitle = title.replace(/<[^>]+>/g, "").trim();

      // arXiv / 外部 URL / ローカル日本語訳の検出
      const arxMatch = (it.html).match(/(?:arXiv(?:\s+preprint\s+arXiv)?[:\s]+|abs\/)(\d{4}\.\d{4,5})/i);
      const arxId = arxMatch ? arxMatch[1] : null;
      const arxUrl = arxId ? `https://arxiv.org/abs/${arxId}` : null;
      const urlMatch = linkedMeta.match(/href="(https?:\/\/[^"]+)"/i);
      const extUrl = urlMatch ? urlMatch[1] : null;

      let localPaper = arxId ? LOCAL_BY_ARXIV[arxId] : null;
      if (!localPaper && plainTitle) {
        const hit = LOCAL_TITLE_MATCH.find(([, re]) => re.test(plainTitle));
        if (hit) localPaper = LOCAL_BY_ID[hit[0]];
      }
      if (localPaper && localPaper.id === curId) localPaper = null;

      const scholarUrl = plainTitle
        ? `https://scholar.google.com/scholar?q=${encodeURIComponent(plainTitle)}`
        : null;
      const primaryUrl = (localPaper ? `../${localPaper.dir}/${localPaper.dir}.ja.html` : null) || arxUrl || extUrl || scholarUrl;
      const primaryTarget = localPaper ? "" : ' target="_blank" rel="noopener"';

      const pills = [];
      if (localPaper) {
        pills.push(`<a class="ref-pill local" href="../${localPaper.dir}/${localPaper.dir}.ja.html">日本語訳 (${localPaper.name}) →</a>`);
      }
      if (arxUrl) {
        pills.push(`<a class="ref-pill" href="${arxUrl}" target="_blank" rel="noopener">arXiv:${arxId}</a>`);
      } else if (extUrl && !/scholar\.google/.test(extUrl)) {
        const host = extUrl.replace(/^https?:\/\/(?:www\.)?([^/]+).*$/, "$1");
        pills.push(`<a class="ref-pill" href="${extUrl}" target="_blank" rel="noopener">${host}</a>`);
      }
      if (scholarUrl && !arxUrl) {
        pills.push(`<a class="ref-pill" href="${scholarUrl}" target="_blank" rel="noopener">Scholar</a>`);
      }

      const li = document.createElement("li");
      li.className = "ref-item";
      if (it.id) li.id = it.id;
      const badge = `[${num || (idx + 1)}]`;
      const titleHtml = title
        ? (primaryUrl ? `<span class="ref-title"><a href="${primaryUrl}"${primaryTarget}>${title}</a></span>` : `<span class="ref-title">${title}</span>`)
        : "";
      const linksHtml = pills.length ? `<div class="ref-links">${pills.join("")}</div>` : "";
      li.innerHTML = title
        ? `<span class="ref-num">${badge}</span><div class="ref-body">${titleHtml}<span class="ref-meta">${linkedMeta}</span>${linksHtml}</div>`
        : `<span class="ref-num">${badge}</span><div class="ref-body"><span class="ref-raw">${linkedMeta}</span>${linksHtml}</div>`;
      ul.appendChild(li);
    });
    containers[0].before(ul);
    containers.forEach(el => el.remove());
  });

  // 本文中のプレーン URL もクリック可能にする（code / pre / 既存 a は除外）
  const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (!/https?:\/\//.test(node.nodeValue)) return NodeFilter.FILTER_REJECT;
      const p = node.parentElement;
      if (!p || p.closest("a, code, pre, script, style, svg")) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  const textNodes = [];
  while (walker.nextNode()) textNodes.push(walker.currentNode);
  textNodes.forEach(node => {
    const span = document.createElement("span");
    span.innerHTML = linkifyHtml(node.nodeValue.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]));
    node.replaceWith(...span.childNodes);
  });

  // 8. 本文中の引用リンク（#ref... / #bib... 等）にホバーで参考文献タイトルを表示
  const tip = document.createElement("div");
  tip.className = "cite-tip";
  tip.hidden = true;
  document.body.appendChild(tip);

  const showCiteTip = (a) => {
    const id = (a.getAttribute("href") || "").slice(1);
    const target = id ? document.getElementById(id) : null;
    if (!target || !target.classList.contains("ref-item")) return;
    const t = target.querySelector(".ref-title")?.textContent.trim();
    const m = (target.querySelector(".ref-meta") || target.querySelector(".ref-raw"))?.textContent.trim() || "";
    tip.innerHTML = t ? `<b>${t.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c])}</b><span>${m.slice(0, 140).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c])}${m.length > 140 ? "…" : ""}</span>` : `<span>${m.slice(0, 180)}</span>`;
    tip.hidden = false;
    const r = a.getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    const left = Math.min(window.innerWidth - tw - 12, Math.max(12, r.left + r.width / 2 - tw / 2));
    const top = r.top - th - 8 > 56 ? r.top - th - 8 : r.bottom + 8;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  const hideCiteTip = () => { tip.hidden = true; };
  article.addEventListener("pointerenter", e => {
    const a = e.target.closest?.('a[href^="#"]');
    if (a && !a.closest(".ref-list")) showCiteTip(a);
  }, true);
  article.addEventListener("pointerleave", e => {
    if (e.target.closest?.('a[href^="#"]')) hideCiteTip();
  }, true);
  window.addEventListener("scroll", hideCiteTip, { passive: true });

  // 9. 図のクリック拡大（ライトボックス）
  const lb = document.createElement("div");
  lb.className = "lightbox";
  lb.hidden = true;
  lb.innerHTML = `<img alt=""><div class="lightbox-cap"></div>`;
  const lbImg = lb.querySelector("img");
  const lbCap = lb.querySelector(".lightbox-cap");
  const closeLb = () => { lb.hidden = true; };
  lb.addEventListener("click", closeLb);
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !lb.hidden) closeLb(); });
  document.body.appendChild(lb);

  article.querySelectorAll("img").forEach(img => {
    img.title = "クリックで拡大";
    img.addEventListener("click", () => {
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      const fig = img.closest("figure");
      const cap = fig?.querySelector("figcaption");
      lbCap.textContent = cap ? cap.textContent.trim() : img.alt || "";
      lb.hidden = false;
    });
  });
})();
