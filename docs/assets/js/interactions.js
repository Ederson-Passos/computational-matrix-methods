/**
 * interactions.js
 * Provides lightbox enlargement for figures, equations, tables, and code blocks,
 * copy-to-clipboard actions, and lightweight single-pass Python syntax highlighting.
 */
export class InteractionController {
    constructor() {
        this.backdrop = document.getElementById('lightbox-backdrop');
        this.titleEl = document.getElementById('lightbox-title');
        this.contentEl = document.getElementById('lightbox-content');
        this.captionEl = document.getElementById('lightbox-caption');
        this.closeBtn = document.getElementById('lightbox-close');
        this.lastFocusedElement = null;
    }

    init() {
        this.highlightPythonBlocks();
        this.bindCopyButtons();
        this.bindLightboxTriggers();
        this.bindModalControls();
    }

    escapeHtml(text) {
        return text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    highlightPythonBlocks() {
        const tokenPattern =
            /(#[^\n]*)|('''[\s\S]*?'''|"""[\s\S]*?"""|'[^'\\\n]*(?:\\.[^'\\\n]*)*'|"[^"\\\n]*(?:\\.[^"\\\n]*)*")|\b(def|class|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|import|from|as|with|try|except|raise|break|continue|pass|lambda|yield|assert)\b|\b(np|jnp|jax|scipy|range|len|float|int|abs|min|max|sum|enumerate|zip|print|ValueError)\b|\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b/gi;

        document.querySelectorAll('code.language-python').forEach((codeEl) => {
            const rawCode = codeEl.textContent;
            codeEl.dataset.rawCode = rawCode;

            const highlighted = rawCode.replace(
                tokenPattern,
                (match, comment, str, kw, builtin, num) => {
                    const safe = this.escapeHtml(match);
                    if (comment) return `<span class="tok-com">${safe}</span>`;
                    if (str) return `<span class="tok-str">${safe}</span>`;
                    if (kw) return `<span class="tok-kw">${safe}</span>`;
                    if (builtin) return `<span class="tok-fn">${safe}</span>`;
                    if (num) return `<span class="tok-num">${safe}</span>`;
                    return safe;
                }
            );

            codeEl.innerHTML = highlighted;
        });
    }

    bindCopyButtons() {
        document.querySelectorAll('[data-copy-code]').forEach((button) => {
            button.addEventListener('click', async () => {
                const container = button.closest('details.code-disclosure');
                const codeEl = container ? container.querySelector('code') : null;
                if (!codeEl) return;

                const textToCopy = codeEl.dataset.rawCode || codeEl.textContent;
                try {
                    await navigator.clipboard.writeText(textToCopy);
                    const original = button.textContent;
                    button.textContent = 'Copied';
                    setTimeout(() => {
                        button.textContent = original;
                    }, 1600);
                } catch {
                    button.textContent = 'Copy unavailable';
                }
            });
        });
    }

    bindLightboxTriggers() {
        // 1. Figures
        document.querySelectorAll('.sci-figure img').forEach((img) => {
            img.setAttribute('tabindex', '0');
            img.setAttribute('role', 'button');
            img.setAttribute('aria-label', `Enlarge figure: ${img.alt}`);

            const trigger = () => {
                const figure = img.closest('figure');
                const caption = figure?.querySelector('figcaption')?.innerHTML || '';
                const clone = img.cloneNode(true);
                clone.removeAttribute('tabindex');
                clone.removeAttribute('role');
                this.openLightbox('Figure View', clone, caption);
            };

            img.addEventListener('click', trigger);
            img.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    trigger();
                }
            });
        });

        // 2. Equations
        document.querySelectorAll('.math-block').forEach((block) => {
            block.setAttribute('tabindex', '0');
            block.setAttribute('role', 'button');
            block.setAttribute('aria-label', 'Enlarge mathematical expression');

            const trigger = () => {
                const clone = block.cloneNode(true);
                clone.removeAttribute('tabindex');
                clone.removeAttribute('role');
                this.openLightbox('Mathematical Expression', clone, '');
            };

            block.addEventListener('click', trigger);
            block.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    trigger();
                }
            });
        });

        // 3. Tables & Code expand buttons
        document.querySelectorAll('[data-expand-target]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const selector = btn.dataset.expandTarget;
                const target = document.querySelector(selector);
                if (!target) return;
                const title = btn.dataset.expandTitle || 'Expanded View';
                const clone = target.cloneNode(true);
                this.openLightbox(title, clone, '');
            });
        });
    }

    bindModalControls() {
        if (!this.backdrop || !this.closeBtn) return;

        this.closeBtn.addEventListener('click', () => this.closeLightbox());

        this.backdrop.addEventListener('click', (event) => {
            if (event.target === this.backdrop) {
                this.closeLightbox();
            }
        });

        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && this.backdrop.classList.contains('is-open')) {
                this.closeLightbox();
            }
        });
    }

    openLightbox(title, contentNode, captionHtml) {
        if (!this.backdrop) return;
        this.lastFocusedElement = document.activeElement;
        this.titleEl.textContent = title;
        this.contentEl.innerHTML = '';
        this.contentEl.appendChild(contentNode);

        if (captionHtml) {
            this.captionEl.innerHTML = captionHtml;
            this.captionEl.hidden = false;
        } else {
            this.captionEl.innerHTML = '';
            this.captionEl.hidden = true;
        }

        this.backdrop.classList.add('is-open');
        this.backdrop.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
        this.closeBtn.focus();
    }

    closeLightbox() {
        if (!this.backdrop) return;
        this.backdrop.classList.remove('is-open');
        this.backdrop.setAttribute('aria-hidden', 'true');
        document.body.style.overflow = '';

        if (this.lastFocusedElement && typeof this.lastFocusedElement.focus === 'function') {
            this.lastFocusedElement.focus();
        }
    }
}