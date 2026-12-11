/**
 * navigation.js
 * Manages the 7 primary tabs, URL hash persistence, dynamic subsection
 * navigation bar, scrollspy, and WAI-ARIA keyboard tab interactions.
 */
export class NavigationController {
    constructor() {
        this.tabs = Array.from(document.querySelectorAll('[role="tab"]'));
        this.panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
        this.subnavContainer = document.getElementById('contextual-subnav');
        this.observer = null;
    }

    init() {
        if (!this.tabs.length) return;

        this.tabs.forEach((tab, index) => {
            tab.addEventListener('click', () => {
                this.activateTab(tab.dataset.tabTarget, { updateHash: true, scrollTop: true });
            });

            tab.addEventListener('keydown', (event) => this.handleTabKeydown(event, index));
        });

        // Direct jump buttons (e.g., from Course Overview to Units)
        document.querySelectorAll('[data-jump-tab]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const target = btn.dataset.jumpTab;
                this.activateTab(target, { updateHash: true, scrollTop: true });
            });
        });

        window.addEventListener('hashchange', () => this.syncFromHash());

        const initialTab = this.resolveInitialTab();
        this.activateTab(initialTab, { updateHash: false, scrollTop: false });
    }

    resolveInitialTab() {
        const rawHash = window.location.hash.replace('#', '').trim();
        if (!rawHash) return this.tabs[0].dataset.tabTarget;

        // Direct match to a tab panel ID
        const directPanel = this.panels.find((p) => p.id === rawHash);
        if (directPanel) return directPanel.id;

        // Match to a subsection heading inside a panel
        const subElement = document.getElementById(rawHash);
        if (subElement) {
            const parentPanel = subElement.closest('[role="tabpanel"]');
            if (parentPanel) return parentPanel.id;
        }

        return this.tabs[0].dataset.tabTarget;
    }

    syncFromHash() {
        const targetPanelId = this.resolveInitialTab();
        this.activateTab(targetPanelId, { updateHash: false, scrollTop: false });
    }

    activateTab(panelId, { updateHash = true, scrollTop = false } = {}) {
        this.tabs.forEach((tab) => {
            const isSelected = tab.dataset.tabTarget === panelId;
            tab.setAttribute('aria-selected', String(isSelected));
            tab.tabIndex = isSelected ? 0 : -1;
            if (isSelected) {
                tab.scrollIntoView({ behavior: 'smooth', inline: 'nearest', block: 'nearest' });
            }
        });

        let activePanel = null;
        this.panels.forEach((panel) => {
            const isMatch = panel.id === panelId;
            panel.classList.toggle('is-active', isMatch);
            panel.hidden = !isMatch;
            if (isMatch) activePanel = panel;
        });

        if (updateHash) {
            history.replaceState(null, '', `#${panelId}`);
        }

        if (activePanel) {
            this.buildSubsectionNav(activePanel);
        }

        if (scrollTop) {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }
    }

    buildSubsectionNav(panel) {
        if (!this.subnavContainer) return;

        if (this.observer) {
            this.observer.disconnect();
            this.observer = null;
        }

        const headings = Array.from(panel.querySelectorAll('section.content-section > h2[id]'));
        this.subnavContainer.innerHTML = '';

        if (!headings.length) {
            this.subnavContainer.parentElement.hidden = true;
            return;
        }

        this.subnavContainer.parentElement.hidden = false;

        const label = document.createElement('span');
        label.className = 'subnav-label';
        label.textContent = 'Sections';
        this.subnavContainer.appendChild(label);

        const linksById = new Map();

        headings.forEach((h2, idx) => {
            const link = document.createElement('a');
            link.className = 'subnav-link';
            if (idx === 0) link.classList.add('is-active');
            link.href = `#${h2.id}`;
            link.textContent = h2.dataset.shortTitle || h2.textContent.trim();

            link.addEventListener('click', (e) => {
                e.preventDefault();
                h2.scrollIntoView({ behavior: 'smooth', block: 'start' });
                history.replaceState(null, '', `#${h2.id}`);
            });

            this.subnavContainer.appendChild(link);
            linksById.set(h2.id, link);
        });

        this.observer = new IntersectionObserver(
            (entries) => {
                const visible = entries
                    .filter((entry) => entry.isIntersecting)
                    .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);

                if (visible.length > 0) {
                    const id = visible[0].target.id;
                    linksById.forEach((el, key) => {
                        el.classList.toggle('is-active', key === id);
                    });
                }
            },
            { rootMargin: '-120px 0px -65% 0px', threshold: 0.05 }
        );

        headings.forEach((h2) => this.observer.observe(h2));
    }

    handleTabKeydown(event, currentIndex) {
        let nextIndex = null;

        if (event.key === 'ArrowRight') {
            nextIndex = (currentIndex + 1) % this.tabs.length;
        } else if (event.key === 'ArrowLeft') {
            nextIndex = (currentIndex - 1 + this.tabs.length) % this.tabs.length;
        } else if (event.key === 'Home') {
            nextIndex = 0;
        } else if (event.key === 'End') {
            nextIndex = this.tabs.length - 1;
        }

        if (nextIndex !== null) {
            event.preventDefault();
            const targetTab = this.tabs[nextIndex];
            targetTab.focus();
            this.activateTab(targetTab.dataset.tabTarget, { updateHash: true, scrollTop: true });
        }
    }
}