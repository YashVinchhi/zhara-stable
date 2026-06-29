(function() {
  /**
   * Fetches JSON data from a URL with basic error handling.
   * @param {string} url The URL to fetch.
   * @returns {Promise<any|null>} The JSON data or null on failure.
   */
  async function fetchJSON(url) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      console.warn('Fetch failed for', url, e);
      return null;
    }
  }

  /**
   * Fetches available models from the backend and populates the model select dropdown.
   */
  async function populateModels() {
    const sel = document.querySelector('#model-select');
    if (!sel) return;

    sel.innerHTML = '<option value="">Loading models...</option>';
    const data = await fetchJSON('/models');
    const models = Array.isArray(data) ? data : [];

    if (!models || models.length === 0) {
      // Fallback option if the API is unavailable
      sel.innerHTML = '';
      const opt = document.createElement('option');
      opt.value = 'offline';
      opt.textContent = 'Offline';
      sel.appendChild(opt);
      sel.value = 'offline';
      return;
    }

    sel.innerHTML = '';
    models.forEach(m => {
      if (!m || !m.name) return;
      const opt = document.createElement('option');
      opt.value = m.name;
      opt.textContent = m.name;
      sel.appendChild(opt);
    });

    // Select the first model by default
    if (sel.options.length > 0) {
      sel.selectedIndex = 0;
    }
  }

  /**
   * Fetches available Coqui TTS voices and populates the voice select dropdown.
   */
  async function populateCoquiVoices() {
    const sel = document.querySelector('#voice-select');
    if (!sel) return;

    const data = await fetchJSON('/tts/voices?provider=coqui');
    const voices = Array.isArray(data) ? data : [];
    sel.innerHTML = '';

    if (!voices.length) {
      const opt = document.createElement('option');
      opt.value = 'default';
      opt.textContent = 'Default';
      sel.appendChild(opt);
      return;
    }

    voices.forEach(v => {
      if (!v || !v.name) return;
      const opt = document.createElement('option');
      opt.value = v.name;
      opt.textContent = v.display_name || v.name;
      sel.appendChild(opt);
    });
  }

  /**
   * Sets up the mobile navigation menu.
   */
  function setupMobileNav() {
    const sidebar = document.querySelector('aside:first-child');
    const toggle = document.querySelector('.sidebar-toggle');
    const overlay = document.createElement('div');
    overlay.className = 'fixed inset-0 bg-black bg-opacity-50 z-40 hidden lg:hidden';
    document.body.appendChild(overlay);

    function closeSidebar() {
      sidebar?.classList.remove('translate-x-0');
      sidebar?.classList.add('-translate-x-full');
      overlay.classList.add('hidden');
    }

    function openSidebar() {
      sidebar?.classList.remove('-translate-x-full');
      sidebar?.classList.add('translate-x-0');
      overlay.classList.remove('hidden');
    }

    toggle?.addEventListener('click', () => {
      if (sidebar?.classList.contains('translate-x-0')) {
        closeSidebar();
      } else {
        openSidebar();
      }
    });

    overlay.addEventListener('click', closeSidebar);

    // Add necessary Tailwind classes for transition
    if (sidebar) {
      sidebar.classList.add('transition-transform', 'duration-300', 'ease-in-out', 'lg:translate-x-0', 'fixed', 'lg:relative', 'z-50');
    }
  }

  /**
   * Sets up the logic for the settings modal window.
   */
  function setupSettingsModal() {
    const settingsBtn = document.querySelector('.settings-btn');
    const modal = document.querySelector('.settings-modal');
    const closeBtn = document.querySelector('.close-modal-btn');

    function closeModal() {
      modal?.classList.add('hidden');
      document.body.style.overflow = '';
    }

    function openModal() {
      modal?.classList.remove('hidden');
      document.body.style.overflow = 'hidden';
    }

    settingsBtn?.addEventListener('click', openModal);
    closeBtn?.addEventListener('click', closeModal);
    modal?.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !modal?.classList.contains('hidden')) {
        closeModal();
      }
    });
  }

  /**
   * Makes the right-panel horizontally resizable.
   */
  function setupRightPanel() {
    const panel = document.querySelector('.right-panel');
    const canvas = document.getElementById('avatar-canvas');
    if (!panel || !canvas) return;

    function updateCanvas() {
      const rect = canvas.parentElement?.getBoundingClientRect();
      if (!rect) return;

      const size = Math.min(rect.width, rect.height);
      canvas.style.width = size + 'px';
      canvas.style.height = size + 'px';
      canvas.width = size * (window.devicePixelRatio || 1);
      canvas.height = size * (window.devicePixelRatio || 1);

      try {
        if (window.avatarRenderer?.resize) {
          window.avatarRenderer.resize(canvas.width, canvas.height);
        }
      } catch (e) {}
    }

    // Handle panel resizing
    const resizer = document.getElementById('right-resizer');
    if (resizer) {
      let isResizing = false;
      let startX = 0;
      let startWidth = 0;

      resizer.addEventListener('mousedown', (e) => {
        isResizing = true;
        startX = e.pageX;
        startWidth = panel.offsetWidth;
        document.body.classList.add('select-none');
      });

      document.addEventListener('mousemove', (e) => {
        if (!isResizing) return;
        const delta = startX - e.pageX;
        const newWidth = Math.max(280, Math.min(800, startWidth - delta));
        panel.style.width = newWidth + 'px';
        updateCanvas();
      });

      document.addEventListener('mouseup', () => {
        isResizing = false;
        document.body.classList.remove('select-none');
      });
    }

    // Initial setup and window resize handling
    updateCanvas();
    window.addEventListener('resize', updateCanvas);
  }

  /**
   * Main initialization function that runs when the DOM is ready.
   */
  function main() {
    // Set up UI components
    setupMobileNav();
    setupSettingsModal();
    setupRightPanel();

    // Load data
    Promise.all([
      populateModels(),
      populateCoquiVoices()
    ]);
  }

  // Run the main function after the document is loaded.
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }

})();