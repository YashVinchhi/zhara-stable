class ChatUI {
  constructor() {
    // State
    this.initialized = false;
    this.chatHistory = [];
    this.currentAudio = null;
    this.currentSessionId = null;
    this.placeholderTimer = null;

    // Elements
    this.initializeElements();

    // Events
    this.setupEventListeners();

    // 3D (optional/no-op)
    this.setupThreeJS();

    // Data
    this.loadSessions();

    // UX
    this.setupDynamicPlaceholder();
  }

  initializeElements() {
    this.inputContainer = document.querySelector('.input-container');
    this.chatContainer = document.querySelector('.chat-container');
    this.inputBox = document.querySelector('.input-box');
    this.fileInput = document.querySelector('#file-input');
    this.modelSelect = document.querySelector('#model-select');
    this.voiceSelect = document.querySelector('#voice-select');
    this.avatarSelect = document.querySelector('#avatar-select');
    this.sendBtn = document.querySelector('.send-btn');
    this.uploadBtn = document.querySelector('.upload-btn');
    this.micBtn = document.querySelector('.mic-btn');
    this.settingsBtn = document.querySelector('.settings-btn');
    this.settingsModal = document.querySelector('.settings-modal');
    this.closeModalBtn = document.querySelector('.close-modal-btn');
    this.muteBtn = document.getElementById('mute-btn');
    this.fullscreenBtn = document.getElementById('fullscreen-btn');
    this.avatarToggleBtn = document.getElementById('avatar-toggle-btn');
    this.ttsAudio = document.getElementById('tts-audio');
    this.avatarStatus = document.querySelector('.avatar-status');
    this.avatarCanvas = document.getElementById('avatar-canvas');

    // Sidebar and sessions
    this.sidebar = document.querySelector('.sessions-sidebar');
    this.sessionsList = document.querySelector('.sessions-list');
    this.newChatBtn = document.querySelector('.new-chat-btn');
    this.sidebarToggle = document.querySelector('.sidebar-toggle');
  }

  setupEventListeners() {
    // Input and send functionality
    if (this.inputBox) {
      this.inputBox.addEventListener('input', () => {
        this.autoGrowInput();
        this.updateSendButtonState();
      });

      this.inputBox.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          this.sendMessage();
        }
      });
    }

    if (this.sendBtn) {
      this.sendBtn.addEventListener('click', () => {
        if (!this.sendBtn.disabled) {
          this.sendMessage();
        }
      });
    }

    // File upload
    if (this.uploadBtn && this.fileInput) {
      this.uploadBtn.addEventListener('click', () => this.fileInput.click());
      this.fileInput.addEventListener('change', (e) => this.handleFileUpload(e));
    }

    // Mic button
    if (this.micBtn) {
      this.micBtn.addEventListener('click', () => this.handleVoiceInput());
    }

    // Settings modal
    if (this.settingsBtn && this.settingsModal) {
      this.settingsBtn.addEventListener('click', () => {
        this.settingsModal.classList.remove('hidden');
      });

      if (this.closeModalBtn) {
        this.closeModalBtn.addEventListener('click', () => {
          this.settingsModal.classList.add('hidden');
        });
      }

      this.settingsModal.addEventListener('click', (e) => {
        if (e.target === this.settingsModal) {
          this.settingsModal.classList.add('hidden');
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !this.settingsModal.classList.contains('hidden')) {
          this.settingsModal.classList.add('hidden');
        }
      });
    }

    // New chat button
    if (this.newChatBtn) {
      this.newChatBtn.addEventListener('click', () => this.createNewSession());
    }

    // Avatar controls
    if (this.muteBtn) {
      this.muteBtn.addEventListener('click', () => {
        this.muteBtn.classList.toggle('active');
        const icon = this.muteBtn.querySelector('.material-icons');
        if (icon) {
            icon.textContent = this.muteBtn.classList.contains('active') ? 'volume_off' : 'volume_up';
        }
        this.toggleMute();
      });
    }

    if (this.fullscreenBtn) {
      this.fullscreenBtn.addEventListener('click', () => this.toggleFullscreen());
    }

    if (this.avatarToggleBtn) {
      this.avatarToggleBtn.addEventListener('click', () => this.toggleAvatarEnabled());
    }

    // Model, voice, and avatar selects
    if (this.modelSelect) {
      this.modelSelect.addEventListener('change', () => this.handleModelChange());
    }
    if (this.voiceSelect) {
      this.voiceSelect.addEventListener('change', () => this.handleVoiceChange());
    }
    if (this.avatarSelect) {
      this.avatarSelect.addEventListener('change', () => this.handleAvatarChange());
    }

    // Initial send button state
    this.updateSendButtonState();
  }

  updateSendButtonState() {
    if (!this.sendBtn || !this.inputBox) return;

    const hasText = this.inputBox.value.trim().length > 0;
    this.sendBtn.disabled = !hasText;

    this.sendBtn.classList.toggle('opacity-50', !hasText);
    this.sendBtn.classList.toggle('cursor-not-allowed', !hasText);
    this.sendBtn.classList.toggle('text-green-400', hasText);
    this.sendBtn.classList.toggle('hover:text-green-300', hasText);
  }

  // ------- UI helpers -------
  autoGrowInput() {
    if (!this.inputBox) return;
    this.inputBox.style.height = 'auto';
    // Set max height to prevent infinite growth
    this.inputBox.style.height = `${Math.min(this.inputBox.scrollHeight, 140)}px`;
  }

  toggleSidebar() {
    this.sidebar?.classList.toggle('open');
  }

  transitionToChat() {
    if (this.initialized || !this.inputContainer) return;
    this.inputContainer.classList.remove('initial');
    this.inputContainer.classList.add('chat');
    this.initialized = true;
  }

  setupThreeJS() {
    // Optional hook for 3D avatar rendering
  }

  setupDynamicPlaceholder() {
    if (!this.inputBox) return;
    const ideas = [
      'Ask anything…',
      'Explain a concept in simple terms…',
      'Help me debug an error…',
      'Outline a plan for…'
    ];
    let currentIndex = 0;
    clearInterval(this.placeholderTimer);
    this.placeholderTimer = setInterval(() => {
      currentIndex = (currentIndex + 1) % ideas.length;
      this.inputBox.placeholder = ideas[currentIndex];
    }, 4000);
  }

  updateAvatarStatus(mode) {
    if (!this.avatarStatus) return;
    const statusMap = {
      listening: 'Listening',
      thinking: 'Thinking',
      speaking: 'Speaking',
      idle: 'Ready',
      disabled: 'Disabled'
    };
    this.avatarStatus.textContent = statusMap[mode] || 'Ready';
  }

  toggleAvatarEnabled() {
    if (!this.avatarCanvas) return;
    const isDisabled = this.avatarCanvas.classList.toggle('disabled');
    this.updateAvatarStatus(isDisabled ? 'disabled' : 'idle');
  }

  toggleMute() {
    this.muteBtn?.classList.toggle('active');
  }

  toggleFullscreen() {
    if (!this.avatarCanvas) return;
    if (!document.fullscreenElement) {
      this.avatarCanvas.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  }

  // ------- Sessions -------
  async loadSessions() {
    try {
      const response = await fetch('/api/sessions');
      if (!response.ok) throw new Error(`HTTP error! Status: ${response.status}`);
      const sessions = await response.json();

      this.renderSessionsList(sessions);

      if (sessions.length > 0) {
        if (!this.currentSessionId) {
            const latestSession = sessions.sort((a, b) => new Date(b.last_updated) - new Date(a.last_updated))[0];
            await this.switchToSession(latestSession.session_id, sessions);
        }
      } else {
        await this.createNewSession();
      }
    } catch (error) {
      console.error('Failed to load sessions:', error);
    }
  }

  async createNewSession() {
    try {
      const response = await fetch('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'New chat' })
      });
      const newSession = await response.json();
      this.currentSessionId = newSession.session_id;
      // After creating, reload all sessions to update the list
      await this.loadSessions();
      // Then switch to the new one
      await this.switchToSession(newSession.session_id);
    } catch (error) {
      console.warn('createNewSession failed:', error);
    }
  }

  async switchToSession(sessionId, allSessions = null) {
    if (!sessionId) return;

    try {
      const response = await fetch(`/api/sessions/${sessionId}`);
      if (!response.ok) throw new Error(`HTTP error! Status: ${response.status}`);
      const data = await response.json();

      this.currentSessionId = sessionId;
      this.clearChatContainer();

      const messages = data.messages || [];
      for (const msg of messages) {
        if (msg.user_message) this.addMessageToChat(msg.user_message, 'user', false, false);
        if (msg.ai_response) this.addMessageToChat(msg.ai_response, 'bot', false, false);
      }

      const sessionsToRender = allSessions || await this.getAllSessions();
      this.renderSessionsList(sessionsToRender);

      if (this.chatContainer) {
        this.chatContainer.scrollTop = this.chatContainer.scrollHeight;
      }
    } catch (error) {
      console.error('Failed to switch session:', error);
    }
  }

  async getAllSessions() {
    try {
      const response = await fetch('/api/sessions');
      if (!response.ok) throw new Error(`HTTP error! Status: ${response.status}`);
      return await response.json();
    } catch (error) {
      console.error('Failed to get sessions:', error);
      return [];
    }
  }

  async deleteSession(sessionId) {
    if (!sessionId) return;
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
      if (this.currentSessionId === sessionId) {
        await this.createNewSession();
      } else {
        await this.loadSessions();
      }
    } catch (error) {
      console.warn('deleteSession failed:', error);
    }
  }

  renderSessionsList(sessions) {
    if (!this.sessionsList) return;
    this.sessionsList.innerHTML = '';

    sessions.forEach(session => {
        const item = document.createElement('div');
        const isActive = session.session_id === this.currentSessionId;

        item.className = `session-item bg-gray-700 p-3 rounded-lg flex items-center justify-between cursor-pointer ${
            isActive ? 'ring-2 ring-green-500' : 'hover:bg-gray-600'
        }`;
        item.dataset.sessionId = session.session_id;

        const initial = (session.title || 'N')[0]?.toUpperCase();
        const lastUpdated = session.last_updated ? new Date(session.last_updated).toLocaleDateString() : '';

        item.innerHTML = `
            <div class="session-content flex items-center">
                <div class="w-8 h-8 bg-indigo-500 rounded-full flex items-center justify-center font-bold text-sm mr-3">
                    ${initial}
                </div>
                <div>
                    <p class="session-title font-semibold text-sm">${session.title || 'New chat'}</p>
                    <p class="session-info text-xs text-gray-400">${session.message_count || 0} messages · ${lastUpdated}</p>
                </div>
            </div>
            <button class="delete-session-btn text-gray-300 hover:text-red-400" title="Delete">
                <span class="material-icons" style="font-size:18px;">delete</span>
            </button>`;

        // Click to switch
        item.addEventListener('click', () => {
          this.switchToSession(session.session_id);
        });

        // Double click to rename
        item.addEventListener('dblclick', async (e) => {
          e.stopPropagation();
          const currentTitle = session.title || 'New chat';
          const newTitle = prompt('Rename chat:', currentTitle);
          if (newTitle && newTitle.trim() && newTitle.trim() !== currentTitle) {
            try {
              await fetch(`/api/sessions/${session.session_id}`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title: newTitle.trim() })
              });
              await this.loadSessions();
            } catch (error) {
              console.error('Failed to rename session:', error);
            }
          }
        });

        // Delete button
        const delBtn = item.querySelector('.delete-session-btn');
        delBtn?.addEventListener('click', async (e) => {
          e.stopPropagation();
          const ok = confirm('Delete this chat? This cannot be undone.');
          if (!ok) return;
          try {
            await this.deleteSession(session.session_id);
          } catch (err) {
            console.error('Failed to delete session:', err);
          }
        });

        this.sessionsList.appendChild(item);
    });
  }

  clearChatContainer() {
    if (this.chatContainer) this.chatContainer.innerHTML = '';
  }

  // ------- Messaging -------
  async sendMessage() {
    const text = (this.inputBox?.value || '').trim();
    if (!text) return;

    // Choose model (fallback to offline if selector missing or empty)
    const modelToUse = (this.modelSelect && this.modelSelect.value) ? this.modelSelect.value : 'offline';

    // Ensure session
    if (!this.currentSessionId) await this.createNewSession();

    // UI updates
    this.inputBox.value = '';
    this.autoGrowInput();
    this.updateSendButtonState();
    this.addMessageToChat(text, 'user');

    // Update session title based on first prompt if still default
    this.autoTitleIfNeeded(text).catch(() => {});

    this.showTypingIndicator();

    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          model: modelToUse,
          session_id: this.currentSessionId,
          tts_model: this.voiceSelect?.value || 'default'
        })
      });

      // Ensure typing indicator is removed ASAP
      this.removeTypingIndicator();

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (data.reply) {
        this.addMessageToChat(data.reply, 'bot');
        if (data.audio_url) await this.playAudio(data.audio_url, data.viseme_url);
        await this.updateSessionAfterMessage();
        this.suggestTitleAfterReply().catch(() => {});
      } else {
        throw new Error('No reply received');
      }
    } catch (e) {
      this.removeTypingIndicator();
      console.error('sendMessage failed', e);
      this.addMessageToChat(`Error: ${e.message}`, 'bot', true);
    }
  }

  async regenerateResponse(originalUserText) {
    if (!originalUserText) return;
    const modelToUse = (this.modelSelect && this.modelSelect.value) ? this.modelSelect.value : 'offline';
    if (!this.currentSessionId) return;

    this.showTypingIndicator();
    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: originalUserText,
          model: modelToUse,
          session_id: this.currentSessionId,
          tts_model: this.voiceSelect?.value || 'default'
        })
      });
      this.removeTypingIndicator();
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.reply) {
        this.addMessageToChat(data.reply, 'bot');
        if (data.audio_url) await this.playAudio(data.audio_url, data.viseme_url);
        await this.updateSessionAfterMessage();
      }
    } catch (e) {
      this.removeTypingIndicator();
      this.addMessageToChat('Could not regenerate response.', 'bot', true);
    }
  }

  showTypingIndicator() {
    this.removeTypingIndicator();
    if (!this.chatContainer) return;

    const indicator = document.createElement('div');
    indicator.className = 'typing-indicator flex justify-start';
    indicator.innerHTML = `
        <div class="bg-gray-700 text-white rounded-lg p-3 max-w-lg flex items-center space-x-2">
            <span>Thinking</span>
            <div class="flex space-x-1">
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce"></div>
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-delay: 0.2s"></div>
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-delay: 0.4s"></div>
            </div>
        </div>`;
    this.chatContainer.appendChild(indicator);
    this.chatContainer.scrollTo({ top: this.chatContainer.scrollHeight, behavior: 'smooth' });
  }

  removeTypingIndicator() {
    this.chatContainer?.querySelectorAll('.typing-indicator').forEach(el => el.remove());
  }

  addMessageToChat(text, type, isError = false, shouldScroll = true) {
    if (!this.chatContainer) return;
    this.removeTypingIndicator();

    const messageWrapper = document.createElement('div');
    messageWrapper.className = `flex ${type === 'user' ? 'justify-end' : 'justify-start'}`;

    const messageContent = document.createElement('div');
    messageContent.className = `${type === 'user' ? 'bg-green-200 text-gray-900' : 'bg-gray-700 text-white'} rounded-lg p-3 pt-5 max-w-lg relative group ${isError ? 'border-red-500 border' : ''}`;

    const textContainer = document.createElement('div');
    textContainer.className = 'message-text';
    this.renderMessageText(text, textContainer);
    messageContent.appendChild(textContainer);

    const timestamp = document.createElement('p');
    timestamp.className = `text-xs ${type === 'user' ? 'text-gray-500' : 'text-gray-400'} text-right mt-1`;
    timestamp.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    messageContent.appendChild(timestamp);

    const actionsContainer = this.createMessageActions(type, textContainer);
    messageContent.appendChild(actionsContainer);

    messageWrapper.appendChild(messageContent);
    this.chatContainer.appendChild(messageWrapper);

    if (shouldScroll) {
        this.chatContainer.scrollTo({ top: this.chatContainer.scrollHeight, behavior: 'smooth' });
    }
  }

  makeIconBtn(icon, title) {
      const btn = document.createElement('button');
      btn.className = 'text-gray-300 hover:text-white p-1';
      btn.title = title;
      btn.innerHTML = `<span class="material-icons" style="font-size:18px;">${icon}</span>`;
      return btn;
  }

  createMessageActions(type, textContainer) {
    const actions = document.createElement('div');
    actions.className = 'message-actions hidden group-hover:flex items-center space-x-2 absolute top-1 right-2 bg-gray-800 bg-opacity-80 rounded px-2 py-0.5 z-10';

    const copyBtn = this.makeIconBtn('content_copy', 'Copy');
    copyBtn.addEventListener('click', () => this.copyToClipboard(textContainer.textContent || ''));
    actions.appendChild(copyBtn);

    if (type === 'bot') {
        const regenBtn = this.makeIconBtn('autorenew', 'Regenerate');
        regenBtn.addEventListener('click', () => {
            const userMessages = Array.from(this.chatContainer.querySelectorAll('.message-text'));
            const lastUserMessage = userMessages[userMessages.length - 1]?.textContent || '';
            this.regenerateResponse(lastUserMessage);
        });
        actions.appendChild(regenBtn);
    } else { // 'user'
        const editBtn = this.makeIconBtn('edit', 'Edit & resend');
        editBtn.addEventListener('click', () => {
            if (this.inputBox) {
                this.inputBox.value = textContainer.textContent || '';
                this.autoGrowInput();
                this.updateSendButtonState();
                this.inputBox.focus();
            }
        });
        actions.appendChild(editBtn);
    }

    return actions;
  }

  renderMessageText(text, container) {
    const codeBlockRegex = /```(\w+)?\n([\s\S]*?)```/g;
    let lastIndex = 0;
    let match;

    while ((match = codeBlockRegex.exec(text)) !== null) {
        const [fullMatch, lang, code] = match;
        const precedingText = text.slice(lastIndex, match.index);
        if (precedingText) container.append(document.createTextNode(precedingText));

        const codeBlockWrapper = document.createElement('div');
        codeBlockWrapper.className = 'relative';

        const pre = document.createElement('pre');
        const codeEl = document.createElement('code');
        if (lang) codeEl.className = `language-${lang}`;
        codeEl.textContent = code.trim();
        pre.appendChild(codeEl);

        const copyBtn = document.createElement('button');
        copyBtn.className = 'copy-code-btn absolute top-2 right-2 text-xs bg-gray-700 text-white rounded px-2 py-1 opacity-80 hover:opacity-100';
        copyBtn.textContent = 'Copy';
        copyBtn.addEventListener('click', () => {
            this.copyToClipboard(code.trim());
            copyBtn.textContent = 'Copied!';
            setTimeout(() => (copyBtn.textContent = 'Copy'), 1500);
        });

        codeBlockWrapper.append(copyBtn, pre);
        container.appendChild(codeBlockWrapper);

        // Highlight if hljs is available
        if (window.hljs) window.hljs.highlightElement(codeEl);

        lastIndex = match.index + fullMatch.length;
    }

    const remainingText = text.slice(lastIndex);
    if (remainingText) container.append(document.createTextNode(remainingText));
  }

  async playAudio(url, visemeUrl) {
    if (!this.ttsAudio) return;
    try {
      this.ttsAudio.src = url;
      this.currentAudio = this.ttsAudio;
      this.updateAvatarStatus('speaking');
      await this.ttsAudio.play();
      this.ttsAudio.onended = () => this.updateAvatarStatus('idle');
    } catch (error) {
      console.warn('Audio playback failed:', error);
      this.updateAvatarStatus('idle');
    }
  }

  async updateSessionAfterMessage() {
    try {
      // Just reload the session list, no need to switch
      const sessions = await this.getAllSessions();
      this.renderSessionsList(sessions);
    } catch (error) {
      console.error('Failed to update sessions after message:', error);
    }
  }

  async suggestTitleAfterReply() {
    if (!this.currentSessionId) return;
    try {
      const response = await fetch(`/api/sessions/${this.currentSessionId}/suggest_title`, { method: 'POST' });
      if (!response.ok) return;
      const { title } = await response.json();
      if (title) {
        await fetch(`/api/sessions/${this.currentSessionId}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title })
        });
        await this.loadSessions();
      }
    } catch (error) {
        console.error('Failed to suggest title:', error);
    }
  }

  async autoTitleIfNeeded(firstPrompt) {
    if (!this.currentSessionId) return;
    try {
      const sessions = await this.getAllSessions();
      const currentSession = sessions.find(s => s.session_id === this.currentSessionId);
      if (!currentSession || (currentSession.title && !/^new chat$/i.test(currentSession.title))) return;

      const newTitle = firstPrompt.trim().slice(0, 48).replace(/\s+/g, ' ');
      if (newTitle) {
        await fetch(`/api/sessions/${this.currentSessionId}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: newTitle })
        });
        await this.loadSessions();
      }
    } catch (error) {
        console.error('Failed to auto-title session:', error);
    }
  }

  // ------- Inputs and helpers -------
  handleModelChange() {
    if (this.modelSelect) localStorage.setItem('zh_model', this.modelSelect.value);
  }

  handleVoiceChange() {
    if (this.voiceSelect) localStorage.setItem('zh_voice', this.voiceSelect.value);
  }

  handleAvatarChange() {
    if (this.avatarSelect) localStorage.setItem('zh_avatar', this.avatarSelect.value);
  }

  async handleFileUpload(e) {
    const file = e?.target?.files?.[0];
    if (!file) return;

    try {
        const formData = new FormData();
        formData.append('file', file);
        const response = await fetch('/api/stt', { method: 'POST', body: formData });
        if (!response.ok) throw new Error(`HTTP error! Status: ${response.status}`);
        const data = await response.json();
        if (data.text && this.inputBox) {
            this.inputBox.value = (this.inputBox.value + ' ' + data.text).trim();
            this.autoGrowInput();
            this.updateSendButtonState();
        }
    } catch (err) {
        this.addMessageToChat('Could not transcribe audio.', 'bot', true);
    } finally {
        if (e.target) e.target.value = ''; // Reset file input
    }
  }

  copyToClipboard(text) {
    navigator.clipboard.writeText(text)
        .then(() => this.toast('Copied to clipboard!'))
        .catch(() => this.toast('Failed to copy.'));
  }

  toast(message) {
    const toastElement = document.createElement('div');
    toastElement.textContent = message;
    toastElement.className = 'fixed bottom-6 right-6 bg-gray-800 text-white px-3 py-2 rounded shadow z-50 opacity-0 transition-opacity duration-300';
    document.body.appendChild(toastElement);

    requestAnimationFrame(() => {
        toastElement.style.opacity = '1';
    });

    setTimeout(() => {
        toastElement.style.opacity = '0';
        toastElement.addEventListener('transitionend', () => toastElement.remove());
    }, 2000);
  }
}

// Custom event to signal when dropdowns are populated
const dropdownsReadyEvent = new Event('dropdownsReady');

// Assuming init.js populates dropdowns and then dispatches the event
// Example modification for init.js:
// ... populating logic ...
// document.dispatchEvent(dropdownsReadyEvent);

document.addEventListener('dropdownsReady', () => {
    const restoreSelections = () => {
        try {
            const modelSelect = document.querySelector('#model-select');
            const voiceSelect = document.querySelector('#voice-select');

            const savedModel = localStorage.getItem('zh_model');
            if (savedModel && modelSelect) modelSelect.value = savedModel;

            const savedVoice = localStorage.getItem('zh_voice');
            if (savedVoice && voiceSelect) voiceSelect.value = savedVoice;
        } catch (error) {
            console.error("Failed to restore selections:", error);
        }
    };
    restoreSelections();
    new ChatUI();
});

// Fallback if the custom event is not dispatched
window.addEventListener('DOMContentLoaded', () => {
    // This will run immediately, but the custom event listener is preferred
    // In a real scenario, you'd ensure init.js fires the event.
    // For now, we simulate the event dispatch for demonstration.
    setTimeout(() => {
        document.dispatchEvent(dropdownsReadyEvent);
    }, 300);
});

