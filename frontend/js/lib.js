/**
 * ALSKINCARE AI — Shared Utilities Library
 * Toast/modal managers, auth helpers, API wrappers, and config constants.
 */

/* ────────────────────────────────────────────────────────────────────────────── */
/* CONFIG & CONSTANTS */
/* ────────────────────────────────────────────────────────────────────────────── */

const CONFIG = {
  // API base URL (auto-detected for production)
  API_URL: window.location.origin,

  // Model confidence threshold for predictions
  LOW_CONFIDENCE_THRESHOLD: 0.4,

  // Skin conditions (must match backend)
  CONDITIONS: ['acne', 'blackheads', 'dark spots', 'dryness', 'normal', 'oily', 'pores', 'wrinkles'],

  // Condition icons (emoji)
  CONDITION_ICONS: {
    'acne': '🔴',
    'blackheads': '⬛',
    'dark spots': '🟤',
    'dryness': '💧',
    'normal': '✨',
    'oily': '💦',
    'pores': '🔵',
    'wrinkles': '〰️'
  },

  // Health score thresholds for color coding
  SCORE_THRESHOLDS: {
    high: 70,      // Green (success)
    medium: 50,    // Orange (warning)
    low: 0         // Red (danger)
  },

  // API timeout (ms)
  API_TIMEOUT: 30000,

  // Cold-start server message timeout (ms)
  COLD_START_TIMEOUT: 5000,

  // Toast auto-dismiss time (ms)
  TOAST_DURATION: 3500
};

/* ────────────────────────────────────────────────────────────────────────────── */
/* TOAST NOTIFICATIONS */
/* ────────────────────────────────────────────────────────────────────────────── */

class ToastManager {
  constructor() {
    this.container = null;
  }

  init() {
    if (this.container) return;
    this.container = document.querySelector('.toast-container');
    if (!this.container) {
      this.container = document.createElement('div');
      this.container.className = 'toast-container';
      document.body.appendChild(this.container);
    }
  }

  show(message, type = 'success', duration = CONFIG.TOAST_DURATION) {
    this.init();

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    this.container.appendChild(toast);

    if (duration > 0) {
      setTimeout(() => {
        toast.classList.add('hide');
        setTimeout(() => toast.remove(), 200);
      }, duration);
    }

    return toast;
  }

  success(message) {
    return this.show(message, 'success');
  }

  error(message) {
    return this.show(message, 'error');
  }

  warning(message) {
    return this.show(message, 'warning');
  }

  clear() {
    this.init();
    this.container.innerHTML = '';
  }
}

const toast = new ToastManager();

/* ────────────────────────────────────────────────────────────────────────────── */
/* MODAL MANAGER */
/* ────────────────────────────────────────────────────────────────────────────── */

class ModalManager {
  constructor() {
    this.currentModal = null;
  }

  create(options = {}) {
    const {
      title = 'Dialog',
      content = '',
      buttons = [
        { label: 'OK', variant: 'primary', onClick: () => this.close() }
      ],
      onClose = null,
      size = 'md' // sm, md, lg
    } = options;

    // Create backdrop
    const backdrop = document.createElement('div');
    backdrop.className = 'modal-backdrop show';

    // Create modal
    const modal = document.createElement('div');
    modal.className = `modal modal-${size}`;

    // Header
    const header = document.createElement('div');
    header.className = 'modal-header';
    header.innerHTML = `
      <h2>${this.escapeHtml(title)}</h2>
      <button class="modal-close" aria-label="Close dialog">&times;</button>
    `;

    // Body
    const body = document.createElement('div');
    body.className = 'modal-body';
    body.innerHTML = content;

    // Footer
    const footer = document.createElement('div');
    footer.className = 'modal-footer';
    buttons.forEach(btn => {
      const button = document.createElement('button');
      button.className = `btn btn-${btn.variant || 'primary'}`;
      button.textContent = btn.label;
      button.onclick = btn.onClick;
      footer.appendChild(button);
    });

    // Assemble
    modal.appendChild(header);
    modal.appendChild(body);
    if (buttons.length > 0) {
      modal.appendChild(footer);
    }
    backdrop.appendChild(modal);

    // Close handlers
    const close = () => {
      backdrop.classList.remove('show');
      setTimeout(() => {
        backdrop.remove();
        this.currentModal = null;
        if (onClose) onClose();
      }, 150);
    };

    header.querySelector('.modal-close').onclick = close;
    backdrop.onclick = (e) => {
      if (e.target === backdrop) close();
    };

    document.body.appendChild(backdrop);
    this.currentModal = { backdrop, modal, close };

    // Focus trap
    this.trapFocus(modal);

    return this.currentModal;
  }

  trapFocus(element) {
    const focusables = element.querySelectorAll(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );

    if (focusables.length === 0) return;

    const firstFocus = focusables[0];
    const lastFocus = focusables[focusables.length - 1];

    element.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab') return;

      if (e.shiftKey) {
        if (document.activeElement === firstFocus) {
          e.preventDefault();
          lastFocus.focus();
        }
      } else {
        if (document.activeElement === lastFocus) {
          e.preventDefault();
          firstFocus.focus();
        }
      }
    });

    firstFocus.focus();
  }

  confirm(message, onConfirm) {
    return this.create({
      title: 'Confirm',
      content: `<p>${this.escapeHtml(message)}</p>`,
      buttons: [
        { label: 'Cancel', variant: 'secondary', onClick: () => this.currentModal.close() },
        { label: 'Confirm', variant: 'primary', onClick: () => {
          this.currentModal.close();
          if (onConfirm) onConfirm();
        }}
      ]
    });
  }

  typeConfirm(message, confirmText, onConfirm) {
    const content = `
      <p>${this.escapeHtml(message)}</p>
      <p style="color: var(--color-text-muted); font-size: 0.875rem; margin-top: var(--space-lg); margin-bottom: var(--space-md);">
        Type <strong>${this.escapeHtml(confirmText)}</strong> to confirm:
      </p>
      <input
        type="text"
        class="input"
        id="confirm-input"
        placeholder="Type confirmation text"
        autocomplete="off"
      />
    `;

    const { modal, close } = this.create({
      title: 'Are you sure?',
      content,
      buttons: [
        { label: 'Cancel', variant: 'secondary', onClick: close },
        { label: 'Delete', variant: 'danger', onClick: () => {
          const input = modal.querySelector('#confirm-input');
          if (input.value === confirmText) {
            close();
            if (onConfirm) onConfirm();
          } else {
            toast.error(`Please type "${confirmText}" to confirm`);
          }
        }}
      ]
    });

    // Auto-focus input
    setTimeout(() => {
      modal.querySelector('#confirm-input')?.focus();
    }, 100);
  }

  close() {
    if (this.currentModal) {
      this.currentModal.close();
    }
  }

  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
}

const modal = new ModalManager();

/* ────────────────────────────────────────────────────────────────────────────── */
/* API WRAPPER WITH ERROR HANDLING */
/* ────────────────────────────────────────────────────────────────────────────── */

class API {
  static async fetch(endpoint, options = {}) {
    const {
      method = 'GET',
      body = null,
      headers = {},
      timeout = CONFIG.API_TIMEOUT,
      requireAuth = false,
      showError = true
    } = options;

    try {
      const fetchOptions = {
        method,
        headers: {
          'Content-Type': 'application/json',
          ...headers
        },
        credentials: 'include', // Include cookies for session auth
        signal: AbortSignal.timeout(timeout)
      };

      if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) {
        const token = await Auth.csrfToken();
        if (!token) throw new Error('Could not verify your session. Please try again.');
        fetchOptions.headers['X-CSRFToken'] = token;
      }
      if (body instanceof FormData) {
        delete fetchOptions.headers['Content-Type'];
        fetchOptions.body = body;
      } else if (body !== null) {
        fetchOptions.body = JSON.stringify(body);
      }

      const response = await fetch(`${CONFIG.API_URL}${endpoint}`, fetchOptions);

      // Handle 401 (unauthorized)
      if (response.status === 401 && requireAuth) {
        window.location.href = '/signin?next=' + encodeURIComponent(window.location.pathname);
        return null;
      }

      const data = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(data?.error || `HTTP ${response.status}: ${response.statusText}`);
      }
      return data;
    } catch (error) {
      const message = this.getErrorMessage(error);
      if (showError) {
        toast.error(message);
      }
      throw error;
    }
  }

  static async get(endpoint, options = {}) {
    return this.fetch(endpoint, { ...options, method: 'GET' });
  }

  static async post(endpoint, body, options = {}) {
    return this.fetch(endpoint, { ...options, method: 'POST', body });
  }

  static async delete(endpoint, options = {}) {
    return this.fetch(endpoint, { ...options, method: 'DELETE' });
  }

  static getErrorMessage(error) {
    if (error.name === 'AbortError') {
      return 'Request timed out. Please try again.';
    }
    if (error.message.includes('Failed to fetch')) {
      return 'Network error. Please check your connection.';
    }
    if (error.message.includes('HTTP 500')) {
      return 'Server error. Please try again later.';
    }
    if (error.message.includes('HTTP 404')) {
      return 'Not found.';
    }
    return error.message || 'An error occurred.';
  }
}

/* ────────────────────────────────────────────────────────────────────────────── */
/* AUTH HELPERS */
/* ────────────────────────────────────────────────────────────────────────────── */

class Auth {
  static async getCurrentUser() {
    try {
      return await API.get('/api/auth/me', { showError: false });
    } catch {
      return null;
    }
  }

  static async logout() {
    try {
      await API.post('/api/auth/logout', {}, { showError: false });
      window.location.href = '/signin';
    } catch {
      toast.error('Could not sign out. Please try again.');
    }
  }

  static requireAuth(redirectTo = '/signin') {
    return Auth.getCurrentUser().then(data => {
      if (!data?.user) {
        window.location.href = `${redirectTo}?next=${encodeURIComponent(window.location.pathname + window.location.search)}`;
        return null;
      }
      return data.user;
    });
  }

  static async csrfToken() {
    try {
      const data = await API.get('/api/auth/csrf', { showError: false });
      return data.csrf_token;
    } catch {
      return null;
    }
  }
}

/* ────────────────────────────────────────────────────────────────────────────── */
/* UI HELPERS */
/* ────────────────────────────────────────────────────────────────────────────── */

class UI {
  // Get color for health score
  static getScoreColor(score) {
    if (score >= CONFIG.SCORE_THRESHOLDS.high) return 'var(--color-success)';
    if (score >= CONFIG.SCORE_THRESHOLDS.medium) return 'var(--color-warning)';
    return 'var(--color-danger)';
  }

  // Get badge variant for health score
  static getScoreBadgeVariant(score) {
    if (score >= CONFIG.SCORE_THRESHOLDS.high) return 'success';
    if (score >= CONFIG.SCORE_THRESHOLDS.medium) return 'warning';
    return 'danger';
  }

  // Format date to readable string
  static formatDate(date) {
    if (typeof date === 'string') {
      date = new Date(date);
    }
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    }).format(date);
  }

  // Format date to short format (e.g., "Nov 4")
  static formatDateShort(date) {
    if (typeof date === 'string') {
      date = new Date(date);
    }
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric'
    }).format(date);
  }

  // Capitalize first letter
  static capitalize(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
  }

  // Create progress ring SVG
  static createProgressRing(percentage, size = 160) {
    const radius = (size - 16) / 2; // 8px stroke width
    const circumference = 2 * Math.PI * radius;
    const offset = circumference - (percentage / 100) * circumference;

    return `
      <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
        <circle class="progress-ring-circle progress-ring-bg" cx="${size / 2}" cy="${size / 2}" r="${radius}"></circle>
        <circle class="progress-ring-circle progress-ring-fill" cx="${size / 2}" cy="${size / 2}" r="${radius}" style="stroke-dashoffset: ${offset}"></circle>
      </svg>
    `;
  }

  // Show loading overlay with progress steps
  static showLoadingOverlay(steps = ['Uploading', 'Analyzing', 'Building your routine']) {
    let overlay = document.getElementById('loading-overlay');
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.id = 'loading-overlay';
      overlay.className = 'modal-backdrop show';
      overlay.style.zIndex = 'var(--z-modal)';
      document.body.appendChild(overlay);
    }

    overlay.innerHTML = `
      <div style="text-align: center; color: var(--color-text-primary);">
        <div class="spinner spinner-lg" style="margin-bottom: var(--space-2xl);"></div>
        <div style="max-width: 400px;">
          ${steps.map((step, i) => `
            <div style="margin-bottom: var(--space-md); font-size: 0.95rem;">
              <span class="step-indicator" style="display: inline-block; width: 24px; height: 24px; border-radius: 50%; background: var(--color-border); color: var(--color-text-primary); font-weight: 600; margin-right: var(--space-sm); font-size: 0.75rem; display: flex; align-items: center; justify-content: center;" data-step="${i + 1}">
                ${i === 0 ? '⏳' : '○'}
              </span>
              <span>${step}</span>
            </div>
          `).join('')}
        </div>
      </div>
    `;

    return overlay;
  }

  static hideLoadingOverlay() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
      overlay.classList.remove('show');
      setTimeout(() => overlay.remove(), 150);
    }
  }

  static updateLoadingStep(stepIndex) {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
      const indicators = overlay.querySelectorAll('[data-step]');
      indicators.forEach((ind, i) => {
        if (i < stepIndex) {
          ind.textContent = '✓';
          ind.style.background = 'var(--color-success)';
        } else if (i === stepIndex) {
          ind.innerHTML = '<div class="spinner spinner-sm"></div>';
          ind.style.background = 'transparent';
        } else {
          ind.textContent = '○';
          ind.style.background = 'var(--color-border)';
        }
      });
    }
  }

  // Set active tab
  static setActiveTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    document.querySelectorAll('.tab-content').forEach(content => {
      content.classList.toggle('active', content.id === `${tabName}-content`);
    });
  }

  // Toggle mobile tab bar active state
  static setActiveTabBarItem(itemName) {
    document.querySelectorAll('.tab-bar-item').forEach(item => {
      item.classList.toggle('active', item.dataset.tab === itemName);
    });
  }
}

/* ────────────────────────────────────────────────────────────────────────────── */
/* FORM VALIDATION */
/* ────────────────────────────────────────────────────────────────────────────── */

class Validator {
  static email(value) {
    const re = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return re.test(value);
  }

  static password(value) {
    // At least 8 chars, 1 uppercase, 1 lowercase, 1 number
    return value.length >= 8 &&
           /[A-Z]/.test(value) &&
           /[a-z]/.test(value) &&
           /[0-9]/.test(value);
  }

  static passwordStrength(value) {
    let strength = 0;
    if (value.length >= 8) strength++;
    if (/[a-z]/.test(value) && /[A-Z]/.test(value)) strength++;
    if (/[0-9]/.test(value)) strength++;
    if (/[^A-Za-z0-9]/.test(value)) strength++;
    return strength; // 0-4
  }

  static getPasswordStrengthLabel(strength) {
    const labels = ['Weak', 'Fair', 'Good', 'Strong'];
    return labels[Math.max(0, strength - 1)] || 'Weak';
  }

  static getPasswordStrengthColor(strength) {
    const colors = [
      'var(--color-danger)',
      'var(--color-warning)',
      'var(--color-info)',
      'var(--color-success)'
    ];
    return colors[Math.max(0, strength - 1)] || 'var(--color-danger)';
  }

  static required(value) {
    return value && value.trim().length > 0;
  }

  static minLength(value, min) {
    return value.length >= min;
  }

  static maxLength(value, max) {
    return value.length <= max;
  }
}

/* ────────────────────────────────────────────────────────────────────────────── */
/* EXPORT */
/* ────────────────────────────────────────────────────────────────────────────── */

// Make utilities globally available
window.CONFIG = CONFIG;
window.toast = toast;
window.modal = modal;
window.API = API;
window.Auth = Auth;
window.UI = UI;
window.Validator = Validator;


const siteMenuButton = document.getElementById('hamburger');
const siteNav = document.getElementById('siteNav');
if (siteMenuButton && siteNav) {
  const setMenuOpen = open => {
    siteNav.classList.toggle('is-open', open);
    siteMenuButton.classList.toggle('open', open);
    siteMenuButton.setAttribute('aria-expanded', String(open));
  };
  siteMenuButton.addEventListener('click', () => setMenuOpen(!siteNav.classList.contains('is-open')));
  document.addEventListener('click', event => {
    if (!siteMenuButton.contains(event.target) && (!siteNav.contains(event.target) || event.target.closest('a'))) {
      setMenuOpen(false);
    }
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && siteNav.classList.contains('is-open')) {
      setMenuOpen(false);
      siteMenuButton.focus();
    }
  });
}
