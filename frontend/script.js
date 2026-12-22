(() => {
  "use strict";

  // Automatically work both when served by FastAPI (http://localhost:8000)
  // and when opened directly via file://.
  const API_BASE =
    window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  const state = {
    documents: [],
    selectedDocIds: new Set(),
    history: [], // [{ role: "user" | "assistant", content: string }]
    isSending: false,
    isUploading: false,
    docPollTimerId: null,
    pendingDeleteDoc: null,
    conversationId: null,
    conversations: [],
    activeView: "chat",
    user: null,
    authMode: "login",
    pendingEmail: "",
    resetToken: "",
    resendTimerId: null,
    dashboardStarted: false,
  };

  // DOM references
  const els = {
    authView: document.getElementById("authView"),
    authPanel: document.getElementById("authPanel"),
    appShell: document.getElementById("appShell"),
    accountName: document.getElementById("accountName"),
    accountEmail: document.getElementById("accountEmail"),
    profileAvatar: document.getElementById("profileAvatar"),
    settingsName: document.getElementById("settingsName"),
    settingsEmail: document.getElementById("settingsEmail"),
    logoutBtn: document.getElementById("logoutBtn"),
    historyList: document.getElementById("historyList"),
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    openSidebarBtn: document.getElementById("openSidebarBtn"),
    closeSidebarBtn: document.getElementById("closeSidebarBtn"),
    collapseSidebarBtn: document.getElementById("collapseSidebarBtn"),
    chatNavBtn: document.getElementById("chatNavBtn"),
    documentsNavBtn: document.getElementById("documentsNavBtn"),
    settingsNavBtn: document.getElementById("settingsNavBtn"),
    workspaceTitle: document.getElementById("workspaceTitle"),
    chatView: document.getElementById("chatView"),
    documentsView: document.getElementById("documentsView"),
    settingsView: document.getElementById("settingsView"),
    dropZone: document.getElementById("dropZone"),
    fileInput: document.getElementById("fileInput"),
    uploadProgress: document.getElementById("uploadProgress"),
    uploadProgressText: document.getElementById("uploadProgressText"),
    docCountBadge: document.getElementById("docCountBadge"),
    selectAllBtn: document.getElementById("selectAllBtn"),
    refreshDocsBtn: document.getElementById("refreshDocsBtn"),
    filterHint: document.getElementById("filterHint"),
    documentsList: document.getElementById("documentsList"),
    scopeLabel: document.getElementById("scopeLabel"),
    clearChatBtn: document.getElementById("clearChatBtn"),
    chatMessages: document.getElementById("chatMessages"),
    emptyState: document.getElementById("emptyState"),
    chatForm: document.getElementById("chatForm"),
    attachPdfBtn: document.getElementById("attachPdfBtn"),
    questionInput: document.getElementById("questionInput"),
    sendBtn: document.getElementById("sendBtn"),
    toastContainer: document.getElementById("toastContainer"),
    deleteModal: document.getElementById("deleteModal"),
    deleteModalMessage: document.getElementById("deleteModalMessage"),
    cancelDeleteBtn: document.getElementById("cancelDeleteBtn"),
    confirmDeleteBtn: document.getElementById("confirmDeleteBtn"),
  };

  // Utility helpers
  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const val = bytes / Math.pow(1024, idx);
    return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
  }

  function showToast(message, type = "info", durationMs = 4800) {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.25s ease";
      setTimeout(() => toast.remove(), 260);
    }, durationMs);
  }

  function toggleSidebar(open) {
    const mobile = window.matchMedia("(max-width: 900px)").matches;
    els.sidebar.classList.toggle("open", open);
    els.sidebarBackdrop.classList.toggle("visible", open);
    els.sidebar.setAttribute("aria-hidden", String(mobile && !open));
    els.sidebar.inert = mobile && !open;
    els.openSidebarBtn.setAttribute("aria-expanded", String(mobile && open));
    els.sidebarBackdrop.setAttribute("aria-hidden", String(!mobile || !open));
  }

  function setActiveView(view) {
    const activeConversation = state.conversations.find(
      (conversation) => conversation.conversation_id === state.conversationId
    );
    const views = {
      chat: els.chatView,
      documents: els.documentsView,
      settings: els.settingsView,
    };
    const navigation = {
      chat: els.chatNavBtn,
      documents: els.documentsNavBtn,
      settings: els.settingsNavBtn,
    };
    const titles = {
      chat: activeConversation ? activeConversation.title || "Conversation" : "New chat",
      documents: "My Documents",
      settings: "Settings",
    };

    state.activeView = view;
    for (const [viewName, element] of Object.entries(views)) {
      element.classList.toggle("hidden", viewName !== view);
      navigation[viewName].classList.toggle("active", viewName === view);
      if (viewName === view) {
        navigation[viewName].setAttribute("aria-current", "page");
      } else {
        navigation[viewName].removeAttribute("aria-current");
      }
    }

    els.workspaceTitle.textContent = titles[view];
    els.scopeLabel.classList.toggle("hidden", view !== "chat");
    toggleSidebar(false);
    if (view === "documents") loadDocuments();
  }

  function autoResizeInput() {
    els.questionInput.style.height = "auto";
    els.questionInput.style.height = `${Math.min(els.questionInput.scrollHeight, 160)}px`;
  }

  function scrollToBottom() {
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  // Hide source-only output, then render the answer as lightweight Markdown.
  function renderSafeMarkdown(rawText) {
    const answer = String(rawText == null ? "" : rawText)
      .replace(
        /(?:^|\n)\s*(?:#{1,6}\s*)?(?:sources|references)\s*(?::[\s\S]*|\r?\n[\s\S]*|$)/i,
        ""
      )
      .replace(/\s*\[[^\[\]\n]+,\s*p\.\s*\d+(?:\s*[-–]\s*\d+)?\]/gi, "")
      .replace(/^[ \t]*[-*•][ \t]*$/gm, "")
      .replace(/^[ \t]*\d+\.[ \t]*$/gm, "");
    const escaped = escapeHtml(answer);

    const formatInline = (line) =>
      line
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");

    const lines = escaped.split("\n");
    const html = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeLists();
        continue;
      }

      const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
      if (headingMatch) {
        closeLists();
        const level = Math.min(headingMatch[1].length + 1, 4);
        html.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      const ulMatch = line.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) {
          html.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          html.push("<ul>");
          inUl = true;
        }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = line.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inUl) {
          html.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          html.push("<ol>");
          inOl = true;
        }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      html.push(`<p>${formatInline(line)}</p>`);
    }

    closeLists();
    return html.join("");
  }

  // API Helpers (supports optional request timeout via AbortController)
  async function apiFetch(path, options = {}, timeoutMs = 0) {
    let controller = null;
    let timerId = null;
    const fetchOptions = { ...options };

    if (timeoutMs > 0 && typeof AbortController !== "undefined") {
      controller = new AbortController();
      fetchOptions.signal = controller.signal;
      timerId = setTimeout(() => controller.abort(), timeoutMs);
    }

    let response;
    try {
      response = await fetch(`${API_BASE}${path}`, fetchOptions);
    } catch (networkErr) {
      if (networkErr && networkErr.name === "AbortError") {
        const err = new Error(`Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`);
        err.status = 504;
        err.isTimeout = true;
        throw err;
      }
      throw networkErr;
    } finally {
      if (timerId) clearTimeout(timerId);
    }

    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await response.json()
      : await response.text();

    if (!response.ok) {
      const detail =
        payload && typeof payload === "object"
          ? formatErrorDetail(payload.detail || payload.message || payload)
          : formatNonJsonError(response.status, response.statusText, contentType, payload);
      const err = new Error(detail);
      err.status = response.status;
      if (response.status === 401 && !path.startsWith("/api/auth/")) {
        showAuthView("login", "Your session expired. Please log in again.");
      }
      throw err;
    }
    return payload;
  }

  function formatNonJsonError(status, statusText, contentType, payload) {
    const text = String(payload || "").trim();
    const isHtml =
      contentType.toLowerCase().includes("text/html") ||
      /^<!doctype\s+html/i.test(text) ||
      /^<html[\s>]/i.test(text);

    if (status === 502 || status === 503 || status === 504) {
      return `Server is temporarily unavailable (HTTP ${status}). It may be waking up or restarting — please try again in a moment.`;
    }
    if (isHtml || !text) {
      const label = statusText ? ` ${statusText}` : "";
      return `Server returned an unexpected error (HTTP ${status}${label}).`;
    }
    return text.length > 300 ? `${text.slice(0, 297)}...` : text;
  }

  function formatErrorDetail(detail) {
    if (Array.isArray(detail)) {
      const messages = detail.map((item) => {
        const location = Array.isArray(item.loc)
          ? item.loc.filter((part) => part !== "body").join(".")
          : "";
        return location ? `${location}: ${item.msg}` : item.msg;
      });
      return messages.filter(Boolean).join(" ");
    }
    if (detail && typeof detail === "object") {
      return detail.message || "The request was invalid.";
    }
    return String(detail || "The request could not be completed.");
  }

  function authMessage(message, type = "info") {
    if (!message) return "";
    return `<div class="auth-message ${type}" role="status">${escapeHtml(message)}</div>`;
  }

  function passwordField(id, label, autocomplete, value = "") {
    const newPasswordRules =
      autocomplete === "new-password"
        ? 'minlength="10" maxlength="72" pattern="(?=.*[a-z])(?=.*[A-Z])(?=.*[0-9])(?=.*[^A-Za-z0-9]).{10,72}" title="Use 10-72 characters with uppercase, lowercase, a number, and a special character."'
        : 'maxlength="72"';
    return `
      <label class="auth-label" for="${id}">${label}</label>
      <div class="password-control">
        <input id="${id}" name="${id}" type="password" autocomplete="${autocomplete}" value="${escapeHtml(value)}" ${newPasswordRules} required />
        <button class="password-toggle" type="button" data-toggle-password="${id}" aria-label="Show ${label.toLowerCase()}">Show</button>
      </div>`;
  }

  function startResendCountdown() {
    if (state.resendTimerId) clearInterval(state.resendTimerId);
    let remaining = 30;
    const button = document.getElementById("authResend");
    const label = document.getElementById("resendCountdown");
    if (!button || !label) return;
    button.disabled = true;
    label.textContent = `Resend code in ${remaining}s`;
    state.resendTimerId = setInterval(() => {
      remaining -= 1;
      if (!document.getElementById("authResend")) {
        clearInterval(state.resendTimerId);
        state.resendTimerId = null;
        return;
      }
      if (remaining <= 0) {
        clearInterval(state.resendTimerId);
        state.resendTimerId = null;
        button.disabled = false;
        label.textContent = "";
      } else {
        label.textContent = `Resend code in ${remaining}s`;
      }
    }, 1000);
  }

  function showAuthView(mode = "login", message = "", messageType = "info") {
    state.authMode = mode;
    els.authView.classList.remove("hidden");
    els.appShell.classList.add("hidden");
    if (state.dashboardStarted) {
      if (state.docPollTimerId) clearInterval(state.docPollTimerId);
      state.docPollTimerId = null;
    }
    state.dashboardStarted = false;
    state.documents = [];
    state.selectedDocIds.clear();
    state.history = [];
    state.conversationId = null;
    state.conversations = [];
    renderDocuments();
    els.chatMessages.querySelectorAll(".message-row").forEach((row) => row.remove());
    els.emptyState.classList.remove("hidden");
    if (state.resendTimerId) {
      clearInterval(state.resendTimerId);
      state.resendTimerId = null;
    }

    let title = "Welcome back";
    let intro = "Sign in to continue to your secure PDF workspace.";
    let form = "";
    let footer = "";

    if (mode === "login") {
      form = `
        <form id="loginForm" class="auth-form">
          <label class="auth-label" for="loginEmail">Email address</label>
          <input id="loginEmail" name="email" type="email" autocomplete="email" required maxlength="254" />
          ${passwordField("loginPassword", "Password", "current-password")}
          <button class="auth-submit" type="submit">Sign in</button>
        </form>
        <div class="auth-links"><button type="button" class="auth-link" data-auth-mode="forgot">Forgot password?</button></div>`;
      footer = `New to KnowPDF? <button type="button" class="auth-link" data-auth-mode="register">Create an account</button>`;
    } else if (mode === "register") {
      title = "Create your account";
      intro = "Set up your account. We’ll email you a code to verify your address.";
      form = `
        <form id="registerForm" class="auth-form">
          <label class="auth-label" for="registerName">Full name</label>
          <input id="registerName" name="name" type="text" autocomplete="name" required minlength="1" maxlength="100" />
          <label class="auth-label" for="registerEmail">Email address</label>
          <input id="registerEmail" name="email" type="email" autocomplete="email" required maxlength="254" />
          ${passwordField("registerPassword", "Password", "new-password")}
          <p class="password-hint">At least 10 characters, including uppercase, lowercase, a number, and a symbol.</p>
          <button class="auth-submit" type="submit">Create account</button>
        </form>`;
      footer = `Already have an account? <button type="button" class="auth-link" data-auth-mode="login">Sign in</button>`;
    } else if (mode === "verify-email" || mode === "verify-reset") {
      const registering = mode === "verify-email";
      title = registering ? "Verify your email" : "Check your inbox";
      intro = `Enter the 6-digit code sent to <strong>${escapeHtml(state.pendingEmail)}</strong>. It expires in 5 minutes.`;
      form = `
        <form id="verifyOtpForm" class="auth-form" data-purpose="${registering ? "register" : "password_reset"}">
          <label class="auth-label" for="otpCode">Verification code</label>
          <input id="otpCode" name="code" class="otp-input" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9]{6}" minlength="6" maxlength="6" required />
          <button class="auth-submit" type="submit">${registering ? "Verify email" : "Verify code"}</button>
        </form>
        <div class="resend-row">
          <button id="authResend" class="auth-link" type="button">Resend code</button>
          <span id="resendCountdown" class="resend-countdown"></span>
        </div>`;
      footer = `<button type="button" class="auth-link" data-auth-mode="${registering ? "register" : "forgot"}">Use a different email</button>`;
    } else if (mode === "forgot") {
      title = "Reset your password";
      intro = "Enter your account email and we’ll send a one-time verification code.";
      form = `
        <form id="forgotForm" class="auth-form">
          <label class="auth-label" for="forgotEmail">Email address</label>
          <input id="forgotEmail" name="email" type="email" autocomplete="email" value="${escapeHtml(state.pendingEmail)}" required maxlength="254" />
          <button class="auth-submit" type="submit">Send verification code</button>
        </form>`;
      footer = `<button type="button" class="auth-link" data-auth-mode="login">Back to sign in</button>`;
    } else if (mode === "reset") {
      title = "Choose a new password";
      intro = "Create a strong password for your account.";
      form = `
        <form id="resetForm" class="auth-form">
          ${passwordField("newPassword", "New password", "new-password")}
          ${passwordField("confirmPassword", "Confirm new password", "new-password")}
          <p class="password-hint">At least 10 characters, including uppercase, lowercase, a number, and a symbol.</p>
          <button class="auth-submit" type="submit">Update password</button>
        </form>`;
    }

    els.authPanel.innerHTML = `
      <div class="auth-card-heading">
        <span class="auth-mobile-brand"><span class="auth-brand-mark">KP</span> KnowPDF</span>
        <h2 id="authTitle">${title}</h2>
        <p>${intro}</p>
      </div>
      ${authMessage(message, messageType)}
      ${form}
      <div class="auth-footer">${footer}</div>`;
    if (mode === "verify-email" || mode === "verify-reset") startResendCountdown();
  }

  async function submitAuthForm(form) {
    const values = Object.fromEntries(new FormData(form).entries());
    const submit = form.querySelector('button[type="submit"]');
    submit.disabled = true;
    try {
      if (form.id === "loginForm") {
        const result = await apiFetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: values.email,
            password: values.loginPassword,
          }),
        });
        showDashboard(result.user);
      } else if (form.id === "registerForm") {
        await apiFetch("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: values.name,
            email: values.email,
            password: values.registerPassword,
          }),
        });
        state.pendingEmail = values.email.trim().toLowerCase();
        showAuthView("verify-email", "A verification code has been sent to your email.", "success");
      } else if (form.id === "verifyOtpForm") {
        const endpoint =
          form.dataset.purpose === "register"
            ? "/api/auth/verify-email"
            : "/api/auth/verify-password-otp";
        const result = await apiFetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: state.pendingEmail, code: values.code }),
        });
        if (form.dataset.purpose === "register") {
          showAuthView("login", result.message, "success");
        } else {
          state.resetToken = result.reset_token;
          showAuthView("reset");
        }
      } else if (form.id === "forgotForm") {
        state.pendingEmail = values.email.trim().toLowerCase();
        await apiFetch("/api/auth/forgot-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: state.pendingEmail }),
        });
        showAuthView("verify-reset", "If a verified account exists, a code has been sent.", "success");
      } else if (form.id === "resetForm") {
        const result = await apiFetch("/api/auth/reset-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            reset_token: state.resetToken,
            password: values.newPassword,
            confirm_password: values.confirmPassword,
          }),
        });
        state.resetToken = "";
        showAuthView("login", result.message, "success");
      }
    } catch (err) {
      if (
        form.id === "registerForm" &&
        err.status === 503 &&
        err.message.includes("Email delivery")
      ) {
        state.pendingEmail = values.email.trim().toLowerCase();
        showAuthView("verify-email", err.message, "error");
      } else if (
        form.id === "registerForm" &&
        err.status === 409 &&
        err.message.toLowerCase().includes("pending")
      ) {
        state.pendingEmail = values.email.trim().toLowerCase();
        showAuthView("verify-email", err.message, "error");
      } else {
        showAuthView(state.authMode, err.message || "Unable to complete that request.", "error");
      }
    } finally {
      if (submit && submit.isConnected) submit.disabled = false;
    }
  }

  async function resendAuthOtp() {
    const button = document.getElementById("authResend");
    if (!button || button.disabled) return;
    button.disabled = true;
    try {
      const purpose = state.authMode === "verify-email" ? "register" : "password_reset";
      const result = await apiFetch("/api/auth/resend-otp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: state.pendingEmail, purpose }),
      });
      showAuthView(state.authMode, result.message, "success");
    } catch (err) {
      showAuthView(state.authMode, err.message || "Unable to resend the code.", "error");
    }
  }

  function showDashboard(user) {
    if (state.resendTimerId) clearInterval(state.resendTimerId);
    els.authView.classList.add("hidden");
    els.appShell.classList.remove("hidden");
    state.user = user || {};
    const name = state.user.name || "Your account";
    const email = state.user.email || "";
    const initials = name
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((part) => part[0].toUpperCase())
      .join("");
    els.accountName.textContent = name;
    els.accountEmail.textContent = email;
    els.profileAvatar.textContent = initials || "U";
    els.settingsName.textContent = name;
    els.settingsEmail.textContent = email || "Not available";
    setActiveView("chat");
    if (state.dashboardStarted) return;
    state.dashboardStarted = true;
    bindEvents();
    loadDocuments();
    loadChatHistory();
  }

  // Scope label updater
  function updateScopeLabel() {
    const completedDocs = state.documents.filter((d) => d.status === "completed");
    if (completedDocs.length === 0) {
      els.scopeLabel.textContent = "Add a PDF in My Documents to get started";
      return;
    }

    const activeSelected = [...state.selectedDocIds].filter((id) =>
      completedDocs.some((d) => d.document_id === id)
    );
    if (activeSelected.length > 0) {
      els.scopeLabel.textContent = `Using ${activeSelected.length} selected document${activeSelected.length > 1 ? "s" : ""}`;
    } else {
      els.scopeLabel.textContent = `Using all ${completedDocs.length} document${completedDocs.length > 1 ? "s" : ""}`;
    }
  }

  // Documents Rendering
  function renderDocuments() {
    const documentCount = state.documents.length;
    els.docCountBadge.textContent = `${documentCount} document${documentCount === 1 ? "" : "s"}`;

    const hasCompleted = state.documents.some((d) => d.status === "completed");
    els.filterHint.classList.toggle("hidden", !hasCompleted);
    els.selectAllBtn.classList.toggle("hidden", state.selectedDocIds.size === 0);

    // Prune stale selections
    const validIds = new Set(state.documents.map((d) => d.document_id));
    for (const id of [...state.selectedDocIds]) {
      if (!validIds.has(id)) state.selectedDocIds.delete(id);
    }

    updateScopeLabel();

    if (state.documents.length === 0) {
      els.documentsList.innerHTML = `
        <div class="docs-empty">
          <p>No PDFs uploaded yet.</p>
          <span>Upload one or more text-based PDFs above to start asking questions.</span>
        </div>`;
      return;
    }

    els.documentsList.innerHTML = "";

    for (const doc of state.documents) {
      const card = document.createElement("div");
      const isCompleted = doc.status === "completed";
      const isSelected = state.selectedDocIds.has(doc.document_id);
      card.className = `doc-item${isSelected ? " selected" : ""}`;

      let statusLabel = "Indexed";
      let statusVariant = "ok";
      if (doc.status === "processing") {
        statusLabel = "Processing";
        statusVariant = "neutral";
      } else if (doc.status === "ocr_required") {
        statusLabel = "OCR Required";
        statusVariant = "warn";
      } else if (doc.status === "failed") {
        statusLabel = "Failed";
        statusVariant = "error";
      }

      const pagesText = `${doc.page_count || 0} pg${doc.page_count === 1 ? "" : "s"}`;
      const sizeText = formatBytes(doc.file_size_bytes);

      let noteHtml = "";
      if (doc.status === "ocr_required" && doc.message) {
        noteHtml = `<p class="doc-note ocr">${escapeHtml(doc.message)}</p>`;
      } else if (doc.status === "failed" && (doc.error_message || doc.message)) {
        noteHtml = `<p class="doc-note error">${escapeHtml(doc.error_message || doc.message)}</p>`;
      } else if (doc.status === "processing" && doc.message) {
        noteHtml = `<p class="doc-note ocr">${escapeHtml(doc.message)}</p>`;
      } else if (doc.pages_without_text && doc.pages_without_text.length > 0) {
        noteHtml = `<p class="doc-note ocr">${doc.pages_without_text.length} page(s) had no extractable text (may be scanned images).</p>`;
      }

      card.innerHTML = `
        <div class="doc-top">
          ${
            isCompleted
              ? `<input type="checkbox" class="doc-checkbox" data-id="${escapeHtml(doc.document_id)}" ${isSelected ? "checked" : ""} title="Limit search to this document" />`
              : ""
          }
          <div class="doc-title-wrap">
            <p class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</p>
            <div class="doc-meta">
              <span class="status-pill status-${statusVariant}">${statusLabel}</span>
              <span>${pagesText}</span>
              <span>&middot;</span>
              <span>${sizeText}</span>
            </div>
          </div>
          <button type="button" class="delete-btn" data-delete-id="${escapeHtml(doc.document_id)}" title="Delete document" aria-label="Delete ${escapeHtml(doc.filename)}">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="3 6 5 6 21 6"></polyline>
              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
              <path d="M10 11v6"></path>
              <path d="M14 11v6"></path>
              <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"></path>
            </svg>
          </button>
        </div>
        ${noteHtml}
      `;

      const checkbox = card.querySelector(".doc-checkbox");
      if (checkbox) {
        checkbox.addEventListener("change", (e) => {
          if (e.target.checked) {
            state.selectedDocIds.add(doc.document_id);
          } else {
            state.selectedDocIds.delete(doc.document_id);
          }
          renderDocuments();
        });
      }

      const deleteBtn = card.querySelector(".delete-btn");
      if (deleteBtn) {
        deleteBtn.addEventListener("click", () => openDeleteModal(doc));
      }

      els.documentsList.appendChild(card);
    }
  }

  function syncDocumentPolling() {
    const hasProcessing = state.documents.some((d) => d.status === "processing");
    if (hasProcessing && !state.docPollTimerId) {
      state.docPollTimerId = setInterval(() => {
        if (document.visibilityState === "visible") {
          loadDocuments();
        }
      }, 3000);
    } else if (!hasProcessing && state.docPollTimerId) {
      clearInterval(state.docPollTimerId);
      state.docPollTimerId = null;
    }
  }

  async function loadDocuments() {
    try {
      const prevStatuses = new Map(
        state.documents.map((d) => [d.document_id, d.status])
      );
      const data = await apiFetch("/api/documents", {}, 20000);
      const nextDocs = Array.isArray(data.documents) ? data.documents : [];

      for (const doc of nextDocs) {
        const prev = prevStatuses.get(doc.document_id);
        if (prev === "processing" && doc.status !== "processing") {
          if (doc.status === "completed") {
            showToast(
              `Finished indexing "${doc.filename}".`,
              "success"
            );
          } else if (doc.status === "ocr_required") {
            showToast(
              doc.message || `"${doc.filename}" had no extractable text.`,
              "warning",
              7500
            );
          } else if (doc.status === "failed") {
            showToast(
              doc.error_message || doc.message || `Failed to process "${doc.filename}".`,
              "error",
              6500
            );
          }
        }
      }

      state.documents = nextDocs;
      renderDocuments();
      syncDocumentPolling();
    } catch (err) {
      showToast(`Unable to load documents: ${err.message}`, "error");
    }
  }

  // Delete Modal
  function openDeleteModal(doc) {
    state.pendingDeleteDoc = doc;
    els.deleteModalMessage.textContent = `Permanently remove "${doc.filename}" from your library?`;
    els.deleteModal.classList.remove("hidden");
  }

  function closeDeleteModal() {
    state.pendingDeleteDoc = null;
    els.deleteModal.classList.add("hidden");
  }

  async function confirmDelete() {
    const doc = state.pendingDeleteDoc;
    if (!doc) return;
    els.confirmDeleteBtn.disabled = true;

    try {
      const res = await apiFetch(`/api/documents/${encodeURIComponent(doc.document_id)}`, {
        method: "DELETE",
      });
      state.selectedDocIds.delete(doc.document_id);
      showToast(res.message || `Deleted "${doc.filename}".`, "success");
      closeDeleteModal();
      await loadDocuments();
    } catch (err) {
      showToast(`Failed to delete document: ${err.message}`, "error");
    } finally {
      els.confirmDeleteBtn.disabled = false;
    }
  }

  // File Upload
  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0 || state.isUploading) return;

    const validPdfs = [];
    for (const file of files) {
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        showToast(`Skipped "${file.name}": only .pdf files are allowed.`, "warning");
      } else {
        validPdfs.push(file);
      }
    }
    if (validPdfs.length === 0) return;

    const formData = new FormData();
    validPdfs.forEach((file) => formData.append("files", file));

    state.isUploading = true;
    els.uploadProgress.classList.remove("hidden");
    els.uploadProgressText.textContent =
      validPdfs.length === 1
        ? `Indexing "${validPdfs[0].name}"...`
        : `Indexing ${validPdfs.length} PDF files...`;

    try {
      const result = await apiFetch("/api/documents", {
        method: "POST",
        body: formData,
      });

      for (const item of result.results || []) {
        if (item.success && item.document && item.document.status === "processing") {
          showToast(
            item.document.message ||
              `Processing "${item.filename}" in the background...`,
            "info",
            6500
          );
        } else if (item.success) {
          showToast(
            `Added "${item.filename}" to your library.`,
            "success"
          );
        } else if (item.document && item.document.ocr_required) {
          showToast(item.error || `"${item.filename}" requires OCR.`, "warning", 7500);
        } else {
          showToast(item.error || `Failed to upload "${item.filename}".`, "error", 6500);
        }
      }

      await loadDocuments();
    } catch (err) {
      showToast(`Upload failed: ${err.message}`, "error", 6500);
    } finally {
      state.isUploading = false;
      els.uploadProgress.classList.add("hidden");
      els.fileInput.value = "";
    }
  }

  // Chat Rendering
  function hideEmptyState() {
    if (els.emptyState) {
      els.emptyState.classList.add("hidden");
    }
  }

  function appendUserMessage(text) {
    hideEmptyState();
    const row = document.createElement("div");
    row.className = "message-row user";
    row.innerHTML = `
      <div class="message-content">
        <div class="bubble user">${escapeHtml(text).replace(/\n/g, "<br>")}</div>
      </div>
    `;
    els.chatMessages.appendChild(row);
    scrollToBottom();
  }

  function appendTypingIndicator() {
    hideEmptyState();
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.id = "typingIndicator";
    row.innerHTML = `
      <div class="avatar assistant" aria-hidden="true">AI</div>
      <div class="message-content">
        <div class="typing-bubble">
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
          <span class="typing-label">Searching documents &amp; drafting answer...</span>
        </div>
      </div>
    `;
    els.chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendAssistantMessage({ answer, isError = false }) {
    hideEmptyState();
    const row = document.createElement("div");
    row.className = "message-row assistant";

    const content = document.createElement("div");
    content.className = "message-content";

    const bubble = document.createElement("div");
    bubble.className = `bubble assistant${isError ? " error-bubble" : ""}`;
    bubble.innerHTML = isError ? escapeHtml(answer) : renderSafeMarkdown(answer);
    content.appendChild(bubble);

    const avatar = document.createElement("div");
    avatar.className = "avatar assistant";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "AI";

    row.appendChild(avatar);
    row.appendChild(content);
    els.chatMessages.appendChild(row);
    scrollToBottom();
  }

  async function submitQuestion(rawQuestion) {
    const question = (rawQuestion || "").trim();
    if (!question || state.isSending) return;

    state.isSending = true;
    els.sendBtn.disabled = true;
    els.questionInput.value = "";
    autoResizeInput();

    appendUserMessage(question);
    const historyToSend = state.history.slice(-8);
    const typingEl = appendTypingIndicator();

    const completedIds = new Set(
      state.documents.filter((d) => d.status === "completed").map((d) => d.document_id)
    );
    const selectedIds = [...state.selectedDocIds].filter((id) => completedIds.has(id));

    const payload = {
      question,
      history: historyToSend,
    };
    if (state.conversationId) {
      payload.conversation_id = state.conversationId;
    }
    if (selectedIds.length > 0) {
      payload.document_ids = selectedIds;
    }

    try {
      const response = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      typingEl.remove();
      appendAssistantMessage({
        answer: response.answer,
      });

      state.conversationId = response.conversation_id || state.conversationId;
      state.history.push({ role: "user", content: question });
      state.history.push({ role: "assistant", content: response.answer });
      loadChatHistory();
    } catch (err) {
      typingEl.remove();
      if (err.status === 401) return;
      appendAssistantMessage({
        answer: err.message || "An error occurred while answering your question.",
        isError: true,
      });
    } finally {
      state.isSending = false;
      els.sendBtn.disabled = false;
      els.questionInput.focus();
    }
  }

  function clearConversation() {
    state.history = [];
    state.conversationId = null;
    const rows = els.chatMessages.querySelectorAll(".message-row");
    rows.forEach((row) => row.remove());
    els.emptyState.classList.remove("hidden");
    renderChatHistory();
    showToast("New chat started. Your previous chats are saved in Recent chats.", "info", 3200);
  }

  function renderChatHistory() {
    const activeConversation = state.conversations.find(
      (conversation) => conversation.conversation_id === state.conversationId
    );
    if (state.activeView === "chat") {
      els.workspaceTitle.textContent = activeConversation
        ? activeConversation.title || "Conversation"
        : "New chat";
    }

    if (!state.conversations.length) {
      els.historyList.innerHTML = '<p class="history-empty">Your recent chats will appear here.</p>';
      return;
    }

    els.historyList.innerHTML = "";
    for (const conversation of state.conversations) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `history-item${conversation.conversation_id === state.conversationId ? " active" : ""}`;
      button.dataset.conversationId = conversation.conversation_id;

      const title = document.createElement("span");
      title.className = "history-item-title";
      title.textContent = conversation.title || "New conversation";
      const meta = document.createElement("span");
      meta.className = "history-item-meta";
      const updated = conversation.updated_at
        ? new Date(conversation.updated_at).toLocaleString()
        : "";
      meta.textContent = updated || "Saved conversation";
      button.append(title, meta);
      els.historyList.appendChild(button);
    }
  }

  async function loadChatHistory() {
    try {
      const result = await apiFetch("/api/chat/history");
      state.conversations = Array.isArray(result.conversations)
        ? result.conversations
        : [];
      renderChatHistory();
      if (!state.conversationId && state.conversations.length) {
        await openChatConversation(state.conversations[0].conversation_id);
      }
    } catch (err) {
      if (err.status !== 401) {
        showToast(`Unable to load recent chats: ${err.message}`, "error");
      }
    }
  }

  async function openChatConversation(conversationId) {
    try {
      const result = await apiFetch(
        `/api/chat/history/${encodeURIComponent(conversationId)}`
      );
      state.conversationId = result.conversation_id;
      state.history = [];
      const rows = els.chatMessages.querySelectorAll(".message-row");
      rows.forEach((row) => row.remove());
      els.emptyState.classList.remove("hidden");

      for (const message of result.messages || []) {
        if (message.role === "user") {
          appendUserMessage(message.content);
        } else if (message.role === "assistant") {
          appendAssistantMessage({
            answer: message.content,
          });
        }
        state.history.push({ role: message.role, content: message.content });
      }
      if (!state.history.length) els.emptyState.classList.remove("hidden");
      setActiveView("chat");
      renderChatHistory();
    } catch (err) {
      showToast(`Unable to open chat: ${err.message}`, "error");
    }
  }

  // Event Bindings
  function bindEvents() {
    els.openSidebarBtn.addEventListener("click", () => toggleSidebar(true));
    els.closeSidebarBtn.addEventListener("click", () => toggleSidebar(false));
    els.sidebarBackdrop.addEventListener("click", () => toggleSidebar(false));
    window.addEventListener("resize", () => toggleSidebar(false));
    els.collapseSidebarBtn.addEventListener("click", () => {
      const collapsed = els.sidebar.classList.toggle("collapsed");
      els.collapseSidebarBtn.setAttribute("aria-expanded", String(!collapsed));
      els.collapseSidebarBtn.setAttribute(
        "aria-label",
        collapsed ? "Expand sidebar" : "Collapse sidebar"
      );
      els.collapseSidebarBtn.title = collapsed ? "Expand sidebar" : "Collapse sidebar";
    });
    els.chatNavBtn.addEventListener("click", () => setActiveView("chat"));
    els.documentsNavBtn.addEventListener("click", () => setActiveView("documents"));
    els.settingsNavBtn.addEventListener("click", () => setActiveView("settings"));

    // Drop zone interactions
    els.dropZone.addEventListener("click", () => els.fileInput.click());
    els.dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));
    els.attachPdfBtn.addEventListener("click", () => {
      if (!state.isUploading) els.fileInput.click();
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      els.dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropZone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      els.dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropZone.classList.remove("drag-over");
      });
    });

    els.dropZone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      uploadFiles(files);
    });

    els.refreshDocsBtn.addEventListener("click", loadDocuments);

    els.selectAllBtn.addEventListener("click", () => {
      state.selectedDocIds.clear();
      renderDocuments();
    });

    els.clearChatBtn.addEventListener("click", () => {
      clearConversation();
      setActiveView("chat");
    });
    els.historyList.addEventListener("click", (event) => {
      const item = event.target.closest("[data-conversation-id]");
      if (item) openChatConversation(item.dataset.conversationId);
    });
    els.logoutBtn.addEventListener("click", async () => {
      try {
        await apiFetch("/api/auth/logout", { method: "POST" });
      } catch (err) {
        showToast(`Logout failed: ${err.message}`, "error");
        return;
      }
      showAuthView("login", "You have been logged out.", "success");
    });

    els.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitQuestion(els.questionInput.value);
    });

    els.questionInput.addEventListener("input", autoResizeInput);
    els.questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuestion(els.questionInput.value);
      }
    });

    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = card.getAttribute("data-prompt");
        if (prompt) submitQuestion(prompt);
      });
    });

    els.cancelDeleteBtn.addEventListener("click", closeDeleteModal);
    els.confirmDeleteBtn.addEventListener("click", confirmDelete);
    els.deleteModal.addEventListener("click", (e) => {
      if (e.target === els.deleteModal) closeDeleteModal();
    });
  }

  function bindAuthEvents() {
    els.authView.addEventListener("submit", (event) => {
      const form = event.target.closest("form");
      if (!form) return;
      event.preventDefault();
      submitAuthForm(form);
    });

    els.authView.addEventListener("click", (event) => {
      const modeButton = event.target.closest("[data-auth-mode]");
      if (modeButton) {
        showAuthView(modeButton.dataset.authMode);
        return;
      }
      const passwordButton = event.target.closest("[data-toggle-password]");
      if (passwordButton) {
        const input = document.getElementById(passwordButton.dataset.togglePassword);
        if (input) {
          const visible = input.type === "password";
          input.type = visible ? "text" : "password";
          passwordButton.textContent = visible ? "Hide" : "Show";
          passwordButton.setAttribute(
            "aria-label",
            `${visible ? "Hide" : "Show"} password`
          );
        }
        return;
      }
      if (event.target.closest("#authResend")) resendAuthOtp();
    });
  }

  // Start with first-time registration until an account has been verified.
  bindAuthEvents();
  apiFetch("/api/auth/me")
    .then((result) => showDashboard(result.user))
    .catch((err) => {
      if (err.status === 401) {
        apiFetch("/api/auth/setup-status")
          .then((result) => {
            showAuthView(result.registration_required ? "register" : "login");
          })
          .catch((setupErr) => {
            if (setupErr.status === 503) {
              showAuthView(
                "register",
                "Account setup is temporarily unavailable. Please try again later.",
                "error"
              );
              return;
            }
            const message = setupErr.status
              ? `Authentication service error (${setupErr.status}): ${setupErr.message}`
              : "Unable to reach the authentication service. Check the FastAPI server and try again.";
            showAuthView("register", message, "error");
          });
        return;
      }

      const message = err.status
        ? `Authentication service error (${err.status}): ${err.message}`
        : "Unable to reach the authentication service. Check the FastAPI server and try again.";
      showAuthView("login", message, "error");
    });
})();
