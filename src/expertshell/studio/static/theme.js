/**
 * Expert Studio · Theme Manager & Modern Top-Layer Dialog Helpers
 * Follows Modern Web Guidance for dark-mode-toggle, dialog light-dismiss
 * fallbacks, and top-layer discrete exit transitions.
 */

const STORAGE_KEY = "color-scheme";

function getMetaEl() {
  return document.querySelector('meta[name="color-scheme"]');
}

function safeGetStoredScheme() {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch {
    return null;
  }
}

function safeSetStoredScheme(mode) {
  try {
    if (mode === "light" || mode === "dark") {
      localStorage.setItem(STORAGE_KEY, mode);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors (e.g., restricted privacy mode)
  }
}

export function getResolvedTheme() {
  const stored = safeGetStoredScheme();
  if (stored) return stored;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function initThemeSwitcher(containerEl, onChange) {
  const buttons = containerEl ? Array.from(containerEl.querySelectorAll("[data-theme]")) : [];
  const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");

  function applyState(mode) {
    const meta = getMetaEl();
    if (meta) {
      meta.content = mode === "light" || mode === "dark" ? mode : "light dark";
    }
    const activeMode = mode === "light" || mode === "dark" ? mode : "system";
    const systemHint = mediaQuery.matches ? "当前深色" : "当前浅色";

    for (const btn of buttons) {
      const target = btn.dataset.theme;
      const isActive = target === activeMode;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
      if (target === "system") {
        btn.title = `跟随系统（${systemHint}）`;
      }
    }

    if (typeof onChange === "function") {
      onChange(getResolvedTheme(), activeMode);
    }
  }

  for (const btn of buttons) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.theme;
      safeSetStoredScheme(mode);
      applyState(mode);
    });
  }

  // Sync across tabs without ever clearing a pinned user preference on OS change
  window.addEventListener("storage", (e) => {
    if (e.key === STORAGE_KEY) {
      applyState(safeGetStoredScheme() ?? "system");
    }
  });

  // Update system hint & canvas minimap palette when OS preference changes;
  // intentionally never delete stored overrides.
  mediaQuery.addEventListener("change", () => {
    applyState(safeGetStoredScheme() ?? "system");
  });

  applyState(safeGetStoredScheme() ?? "system");
}

/* ==========================================================================
   Modern Dialog Light-Dismiss & Top-Layer Exit Animation Helpers
   ========================================================================== */

let cachedSupportsDisplayTransition;

function canTransitionDisplay() {
  if (cachedSupportsDisplayTransition !== undefined) return cachedSupportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  cachedSupportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return cachedSupportsDisplayTransition;
}

function supportsTopLayerExit() {
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

export async function closeDialogSmooth(dialog, returnValue = "") {
  if (!dialog?.open) return;
  if (!supportsTopLayerExit()) {
    dialog.setAttribute("data-closing", "");
    const animations = dialog.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 450)),
      ]);
    }
    if (!dialog.hasAttribute("data-closing")) return;
    dialog.removeAttribute("data-closing");
  }
  dialog.close(returnValue);
}

export function initDialogEnhancements() {
  const dialogs = Array.from(document.querySelectorAll("dialog"));

  // Safari fallback for closedby="any"
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of dialogs) {
      if (dialog.getAttribute("closedby") !== "any") continue;
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && isOutside(e, dialog)) {
          closeDialogSmooth(dialog, "");
        }
      });
    }
  }

  for (const dialog of dialogs) {
    dialog.addEventListener("cancel", (event) => {
      if (!supportsTopLayerExit()) {
        event.preventDefault();
        closeDialogSmooth(dialog, "");
      }
    });
    dialog.addEventListener("close", () => {
      dialog.returnValue = "";
    });
  }
}
