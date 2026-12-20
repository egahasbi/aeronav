import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import type { ActiveTab, FlightState } from "../types/aeronav";

interface TopBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  wsStatus: "connecting" | "live" | "offline";
  flightState: FlightState | null;
  gpsDenied: boolean;
}

const TABS: { id: ActiveTab; label: string }[] = [
  { id: "mission", label: "Flight & Planner" },
  { id: "perception", label: "Vision & Obstacles" },
  { id: "ros2", label: "ROS 2 & PX4" },
  { id: "arm", label: "Arm Planner" },
];

export function TopBar({
  activeTab,
  onSelectTab,
  wsStatus,
  flightState,
  gpsDenied,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const toggleBtnRef = useRef<HTMLButtonElement | null>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    if (!menuOpen) {
      return;
    }
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setMenuOpen(false);
        toggleBtnRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [menuOpen]);

  const handleSelect = (tab: ActiveTab) => {
    onSelectTab(tab);
    if (menuOpen) {
      setMenuOpen(false);
      // Keep focus visible when the mobile navigation drawer hides.
      toggleBtnRef.current?.focus();
    }
  };

  const handleTabListKeyDown = (ev: ReactKeyboardEvent<HTMLDivElement>) => {
    const focusedIndex = TABS.findIndex((_, idx) => tabRefs.current[idx] === document.activeElement);
    const currentIndex =
      focusedIndex >= 0 ? focusedIndex : TABS.findIndex((t) => t.id === activeTab);
    let nextIndex = -1;

    if (ev.key === "ArrowRight") {
      nextIndex = (currentIndex + 1) % TABS.length;
    } else if (ev.key === "ArrowLeft") {
      nextIndex = (currentIndex - 1 + TABS.length) % TABS.length;
    } else if (ev.key === "Home") {
      nextIndex = 0;
    } else if (ev.key === "End") {
      nextIndex = TABS.length - 1;
    } else {
      return;
    }

    ev.preventDefault();
    const nextTab = TABS[nextIndex];
    onSelectTab(nextTab.id);
    tabRefs.current[nextIndex]?.focus();
  };

  let statusClass = "conn-indicator";
  let statusText = "Connecting";
  if (wsStatus === "offline") {
    statusClass += " is-error";
    statusText = "Telemetry Offline";
  } else if (flightState === "FAILSAFE_HOVER") {
    statusClass += " is-error";
    statusText = "Failsafe Hover";
  } else if (gpsDenied) {
    statusClass += " is-warn";
    statusText = "GPS-Denied (VIO)";
  } else if (wsStatus === "live") {
    statusClass += " is-live";
    statusText = "Link Live (GPS+IMU)";
  }

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand-block">
          <h1 className="brand-title">AeroNav</h1>
          <span className="brand-subtitle">Autonomous Flight &amp; Perception Console</span>
        </div>

        <nav
          id="primary-navigation"
          aria-label="Console navigation"
          className={`primary-nav${menuOpen ? " is-open" : ""}`}
        >
          <div
            role="tablist"
            aria-label="Console workspaces"
            className="nav-tablist"
            onKeyDown={handleTabListKeyDown}
          >
            {TABS.map((tab, index) => {
              const isSelected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  ref={(el) => {
                    tabRefs.current[index] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`tab-${tab.id}`}
                  aria-selected={isSelected}
                  aria-controls={`panel-${tab.id}`}
                  tabIndex={isSelected ? 0 : -1}
                  className="nav-tab"
                  onClick={() => handleSelect(tab.id)}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </nav>

        <div className="topbar-right">
          <span className={statusClass} aria-live="polite">
            <span className="status-dot" aria-hidden="true" />
            {statusText}
          </span>
          <button
            ref={toggleBtnRef}
            type="button"
            className="menu-toggle-btn"
            aria-expanded={menuOpen}
            aria-controls="primary-navigation"
            onClick={() => setMenuOpen((prev) => !prev)}
          >
            {menuOpen ? "Close" : "Menu"}
          </button>
        </div>
      </div>
    </header>
  );
}
