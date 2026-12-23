import {
  Activity,
  BookOpen,
  FlaskConical,
  Menu,
  NotebookPen,
  Settings,
  Upload,
  X,
} from 'lucide-react';
import { Button, RailNavLink, RailNavList, SidebarShell } from 'numereng-ui';
import { type ReactNode, useEffect, useMemo, useState } from 'react';
import { useLocation } from 'react-router';
import { createApi, type Experiment } from '$lib/api/client';
import { ExperimentNamesContext } from '$lib/react/navigation';

const mainLinks = [
  {
    to: '/experiments',
    label: 'Experiments',
    icon: FlaskConical,
  },
  {
    to: '/notes',
    label: 'Research',
    icon: NotebookPen,
  },
  {
    to: '/live',
    label: 'Live Ops',
    icon: Activity,
  },
  {
    to: '/submissions',
    label: 'Submissions',
    icon: Upload,
  },
];
const footerLinks = [
  {
    to: '/settings',
    label: 'Settings',
    icon: Settings,
  },
  {
    to: '/docs',
    label: 'Docs',
    icon: BookOpen,
  },
];
export function Shell({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [open, setOpen] = useState(false);
  const navigationCollapsed = collapsed && !open;
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const experimentNames = useMemo(
    () => new Map(experiments.map((experiment) => [experiment.experiment_id, experiment.name])),
    [experiments],
  );
  useEffect(() => {
    const controller = new AbortController();
    createApi(globalThis.fetch, controller.signal)
      .listExperiments()
      .then(setExperiments)
      .catch(() => {});
    return () => controller.abort();
  }, []);
  useEffect(() => {
    void pathname;
    setOpen(false);
  }, [pathname]);
  useEffect(() => {
    const mobile = window.matchMedia('(max-width: 767px)');
    const closeOnDesktop = () => {
      if (!mobile.matches) setOpen(false);
    };
    mobile.addEventListener('change', closeOnDesktop);
    return () => mobile.removeEventListener('change', closeOnDesktop);
  }, []);
  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && open) {
        setOpen(false);
        document.getElementById('sidebar-toggle')?.focus();
      }
    };
    window.addEventListener('keydown', listener);
    return () => window.removeEventListener('keydown', listener);
  }, [open]);
  const links = (items: typeof mainLinks) =>
    items.map(({ to, label, icon: Icon }) => (
      <RailNavLink
        key={to}
        to={to}
        label={label}
        icon={<Icon size={16} />}
        collapsed={navigationCollapsed}
        current={pathname === to || pathname.startsWith(`${to}/`)}
        onClick={() => setOpen(false)}
      />
    ));
  return (
    <div className="numereng-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <Button
        id="sidebar-toggle"
        variant="control"
        icon
        className="mobile-navigation-toggle"
        aria-label="Toggle sidebar"
        aria-expanded={open}
        aria-controls="main-sidebar"
        onClick={() => setOpen((value) => !value)}
      >
        {open ? <X size={18} /> : <Menu size={18} />}
      </Button>
      {open && (
        <button
          className="mobile-navigation-backdrop"
          aria-label="Close navigation"
          onClick={() => setOpen(false)}
          type="button"
        />
      )}
      <aside
        id="main-sidebar"
        className="numereng-sidebar"
        data-collapsed={navigationCollapsed}
        data-open={open}
      >
        <SidebarShell
          title="Numereng"
          brandShort="N"
          href="/"
          rail
          collapsed={navigationCollapsed}
          onToggleCollapse={() => setCollapsed((value) => !value)}
          onBrandClick={() => setOpen(false)}
          footerControls={
            <RailNavList aria-label="Workspace navigation">{links(footerLinks)}</RailNavList>
          }
        >
          <RailNavList aria-label="Main navigation" className="main-navigation">
            {links(mainLinks)}
          </RailNavList>
        </SidebarShell>
      </aside>
      <main id="main-content" tabIndex={-1} className="numereng-content">
        <ExperimentNamesContext.Provider value={experimentNames}>
          <div className="numereng-page">{children}</div>
        </ExperimentNamesContext.Provider>
      </main>
    </div>
  );
}
