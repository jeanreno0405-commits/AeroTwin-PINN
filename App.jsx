import { lazy, Suspense, useEffect, useState } from "react";

// --------------------------------------------------
// LAZY-LOADED DASHBOARD COMPONENTS
// --------------------------------------------------

const PINNEngine = lazy(() => import("./components/PINNEngine"));
const ThermalSimulator3D = lazy(() => import("./components/ThermalSimulator3D"));
const SensorAnalytics = lazy(() => import("./components/SensorAnalytics"));
const PredictionHistory = lazy(() => import("./components/PredictionHistory"));
const DatasetManager = lazy(() => import("./components/DatasetManager"));

// --------------------------------------------------
// ICONS
// --------------------------------------------------

import {
  Activity,
  AirVent,
  ArrowRight,
  ArrowUpRight,
  Bell,
  CheckCircle2,
  ChevronDown,
  CircleGauge,
  Clock3,
  Cpu,
  Database,
  Gauge,
  Layers3,
  LayoutDashboard,
  Menu,
  Settings,
  ShieldCheck,
  Thermometer,
  Waves,
  Zap,
} from "lucide-react";

// --------------------------------------------------
// CHARTS
// --------------------------------------------------

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// --------------------------------------------------
// OVERVIEW CHART DATA
// --------------------------------------------------

const temperatureData = [
  { time: "00:00", temperature: 100 },
  { time: "02:00", temperature: 145 },
  { time: "04:00", temperature: 175 },
  { time: "06:00", temperature: 160 },
  { time: "08:00", temperature: 210 },
  { time: "10:00", temperature: 245 },
  { time: "12:00", temperature: 225 },
  { time: "14:00", temperature: 280 },
];

// --------------------------------------------------
// SIDEBAR NAVIGATION
// --------------------------------------------------

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "3D Simulator", icon: Layers3 },
  { name: "PINN Engine", icon: Cpu },
  { name: "Sensor Analytics", icon: Activity },
  { name: "Thermal Analysis", icon: Gauge },
  { name: "Prediction History", icon: Waves },
  { name: "Datasets", icon: Database },
];

// --------------------------------------------------
// QUICK ACCESS MODULES
// --------------------------------------------------

const quickModules = [
  {
    title: "3D Thermal Simulator",
    description: "Explore interactive turbine thermal predictions.",
    icon: Layers3,
    color: "cyan",
    page: "3D Simulator",
  },
  {
    title: "PINN Engine",
    description: "Explore the physics-informed prediction engine.",
    icon: Cpu,
    color: "blue",
    page: "PINN Engine",
  },
  {
    title: "Sensor Analytics",
    description: "Examine sensor observations and thermal patterns.",
    icon: Activity,
    color: "purple",
    page: "Sensor Analytics",
  },
  {
    title: "Thermal Analysis",
    description: "Review temperature distributions and hotspots.",
    icon: Thermometer,
    color: "orange",
    page: "Thermal Analysis",
  },
  {
    title: "Prediction History",
    description: "Inspect historical model predictions.",
    icon: Waves,
    color: "green",
    page: "Prediction History",
  },
  {
    title: "Dataset Manager",
    description: "Explore and export the synthetic thermal dataset.",
    icon: Database,
    color: "indigo",
    page: "Datasets",
  },
];

// --------------------------------------------------
// MAIN APP
// --------------------------------------------------

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [apiStatus, setApiStatus] = useState("Checking");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // --------------------------------------------------
  // BACKEND CONNECTION
  // --------------------------------------------------

  useEffect(() => {
    let isMounted = true;

    fetch("http://127.0.0.1:8000/api/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("API unavailable");
        }

        return response.json();
      })
      .then(() => {
        if (isMounted) setApiStatus("Online");
      })
      .catch(() => {
        if (isMounted) setApiStatus("Offline");
      });

    return () => {
      isMounted = false;
    };
  }, []);

  // --------------------------------------------------
  // NAVIGATION
  // --------------------------------------------------

  const handleNavigation = (page) => {
    setActivePage(page);
    setSidebarOpen(false);
  };

  // --------------------------------------------------
  // PAGE ROUTING
  // --------------------------------------------------

  const renderPage = () => {
    switch (activePage) {
      case "Sensor Analytics":
      case "Thermal Analysis":
        return <SensorAnalytics />;

      case "3D Simulator":
        return (
          <section className="rounded-2xl border border-slate-800 bg-[#101a2b] p-5">
            <ThermalSimulator3D />
          </section>
        );

      case "PINN Engine":
        return <PINNEngine />;

      case "Prediction History":
        return <PredictionHistory />;

      case "Datasets":
        return <DatasetManager />;

      case "Overview":
      default:
        return (
          <Overview
            apiStatus={apiStatus}
            onNavigate={handleNavigation}
          />
        );
    }
  };

  // --------------------------------------------------
  // MAIN DASHBOARD LAYOUT
  // --------------------------------------------------

  return (
    <div className="min-h-screen bg-[#080d18] text-slate-200">

      {/* MOBILE SIDEBAR BACKDROP */}

      {sidebarOpen && (
        <button
          type="button"
          aria-label="Close navigation"
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm md:hidden"
        />
      )}

      {/* SIDEBAR */}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-slate-800 bg-[#0b1220] transition-transform duration-300 md:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >

        {/* BRAND */}

        <div className="flex h-20 items-center gap-3 border-b border-slate-800 px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-400">
            <AirVent size={25} />
          </div>

          <div>
            <h1 className="text-xl font-bold tracking-wide text-white">
              AEROTWIN
            </h1>

            <p className="text-[10px] tracking-[3px] text-cyan-400">
              THERMAL DIGITAL TWIN
            </p>
          </div>
        </div>

        {/* NAVIGATION */}

        <div className="px-4 py-6">
          <p className="mb-4 px-3 text-xs font-semibold uppercase tracking-widest text-slate-500">
            Workspace
          </p>

          <nav className="space-y-1">
            {navigation.map((item) => {
              const Icon = item.icon;
              const active = activePage === item.name;

              return (
                <button
                  key={item.name}
                  onClick={() => handleNavigation(item.name)}
                  className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-sm transition ${
                    active
                      ? "bg-cyan-500/10 text-cyan-400"
                      : "text-slate-400 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  <Icon size={18} />

                  {item.name}

                  {active && (
                    <span className="ml-auto h-2 w-2 rounded-full bg-cyan-400" />
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* SYSTEM STATUS */}

        <div className="mt-auto border-t border-slate-800 p-5">
          <div className="flex items-center gap-3 rounded-xl bg-slate-800/50 p-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-cyan-500/20 text-cyan-400">
              <ShieldCheck size={20} />
            </div>

            <div>
              <p className="text-sm font-semibold text-white">
                System Status
              </p>

              <p
                className={`text-xs ${
                  apiStatus === "Online"
                    ? "text-emerald-400"
                    : apiStatus === "Offline"
                      ? "text-red-400"
                      : "text-amber-400"
                }`}
              >
                {apiStatus === "Online"
                  ? "Backend connected"
                  : apiStatus === "Offline"
                    ? "Backend unavailable"
                    : "Checking connection"}
              </p>
            </div>
          </div>

          <button
            type="button"
            className="mt-4 flex cursor-not-allowed items-center gap-3 px-3 text-sm text-slate-500"
            title="Settings are not available yet"
          >
            <Settings size={17} />
            Settings
            <span className="ml-auto text-[10px]">Soon</span>
          </button>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="min-h-screen md:ml-64">

        {/* TOPBAR */}

        <header className="sticky top-0 z-40 flex h-20 items-center justify-between border-b border-slate-800 bg-[#080d18]/95 px-5 backdrop-blur-xl md:px-8">

          <div className="flex items-center gap-3">
            <button
              className="text-slate-400 md:hidden"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle navigation"
            >
              <Menu size={23} />
            </button>

            <div>
              <p className="text-xs text-slate-500">
                AEROTWIN / WORKSPACE
              </p>

              <h2 className="text-lg font-semibold text-white">
                {activePage}
              </h2>
            </div>
          </div>

          <div className="flex items-center gap-4">

            {/* API STATUS */}

            <div className="hidden items-center gap-2 rounded-full border border-slate-700 px-3 py-2 text-xs sm:flex">
              <span
                className={`h-2 w-2 rounded-full ${
                  apiStatus === "Online"
                    ? "bg-emerald-400"
                    : apiStatus === "Offline"
                      ? "bg-red-400"
                      : "bg-amber-400"
                }`}
              />

              <span className="text-slate-300">
                API {apiStatus}
              </span>
            </div>

            <button
              type="button"
              className="relative cursor-not-allowed text-slate-500"
              title="Notifications are not available yet"
              aria-label="Notifications"
            >
              <Bell size={20} />
            </button>

            {/* USER PROFILE */}

            <div className="flex items-center gap-2 border-l border-slate-700 pl-4">
              <div className="flex h-9 w-9 items-center justify-center rounded-full bg-cyan-500/20 text-sm font-bold text-cyan-400">
                JR
              </div>

              <div className="hidden sm:block">
                <p className="text-sm font-semibold text-white">
                  Jean Reno
                </p>

                <p className="text-xs text-slate-500">
                  Administrator
                </p>
              </div>

              <ChevronDown size={15} className="text-slate-500" />
            </div>
          </div>
        </header>

        {/* DYNAMIC PAGE CONTENT */}

        <div className="space-y-7 p-5 md:p-8">

          <Suspense
            fallback={
              <div className="flex min-h-[300px] items-center justify-center text-slate-400">
                Loading AeroTwin module...
              </div>
            }
          >
            {renderPage()}
          </Suspense>

          {/* FOOTER */}

          <footer className="flex flex-wrap justify-between gap-3 border-t border-slate-800 pt-5 text-xs text-slate-500">
            <p>
              AeroTwin · Physics-Informed Thermal Digital Twin
            </p>

            <p>
              Developed by Jean Reno R
            </p>
          </footer>
        </div>
      </main>
    </div>
  );
}

// ==================================================
// OVERVIEW PAGE
// ==================================================

function Overview({ apiStatus, onNavigate }) {
  return (
    <div className="space-y-8">

      {/* WELCOME BANNER */}

      <section className="relative overflow-hidden rounded-3xl border border-cyan-500/20 bg-gradient-to-br from-[#10283c] via-[#102033] to-[#111a2c] p-6 md:p-9">

        <div className="pointer-events-none absolute -right-20 -top-28 h-80 w-80 rounded-full border border-cyan-400/10" />

        <div className="pointer-events-none absolute -right-10 -top-16 h-60 w-60 rounded-full border border-cyan-400/10" />

        <div className="pointer-events-none absolute right-10 top-10 h-36 w-36 rounded-full bg-cyan-400/10 blur-3xl" />

        <div className="relative z-10 max-w-3xl">

          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1.5 text-xs font-medium text-cyan-300">
            <Activity size={14} />
            PHYSICS-INFORMED MACHINE LEARNING
          </div>

          <h1 className="text-3xl font-bold leading-tight text-white md:text-5xl">
            Thermal Intelligence
            <span className="block text-cyan-400">
              Powered by PINNs.
            </span>
          </h1>

          <p className="mt-4 max-w-2xl text-sm leading-7 text-slate-400 md:text-base">
            Explore 3D thermal simulations, physics-informed predictions
            and sensor analytics through the AeroTwin digital twin platform.
          </p>

          <div className="mt-7 flex flex-wrap gap-3">

            <button
              onClick={() => onNavigate("3D Simulator")}
              className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-[#06121e] transition hover:bg-cyan-400"
            >
              Launch 3D Simulator
              <ArrowRight size={17} />
            </button>

            <button
              onClick={() => onNavigate("PINN Engine")}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-600 bg-white/5 px-5 py-3 text-sm font-semibold text-white transition hover:border-cyan-400/50 hover:bg-cyan-400/10"
            >
              Explore PINN Engine
              <ArrowUpRight size={17} />
            </button>

          </div>
        </div>

        <div className="relative z-10 mt-8 flex flex-wrap gap-5 border-t border-white/10 pt-5 text-xs text-slate-400 md:absolute md:bottom-8 md:right-9 md:mt-0 md:border-0 md:pt-0">

          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                apiStatus === "Online"
                  ? "bg-emerald-400"
                  : apiStatus === "Offline"
                    ? "bg-red-400"
                    : "bg-amber-400"
              }`}
            />
            API {apiStatus}
          </div>

          <div className="flex items-center gap-2">
            <CheckCircle2 size={14} className="text-cyan-400" />
            3D PINN Integration
          </div>

          <div className="flex items-center gap-2">
            <Clock3 size={14} className="text-cyan-400" />
            Development Environment
          </div>

        </div>
      </section>

      {/* SYSTEM OVERVIEW */}

      <section>
        <div className="mb-4">
          <h2 className="text-lg font-semibold text-white">
            System Overview
          </h2>

          <p className="mt-1 text-sm text-slate-500">
            Key information about the AeroTwin platform.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">

          <MetricCard
            title="PINN Model"
            value="3D"
            subtitle="HeatPINN3D architecture"
            icon={Cpu}
            color="cyan"
          />

          <MetricCard
            title="Synthetic Readings"
            value="20,000"
            subtitle="Generated thermal observations"
            icon={Activity}
            color="blue"
          />

          <MetricCard
            title="Thermal Diffusivity"
            value="0.01"
            subtitle="Reference parameter"
            icon={Gauge}
            color="purple"
          />

          <MetricCard
            title="Backend Status"
            value={apiStatus}
            subtitle="FastAPI connection"
            icon={Zap}
            color="green"
            status={apiStatus}
          />

        </div>
      </section>

      {/* CHART AND SYSTEM INFORMATION */}

      <section className="grid grid-cols-1 gap-5 xl:grid-cols-3">

        <div className="rounded-2xl border border-slate-800 bg-[#101a2b] p-5 xl:col-span-2">

          <div className="mb-6 flex flex-wrap items-start justify-between gap-3">

            <div>
              <h3 className="font-semibold text-white">
                Temperature Distribution
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Illustrative dashboard preview · Not live PINN output
              </p>
            </div>

            <div className="flex items-center gap-2 rounded-lg bg-cyan-500/10 px-3 py-2 text-xs text-cyan-400">
              <Thermometer size={15} />
              Temperature °C
            </div>

          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={temperatureData}>

                <defs>
                  <linearGradient
                    id="temperatureGradient"
                    x1="0"
                    y1="0"
                    x2="0"
                    y2="1"
                  >
                    <stop
                      offset="0%"
                      stopColor="#06b6d4"
                      stopOpacity={0.35}
                    />

                    <stop
                      offset="95%"
                      stopColor="#06b6d4"
                      stopOpacity={0}
                    />
                  </linearGradient>
                </defs>

                <CartesianGrid
                  stroke="#263449"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="time"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                />

                <Tooltip
                  contentStyle={{
                    background: "#101a2b",
                    border: "1px solid #334155",
                    borderRadius: "10px",
                    color: "#e2e8f0",
                  }}
                  formatter={(value) => [`${value} °C`, "Temperature"]}
                />

                <Area
                  type="monotone"
                  dataKey="temperature"
                  stroke="#06b6d4"
                  strokeWidth={3}
                  fill="url(#temperatureGradient)"
                  activeDot={{ r: 5, fill: "#22d3ee" }}
                />

              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* SYSTEM INFORMATION */}

        <div className="rounded-2xl border border-slate-800 bg-[#101a2b] p-5">

          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-white">
              System Information
            </h3>

            <CircleGauge size={20} className="text-cyan-400" />
          </div>

          <p className="mt-1 text-xs text-slate-500">
            AeroTwin development environment
          </p>

          <div className="mt-6 space-y-5">
            <InfoRow label="Framework" value="PyTorch" />
            <InfoRow label="Current Model" value="3D PINN" />
            <InfoRow label="Backend" value="FastAPI" />
            <InfoRow label="Frontend" value="React + Vite" />
            <InfoRow label="Visualization" value="Three.js" />
            <InfoRow label="Compute" value="CPU" />
          </div>

          <div className="mt-7 rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-4">

            <div className="flex items-center gap-2 text-cyan-400">
              <ShieldCheck size={19} />

              <span className="text-sm font-semibold">
                Integration Status
              </span>
            </div>

            <p className="mt-2 text-xs leading-5 text-slate-400">
              The 3D PINN inference engine, interactive thermal simulator
              and sensor analytics backend are integrated.
            </p>

          </div>

        </div>

      </section>

      {/* QUICK ACCESS */}

      <section>

        <div className="mb-5 flex flex-wrap items-end justify-between gap-3">

          <div>
            <h2 className="text-lg font-semibold text-white">
              Quick Access
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              Navigate directly to AeroTwin modules.
            </p>
          </div>

          <span className="text-xs text-slate-500">
            6 available modules
          </span>

        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">

          {quickModules.map((module) => {
            const Icon = module.icon;

            const iconColors = {
              cyan: "bg-cyan-500/10 text-cyan-400",
              blue: "bg-blue-500/10 text-blue-400",
              purple: "bg-purple-500/10 text-purple-400",
              orange: "bg-orange-500/10 text-orange-400",
              green: "bg-emerald-500/10 text-emerald-400",
              indigo: "bg-indigo-500/10 text-indigo-400",
            };

            return (
              <button
                key={module.title}
                onClick={() => onNavigate(module.page)}
                className="group flex w-full items-start gap-4 rounded-2xl border border-slate-800 bg-[#101a2b] p-5 text-left transition duration-200 hover:-translate-y-1 hover:border-cyan-500/40 hover:bg-[#142238]"
              >

                <div
                  className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl ${iconColors[module.color]}`}
                >
                  <Icon size={23} />
                </div>

                <div className="min-w-0 flex-1">

                  <div className="flex items-center justify-between gap-2">

                    <h3 className="font-semibold text-white transition group-hover:text-cyan-400">
                      {module.title}
                    </h3>

                    <ArrowUpRight
                      size={17}
                      className="shrink-0 text-slate-600 transition group-hover:text-cyan-400"
                    />

                  </div>

                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    {module.description}
                  </p>

                  <div className="mt-4 flex items-center gap-1 text-xs font-medium text-cyan-400">
                    Open module
                    <ArrowRight size={13} />
                  </div>

                </div>

              </button>
            );
          })}

        </div>

      </section>

      {/* DATA DISCLAIMER */}

      <section className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-4">

        <div className="flex items-start gap-3">

          <ShieldCheck
            size={19}
            className="mt-0.5 shrink-0 text-amber-400"
          />

          <div>
            <h3 className="text-sm font-semibold text-amber-300">
              Research and Data Disclaimer
            </h3>

            <p className="mt-1 text-xs leading-5 text-slate-400">
              AeroTwin currently uses synthetic thermal data and a
              simplified physics-informed model. Predictions and
              visualizations are for development and educational purposes
              and have not been experimentally validated against real
              turbine measurements.
            </p>
          </div>

        </div>

      </section>

    </div>
  );
}

// ==================================================
// METRIC CARD
// ==================================================

function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color,
  status,
}) {
  const colors = {
    cyan: "bg-cyan-500/10 text-cyan-400",
    blue: "bg-blue-500/10 text-blue-400",
    purple: "bg-purple-500/10 text-purple-400",
    green: "bg-emerald-500/10 text-emerald-400",
  };

  const statusColor =
    status === "Online"
      ? "text-emerald-400"
      : status === "Offline"
        ? "text-red-400"
        : "text-amber-400";

  return (
    <div className="group rounded-2xl border border-slate-800 bg-[#101a2b] p-5 transition duration-200 hover:-translate-y-1 hover:border-cyan-500/40 hover:shadow-lg hover:shadow-cyan-950/20">

      <div className="flex items-center justify-between">

        <p className="text-sm text-slate-400">
          {title}
        </p>

        <div className={`rounded-xl p-3 transition group-hover:scale-110 ${colors[color]}`}>
          <Icon size={21} />
        </div>

      </div>

      <h2
        className={`mt-5 text-3xl font-bold ${
          status ? statusColor : "text-white"
        }`}
      >
        {value}
      </h2>

      <p className="mt-2 text-xs text-slate-500">
        {subtitle}
      </p>

      <div className="mt-5 h-1 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full w-2/3 rounded-full transition-all duration-500 group-hover:w-full ${
            color === "cyan"
              ? "bg-cyan-400"
              : color === "blue"
                ? "bg-blue-400"
                : color === "purple"
                  ? "bg-purple-400"
                  : "bg-emerald-400"
          }`}
        />
      </div>

    </div>
  );
}

// ==================================================
// INFORMATION ROW
// ==================================================

function InfoRow({ label, value }) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-slate-800 pb-3">

      <span className="text-sm text-slate-500">
        {label}
      </span>

      <span className="text-right text-sm font-medium text-slate-200">
        {value}
      </span>

    </div>
  );
}

export default App;