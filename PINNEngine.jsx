import { useEffect, useState } from "react";
import {
  Cpu,
  Layers,
  Activity,
  Database,
  RefreshCw,
  CheckCircle,
  AlertCircle,
  BrainCircuit,
  Thermometer,
  Gauge,
  Server,
} from "lucide-react";

const API = "http://127.0.0.1:8000/api";

function MetricCard({ icon: Icon, title, value, subtitle }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/5 p-5">
      <div className="mb-4 flex items-center justify-between">
        <p className="text-sm text-gray-400">{title}</p>
        <Icon size={20} className="text-cyan-400" />
      </div>
      <h3 className="text-2xl font-bold text-white">{value}</h3>
      <p className="mt-2 text-xs text-gray-500">{subtitle}</p>
    </div>
  );
}

function InfoRow({ label, value }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-white/10 py-3 last:border-0">
      <span className="text-sm text-gray-400">{label}</span>
      <span className="text-right text-sm font-medium text-white">
        {value}
      </span>
    </div>
  );
}

export default function PINNEngine() {
  const [modelStatus, setModelStatus] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = async () => {
    setLoading(true);
    setError("");

    try {
      const [statusResponse, metricsResponse] = await Promise.all([
        fetch(`${API}/model/status`),
        fetch(`${API}/analytics/metrics`),
      ]);

      if (!statusResponse.ok) {
        throw new Error("Unable to retrieve model status.");
      }

      if (!metricsResponse.ok) {
        throw new Error("Unable to retrieve model metrics.");
      }

      const statusData = await statusResponse.json();
      const metricsData = await metricsResponse.json();

      setModelStatus(statusData);
      setMetrics(metricsData);
    } catch (err) {
      setError(err.message || "Could not connect to the AeroTwin API.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const modelLoaded =
    modelStatus?.loaded === true ||
    modelStatus?.model_loaded === true ||
    modelStatus?.status === "loaded";

  const formatNumber = (value, digits = 4) => {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "N/A";
  };

  return (
    <div className="space-y-6 text-white">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">PINN Engine</h1>
          <p className="mt-1 text-sm text-gray-400">
            Physics-Informed Neural Network model information and performance.
          </p>
        </div>

        <button
          onClick={loadData}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-4 py-2 text-sm text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-50"
        >
          <RefreshCw size={16} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      </div>

      {/* Loading */}
      {loading && (
        <div className="rounded-xl border border-white/10 bg-white/5 p-6 text-center text-gray-400">
          Loading PINN engine information...
        </div>
      )}

      {/* Error */}
      {!loading && error && (
        <div className="flex items-center gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-5 text-red-300">
          <AlertCircle size={22} />
          <div>
            <p className="font-semibold">API Connection Error</p>
            <p className="mt-1 text-sm">{error}</p>
          </div>
        </div>
      )}

      {!loading && (
        <>
          {/* Model status */}
          <div className="rounded-xl border border-white/10 bg-white/5 p-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <div className="rounded-lg bg-cyan-500/10 p-3">
                  <BrainCircuit className="text-cyan-400" size={26} />
                </div>
                <div>
                  <h2 className="font-semibold">AeroTwin 3D Heat PINN</h2>
                  <p className="text-sm text-gray-400">
                    Neural network inference engine
                  </p>
                </div>
              </div>

              <div
                className={`flex items-center gap-2 rounded-full px-4 py-2 text-sm ${
                  modelLoaded
                    ? "bg-green-500/10 text-green-400"
                    : "bg-yellow-500/10 text-yellow-400"
                }`}
              >
                {modelLoaded ? (
                  <CheckCircle size={17} />
                ) : (
                  <AlertCircle size={17} />
                )}
                {modelLoaded ? "Model Loaded" : "Status Not Confirmed"}
              </div>
            </div>
          </div>

          {/* Performance cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              icon={Activity}
              title="Mean Absolute Error"
              value={
                metrics ? `${formatNumber(metrics.mae, 2)} °C` : "N/A"
              }
              subtitle="Full synthetic dataset comparison"
            />

            <MetricCard
              icon={Gauge}
              title="Root Mean Squared Error"
              value={
                metrics ? `${formatNumber(metrics.rmse, 2)} °C` : "N/A"
              }
              subtitle="Prediction error"
            />

            <MetricCard
              icon={BrainCircuit}
              title="R² Score"
              value={metrics ? formatNumber(metrics.r2, 4) : "N/A"}
              subtitle="Coefficient of determination"
            />

            <MetricCard
              icon={Database}
              title="Dataset Samples"
              value={
                metrics
                  ? Number(metrics.samples ?? 0).toLocaleString()
                  : "N/A"
              }
              subtitle="Synthetic thermal observations"
            />
          </div>

          {/* Architecture and configuration */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <section className="rounded-xl border border-white/10 bg-white/5 p-5">
              <div className="mb-5 flex items-center gap-3">
                <Layers className="text-cyan-400" size={22} />
                <h2 className="text-lg font-semibold">Model Architecture</h2>
              </div>

              <div className="space-y-3">
                {[
                  ["Input Layer", "4 neurons (X, Y, Z, Time)"],
                  ["Hidden Layer 1", "64 neurons — Tanh"],
                  ["Hidden Layer 2", "64 neurons — Tanh"],
                  ["Hidden Layer 3", "64 neurons — Tanh"],
                  ["Hidden Layer 4", "64 neurons — Tanh"],
                  ["Hidden Layer 5", "64 neurons — Tanh"],
                  ["Output Layer", "1 neuron (Temperature)"],
                ].map(([label, value]) => (
                  <div
                    key={label}
                    className="flex items-center justify-between gap-3 rounded-lg bg-white/5 px-4 py-3"
                  >
                    <span className="text-sm text-gray-300">{label}</span>
                    <span className="text-right text-sm text-cyan-300">
                      {value}
                    </span>
                  </div>
                ))}
              </div>

              <p className="mt-4 text-xs text-gray-500">
                Fully connected neural network with hyperbolic tangent
                activation functions.
              </p>
            </section>

            <section className="rounded-xl border border-white/10 bg-white/5 p-5">
              <div className="mb-5 flex items-center gap-3">
                <Cpu className="text-cyan-400" size={22} />
                <h2 className="text-lg font-semibold">
                  Training Configuration
                </h2>
              </div>

              <InfoRow label="Framework" value="PyTorch" />
              <InfoRow label="Model Type" value="3D Physics-Informed NN" />
              <InfoRow label="Input Dimensions" value="4" />
              <InfoRow label="Hidden Layers" value="5" />
              <InfoRow label="Neurons per Layer" value="64" />
              <InfoRow label="Activation" value="Tanh" />
              <InfoRow label="Optimizer" value="Adam" />
              <InfoRow label="Learning Rate" value="0.0005" />
              <InfoRow label="Training Epochs" value="150" />
              <InfoRow label="Training Device" value="CPU" />
            </section>
          </div>

          {/* Physics equation */}
          <section className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-5">
            <div className="mb-4 flex items-center gap-3">
              <Thermometer className="text-cyan-400" size={22} />
              <h2 className="text-lg font-semibold">
                Physics-Informed Heat Equation
              </h2>
            </div>

            <div className="overflow-x-auto rounded-lg bg-black/20 p-5 text-center">
              <p className="whitespace-nowrap font-mono text-lg text-cyan-300">
                ∂T/∂t = α (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)
              </p>
            </div>

            <p className="mt-4 text-sm leading-6 text-gray-400">
              The model incorporates the three-dimensional transient heat
              equation into its training process. This physics constraint
              encourages predictions to follow the heat diffusion equation.
            </p>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded-lg bg-white/5 p-3">
                <p className="text-xs text-gray-500">Temperature</p>
                <p className="mt-1 font-semibold">T</p>
              </div>
              <div className="rounded-lg bg-white/5 p-3">
                <p className="text-xs text-gray-500">Thermal Diffusivity</p>
                <p className="mt-1 font-semibold">α = 0.01</p>
              </div>
              <div className="rounded-lg bg-white/5 p-3">
                <p className="text-xs text-gray-500">Spatial Dimensions</p>
                <p className="mt-1 font-semibold">X, Y, Z</p>
              </div>
            </div>
          </section>

          {/* Runtime information */}
          <section className="rounded-xl border border-white/10 bg-white/5 p-5">
            <div className="mb-4 flex items-center gap-3">
              <Server className="text-cyan-400" size={22} />
              <h2 className="text-lg font-semibold">Runtime Information</h2>
            </div>

            <InfoRow
              label="Backend"
              value="FastAPI"
            />
            <InfoRow
              label="Device"
              value={modelStatus?.device || "CPU"}
            />
            <InfoRow
              label="Checkpoint"
              value={
                modelStatus?.checkpoint ||
                modelStatus?.model_path ||
                "aerotwin_3d_best.pth"
              }
            />
            <InfoRow
              label="Model Status"
              value={modelLoaded ? "Loaded successfully" : "Unconfirmed"}
            />
          </section>

          {/* Limitations */}
          <div className="rounded-xl border border-yellow-500/20 bg-yellow-500/5 p-5">
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 shrink-0 text-yellow-400" />
              <div>
                <h3 className="font-semibold text-yellow-300">
                  Model Limitations
                </h3>
                <p className="mt-2 text-sm leading-6 text-gray-400">
                  This model is trained and evaluated using synthetic thermal
                  data. The displayed metrics are full-dataset comparison
                  metrics, not independent validation results. The model has
                  not been experimentally validated against real turbine
                  measurements.
                </p>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}